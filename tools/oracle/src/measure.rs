// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::hint::black_box;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use clap::ArgMatches;
use pivco::{
    ByteEncoder, ByteOptions, BytesView, PivcoTree, compress_bytes, decompress_bytes_into,
    histogram,
};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

use super::{Column, Result, hex, options};

type Candidates = BTreeMap<String, Vec<String>>;

fn unhex(s: &str) -> Result<Vec<u8>> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_hexdigit()) || !s.len().is_multiple_of(2) {
        return Err("expected a hexadecimal tree".into());
    }
    Ok((0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16))
        .collect::<std::result::Result<_, _>>()?)
}

// Visit endpoints, then bisect gaps. Rotate between orders and policies.
fn sample(groups: Vec<Vec<String>>, limit: usize, candidates: &mut Candidates) {
    let mut queues = VecDeque::new();
    for group in groups {
        let mut order = VecDeque::from([0, group.len() - 1]);
        let mut gaps = VecDeque::from([(0, group.len() - 1)]);
        while let Some((lo, hi)) = gaps.pop_front() {
            if hi - lo > 1 {
                let mid = (lo + hi) / 2;
                order.push_back(mid);
                gaps.extend([(lo, mid), (mid, hi)]);
            }
        }
        queues.push_back((group, order));
    }
    let start = candidates.len();
    while let Some((group, mut order)) = queues.pop_front() {
        if let Some(i) = order.pop_front() {
            candidates
                .entry(group[i].clone())
                .or_insert_with(|| vec!["candidate".into()]);
            if limit > 0 && candidates.len() - start >= limit {
                break;
            }
            queues.push_back((group, order));
        }
    }
}

/// Most decodes per timed sample. It bounds a round on tiny inputs and guards `warm_ns` near 0.
const MAX_BATCH: usize = 1 << 16;

/// Decodes per timed sample for a stream of `len` input bytes that took `warm_ns` per decode:
/// at least about 512 KB of output, and at least `min_ns` of decoding. A sample of one or two
/// short decodes right after a different stream mostly times cold, order-dependent state.
fn batch_for(len: usize, warm_ns: f64, min_ns: f64) -> usize {
    let base = 512_000usize.div_ceil(len);
    let extra = (min_ns / warm_ns.max(1.0)).ceil() as usize;
    base.max(extra.min(MAX_BATCH))
}

fn median(times: &[f64]) -> f64 {
    let mut v = times.to_vec();
    v.sort_unstable_by(f64::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.
}

fn verify_decode(
    input: &[u8],
    decoded: &mut [u8],
    decode: impl FnOnce(&mut [u8]) -> pivco::Result<usize>,
) -> Result<()> {
    // A partial write must fail even if the previous tree decoded correctly.
    for (slot, &byte) in decoded.iter_mut().zip(input) {
        *slot = !byte;
    }
    if decode(decoded)? != input.len() || decoded != input {
        return Err("candidate failed round trip".into());
    }
    Ok(())
}

impl Column {
    // Inspect the encoded stream after timing so the model sees raw fallbacks,
    // each segment's tree and the actual length of the final block.
    fn column_ns(&self, encoded: &[u8]) -> Result<f64> {
        let mut trees = Vec::new();
        let view = BytesView::parse(encoded, &mut trees)?;
        let mut ns = 0.;
        for (b, block) in self.input.chunks(view.block_size()).enumerate() {
            ns += if view.block_is_raw(b) {
                self.model.raw_decode_ns(block.len())?
            } else {
                self.model
                    .estimate(view.block_tree(b), &histogram(block), block.len(), self.pha)?
                    .decode_ns()
            };
        }
        Ok(ns)
    }

    pub(super) fn measure(&self, args: &ArgMatches) -> Result<()> {
        let mut candidates = Candidates::new();
        for (label, tree) in [("fast", &self.fast), ("exact", &self.exact)] {
            candidates
                .entry(hex(&tree.to_bytes()))
                .or_default()
                .push(label.into());
        }
        if let Some(path) = args.get_one::<PathBuf>("trees") {
            for line in fs::read_to_string(path)?.lines() {
                let row: serde_json::Value = serde_json::from_str(line)?;
                let wire = row["tree"]
                    .as_str()
                    .ok_or("expected a JSON object with a hex `tree`")?;
                // Search rows carry no label; a label must not claim a preset's name.
                let label = match row.get("label") {
                    None => "candidate",
                    Some(name) => match name.as_str() {
                        Some(name) if !name.is_empty() && !matches!(name, "fast" | "exact") => name,
                        _ => {
                            return Err(
                                "expected a non-empty `label` other than fast or exact".into()
                            );
                        }
                    },
                };
                let tree = PivcoTree::from_bytes(&unhex(wire)?)?;
                let labels = candidates.entry(hex(&tree.to_bytes())).or_default();
                if !labels.iter().any(|name| name == label) {
                    labels.push(label.into());
                }
            }
        } else {
            sample(
                self.search(args, &mut None)?,
                *args.get_one::<usize>("limit").unwrap(),
                &mut candidates,
            );
        }
        let mut inputs = Vec::new();
        let mut decoded = vec![0; self.input.len()];
        let mut encoder = ByteEncoder::new();
        for (wire, labels) in &candidates {
            let tree = PivcoTree::from_bytes(&unhex(wire)?)?;
            let mut buf = Vec::new();
            encoder.compress_with_tree_into(
                &self.input,
                &tree,
                options(false, self.block, self.pha),
                &mut buf,
            )?;
            verify_decode(&self.input, &mut decoded, |out| {
                decompress_bytes_into(&buf, out)
            })?;
            for label in labels {
                if matches!(label.as_str(), "fast" | "exact")
                    && buf
                        != compress_bytes(
                            &self.input,
                            options(label == "fast", self.block, self.pha),
                        )?
                {
                    return Err("replaying the preset changed the encoded stream".into());
                }
            }
            inputs.push(buf);
        }
        // The segmented default cannot be represented by a single tree.
        // If its bytes already occur in the schedule, share that timing.
        let default = if args.get_flag("include-default") {
            let opts = ByteOptions::default()
                .with_block_size(self.block)
                .with_pha(self.pha);
            let buf = compress_bytes(&self.input, opts)?;
            verify_decode(&self.input, &mut decoded, |out| {
                decompress_bytes_into(&buf, out)
            })?;
            Some(
                inputs
                    .iter()
                    .position(|other| *other == buf)
                    .unwrap_or_else(|| {
                        inputs.push(buf);
                        inputs.len() - 1
                    }),
            )
        } else {
            None
        };
        let rounds = *args.get_one::<u32>("rounds").unwrap() as usize;
        let min_ns = *args.get_one::<f64>("min-sample-ms").unwrap() * 1e6;
        let base = 512_000usize.div_ceil(self.input.len());
        let mut times = vec![Vec::with_capacity(rounds); inputs.len()];
        let mut schedule: Vec<_> = (0..inputs.len()).collect();
        let mut rng = StdRng::seed_from_u64(
            args.get_one::<u64>("schedule")
                .copied()
                .unwrap_or(0x0050_4956_434f),
        );
        // An unrecorded pass, so the first stream of round 0 does not pay for first touch.
        for input in &inputs {
            black_box(decompress_bytes_into(black_box(input), &mut decoded)?);
        }
        // Size each stream's sample from one more warm pass of the fixed batch.
        let mut batch = vec![base; inputs.len()];
        if min_ns > 0. {
            for (input, batch) in inputs.iter().zip(&mut batch) {
                let now = Instant::now();
                for _ in 0..base {
                    black_box(decompress_bytes_into(black_box(input), &mut decoded)?);
                }
                let warm = now.elapsed().as_nanos() as f64 / base as f64;
                *batch = batch_for(self.input.len(), warm, min_ns);
            }
        }
        for r in 0..rounds {
            if r % 2 == 0 {
                schedule.shuffle(&mut rng);
            } else {
                schedule.reverse();
            }
            for &i in &schedule {
                let now = Instant::now();
                for _ in 0..batch[i] {
                    black_box(decompress_bytes_into(black_box(&inputs[i]), &mut decoded)?);
                    black_box(&decoded);
                }
                times[i].push(now.elapsed().as_nanos() as f64 / batch[i] as f64);
            }
        }
        if let Some(mut file) = super::output(args)? {
            let counts = histogram(&self.input);
            for (i, (wire, labels)) in candidates.iter().enumerate() {
                let tree = PivcoTree::from_bytes(&unhex(wire)?)?;
                let model = self.model.estimate(
                    &tree,
                    &counts,
                    self.input.len().min(self.block),
                    self.pha,
                )?;
                let row = serde_json::json!({
                    "labels": labels,
                    "tree": wire,
                    "bytes": inputs[i].len(),
                    "model_decode_ns": model.decode_ns(),
                    "column_ns": self.column_ns(&inputs[i])?,
                    "times_ns": times[i],
                    "batch": batch[i],
                });
                writeln!(file, "{row}")?;
            }
            if let Some(i) = default {
                let row = serde_json::json!({
                    "labels": ["default"],
                    "tree": "@default",
                    "bytes": inputs[i].len(),
                    "model_decode_ns": null,
                    "column_ns": self.column_ns(&inputs[i])?,
                    "times_ns": times[i],
                    "batch": batch[i],
                });
                writeln!(file, "{row}")?;
            }
            file.flush()?;
        }
        let half = rounds / 2;
        let latency: Vec<_> = times.iter().map(|t| median(&t[..half])).collect();
        let winner = |cap: usize| {
            (0..candidates.len())
                .filter(|&i| inputs[i].len() <= cap)
                .min_by(|&a, &b| latency[a].total_cmp(&latency[b]))
                .unwrap()
        };
        let min_size = inputs[..candidates.len()]
            .iter()
            .map(Vec::len)
            .min()
            .unwrap();
        println!(
            "\n{} distinct trees, {} input bytes, {} confirmation rounds",
            candidates.len(),
            self.input.len(),
            half
        );
        println!("{:<19} {:>12} {:>12}", "Tree", "Bytes", "Decode GB/s");
        let show = |name: &str, i: usize| {
            println!(
                "{name:<19} {:>12} {:>12.3}",
                inputs[i].len(),
                self.input.len() as f64 / median(&times[i][half..])
            )
        };
        for label in ["fast", "exact"] {
            let i = candidates
                .values()
                .position(|names| names.iter().any(|x| x == label))
                .unwrap();
            show(label, i);
            show(&format!("pick at {label} size"), winner(inputs[i].len()));
        }
        if let Some(i) = default {
            show("default", i);
        }
        show("smallest", winner(min_size));
        show("speed pick", winner(usize::MAX));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Column, MAX_BATCH, batch_for, verify_decode};
    use pivco::cost::{Model, Target};
    use pivco::{ByteOptions, BytesView, compress_bytes, histogram};

    #[test]
    fn column_estimate_prices_raw_fallback_and_short_coded_tail() {
        let mut input: Vec<u8> = (0..4096u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
            .collect();
        input.extend(b"aaab".repeat(900));
        let buf = compress_bytes(&input, ByteOptions::pha().with_block_size(4096)).unwrap();
        let mut trees = Vec::new();
        let view = BytesView::parse(&buf, &mut trees).unwrap();
        assert!(view.block_is_raw(0) && !view.block_is_raw(1));
        let model = Model::new(Target::Neon);
        let tail = model
            .estimate(view.block_tree(1), &histogram(&input[4096..]), 3600, true)
            .unwrap();
        let expected = model.raw_decode_ns(4096).unwrap() + tail.decode_ns();
        let column = Column::new(input, model, 4096, true).unwrap();
        assert_eq!(
            column.column_ns(&buf).unwrap().to_bits(),
            expected.to_bits()
        );
    }

    #[test]
    fn column_estimate_follows_encoded_blocks_in_order() {
        let mut input = b"abbcccccdddddddd".repeat(1500);
        input.extend_from_slice(b"abcd");
        let opts = ByteOptions::pha()
            .with_block_size(400)
            .with_segment_blocks(0);
        let buf = compress_bytes(&input, opts).unwrap();
        let mut trees = Vec::new();
        let view = BytesView::parse(&buf, &mut trees).unwrap();
        assert_eq!(view.num_blocks(), 61);
        assert!(!view.block_is_raw(0) && view.block_is_raw(60));
        let model = Model::new(Target::Neon);
        let coded = model
            .estimate(view.block_tree(0), &histogram(&input[..400]), 400, true)
            .unwrap()
            .decode_ns();
        // Sum in stream order so rounding preserves exact ties.
        let mut expected = 0.;
        for _ in 0..60 {
            expected += coded;
        }
        expected += model.raw_decode_ns(4).unwrap();
        let column = Column::new(input, model, 4096, true).unwrap();
        assert_eq!(
            column.column_ns(&buf).unwrap().to_bits(),
            expected.to_bits()
        );
    }

    #[test]
    fn batch_for_meets_minimum() {
        assert_eq!(batch_for(262_144, 20_000.0, 2e6), 100);
        assert_eq!(batch_for(262_144, 20_000.0, 0.0), 2);
        assert_eq!(batch_for(8 << 20, 1.5e6, 2e6), 2);
        assert_eq!(batch_for(64, 0.0, 2e6), MAX_BATCH);
        // Never below the fixed output batch, even past the cap.
        assert_eq!(batch_for(1, 0.0, 2e6), 512_000);
        for len in [1, 7, 4096, 1 << 20, 1 << 24] {
            for warm in [0.0, 1.0, 1e3, 1e6, 1e9] {
                assert!(batch_for(len, warm, 2e6) >= 512_000usize.div_ceil(len));
            }
        }
    }

    #[test]
    fn stale_output_cannot_pass_validation() {
        let mut decoded = *b"abc";
        assert!(verify_decode(b"abc", &mut decoded, |_| Ok(3)).is_err());
    }
}
