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
    ByteEncoder, ByteOptions, PivcoTree, compress_bytes, decompress_bytes_into, histogram,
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
        let batch = 512_000usize.div_ceil(self.input.len());
        let mut times = vec![Vec::with_capacity(rounds); inputs.len()];
        let mut schedule: Vec<_> = (0..inputs.len()).collect();
        let mut rng = StdRng::seed_from_u64(
            args.get_one::<u64>("schedule")
                .copied()
                .unwrap_or(0x0050_4956_434f),
        );
        for r in 0..rounds {
            if r % 2 == 0 {
                schedule.shuffle(&mut rng);
            } else {
                schedule.reverse();
            }
            for &i in &schedule {
                let now = Instant::now();
                for _ in 0..batch {
                    black_box(decompress_bytes_into(black_box(&inputs[i]), &mut decoded)?);
                    black_box(&decoded);
                }
                times[i].push(now.elapsed().as_nanos() as f64 / batch as f64);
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
                    "times_ns": times[i],
                });
                writeln!(file, "{row}")?;
            }
            if let Some(i) = default {
                let row = serde_json::json!({
                    "labels": ["default"],
                    "tree": "@default",
                    "bytes": inputs[i].len(),
                    "model_decode_ns": null,
                    "times_ns": times[i],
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
    use super::verify_decode;

    #[test]
    fn stale_output_cannot_pass_validation() {
        let mut decoded = *b"abc";
        assert!(verify_decode(b"abc", &mut decoded, |_| Ok(3)).is_err());
    }
}
