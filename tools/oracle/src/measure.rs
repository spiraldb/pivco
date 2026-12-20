// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::hint::black_box;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use clap::ArgMatches;
use pivco::cost::Op;
use pivco::inspect::{NodeRef, TreeNode, tree_nodes};
use pivco::{
    ByteEncoder, ByteOptions, BytesView, JointEffort, PivcoTree, SizeBudget, compress_bytes,
    compress_bytes_budgeted_into, decompress_bytes_into, histogram,
};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

use super::{Column, Result, hex, options};

type Candidates = BTreeMap<String, Vec<String>>;

/// A segmented encoder policy and the slot of its stream in the timed schedule.
struct Policy {
    name: String,
    index: usize,
    pha: bool,
    /// The size-budget tolerance in percent, for a [`SizeBudget`] mode.
    tier: Option<u32>,
}

/// Segmented encoder policies that `--presets` times next to the single-tree candidates.
/// Add one entry here per new encoder mode; the CLI accepts exactly these names.
/// `xsmall` to `budget-fast` are the [`SizeBudget`] modes; `fast` stays `ByteOptions::fast()`.
pub(super) const PRESETS: [&str; 9] = [
    "ph",
    "pha",
    "fast",
    "fast-pha",
    "pha-exact",
    "xsmall",
    "small",
    "regular",
    "budget-fast",
];

/// The size-budget mode a [`PRESETS`] name selects.
fn budget(name: &str) -> Option<SizeBudget> {
    Some(match name {
        "xsmall" => SizeBudget::XSmall,
        "small" => SizeBudget::Small,
        "regular" => SizeBudget::Regular,
        "budget-fast" => SizeBudget::Fast,
        _ => return None,
    })
}

/// Options for a [`PRESETS`] name and whether it codes adaptive bitmaps. Each keeps its own
/// segmentation and bitmap mode; only the block size comes from the command line.
fn preset(name: &str) -> Option<(ByteOptions, bool)> {
    Some(match name {
        "ph" => (ByteOptions::ph(), false),
        "pha" => (ByteOptions::pha(), true),
        "fast" => (ByteOptions::fast(), false),
        "fast-pha" => (ByteOptions::fast().with_pha(true), true),
        "pha-exact" => (
            ByteOptions::pha().with_joint_effort(JointEffort::Exact),
            true,
        ),
        _ => return None,
    })
}

fn op_name(op: Op) -> String {
    match op {
        Op::Flat(d) => format!("H{d}"),
        Op::Vertical(d) => format!("V{d}"),
        op => format!("{op:?}"),
    }
}

/// Label each node by depth, side and split kind, followed by its parent's label:
/// `root[twovec]`, `d1L[flat4]<root[twovec]`. A split's kind counts its child vectors.
fn contexts(tree: &PivcoTree) -> Vec<String> {
    let nodes = tree_nodes(tree);
    let kind = |node: &TreeNode| match node {
        TreeNode::Internal { left, right, .. } => {
            let vectors = [left, right]
                .iter()
                .filter(|c| matches!(c, NodeRef::Node(_)))
                .count();
            ["pair", "onevec", "twovec"][vectors].to_string()
        }
        TreeNode::Flat { depth, .. } => format!("flat{depth}"),
        TreeNode::SingleLeaf { .. } => "leaf".into(),
    };
    let mut labels = vec![String::new(); nodes.len()];
    labels[0] = format!("root[{}]", kind(&nodes[0]));
    for (i, node) in nodes.iter().enumerate() {
        if let TreeNode::Internal { depth, left, right } = node {
            let parent = if i == 0 {
                labels[0].clone()
            } else {
                format!("d{depth}[{}]", kind(node))
            };
            for (side, child) in [("L", left), ("R", right)] {
                if let NodeRef::Node(c) = *child {
                    let c = usize::from(c);
                    labels[c] = format!("d{}{side}[{}]<{parent}", depth + 1, kind(&nodes[c]));
                }
            }
        }
    }
    labels
}

/// Model decode cost of one encoded stream, summed over blocks with each block's own tree
/// and histogram. Shares follow the unrefit cost model; they are not profiled.
#[derive(Default)]
struct Breakdown {
    model_ns: f64,
    /// `<op>@<context>` to decode `[ns, instructions, bytes]`.
    steps: BTreeMap<String, [f64; 3]>,
    ops: BTreeMap<String, f64>,
    trees_used: usize,
    raw_blocks: usize,
    root: Option<String>,
}

impl Breakdown {
    fn json(&self) -> serde_json::Value {
        let steps: serde_json::Map<_, _> = self
            .steps
            .iter()
            .map(|(key, [ns, inst, bytes])| {
                (
                    key.clone(),
                    serde_json::json!({"ns": ns, "inst": inst, "bytes": bytes}),
                )
            })
            .collect();
        serde_json::json!({
            "model_ns": self.model_ns,
            "steps": steps,
            "ops": self.ops,
            "trees_used": self.trees_used,
            "raw_blocks": self.raw_blocks,
            "root": self.root,
        })
    }
}

/// Median over rounds of `times[reference] / times[stream]`: a speedup that cancels drift
/// shared by both streams within a round.
fn paired(reference: &[f64], stream: &[f64]) -> f64 {
    let ratios: Vec<_> = reference.iter().zip(stream).map(|(r, s)| r / s).collect();
    median(&ratios)
}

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

/// The `p`-th quantile (0 to 1) by linear interpolation.
fn quantile(times: &[f64], p: f64) -> f64 {
    let mut v = times.to_vec();
    v.sort_unstable_by(f64::total_cmp);
    let x = p * (v.len() - 1) as f64;
    let (lo, hi) = (x.floor() as usize, x.ceil() as usize);
    v[lo] + (v[hi] - v[lo]) * (x - lo as f64)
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

#[test]
fn stale_output_cannot_pass_validation() {
    let mut decoded = *b"abc";
    assert!(verify_decode(b"abc", &mut decoded, |_| Ok(3)).is_err());
}

#[test]
fn contexts_name_position_and_parent() {
    // Sixteen symbols under the root's left child form a Flat4; the right child has one vector.
    let mut lens = [0; pivco::MAX_SYMBOLS];
    lens[..16].fill(5);
    lens[16] = 2;
    lens[17] = 3;
    lens[18] = 3;
    let tree = PivcoTree::from_code_lens(&lens, true).unwrap();
    let labels = contexts(&tree);
    assert_eq!(labels[0], "root[twovec]");
    for want in [
        "d1L[flat4]<root[twovec]",
        "d1R[onevec]<root[twovec]",
        "d2R[pair]<d1[onevec]",
    ] {
        assert!(labels.iter().any(|l| l == want), "{labels:?}");
    }
}

#[test]
fn breakdown_skips_raw_blocks() {
    let mut input: Vec<u8> = (0..4096u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
        .collect();
    input.extend(b"aaab".repeat(1024));
    let column = Column::new(
        input.clone(),
        pivco::cost::Model::new(pivco::cost::Target::Avx2),
        4096,
        true,
    )
    .unwrap();
    let buf = compress_bytes(&input, ByteOptions::pha().with_block_size(4096)).unwrap();
    let mut trees = Vec::new();
    let view = BytesView::parse(&buf, &mut trees).unwrap();
    assert!(view.block_is_raw(0) && !view.block_is_raw(1));
    let breakdown = column.breakdown(&buf, true).unwrap();
    assert_eq!(breakdown.raw_blocks, 1);
    assert_eq!(breakdown.trees_used, 1);
    let tree = view.block_tree(1);
    let expected = column
        .model
        .estimate(tree, &histogram(&input[4096..]), 4096, true)
        .unwrap()
        .decode_ns();
    assert!((breakdown.model_ns - expected).abs() <= 1e-9 * expected);
    let ops: f64 = breakdown.ops.values().sum();
    assert!((ops - expected).abs() <= 1e-9 * expected);
}

impl Column {
    fn breakdown(&self, buf: &[u8], pha: bool) -> Result<Breakdown> {
        let mut trees = Vec::new();
        let view = BytesView::parse(buf, &mut trees)?;
        let mut cache: BTreeMap<Vec<u8>, Vec<String>> = BTreeMap::new();
        let mut out = Breakdown::default();
        for b in 0..view.num_blocks() {
            if view.block_is_raw(b) {
                out.raw_blocks += 1;
                continue;
            }
            let tree = view.block_tree(b);
            let labels = cache
                .entry(tree.to_bytes())
                .or_insert_with(|| contexts(tree));
            out.root.get_or_insert_with(|| labels[0].clone());
            let start = b * view.block_size();
            let data = &self.input[start..start + view.block_len(b)];
            let estimate = self
                .model
                .estimate(tree, &histogram(data), data.len(), pha)?;
            for step in &estimate.steps {
                let work = step.decode;
                if work.ns == 0. {
                    continue;
                }
                let mut op = op_name(step.op);
                // A vertical Flat also charges its horizontal tail to the same node.
                if matches!(step.op, Op::Flat(_))
                    && estimate
                        .steps
                        .iter()
                        .any(|s| s.node == step.node && matches!(s.op, Op::Vertical(_)))
                {
                    op.push_str("tail");
                }
                let entry = out
                    .steps
                    .entry(format!("{op}@{}", labels[step.node]))
                    .or_default();
                entry[0] += work.ns;
                entry[1] += work.instructions as f64;
                entry[2] += work.bytes as f64;
                *out.ops.entry(op).or_default() += work.ns;
                out.model_ns += work.ns;
            }
        }
        out.trees_used = cache.len();
        Ok(out)
    }

    /// Print the fastest stream within each size budget over the smallest timed stream, and
    /// how far each policy is from the fastest stream at its own size. Streams are picked on
    /// the screening rounds and reported on the rest, as speedups paired within each round.
    fn budgets(
        &self,
        inputs: &[Vec<u8>],
        times: &[Vec<f64>],
        policies: &[Policy],
        (name, reference): (&str, usize),
        aa: Option<usize>,
        half: usize,
    ) {
        // The A/A copy is timed but never picked, and does not set the floor.
        let pool: Vec<_> = (0..inputs.len()).filter(|&i| Some(i) != aa).collect();
        let floor = pool.iter().map(|&i| inputs[i].len()).min().unwrap();
        let screen: Vec<_> = times.iter().map(|t| median(&t[..half])).collect();
        let pick = |cap: usize| {
            pool.iter()
                .copied()
                .filter(|&i| inputs[i].len() <= cap)
                .min_by(|&a, &b| screen[a].total_cmp(&screen[b]))
                .unwrap()
        };
        let report = |i: usize| &times[i][half..];
        println!("\nfloor {floor} bytes, ref {name}, shares are model-attributed");
        let line = |name: &str, i: usize, gap: String| {
            println!(
                "{name:<12} {:>11.4} {:>12.3} {:>9.3} {gap:>6}",
                inputs[i].len() as f64 / floor as f64,
                self.input.len() as f64 / median(report(i)),
                paired(report(reference), report(i)),
            );
        };
        println!(
            "{:<12} {:>11} {:>12} {:>9}",
            "Budget", "Bytes/floor", "Decode GB/s", "x vs ref"
        );
        for t in [1, 5, 20, 50] {
            line(
                &format!("+{t}%"),
                pick(floor * (100 + t) / 100),
                String::new(),
            );
        }
        println!(
            "{:<12} {:>11} {:>12} {:>9} {:>6}",
            "Policy", "Bytes/floor", "Decode GB/s", "x vs ref", "gap"
        );
        for p in policies {
            let gap = paired(report(p.index), report(pick(inputs[p.index].len())));
            line(&p.name, p.index, format!("{gap:.3}"));
        }
        let modes: Vec<_> = policies.iter().filter(|p| p.tier.is_some()).collect();
        if modes.is_empty() {
            return;
        }
        // Each mode against the fastest timed stream within its own tier of the floor.
        println!("Mode         Tier  Bytes/floor  Decode GB/s  x vs oracle  In limit");
        for p in modes {
            let t = p.tier.unwrap() as usize;
            let cap = floor * (100 + t) / 100;
            let bytes = inputs[p.index].len();
            println!(
                "{:<12} {:>4} {:>12.4} {:>12.3} {:>12.3}  {}",
                p.name,
                format!("+{t}%"),
                bytes as f64 / floor as f64,
                self.input.len() as f64 / median(report(p.index)),
                paired(report(pick(cap)), report(p.index)),
                if bytes <= cap { "yes" } else { "no" },
            );
        }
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
                        Some(name)
                            if !name.is_empty()
                                && !name.starts_with('@')
                                && !matches!(name, "fast" | "exact" | "default")
                                && !PRESETS.contains(&name) =>
                        {
                            name
                        }
                        _ => {
                            return Err("expected a non-empty `label` that does not start \
                                 with @ or name fast, exact, default or a preset"
                                .into());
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
        // Segmented policies cannot be represented by a single tree. Each gets its own row;
        // when its bytes already occur in the schedule, it shares that timing.
        let mut policies: Vec<Policy> = Vec::new();
        let mut requested = Vec::new();
        if args.get_flag("include-default") {
            let opts = ByteOptions::default()
                .with_pha(self.pha)
                .with_block_size(self.block);
            let buf = compress_bytes(&self.input, opts)?;
            requested.push(("default".to_string(), buf, self.pha, None));
        }
        for name in args.get_many::<String>("presets").into_iter().flatten() {
            if let Some(budget) = budget(name) {
                // A mode models decode on the backend being measured.
                let mut buf = Vec::new();
                let choice = compress_bytes_budgeted_into(
                    &self.input,
                    ByteOptions::pha().with_block_size(self.block),
                    budget,
                    self.model.target,
                    &mut buf,
                )?;
                let tier = Some(budget.percent());
                requested.push((name.clone(), buf, choice.options.pha_enabled, tier));
            } else {
                let (opts, pha) = preset(name).ok_or("unknown preset")?;
                let buf = compress_bytes(&self.input, opts.with_block_size(self.block))?;
                requested.push((name.clone(), buf, pha, None));
            }
        }
        for (name, buf, pha, tier) in requested {
            verify_decode(&self.input, &mut decoded, |out| {
                decompress_bytes_into(&buf, out)
            })?;
            let i = inputs
                .iter()
                .position(|other| *other == buf)
                .unwrap_or_else(|| {
                    inputs.push(buf);
                    inputs.len() - 1
                });
            if !policies.iter().any(|p| p.name == name) {
                policies.push(Policy {
                    name,
                    index: i,
                    pha,
                    tier,
                });
            }
        }
        // The reference the policy tables pair with: pha, else default, else exact.
        let exact = candidates
            .values()
            .position(|names| names.iter().any(|x| x == "exact"))
            .unwrap();
        let (ref_name, reference) = ["pha", "default"]
            .iter()
            .find_map(|want| {
                policies
                    .iter()
                    .find(|p| p.name == *want)
                    .map(|p| (p.name.clone(), p.index))
            })
            .unwrap_or(("exact".into(), exact));
        // An A/A slot: a separately allocated copy of the reference, timed like any stream and
        // never picked. Its paired ratio to the reference is this run's noise floor.
        let aa = args.get_flag("aa").then(|| {
            inputs.push(inputs[reference].clone());
            inputs.len() - 1
        });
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
            let mut write = |mut row: serde_json::Value, breakdown: Breakdown| -> Result<()> {
                if let (Some(row), serde_json::Value::Object(extra)) =
                    (row.as_object_mut(), breakdown.json())
                {
                    row.extend(extra);
                }
                writeln!(file, "{row}")?;
                Ok(())
            };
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
                    "batch": batch[i],
                });
                write(row, self.breakdown(&inputs[i], self.pha)?)?;
            }
            for p in &policies {
                let mut row = serde_json::json!({
                    "labels": [p.name],
                    "tree": format!("@{}", p.name),
                    "bytes": inputs[p.index].len(),
                    "model_decode_ns": null,
                    "times_ns": times[p.index],
                    "batch": batch[p.index],
                });
                if let Some(t) = p.tier {
                    row["tier_pct"] = t.into();
                }
                write(row, self.breakdown(&inputs[p.index], p.pha)?)?;
            }
            if let Some(i) = aa {
                let pha = policies
                    .iter()
                    .find(|p| p.index == reference)
                    .map_or(self.pha, |p| p.pha);
                let row = serde_json::json!({
                    "labels": ["@aa"],
                    "tree": "@aa",
                    "aa_of": ref_name,
                    "bytes": inputs[i].len(),
                    "model_decode_ns": null,
                    "times_ns": times[i],
                    "batch": batch[i],
                });
                write(row, self.breakdown(&inputs[i], pha)?)?;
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
        if let Some(p) = policies.iter().find(|p| p.name == "default") {
            show("default", p.index);
        }
        show("smallest", winner(min_size));
        show("speed pick", winner(usize::MAX));
        if args.contains_id("presets") {
            self.budgets(&inputs, &times, &policies, (&ref_name, reference), aa, half);
        }
        if let Some(aa) = aa {
            let rounds: Vec<_> = times[reference]
                .iter()
                .zip(&times[aa])
                .map(|(r, s)| r / s)
                .collect();
            println!(
                "\nA/A {ref_name} vs copy {:.3} rounds {:.3}..{:.3} batch {}..{}",
                paired(&times[reference][half..], &times[aa][half..]),
                quantile(&rounds, 0.25),
                quantile(&rounds, 0.75),
                batch.iter().min().unwrap(),
                batch.iter().max().unwrap(),
            );
        }
        Ok(())
    }
}
