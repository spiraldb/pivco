// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::hint::black_box;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use clap::ArgMatches;
use pivco::cost::oracle::raw_decode_ns;
use pivco::cost::{Op, Target};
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

/// Segmented encoder presets that `--presets` can time next to the single-tree candidates, with
/// their bitmap family: `true` codes adaptive bitmaps (pha), `false` does not (ph). A run only
/// times presets of its own `--mode` family, so its pool, floor and reference stay in one family.
pub(super) const PRESETS: [(&str, bool); 5] = [
    ("ph", false),
    ("fast", false),
    ("pha", true),
    ("fast-pha", true),
    ("pha-exact", true),
];

/// Options for a [`PRESETS`] name. Each keeps its own segmentation and bitmap mode; only the
/// block size comes from the command line.
fn preset(name: &str) -> Option<ByteOptions> {
    Some(match name {
        "ph" => ByteOptions::ph(),
        "fast" => ByteOptions::fast(),
        "pha" => ByteOptions::pha(),
        "fast-pha" => ByteOptions::fast().with_pha(true),
        "pha-exact" => ByteOptions::pha().with_joint_effort(JointEffort::Exact),
        _ => return None,
    })
}

/// A segmented encoder policy and the slot of its stream in the timed schedule.
struct Policy {
    name: String,
    index: usize,
    /// The size-budget tolerance in percent, for a [`SizeBudget`] mode.
    tier: Option<u32>,
    /// Fastest of two encodes of the whole column.
    encode_ns: f64,
}

/// The [`SizeBudget`] modes `--size-budgets` can time, by CLI value and row name. Row names
/// start with `budget-` where a preset already uses the word.
pub(super) const SIZE_BUDGETS: [(&str, &str, SizeBudget); 4] = [
    ("xsmall", "xsmall", SizeBudget::XSmall),
    ("small", "small", SizeBudget::Small),
    ("regular", "regular", SizeBudget::Regular),
    ("fast", "budget-fast", SizeBudget::Fast),
];

/// Run `encode` twice and keep the output of the faster run with its time in nanoseconds.
fn timed<T>(mut encode: impl FnMut() -> Result<T>) -> Result<(T, f64)> {
    let mut best: Option<(T, f64)> = None;
    for _ in 0..2 {
        let now = Instant::now();
        let out = encode()?;
        let ns = now.elapsed().as_nanos() as f64;
        if best.as_ref().is_none_or(|(_, b)| ns < *b) {
            best = Some((out, ns));
        }
    }
    Ok(best.unwrap())
}

/// Median over rounds of `reference[r] / stream[r]`: a speedup that cancels drift shared by both
/// streams within a round.
fn paired(reference: &[f64], stream: &[f64]) -> f64 {
    let ratios: Vec<_> = reference.iter().zip(stream).map(|(r, s)| r / s).collect();
    median(&ratios)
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
    /// Every block in stream order, raw blocks included, at its actual length.
    column_ns: f64,
    /// Coded blocks only, as the sum of `steps`.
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
            "column_ns": self.column_ns,
            "model_ns": self.model_ns,
            "steps": steps,
            "ops": self.ops,
            "trees_used": self.trees_used,
            "raw_blocks": self.raw_blocks,
            "root": self.root,
        })
    }
}

/// FNV-1a over the running binary, so rows from different builds cannot be mixed by accident.
fn build_id() -> Result<String> {
    let exe = fs::read(std::env::current_exe()?)?;
    let hash = exe.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    Ok(format!("{hash:016x}"))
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
                        Some(name)
                            if !name.is_empty()
                                && !name.starts_with('@')
                                && !matches!(name, "fast" | "exact" | "default")
                                && preset(name).is_none() =>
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
        let policies = self.policies(args, &mut inputs, &mut decoded)?;
        // The reference the preset table pairs with: the family's base preset, else the
        // default encoder, else Exact.
        let exact = candidates
            .values()
            .position(|names| names.iter().any(|x| x == "exact"))
            .unwrap();
        let base_name = if self.pha { "pha" } else { "ph" };
        let reference = [base_name, "default"]
            .iter()
            .find_map(|want| policies.iter().find(|p| p.name == *want))
            .map_or(("exact", exact), |p| (p.name.as_str(), p.index));
        // An A/A slot: a separately allocated copy of the reference, timed like any stream and
        // never picked. Its paired ratio to the reference is this run's noise floor.
        let aa = args.get_flag("aa").then(|| {
            inputs.push(inputs[reference.1].clone());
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
        if let Some(file) = super::output(args)? {
            let aa = aa.map(|i| (i, reference.0));
            self.write_rows(file, &candidates, &policies, aa, &inputs, &times, &batch)?;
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
            self.tiers(&inputs, &times, &policies, reference, aa, half);
        }
        if let Some(aa) = aa {
            let (name, reference) = reference;
            let rounds: Vec<_> = times[reference]
                .iter()
                .zip(&times[aa])
                .map(|(r, s)| r / s)
                .collect();
            println!(
                "\nA/A {name} vs copy {:.3} rounds {:.3}..{:.3} batch {}..{}",
                paired(&times[reference][half..], &times[aa][half..]),
                quantile(&rounds, 0.25),
                quantile(&rounds, 0.75),
                batch.iter().min().unwrap(),
                batch.iter().max().unwrap(),
            );
        }
        Ok(())
    }

    /// Encode the default encoder (`--include-default`) and the requested presets of this run's
    /// family, check their round trips and give each a schedule slot. A stream whose bytes
    /// already occur in the schedule shares that slot.
    fn policies(
        &self,
        args: &ArgMatches,
        inputs: &mut Vec<Vec<u8>>,
        decoded: &mut [u8],
    ) -> Result<Vec<Policy>> {
        let mut requested = Vec::new();
        if args.get_flag("include-default") {
            requested.push(("default", ByteOptions::default().with_pha(self.pha)));
        }
        if args.contains_id("presets") {
            let named: Vec<&str> = args
                .get_many::<String>("presets")
                .into_iter()
                .flatten()
                .map(String::as_str)
                .collect();
            for &(name, pha) in &PRESETS {
                if named.contains(&name) && pha != self.pha {
                    return Err(format!(
                        "preset {name} is outside the --mode {} family",
                        if self.pha { "pha" } else { "ph" }
                    )
                    .into());
                }
                if pha == self.pha && (named.is_empty() || named.contains(&name)) {
                    requested.push((name, preset(name).unwrap()));
                }
            }
        }
        let mut policies: Vec<Policy> = Vec::new();
        for (name, opts) in requested {
            let opts = opts.with_block_size(self.block);
            let (buf, encode_ns) = timed(|| Ok(compress_bytes(&self.input, opts)?))?;
            verify_decode(&self.input, decoded, |out| decompress_bytes_into(&buf, out))?;
            let index = inputs
                .iter()
                .position(|other| *other == buf)
                .unwrap_or_else(|| {
                    inputs.push(buf);
                    inputs.len() - 1
                });
            policies.push(Policy {
                name: name.into(),
                index,
                tier: None,
                encode_ns,
            });
        }
        if args.contains_id("size-budgets") {
            self.size_budget_modes(args, inputs, decoded, &mut policies)?;
        }
        Ok(policies)
    }

    /// Encode each requested [`SizeBudget`] mode from the family's base preset, modelled for the
    /// measured backend, and give it its own slot so it never stands in for a pool stream.
    fn size_budget_modes(
        &self,
        args: &ArgMatches,
        inputs: &mut Vec<Vec<u8>>,
        decoded: &mut [u8],
        policies: &mut Vec<Policy>,
    ) -> Result<()> {
        if !policies.iter().any(|p| p.name != "default") {
            return Err(
                "--size-budgets needs the family's presets: the encoder floor is \
                 the smallest of them"
                    .into(),
            );
        }
        let named: Vec<&str> = args
            .get_many::<String>("size-budgets")
            .into_iter()
            .flatten()
            .map(String::as_str)
            .collect();
        let base = if self.pha {
            ByteOptions::pha()
        } else {
            ByteOptions::ph()
        }
        .with_block_size(self.block);
        for &(value, name, budget) in &SIZE_BUDGETS {
            if !named.is_empty() && !named.contains(&value) {
                continue;
            }
            let ((buf, choice), encode_ns) = timed(|| {
                let mut buf = Vec::new();
                let choice = compress_bytes_budgeted_into(
                    &self.input,
                    base,
                    budget,
                    self.model.target,
                    &mut buf,
                )?;
                Ok((buf, choice))
            })?;
            if choice.options.pha_enabled != self.pha {
                return Err(format!("size-budget mode {name} left the base family").into());
            }
            verify_decode(&self.input, decoded, |out| decompress_bytes_into(&buf, out))?;
            inputs.push(buf);
            policies.push(Policy {
                name: name.into(),
                index: inputs.len() - 1,
                tier: Some(budget.percent()),
                encode_ns,
            });
        }
        Ok(())
    }

    fn breakdown(&self, buf: &[u8]) -> Result<Breakdown> {
        let mut trees = Vec::new();
        let view = BytesView::parse(buf, &mut trees)?;
        let mut cache = BTreeMap::new();
        let mut distinct = BTreeSet::new();
        let mut out = Breakdown::default();
        for b in 0..view.num_blocks() {
            if view.block_is_raw(b) {
                out.raw_blocks += 1;
                out.column_ns += raw_decode_ns(self.model, view.block_len(b))?;
                continue;
            }
            let tree = view.block_tree(b);
            // The parsed trees stay in place. Serialize each used tree only once,
            // preserving the distinct-wire count even if two slots are identical.
            let labels = cache.entry(std::ptr::from_ref(tree)).or_insert_with(|| {
                distinct.insert(tree.to_bytes());
                contexts(tree)
            });
            out.root.get_or_insert_with(|| labels[0].clone());
            let estimate = self.model.estimate_block(&view, b)?;
            out.column_ns += estimate.decode_ns();
            let mut vertical = None;
            for step in &estimate.steps {
                // The model emits complete vertical tiles before any horizontal
                // remainder at the same node. A short block may have only the latter.
                if matches!(step.op, Op::Vertical(_)) {
                    vertical = Some(step.node);
                }
                let work = step.decode;
                if work.ns == 0. {
                    continue;
                }
                let mut op = op_name(step.op);
                if matches!(step.op, Op::Flat(_)) && vertical == Some(step.node) {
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
        out.trees_used = distinct.len();
        Ok(out)
    }

    /// One JSON object per timed stream. Every row names the family, backend, block size and
    /// build it was measured with.
    #[expect(
        clippy::too_many_arguments,
        reason = "each schedule slice is indexed by the same stream slot"
    )]
    fn write_rows(
        &self,
        mut file: impl Write,
        candidates: &Candidates,
        policies: &[Policy],
        aa: Option<(usize, &str)>,
        inputs: &[Vec<u8>],
        times: &[Vec<f64>],
        batch: &[usize],
    ) -> Result<()> {
        let identity = serde_json::json!({
            "mode": if self.pha { "pha" } else { "ph" },
            "backend": match self.model.target {
                Target::Avx512 => "avx512",
                Target::Avx2 => "avx2",
                Target::Neon => "neon",
            },
            "block": self.block,
            "input_bytes": self.input.len(),
            "build": build_id()?,
        });
        // A preset may share a candidate slot, and A/A copies the reference
        // bytes. Keep only those breakdowns which can recur across rows.
        let mut shared = BTreeMap::new();
        for i in policies.iter().map(|p| p.index).chain(aa.map(|(i, _)| i)) {
            let buf = inputs[i].as_slice();
            if let std::collections::btree_map::Entry::Vacant(slot) = shared.entry(buf) {
                slot.insert(self.breakdown(buf)?);
            }
        }
        let mut write = |mut row: serde_json::Value, i: usize| -> Result<()> {
            let buf = inputs[i].as_slice();
            let extra = match shared.get(buf) {
                Some(breakdown) => breakdown.json(),
                None => self.breakdown(buf)?.json(),
            };
            if let (Some(row), Some(identity), serde_json::Value::Object(extra)) =
                (row.as_object_mut(), identity.as_object(), extra)
            {
                row.extend(identity.clone());
                row.extend(extra);
            }
            writeln!(file, "{row}")?;
            Ok(())
        };
        let counts = histogram(&self.input);
        for (i, (wire, labels)) in candidates.iter().enumerate() {
            let tree = PivcoTree::from_bytes(&unhex(wire)?)?;
            let model =
                self.model
                    .estimate(&tree, &counts, self.input.len().min(self.block), self.pha)?;
            write(
                serde_json::json!({
                    "labels": labels,
                    "tree": wire,
                    "bytes": inputs[i].len(),
                    "model_decode_ns": model.decode_ns(),
                    "times_ns": times[i],
                    "batch": batch[i],
                }),
                i,
            )?;
        }
        for p in policies {
            let mut row = serde_json::json!({
                "labels": [p.name],
                "tree": format!("@{}", p.name),
                "bytes": inputs[p.index].len(),
                "model_decode_ns": null,
                "times_ns": times[p.index],
                "batch": batch[p.index],
                "encode_ns": p.encode_ns,
            });
            if let Some(t) = p.tier {
                row["tier_pct"] = t.into();
            }
            write(row, p.index)?;
        }
        if let Some((i, of)) = aa {
            write(
                serde_json::json!({
                    "labels": ["@aa"],
                    "tree": "@aa",
                    "aa_of": of,
                    "bytes": inputs[i].len(),
                    "model_decode_ns": null,
                    "times_ns": times[i],
                    "batch": batch[i],
                }),
                i,
            )?;
        }
        file.flush()?;
        Ok(())
    }

    /// Print the fastest stream within +1/+5/+20/+50% of the smallest timed stream, and each
    /// policy's gap to the fastest stream no larger than itself. Every stream is in this run's
    /// family. Picks use the screening rounds; speeds are reported on the rest, paired within
    /// each round with the reference.
    fn tiers(
        &self,
        inputs: &[Vec<u8>],
        times: &[Vec<f64>],
        policies: &[Policy],
        (name, reference): (&str, usize),
        aa: Option<usize>,
        half: usize,
    ) {
        // Size-budget modes are judged against the pool and the A/A copy is only timed: neither
        // is picked or sets the floor.
        let modes: Vec<&Policy> = policies.iter().filter(|p| p.tier.is_some()).collect();
        let pool: Vec<_> = (0..inputs.len())
            .filter(|&i| Some(i) != aa && !modes.iter().any(|p| p.index == i))
            .collect();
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
        println!(
            "\n{} family, floor {floor} bytes, ref {name}",
            if self.pha { "pha" } else { "ph" }
        );
        let line = |label: &str, i: usize, gap: String| {
            println!(
                "{label:<12} {:>11.4} {:>12.3} {:>9.3} {gap:>6}",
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
        for p in policies.iter().filter(|p| p.tier.is_none()) {
            let gap = paired(report(p.index), report(pick(inputs[p.index].len())));
            line(&p.name, p.index, format!("{gap:.3}"));
        }
        if modes.is_empty() {
            return;
        }
        // The smallest stream the family's presets build, never a mode or the default.
        let encoder_floor = policies
            .iter()
            .filter(|p| p.tier.is_none() && p.name != "default")
            .map(|p| inputs[p.index].len())
            .min()
            .unwrap();
        println!(
            "{:<12} {:>5} {:>11} {:>12} {:>16} {:>10} {:>13}",
            "Mode",
            "Tier",
            "Bytes/floor",
            "Decode GB/s",
            "x vs pool best",
            "Pool limit",
            "Encoder limit"
        );
        let yes = |ok: bool| if ok { "yes" } else { "no" };
        for p in modes {
            let t = p.tier.unwrap() as usize;
            let cap = floor * (100 + t) / 100;
            let bytes = inputs[p.index].len();
            println!(
                "{:<12} {:>5} {:>11.4} {:>12.3} {:>16.3} {:>10} {:>13}",
                p.name,
                format!("+{t}%"),
                bytes as f64 / floor as f64,
                self.input.len() as f64 / median(report(p.index)),
                paired(report(pick(cap)), report(p.index)),
                yes(bytes <= cap),
                yes(bytes <= encoder_floor * (100 + t) / 100),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Column, MAX_BATCH, PRESETS, batch_for, contexts, preset, verify_decode};
    use pivco::cost::oracle::raw_decode_ns;
    use pivco::cost::{Model, Target};
    use pivco::{ByteOptions, BytesView, JointEffort, PivcoTree, compress_bytes, histogram};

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
        let breakdown = column.breakdown(&buf).unwrap();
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
        let expected = raw_decode_ns(model, 4096).unwrap() + tail.decode_ns();
        let column = Column::new(input, model, 4096, true).unwrap();
        let breakdown = column.breakdown(&buf).unwrap();
        assert_eq!(breakdown.column_ns.to_bits(), expected.to_bits());
        assert!(breakdown.model_ns < breakdown.column_ns);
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
        expected += raw_decode_ns(model, 4).unwrap();
        // The column's own block size differs from the stream's.
        let column = Column::new(input, model, 4096, true).unwrap();
        let breakdown = column.breakdown(&buf).unwrap();
        assert_eq!(breakdown.column_ns.to_bits(), expected.to_bits());
    }

    #[test]
    fn breakdown_follows_the_encoded_bitmap_marker() {
        // The same tree and histogram can use either a sparse or raw bitmap.
        let mut input = vec![0; 4096];
        input[17] = 1;
        let tree = PivcoTree::from_bytes(&[1, 0, 0, 0, 1]).unwrap();
        let column = Column::new(
            input,
            pivco::cost::Model::new(pivco::cost::Target::Avx2),
            4096,
            true,
        )
        .unwrap();
        for (pha, expected, absent) in [(true, "Sparse", "Pair"), (false, "Pair", "Sparse")] {
            let mut buf = Vec::new();
            pivco::ByteEncoder::new()
                .compress_with_tree_into(
                    &column.input,
                    &tree,
                    super::options(false, 4096, pha),
                    &mut buf,
                )
                .unwrap();
            let breakdown = column.breakdown(&buf).unwrap();
            assert!(breakdown.ops.contains_key(expected), "{:?}", breakdown.ops);
            assert!(!breakdown.ops.contains_key(absent));
        }
    }

    #[test]
    fn breakdown_marks_tails_only_after_full_vertical_tiles_in_the_same_block() {
        // First block has four 256-code tiles and a tail. The final block is
        // entirely horizontal, even though it shares the same vertical tree.
        let input = [0, 1, 2, 3].repeat(280);
        let tree = PivcoTree::from_bytes(&[0x12, 0, 1, 2, 3]).unwrap();
        let column = Column::new(
            input,
            pivco::cost::Model::new(pivco::cost::Target::Avx2),
            1056,
            false,
        )
        .unwrap();
        let mut buf = Vec::new();
        pivco::ByteEncoder::new()
            .compress_with_tree_into(
                &column.input,
                &tree,
                super::options(false, 1056, false),
                &mut buf,
            )
            .unwrap();
        let breakdown = column.breakdown(&buf).unwrap();
        assert_eq!(breakdown.trees_used, 1);
        for op in ["V2", "H2tail", "H2"] {
            assert!(breakdown.ops.contains_key(op), "{:?}", breakdown.ops);
        }
    }

    #[test]
    fn presets_are_the_library_presets_in_their_family() {
        let expected = [
            ByteOptions::ph(),
            ByteOptions::fast(),
            ByteOptions::pha(),
            ByteOptions::fast().with_pha(true),
            ByteOptions::pha().with_joint_effort(JointEffort::Exact),
        ];
        for (&(name, pha), want) in PRESETS.iter().zip(expected) {
            let opts = preset(name).unwrap();
            assert_eq!(opts, want, "{name}");
            assert_eq!(opts.pha_enabled, pha, "{name}");
        }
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
