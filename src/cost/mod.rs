// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Estimate the wire size and time of a checked byte block with reusable buffers.
//! The target is independent of the host. Compare trees by weighting the number
//! of writes, reads and the transfer time per compressed byte.
//!
//! For data shared across machines, use [`estimate_portable`]. If the writer
//! is known, combine its [`Estimate::encode_ns`] with the portable decode time.
//! For a known reader, [`Model::new`] selects the shared rates for its backend.
//! Use [`Model::estimate_with`] for measured exceptions on that backend.
//!
//! ```
//! use pivco::{ByteEncoder, ByteOptions, histogram, cost::{Model, Target}};
//! let data = b"abbcabbcabbc";
//! let tree = ByteEncoder::fit_tree(data, ByteOptions::pha(), false)?;
//! let cost = Model::new(Target::Avx2).estimate(&tree, &histogram(data), data.len(), true)?;
//! // One write, four reads and one transfer at 1 GB/s.
//! let score_ns = cost.encode_ns() + 4.0 * cost.decode_ns() + cost.bytes() as f64;
//! assert!(score_ns > 0.0);
//! # Ok::<(), pivco::Error>(())
//! ```
//!
//! Size covers the two streams of [`crate::ByteEncoder::encode_block`]. Tree fitting,
//! serialization and container fallback are outside this estimate. Adaptive bitmap
//! sizes are approximate because a histogram loses symbol order. Use the estimates
//! for comparing candidates on similar inputs. Measure close calls on the target.

use alloc::vec::Vec;

use crate::bitmap_rans::{BitmapEstimate, BitmapKind, estimate_node_bitmap};
use crate::error::pivco_ensure;
use crate::tree::{ChildSpec, PivcoNode};
use crate::{MAX_BYTE_BLOCK_SIZE, MAX_SYMBOLS, PivcoTree, Result, vertical};

mod rates;

/// Calibration for a reader and writer using the same SIMD backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Neon,
    Avx2,
    /// Includes VBMI and VBMI2.
    Avx512,
}

impl Target {
    const fn width(self) -> usize {
        match self {
            Self::Neon => 16,
            Self::Avx2 => 32,
            Self::Avx512 => 64,
        }
    }
}

/// Operations on a block. Splits materialize zero, one or two child vectors.
/// Flat operations carry the number of bits per symbol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Block,
    Node,
    Copy,
    Fill,
    Map,
    Pair,
    OneVector,
    TwoVectors,
    SparseMerge,
    RawBitmap,
    Sparse,
    Rans,
    Flat(u8),
    Vertical(u8),
    /// Unpack a horizontal four-bit child during the root merge.
    Fused4,
    Tail,
}

/// Cost of one part of a node, in one direction. Instruction counts are static
/// loop-work proxies. Traffic includes scratch, excluding table loads and overreads.
#[derive(Default, Debug, Clone, Copy)]
pub struct Work {
    pub instructions: usize,
    pub bytes: usize,
    pub working_set: usize,
    pub outside_l1: usize,
    pub ns: f64,
}

/// A row in the cost breakdown. An unused direction is zero.
#[derive(Debug)]
pub struct Step {
    /// Node index in the fitted tree. The root is zero.
    pub node: usize,
    pub op: Op,
    pub rows: usize,
    pub encode: Work,
    pub decode: Work,
}

/// Estimated block size and per-operation costs.
#[derive(Default, Debug)]
pub struct Estimate {
    pub steps: Vec<Step>,
    pub header_bytes: usize,
    /// Includes the final four-byte alignment padding.
    pub body_bytes: usize,
}

impl Estimate {
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.header_bytes + self.body_bytes
    }

    #[must_use]
    pub fn encode_ns(&self) -> f64 {
        self.steps.iter().map(|s| s.encode.ns).sum()
    }

    #[must_use]
    pub fn decode_ns(&self) -> f64 {
        self.steps.iter().map(|s| s.decode.ns).sum()
    }
}

/// Expected cost per block for an equal mix of NEON, AVX2 and AVX-512.
/// The serialized block is shared by all three readers.
#[derive(Clone, Copy, Debug)]
pub struct PortableEstimate {
    pub bytes: usize,
    pub encode_ns: f64,
    pub decode_ns: f64,
}

/// Price a tree before the reader's architecture is known. Each backend
/// walks the same tree with its own cache budget and kernel dispatch rules.
/// The result is independent of the host running the estimator.
///
/// ```
/// use pivco::{ByteEncoder, ByteOptions, cost::estimate_portable, histogram};
/// let data = b"abbcabbcabbc";
/// let tree = ByteEncoder::fit_tree(data, ByteOptions::pha(), false)?;
/// let cost = estimate_portable(&tree, &histogram(data), data.len(), true)?;
/// let score_ns = cost.encode_ns + 4.0 * cost.decode_ns + cost.bytes as f64;
/// assert!(score_ns > 0.0);
/// # Ok::<(), pivco::Error>(())
/// ```
pub fn estimate_portable(
    tree: &PivcoTree,
    counts: &[u64; MAX_SYMBOLS],
    rows: usize,
    pha: bool,
) -> Result<PortableEstimate> {
    let targets = [Target::Neon, Target::Avx2, Target::Avx512];
    let prefix = project(tree, counts, rows)?;
    let mut cost = Estimate::default();
    let (mut encode_ns, mut decode_ns) = (0.0, 0.0);
    for target in targets {
        // Share the projected counts and the allocation for the step breakdown.
        cost = Model::new(target).walk(tree, &prefix, rows, pha, cost.steps);
        encode_ns += cost.encode_ns();
        decode_ns += cost.decode_ns();
    }
    Ok(PortableEstimate {
        bytes: cost.bytes(),
        encode_ns: encode_ns / targets.len() as f64,
        decode_ns: decode_ns / targets.len() as f64,
    })
}

/// Multipliers for a measured operation. A value of 1.0 keeps the default.
/// Apply these only to the backend and kernel version used for calibration.
#[derive(Clone, Copy, Debug)]
pub struct OpScale {
    pub op: Op,
    pub encode: f64,
    pub decode: f64,
}

/// Optional, caller-selected calibration for a specific machine.
#[derive(Clone, Copy, Debug)]
pub struct Calibration<'a> {
    pub target: Target,
    pub scales: &'a [OpScale],
}

/// Target assumptions for a warm block with reusable buffers.
#[derive(Clone, Copy, Debug)]
pub struct Model {
    pub target: Target,
    /// Effective per-core data cache capacity available to the kernel.
    pub l1_bytes: usize,
}

impl Model {
    #[must_use]
    pub const fn new(target: Target) -> Self {
        let l1_bytes = match target {
            Target::Neon => 64 * 1024,
            Target::Avx2 => 32 * 1024,
            Target::Avx512 => 48 * 1024,
        };
        Self { target, l1_bytes }
    }

    /// Project a sample histogram onto a single block. Supply the block's own
    /// histogram for exact node counts. Set `pha` to enable adaptive bitmaps.
    pub fn estimate(
        &self,
        tree: &PivcoTree,
        counts: &[u64; MAX_SYMBOLS],
        rows: usize,
        pha: bool,
    ) -> Result<Estimate> {
        let prefix = project(tree, counts, rows)?;
        Ok(self.walk(tree, &prefix, rows, pha, Vec::new()))
    }

    fn walk(
        self,
        tree: &PivcoTree,
        prefix: &[usize; MAX_SYMBOLS + 1],
        rows: usize,
        pha: bool,
        mut steps: Vec<Step>,
    ) -> Estimate {
        steps.clear();
        let mut walk = Walk {
            model: self,
            tree,
            prefix,
            pha,
            cost: Estimate {
                steps,
                ..Estimate::default()
            },
        };
        walk.add(0, Op::Block, rows, fixed(120), fixed(95));
        walk.visit(0, 0, rows);
        walk.cost.body_bytes = walk.cost.body_bytes.next_multiple_of(4);
        walk.cost
    }

    /// Apply a machine's measured timing ratios to the matching operations.
    /// Unlisted operations use the backend defaults. In case of duplicates
    /// the first match wins. Sizes and work counts are unchanged.
    ///
    /// ```
    /// use pivco::cost::{Calibration, Model, Op, OpScale, Target};
    /// use pivco::{PivcoTree, histogram};
    /// let tree = PivcoTree::from_bytes(&[2, 0, 1, 2, 3])?;
    /// let custom = Calibration {
    ///     target: Target::Neon,
    ///     scales: &[OpScale { op: Op::Flat(2), encode: 1.0, decode: 0.8 }],
    /// };
    /// let model = Model::new(Target::Neon);
    /// let cost = model.estimate_with(&tree, &histogram(&[0, 1, 2, 3]), 8192, false, &custom)?;
    /// # Ok::<(), pivco::Error>(())
    /// ```
    pub fn estimate_with(
        &self,
        tree: &PivcoTree,
        counts: &[u64; MAX_SYMBOLS],
        rows: usize,
        pha: bool,
        calibration: &Calibration<'_>,
    ) -> Result<Estimate> {
        pivco_ensure!(
            self.target == calibration.target,
            "Calibration backend mismatch"
        );
        for scale in calibration.scales {
            pivco_ensure!(
                scale.encode.is_finite()
                    && scale.encode > 0.0
                    && scale.decode.is_finite()
                    && scale.decode > 0.0,
                "Timing multipliers must be positive and finite"
            );
        }
        let mut cost = self.estimate(tree, counts, rows, pha)?;
        for step in &mut cost.steps {
            if let Some(scale) = calibration.scales.iter().find(|s| s.op == step.op) {
                step.encode.ns *= scale.encode;
                step.decode.ns *= scale.decode;
            }
        }
        pivco_ensure!(
            cost.encode_ns().is_finite() && cost.decode_ns().is_finite(),
            "Calibrated time overflow"
        );
        Ok(cost)
    }

    fn step(self, node: usize, op: Op, rows: usize, mut encode: Work, mut decode: Work) -> Step {
        let rates = rates::kernel(self.target, op);
        let (traffic, spill) = rates::memory(self.target);
        for (i, work) in [&mut encode, &mut decode].into_iter().enumerate() {
            work.outside_l1 = work
                .working_set
                .saturating_sub(self.l1_bytes)
                .min(work.bytes);
            work.ns = work.instructions as f64 * rates[i]
                + work.bytes as f64 * traffic[i]
                + work.outside_l1 as f64 * spill[i];
        }
        Step {
            node,
            op,
            rows,
            encode,
            decode,
        }
    }

    // Approximate steady-state instruction budgets per 64 input rows, in
    // NEON / AVX2 / AVX-512 order. Round short loops up to a vector.
    fn kernel(self, rows: usize, per64: [usize; 3], bytes: usize, table: usize) -> Work {
        let width = self.target.width();
        let index = match self.target {
            Target::Neon => 0,
            Target::Avx2 => 1,
            Target::Avx512 => 2,
        };
        Work {
            instructions: (rows.next_multiple_of(width) * per64[index]).div_ceil(64),
            bytes,
            working_set: bytes + table,
            ..NONE
        }
    }
}

const NONE: Work = fixed(0);
const fn fixed(instructions: usize) -> Work {
    Work {
        instructions,
        bytes: 0,
        working_set: 0,
        outside_l1: 0,
        ns: 0.0,
    }
}

fn project(
    tree: &PivcoTree,
    counts: &[u64; MAX_SYMBOLS],
    rows: usize,
) -> Result<[usize; MAX_SYMBOLS + 1]> {
    pivco_ensure!(
        (1..=MAX_BYTE_BLOCK_SIZE).contains(&rows),
        "Invalid block length {rows}"
    );
    let total: u128 = counts.iter().map(|&v| u128::from(v)).sum();
    pivco_ensure!(total > 0, "Empty sample histogram");
    // Round cumulative mass so sibling counts always sum to the parent.
    let mut prefix = [0; MAX_SYMBOLS + 1];
    let mut mass = 0;
    for (i, &sym) in tree.rank_to_sym().iter().enumerate() {
        mass += u128::from(counts[usize::from(sym)]);
        prefix[i + 1] = ((mass * rows as u128 + total / 2) / total) as usize;
    }
    pivco_ensure!(mass == total, "Sample contains symbols missing from tree");
    Ok(prefix)
}

struct Walk<'a> {
    model: Model,
    tree: &'a PivcoTree,
    prefix: &'a [usize; MAX_SYMBOLS + 1],
    pha: bool,
    cost: Estimate,
}

impl Walk<'_> {
    fn add(&mut self, node: usize, op: Op, n: usize, enc: Work, dec: Work) {
        self.cost.steps.push(self.model.step(node, op, n, enc, dec));
    }

    fn fill(&mut self, id: usize, n: usize) {
        self.add(id, Op::Fill, n, NONE, self.model.kernel(n, [6, 4, 3], n, 0));
    }

    fn map(&mut self, n: usize, fused: bool) {
        // A fused root only looks up ranks, with no temporary rank stream.
        let ops = if self.tree.max_sym < 64 {
            [12, 14, 4]
        } else {
            [36, 48, 9]
        };
        self.add(
            0,
            Op::Map,
            n,
            self.model
                .kernel(n, ops, if fused { 0 } else { 2 * n }, 256),
            NONE,
        );
    }

    fn visit(&mut self, id: usize, start: usize, n: usize) {
        if n == 0 {
            return;
        }
        let model = self.model;
        let target = model.target;
        self.add(id, Op::Node, n, fixed(85), fixed(75));
        let (depth, pivot, left, right) = match self.tree.nodes[id] {
            PivcoNode::SingleLeaf { .. } => {
                self.add(id, Op::Pair, n, model.kernel(n, [12, 8, 5], n, 0), NONE);
                return self.fill(id, n);
            }
            PivcoNode::Flat { depth: 8, .. } => {
                let (op, inst) = if self.tree.is_identity_flat8 {
                    (Op::Copy, [10, 6, 4])
                } else {
                    (Op::Map, [36, 48, 9])
                };
                let work = model.kernel(n, inst, 2 * n, 0);
                self.add(id, op, n, work, work);
                self.cost.body_bytes += n;
                return;
            }
            PivcoNode::Flat {
                depth, vertical, ..
            } => {
                if id == 0 {
                    self.map(n, !vertical && target == Target::Neon && n >= 32);
                }
                return self.flat(id, n, usize::from(depth), vertical);
            }
            PivcoNode::Internal {
                tree_depth,
                pivot_rank,
                left_child,
                right_child,
            } => (
                usize::from(tree_depth),
                self.prefix[usize::from(pivot_rank)],
                left_child,
                right_child,
            ),
        };
        let left_rows = pivot - start;
        let right_rows = n - left_rows;
        let left_vector = matches!(left, ChildSpec::Node(_));
        let right_vector = matches!(right, ChildSpec::Node(_));
        let vectors = usize::from(left_vector) + usize::from(right_vector);
        let kept = usize::from(left_vector) * left_rows + usize::from(right_vector) * right_rows;
        let bitmap = n.div_ceil(8);
        let estimate = estimate_node_bitmap(n, right_rows, depth, vectors == 0, self.pha);
        let kind = estimate.kind;
        self.cost.header_bytes += estimate.header_bytes;
        self.cost.body_bytes += estimate.body_bytes;
        if id == 0 {
            self.map(
                n,
                self.tree.has_all_256 && target != Target::Neon && n >= 128,
            );
        }
        let (op, pack, merge) = match vectors {
            0 => (Op::Pair, [20, 11, 6], [16, 12, 4]),
            1 => (Op::OneVector, [52, 46, 10], [38, 42, 8]),
            _ => (Op::TwoVectors, [68, 64, 14], [58, 66, 12]),
        };
        let tables = match (target, vectors) {
            (Target::Avx512, _) | (_, 0) => 0,
            (_, 1) => 2048,
            _ => 12288,
        };
        self.add(
            id,
            op,
            n,
            model.kernel(n, pack, n + kept + bitmap, tables),
            NONE,
        );
        let direct_sparse = kind == BitmapKind::Sparse && id == 0 && vectors == 0;
        self.bitmap(id, n, left_rows.min(right_rows), &estimate, direct_sparse);
        if kind == BitmapKind::Constant && kept == 0 {
            self.fill(id, n);
        }

        // Only the AVX-512 raw root can consume a horizontal Flat4 directly.
        // Check the projected right payload for the required overread slack.
        let flat4_left = matches!(left, ChildSpec::Node(i) if matches!(
            self.tree.nodes[usize::from(i)],
            PivcoNode::Flat { depth: 4, vertical: false, .. }
        ));
        let candidate = id == 0
            && target == Target::Avx512
            && n >= 16384
            && n.is_multiple_of(64)
            && kind == BitmapKind::Raw
            && vectors == 2
            && right_rows <= left_rows
            && flat4_left;
        let first = self.cost.steps.len();
        if let ChildSpec::Node(child) = left {
            self.visit(usize::from(child), start, left_rows);
        }
        let after_left = self.cost.body_bytes;
        let last = self.cost.steps.len();
        if let ChildSpec::Node(child) = right {
            self.visit(usize::from(child), pivot, right_rows);
        }
        if kind == BitmapKind::Constant || direct_sparse {
            return;
        }
        if candidate
            && self.cost.body_bytes.next_multiple_of(4) - after_left >= crate::simd::MERGE_OVERREAD
        {
            for step in &mut self.cost.steps[first..last] {
                step.decode = NONE;
            }
            self.add(
                id,
                Op::Fused4,
                n,
                NONE,
                model.kernel(
                    n,
                    [0, 0, 17],
                    bitmap + n + right_rows + left_rows.div_ceil(2),
                    64,
                ),
            );
            return;
        }
        self.merge(id, n, vectors, kept, op, merge);
    }

    fn merge(
        &mut self,
        id: usize,
        n: usize,
        vectors: usize,
        kept: usize,
        op: Op,
        merge: [usize; 3],
    ) {
        let model = self.model;
        let target = model.target;
        let table = match target {
            Target::Neon => 8192,
            Target::Avx2 => 6144,
            Target::Avx512 => 0,
        };
        let sparse = vectors == 1
            && match target {
                Target::Neon => n >= 64 && kept * 8 < n,
                Target::Avx2 => n >= 256 && kept * 64 < n,
                Target::Avx512 => false,
            };
        let (op, merge) = if sparse {
            (Op::SparseMerge, [21, 15, 0])
        } else {
            (op, merge)
        };
        self.add(
            id,
            op,
            n,
            NONE,
            model.kernel(
                n,
                merge,
                n + kept + n.div_ceil(8),
                if vectors == 0 { 0 } else { table },
            ),
        );
        if target != Target::Avx512 && !n.is_multiple_of(8) {
            self.add(id, Op::Tail, n % 8, NONE, fixed(8 * (n % 8)));
        }
    }

    fn bitmap(
        &mut self,
        id: usize,
        n: usize,
        minor: usize,
        estimate: &BitmapEstimate,
        direct_sparse: bool,
    ) {
        let model = self.model;
        let bitmap = n.div_ceil(8);
        let payload = estimate.body_bytes;
        match estimate.kind {
            BitmapKind::Constant => {}
            BitmapKind::Raw => self.add(
                id,
                Op::RawBitmap,
                n,
                model.kernel(bitmap, [10, 6, 4], 2 * bitmap, 0),
                NONE,
            ),
            BitmapKind::Sparse => {
                let mut enc = model.kernel(n, [5, 5, 5], bitmap + payload, 0);
                enc.instructions += minor * 6;
                let dst = if direct_sparse {
                    self.fill(id, n);
                    minor
                } else {
                    bitmap
                };
                self.add(
                    id,
                    Op::Sparse,
                    n,
                    enc,
                    Work {
                        bytes: payload + dst,
                        working_set: payload + if direct_sparse { n } else { bitmap },
                        ..fixed(12 + minor * 8)
                    },
                );
            }
            BitmapKind::Rans => {
                // 32 interleaved states. One packed 2048-entry u32 table on decode.
                let groups = bitmap.div_ceil(32);
                let mut enc =
                    model.kernel(groups * 32, [530, 320, 210], 2 * bitmap + payload, 4096);
                let mut dec = model.kernel(groups * 32, [360, 148, 90], bitmap + payload, 8192);
                enc.instructions += 420;
                dec.instructions += 130;
                self.add(id, Op::Rans, n, enc, dec);
            }
        }
    }

    fn flat(&mut self, id: usize, n: usize, d: usize, vertical: bool) {
        let model = self.model;
        self.cost.body_bytes += (n * d).div_ceil(8);
        let tile = 64 * vertical::rows(d);
        let full = if vertical { n / tile * tile } else { 0 };
        if full > 0 {
            let bytes = full + full * d / 8;
            let op = Op::Vertical(d as u8);
            let mut pack = model.kernel(full, [21, 12, 7], bytes, 0);
            // AVX2 budgets per 64 rows, estimated from instruction counts
            // on matched splits with a single vertical child of width 2..=7.
            let avx2 = [9, 14, 8, 20, 32, 90][d - 2];
            let mut unpack = model.kernel(full, [22, avx2, 7], bytes, 1 << d);
            pack.instructions += 40;
            unpack.instructions += 50;
            self.add(id, op, full, pack, unpack);
        }
        let rest = n - full;
        if rest == 0 {
            return;
        }
        let bytes = rest + (rest * d).div_ceil(8);
        let (pack, unpack) = match d {
            2 => ([24, 16, 9], [24, 18, 7]),
            3 => ([36, 25, 12], [40, 30, 7]),
            4 => ([18, 12, 7], [16, 12, 5]),
            5 => ([46, 32, 15], [42, 35, 7]),
            6 => ([42, 30, 15], [40, 38, 7]),
            _ => ([56, 42, 15], [57, 65, 9]),
        };
        let dec = model.kernel(rest, unpack, bytes, 1 << d);
        self.add(
            id,
            Op::Flat(d as u8),
            rest,
            model.kernel(rest, pack, bytes, 0),
            dec,
        );
        let enc_tail = rest % model.target.width();
        let dec_tail = if model.target == Target::Avx512 {
            0
        } else {
            rest % 8
        };
        if enc_tail + dec_tail != 0 {
            self.add(
                id,
                Op::Tail,
                enc_tail.max(dec_tail),
                fixed(7 * enc_tail),
                fixed(9 * dec_tail),
            );
        }
    }
}

// Internal interface to the unpublished pivco-oracle workspace binary.
#[cfg(feature = "oracle")]
#[doc(hidden)]
pub mod oracle;
