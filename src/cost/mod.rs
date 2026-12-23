// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Estimate the wire size and time of a checked byte block with reusable buffers.
//! The target is independent of the host. Compare trees by weighting the number
//! of writes, reads and the transfer time per compressed byte.
//!
//! Measured decode times are the reference: a good model orders trees the way
//! timings of the real decoder do. The rates were fitted to measured block
//! timings, so a kernel change makes them stale until they are refitted.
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
//! [`Model::with_scales`] multiplies the time of selected operations, for example by
//! ratios measured on the reader. The oracle search prices trees with the same model.
//!
//! Size covers the two streams of [`crate::ByteEncoder::encode_block`]. Tree fitting,
//! serialization and container fallback are outside the histogram projection. Use
//! [`Model::estimate_block`] on an encoded stream to include raw fallback and the
//! encoder's actual bitmap choices. Measure close calls on the target.

use alloc::vec::Vec;

use crate::bitmap_rans::{BitmapEstimate, BitmapKind, estimate_node_bitmap};
use crate::codec::node_wire::{EncodedBitmap, ParsedNode, parse_internal_node_traced};
use crate::codec::verify_zero_tail_pad;
use crate::error::pivco_ensure;
use crate::tree::{ChildSpec, PivcoNode};
use crate::{ByteBlock, BytesView};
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
    /// The target the byte decoder dispatches to on this host.
    ///
    /// On `x86_64` this is [`Self::Avx512`] when the CPU has every feature the AVX-512 kernels
    /// use, and [`Self::Avx2`] otherwise. It reads the same feature check as the decoder, with or
    /// without `std`, so it also follows any switch that makes the decoder run the AVX2 kernels on
    /// an AVX-512 CPU. On `aarch64` it is [`Self::Neon`]. Hosts whose decoder runs scalar
    /// kernels, which have no calibration of their own, get [`Self::Avx2`] on `x86_64` and
    /// [`Self::Neon`] on `aarch64`; every other architecture gets [`Self::Avx2`].
    ///
    /// Anything chosen with a model built from it can differ between hosts. Pass an explicit
    /// target where the result must not depend on the host.
    #[must_use]
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::x86::features().avx512 {
                Self::Avx512
            } else {
                Self::Avx2
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self::Neon
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self::Avx2
        }
    }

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

impl Op {
    // Dense index into `Scales`. Flat and vertical widths are 2..=7.
    fn slot(self) -> usize {
        let width = |d: u8| usize::from(d.clamp(2, 7)) - 2;
        match self {
            Self::Block => 0,
            Self::Node => 1,
            Self::Copy => 2,
            Self::Fill => 3,
            Self::Map => 4,
            Self::Pair => 5,
            Self::OneVector => 6,
            Self::TwoVectors => 7,
            Self::SparseMerge => 8,
            Self::RawBitmap => 9,
            Self::Sparse => 10,
            Self::Rans => 11,
            Self::Fused4 => 12,
            Self::Tail => 13,
            Self::Flat(d) => 14 + width(d),
            Self::Vertical(d) => 20 + width(d),
        }
    }
}

/// Timing multipliers for one operation. A value of 1.0 keeps the default.
///
/// A multiplier scales the whole time of each step of this operation in its direction:
/// the kernel, memory traffic and cache spill terms alike. Sizes and work counts are
/// unchanged. Apply scales only to the target and kernel version they were measured on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpScale {
    pub op: Op,
    pub encode: f64,
    pub decode: f64,
}

impl OpScale {
    /// Largest accepted multiplier. Its inverse is the smallest.
    pub const MAX: f64 = 1024.0;
}

const SCALE_SLOTS: usize = 26;

/// Encode and decode multipliers per operation slot. Single precision keeps the
/// model small enough to pass by value.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Scales([[f32; 2]; SCALE_SLOTS]);

impl Scales {
    const IDENTITY: Self = Self([[1.0; 2]; SCALE_SLOTS]);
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

/// Target assumptions for a warm block with reusable buffers.
#[derive(Clone, Copy, Debug)]
pub struct Model {
    pub target: Target,
    /// Effective per-core data cache capacity available to the kernel.
    pub l1_bytes: usize,
    scales: Scales,
}

impl Model {
    #[must_use]
    pub const fn new(target: Target) -> Self {
        let l1_bytes = match target {
            Target::Neon => 64 * 1024,
            Target::Avx2 => 32 * 1024,
            Target::Avx512 => 48 * 1024,
        };
        Self {
            target,
            l1_bytes,
            scales: Scales::IDENTITY,
        }
    }

    /// Multiply the time of the listed operations, replacing any earlier scales.
    /// Unlisted operations keep the target's defaults, so an empty list restores them.
    /// [`Self::estimate`] and the oracle search both price steps with these scales.
    ///
    /// Each multiplier must be within `1 / OpScale::MAX ..= OpScale::MAX` and is kept to
    /// single precision. Flat and vertical operations take widths 2 to 7, and an
    /// operation may be listed once.
    ///
    /// ```
    /// use pivco::cost::{Model, Op, OpScale, Target};
    /// use pivco::{PivcoTree, histogram};
    /// let tree = PivcoTree::from_bytes(&[2, 0, 1, 2, 3])?;
    /// let counts = histogram(&[0, 1, 2, 3]);
    /// let model = Model::new(Target::Neon);
    /// let faster = model.with_scales(&[OpScale { op: Op::Flat(2), encode: 1.0, decode: 0.8 }])?;
    /// let base = model.estimate(&tree, &counts, 8192, false)?;
    /// let scaled = faster.estimate(&tree, &counts, 8192, false)?;
    /// assert!(scaled.decode_ns() < base.decode_ns());
    /// assert_eq!(scaled.bytes(), base.bytes());
    /// # Ok::<(), pivco::Error>(())
    /// ```
    pub fn with_scales(mut self, scales: &[OpScale]) -> Result<Self> {
        let valid = |m: f64| (1.0 / OpScale::MAX..=OpScale::MAX).contains(&m);
        self.scales = Scales::IDENTITY;
        let mut seen = [false; SCALE_SLOTS];
        for scale in scales {
            pivco_ensure!(
                valid(scale.encode) && valid(scale.decode),
                "Timing multipliers for {:?} must be within 1/{max}..={max}",
                scale.op,
                max = OpScale::MAX
            );
            if let Op::Flat(d) | Op::Vertical(d) = scale.op {
                pivco_ensure!((2..=7).contains(&d), "No {:?} operation", scale.op);
            }
            let slot = scale.op.slot();
            pivco_ensure!(!seen[slot], "{:?} is scaled twice", scale.op);
            seen[slot] = true;
            self.scales.0[slot] = [scale.encode as f32, scale.decode as f32];
        }
        Ok(self)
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
        self.walk(
            tree,
            rows,
            &Source::Projected {
                prefix: &prefix,
                pha,
            },
        )
    }

    /// Price one stored block, including raw fallback, without decoding it.
    /// Unlike [`Self::estimate`], this uses the actual bitmap markers, routing
    /// counts and payload sizes. It checks framing only. Use the decoder to validate bitmap contents.
    ///
    /// # Errors
    /// Returns an error for an invalid index or inconsistent block framing.
    pub fn estimate_block(&self, view: &BytesView<'_>, block: usize) -> Result<Estimate> {
        pivco_ensure!(block < view.num_blocks(), "Invalid block index {block}");
        let rows = view.block_len(block);
        let wire = view.block(block);
        if view.block_is_raw(block) {
            return Ok(Estimate {
                header_bytes: 0,
                body_bytes: wire.body.len(),
                steps: self.raw_steps(rows).into(),
            });
        }
        self.walk(view.block_tree(block), rows, &Source::Encoded(wire))
    }

    fn walk(&self, tree: &PivcoTree, rows: usize, source: &Source<'_>) -> Result<Estimate> {
        let mut walk = Walk {
            model: *self,
            tree,
            cost: Estimate::default(),
        };
        walk.add(0, Op::Block, rows, fixed(120), fixed(95));
        walk.visit(0, 0, rows, source)?;
        if let Source::Encoded(wire) = source {
            pivco_ensure!(
                walk.cost.header_bytes == wire.headers.len(),
                "Trailing PIVCO node headers"
            );
            verify_zero_tail_pad(wire.body, walk.cost.body_bytes)?;
        }
        walk.cost.body_bytes = walk.cost.body_bytes.next_multiple_of(4);
        Ok(walk.cost)
    }

    fn raw_steps(&self, rows: usize) -> [Step; 2] {
        let copy = self.kernel(rows, [10, 6, 4], 2 * rows, 0);
        [
            self.step(0, Op::Block, rows, NONE, fixed(95)),
            self.step(0, Op::Copy, rows, NONE, copy),
        ]
    }

    /// Modeled decode time of a block of `rows` bytes stored raw: the block overhead and the
    /// copy an identity `Flat8` root would do.
    pub(crate) fn raw_decode_ns(&self, rows: usize) -> f64 {
        self.raw_steps(rows).iter().map(|s| s.decode.ns).sum()
    }

    fn step(&self, node: usize, op: Op, rows: usize, mut encode: Work, mut decode: Work) -> Step {
        let rates = rates::kernel(self.target, op);
        let (traffic, spill) = rates::memory(self.target);
        let scale = self.scales.0[op.slot()];
        for (i, work) in [&mut encode, &mut decode].into_iter().enumerate() {
            work.outside_l1 = work
                .working_set
                .saturating_sub(self.l1_bytes)
                .min(work.bytes);
            work.ns = (work.instructions as f64 * rates[i]
                + work.bytes as f64 * traffic[i]
                + work.outside_l1 as f64 * spill[i])
                * f64::from(scale[i]);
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
    fn kernel(&self, rows: usize, per64: [usize; 3], bytes: usize, table: usize) -> Work {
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

enum Source<'a> {
    Projected {
        prefix: &'a [usize; MAX_SYMBOLS + 1],
        pha: bool,
    },
    Encoded(ByteBlock<'a>),
}

/// Reuse the checked decoder's framing parser without materializing any bitmaps.
fn stored_split(
    wire: ByteBlock<'_>,
    cost: &Estimate,
    n: usize,
    pair: bool,
) -> Result<(usize, BitmapEstimate)> {
    let (mut h, mut b) = (cost.header_bytes, cost.body_bytes);
    let parsed =
        parse_internal_node_traced(pair, n, wire.headers, &mut h, wire.body, &mut b, &mut ())?;
    let (right, kind) = match parsed {
        ParsedNode::AllZero => (0, BitmapKind::Constant),
        ParsedNode::AllOne => (n, BitmapKind::Constant),
        ParsedNode::Coded { n_right, bm } => {
            // Leaf pairs omit the split count. Only a sparse pair needs its
            // minority size, which is explicit in the index stream.
            let right = usize::from(n_right);
            match bm {
                EncodedBitmap::Raw(_) => (right, BitmapKind::Raw),
                EncodedBitmap::Rans { .. } => (right, BitmapKind::Rans),
                EncodedBitmap::Sparse { idx_bytes, invert } => {
                    let count = idx_bytes.len() / 2;
                    (if invert { n - count } else { count }, BitmapKind::Sparse)
                }
            }
        }
    };
    Ok((
        right,
        BitmapEstimate {
            kind,
            header_bytes: h - cost.header_bytes,
            body_bytes: b - cost.body_bytes,
        },
    ))
}

struct Walk<'a> {
    model: Model,
    tree: &'a PivcoTree,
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

    fn visit(&mut self, id: usize, start: usize, n: usize, source: &Source<'_>) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let model = self.model;
        let target = model.target;
        self.add(id, Op::Node, n, fixed(85), fixed(75));
        let (depth, pivot_rank, left, right) = match self.tree.nodes[id] {
            PivcoNode::SingleLeaf { .. } => {
                self.add(id, Op::Pair, n, model.kernel(n, [12, 8, 5], n, 0), NONE);
                self.fill(id, n);
                return Ok(());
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
                return Ok(());
            }
            PivcoNode::Flat {
                depth, vertical, ..
            } => {
                if id == 0 {
                    self.map(n, !vertical && target == Target::Neon && n >= 32);
                }
                self.flat(id, n, usize::from(depth), vertical);
                return Ok(());
            }
            PivcoNode::Internal {
                tree_depth,
                pivot_rank,
                left_child,
                right_child,
            } => (
                usize::from(tree_depth),
                usize::from(pivot_rank),
                left_child,
                right_child,
            ),
        };
        let left_vector = matches!(left, ChildSpec::Node(_));
        let right_vector = matches!(right, ChildSpec::Node(_));
        let vectors = usize::from(left_vector) + usize::from(right_vector);
        let (right_rows, estimate) = match source {
            Source::Projected { prefix, pha } => {
                let right = n - (prefix[pivot_rank] - start);
                (
                    right,
                    estimate_node_bitmap(n, right, depth, vectors == 0, *pha),
                )
            }
            Source::Encoded(wire) => stored_split(*wire, &self.cost, n, vectors == 0)?,
        };
        let left_rows = n - right_rows;
        let pivot = start + left_rows;
        let kept = usize::from(left_vector) * left_rows + usize::from(right_vector) * right_rows;
        let bitmap = n.div_ceil(8);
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
            self.visit(usize::from(child), start, left_rows, source)?;
        }
        let after_left = self.cost.body_bytes;
        let last = self.cost.steps.len();
        if let ChildSpec::Node(child) = right {
            self.visit(usize::from(child), pivot, right_rows, source)?;
        }
        if kind == BitmapKind::Constant || direct_sparse {
            return Ok(());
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
            return Ok(());
        }
        self.merge(id, n, vectors, kept, op, merge);
        Ok(())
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
