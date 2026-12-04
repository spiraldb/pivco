// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Wavelet-tree builders (`Huffman` and `OrderPreserving`) + maximal flat-subtree detection +
//! compact wire serialization for `pivco`.

#![expect(clippy::cast_possible_truncation)]

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Reverse;

use crate::bytes::DEFAULT_BYTE_BLOCK_SIZE;
use crate::error::Result;
use crate::error::pivco_bail;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::error::pivco_err;
use crate::inspect::Field;
use crate::inspect::NodeRef;
use crate::inspect::Trace;
use crate::joint::JointEffort;
use crate::joint::joint_optimize_lengths_bounded;
use crate::wire::TreeOpcode;

/// Maximum byte-alphabet size (`256`, matching `pivco-huffman`'s `PIVCO_MAX_SYMBOLS = 256`).
pub const MAX_SYMBOLS: usize = 256;

/// Maximum Huffman code length / wavelet-tree depth (`11`, matching `pivco-huffman`'s
/// `PIVCO_MAX_CODE_LEN = 11`).
pub const MAX_CODE_LEN: u8 = 11;

/// Computes a 256-bin byte frequency histogram for `bytes`.
#[must_use]
pub fn histogram(bytes: &[u8]) -> [u64; MAX_SYMBOLS] {
    let mut counts = [0u64; MAX_SYMBOLS];
    accumulate_histogram(bytes, &mut counts);
    counts
}

/// Adds byte frequency counts of `bytes` into `counts` (matching `pivco_histogram`).
///
/// Uses 8 independent `u32` stripes in L1 (`8 KiB`) with 64-bit word loads to space same-bin
/// store-to-load dependencies 8 instructions apart on heavily skewed inputs (`proba80`).
pub fn accumulate_histogram(bytes: &[u8], counts: &mut [u64; MAX_SYMBOLS]) {
    if crate::simd::accumulate_histogram_simd(bytes, counts) {
        return;
    }
    if bytes.len() < 256 {
        for &b in bytes {
            counts[usize::from(b)] = counts[usize::from(b)].saturating_add(1);
        }
        return;
    }

    // Chunk by `2^30` bytes so no `u32` bin can ever overflow before folding into `u64`.
    for sub in bytes.chunks(1usize << 30) {
        let mut c0 = [0u32; MAX_SYMBOLS];
        let mut c1 = [0u32; MAX_SYMBOLS];
        let mut c2 = [0u32; MAX_SYMBOLS];
        let mut c3 = [0u32; MAX_SYMBOLS];
        let mut c4 = [0u32; MAX_SYMBOLS];
        let mut c5 = [0u32; MAX_SYMBOLS];
        let mut c6 = [0u32; MAX_SYMBOLS];
        let mut c7 = [0u32; MAX_SYMBOLS];

        let (words, tail) = sub.as_chunks::<8>();
        for chunk in words {
            let w = u64::from_le_bytes(*chunk);
            c0[(w & 0xFF) as usize] += 1;
            c1[((w >> 8) & 0xFF) as usize] += 1;
            c2[((w >> 16) & 0xFF) as usize] += 1;
            c3[((w >> 24) & 0xFF) as usize] += 1;
            c4[((w >> 32) & 0xFF) as usize] += 1;
            c5[((w >> 40) & 0xFF) as usize] += 1;
            c6[((w >> 48) & 0xFF) as usize] += 1;
            c7[(w >> 56) as usize] += 1;
        }
        for &b in tail {
            c0[usize::from(b)] += 1;
        }
        for i in 0..MAX_SYMBOLS {
            let sum = u64::from(c0[i])
                + u64::from(c1[i])
                + u64::from(c2[i])
                + u64::from(c3[i])
                + u64::from(c4[i])
                + u64::from(c5[i])
                + u64::from(c6[i])
                + u64::from(c7[i]);
            counts[i] = counts[i].saturating_add(sum);
        }
    }
}

/// Maximum tree depth (`<= 11`, matching `pivco-huffman`'s `PIVCO_MAX_CODE_LEN = 11`).
pub(crate) const MAX_TREE_DEPTH: u8 = MAX_CODE_LEN;

/// Writer-side tree construction strategy (not serialized on the wire).
///
/// Readers never see the mode: they decode whatever tree shape the stream carries, so new modes
/// can be added without a format change.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PivcoTreeMode {
    /// Frequency-optimal flat-aware Huffman tree (`pivco-huffman` `PIVCO_TREE_MODE_OPTIMIZED`).
    Huffman,
    /// Exact length-limited optimal alphabetic binary tree (`max(left) < min(right)` at every
    /// node), minimizing expected code length while enabling direct `<` / `<=` / `>` / `>=` range
    /// predicate pushdown on node bitmaps.
    OrderPreserving,
}

/// Execution schedule node in DFS pre-order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PivcoNode {
    /// Single-symbol chunk (`root` is a leaf).
    SingleLeaf { sym: u8 },
    /// Equal-depth maximal flat subtree of depth `d in 2..=8` (`2^d` leaves at ranks
    /// `base_rank .. base_rank + (1 << d)`). Its code-to-symbol table is
    /// [`PivcoTree::flat_c2s`]`(base_rank)`.
    Flat { depth: u8, base_rank: u8 },
    /// Binary internal split over ranks `[lo_rank..hi_rank)` with split `pivot_rank`:
    /// `left` handles `< pivot_rank`, `right` handles `>= pivot_rank`.
    Internal {
        tree_depth: u8,
        pivot_rank: u8,
        left_child: ChildSpec,
        right_child: ChildSpec,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChildSpec {
    /// Child is a single leaf symbol.
    Leaf(u8),
    /// Child is `nodes[idx]` in the [`PivcoTree`].
    Node(u16),
}

/// Most nodes a tree can have: a tree over at most [`MAX_SYMBOLS`] leaves has at most
/// `MAX_SYMBOLS - 1` internal nodes, and flat subtrees only replace internal nodes.
pub(crate) const MAX_TREE_NODES: usize = MAX_SYMBOLS;

/// `rank_to_sym` capacity: every rank plus a 256-byte window past the last one, so any flat
/// subtree's code-to-symbol table can be borrowed as a full `[u8; 256]`.
const RANK_TO_SYM_CAP: usize = MAX_SYMBOLS + 256;

/// Fixed-capacity vector stored inline, so that building or parsing a tree allocates nothing.
#[derive(Clone, Copy)]
pub(crate) struct InlineVec<T: Copy, const N: usize> {
    len: u16,
    buf: [T; N],
}

impl<T: Copy, const N: usize> InlineVec<T, N> {
    const fn filled(fill: T) -> Self {
        Self {
            len: 0,
            buf: [fill; N],
        }
    }

    /// Empties the vector without touching the storage.
    #[inline]
    fn clear(&mut self) {
        self.len = 0;
    }

    /// Appends `value`. Callers keep `len < N`: trees are bounded by their unique symbols.
    #[inline]
    fn push(&mut self, value: T) {
        self.buf[usize::from(self.len)] = value;
        self.len += 1;
    }
}

impl<T: Copy, const N: usize> core::ops::Deref for InlineVec<T, N> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        &self.buf[..usize::from(self.len)]
    }
}

impl<T: Copy, const N: usize> core::ops::DerefMut for InlineVec<T, N> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.buf[..usize::from(self.len)]
    }
}

impl<'a, T: Copy, const N: usize> IntoIterator for &'a InlineVec<T, N> {
    type Item = &'a T;
    type IntoIter = core::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<T: Copy + PartialEq, const N: usize> PartialEq for InlineVec<T, N> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T: Copy + Eq, const N: usize> Eq for InlineVec<T, N> {}

impl<T: Copy + core::fmt::Debug, const N: usize> core::fmt::Debug for InlineVec<T, N> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

type NodeVec = InlineVec<PivcoNode, MAX_TREE_NODES>;
type RankVec = InlineVec<u8, RANK_TO_SYM_CAP>;
type UniformVec = InlineVec<Option<u8>, MAX_TREE_NODES>;

const EMPTY_NODE: PivcoNode = PivcoNode::SingleLeaf { sym: 0 };

/// Compiled chunk-level wavelet tree shared across all blocks in an encoded byte or integer stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PivcoTree {
    /// Derived property: `true` iff `rank_to_sym` is strictly increasing, enabling direct
    /// `<` / `<=` / `>` / `>=` spine predicate pushdown regardless of how the writer built the tree.
    pub(crate) is_order_preserving: bool,
    /// `true` iff all 256 byte values (`0..=255`) are leaves in this tree (`rank_to_sym.len() == 256`).
    pub(crate) has_all_256: bool,
    /// `true` iff the root is `Flat { depth: 8, base_rank: 0 }` with identity mapping `rank_to_sym[i] == i`.
    pub(crate) is_identity_flat8: bool,
    /// DFS pre-order execution nodes (`nodes[0]` is the root).
    pub(crate) nodes: NodeVec,
    /// Maps symbol `0..256` -> contiguous DFS leaf rank `0..num_leaves` (`0xFF` sentinel for absent symbols).
    pub(crate) sym_to_rank: [u8; MAX_SYMBOLS],
    /// Maps contiguous DFS leaf rank `0..num_leaves` -> symbol byte `0..=255`.
    pub(crate) rank_to_sym: RankVec,
    /// Maximum number of nested `Internal` nodes on any root-to-leaf path (`0` when root is
    /// `SingleLeaf` or `Flat`), bounding per-level bitmap scratch in `DecodeWorkspace`.
    pub(crate) max_internal_depth: u8,
}

/// Most raw nodes an uncompiled binary tree over at most [`MAX_SYMBOLS`] leaves can hold
/// (`256` leaves + `255` internal branches = `511 < 512`).
const MAX_RAW_NODES: usize = MAX_SYMBOLS * 2;

#[derive(Clone, Copy)]
enum RawNode {
    Leaf(u8),
    /// Complete binary subtree of depth `depth` (`1..=8`) over `complete_syms[start..start + (1 << depth)]`.
    Complete {
        start: u16,
        depth: u8,
    },
    Branch {
        left: u16,
        right: u16,
        min_d: u8,
        max_d: u8,
    },
}

/// Stack-resident arena for zero-heap-allocation `PivcoTree` construction (`<= 511` nodes).
struct RawNodeArena {
    nodes: [RawNode; MAX_RAW_NODES],
    complete_syms: [u8; MAX_SYMBOLS],
    len: u16,
}

impl RawNodeArena {
    #[inline]
    const fn new() -> Self {
        Self {
            nodes: [RawNode::Leaf(0); MAX_RAW_NODES],
            complete_syms: [0u8; MAX_SYMBOLS],
            len: 0,
        }
    }

    #[inline]
    fn push_leaf(&mut self, sym: u8) -> u16 {
        let id = self.len;
        self.nodes[usize::from(id)] = RawNode::Leaf(sym);
        self.len += 1;
        id
    }

    #[inline]
    fn push_complete(&mut self, start: u16, depth: u8) -> u16 {
        let id = self.len;
        self.nodes[usize::from(id)] = RawNode::Complete { start, depth };
        self.len += 1;
        id
    }

    #[inline]
    fn push_branch(&mut self, left: u16, right: u16) -> u16 {
        let (lmin, lmax) = self.min_max_depth(left);
        let (rmin, rmax) = self.min_max_depth(right);
        let id = self.len;
        self.nodes[usize::from(id)] = RawNode::Branch {
            left,
            right,
            min_d: lmin.min(rmin) + 1,
            max_d: lmax.max(rmax) + 1,
        };
        self.len += 1;
        id
    }

    #[inline]
    const fn min_max_depth(&self, id: u16) -> (u8, u8) {
        match self.nodes[id as usize] {
            RawNode::Leaf(_) => (0, 0),
            RawNode::Complete { depth, .. } => (depth, depth),
            RawNode::Branch { min_d, max_d, .. } => (min_d, max_d),
        }
    }
}

/// Returns the minimum binary-tree depth required to represent `num_leaves` distinct symbols
/// (`ceil(log2(num_leaves))`, or `0` for `<= 1` leaf).
#[inline]
pub(crate) const fn min_depth_for_leaves(num_leaves: usize) -> u8 {
    if num_leaves <= 1 {
        0
    } else {
        ((num_leaves - 1).ilog2() as u8) + 1
    }
}

impl PivcoTree {
    /// Builds a [`PivcoTree`] from a 256-entry byte frequency histogram.
    #[must_use]
    pub fn from_histogram(
        counts: &[u64; MAX_SYMBOLS],
        mode: PivcoTreeMode,
        allow_flat: bool,
    ) -> Self {
        Self::from_histogram_inner(
            counts,
            mode,
            allow_flat,
            MAX_CODE_LEN,
            JointEffort::Plain,
            false,
            DEFAULT_BYTE_BLOCK_SIZE,
            MAX_SYMBOLS,
        )
    }

    /// Builds a [`PivcoTree`] from a 256-entry byte frequency histogram with leaf depth bounded by
    /// `max_depth` (`1..=MAX_CODE_LEN`).
    ///
    /// When the number of active symbols exceeds `2^max_depth`, the effective depth limit is
    /// automatically floored to `ceil(log2(num_active_symbols))` (`<= 8`), producing the
    /// shallowest valid binary tree for that alphabet.
    pub fn from_histogram_with_max_depth(
        counts: &[u64; MAX_SYMBOLS],
        mode: PivcoTreeMode,
        allow_flat: bool,
        max_depth: u8,
    ) -> Result<Self> {
        pivco_ensure!(
            (1..=MAX_CODE_LEN).contains(&max_depth),
            "PivcoTree max_depth {max_depth} must be in 1..={MAX_CODE_LEN}"
        );
        Ok(Self::from_histogram_inner(
            counts,
            mode,
            allow_flat,
            max_depth,
            JointEffort::Plain,
            false,
            DEFAULT_BYTE_BLOCK_SIZE,
            MAX_SYMBOLS,
        ))
    }

    /// Builds a [`PivcoTree`] from a 256-entry byte frequency histogram with optional joint
    /// length/shape optimization (`effort != JointEffort::Plain`, only active in
    /// [`PivcoTreeMode::Huffman`] when `allow_flat` is `true`).
    #[must_use]
    pub fn from_histogram_with_effort(
        counts: &[u64; MAX_SYMBOLS],
        mode: PivcoTreeMode,
        allow_flat: bool,
        effort: JointEffort,
        pha_enabled: bool,
        block_size: usize,
    ) -> Self {
        Self::from_histogram_inner(
            counts,
            mode,
            allow_flat,
            MAX_CODE_LEN,
            effort,
            pha_enabled,
            block_size,
            MAX_SYMBOLS,
        )
    }

    /// Builds a [`PivcoTree`] from a 256-entry byte frequency histogram with configurable
    /// `max_depth` (`1..=MAX_CODE_LEN`) and joint length/shape optimization (`effort`).
    pub fn from_histogram_with_options(
        counts: &[u64; MAX_SYMBOLS],
        mode: PivcoTreeMode,
        allow_flat: bool,
        max_depth: u8,
        effort: JointEffort,
        pha_enabled: bool,
        block_size: usize,
    ) -> Result<Self> {
        Self::from_histogram_bounded(
            counts,
            mode,
            allow_flat,
            max_depth,
            effort,
            pha_enabled,
            block_size,
            MAX_SYMBOLS,
        )
    }

    /// Builds a [`PivcoTree`] over symbols `< max_syms` (`1..=MAX_SYMBOLS`), restricting any
    /// grouped-DP ghost symbols to `< max_syms` so bounded alphabets (such as `Pow2-Bin`) stay
    /// valid under [`Self::from_bytes_bounded`].
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn from_histogram_bounded(
        counts: &[u64; MAX_SYMBOLS],
        mode: PivcoTreeMode,
        allow_flat: bool,
        max_depth: u8,
        effort: JointEffort,
        pha_enabled: bool,
        block_size: usize,
        max_syms: usize,
    ) -> Result<Self> {
        pivco_ensure!(
            (1..=MAX_CODE_LEN).contains(&max_depth),
            "PivcoTree max_depth {max_depth} must be in 1..={MAX_CODE_LEN}"
        );
        Ok(Self::from_histogram_inner(
            counts,
            mode,
            allow_flat,
            max_depth,
            effort,
            pha_enabled,
            block_size,
            max_syms,
        ))
    }

    #[expect(clippy::too_many_arguments)]
    fn from_histogram_inner(
        counts: &[u64; MAX_SYMBOLS],
        mode: PivcoTreeMode,
        allow_flat: bool,
        max_depth: u8,
        effort: JointEffort,
        pha_enabled: bool,
        block_size: usize,
        max_syms: usize,
    ) -> Self {
        let mut active_buf = [(0u8, 0u64); MAX_SYMBOLS];
        let mut n_active = 0usize;
        for (s, &c) in counts[..max_syms.min(MAX_SYMBOLS)].iter().enumerate() {
            if c > 0 {
                active_buf[n_active] = (s as u8, c);
                n_active += 1;
            }
        }
        let active = &active_buf[..n_active];

        if active.is_empty() {
            return Self::single_symbol(0);
        }
        if active.len() == 1 {
            return Self::single_symbol(active[0].0);
        }

        let effective_max_depth = max_depth.max(min_depth_for_leaves(active.len()));
        let mut arena = RawNodeArena::new();
        let raw_root = match mode {
            PivcoTreeMode::Huffman => {
                let effective_effort = if allow_flat {
                    effort
                } else {
                    JointEffort::Plain
                };
                build_huffman_raw(
                    counts,
                    active,
                    effective_max_depth,
                    effective_effort,
                    pha_enabled,
                    block_size,
                    max_syms,
                    &mut arena,
                )
            }
            PivcoTreeMode::OrderPreserving => {
                build_order_preserving_raw(active, effective_max_depth, &mut arena)
            }
        };

        Self::compile_raw_tree(&arena, raw_root, allow_flat)
    }

    /// Builds a flat-aware Huffman [`PivcoTree`] directly from per-symbol code lengths (`0` =
    /// unused, `1..=11` = code length), matching `pivco_build_table_from_code_lens` in
    /// `pivco-huffman`.
    ///
    /// # Errors
    ///
    /// Returns an error if no symbol has a non-zero length, if any length exceeds
    /// [`MAX_CODE_LEN`], or if the code lengths do not form a complete prefix-free code
    /// (Kraft sum `!= 2^max_len`).
    pub fn from_code_lens(code_lens: &[u8; MAX_SYMBOLS], allow_flat: bool) -> Result<Self> {
        let mut sym_lens = InlineVec::<(u8, u8, u64), MAX_SYMBOLS>::filled((0, 0, 0));
        let mut max_len = 0u8;
        for (sym, &len) in code_lens.iter().enumerate() {
            if len == 0 {
                continue;
            }
            pivco_ensure!(
                len <= MAX_TREE_DEPTH,
                "PivcoTree code length {len} for symbol {sym} exceeds max {MAX_TREE_DEPTH}"
            );
            max_len = max_len.max(len);
            sym_lens.push((sym as u8, len, 1));
        }
        pivco_ensure!(
            !sym_lens.is_empty(),
            "PivcoTree code_lens must have at least one active symbol"
        );
        if let [(sym, len, _)] = sym_lens[..] {
            // A lone symbol's tree is a single leaf, which `code_lens` reports as length 1.
            pivco_ensure_eq!(
                len,
                1,
                "PivcoTree code_lens gives lone symbol {sym} length {len}, not 1"
            );
            return Ok(Self::single_symbol(sym));
        }

        let scale = 1u64 << max_len;
        let kraft: u64 = sym_lens
            .iter()
            .map(|&(_, len, _)| 1u64 << (max_len - len))
            .sum();
        pivco_ensure_eq!(
            kraft,
            scale,
            "PivcoTree code_lens Kraft sum {kraft} != {scale} (incomplete or oversubscribed code)"
        );

        let mut arena = RawNodeArena::new();
        let raw_root = build_flat_aware_tree(&sym_lens, &mut arena);
        Ok(Self::compile_raw_tree(&arena, raw_root, allow_flat))
    }

    /// Maximum number of nested `Internal` nodes on any root-to-leaf path (`0` when the root is
    /// `SingleLeaf` or `Flat`), bounding per-level bitmap scratch in `DecodeWorkspace`.
    #[inline]
    #[must_use]
    pub const fn max_internal_depth(&self) -> u8 {
        self.max_internal_depth
    }

    /// Returns the number of binary `Internal` merge nodes in the compiled tree.
    #[must_use]
    pub fn internal_node_count(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| matches!(n, PivcoNode::Internal { .. }))
            .count()
    }

    /// Returns the number of equal-depth `Flat` (`2^d`, `d in 2..=8`) nodes in the compiled tree.
    #[must_use]
    pub fn flat_node_count(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| matches!(n, PivcoNode::Flat { .. }))
            .count()
    }

    /// Returns the total number of leaves covered by `Flat` subtrees in the compiled tree.
    #[must_use]
    pub fn flat_leaf_count(&self) -> usize {
        self.nodes
            .iter()
            .map(|n| match n {
                PivcoNode::Flat { depth, .. } => 1usize << *depth,
                _ => 0,
            })
            .sum()
    }

    /// Returns `true` iff leaf symbols are strictly increasing in DFS rank order (`rank_to_sym`),
    /// enabling direct `<` / `<=` / `>` / `>=` spine predicate pushdown.
    #[inline]
    #[must_use]
    pub fn is_order_preserving(&self) -> bool {
        self.is_order_preserving
    }

    /// Returns the lookup table mapping symbol `0..256` to its DFS rank.
    ///
    /// Use [`Self::rank_of`] to check whether a symbol is present in the tree.
    #[inline]
    #[must_use]
    pub const fn sym_to_rank(&self) -> &[u8; MAX_SYMBOLS] {
        &self.sym_to_rank
    }

    /// Returns the DFS rank of `sym` if it is present in this tree, or `None` if absent.
    #[inline]
    #[must_use]
    pub fn rank_of(&self, sym: u8) -> Option<u8> {
        let rank = self.sym_to_rank[usize::from(sym)];
        (self.rank_to_sym.get(usize::from(rank)) == Some(&sym)).then_some(rank)
    }

    /// Returns the slice mapping DFS rank `0..num_leaves` to symbol byte.
    #[inline]
    #[must_use]
    pub fn rank_to_sym(&self) -> &[u8] {
        &self.rank_to_sym
    }

    /// Returns the code-to-symbol table of the flat subtree whose leaves start at `base_rank`.
    /// Entries past `2^depth` belong to later ranks or are zero, and are never selected by a
    /// valid code.
    #[inline]
    pub(crate) fn flat_c2s(&self, base_rank: u8) -> &[u8; 256] {
        flat_window(&self.rank_to_sym, base_rank)
    }

    /// Returns the per-symbol code length (`0` = unused, `1..=11` = leaf depth; a single-symbol
    /// tree reports length `1` for its lone symbol).
    #[must_use]
    pub fn code_lens(&self) -> [u8; MAX_SYMBOLS] {
        let mut out = [0u8; MAX_SYMBOLS];
        if let PivcoNode::SingleLeaf { sym } = self.nodes[0] {
            out[usize::from(sym)] = 1;
            return out;
        }
        collect_code_lens(self, 0, 0, &mut out);
        out
    }

    /// Builds a single-leaf tree representing only `sym`.
    #[must_use]
    pub fn single_symbol(sym: u8) -> Self {
        let mut sym_to_rank = [0xFFu8; MAX_SYMBOLS];
        sym_to_rank[usize::from(sym)] = 0;
        let mut nodes = NodeVec::filled(EMPTY_NODE);
        nodes.push(PivcoNode::SingleLeaf { sym });
        let mut rank_to_sym = RankVec::filled(0);
        rank_to_sym.push(sym);
        Self {
            is_order_preserving: true,
            has_all_256: false,
            is_identity_flat8: false,
            nodes,
            sym_to_rank,
            rank_to_sym,
            max_internal_depth: 0,
        }
    }

    fn compile_raw_tree(arena: &RawNodeArena, raw_root: u16, allow_flat: bool) -> Self {
        let mut rank_to_sym = RankVec::filled(0);
        let mut sym_to_rank = [0xFFu8; MAX_SYMBOLS];
        let mut nodes = NodeVec::filled(EMPTY_NODE);
        compile_arena_subtree(
            arena,
            raw_root,
            0,
            allow_flat,
            &mut rank_to_sym,
            &mut sym_to_rank,
            &mut nodes,
        );

        let has_all_256 = rank_to_sym.len() == MAX_SYMBOLS;
        let is_order_preserving = rank_to_sym.windows(2).all(|w| w[0] < w[1]);
        let is_identity_flat8 = has_all_256
            && is_order_preserving
            && matches!(
                nodes[0],
                PivcoNode::Flat {
                    depth: 8,
                    base_rank: 0
                }
            );
        let max_internal_depth = compute_max_internal_depth(&nodes);
        Self {
            is_order_preserving,
            has_all_256,
            is_identity_flat8,
            nodes,
            sym_to_rank,
            rank_to_sym,
            max_internal_depth,
        }
    }

    /// Compactly serializes the tree as pre-order node opcodes (`0x00` = leaf, `0x01` = internal,
    /// `0x02..=0x08` = flat subtree of depth `d` followed by `2^d` symbol bytes).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.serialized_len());
        self.write_to(&mut out);
        out
    }

    /// Appends the serialized pre-order opcode bytes of `self` to `out` without allocating a
    /// temporary `Vec`.
    pub(crate) fn write_to(&self, out: &mut Vec<u8>) {
        serialize_node(self, 0, out);
    }

    /// Exact byte length that [`Self::to_bytes`] writes, without allocating.
    #[must_use]
    pub(crate) fn serialized_len(&self) -> usize {
        serialized_node_len(self, 0)
    }

    /// Reconstructs a validated [`PivcoTree`] from serialized pre-order opcode bytes, accepting
    /// any byte symbol in `0..=255`.
    ///
    /// # Errors
    ///
    /// Returns an error if `bytes` is not a valid serialized tree.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_bytes_bounded(bytes, MAX_SYMBOLS)
    }

    /// Reconstructs a validated [`PivcoTree`] from serialized pre-order opcode bytes, rejecting
    /// any leaf symbol `>= max_syms`, for streams whose alphabet is smaller than a byte.
    ///
    /// # Errors
    ///
    /// Returns an error if `bytes` is not a valid serialized tree or holds a symbol `>= max_syms`.
    pub fn from_bytes_bounded(bytes: &[u8], max_syms: usize) -> Result<Self> {
        let mut tree = Self::single_symbol(0);
        tree.parse_into(bytes, max_syms)?;
        Ok(tree)
    }

    /// Parses serialized tree metadata into `self`, reusing its storage.
    ///
    /// This neither allocates nor moves the tree, so a decoder can keep one `PivcoTree` and
    /// re-parse it for every chunk. On error `self` is reset to [`PivcoTree::single_symbol`]`(0)`.
    ///
    /// # Errors
    /// Returns an error if the metadata is malformed, as [`PivcoTree::from_bytes_bounded`] does.
    pub fn parse_into(&mut self, bytes: &[u8], max_syms: usize) -> Result<()> {
        self.parse_traced(bytes, max_syms, &mut ())
    }

    /// [`Self::parse_into`], reporting each opcode and symbol to `trace` as it is read.
    pub(crate) fn parse_traced(
        &mut self,
        bytes: &[u8],
        max_syms: usize,
        trace: &mut impl Trace,
    ) -> Result<()> {
        let result = self.parse_into_inner(bytes, max_syms, trace);
        if result.is_err() {
            *self = Self::single_symbol(0);
        }
        result
    }

    fn parse_into_inner(
        &mut self,
        bytes: &[u8],
        max_syms: usize,
        trace: &mut impl Trace,
    ) -> Result<()> {
        pivco_ensure!(!bytes.is_empty(), "Empty PivcoTree metadata");
        pivco_ensure!(
            (1..=MAX_SYMBOLS).contains(&max_syms),
            "PivcoTree max_syms {max_syms} must be in 1..={MAX_SYMBOLS}"
        );
        let mut pos = 0usize;
        let mut seen = [false; MAX_SYMBOLS];
        self.sym_to_rank = [0xFFu8; MAX_SYMBOLS];
        self.rank_to_sym.clear();
        self.nodes.clear();

        deserialize_root(
            bytes,
            &mut pos,
            max_syms,
            &mut seen,
            &mut self.sym_to_rank,
            &mut self.rank_to_sym,
            &mut self.nodes,
            trace,
        )?;
        pivco_ensure_eq!(pos, bytes.len(), "Trailing bytes in PivcoTree metadata");

        self.has_all_256 = self.rank_to_sym.len() == MAX_SYMBOLS;
        self.is_order_preserving = self.rank_to_sym.windows(2).all(|w| w[0] < w[1]);
        self.is_identity_flat8 = self.has_all_256
            && self.is_order_preserving
            && matches!(
                self.nodes[0],
                PivcoNode::Flat {
                    depth: 8,
                    base_rank: 0
                }
            );
        self.max_internal_depth = compute_max_internal_depth(&self.nodes);
        Ok(())
    }
}

fn collect_code_lens(tree: &PivcoTree, idx: u16, depth: u8, out: &mut [u8; MAX_SYMBOLS]) {
    match &tree.nodes[usize::from(idx)] {
        PivcoNode::SingleLeaf { sym } => out[usize::from(*sym)] = depth,
        PivcoNode::Flat {
            depth: d,
            base_rank,
        } => {
            for &sym in &tree.flat_c2s(*base_rank)[..1usize << *d] {
                out[usize::from(sym)] = depth + *d;
            }
        }
        PivcoNode::Internal {
            left_child,
            right_child,
            ..
        } => {
            match left_child {
                ChildSpec::Leaf(sym) => out[usize::from(*sym)] = depth + 1,
                ChildSpec::Node(child) => collect_code_lens(tree, *child, depth + 1, out),
            }
            match right_child {
                ChildSpec::Leaf(sym) => out[usize::from(*sym)] = depth + 1,
                ChildSpec::Node(child) => collect_code_lens(tree, *child, depth + 1, out),
            }
        }
    }
}

#[inline]
fn flat_window(rank_to_sym: &RankVec, base_rank: u8) -> &[u8; 256] {
    rank_to_sym.buf[usize::from(base_rank)..]
        .first_chunk::<256>()
        .unwrap_or_else(|| unreachable!("RANK_TO_SYM_CAP leaves a 256-byte window past every rank"))
}

fn compute_max_internal_depth(nodes: &[PivcoNode]) -> u8 {
    let mut depth = [0u8; MAX_TREE_NODES];
    // Nodes are stored in DFS pre-order so children always have indices > parent.
    for idx in (0..nodes.len()).rev() {
        if let PivcoNode::Internal {
            left_child,
            right_child,
            ..
        } = &nodes[idx]
        {
            let l_depth = match left_child {
                ChildSpec::Leaf(_) => 0u8,
                ChildSpec::Node(c) => depth[usize::from(*c)],
            };
            let r_depth = match right_child {
                ChildSpec::Leaf(_) => 0u8,
                ChildSpec::Node(c) => depth[usize::from(*c)],
            };
            depth[idx] = 1 + l_depth.max(r_depth);
        }
    }
    depth.first().copied().unwrap_or(0)
}

/// Per-symbol weights, such as raw-bit widths, and for every node the weight that all leaves
/// under it share, if they share one. Lets a caller sum weights over a block prefix and skip whole
/// subtrees in `O(1)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NodeWeights {
    pub(crate) per_sym: [u8; MAX_SYMBOLS],
    pub(crate) uniform: UniformVec,
}

impl NodeWeights {
    /// Computes the uniform weight of every node of `tree` under `per_sym`.
    pub(crate) fn new(tree: &PivcoTree, per_sym: &[u8; MAX_SYMBOLS]) -> Self {
        let mut uniform = UniformVec::filled(None);
        let nodes = &tree.nodes;
        for _ in 0..nodes.len() {
            uniform.push(None);
        }
        let w = |sym: u8| per_sym[usize::from(sym)];
        // Nodes are stored in DFS pre-order so children always have indices > parent.
        for idx in (0..nodes.len()).rev() {
            uniform[idx] = match &nodes[idx] {
                PivcoNode::SingleLeaf { sym } => Some(w(*sym)),
                PivcoNode::Flat { depth, base_rank } => {
                    let c2s = flat_window(&tree.rank_to_sym, *base_rank);
                    let count = 1usize << *depth;
                    let first = w(c2s[0]);
                    c2s[1..count]
                        .iter()
                        .all(|&sym| w(sym) == first)
                        .then_some(first)
                }
                PivcoNode::Internal {
                    left_child,
                    right_child,
                    ..
                } => {
                    let side = |child: &ChildSpec| match child {
                        ChildSpec::Leaf(sym) => Some(w(*sym)),
                        ChildSpec::Node(c) => uniform[usize::from(*c)],
                    };
                    match (side(left_child), side(right_child)) {
                        (Some(l), Some(r)) if l == r => Some(l),
                        _ => None,
                    }
                }
            };
        }
        Self {
            per_sym: *per_sym,
            uniform,
        }
    }
}

#[inline]
fn record_leaf_rank(sym: u8, rank_to_sym: &mut RankVec, sym_to_rank: &mut [u8; MAX_SYMBOLS]) {
    let rank = rank_to_sym.len() as u8;
    sym_to_rank[usize::from(sym)] = rank;
    rank_to_sym.push(sym);
}

#[inline]
fn record_leaf_slice(syms: &[u8], rank_to_sym: &mut RankVec, sym_to_rank: &mut [u8; MAX_SYMBOLS]) {
    let base = rank_to_sym.len();
    rank_to_sym.buf[base..base + syms.len()].copy_from_slice(syms);
    rank_to_sym.len += syms.len() as u16;
    for (off, &sym) in syms.iter().enumerate() {
        sym_to_rank[usize::from(sym)] = (base + off) as u8;
    }
}

fn emit_arena_leaves(
    arena: &RawNodeArena,
    node_id: u16,
    rank_to_sym: &mut RankVec,
    sym_to_rank: &mut [u8; MAX_SYMBOLS],
) {
    match arena.nodes[usize::from(node_id)] {
        RawNode::Leaf(sym) => record_leaf_rank(sym, rank_to_sym, sym_to_rank),
        RawNode::Complete { start, depth } => {
            let s = usize::from(start);
            record_leaf_slice(
                &arena.complete_syms[s..s + (1usize << depth)],
                rank_to_sym,
                sym_to_rank,
            );
        }
        RawNode::Branch { left, right, .. } => {
            emit_arena_leaves(arena, left, rank_to_sym, sym_to_rank);
            emit_arena_leaves(arena, right, rank_to_sym, sym_to_rank);
        }
    }
}

fn compile_complete_unflat(
    syms: &[u8],
    tree_depth: u8,
    rank_to_sym: &mut RankVec,
    sym_to_rank: &mut [u8; MAX_SYMBOLS],
    nodes: &mut NodeVec,
) -> u16 {
    debug_assert!(syms.len() >= 2 && syms.len().is_power_of_two());
    let idx = nodes.len() as u16;
    nodes.push(EMPTY_NODE);
    if syms.len() == 2 {
        record_leaf_rank(syms[0], rank_to_sym, sym_to_rank);
        let pivot_rank = rank_to_sym.len() as u8;
        record_leaf_rank(syms[1], rank_to_sym, sym_to_rank);
        nodes[usize::from(idx)] = PivcoNode::Internal {
            tree_depth,
            pivot_rank,
            left_child: ChildSpec::Leaf(syms[0]),
            right_child: ChildSpec::Leaf(syms[1]),
        };
    } else {
        let mid = syms.len() / 2;
        let left_idx = compile_complete_unflat(
            &syms[..mid],
            tree_depth + 1,
            rank_to_sym,
            sym_to_rank,
            nodes,
        );
        let pivot_rank = rank_to_sym.len() as u8;
        let right_idx = compile_complete_unflat(
            &syms[mid..],
            tree_depth + 1,
            rank_to_sym,
            sym_to_rank,
            nodes,
        );
        nodes[usize::from(idx)] = PivcoNode::Internal {
            tree_depth,
            pivot_rank,
            left_child: ChildSpec::Node(left_idx),
            right_child: ChildSpec::Node(right_idx),
        };
    }
    idx
}

fn compile_arena_subtree(
    arena: &RawNodeArena,
    node_id: u16,
    tree_depth: u8,
    allow_flat: bool,
    rank_to_sym: &mut RankVec,
    sym_to_rank: &mut [u8; MAX_SYMBOLS],
    nodes: &mut NodeVec,
) -> u16 {
    match arena.nodes[usize::from(node_id)] {
        RawNode::Leaf(sym) => {
            let idx = nodes.len() as u16;
            record_leaf_rank(sym, rank_to_sym, sym_to_rank);
            nodes.push(PivcoNode::SingleLeaf { sym });
            idx
        }
        RawNode::Complete { start, depth } => {
            let s = usize::from(start);
            let syms = &arena.complete_syms[s..s + (1usize << depth)];
            if allow_flat && (MIN_FLAT_DEPTH..=MAX_FLAT_DEPTH).contains(&depth) {
                let idx = nodes.len() as u16;
                let base_rank = rank_to_sym.len() as u8;
                record_leaf_slice(syms, rank_to_sym, sym_to_rank);
                nodes.push(PivcoNode::Flat { depth, base_rank });
                idx
            } else {
                compile_complete_unflat(syms, tree_depth, rank_to_sym, sym_to_rank, nodes)
            }
        }
        RawNode::Branch {
            left,
            right,
            min_d,
            max_d,
        } => {
            if allow_flat && min_d == max_d && (MIN_FLAT_DEPTH..=MAX_FLAT_DEPTH).contains(&min_d) {
                let idx = nodes.len() as u16;
                let base_rank = rank_to_sym.len() as u8;
                emit_arena_leaves(arena, node_id, rank_to_sym, sym_to_rank);
                nodes.push(PivcoNode::Flat {
                    depth: min_d,
                    base_rank,
                });
                return idx;
            }

            let idx = nodes.len() as u16;
            nodes.push(EMPTY_NODE);
            let left_spec = if let RawNode::Leaf(sym) = arena.nodes[usize::from(left)] {
                record_leaf_rank(sym, rank_to_sym, sym_to_rank);
                ChildSpec::Leaf(sym)
            } else {
                ChildSpec::Node(compile_arena_subtree(
                    arena,
                    left,
                    tree_depth + 1,
                    allow_flat,
                    rank_to_sym,
                    sym_to_rank,
                    nodes,
                ))
            };
            let pivot_rank = rank_to_sym.len() as u8;
            let right_spec = if let RawNode::Leaf(sym) = arena.nodes[usize::from(right)] {
                record_leaf_rank(sym, rank_to_sym, sym_to_rank);
                ChildSpec::Leaf(sym)
            } else {
                ChildSpec::Node(compile_arena_subtree(
                    arena,
                    right,
                    tree_depth + 1,
                    allow_flat,
                    rank_to_sym,
                    sym_to_rank,
                    nodes,
                ))
            };

            nodes[usize::from(idx)] = PivcoNode::Internal {
                tree_depth,
                pivot_rank,
                left_child: left_spec,
                right_child: right_spec,
            };
            idx
        }
    }
}

const MIN_FLAT_DEPTH: u8 = TreeOpcode::MIN_FLAT_DEPTH;
const MAX_FLAT_DEPTH: u8 = TreeOpcode::MAX_FLAT_DEPTH;

/// Canonical serialized tree bytes for an empty array: a leaf for symbol `0`.
pub const EMPTY_TREE_BYTES: [u8; 2] = [TreeOpcode::Leaf.to_byte(), 0];

fn serialized_node_len(tree: &PivcoTree, idx: u16) -> usize {
    match &tree.nodes[usize::from(idx)] {
        PivcoNode::SingleLeaf { .. } => 2,
        PivcoNode::Flat { depth, .. } => 1 + (1usize << *depth),
        PivcoNode::Internal {
            left_child,
            right_child,
            ..
        } => {
            let l = match left_child {
                ChildSpec::Leaf(_) => 2,
                ChildSpec::Node(n) => serialized_node_len(tree, *n),
            };
            let r = match right_child {
                ChildSpec::Leaf(_) => 2,
                ChildSpec::Node(n) => serialized_node_len(tree, *n),
            };
            1 + l + r
        }
    }
}

fn serialize_node(tree: &PivcoTree, idx: u16, out: &mut Vec<u8>) {
    match &tree.nodes[usize::from(idx)] {
        PivcoNode::SingleLeaf { sym } => {
            out.push(TreeOpcode::Leaf.to_byte());
            out.push(*sym);
        }
        PivcoNode::Flat { depth, base_rank } => {
            out.push(TreeOpcode::Flat { depth: *depth }.to_byte());
            out.extend_from_slice(&tree.flat_c2s(*base_rank)[..1usize << *depth]);
        }
        PivcoNode::Internal {
            left_child,
            right_child,
            ..
        } => {
            out.push(TreeOpcode::Internal.to_byte());
            match left_child {
                ChildSpec::Leaf(s) => {
                    out.push(TreeOpcode::Leaf.to_byte());
                    out.push(*s);
                }
                ChildSpec::Node(n) => serialize_node(tree, *n, out),
            }
            match right_child {
                ChildSpec::Leaf(s) => {
                    out.push(TreeOpcode::Leaf.to_byte());
                    out.push(*s);
                }
                ChildSpec::Node(n) => serialize_node(tree, *n, out),
            }
        }
    }
}

/// The error for a flat run with a symbol out of range or repeated, worded as
/// [`read_validated_sym`] words it.
#[cold]
fn flat_symbol_error(syms: &[u8], max_syms: usize) -> crate::error::Error {
    let mut seen = [false; MAX_SYMBOLS];
    for &sym in syms {
        if usize::from(sym) >= max_syms {
            return pivco_err!("PivcoTree leaf symbol {sym} >= {max_syms}");
        }
        if seen[usize::from(sym)] {
            return pivco_err!("Duplicate leaf symbol {sym}");
        }
        seen[usize::from(sym)] = true;
    }
    pivco_err!("Duplicate leaf symbol in PivcoTree flat subtree")
}

fn read_validated_sym(
    bytes: &[u8],
    pos: &mut usize,
    max_syms: usize,
    seen: &mut [bool; MAX_SYMBOLS],
    sym_to_rank: &mut [u8; MAX_SYMBOLS],
    rank_to_sym: &mut RankVec,
    trace: &mut impl Trace,
) -> Result<u8> {
    pivco_ensure!(*pos < bytes.len(), "Unexpected EOF reading PivcoTree leaf");
    let sym = bytes[*pos];
    *pos += 1;
    let rank = rank_to_sym.len() as u8;
    trace.field(*pos - 1, *pos, Field::TreeSymbol { sym, rank });
    pivco_ensure!(
        usize::from(sym) < max_syms,
        "PivcoTree leaf symbol {sym} >= {max_syms}"
    );
    pivco_ensure!(!seen[usize::from(sym)], "Duplicate leaf symbol {sym}");
    seen[usize::from(sym)] = true;
    sym_to_rank[usize::from(sym)] = rank;
    rank_to_sym.push(sym);
    Ok(sym)
}

#[expect(clippy::too_many_arguments)]
fn deserialize_root(
    bytes: &[u8],
    pos: &mut usize,
    max_syms: usize,
    seen: &mut [bool; MAX_SYMBOLS],
    sym_to_rank: &mut [u8; MAX_SYMBOLS],
    rank_to_sym: &mut RankVec,
    nodes: &mut NodeVec,
    trace: &mut impl Trace,
) -> Result<()> {
    pivco_ensure!(*pos < bytes.len(), "Unexpected EOF in PivcoTree");
    if TreeOpcode::from_byte(bytes[*pos])? == TreeOpcode::Leaf {
        trace.field(
            *pos,
            *pos + 1,
            Field::TreeOpcode {
                node: NodeRef::Node(0),
                opcode: TreeOpcode::Leaf,
                depth: 0,
            },
        );
        *pos += 1;
        let sym = read_validated_sym(bytes, pos, max_syms, seen, sym_to_rank, rank_to_sym, trace)?;
        nodes.push(PivcoNode::SingleLeaf { sym });
        Ok(())
    } else {
        let _ = deserialize_non_leaf(
            bytes,
            pos,
            0,
            max_syms,
            seen,
            sym_to_rank,
            rank_to_sym,
            nodes,
            trace,
        )?;
        Ok(())
    }
}

#[expect(clippy::too_many_arguments)]
fn deserialize_child(
    bytes: &[u8],
    pos: &mut usize,
    tree_depth: u8,
    max_syms: usize,
    seen: &mut [bool; MAX_SYMBOLS],
    sym_to_rank: &mut [u8; MAX_SYMBOLS],
    rank_to_sym: &mut RankVec,
    nodes: &mut NodeVec,
    trace: &mut impl Trace,
) -> Result<ChildSpec> {
    pivco_ensure!(
        tree_depth <= MAX_TREE_DEPTH,
        "PivcoTree exceeds max depth {MAX_TREE_DEPTH}"
    );
    pivco_ensure!(*pos < bytes.len(), "Unexpected EOF in PivcoTree");
    if TreeOpcode::from_byte(bytes[*pos])? == TreeOpcode::Leaf {
        *pos += 1;
        let sym = read_validated_sym(bytes, pos, max_syms, seen, sym_to_rank, rank_to_sym, trace)?;
        trace.field(
            *pos - 2,
            *pos - 1,
            Field::TreeOpcode {
                node: NodeRef::Leaf(sym),
                opcode: TreeOpcode::Leaf,
                depth: tree_depth,
            },
        );
        Ok(ChildSpec::Leaf(sym))
    } else {
        let idx = deserialize_non_leaf(
            bytes,
            pos,
            tree_depth,
            max_syms,
            seen,
            sym_to_rank,
            rank_to_sym,
            nodes,
            trace,
        )?;
        Ok(ChildSpec::Node(idx))
    }
}

#[expect(clippy::too_many_arguments)]
fn deserialize_non_leaf(
    bytes: &[u8],
    pos: &mut usize,
    tree_depth: u8,
    max_syms: usize,
    seen: &mut [bool; MAX_SYMBOLS],
    sym_to_rank: &mut [u8; MAX_SYMBOLS],
    rank_to_sym: &mut RankVec,
    nodes: &mut NodeVec,
    trace: &mut impl Trace,
) -> Result<u16> {
    pivco_ensure!(*pos < bytes.len(), "Unexpected EOF in PivcoTree");
    let opcode = TreeOpcode::from_byte(bytes[*pos])?;
    trace.field(
        *pos,
        *pos + 1,
        Field::TreeOpcode {
            node: NodeRef::Node(nodes.len() as u16),
            opcode,
            depth: tree_depth,
        },
    );
    *pos += 1;
    match opcode {
        TreeOpcode::Internal => {
            pivco_ensure!(
                tree_depth < MAX_TREE_DEPTH,
                "PivcoTree internal node at depth {tree_depth} exceeds max depth {MAX_TREE_DEPTH}"
            );
            pivco_ensure!(
                nodes.len() < MAX_TREE_NODES,
                "PivcoTree has more than {MAX_TREE_NODES} nodes"
            );
            let idx = nodes.len() as u16;
            nodes.push(PivcoNode::SingleLeaf { sym: 0 }); // placeholder
            let left_child = deserialize_child(
                bytes,
                pos,
                tree_depth + 1,
                max_syms,
                seen,
                sym_to_rank,
                rank_to_sym,
                nodes,
                trace,
            )?;
            let pivot_rank = rank_to_sym.len() as u8;
            let right_child = deserialize_child(
                bytes,
                pos,
                tree_depth + 1,
                max_syms,
                seen,
                sym_to_rank,
                rank_to_sym,
                nodes,
                trace,
            )?;
            nodes[usize::from(idx)] = PivcoNode::Internal {
                tree_depth,
                pivot_rank,
                left_child,
                right_child,
            };
            Ok(idx)
        }
        TreeOpcode::Flat { depth: d } => {
            pivco_ensure!(
                tree_depth.saturating_add(d) <= MAX_TREE_DEPTH,
                "PivcoTree flat subtree at depth {tree_depth} + {d} exceeds max depth {MAX_TREE_DEPTH}"
            );
            let count = 1usize << d;
            pivco_ensure!(
                bytes.len().saturating_sub(*pos) >= count,
                "Unexpected EOF reading PivcoTree flat subtree of depth {d}"
            );
            let base_rank = rank_to_sym.len() as u8;
            // One pass over the run with the checks folded together, then one error check:
            // flat runs hold up to 256 symbols, and this is most of a tree's parse.
            let syms = &bytes[*pos..*pos + count];
            let mut bad = false;
            for &sym in syms {
                let i = usize::from(sym);
                bad |= i >= max_syms || seen[i];
                seen[i] = true;
                sym_to_rank[i] = rank_to_sym.len() as u8;
                rank_to_sym.push(sym);
            }
            if bad {
                return Err(flat_symbol_error(syms, max_syms));
            }
            trace.field(
                *pos,
                *pos + count,
                Field::FlatSymbols {
                    node: nodes.len() as u16,
                    base_rank,
                },
            );
            *pos += count;
            pivco_ensure!(
                nodes.len() < MAX_TREE_NODES,
                "PivcoTree has more than {MAX_TREE_NODES} nodes"
            );
            let idx = nodes.len() as u16;
            nodes.push(PivcoNode::Flat {
                depth: d,
                base_rank,
            });
            Ok(idx)
        }
        TreeOpcode::Leaf => pivco_bail!("PivcoTree leaf where a subtree was expected"),
    }
}

/// The code lengths [`PivcoTree::from_histogram_with_options`] gives `counts` in Huffman mode,
/// without building the tree: what a tree would cost before deciding to build it.
pub(crate) fn huffman_code_lens(
    counts: &[u64; MAX_SYMBOLS],
    max_depth: u8,
    effort: JointEffort,
    pha_enabled: bool,
    block_size: usize,
) -> [u8; MAX_SYMBOLS] {
    let mut out = [0u8; MAX_SYMBOLS];
    let mut active_buf = [(0u8, 0u64); MAX_SYMBOLS];
    let mut n_active = 0usize;
    for (s, &c) in counts.iter().enumerate() {
        if c > 0 {
            active_buf[n_active] = (s as u8, c);
            n_active += 1;
        }
    }
    let active = &active_buf[..n_active];
    match *active {
        [] => out[0] = 1,
        [(sym, _)] => out[usize::from(sym)] = 1,
        _ => {
            let eff_max_depth = max_depth.max(min_depth_for_leaves(active.len()));
            let mut sym_lens = build_lengths_two_queue(active);
            if sym_lens.iter().any(|&(_, len, _)| len > eff_max_depth) {
                clamp_kraft_lengths(&mut sym_lens, eff_max_depth);
            }
            for &(sym, len, _) in &sym_lens {
                out[usize::from(sym)] = len;
            }
            if effort != JointEffort::Plain {
                let _ = joint_optimize_lengths_bounded(
                    counts,
                    &mut out,
                    effort,
                    pha_enabled,
                    block_size,
                    MAX_SYMBOLS,
                    eff_max_depth,
                );
            }
        }
    }
    out
}

/// Builds a length-limited (`<= max_depth`) flat-aware Huffman tree using van Leeuwen's `O(n)`
/// two-queue length builder, optional joint length/shape optimization, and Marcin Żukowski's
/// set-bit chunk decomposition (`PIVCO_TREE_MODE_OPTIMIZED`).
#[expect(clippy::too_many_arguments)]
fn build_huffman_raw(
    counts: &[u64; MAX_SYMBOLS],
    active: &[(u8, u64)],
    max_depth: u8,
    effort: JointEffort,
    pha_enabled: bool,
    block_size: usize,
    max_syms: usize,
    arena: &mut RawNodeArena,
) -> u16 {
    let mut sym_lens = build_lengths_two_queue(active);
    let max_len = sym_lens.iter().map(|&(_, len, _)| len).max().unwrap_or(1);
    if max_len > max_depth {
        clamp_kraft_lengths(&mut sym_lens, max_depth);
    }
    if effort != JointEffort::Plain {
        let mut code_lens = [0u8; MAX_SYMBOLS];
        for &(sym, len, _) in &sym_lens {
            code_lens[usize::from(sym)] = len;
        }
        if joint_optimize_lengths_bounded(
            counts,
            &mut code_lens,
            effort,
            pha_enabled,
            block_size,
            max_syms,
            max_depth,
        ) {
            sym_lens.clear();
            for (sym, &len) in code_lens.iter().enumerate() {
                if len > 0 {
                    sym_lens.push((sym as u8, len, counts[sym]));
                }
            }
        }
    }
    build_flat_aware_tree(&sym_lens, arena)
}

/// Computes optimal unconstrained Huffman code lengths via van Leeuwen's `O(n)` two-queue merge.
///
/// Leaves arrive in ascending symbol order; sorting by `(weight, sym)` reproduces binary-heap
/// tie-breaking (`<=` prefers a leaf over an internal node on equal weight).
fn build_lengths_two_queue(active: &[(u8, u64)]) -> InlineVec<(u8, u8, u64), MAX_SYMBOLS> {
    let n_used = active.len();
    debug_assert!((2..=MAX_SYMBOLS).contains(&n_used));

    let mut leaves: [(u8, u64); MAX_SYMBOLS] = [(0, 0); MAX_SYMBOLS];
    for (slot, &(sym, w)) in leaves[..n_used].iter_mut().zip(active) {
        *slot = (sym, w.max(1));
    }
    leaves[..n_used].sort_unstable_by_key(|&(sym, w)| (w, sym));

    // Nodes `0..n_used` are sorted leaves; `n_used..2*n_used-1` are internal nodes in creation
    // order (monotonically non-decreasing frequency).
    let mut nfreq = [0u64; MAX_SYMBOLS * 2];
    let mut parent = [0u16; MAX_SYMBOLS * 2];
    for i in 0..n_used {
        nfreq[i] = leaves[i].1;
    }

    let mut leaf_head = 0usize;
    let mut int_head = n_used;
    let mut next_int = n_used;
    for _ in 0..(n_used - 1) {
        let first = if leaf_head < n_used
            && (int_head == next_int || nfreq[leaf_head] <= nfreq[int_head])
        {
            let idx = leaf_head;
            leaf_head += 1;
            idx
        } else {
            let idx = int_head;
            int_head += 1;
            idx
        };
        let second = if leaf_head < n_used
            && (int_head == next_int || nfreq[leaf_head] <= nfreq[int_head])
        {
            let idx = leaf_head;
            leaf_head += 1;
            idx
        } else {
            let idx = int_head;
            int_head += 1;
            idx
        };
        nfreq[next_int] = nfreq[first].saturating_add(nfreq[second]);
        parent[first] = next_int as u16;
        parent[second] = next_int as u16;
        next_int += 1;
    }

    let root = next_int - 1;
    let mut depth = [0u8; MAX_SYMBOLS * 2];
    depth[root] = 0;
    for i in (0..root).rev() {
        depth[i] = depth[usize::from(parent[i])].saturating_add(1);
    }

    let mut sym_lens = InlineVec::filled((0, 0, 0));
    for i in 0..n_used {
        let (sym, weight) = leaves[i];
        sym_lens.push((sym, depth[i].max(1), weight));
    }
    sym_lens
}

fn clamp_kraft_lengths(sym_lens: &mut [(u8, u8, u64)], max_len: u8) {
    let scale = 1i64 << max_len;
    let mut kraft = 0i64;
    for entry in sym_lens.iter_mut() {
        if entry.1 > max_len {
            entry.1 = max_len;
        }
        kraft += 1i64 << (max_len - entry.1);
    }
    // If clamping caused Kraft sum > 2^max_len, lengthen symbols with smallest weight (`< max_len`).
    if kraft > scale {
        // Order: least frequent symbols with `len < max_len` get lengthened first.
        sym_lens.sort_unstable_by_key(|&(sym, _, w)| (w, Reverse(sym)));
        while kraft > scale {
            for entry in sym_lens.iter_mut() {
                if kraft <= scale {
                    break;
                }
                if entry.1 < max_len {
                    let old_w = 1i64 << (max_len - entry.1);
                    entry.1 += 1;
                    let new_w = 1i64 << (max_len - entry.1);
                    kraft -= old_w - new_w;
                }
            }
        }
    }
    // If Kraft sum < 2^max_len, shorten most frequent symbols so tree is strictly full binary.
    if kraft < scale {
        sym_lens.sort_unstable_by_key(|&(sym, _, w)| (Reverse(w), sym));
        let mut changed = true;
        while kraft < scale && changed {
            changed = false;
            for entry in sym_lens.iter_mut() {
                if entry.1 > 1 {
                    let delta = 1i64 << (max_len - entry.1);
                    if kraft + delta <= scale {
                        entry.1 -= 1;
                        kraft += delta;
                        changed = true;
                    }
                }
            }
        }
    }
    debug_assert_eq!(kraft, scale);
}

/// Restructures Huffman code lengths into a tree maximizing `2^D` flat subtrees (`D in 2..=8`)
/// without changing any symbol's code length (`pivco-huffman`'s `PIVCO_TREE_MODE_OPTIMIZED`).
///
/// For each length `L`, the symbol count `c_L` is decomposed by its binary set bits high-to-low:
/// - bits `2..=8` form `D = bit` complete subtrees rooted at `L - bit`,
/// - bit `1` forms a `D = 1` sibling pair rooted at `L - 1`,
/// - bit `0` forms a singleton leaf at depth `L`.
///
/// Chunks are bucketed by root depth `0..=MAX_TREE_DEPTH` (preserving `L` asc and larger-bit-first
/// within ties so lone leaves always land on left children) and paired bottom-up in `O(chunks)`
/// time with zero heap allocations.
fn build_flat_aware_tree(sym_lens: &[(u8, u8, u64)], arena: &mut RawNodeArena) -> u16 {
    // Counting sort symbols by `(len, sym)` directly into `arena.complete_syms` in O(MAX_SYMBOLS).
    let mut lengths = [0u8; MAX_SYMBOLS];
    let mut sym_count = [0usize; MAX_TREE_DEPTH as usize + 1];
    let mut max_len = 0usize;
    for &(sym, len, _) in sym_lens {
        let len_usize = usize::from(len);
        lengths[usize::from(sym)] = len;
        sym_count[len_usize] += 1;
        if len_usize > max_len {
            max_len = len_usize;
        }
    }

    let mut per_len_start = [0usize; MAX_TREE_DEPTH as usize + 2];
    let mut cursor = [0usize; MAX_TREE_DEPTH as usize + 2];
    let mut acc = 0usize;
    for len in 1..=max_len {
        per_len_start[len] = acc;
        cursor[len] = acc;
        acc += sym_count[len];
    }
    per_len_start[max_len + 1] = acc;
    for (sym, &len) in lengths.iter().enumerate() {
        if len > 0 {
            let len_usize = usize::from(len);
            arena.complete_syms[cursor[len_usize]] = sym as u8;
            cursor[len_usize] += 1;
        }
    }

    let mut buckets = [[0u16; MAX_SYMBOLS]; MAX_TREE_DEPTH as usize + 1];
    let mut bucket_len = [0usize; MAX_TREE_DEPTH as usize + 1];
    for len in 1..=max_len {
        let count = sym_count[len];
        if count == 0 {
            continue;
        }
        let mut cur = per_len_start[len];
        for bit in (0..=usize::from(MAX_TREE_DEPTH)).rev() {
            if (count & (1usize << bit)) == 0 {
                continue;
            }
            if bit > usize::from(MAX_FLAT_DEPTH) {
                let chunk_bits = usize::from(MAX_FLAT_DEPTH);
                let chunk_syms = 1usize << chunk_bits;
                let num_subchunks = 1usize << (bit - chunk_bits);
                let d = len - chunk_bits;
                for _ in 0..num_subchunks {
                    let node = arena.push_complete(cur as u16, chunk_bits as u8);
                    buckets[d][bucket_len[d]] = node;
                    bucket_len[d] += 1;
                    cur += chunk_syms;
                }
            } else if bit == 0 {
                let sym = arena.complete_syms[cur];
                let node = arena.push_leaf(sym);
                buckets[len][bucket_len[len]] = node;
                bucket_len[len] += 1;
                cur += 1;
            } else {
                let n_syms = 1usize << bit;
                let d = len - bit;
                let node = arena.push_complete(cur as u16, bit as u8);
                buckets[d][bucket_len[d]] = node;
                bucket_len[d] += 1;
                cur += n_syms;
            }
        }
    }

    // Bottom-up level-by-level pairing: Kraft completeness guarantees `bucket_len[d]` is even at
    // every depth `d >= 1`, and appending merged pairs to `buckets[d - 1]` matches stable-sort
    // insertion order identically.
    for d in (1..=max_len).rev() {
        let n_d = bucket_len[d];
        debug_assert!(n_d.is_multiple_of(2));
        let mut k = 0usize;
        while k + 1 < n_d {
            let merged = arena.push_branch(buckets[d][k], buckets[d][k + 1]);
            buckets[d - 1][bucket_len[d - 1]] = merged;
            bucket_len[d - 1] += 1;
            k += 2;
        }
    }
    debug_assert_eq!(bucket_len[0], 1);
    buckets[0][0]
}

trait DpWeight: Copy + Ord {
    const ZERO: Self;
    const MAX: Self;
    fn from_u64(v: u64) -> Self;
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
}

impl DpWeight for u64 {
    const ZERO: Self = 0;
    const MAX: Self = Self::MAX;

    #[inline]
    fn from_u64(v: u64) -> Self {
        v
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.saturating_add(rhs)
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
}

impl DpWeight for u128 {
    const ZERO: Self = 0;
    const MAX: Self = Self::MAX;

    #[inline]
    fn from_u64(v: u64) -> Self {
        Self::from(v)
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.saturating_add(rhs)
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
}

/// Builds an exact length-limited (`<= max_depth`) optimal alphabetic binary tree (`sym` strictly
/// increasing left-to-right), minimizing expected code length `sum(w_i * depth_i)` so
/// `< const` / `<= const` / `> const` / `>= const` predicates evaluate directly on the tree.
///
/// Uses a two-stage Knuth-Yao dynamic program:
/// 1. Unconstrained `O(n^2)` Knuth-Yao optimal alphabetic DP. If the unconstrained optimum already
///    satisfies `depth <= max_depth` (the common case), it is globally optimal and returned directly.
/// 2. Otherwise, exact height-limited `O(n^2 * D)` Knuth-Yao DP (`D = max_depth`), exploiting the
///    quadrangle inequality `opt[h][i][j - 1] <= opt[h][i][j] <= opt[h][i + 1][j]` at each height.
fn build_order_preserving_raw(
    active_sorted: &[(u8, u64)],
    max_depth: u8,
    arena: &mut RawNodeArena,
) -> u16 {
    let n = active_sorted.len();
    debug_assert!((1..=MAX_SYMBOLS).contains(&n));
    if n == 1 {
        return arena.push_leaf(active_sorted[0].0);
    }
    if n == 2 {
        let left = arena.push_leaf(active_sorted[0].0);
        let right = arena.push_leaf(active_sorted[1].0);
        return arena.push_branch(left, right);
    }

    let total_u128: u128 = active_sorted
        .iter()
        .map(|&(_, w)| u128::from(w.max(1)))
        .sum();
    // Unconstrained depth is at most `n - 1 < 256`, so total weighted path length is `< 256 * total`
    // and summing two subproblems is `< 512 * total`. Use `u64` whenever overflow is impossible.
    if total_u128 <= u128::from(u64::MAX / 512) {
        build_optimal_alphabetic_dp::<u64>(active_sorted, max_depth, arena)
    } else {
        build_optimal_alphabetic_dp::<u128>(active_sorted, max_depth, arena)
    }
}

fn run_stage1_alphabetic_dp<W: DpWeight>(
    prefix: &[W],
    n_syms: usize,
    dp: &mut [W],
    opt: &mut [u8],
) {
    let mut col_j = [W::ZERO; MAX_SYMBOLS];
    for j in 1..n_syms {
        col_j[j] = W::ZERO;
        let i0 = j - 1;
        let w2 = prefix[j + 1].sub(prefix[i0]);
        dp[i0 * n_syms + j] = w2;
        col_j[i0] = w2;
        opt[i0 * n_syms + j] = i0 as u8;

        for i in (0..i0).rev() {
            let row_i = i * n_syms;
            let lo = usize::from(opt[row_i + (j - 1)]);
            let hi = usize::from(opt[(i + 1) * n_syms + j]).min(j - 1);
            let mut best_cost = W::MAX;
            let mut best_k = lo;
            for split in lo..=hi {
                let cost = dp[row_i + split].add(col_j[split + 1]);
                if cost < best_cost {
                    best_cost = cost;
                    best_k = split;
                }
            }
            let total = prefix[j + 1].sub(prefix[i]).add(best_cost);
            dp[row_i + j] = total;
            col_j[i] = total;
            opt[row_i + j] = best_k as u8;
        }
    }
}

fn build_optimal_alphabetic_dp<W: DpWeight>(
    active_sorted: &[(u8, u64)],
    max_depth: u8,
    arena: &mut RawNodeArena,
) -> u16 {
    let n_syms = active_sorted.len();
    debug_assert!(n_syms >= 3 && max_depth >= 2);
    let mut prefix = [W::ZERO; MAX_SYMBOLS + 1];
    let mut acc = W::ZERO;
    for (idx, &(_, w)) in active_sorted.iter().enumerate() {
        acc = acc.add(W::from_u64(w.max(1)));
        prefix[idx + 1] = acc;
    }

    // Stage 1: unconstrained O(n^2) Knuth-Yao DP. Keep `n_syms <= 64` completely on the stack!
    if n_syms <= 64 {
        let mut dp_s = [W::ZERO; 64 * 64];
        let mut opt_s = [0u8; 64 * 64];
        run_stage1_alphabetic_dp(
            &prefix[..=n_syms],
            n_syms,
            &mut dp_s[..n_syms * n_syms],
            &mut opt_s[..n_syms * n_syms],
        );
        if unconstrained_max_depth(&opt_s[..n_syms * n_syms], n_syms, 0, n_syms - 1) <= max_depth {
            return reconstruct_unconstrained(
                active_sorted,
                &opt_s[..n_syms * n_syms],
                n_syms,
                0,
                n_syms - 1,
                arena,
            );
        }
    } else {
        let mut dp = vec![W::ZERO; n_syms * n_syms];
        let mut opt = vec![0u8; n_syms * n_syms];
        run_stage1_alphabetic_dp(&prefix[..=n_syms], n_syms, &mut dp, &mut opt);
        if unconstrained_max_depth(&opt, n_syms, 0, n_syms - 1) <= max_depth {
            return reconstruct_unconstrained(active_sorted, &opt, n_syms, 0, n_syms - 1, arena);
        }
    }

    // Stage 2: exact height-limited O(n^2 * D) Knuth-Yao DP (`D = max_depth`).
    let mut dp_prev = vec![W::ZERO; n_syms * n_syms];
    let mut dp_prev_t = vec![W::ZERO; n_syms * n_syms];
    let mut dp_curr = vec![W::ZERO; n_syms * n_syms];
    let mut dp_curr_t = vec![W::ZERO; n_syms * n_syms];

    // Height `1`: only intervals of length 1 (cost 0, already on diagonal) and length 2.
    for i in 0..(n_syms - 1) {
        let val = prefix[i + 2].sub(prefix[i]);
        dp_prev[i * n_syms + (i + 1)] = val;
        dp_prev_t[(i + 1) * n_syms + i] = val;
    }

    // `opt_tables[height - 2]` stores optimal split indices for `height` (`2..max_depth`).
    let num_tables = usize::from(max_depth) - 2;
    let mut opt_tables: Vec<Vec<u8>> = (0..num_tables)
        .map(|_| vec![0u8; n_syms * n_syms])
        .collect();

    for height in 2..usize::from(max_depth) {
        let max_child = 1usize << (height - 1);
        let max_len_h = (1usize << height).min(n_syms);
        let opt_h = &mut opt_tables[height - 2];

        for j in 1..n_syms {
            let min_i = (j + 1).saturating_sub(max_len_h);
            let i0 = j - 1;
            let w2 = prefix[j + 1].sub(prefix[i0]);
            dp_curr[i0 * n_syms + j] = w2;
            dp_curr_t[j * n_syms + i0] = w2;
            opt_h[i0 * n_syms + j] = i0 as u8;

            let col_base = j * n_syms;
            for i in (min_i..i0).rev() {
                let row_i = i * n_syms;
                let feas_lo = i.max(j.saturating_sub(max_child));
                let feas_hi = (j - 1).min(i + max_child - 1);
                let lo = usize::from(opt_h[row_i + (j - 1)]).max(feas_lo);
                let hi = usize::from(opt_h[(i + 1) * n_syms + j]).min(feas_hi);

                let mut best_cost = W::MAX;
                let mut best_k = lo;
                for split in lo..=hi {
                    let cost = dp_prev[row_i + split].add(dp_prev_t[col_base + (split + 1)]);
                    if cost < best_cost {
                        best_cost = cost;
                        best_k = split;
                    }
                }
                let total = prefix[j + 1].sub(prefix[i]).add(best_cost);
                dp_curr[row_i + j] = total;
                dp_curr_t[col_base + i] = total;
                opt_h[row_i + j] = best_k as u8;
            }
        }

        core::mem::swap(&mut dp_prev, &mut dp_curr);
        core::mem::swap(&mut dp_prev_t, &mut dp_curr_t);
    }

    // Final height `max_depth`: only the root interval `(0, n_syms - 1)` is needed.
    let max_child = 1usize << (usize::from(max_depth) - 1);
    let feas_lo = (n_syms - 1).saturating_sub(max_child);
    let feas_hi = (n_syms - 2).min(max_child - 1);
    let col_base = (n_syms - 1) * n_syms;
    let mut best_cost = W::MAX;
    let mut root_k = feas_lo;
    for split in feas_lo..=feas_hi {
        let cost = dp_prev[split].add(dp_prev_t[col_base + (split + 1)]);
        if cost < best_cost {
            best_cost = cost;
            root_k = split;
        }
    }

    let left = reconstruct_limited(
        active_sorted,
        &opt_tables,
        n_syms,
        0,
        root_k,
        max_depth - 1,
        arena,
    );
    let right = reconstruct_limited(
        active_sorted,
        &opt_tables,
        n_syms,
        root_k + 1,
        n_syms - 1,
        max_depth - 1,
        arena,
    );
    arena.push_branch(left, right)
}

fn unconstrained_max_depth(opt: &[u8], n_syms: usize, lo: usize, hi: usize) -> u8 {
    if lo == hi {
        return 0;
    }
    let split = usize::from(opt[lo * n_syms + hi]);
    1 + unconstrained_max_depth(opt, n_syms, lo, split).max(unconstrained_max_depth(
        opt,
        n_syms,
        split + 1,
        hi,
    ))
}

fn reconstruct_unconstrained(
    active_sorted: &[(u8, u64)],
    opt: &[u8],
    n_syms: usize,
    lo: usize,
    hi: usize,
    arena: &mut RawNodeArena,
) -> u16 {
    if lo == hi {
        return arena.push_leaf(active_sorted[lo].0);
    }
    let split = usize::from(opt[lo * n_syms + hi]);
    let left = reconstruct_unconstrained(active_sorted, opt, n_syms, lo, split, arena);
    let right = reconstruct_unconstrained(active_sorted, opt, n_syms, split + 1, hi, arena);
    arena.push_branch(left, right)
}

fn reconstruct_limited(
    active_sorted: &[(u8, u64)],
    opt_tables: &[Vec<u8>],
    n_syms: usize,
    lo: usize,
    hi: usize,
    height: u8,
    arena: &mut RawNodeArena,
) -> u16 {
    if lo == hi {
        return arena.push_leaf(active_sorted[lo].0);
    }
    if hi == lo + 1 {
        let left = arena.push_leaf(active_sorted[lo].0);
        let right = arena.push_leaf(active_sorted[hi].0);
        return arena.push_branch(left, right);
    }
    debug_assert!(height >= 2);
    let split = usize::from(opt_tables[usize::from(height) - 2][lo * n_syms + hi]);
    let left = reconstruct_limited(
        active_sorted,
        opt_tables,
        n_syms,
        lo,
        split,
        height - 1,
        arena,
    );
    let right = reconstruct_limited(
        active_sorted,
        opt_tables,
        n_syms,
        split + 1,
        hi,
        height - 1,
        arena,
    );
    arena.push_branch(left, right)
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    #[test]
    fn parse_into_reuses_tree() -> Result<()> {
        let single = PivcoTree::from_bytes(&PivcoTree::single_symbol(9).to_bytes())?;
        let mut reused = PivcoTree::from_bytes(&[
            0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x01, 0x00, 0x02, 0x00, 0x03,
        ])?;
        reused.parse_into(&single.to_bytes(), MAX_SYMBOLS)?;
        assert_eq!(reused, single);
        assert!(reused.parse_into(&[0xff], MAX_SYMBOLS).is_err());
        assert_eq!(reused, PivcoTree::single_symbol(0));
        Ok(())
    }

    fn collect_compiled_depths(
        tree: &PivcoTree,
        node_idx: u16,
        cur_depth: u8,
        out: &mut [u8; MAX_SYMBOLS],
    ) {
        match &tree.nodes[usize::from(node_idx)] {
            PivcoNode::SingleLeaf { sym } => {
                out[usize::from(*sym)] = cur_depth;
            }
            PivcoNode::Flat { depth, base_rank } => {
                for &sym in &tree.flat_c2s(*base_rank)[..1usize << *depth] {
                    out[usize::from(sym)] = cur_depth + *depth;
                }
            }
            PivcoNode::Internal {
                left_child,
                right_child,
                ..
            } => {
                match left_child {
                    ChildSpec::Leaf(sym) => out[usize::from(*sym)] = cur_depth + 1,
                    ChildSpec::Node(idx) => collect_compiled_depths(tree, *idx, cur_depth + 1, out),
                }
                match right_child {
                    ChildSpec::Leaf(sym) => out[usize::from(*sym)] = cur_depth + 1,
                    ChildSpec::Node(idx) => collect_compiled_depths(tree, *idx, cur_depth + 1, out),
                }
            }
        }
    }

    #[test]
    fn shifted_equal_length_run_forms_maximal_flat_chunk() -> Result<()> {
        // 1 symbol at depth 2 + 5 symbols at depth 3 + 2 symbols at depth 4
        // (Kraft sum: 1/4 + 5/8 + 2/16 = 1). Pure canonical code assignment fragments the 5
        // depth-3 symbols across the 01* / 10* / 11* boundaries with zero Flat(d=2) chunks;
        // set-bit decomposition must group 4 of them into one Flat(d=2) chunk plus 1 singleton.
        let mut counts = [0u64; MAX_SYMBOLS];
        counts[0] = 250; // len 2
        counts[1] = 130; // len 3
        counts[2] = 128; // len 3
        counts[3] = 126; // len 3
        counts[4] = 124; // len 3
        counts[5] = 122; // len 3
        counts[6] = 60; // len 4
        counts[7] = 60; // len 4

        let tree = PivcoTree::from_histogram(&counts, PivcoTreeMode::Huffman, true);
        let flat_depths: Vec<u8> = tree
            .nodes
            .iter()
            .filter_map(|n| match n {
                PivcoNode::Flat { depth, .. } => Some(*depth),
                _ => None,
            })
            .collect();
        assert_eq!(flat_depths, vec![2]);

        // Verify exact Huffman code lengths are preserved.
        let mut compiled_depths = [0u8; MAX_SYMBOLS];
        collect_compiled_depths(&tree, 0, 0, &mut compiled_depths);
        assert_eq!(compiled_depths[0], 2);
        for &d in &compiled_depths[1..=5] {
            assert_eq!(d, 3);
        }
        assert_eq!(compiled_depths[6], 4);
        assert_eq!(compiled_depths[7], 4);

        // Verify lone leaves always sit on the left child in Huffman mode.
        for node in &tree.nodes {
            if let PivcoNode::Internal {
                left_child,
                right_child,
                ..
            } = node
            {
                assert!(
                    !(matches!(left_child, ChildSpec::Node(_))
                        && matches!(right_child, ChildSpec::Leaf(_))),
                    "unexpected LEAF_RIGHT internal node in Huffman mode: {node:?}"
                );
            }
        }

        let roundtrip = PivcoTree::from_bytes(&tree.to_bytes())?;
        assert_eq!(roundtrip, tree);
        Ok(())
    }

    #[test]
    fn multi_tier_shifted_runs_form_all_maximal_flat_chunks() -> Result<()> {
        // 1 sym at depth 2 (1/4) + 10 syms at depth 4 (10/16) + 4 syms at depth 5 (4/32) = 1.
        // c_4 = 10 = 8 + 2 -> Flat(d=3); c_5 = 4 -> Flat(d=2).
        let mut counts = [0u64; MAX_SYMBOLS];
        counts[0] = 2500;
        for slot in &mut counts[1..=10] {
            *slot = 625;
        }
        for slot in &mut counts[11..=14] {
            *slot = 312;
        }

        let tree = PivcoTree::from_histogram(&counts, PivcoTreeMode::Huffman, true);
        let mut flat_depths: Vec<u8> = tree
            .nodes
            .iter()
            .filter_map(|n| match n {
                PivcoNode::Flat { depth, .. } => Some(*depth),
                _ => None,
            })
            .collect();
        flat_depths.sort_unstable();
        assert_eq!(flat_depths, vec![2, 3]);

        let roundtrip = PivcoTree::from_bytes(&tree.to_bytes())?;
        assert_eq!(roundtrip, tree);
        Ok(())
    }

    #[test]
    fn large_uniform_alphabets_build_one_flat7_and_roundtrip() -> Result<()> {
        // 128 uniform symbols -> c_7 = 128 -> one Flat(d=7) subtree.
        let mut counts128 = [0u64; MAX_SYMBOLS];
        counts128[..128].fill(10);
        let tree128 = PivcoTree::from_histogram(&counts128, PivcoTreeMode::Huffman, true);
        let flat128: Vec<u8> = tree128
            .nodes
            .iter()
            .filter_map(|n| match n {
                PivcoNode::Flat { depth, .. } => Some(*depth),
                _ => None,
            })
            .collect();
        assert_eq!(flat128, vec![7]);
        assert_eq!(PivcoTree::from_bytes(&tree128.to_bytes())?, tree128);

        // Full 150 uniform symbols -> c_7 = 106 (64+32+8+2), c_8 = 44 (32+8+4).
        let mut counts150 = [0u64; MAX_SYMBOLS];
        counts150[..150].fill(10);
        let tree150 = PivcoTree::from_histogram(&counts150, PivcoTreeMode::Huffman, true);
        let mut flat150: Vec<u8> = tree150
            .nodes
            .iter()
            .filter_map(|n| match n {
                PivcoNode::Flat { depth, .. } => Some(*depth),
                _ => None,
            })
            .collect();
        flat150.sort_unstable();
        assert_eq!(flat150, vec![2, 3, 3, 5, 5, 6]);
        assert_eq!(PivcoTree::from_bytes(&tree150.to_bytes())?, tree150);

        // Exponentially skewed 40 symbols forcing length clamping to MAX_TREE_DEPTH = 11.
        let mut fib = [0u64; MAX_SYMBOLS];
        let mut a = 1u64;
        let mut b = 1u64;
        for slot in &mut fib[..40] {
            *slot = a;
            let next = a.saturating_add(b);
            a = b;
            b = next;
        }
        let tree_fib = PivcoTree::from_histogram(&fib, PivcoTreeMode::Huffman, true);
        let mut depths = [0u8; MAX_SYMBOLS];
        collect_compiled_depths(&tree_fib, 0, 0, &mut depths);
        assert!(
            depths[..40]
                .iter()
                .all(|&d| (1..=MAX_TREE_DEPTH).contains(&d))
        );
        assert_eq!(PivcoTree::from_bytes(&tree_fib.to_bytes())?, tree_fib);
        Ok(())
    }
}
