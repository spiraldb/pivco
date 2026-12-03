// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Wavelet-tree builders (`Huffman` and `OrderPreserving`) + maximal flat-subtree detection +
//! compact wire serialization for `vortex-pivco`.

#![expect(clippy::cast_possible_truncation)]

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::cmp::Reverse;

use crate::error::Result;
use crate::error::pivco_bail;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::error::pivco_err;

use crate::inspect::Field;
use crate::inspect::NodeRef;
use crate::inspect::Trace;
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
/// Uses 4 independent stripes to eliminate store-to-load forwarding stalls on skewed inputs.
pub fn accumulate_histogram(bytes: &[u8], counts: &mut [u64; MAX_SYMBOLS]) {
    if crate::simd::accumulate_histogram_simd(bytes, counts) {
        return;
    }
    let mut c0 = [0u64; MAX_SYMBOLS];
    let mut c1 = [0u64; MAX_SYMBOLS];
    let mut c2 = [0u64; MAX_SYMBOLS];
    let mut c3 = [0u64; MAX_SYMBOLS];

    let (chunks, tail) = bytes.as_chunks::<4>();
    for &[b0, b1, b2, b3] in chunks {
        c0[usize::from(b0)] += 1;
        c1[usize::from(b1)] += 1;
        c2[usize::from(b2)] += 1;
        c3[usize::from(b3)] += 1;
    }
    for &b in tail {
        c0[usize::from(b)] += 1;
    }
    for i in 0..MAX_SYMBOLS {
        counts[i] = counts[i].saturating_add(c0[i] + c1[i] + c2[i] + c3[i]);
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
    /// Alphabet-ordered probability-bisected tree (`max(left) < min(right)` at every node),
    /// enabling direct `<` / `<=` / `>` / `>=` range predicate pushdown on node bitmaps.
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
    /// DFS pre-order execution nodes (`nodes[0]` is the root).
    pub(crate) nodes: NodeVec,
    /// Maps symbol `0..256` -> contiguous DFS leaf rank `0..num_leaves`.
    pub(crate) sym_to_rank: [u8; MAX_SYMBOLS],
    /// Maps contiguous DFS leaf rank `0..num_leaves` -> symbol byte `0..=255`.
    pub(crate) rank_to_sym: RankVec,
    /// Maximum number of nested `Internal` nodes on any root-to-leaf path (`0` when root is
    /// `SingleLeaf` or `Flat`), bounding per-level bitmap scratch in `DecodeWorkspace`.
    pub(crate) max_internal_depth: u8,
}

#[derive(Clone, PartialEq, Eq)]
enum RawTree {
    Leaf(u8),
    Branch(Box<RawTree>, Box<RawTree>),
    /// A complete subtree over `2^d` (`d >= 1`) symbols in code order, kept as one allocation
    /// rather than `2^(d+1) - 2` boxed nodes.
    Complete(Box<[u8]>),
}

impl RawTree {
    /// The depth `d <= limit` if this is a complete subtree of `2^d` leaves, else `None`. Stops at
    /// the first leaf that rules it out, so the check is cheap on the lopsided upper levels.
    fn complete_depth(&self, limit: u8) -> Option<u8> {
        match self {
            Self::Leaf(_) => Some(0),
            Self::Branch(l, r) => {
                let d = l.complete_depth(limit.checked_sub(1)?)?;
                r.is_complete_of(d).then_some(d + 1)
            }
            Self::Complete(syms) => {
                let d = syms.len().trailing_zeros() as u8;
                (d <= limit).then_some(d)
            }
        }
    }

    fn is_complete_of(&self, depth: u8) -> bool {
        match self {
            Self::Leaf(_) => depth == 0,
            Self::Branch(l, r) => {
                depth > 0 && l.is_complete_of(depth - 1) && r.is_complete_of(depth - 1)
            }
            Self::Complete(syms) => syms.len() == 1 << depth,
        }
    }

    fn collect_leaves(&self, out: &mut Vec<u8>) {
        match self {
            Self::Leaf(s) => out.push(*s),
            Self::Branch(l, r) => {
                l.collect_leaves(out);
                r.collect_leaves(out);
            }
            Self::Complete(syms) => out.extend_from_slice(syms),
        }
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
        let active: Vec<(u8, u64)> = (0..MAX_SYMBOLS)
            .filter(|&s| counts[s] > 0)
            .map(|s| (s as u8, counts[s]))
            .collect();

        if active.is_empty() {
            return Self::single_symbol(0);
        }
        if active.len() == 1 {
            return Self::single_symbol(active[0].0);
        }

        let raw_root = match mode {
            PivcoTreeMode::Huffman => build_huffman_raw(&active),
            PivcoTreeMode::OrderPreserving => build_order_preserving_raw(&active, 0),
        };

        Self::compile_raw_tree(&raw_root, allow_flat)
    }

    /// Builds a flat-aware Huffman [`PivcoTree`] directly from per-symbol code lengths (`0` =
    /// unused, `1..=11` = code length), matching `pivco_build_table_from_code_lens` in
    /// `pivco-huffman`.
    ///
    /// Returns an error if no symbol has a non-zero length, if any length exceeds
    /// [`MAX_CODE_LEN`], or if the code lengths do not form a complete prefix-free code
    /// (Kraft sum `!= 2^max_len`).
    pub fn from_code_lens(code_lens: &[u8; MAX_SYMBOLS], allow_flat: bool) -> Result<Self> {
        let mut sym_lens: Vec<(u8, u8, u64)> = Vec::new();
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
        if sym_lens.len() == 1 {
            return Ok(Self::single_symbol(sym_lens[0].0));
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

        let raw_root = build_flat_aware_tree(&sym_lens);
        Ok(Self::compile_raw_tree(&raw_root, allow_flat))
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
        let mut sym_to_rank = [0u8; MAX_SYMBOLS];
        sym_to_rank[usize::from(sym)] = 0;
        let mut nodes = NodeVec::filled(EMPTY_NODE);
        nodes.push(PivcoNode::SingleLeaf { sym });
        let mut rank_to_sym = RankVec::filled(0);
        rank_to_sym.push(sym);
        Self {
            is_order_preserving: true,
            nodes,
            sym_to_rank,
            rank_to_sym,
            max_internal_depth: 0,
        }
    }

    fn compile_raw_tree(raw_root: &RawTree, allow_flat: bool) -> Self {
        let mut leaves = Vec::new();
        raw_root.collect_leaves(&mut leaves);
        let mut rank_to_sym = RankVec::filled(0);
        for &sym in &leaves {
            rank_to_sym.push(sym);
        }
        let mut sym_to_rank = [0u8; MAX_SYMBOLS];
        for (rank, &sym) in rank_to_sym.iter().enumerate() {
            sym_to_rank[usize::from(sym)] = rank as u8;
        }
        let is_order_preserving = rank_to_sym.windows(2).all(|w| w[0] < w[1]);

        let mut nodes = NodeVec::filled(EMPTY_NODE);
        compile_subtree(raw_root, 0, &mut 0u16, allow_flat, &mut nodes);
        let max_internal_depth = compute_max_internal_depth(&nodes);
        Self {
            is_order_preserving,
            nodes,
            sym_to_rank,
            rank_to_sym,
            max_internal_depth,
        }
    }

    /// Compactly serializes the tree as pre-order node opcodes (`0x00` = leaf, `0x01` = internal,
    /// `0x02..=0x06` = flat subtree of depth `d` followed by `2^d` symbol bytes).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.nodes.len() * 4);
        serialize_node(self, 0, &mut out);
        out
    }

    /// Reconstructs a validated [`PivcoTree`] from serialized pre-order opcode bytes, accepting
    /// any byte symbol in `0..=255`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_bytes_bounded(bytes, MAX_SYMBOLS)
    }

    /// Reconstructs a validated [`PivcoTree`] from serialized pre-order opcode bytes, rejecting
    /// any leaf symbol `>= max_syms`, for streams whose alphabet is smaller than a byte.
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
        self.sym_to_rank = [0u8; MAX_SYMBOLS];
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

        self.is_order_preserving = self.rank_to_sym.windows(2).all(|w| w[0] < w[1]);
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

fn compile_subtree(
    tree: &RawTree,
    tree_depth: u8,
    next_rank: &mut u16,
    allow_flat: bool,
    nodes: &mut NodeVec,
) -> u16 {
    let idx = nodes.len() as u16;
    nodes.push(PivcoNode::SingleLeaf { sym: 0 }); // placeholder

    let expanded;
    let tree = match tree {
        RawTree::Complete(syms)
            if !allow_flat
                || !(MIN_FLAT_DEPTH..=MAX_FLAT_DEPTH)
                    .contains(&(syms.len().trailing_zeros() as u8)) =>
        {
            expanded = expand_complete(syms);
            &expanded
        }
        _ => tree,
    };
    match tree {
        RawTree::Leaf(sym) => {
            *next_rank += 1;
            nodes[usize::from(idx)] = PivcoNode::SingleLeaf { sym: *sym };
        }
        RawTree::Complete(syms) => {
            let base_rank = *next_rank as u8;
            *next_rank += syms.len() as u16;
            nodes[usize::from(idx)] = PivcoNode::Flat {
                depth: syms.len().trailing_zeros() as u8,
                base_rank,
            };
        }
        RawTree::Branch(left, right) => {
            let flat_depth = if allow_flat {
                tree.complete_depth(MAX_FLAT_DEPTH)
            } else {
                None
            };
            if let Some(min_d) = flat_depth.filter(|&d| d >= MIN_FLAT_DEPTH) {
                // Equal depths on both sides make this a complete subtree of `2^min_d` leaves,
                // which take consecutive ranks; `rank_to_sym` already holds them in code order.
                let base_rank = *next_rank as u8;
                *next_rank += 1u16 << min_d;
                nodes[usize::from(idx)] = PivcoNode::Flat {
                    depth: min_d,
                    base_rank,
                };
                return idx;
            }

            let left_spec = match left.as_ref() {
                RawTree::Leaf(s) => {
                    *next_rank += 1;
                    ChildSpec::Leaf(*s)
                }
                other => ChildSpec::Node(compile_subtree(
                    other,
                    tree_depth + 1,
                    next_rank,
                    allow_flat,
                    nodes,
                )),
            };
            let pivot_rank = *next_rank as u8;
            let right_spec = match right.as_ref() {
                RawTree::Leaf(s) => {
                    *next_rank += 1;
                    ChildSpec::Leaf(*s)
                }
                other => ChildSpec::Node(compile_subtree(
                    other,
                    tree_depth + 1,
                    next_rank,
                    allow_flat,
                    nodes,
                )),
            };

            nodes[usize::from(idx)] = PivcoNode::Internal {
                tree_depth,
                pivot_rank,
                left_child: left_spec,
                right_child: right_spec,
            };
        }
    }
    idx
}

const MIN_FLAT_DEPTH: u8 = TreeOpcode::MIN_FLAT_DEPTH;
const MAX_FLAT_DEPTH: u8 = TreeOpcode::MAX_FLAT_DEPTH;

/// Canonical serialized tree bytes for an empty array: a leaf for symbol `0`.
pub const EMPTY_TREE_BYTES: [u8; 2] = [TreeOpcode::Leaf.to_byte(), 0];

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

/// Builds a length-limited (`<= 11`) flat-aware Huffman tree using van Leeuwen's `O(n)` two-queue
/// length builder and Marcin Żukowski's set-bit chunk decomposition (`PIVCO_TREE_MODE_OPTIMIZED`).
/// The code lengths [`PivcoTree::from_histogram`] gives `counts` in Huffman mode, without
/// building the tree: what a tree would cost before deciding to build it.
pub(crate) fn huffman_code_lens(counts: &[u64; MAX_SYMBOLS]) -> [u8; MAX_SYMBOLS] {
    let mut out = [0u8; MAX_SYMBOLS];
    let active: Vec<(u8, u64)> = (0..MAX_SYMBOLS)
        .filter(|&s| counts[s] > 0)
        .map(|s| (s as u8, counts[s]))
        .collect();
    match active[..] {
        [] => out[0] = 1,
        [(sym, _)] => out[usize::from(sym)] = 1,
        _ => {
            let mut sym_lens = build_lengths_two_queue(&active);
            if sym_lens.iter().any(|&(_, len, _)| len > MAX_TREE_DEPTH) {
                clamp_kraft_lengths(&mut sym_lens, MAX_TREE_DEPTH);
            }
            for (sym, len, _) in sym_lens {
                out[usize::from(sym)] = len;
            }
        }
    }
    out
}

fn build_huffman_raw(active: &[(u8, u64)]) -> RawTree {
    let mut sym_lens = build_lengths_two_queue(active);
    let max_len = sym_lens.iter().map(|&(_, len, _)| len).max().unwrap_or(1);
    if max_len > MAX_TREE_DEPTH {
        clamp_kraft_lengths(&mut sym_lens, MAX_TREE_DEPTH);
    }
    build_flat_aware_tree(&sym_lens)
}

/// Computes optimal unconstrained Huffman code lengths via van Leeuwen's `O(n)` two-queue merge.
///
/// Leaves arrive in ascending symbol order; stably sorting by frequency reproduces binary-heap
/// tie-breaking (`<=` prefers a leaf over an internal node on equal weight).
fn build_lengths_two_queue(active: &[(u8, u64)]) -> Vec<(u8, u8, u64)> {
    let n_used = active.len();
    debug_assert!((2..=MAX_SYMBOLS).contains(&n_used));

    // Sort by weight, ties by symbol: what a stable sort of the symbol-ordered leaves gives.
    // Weights are byte counts, far below `2^56`, so one packed key orders both and sorts as
    // plain integers.
    let mut keys = [0u64; MAX_SYMBOLS];
    for (key, &(sym, w)) in keys.iter_mut().zip(active) {
        *key = (w.max(1) << 8) | u64::from(sym);
    }
    keys[..n_used].sort_unstable();
    let mut leaves: [(u8, u64); MAX_SYMBOLS] = [(0, 0); MAX_SYMBOLS];
    for (slot, &key) in leaves.iter_mut().zip(&keys[..n_used]) {
        *slot = (key as u8, key >> 8);
    }

    // Nodes `0..n_used` are sorted leaves; `n_used..2*n_used-1` are internal nodes in creation
    // order (monotonically non-decreasing frequency).
    let mut nfreq = [0u64; MAX_SYMBOLS * 2];
    let mut parent = [0usize; MAX_SYMBOLS * 2];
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
        parent[first] = next_int;
        parent[second] = next_int;
        next_int += 1;
    }

    let root = next_int - 1;
    let mut depth = [0u8; MAX_SYMBOLS * 2];
    depth[root] = 0;
    for i in (0..root).rev() {
        depth[i] = depth[parent[i]].saturating_add(1);
    }

    let mut sym_lens = Vec::with_capacity(n_used);
    for i in 0..n_used {
        let (sym, weight) = leaves[i];
        sym_lens.push((sym, depth[i].max(1), weight));
    }
    sym_lens
}

/// Orders `(w, Reverse(sym))` as one packed key: weights are byte counts, far below `2^56`.
fn clamp_order(w: u64, sym: u8) -> u64 {
    (w << 8) | u64::from(!sym)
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
        sym_lens.sort_unstable_by_key(|&(sym, _, w)| clamp_order(w, sym));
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
        sym_lens.sort_unstable_by_key(|&(sym, _, w)| Reverse(clamp_order(w, sym)));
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

/// Restructures Huffman code lengths into a tree maximizing `2^D` flat subtrees (`D in 2..=6`)
/// without changing any symbol's code length (`pivco-huffman`'s `PIVCO_TREE_MODE_OPTIMIZED`).
///
/// For each length `L`, the symbol count `c_L` is decomposed by its binary set bits high-to-low:
/// - bits `>= 7` are split into `2^(bit - 6)` chunks of `64` (`D = 6`) rooted at `L - 6`,
/// - bits `2..=6` form `D = bit` complete subtrees rooted at `L - bit`,
/// - bit `1` forms a `D = 1` sibling pair rooted at `L - 1`,
/// - bit `0` forms a singleton leaf at depth `L`.
///
/// Chunks are stably sorted by root depth ascending (keeping `L` asc and larger-bit-first within
/// ties so lone leaves always land on left children) and paired bottom-up into a full binary tree.
fn build_flat_aware_tree(sym_lens: &[(u8, u8, u64)]) -> RawTree {
    // Counting sort symbols by `(len, sym)` in O(MAX_SYMBOLS).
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

    let mut flat_items = [0u8; MAX_SYMBOLS];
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
            flat_items[cursor[len_usize]] = sym as u8;
            cursor[len_usize] += 1;
        }
    }

    let mut chunks: Vec<(u8, RawTree)> = Vec::with_capacity(sym_lens.len());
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
                // Split `2^bit` (`bit >= 9`) into `2^(bit - 8)` chunks of `256` (`D = 8`) so every
                // flat subtree stays within the `0x02..=0x08` wire opcode budget.
                let chunk_bits = usize::from(MAX_FLAT_DEPTH);
                let chunk_syms = 1usize << chunk_bits;
                let num_subchunks = 1usize << (bit - chunk_bits);
                let root_depth = (len - chunk_bits) as u8;
                for _ in 0..num_subchunks {
                    chunks.push((
                        root_depth,
                        build_complete_raw_tree(&flat_items[cur..cur + chunk_syms]),
                    ));
                    cur += chunk_syms;
                }
            } else {
                let n_syms = 1usize << bit;
                let root_depth = (len - bit) as u8;
                chunks.push((
                    root_depth,
                    build_complete_raw_tree(&flat_items[cur..cur + n_syms]),
                ));
                cur += n_syms;
            }
        }
    }

    // Stable sort by root depth ascending (preserves `L` asc, larger-bit-first within each `L`).
    chunks.sort_by_key(|&(root_depth, _)| root_depth);
    pair_chunks_bottom_up(chunks)
}

fn build_complete_raw_tree(syms: &[u8]) -> RawTree {
    debug_assert!(syms.len().is_power_of_two());
    if syms.len() == 1 {
        RawTree::Leaf(syms[0])
    } else {
        RawTree::Complete(syms.into())
    }
}

/// Spells out a [`RawTree::Complete`] node by node, for a subtree that is not stored flat.
fn expand_complete(syms: &[u8]) -> RawTree {
    if syms.len() == 1 {
        return RawTree::Leaf(syms[0]);
    }
    let mid = syms.len() / 2;
    RawTree::Branch(
        Box::new(expand_complete(&syms[..mid])),
        Box::new(expand_complete(&syms[mid..])),
    )
}

fn pair_chunks_bottom_up(mut items: Vec<(u8, RawTree)>) -> RawTree {
    // Repeatedly pair the leftmost two chunks at the deepest root depth `d` into `d - 1`.
    // Because `items` stays sorted by `root_depth` ascending and the chunk-level Kraft sum is 1,
    // the count at `max_d` is always even and the leftmost two chunks at `max_d` are adjacent.
    while items.len() > 1 {
        let max_d = items
            .iter()
            .map(|(d, _)| *d)
            .max()
            .expect("items is non-empty");
        let pos = items
            .iter()
            .position(|(d, _)| *d == max_d)
            .expect("max_d must exist in items");
        let (_, left) = items.remove(pos);
        let (d2, right) = items.remove(pos);
        debug_assert_eq!(max_d, d2);
        items.insert(
            pos,
            (max_d - 1, RawTree::Branch(Box::new(left), Box::new(right))),
        );
    }
    items.pop().expect("items has root tree").1
}

/// Builds an alphabet-ordered (`sym` strictly increasing left-to-right) probability-balanced binary
/// tree (Shannon-Fano bisection) strictly bounded to `MAX_TREE_DEPTH` (`11`) so `< const` / `== const`
/// predicates evaluate directly on the tree.
fn build_order_preserving_raw(active_sorted: &[(u8, u64)], depth: u8) -> RawTree {
    let n = active_sorted.len();
    if n == 1 {
        return RawTree::Leaf(active_sorted[0].0);
    }
    if n == 2 {
        return RawTree::Branch(
            Box::new(RawTree::Leaf(active_sorted[0].0)),
            Box::new(RawTree::Leaf(active_sorted[1].0)),
        );
    }

    // Bound each child's leaf count so the remaining depth budget `MAX_TREE_DEPTH - depth - 1`
    // always suffices (`n <= 150 <= 2^11`, so `min_split <= max_split` holds inductively).
    let remaining_child_depth = MAX_TREE_DEPTH.saturating_sub(depth + 1);
    let max_child_leaves = 1usize << remaining_child_depth;
    let min_split = n.saturating_sub(max_child_leaves).max(1);
    let max_split = max_child_leaves.min(n - 1);

    let total: u64 = active_sorted.iter().map(|&(_, w)| w).sum();
    let half = total / 2;
    let mut cum: u64 = active_sorted[..min_split - 1].iter().map(|&(_, w)| w).sum();
    let mut best_split = min_split;
    let mut best_diff = u64::MAX;
    for split in min_split..=max_split {
        cum += active_sorted[split - 1].1;
        let diff = cum.abs_diff(half);
        if diff < best_diff {
            best_diff = diff;
            best_split = split;
        }
    }

    RawTree::Branch(
        Box::new(build_order_preserving_raw(
            &active_sorted[..best_split],
            depth + 1,
        )),
        Box::new(build_order_preserving_raw(
            &active_sorted[best_split..],
            depth + 1,
        )),
    )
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
