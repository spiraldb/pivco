// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! General 256-symbol (`0..=255`) PIVCO-Huffman byte codec (`PH`, `PHA`, `OP-PH`, and `OP-PHA`).
//!
//! Modeled directly on Marcin Żukowski's [`pivco-huffman`] reference C implementation and paper
//! (*"PivCo-Huffman"*, `arXiv:2606.05765`):
//! - Full 256-byte alphabet (`0..=255`) with length-limited (`<= 11`) flat-aware Huffman trees
//!   (`PIVCO_TREE_MODE_OPTIMIZED`) or alphabet-ordered trees (`OrderPreserving`).
//! - Reusable allocation-free block encoder ([`ByteEncoder`]) and bottom-up ping-pong decoder
//!   ([`ByteDecoder`]) supporting blocks up to [`MAX_BYTE_BLOCK_SIZE`] (`32,768` bytes).
//! - Zero-heap-allocation `O(depth)` point access ([`decode_symbol_at`]) and direct spine-walking
//!   bitmap predicate pushdown ([`EncodedBytes::evaluate_predicate`]).
//! - Self-contained multi-block container ([`EncodedBytes`], [`compress_bytes`],
//!   [`decompress_bytes`], and the zero-copy [`decompress_bytes_into`]).
//!
//! [`pivco-huffman`]: https://github.com/MarcinZukowski/pivco-huffman

#![expect(clippy::cast_possible_truncation)]

mod sampled;

use alloc::vec;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

use num_traits::float::FloatCore;

#[cfg(feature = "std")]
mod parallel;
#[cfg(feature = "std")]
pub use parallel::{
    compress_bytes_parallel, compress_bytes_parallel_into, compress_bytes_with_tree_parallel_into,
    decompress_bytes_parallel, decompress_bytes_parallel_into,
};

use crate::bitmap_rans::BmArena;
use crate::bitmap_rans::LazyZeroBuf;
use crate::codec::DecodeWorkspace;
use crate::codec::MAX_BM_BYTES;
pub(crate) use crate::codec::PackedBits;
use crate::codec::PlanOp;
use crate::codec::RankPredicate;
use crate::codec::decode_block_with_slices;
use crate::codec::decode_symbol_at_block;
use crate::codec::encode_block_ranks;
use crate::codec::encode_two_leaf_block_trusted;
use crate::codec::estimate_subtree_bits;
use crate::codec::sym_arena_bytes;
use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::error::pivco_err;
use crate::format::FormatFeatures;
use crate::inspect::Field;
use crate::inspect::Trace;
use crate::joint::JointEffort;
use crate::simd::PARTITION_SLACK;
use crate::simd::all_bytes_covered;
use crate::simd::all_bytes_eq;
use crate::simd::map_bytes_lut_bounded;
use crate::simd::map_bytes_lut_checked;
use crate::simd::map_bytes_lut_unchecked;
use crate::simd::try_encode_flat_root;
use crate::tree::ChildSpec;
use crate::tree::HistogramSampling;
use crate::tree::MAX_SYMBOLS;
use crate::tree::MAX_TREE_DEPTH;
use crate::tree::MAX_TREE_NODES;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;
use crate::tree::PivcoTreeMode;
use crate::tree::accumulate_histogram;
use crate::tree::apply_joint_code_lens;
use crate::tree::histogram;
use crate::tree::huffman_code_lens;
use crate::wire::ContainerHeader;

/// Default per-block byte count, matching `PIVCO_BLOCK_SIZE` in `pivco-huffman`:
/// `16,384` on Apple Silicon (`macos` + `aarch64`) and `32,768` on other targets.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub const DEFAULT_BYTE_BLOCK_SIZE: usize = 16_384;

/// Default per-block byte count, matching `PIVCO_BLOCK_SIZE` in `pivco-huffman`:
/// `16,384` on Apple Silicon (`macos` + `aarch64`) and `32,768` on other targets.
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub const DEFAULT_BYTE_BLOCK_SIZE: usize = 32_768;

/// Default blocks per tree segment: `128 KiB` segments with the default block size (`8` on Apple
/// Silicon `16 KiB` blocks, `4` on `32 KiB` targets), matching `pivco-huffman`.
pub const DEFAULT_SEGMENT_BLOCKS: usize = (128 * 1024) / DEFAULT_BYTE_BLOCK_SIZE;

/// Flag in `block_offsets[b + 1]` indicating block `b` is stored as raw uncompressed bytes
/// (`block_len` bytes followed by `0..3` zero pad bytes to 4-byte alignment).
use crate::wire::RAW_BLOCK_BIT;

/// Mask extracting the 4-byte-aligned payload byte offset (`< 2 GiB`) from `block_offsets[i]`.
use crate::wire::BLOCK_OFFSET_MASK;

/// Maximum per-block byte count supported by the byte codec (`32,768`).
pub const MAX_BYTE_BLOCK_SIZE: usize = 32_768;

/// Configuration for the 256-symbol PIVCO-Huffman byte codec (`PH` / `PHA` / `OP-PH` / `OP-PHA`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "These independent encoder controls can be combined."
)]
pub struct ByteOptions {
    /// Tree construction strategy (`Huffman` or `OrderPreserving`).
    pub tree_mode: PivcoTreeMode,
    /// Enable adaptive skewed per-node bitmap compression (`PHA`: sparse indices + 32-lane static
    /// byte-rANS). Disable (`PH`) for maximum decode throughput.
    pub pha_enabled: bool,
    /// Enable equal-depth flat-subtree (`D in 2..=8`) packing.
    pub allow_flat: bool,
    /// Number of bytes per independent block (`1..=MAX_BYTE_BLOCK_SIZE`, or `0` for
    /// [`DEFAULT_BYTE_BLOCK_SIZE`]). This is an upper bound when adaptive sizing is enabled.
    pub block_size: usize,
    /// Allow an 8 KiB block size for Huffman PHA [`JointEffort::FastDecode`] inputs mixing
    /// raw and compressed tree segments.
    /// The selected trees and segment byte boundaries are preserved. When enabled,
    /// `block_size` is an upper bound; sizes not divisible by 8 KiB remain unchanged.
    /// Disabled by default. This changes encoded bytes but not the wire format.
    pub adaptive_block_size: bool,
    /// Blocks per segment that may get a tree of its own (`0` builds one tree for the whole
    /// input). A segment switches tree only when its own tree saves more than it costs to
    /// store, as `pivco-huffman`'s per-128 KB tables do.
    pub segment_blocks: usize,
    /// Maximum wavelet-tree depth (`1..=MAX_CODE_LEN`, or `0` for `MAX_CODE_LEN = 11`).
    /// Automatically floored to `ceil(log2(num_active_symbols))` when the active alphabet
    /// requires more than `2^max_depth` leaves.
    pub max_depth: u8,
    /// Effort tier for joint Huffman code-length / flat-shape optimization (encoder-side only).
    pub joint_effort: JointEffort,
    /// Estimate tree frequencies from stratified samples of large segments, checking the full
    /// input for absent symbols. Trades a small, data-dependent size change for faster encoding.
    /// Does not change the wire format. Disabled by default to retain exact histogram planning.
    pub sample_histogram: bool,
    /// Use develop's 4 KiB stratified sampler and segment-tree bias guard.
    /// Takes precedence over `sample_histogram` when both fields are set.
    pub sampled_histograms: bool,
    /// Sample size when histogram sampling is enabled. Conservative preserves the original
    /// 192-byte slices; smaller choices trade frequency accuracy for less counting work.
    pub histogram_sampling: HistogramSampling,
}

impl Default for ByteOptions {
    fn default() -> Self {
        Self::pha()
    }
}

impl ByteOptions {
    /// Raw wavelet-tree bitmaps + flat subtrees (`PH` mode: peak decode bandwidth, zero rANS).
    #[must_use]
    pub const fn ph() -> Self {
        Self {
            tree_mode: PivcoTreeMode::Huffman,
            pha_enabled: false,
            allow_flat: true,
            block_size: DEFAULT_BYTE_BLOCK_SIZE,
            adaptive_block_size: false,
            segment_blocks: DEFAULT_SEGMENT_BLOCKS,
            max_depth: MAX_TREE_DEPTH,
            joint_effort: JointEffort::Plain,
            sample_histogram: false,
            sampled_histograms: false,
            histogram_sampling: HistogramSampling::Conservative,
        }
    }

    /// Adaptive skewed-bitmap wavelet tree (`PHA` mode: breaks Huffman's `1.0` bit/symbol floor
    /// on skewed distributions while preserving fast SIMD decode).
    #[must_use]
    pub const fn pha() -> Self {
        Self::ph().with_pha(true)
    }

    /// Order-preserving alphabet tree + raw wavelet-tree bitmaps (`OP-PH` mode: enables direct
    /// `<` / `<=` / `>` / `>=` predicate pushdown on encoded byte blocks).
    #[must_use]
    pub const fn op_ph() -> Self {
        Self {
            tree_mode: PivcoTreeMode::OrderPreserving,
            pha_enabled: false,
            allow_flat: true,
            block_size: DEFAULT_BYTE_BLOCK_SIZE,
            adaptive_block_size: false,
            segment_blocks: DEFAULT_SEGMENT_BLOCKS,
            max_depth: MAX_TREE_DEPTH,
            joint_effort: JointEffort::Plain,
            sample_histogram: false,
            sampled_histograms: false,
            histogram_sampling: HistogramSampling::Conservative,
        }
    }

    /// Order-preserving alphabet tree + adaptive skewed-bitmap coding (`OP-PHA` mode: enables
    /// direct `<` / `<=` / `>` / `>=` predicate pushdown on encoded byte blocks).
    #[must_use]
    pub const fn op_pha() -> Self {
        Self::op_ph().with_pha(true)
    }

    /// Overrides `pha_enabled`.
    #[must_use]
    pub const fn with_pha(mut self, pha_enabled: bool) -> Self {
        self.pha_enabled = pha_enabled;
        self
    }

    /// Overrides `tree_mode`.
    #[must_use]
    pub const fn with_tree_mode(mut self, tree_mode: PivcoTreeMode) -> Self {
        self.tree_mode = tree_mode;
        self
    }

    /// Overrides `allow_flat`.
    #[must_use]
    pub const fn with_allow_flat(mut self, allow_flat: bool) -> Self {
        self.allow_flat = allow_flat;
        self
    }

    /// Overrides `block_size` (`1..=MAX_BYTE_BLOCK_SIZE`, or `0` for [`DEFAULT_BYTE_BLOCK_SIZE`]).
    #[must_use]
    pub const fn with_block_size(mut self, block_size: usize) -> Self {
        self.block_size = block_size;
        self
    }

    /// Allows smaller blocks with Huffman PHA and [`JointEffort::FastDecode`] when the input
    /// has both raw and compressed tree segments.
    /// Other effort tiers, PH and order-preserving modes keep their configured block size.
    /// Keeps the selected trees and segment byte boundaries; a caller-supplied tree
    /// has no segment hints and therefore retains the configured block size.
    #[must_use]
    pub const fn with_adaptive_block_size(mut self, enabled: bool) -> Self {
        self.adaptive_block_size = enabled;
        self
    }

    /// Overrides `segment_blocks` (`0` for one tree over the whole input).
    #[must_use]
    pub const fn with_segment_blocks(mut self, segment_blocks: usize) -> Self {
        self.segment_blocks = segment_blocks;
        self
    }

    /// Overrides `max_depth` (`1..=MAX_CODE_LEN`, or `0` for `MAX_CODE_LEN`).
    #[must_use]
    pub const fn with_max_depth(mut self, max_depth: u8) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Overrides `joint_effort` for joint Huffman code-length / flat-shape optimization.
    #[must_use]
    pub const fn with_joint_effort(mut self, effort: JointEffort) -> Self {
        self.joint_effort = effort;
        self
    }

    /// Selects develop's 256 × 16-byte stratified histogram sampler.
    #[must_use]
    pub const fn with_sampled_histograms(mut self, enabled: bool) -> Self {
        self.sampled_histograms = enabled;
        self.sample_histogram = false;
        self
    }

    /// Enables stratified histogram sampling for segments of at least 32 KiB. The encoder
    /// falls back to exact counts for run-correlated data or excessive unsampled symbols.
    /// This is independent of joint tree effort; readers need no new option or format support.
    #[must_use]
    pub const fn with_sample_histogram(mut self, enabled: bool) -> Self {
        self.sample_histogram = enabled;
        self.sampled_histograms = false;
        self
    }

    /// Enables histogram sampling with the selected sample size. The run-correlation probe
    /// and complete-alphabet scan remain enabled. The choice is encoder-only; compressed
    /// size and decode speed can change because the estimated frequencies can select a
    /// different tree. Disable sampling with [`Self::with_sample_histogram`] to restore
    /// exact histogram planning.
    #[must_use]
    pub const fn with_histogram_sampling(mut self, sampling: HistogramSampling) -> Self {
        self.sample_histogram = true;
        self.sampled_histograms = false;
        self.histogram_sampling = sampling;
        self
    }

    fn resolved_block_size(self) -> Result<usize> {
        let bs = if self.block_size == 0 {
            DEFAULT_BYTE_BLOCK_SIZE
        } else {
            self.block_size
        };
        pivco_ensure!(
            (1..=MAX_BYTE_BLOCK_SIZE).contains(&bs),
            "Pivco byte block_size {bs} must be in 1..={MAX_BYTE_BLOCK_SIZE}"
        );
        Ok(bs)
    }

    fn resolved_max_depth(self) -> Result<u8> {
        let md = if self.max_depth == 0 {
            MAX_TREE_DEPTH
        } else {
            self.max_depth
        };
        pivco_ensure!(
            (1..=MAX_TREE_DEPTH).contains(&md),
            "Pivco byte max_depth {md} must be in 1..={MAX_TREE_DEPTH}"
        );
        Ok(md)
    }
}

/// Adaptive multi-regime cache of recently used [`PivcoTree`]s for streaming / multi-chunk
/// encoding via [`ByteEncoder::compress_with_tree_cache_into`].
///
/// Holds up to 8 recently used trees alongside each tree's code lengths and baseline compressed
/// bits-per-byte. Steady-state chunks encode directly with the active tree (zero histogram, zero
/// tree planning). If a chunk hits an unseen byte or its compressed size drifts above the active
/// tree's baseline, the cache checks other cached trees in `~2 us` and only builds a new tree when
/// doing so genuinely saves bits.
#[derive(Clone, Debug, Default)]
pub struct TreeCache {
    entries: Vec<CachedTreeEntry>,
    active: usize,
    tick: u64,
    config: Option<(PivcoTreeMode, bool, u8)>,
}

#[derive(Clone, Debug)]
struct CachedTreeEntry {
    tree: PivcoTree,
    lens: [u8; MAX_SYMBOLS],
    /// Running EWMA symbol counts (`[u32; 256]`, 1 KiB) so in-place alphabet expansion preserves
    /// the real weights of previously seen symbols instead of flattening them to count `1`.
    counts: [u32; MAX_SYMBOLS],
    /// Anchored baseline compressed bits-per-byte in fixed-point `1/256` bpb (`(comp_len * 2048) / raw_len`).
    /// Never drifts upward past `init_bpb_x256 + DRIFT_MARGIN_X256 / 2` so gradual regime drift
    /// cannot "boil the frog".
    ref_bpb_x256: u32,
    init_bpb_x256: u32,
    last_used: u64,
}

impl TreeCache {
    /// Maximum number of distinct regime trees retained in the LRU cache.
    const MAX_ENTRIES: usize = 8;
    /// Moderate drift trigger (`+0.30` bpb = `77 / 256`): triggers lazy refit for next chunk
    /// without double-encoding the current chunk.
    const DRIFT_MARGIN_X256: u32 = 77;
    /// Severe drift trigger (`+0.75` bpb = `192 / 256`): triggers eager re-encode on full chunk.
    const SEVERE_DRIFT_X256: u32 = 192;
    /// Block-0 canary abort threshold (`+1.25` bpb = `320 / 256`): higher than full-chunk severe
    /// drift so single-block variance doesn't trigger false canary aborts on 64-256 KiB chunks.
    const CANARY_DRIFT_X256: u32 = 320;
    /// Minimum expected saving (`0.25` bits/byte = `64 / 256` bpb) required to switch or rebuild.
    const MIN_GAIN_X256: u32 = 64;

    /// Creates an empty [`TreeCache`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            active: 0,
            tick: 0,
            config: None,
        }
    }

    /// Clears all cached trees.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.active = 0;
        self.tick = 0;
        self.config = None;
    }

    /// Number of trees currently cached (`0..=8`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no trees are cached yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    fn bpb_x256(comp_bytes: usize, raw_bytes: usize) -> u32 {
        if raw_bytes == 0 {
            return 0;
        }
        ((comp_bytes as u64).saturating_mul(2048) / (raw_bytes as u64)).min(u64::from(u32::MAX))
            as u32
    }

    #[inline]
    fn compress_counts_u32(counts: &[u64; MAX_SYMBOLS]) -> [u32; MAX_SYMBOLS] {
        let max_c = counts.iter().copied().max().unwrap_or(0);
        let shift = (64 - max_c.leading_zeros()).saturating_sub(24);
        let mut out = [0u32; MAX_SYMBOLS];
        for (dst, &c) in out.iter_mut().zip(counts.iter()) {
            if c != 0 {
                *dst = ((c >> shift).max(1)) as u32;
            }
        }
        out
    }

    fn insert_or_evict(
        &mut self,
        tree: PivcoTree,
        counts: &[u64; MAX_SYMBOLS],
        ref_bpb_x256: u32,
    ) -> usize {
        self.tick = self.tick.wrapping_add(1);
        let lens = tree.code_lens();
        let entry = CachedTreeEntry {
            tree,
            lens,
            counts: Self::compress_counts_u32(counts),
            ref_bpb_x256,
            init_bpb_x256: ref_bpb_x256,
            last_used: self.tick,
        };
        if self.entries.len() < Self::MAX_ENTRIES {
            let idx = self.entries.len();
            self.entries.push(entry);
            self.active = idx;
            return idx;
        }
        let lru = self
            .entries
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| e.last_used)
            .map_or(0, |(i, _)| i);
        self.entries[lru] = entry;
        self.active = lru;
        lru
    }
}

/// Computes the exact PH payload length for a valid histogram of one byte block.
/// Counts total at most `MAX_BYTE_BLOCK_SIZE`, so subtree weights fit in `u32`.
/// Empty branches emit no descendants; constant nodes omit their bitmap and right-count field.
/// Only the complete header and body are padded to four bytes.
fn ph_block_size(tree: &PivcoTree, counts: &[u64; MAX_SYMBOLS]) -> usize {
    let mut weights = [0u32; crate::tree::MAX_TREE_NODES];
    let mut header = 0usize;
    let mut body = 0usize;
    for (index, node) in tree.nodes.iter().enumerate().rev() {
        let count = match *node {
            PivcoNode::SingleLeaf { sym } => counts[usize::from(sym)] as u32,
            PivcoNode::Flat { depth, base_rank } => {
                let start = usize::from(base_rank);
                let count = tree.rank_to_sym[start..start + (1usize << depth)]
                    .iter()
                    .map(|&sym| counts[usize::from(sym)] as u32)
                    .sum::<u32>();
                body += (count as usize * usize::from(depth)).div_ceil(8);
                count
            }
            PivcoNode::Internal {
                left_child,
                right_child,
                ..
            } => {
                let child_count = |child| match child {
                    ChildSpec::Leaf(sym) => counts[usize::from(sym)] as u32,
                    ChildSpec::Node(index) => weights[usize::from(index)],
                };
                let left = child_count(left_child);
                let right = child_count(right_child);
                let count = left + right;
                if count != 0 {
                    header += 1;
                    if left != 0 && right != 0 {
                        let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                            && matches!(right_child, ChildSpec::Leaf(_));
                        header += 2 * usize::from(!both_leaves);
                        body += (count as usize).div_ceil(8);
                    }
                }
                count
            }
        };
        weights[index] = count;
    }
    let prefix = if matches!(tree.nodes[0], PivcoNode::Internal { .. }) {
        (2 + header + 3) & !3
    } else {
        0
    };
    prefix + ((body + 3) & !3)
}

/// A cache scoped to one immutable tree plan / payload call. Borrowed tree identity cannot
/// outlive the call, so reusing an encoder with a different tree cannot reuse stale lengths.
#[derive(Default)]
struct PhRawProbe<'t> {
    cached_lens: Option<(&'t PivcoTree, [u8; MAX_SYMBOLS])>,
}

impl<'t> PhRawProbe<'t> {
    fn code_lens(&mut self, tree: &'t PivcoTree) -> &[u8; MAX_SYMBOLS] {
        if self
            .cached_lens
            .as_ref()
            .is_some_and(|(old, _)| !core::ptr::eq(*old, tree))
        {
            self.cached_lens = None;
        }
        &self
            .cached_lens
            .get_or_insert_with(|| (tree, tree.code_lens()))
            .1
    }
}

/// A lower bound for the exact PH payload, using only sample-proven nonempty / mixed nodes.
/// A bitmap bit counts only when the sample includes both children, hence that bitmap is
/// certainly present in the full block. Flat-code depths always count. Summing all input
/// weights is exact; omitting unproved markers and per-node byte rounding can only lower size.
fn ph_sample_lower_bound(tree: &PivcoTree, chunk: &[u8], sample: &[u16; MAX_SYMBOLS]) -> usize {
    let mut weights = [0u16; crate::tree::MAX_TREE_NODES];
    let mut mixed = [false; crate::tree::MAX_TREE_NODES];
    let mut header = 0usize;
    for (index, node) in tree.nodes.iter().enumerate().rev() {
        let count = match *node {
            PivcoNode::SingleLeaf { sym } => sample[usize::from(sym)],
            PivcoNode::Flat { depth, base_rank } => {
                let start = usize::from(base_rank);
                tree.rank_to_sym[start..start + (1usize << depth)]
                    .iter()
                    .map(|&sym| sample[usize::from(sym)])
                    .sum()
            }
            PivcoNode::Internal {
                left_child,
                right_child,
                ..
            } => {
                let child_count = |child| match child {
                    ChildSpec::Leaf(sym) => sample[usize::from(sym)],
                    ChildSpec::Node(index) => weights[usize::from(index)],
                };
                let left = child_count(left_child);
                let right = child_count(right_child);
                if left + right != 0 {
                    header += 1;
                }
                mixed[index] = left != 0 && right != 0;
                if mixed[index] {
                    header += 2 * usize::from(
                        !(matches!(left_child, ChildSpec::Leaf(_))
                            && matches!(right_child, ChildSpec::Leaf(_))),
                    );
                }
                left + right
            }
        };
        weights[index] = count;
    }
    let mut depths = [0u8; crate::tree::MAX_TREE_NODES];
    let mut lens = [0u8; MAX_SYMBOLS];
    for (index, node) in tree.nodes.iter().enumerate() {
        let depth = depths[index];
        match *node {
            PivcoNode::SingleLeaf { sym } => lens[usize::from(sym)] = depth,
            PivcoNode::Flat {
                depth: flat_depth,
                base_rank,
            } => {
                let start = usize::from(base_rank);
                for &sym in &tree.rank_to_sym[start..start + (1usize << flat_depth)] {
                    lens[usize::from(sym)] = depth + flat_depth;
                }
            }
            PivcoNode::Internal {
                left_child,
                right_child,
                ..
            } => {
                let child_depth = depth + u8::from(mixed[index]);
                for child in [left_child, right_child] {
                    match child {
                        ChildSpec::Leaf(sym) => lens[usize::from(sym)] = child_depth,
                        ChildSpec::Node(index) => depths[usize::from(index)] = child_depth,
                    }
                }
            }
        }
    }
    let bits = crate::simd::sum_byte_code_lengths(chunk, &lens);
    let prefix = if matches!(tree.nodes[0], PivcoNode::Internal { .. }) {
        (2 + header + 3) & !3
    } else {
        0
    };
    prefix + ((bits.div_ceil(8) + 3) & !3)
}

/// Only called for PH, a full alphabet, and an internal root on blocks of at least 8 KiB.
#[inline(never)]
fn ph_block_would_be_raw<'t>(
    tree: &'t PivcoTree,
    chunk: &[u8],
    probe: &mut PhRawProbe<'t>,
) -> bool {
    let lens = probe.code_lens(tree);
    let stride = chunk.len() / 8;
    let mut sampled_bits = 0usize;
    for bucket in 0..8 {
        let start = bucket * stride + (stride - 16) / 2;
        for &symbol in &chunk[start..start + 16] {
            sampled_bits += usize::from(lens[usize::from(symbol)]);
        }
    }
    let raw_padded = (chunk.len() + 3) & !3;
    if tree.nodes.len() >= 64 {
        // Retain the selected exact predictor for broad trees, including near-eight-bit ones.
        if sampled_bits * 32 < 128 * 251 {
            return false;
        }
        return ph_block_size(tree, &histogram(chunk)) >= raw_padded;
    }
    // Narrow trees must strongly suggest expansion before paying for the bound.
    if sampled_bits < 128 * 33 / 4 {
        return false;
    }
    let mut sample = [0u16; MAX_SYMBOLS];
    for bucket in 0..8 {
        let start = bucket * stride + (stride - 16) / 2;
        for &symbol in &chunk[start..start + 16] {
            sample[usize::from(symbol)] += 1;
        }
    }
    ph_sample_lower_bound(tree, chunk, &sample) >= raw_padded
}

/// Reusable single-threaded block encoder for 256-symbol byte streams (analogous to
/// `pivco_encoder_t` in `pivco-huffman`).
///
/// Pre-allocates scratch arenas once and reuses them across [`Self::encode_block`] calls without
/// per-block heap allocations.
pub struct ByteEncoder {
    ranks_root: Vec<u8>,
    /// Single ping-pong partner buffer reused across all tree depths (left compacts in place).
    part_arena: Vec<u8>,
    bm_scratch: Vec<u8>,
    rans_words: Vec<u16>,
    hdr_buf: Vec<u8>,
    seg_hists: Vec<[u64; MAX_SYMBOLS]>,
}

impl Default for ByteEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ByteEncoder {
    /// Creates an empty [`ByteEncoder`] that lazily allocates only the scratch needed by each tree.
    const fn empty() -> Self {
        Self {
            ranks_root: Vec::new(),
            part_arena: Vec::new(),
            bm_scratch: Vec::new(),
            rans_words: Vec::new(),
            hdr_buf: Vec::new(),
            seg_hists: Vec::new(),
        }
    }

    /// Creates a new [`ByteEncoder`] sized for [`DEFAULT_BYTE_BLOCK_SIZE`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_BYTE_BLOCK_SIZE)
    }

    /// Creates a new [`ByteEncoder`] pre-allocated for blocks up to `max_block_len` bytes.
    #[must_use]
    pub fn with_capacity(max_block_len: usize) -> Self {
        let cap = max_block_len.clamp(1, MAX_BYTE_BLOCK_SIZE);
        Self {
            ranks_root: vec![0u8; cap + PARTITION_SLACK],
            // Grown on first internal-node use to a single ping-pong partner buffer.
            part_arena: Vec::new(),
            bm_scratch: vec![0u8; cap.div_ceil(8)],
            rans_words: Vec::with_capacity(cap / 16),
            hdr_buf: Vec::new(),
            seg_hists: Vec::new(),
        }
    }

    /// Grows the scratch buffers for blocks of `block_len` bytes under a tree with
    /// `internal_levels` levels of internal nodes (a single ping-pong partner buffer suffices
    /// across all depths because left children compact in place).
    #[inline]
    fn ensure_capacity(&mut self, block_len: usize, internal_levels: usize) {
        let stride = block_len + PARTITION_SLACK;
        if self.ranks_root.len() < stride {
            self.ranks_root.resize(stride, 0);
        }
        if internal_levels > 0 {
            if self.part_arena.len() < stride {
                self.part_arena.resize(stride, 0);
            }
            let needed_bm = block_len.div_ceil(8);
            if self.bm_scratch.len() < needed_bm {
                self.bm_scratch.resize(needed_bm, 0);
            }
            if self.hdr_buf.capacity() < 256 {
                self.hdr_buf.reserve(256 - self.hdr_buf.len());
            }
        }
    }

    /// Encodes a single container block (`chunk`), falling back to raw uncompressed bytes (flagged
    /// with [`RAW_BLOCK_BIT`] on the returned end offset) whenever `force_raw` is set, the root is
    /// `Flat(8)`, or the encoded block (after 4-byte alignment) would not be strictly smaller than
    /// the 4-byte-aligned raw `chunk`.
    #[expect(clippy::too_many_arguments)]
    fn encode_container_block<'t>(
        &mut self,
        tree: &'t PivcoTree,
        chunk: &[u8],
        probe: &mut PhRawProbe<'t>,
        pha_enabled: bool,
        trusted_symbols: bool,
        force_raw: bool,
        payload_base: usize,
        out: &mut Vec<u8>,
    ) -> Result<u32> {
        let block_start = out.len();
        let raw_padded = (chunk.len() + 3) & !3;
        let is_raw = if force_raw
            || matches!(tree.nodes[0], PivcoNode::Flat { depth: 8, .. })
            || (!pha_enabled
                && tree.has_all_256
                && (tree.nodes.len() >= 64 || tree.max_internal_depth <= 3)
                && chunk.len() >= 8192
                && matches!(tree.nodes[0], PivcoNode::Internal { .. })
                && ph_block_would_be_raw(tree, chunk, probe))
        {
            out.extend_from_slice(chunk);
            let pad = (4 - ((out.len() - payload_base) & 3)) & 3;
            if pad > 0 {
                out.extend_from_slice(&[0u8; 3][..pad]);
            }
            true
        } else {
            self.encode_block_inner(tree, chunk, pha_enabled, trusted_symbols, out)?;
            let enc_padded = out.len() - block_start;
            if enc_padded >= raw_padded {
                out.truncate(block_start);
                out.extend_from_slice(chunk);
                let pad = (4 - ((out.len() - payload_base) & 3)) & 3;
                if pad > 0 {
                    out.extend_from_slice(&[0u8; 3][..pad]);
                }
                true
            } else {
                false
            }
        };
        debug_assert_eq!((out.len() - payload_base) & 3, 0);
        let end_off = u32::try_from(out.len() - payload_base)
            .ok()
            .filter(|&off| off <= BLOCK_OFFSET_MASK)
            .ok_or_else(|| pivco_err!("Pivco byte payload exceeds 2 GiB offset limit"))?;
        Ok(if is_raw {
            end_off | RAW_BLOCK_BIT
        } else {
            end_off
        })
    }

    /// Encodes `input` in `block_size` blocks, appending each 4-byte-padded block payload to `out`
    /// and passing `on_offset` every block's sentinel entry (`0`, then each block's end offset
    /// combined with [`RAW_BLOCK_BIT`] when stored uncompressed).
    #[expect(clippy::too_many_arguments)]
    fn encode_payload<'t>(
        &mut self,
        tree_of: impl Fn(usize) -> &'t PivcoTree,
        force_raw_of: impl Fn(usize) -> bool,
        input: &[u8],
        pha_enabled: bool,
        trusted_symbols: bool,
        block_size: usize,
        out: &mut Vec<u8>,
        mut on_offset: impl FnMut(u32),
    ) -> Result<()> {
        let base = out.len();
        on_offset(0);
        let mut probe = PhRawProbe::default();
        for (b, chunk) in input.chunks(block_size).enumerate() {
            let entry = self.encode_container_block(
                tree_of(b),
                chunk,
                &mut probe,
                pha_enabled,
                trusted_symbols,
                force_raw_of(b),
                base,
                out,
            )?;
            on_offset(entry);
        }
        Ok(())
    }

    /// Compresses `input` into a [`compress_bytes`] container appended to `out`, reusing this
    /// encoder's scratch buffers.
    ///
    /// The container is written in place: no intermediate payload, tree, or offset buffer is
    /// built or copied. On error, `out` is truncated back to its original length.
    pub fn compress_into(
        &mut self,
        input: &[u8],
        opts: ByteOptions,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let start = out.len();
        let result = self.write_container(input, opts, out);
        if result.is_err() {
            out.truncate(start);
        }
        result
    }

    /// Fits a single reusable [`PivcoTree`] to `input` under `opts` (using stratified sampling
    /// with full unseen-symbol coverage) for subsequent [`Self::compress_with_tree_into`] or
    /// [`Self::compress_with_tree_or_fallback_into`] calls across chunks `1..N`.
    ///
    /// When `cover_all_256` is `true`, every absent byte `0..=255` is given a minimum count of
    /// `1` so the resulting tree covers all 256 byte values (`100%` reuse hit rate with zero
    /// fallbacks and unchecked SIMD mapping across chunks `1..N`). Recommended for `Plain`
    /// (`ph`/`pha`) trees; keep `false` for `Shallow(D0..=D2)` where forcing 256 symbols
    /// would widen the flat alphabet.
    pub fn fit_tree(input: &[u8], opts: ByteOptions, cover_all_256: bool) -> Result<PivcoTree> {
        let block_size = opts.resolved_block_size()?;
        let max_depth = opts.resolved_max_depth()?;
        let mut counts = [0u64; MAX_SYMBOLS];
        crate::tree::sample_histogram_develop(input, &mut counts);
        if cover_all_256 {
            for c in &mut counts {
                if *c == 0 {
                    *c = 1;
                }
            }
        }
        PivcoTree::from_histogram_with_options(
            &counts,
            opts.tree_mode,
            opts.allow_flat,
            max_depth,
            opts.joint_effort,
            opts.pha_enabled,
            block_size,
        )
    }

    /// Compresses `input` into a [`compress_bytes`] container appended to `out` using a
    /// pre-built `tree`, skipping histogramming and tree planning completely.
    ///
    /// Returns an error (and truncates `out` back to its original length) if `input` contains a
    /// byte not present in `tree`. When `tree` covers all 256 bytes, the unchecked SIMD path is
    /// used; otherwise unseen bytes are detected in SIMD during the block's mapping pass with no
    /// extra scan over `input`.
    pub fn compress_with_tree_into(
        &mut self,
        input: &[u8],
        tree: &PivcoTree,
        opts: ByteOptions,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let start = out.len();
        let result = self.write_container_with_tree(input, tree, opts, out);
        if result.is_err() {
            out.truncate(start);
        }
        result
    }

    /// Compresses `input` into a [`compress_bytes`] container appended to `out`, trying `tree`
    /// first and transparently falling back to [`Self::compress_into`] (fitting a fresh tree to
    /// `input`) if `input` contains any byte not present in `tree`.
    ///
    /// Returns `Ok(true)` if `tree` was reused, or `Ok(false)` if the fallback path ran.
    pub fn compress_with_tree_or_fallback_into(
        &mut self,
        input: &[u8],
        tree: &PivcoTree,
        opts: ByteOptions,
        out: &mut Vec<u8>,
    ) -> Result<bool> {
        let start = out.len();
        match self.write_container_with_tree(input, tree, opts, out) {
            Ok(()) => return Ok(true),
            Err(e) => {
                out.truncate(start);
                if tree.has_all_256 || all_bytes_covered(input, &tree.code_lens()) {
                    return Err(e);
                }
            }
        }
        if let Err(e) = self.compress_into(input, opts, out) {
            out.truncate(start);
            return Err(e);
        }
        Ok(false)
    }

    /// Like [`Self::compress_with_tree_or_fallback_into`], but when `input` contains a byte
    /// missing from `tree`, updates `*tree` in place (preserving previously-seen symbols via a
    /// unit-count floor plus `input`'s histogram) so subsequent chunks reuse the expanded tree
    /// instead of repeatedly missing.
    pub fn compress_with_cached_tree_into(
        &mut self,
        input: &[u8],
        tree: &mut PivcoTree,
        opts: ByteOptions,
        out: &mut Vec<u8>,
    ) -> Result<bool> {
        let start = out.len();
        match self.write_container_with_tree(input, tree, opts, out) {
            Ok(()) => Ok(true),
            Err(e) => {
                out.truncate(start);
                let prev_lens = tree.code_lens();
                if tree.has_all_256 || all_bytes_covered(input, &prev_lens) {
                    return Err(e);
                }
                let block_size = opts.resolved_block_size()?;
                let max_depth = opts.resolved_max_depth()?;
                let mut counts = [0u64; MAX_SYMBOLS];
                crate::tree::sample_histogram_develop(input, &mut counts);
                // Keep all previously-seen symbols from `tree` present so future chunks stay covered.
                for (sym, &l) in prev_lens.iter().enumerate() {
                    if l != 0 && counts[sym] == 0 {
                        counts[sym] = 1;
                    }
                }
                let expanded = PivcoTree::from_histogram_with_options(
                    &counts,
                    opts.tree_mode,
                    opts.allow_flat,
                    max_depth,
                    opts.joint_effort,
                    opts.pha_enabled,
                    block_size,
                )?;
                if let Err(e) = self.write_container_with_tree(input, &expanded, opts, out) {
                    out.truncate(start);
                    return Err(e);
                }
                *tree = expanded;
                Ok(false)
            }
        }
    }

    /// Compresses `input` into a [`compress_bytes`] container appended to `out` using an adaptive
    /// [`TreeCache`].
    ///
    /// - On steady-state chunks (covered by the active tree with compressed size within `+0.30`
    ///   bits/byte of the tree's baseline), runs with zero histogramming and zero tree planning.
    /// - On unseen bytes or compression-ratio drift, checks other cached trees in `~2 us` and
    ///   either switches to a better cached tree, expands the active tree in place (for rare new
    ///   symbols in the same regime), or inserts a fresh regime tree into the LRU cache.
    ///
    /// Returns `Ok(true)` if an existing cached tree was used without building a new tree, or
    /// `Ok(false)` if a new/expanded tree was built.
    pub fn compress_with_tree_cache_into(
        &mut self,
        input: &[u8],
        cache: &mut TreeCache,
        opts: ByteOptions,
        out: &mut Vec<u8>,
    ) -> Result<bool> {
        let start = out.len();
        if input.is_empty() {
            out.extend_from_slice(&EncodedBytes::encode(input, opts)?.to_bytes()?);
            return Ok(true);
        }

        let block_size = opts.resolved_block_size()?;
        let max_depth = opts.resolved_max_depth()?;
        let cfg = (opts.tree_mode, opts.allow_flat, max_depth);
        if cache.config != Some(cfg) {
            cache.clear();
            cache.config = Some(cfg);
        }
        let build = |counts: &[u64; MAX_SYMBOLS]| {
            PivcoTree::from_histogram_with_options(
                counts,
                opts.tree_mode,
                opts.allow_flat,
                max_depth,
                opts.joint_effort,
                opts.pha_enabled,
                block_size,
            )
        };

        // Cold start: fit initial tree and record its baseline bits/byte.
        if cache.entries.is_empty() {
            let mut counts = [0u64; MAX_SYMBOLS];
            crate::tree::sample_histogram_develop(input, &mut counts);
            let tree = build(&counts)?;
            self.write_container_with_tree(input, &tree, opts, out)?;
            let bpb = TreeCache::bpb_x256(out.len() - start, input.len());
            cache.insert_or_evict(tree, &counts, bpb);
            return Ok(false);
        }

        // Fast path: try encoding directly with the active cached tree, using block 0 as a
        // canary on multi-block chunks so severe regime shifts abort after 1 block instead of
        // double-encoding the entire chunk.
        let active_idx = cache.active;
        let ref_bpb = cache.entries[active_idx].ref_bpb_x256;
        let severe_max_bpb = ref_bpb.saturating_add(TreeCache::SEVERE_DRIFT_X256);
        let canary_max_bpb = ref_bpb.saturating_add(TreeCache::CANARY_DRIFT_X256);
        let try_outcome = self.write_container_with_tree_inner(
            input,
            &cache.entries[active_idx].tree,
            opts,
            Some(canary_max_bpb),
            out,
        );

        let est_fresh_bits = |counts: &[u64; MAX_SYMBOLS], raw_bits: u64| -> u64 {
            if opts.joint_effort.is_shallow_flat() {
                let cand_lens = huffman_code_lens(
                    counts,
                    max_depth,
                    opts.joint_effort,
                    opts.pha_enabled,
                    block_size,
                );
                coded_bits(counts, &cand_lens).min(raw_bits)
            } else {
                entropy_bits(counts)
            }
        };

        match try_outcome {
            Ok(true) => {
                // Encoded cleanly without hitting block-0 canary.
                let comp_len = out.len() - start;
                let bpb = TreeCache::bpb_x256(comp_len, input.len());
                if bpb <= ref_bpb.saturating_add(TreeCache::DRIFT_MARGIN_X256) {
                    cache.tick = cache.tick.wrapping_add(1);
                    let entry = &mut cache.entries[active_idx];
                    entry.last_used = cache.tick;
                    let cap = entry
                        .init_bpb_x256
                        .saturating_add(TreeCache::DRIFT_MARGIN_X256 / 2);
                    entry.ref_bpb_x256 = ((3 * ref_bpb + bpb) / 4).min(cap);
                    return Ok(true);
                }

                // Drift detected: moderate drift (`<= SEVERE_DRIFT_X256`) updates the cache
                // lazily for the NEXT chunk without double-encoding `input`; severe drift eagerly
                // re-encodes `input` so hard regime boundaries stay tight.
                let eager_reencode = bpb > severe_max_bpb;
                let mut counts = [0u64; MAX_SYMBOLS];
                let sampled = crate::tree::sample_histogram_unpatched(input, &mut counts);
                let exact = sampled == input.len();
                let seg_sum: u64 = counts.iter().sum();
                let raw_bits = 8 * seg_sum;
                let active_bits =
                    coded_bits(&counts, &cache.entries[active_idx].lens).min(raw_bits);
                let min_gain_bits =
                    (seg_sum.saturating_mul(u64::from(TreeCache::MIN_GAIN_X256))) >> 8;

                // 1. Check other cached trees in the LRU before building anything new.
                let mut best_other: Option<(usize, u64)> = None;
                for (i, entry) in cache.entries.iter().enumerate() {
                    if i == active_idx {
                        continue;
                    }
                    let cb = coded_bits(&counts, &entry.lens);
                    if cb != u64::MAX {
                        let capped = cb.min(raw_bits);
                        if capped.saturating_add(min_gain_bits) < active_bits
                            && best_other.is_none_or(|(_, b)| capped < b)
                        {
                            best_other = Some((i, capped));
                        }
                    }
                }
                if let Some((best_i, _)) = best_other {
                    if !eager_reencode {
                        cache.tick = cache.tick.wrapping_add(1);
                        cache.active = best_i;
                        cache.entries[best_i].last_used = cache.tick;
                        return Ok(true);
                    }
                    let covered = exact
                        || cache.entries[best_i].tree.has_all_256
                        || all_bytes_covered(input, &cache.entries[best_i].lens);
                    if covered {
                        out.truncate(start);
                        self.write_container_with_tree(
                            input,
                            &cache.entries[best_i].tree,
                            opts,
                            out,
                        )?;
                        let new_bpb = TreeCache::bpb_x256(out.len() - start, input.len());
                        cache.tick = cache.tick.wrapping_add(1);
                        cache.active = best_i;
                        let entry = &mut cache.entries[best_i];
                        entry.last_used = cache.tick;
                        entry.ref_bpb_x256 = (3 * entry.ref_bpb_x256 + new_bpb) / 4;
                        return Ok(true);
                    }
                }

                // 2. Check whether a fresh tree beats `active_bits` by `min_gain_bits`.
                let mm_bias = if exact {
                    0
                } else {
                    let active_syms = counts.iter().filter(|&&c| c != 0).count() as u64;
                    (seg_sum.saturating_mul(active_syms.saturating_sub(1)) * 144)
                        / (100 * sampled as u64)
                };
                let est_new = est_fresh_bits(&counts, raw_bits);
                if active_bits > est_new.saturating_add(min_gain_bits + mm_bias) {
                    if !exact {
                        crate::simd::patch_unseen_presence(input, &mut counts);
                    }
                    let new_tree = build(&counts)?;
                    let new_lens = new_tree.code_lens();
                    let new_bits = coded_bits(&counts, &new_lens).min(raw_bits);
                    if new_bits.saturating_add(min_gain_bits) < active_bits {
                        if eager_reencode {
                            out.truncate(start);
                            self.write_container_with_tree(input, &new_tree, opts, out)?;
                            let new_bpb = TreeCache::bpb_x256(out.len() - start, input.len());
                            cache.insert_or_evict(new_tree, &counts, new_bpb);
                        } else {
                            // Lazy update: keep current output, install fresh tree for next chunk.
                            let est_bpb = ((new_bits.saturating_mul(256)) / seg_sum.max(1))
                                .min(u64::from(u32::MAX))
                                as u32;
                            cache.insert_or_evict(new_tree, &counts, est_bpb);
                        }
                        return Ok(false);
                    }
                }

                // No better tree exists (noisy/higher-entropy chunk): keep output & nudge baseline.
                cache.tick = cache.tick.wrapping_add(1);
                let entry = &mut cache.entries[active_idx];
                entry.last_used = cache.tick;
                entry.ref_bpb_x256 = (3 * ref_bpb + bpb) / 4;
                Ok(true)
            }
            Ok(false) => {
                // Block-0 canary aborted early on severe drift: sample & pick best cached or fresh
                // tree before encoding blocks `1..N-1`.
                out.truncate(start);
                let mut counts = [0u64; MAX_SYMBOLS];
                let sampled = crate::tree::sample_histogram_unpatched(input, &mut counts);
                let exact = sampled == input.len();
                let seg_sum: u64 = counts.iter().sum();
                let raw_bits = 8 * seg_sum;
                let active_bits =
                    coded_bits(&counts, &cache.entries[active_idx].lens).min(raw_bits);
                let min_gain_bits =
                    (seg_sum.saturating_mul(u64::from(TreeCache::MIN_GAIN_X256))) >> 8;

                // 1. Check other cached trees first.
                let mut best_other: Option<(usize, u64)> = None;
                for (i, entry) in cache.entries.iter().enumerate() {
                    if i == active_idx {
                        continue;
                    }
                    let cb = coded_bits(&counts, &entry.lens);
                    if cb != u64::MAX {
                        let capped = cb.min(raw_bits);
                        if capped.saturating_add(min_gain_bits) < active_bits
                            && best_other.is_none_or(|(_, b)| capped < b)
                        {
                            best_other = Some((i, capped));
                        }
                    }
                }
                if let Some((best_i, _)) = best_other {
                    let covered = exact
                        || cache.entries[best_i].tree.has_all_256
                        || all_bytes_covered(input, &cache.entries[best_i].lens);
                    if covered {
                        self.write_container_with_tree(
                            input,
                            &cache.entries[best_i].tree,
                            opts,
                            out,
                        )?;
                        let new_bpb = TreeCache::bpb_x256(out.len() - start, input.len());
                        cache.tick = cache.tick.wrapping_add(1);
                        cache.active = best_i;
                        let entry = &mut cache.entries[best_i];
                        entry.last_used = cache.tick;
                        entry.ref_bpb_x256 = (3 * entry.ref_bpb_x256 + new_bpb) / 4;
                        return Ok(true);
                    }
                }

                // 2. Check fresh tree.
                let mm_bias = if exact {
                    0
                } else {
                    let active_syms = counts.iter().filter(|&&c| c != 0).count() as u64;
                    (seg_sum.saturating_mul(active_syms.saturating_sub(1)) * 144)
                        / (100 * sampled as u64)
                };
                let est_new = est_fresh_bits(&counts, raw_bits);
                if active_bits > est_new.saturating_add(min_gain_bits + mm_bias) {
                    if !exact {
                        crate::simd::patch_unseen_presence(input, &mut counts);
                    }
                    let new_tree = build(&counts)?;
                    self.write_container_with_tree(input, &new_tree, opts, out)?;
                    let new_bpb = TreeCache::bpb_x256(out.len() - start, input.len());
                    cache.insert_or_evict(new_tree, &counts, new_bpb);
                    return Ok(false);
                }

                // Canary fired on a noisy/incompressible chunk: finish with active tree (or raw
                // fallback inside `write_container_with_tree`) and nudge baseline.
                if self
                    .write_container_with_tree(input, &cache.entries[active_idx].tree, opts, out)
                    .is_ok()
                {
                    let bpb = TreeCache::bpb_x256(out.len() - start, input.len());
                    cache.tick = cache.tick.wrapping_add(1);
                    let entry = &mut cache.entries[active_idx];
                    entry.last_used = cache.tick;
                    entry.ref_bpb_x256 = (3 * ref_bpb + bpb) / 4;
                    return Ok(true);
                }
                // Rare: block 1+ had an unseen byte after canary abort; fall through to rebuild.
                out.truncate(start);
                if !exact {
                    crate::simd::patch_unseen_presence(input, &mut counts);
                }
                let new_tree = build(&counts)?;
                self.write_container_with_tree(input, &new_tree, opts, out)?;
                let new_bpb = TreeCache::bpb_x256(out.len() - start, input.len());
                cache.insert_or_evict(new_tree, &counts, new_bpb);
                Ok(false)
            }
            Err(e) => {
                // Roll back partial output; propagate non-coverage errors (e.g. 2 GiB payload limit).
                out.truncate(start);
                if cache.entries[active_idx].tree.has_all_256
                    || all_bytes_covered(input, &cache.entries[active_idx].lens)
                {
                    return Err(e);
                }
                let mut counts = [0u64; MAX_SYMBOLS];
                crate::tree::sample_histogram_develop(input, &mut counts);
                let seg_sum: u64 = counts.iter().sum();
                let raw_bits = 8 * seg_sum;
                let min_gain_bits =
                    (seg_sum.saturating_mul(u64::from(TreeCache::MIN_GAIN_X256))) >> 8;
                let est_new = est_fresh_bits(&counts, raw_bits);

                // 1. Check if another cached tree already covers `input` well.
                let mut best_other: Option<(usize, u64)> = None;
                for (i, entry) in cache.entries.iter().enumerate() {
                    if i == active_idx {
                        continue;
                    }
                    let cb = coded_bits(&counts, &entry.lens);
                    if cb != u64::MAX {
                        let capped = cb.min(raw_bits);
                        if best_other.is_none_or(|(_, b)| capped < b) {
                            best_other = Some((i, capped));
                        }
                    }
                }
                if let Some((best_i, best_bits)) = best_other
                    && best_bits <= est_new.saturating_add(min_gain_bits * 2)
                {
                    self.write_container_with_tree(input, &cache.entries[best_i].tree, opts, out)?;
                    let new_bpb = TreeCache::bpb_x256(out.len() - start, input.len());
                    cache.tick = cache.tick.wrapping_add(1);
                    cache.active = best_i;
                    let entry = &mut cache.entries[best_i];
                    entry.last_used = cache.tick;
                    entry.ref_bpb_x256 = (3 * entry.ref_bpb_x256 + new_bpb) / 4;
                    return Ok(true);
                }

                // 2. Decide whether to expand the active tree in place (blending its EWMA
                //    symbol counts so old symbols keep their real weights) or insert a new
                //    regime tree (keeping the old regime tree in the LRU).
                let active_lens = cache.entries[active_idx].lens;
                let old_counts = cache.entries[active_idx].counts;
                let mut overlap_weight = 0u64;
                let mut overlap_bits = 0u64;
                let mut new_syms = 0usize;
                for (sym, &c) in counts.iter().enumerate() {
                    if c != 0 {
                        let l = active_lens[sym];
                        if l != 0 {
                            overlap_weight += c;
                            overlap_bits += c * u64::from(l);
                        } else {
                            new_syms += 1;
                        }
                    }
                }
                let same_regime = overlap_weight * 10 >= seg_sum * 9
                    && new_syms <= 16
                    && overlap_bits <= est_new.saturating_add(min_gain_bits * 2);

                if same_regime {
                    // Blend EWMA counts: half old counts + new chunk counts (normalized to same
                    // rough scale so neither dominates).
                    let old_sum: u64 = old_counts.iter().map(|&c| u64::from(c)).sum();
                    let mut merged = [0u64; MAX_SYMBOLS];
                    for sym in 0..MAX_SYMBOLS {
                        let oc = u64::from(old_counts[sym]);
                        let nc = counts[sym];
                        let scaled_old = if old_sum > 0 && oc > 0 {
                            ((oc.saturating_mul(seg_sum)) / old_sum / 2).max(1)
                        } else {
                            0
                        };
                        merged[sym] = scaled_old.saturating_add(nc);
                    }
                    let expanded = build(&merged)?;
                    self.write_container_with_tree(input, &expanded, opts, out)?;
                    let new_bpb = TreeCache::bpb_x256(out.len() - start, input.len());
                    cache.tick = cache.tick.wrapping_add(1);
                    let lens = expanded.code_lens();
                    cache.entries[active_idx] = CachedTreeEntry {
                        tree: expanded,
                        lens,
                        counts: TreeCache::compress_counts_u32(&merged),
                        ref_bpb_x256: new_bpb,
                        init_bpb_x256: new_bpb,
                        last_used: cache.tick,
                    };
                } else {
                    let new_tree = build(&counts)?;
                    self.write_container_with_tree(input, &new_tree, opts, out)?;
                    let new_bpb = TreeCache::bpb_x256(out.len() - start, input.len());
                    cache.insert_or_evict(new_tree, &counts, new_bpb);
                }
                Ok(false)
            }
        }
    }

    fn write_container_with_tree(
        &mut self,
        input: &[u8],
        tree: &PivcoTree,
        opts: ByteOptions,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let start = out.len();
        if let Err(e) = self.write_container_with_tree_inner(input, tree, opts, None, out) {
            out.truncate(start);
            return Err(e);
        }
        Ok(())
    }

    /// Writes a single-tree container into `out`. When `canary_max_bpb_x256` is `Some(max_bpb)`
    /// on a multi-block input, returns `Ok(false)` after block 0 if its compressed bits-per-byte
    /// exceeds `max_bpb` (so [`Self::compress_with_tree_cache_into`] can abort before blocks
    /// `1..N-1`). On error, `out` is truncated back to its original length.
    fn write_container_with_tree_inner(
        &mut self,
        input: &[u8],
        tree: &PivcoTree,
        opts: ByteOptions,
        canary_max_bpb_x256: Option<u32>,
        out: &mut Vec<u8>,
    ) -> Result<bool> {
        let block_size = opts.resolved_block_size()?;
        let _ = opts.resolved_max_depth()?;
        let len = input.len();
        if len == 0 {
            out.extend_from_slice(
                &EncodedBytes::encode_with_tree(input, tree.clone(), opts)?.to_bytes()?,
            );
            return Ok(true);
        }
        let num_blocks = len.div_ceil(block_size);
        let num_offsets = num_blocks + 1;
        let block_size_u16 = u16::try_from(block_size)
            .map_err(|_| pivco_err!("Pivco block_size exceeds u16::MAX"))?;
        out.reserve(
            ContainerHeader::BYTES + 512 + 4 * num_offsets + payload_capacity(len, block_size),
        );
        let header_start = out.len();
        let res = (|| -> Result<bool> {
            out.resize(header_start + ContainerHeader::BYTES, 0);
            let tree_start = out.len();
            tree.write_to(out);
            let tree_len = u16::try_from(out.len() - tree_start)
                .map_err(|_| pivco_err!("PivcoTree metadata exceeds u16::MAX"))?;
            let header = ContainerHeader {
                features: FormatFeatures::NONE,
                block_size: block_size_u16,
                len: len as u64,
                tree_len,
            };
            out[header_start..header_start + ContainerHeader::BYTES]
                .copy_from_slice(&header.to_bytes()?);

            // Align `block_offsets` (and `payload`) to 4 bytes relative to `header_start`.
            let offsets_pad = (4 - ((out.len() - header_start) & 3)) & 3;
            out.resize(out.len() + offsets_pad, 0);

            let offsets_start = out.len();
            out.resize(offsets_start + 4 * num_offsets, 0);
            let payload_base = out.len();
            let trusted = tree.has_all_256;
            let check_canary = canary_max_bpb_x256.filter(|_| len > block_size);
            let mut probe = PhRawProbe::default();
            for (block_idx, chunk) in input.chunks(block_size).enumerate() {
                let entry = self.encode_container_block(
                    tree,
                    chunk,
                    &mut probe,
                    opts.pha_enabled,
                    trusted,
                    false,
                    payload_base,
                    out,
                )?;
                if block_idx == 0
                    && let Some(max_bpb) = check_canary
                {
                    let blk0_comp = (entry & BLOCK_OFFSET_MASK) as usize;
                    let blk0_bpb = TreeCache::bpb_x256(blk0_comp, chunk.len());
                    if blk0_bpb > max_bpb {
                        return Ok(false);
                    }
                }
                let p = offsets_start + 4 * (block_idx + 1);
                out[p..p + 4].copy_from_slice(&entry.to_le_bytes());
            }
            Ok(true)
        })();
        if res.is_err() {
            out.truncate(header_start);
        }
        res
    }

    fn write_container(
        &mut self,
        input: &[u8],
        opts: ByteOptions,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let block_size = opts.resolved_block_size()?;
        let max_depth = opts.resolved_max_depth()?;
        let len = input.len();
        if len == 0 {
            out.extend_from_slice(&EncodedBytes::encode(input, opts)?.to_bytes()?);
            return Ok(());
        }
        let mut plan = if opts.sampled_histograms {
            let mut plan =
                sampled::fit_trees(input, opts, block_size, max_depth, &mut self.seg_hists)?;
            plan.compact_raw_tree(input.len().div_ceil(block_size));
            plan
        } else {
            plan_trees(input, opts, block_size, max_depth)?
        };
        let block_size = plan.adapt_block_size(len, block_size, opts);
        let num_blocks = len.div_ceil(block_size);
        let num_offsets = num_blocks + 1;
        let block_size_u16 = u16::try_from(block_size)
            .map_err(|_| pivco_err!("Pivco block_size exceeds u16::MAX"))?;
        out.reserve(
            ContainerHeader::BYTES
                + 512 * plan.trees.len()
                + plan.block_trees.len()
                + 4 * num_offsets
                + payload_capacity(len, block_size),
        );
        let header_start = out.len();
        out.resize(header_start + ContainerHeader::BYTES, 0);
        let tree_start = out.len();
        plan.trees[0].write_to(out);
        let tree_len = u16::try_from(out.len() - tree_start)
            .map_err(|_| pivco_err!("PivcoTree metadata exceeds u16::MAX"))?;
        plan.write_section_to(out)?;
        let header = ContainerHeader {
            features: plan.features(),
            block_size: block_size_u16,
            len: len as u64,
            tree_len,
        };
        out[header_start..header_start + ContainerHeader::BYTES]
            .copy_from_slice(&header.to_bytes()?);

        // Align `block_offsets` (and `payload`) to 4 bytes relative to `header_start`.
        let offsets_pad = (4 - ((out.len() - header_start) & 3)) & 3;
        out.resize(out.len() + offsets_pad, 0);

        let offsets_start = out.len();
        out.resize(offsets_start + 4 * num_offsets, 0);
        let payload_base = out.len();
        let mut probe = PhRawProbe::default();
        for (block_idx, chunk) in input.chunks(block_size).enumerate() {
            let entry = self.encode_container_block(
                plan.tree_of(block_idx),
                chunk,
                &mut probe,
                opts.pha_enabled,
                true,
                plan.block_force_raw(block_idx),
                payload_base,
                out,
            )?;
            let p = offsets_start + 4 * (block_idx + 1);
            out[p..p + 4].copy_from_slice(&entry.to_le_bytes());
        }
        Ok(())
    }

    /// Encodes a single block of `symbols` (`1..=MAX_BYTE_BLOCK_SIZE`) under `tree`, appending
    /// the 4-byte-padded block payload to `out`.
    ///
    /// Returns an error if `symbols` is empty, exceeds [`MAX_BYTE_BLOCK_SIZE`], or contains a byte
    /// that is not present in `tree`.
    pub fn encode_block(
        &mut self,
        tree: &PivcoTree,
        symbols: &[u8],
        pha_enabled: bool,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        self.encode_block_inner(tree, symbols, pha_enabled, false, out)
    }

    fn encode_block_inner(
        &mut self,
        tree: &PivcoTree,
        symbols: &[u8],
        pha_enabled: bool,
        trusted_symbols: bool,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let n = symbols.len();
        pivco_ensure!(
            (1..=MAX_BYTE_BLOCK_SIZE).contains(&n),
            "Pivco byte block length {n} must be in 1..={MAX_BYTE_BLOCK_SIZE}"
        );

        // Fast-path root `Flat(8)` (`256` symbols, `1` byte per code, 4-byte zero-padded),
        // `SingleLeaf` (`0` payload bytes), and trusted 2-leaf internal roots:
        // - Identity order (`sym_to_rank[i] == i`): payload is `symbols` verbatim + 0..3 zero pad bytes.
        // - Permuted order (`base_rank == 0`): map `symbols` straight into `out` + 0..3 zero pad bytes.
        if tree.is_identity_flat8 {
            out.extend_from_slice(symbols);
            let pad = (4 - (n & 3)) & 3;
            out.resize(out.len() + pad, 0);
            return Ok(());
        }
        match tree.nodes[0] {
            PivcoNode::Flat {
                depth: 8,
                base_rank: 0,
            } => {
                let start = out.len();
                let pad = (4 - (n & 3)) & 3;
                out.resize(start + n + pad, 0);
                map_bytes_lut_unchecked(symbols, &tree.sym_to_rank, &mut out[start..start + n]);
                return Ok(());
            }
            PivcoNode::Flat {
                depth: d @ 2..=7,
                base_rank: 0,
            } => {
                let start = out.len();
                if let Some(missing) = try_encode_flat_root(
                    d,
                    symbols,
                    &tree.sym_to_rank,
                    trusted_symbols || tree.has_all_256,
                    out,
                ) {
                    if missing {
                        out.truncate(start);
                        let sym = symbols
                            .iter()
                            .copied()
                            .find(|&b| tree.sym_to_rank[usize::from(b)] == 0xFF)
                            .unwrap_or_default();
                        return Err(pivco_err!("Byte {sym:#04x} is not present in PivcoTree"));
                    }
                    let nbytes = out.len() - start;
                    let pad = (4 - (nbytes & 3)) & 3;
                    out.resize(out.len() + pad, 0);
                    return Ok(());
                }
            }
            PivcoNode::SingleLeaf { sym } => {
                if !trusted_symbols && !all_bytes_eq(symbols, sym) {
                    let bad = symbols
                        .iter()
                        .copied()
                        .find(|&b| b != sym)
                        .unwrap_or_default();
                    return Err(pivco_err!("Byte {bad:#04x} is not present in PivcoTree"));
                }
                return Ok(());
            }
            PivcoNode::Internal {
                left_child: ChildSpec::Leaf(_),
                right_child: ChildSpec::Leaf(right_sym),
                ..
            } if trusted_symbols => {
                let needed_bm = n.div_ceil(8);
                if self.bm_scratch.len() < needed_bm {
                    self.bm_scratch.resize(needed_bm, 0);
                }
                return encode_two_leaf_block_trusted(
                    symbols,
                    right_sym,
                    pha_enabled,
                    &mut self.bm_scratch,
                    &mut self.rans_words,
                    &mut self.hdr_buf,
                    out,
                );
            }
            PivcoNode::Flat { .. } | PivcoNode::Internal { .. } => {}
        }

        self.ensure_capacity(n, usize::from(tree.max_internal_depth));

        if cfg!(all(target_arch = "aarch64", target_feature = "neon"))
            && (trusted_symbols || tree.has_all_256)
        {
            let leaf = match tree.nodes[0] {
                PivcoNode::Internal {
                    left_child: ChildSpec::Leaf(sym),
                    right_child: ChildSpec::Node(child),
                    ..
                } => Some((sym, false, child)),
                PivcoNode::Internal {
                    left_child: ChildSpec::Node(child),
                    right_child: ChildSpec::Leaf(sym),
                    ..
                } => Some((sym, true, child)),
                _ => None,
            };
            if let Some((sym, right, child)) = leaf {
                return crate::codec::encode_leaf_root_trusted(
                    tree,
                    symbols,
                    child,
                    sym,
                    right,
                    pha_enabled,
                    &mut self.ranks_root,
                    &mut self.bm_scratch,
                    &mut self.rans_words,
                    &mut self.part_arena,
                    &mut self.hdr_buf,
                    out,
                );
            }
        }

        if trusted_symbols || tree.has_all_256 {
            map_bytes_lut_bounded(
                symbols,
                &tree.sym_to_rank,
                tree.max_sym,
                &mut self.ranks_root[..n],
            );
        } else if map_bytes_lut_checked(
            symbols,
            &tree.sym_to_rank,
            tree.max_sym,
            &mut self.ranks_root[..n],
        ) {
            let sym = symbols
                .iter()
                .copied()
                .find(|&b| tree.sym_to_rank[usize::from(b)] == 0xFF)
                .unwrap_or_default();
            return Err(pivco_err!("Byte {sym:#04x} is not present in PivcoTree"));
        }

        encode_block_ranks(
            tree,
            &mut self.ranks_root[..n + PARTITION_SLACK],
            n,
            pha_enabled,
            &mut self.bm_scratch,
            &mut self.rans_words,
            &mut self.part_arena,
            &mut self.hdr_buf,
            out,
        )
    }
}

/// Reusable single-threaded bottom-up block decoder for 256-symbol byte streams (analogous to
/// `pivco_decoder_t` in `pivco-huffman`).
pub struct ByteDecoder {
    ws: DecodeWorkspace,
    /// Tree re-parsed in place by [`Self::decompress_into`].
    tree: PivcoTree,
    /// Byte ranges of extra segment trees (`1..`), reused across calls.
    extra_tree_spans: Vec<(usize, usize)>,
}

impl Default for ByteDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ByteDecoder {
    /// Creates a new [`ByteDecoder`] with lazily grown scratch buffers.
    #[must_use]
    pub fn new() -> Self {
        Self {
            ws: DecodeWorkspace::empty(),
            tree: PivcoTree::single_symbol(0),
            extra_tree_spans: Vec::new(),
        }
    }

    /// Creates a new [`ByteDecoder`] pre-sized for `tree` and `max_block_len`.
    #[must_use]
    pub fn for_tree(tree: &PivcoTree, max_block_len: usize) -> Self {
        Self {
            ws: DecodeWorkspace::for_tree(tree, max_block_len.min(MAX_BYTE_BLOCK_SIZE)),
            tree: PivcoTree::single_symbol(0),
            extra_tree_spans: Vec::new(),
        }
    }

    /// Decompresses a [`compress_bytes`] container straight into `out`, returning the number of
    /// bytes written.
    ///
    /// Unlike [`decompress_bytes`], this neither copies the payload nor allocates once the
    /// decoder has warmed up, and each block's last merge writes directly into `out`. `out` must
    /// be at least [`decompressed_len`] bytes long.
    pub fn decompress_into(&mut self, encoded: &[u8], out: &mut [u8]) -> Result<usize> {
        let view = ContainerView::parse(encoded, &mut self.extra_tree_spans, &mut ())?;
        pivco_ensure!(
            out.len() >= view.len,
            "Output buffer length {} < decompressed length {}",
            out.len(),
            view.len
        );
        let out = &mut out[..view.len];
        if view.all_blocks_raw() {
            return decompress_raw_container(encoded, &view, &self.extra_tree_spans, out);
        }
        if view.num_blocks() == 0 {
            let (lo, hi) = view.first_tree;
            self.tree.parse_for_decode_into(&encoded[lo..hi])?;
            for &(lo, hi) in &self.extra_tree_spans {
                self.tree.parse_for_decode_into(&encoded[lo..hi])?;
            }
            return Ok(0);
        }
        let mut current = usize::MAX;
        let mut checked_lo = 0u64;
        for b in 0..view.num_blocks() {
            let t = view.block_tree(b);
            if t != current {
                let (lo, hi) = view.tree_span(t, &self.extra_tree_spans);
                self.tree.parse_for_decode_into(&encoded[lo..hi])?;
                if t < 64 {
                    checked_lo |= 1u64 << t;
                }
                current = t;
            }
            let start = b * view.block_size;
            let block_len = (view.len - start).min(view.block_size);
            let (wire, wire_tail) = view.block_wire_with_tail(b);
            if view.block_is_raw(b) {
                out[start..start + block_len].copy_from_slice(&wire[..block_len]);
            } else {
                self.ws.decode_block_symbols_exact_with_tail(
                    &self.tree,
                    block_len,
                    wire,
                    wire_tail,
                    &mut out[start..start + block_len],
                )?;
            }
        }
        validate_unvisited_trees(
            encoded,
            &view,
            &self.extra_tree_spans,
            checked_lo,
            &mut self.tree,
        )?;
        Ok(view.len)
    }

    /// Decodes a single encoded block of `block_len` bytes directly into `out[..block_len]`
    /// without copying `ws.root_syms -> out`.
    pub fn decode_block(
        &mut self,
        tree: &PivcoTree,
        wire: &[u8],
        block_len: usize,
        out: &mut [u8],
    ) -> Result<()> {
        pivco_ensure_eq!(
            out.len(),
            block_len,
            "Output buffer length {} != block_len {block_len}",
            out.len()
        );
        if block_len == 0 {
            return Ok(());
        }
        pivco_ensure!(
            block_len <= MAX_BYTE_BLOCK_SIZE,
            "Pivco byte block length {block_len} must be in 1..={MAX_BYTE_BLOCK_SIZE}"
        );
        self.ws
            .decode_block_symbols_exact(tree, block_len, wire, out)
    }

    /// Decodes a single encoded block of `block_len` bytes and returns a borrowed slice into the
    /// decoder's internal ping-pong workspace.
    pub fn decode_block_slice(
        &mut self,
        tree: &PivcoTree,
        wire: &[u8],
        block_len: usize,
    ) -> Result<&[u8]> {
        pivco_ensure!(
            (1..=MAX_BYTE_BLOCK_SIZE).contains(&block_len),
            "Pivco byte block length {block_len} must be in 1..={MAX_BYTE_BLOCK_SIZE}"
        );
        self.ws.decode_block_symbols(tree, block_len, wire)
    }
}

/// Decodes a single byte at `pos` inside an encoded wavelet-tree block via `O(depth)` top-down
/// traversal without decoding the full block or allocating on the heap.
pub fn decode_symbol_at(tree: &PivcoTree, wire: &[u8], block_len: usize, pos: usize) -> Result<u8> {
    pivco_ensure!(
        (1..=MAX_BYTE_BLOCK_SIZE).contains(&block_len),
        "Pivco byte block length {block_len} must be in 1..={MAX_BYTE_BLOCK_SIZE}"
    );
    let mut bm_scratch = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
    decode_symbol_at_block(tree, wire, block_len, pos, &mut bm_scratch)
}

/// Byte comparison predicate for direct spine-walking pushdown on [`EncodedBytes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BytePredicate {
    /// `byte == value` (supported in all tree modes).
    Eq(u8),
    /// `byte != value` (supported in all tree modes).
    NotEq(u8),
    /// `byte < value` (requires [`PivcoTree::is_order_preserving`]).
    Lt(u8),
    /// `byte <= value` (requires [`PivcoTree::is_order_preserving`]).
    Lte(u8),
    /// `byte > value` (requires [`PivcoTree::is_order_preserving`]).
    Gt(u8),
    /// `byte >= value` (requires [`PivcoTree::is_order_preserving`]).
    Gte(u8),
}

#[derive(Clone, Copy)]
enum ResolvedBytePred {
    Const(bool),
    Spine { pred: RankPredicate, negate: bool },
}

fn resolve_byte_predicate(tree: &PivcoTree, pred: BytePredicate) -> Result<ResolvedBytePred> {
    let rank_to_sym = tree.rank_to_sym();
    match pred {
        BytePredicate::Eq(v) => Ok(match tree.rank_of(v) {
            Some(rank) => ResolvedBytePred::Spine {
                pred: RankPredicate::Eq(rank),
                negate: false,
            },
            None => ResolvedBytePred::Const(false),
        }),
        BytePredicate::NotEq(v) => Ok(match tree.rank_of(v) {
            Some(rank) => ResolvedBytePred::Spine {
                pred: RankPredicate::Eq(rank),
                negate: true,
            },
            None => ResolvedBytePred::Const(true),
        }),
        BytePredicate::Lt(v) => {
            pivco_ensure!(
                tree.is_order_preserving(),
                "Range predicate Lt requires an OrderPreserving PivcoTree"
            );
            let split = rank_to_sym.partition_point(|&s| s < v);
            Ok(split_to_lt(split, rank_to_sym.len(), false))
        }
        BytePredicate::Lte(v) => {
            pivco_ensure!(
                tree.is_order_preserving(),
                "Range predicate Lte requires an OrderPreserving PivcoTree"
            );
            let split = rank_to_sym.partition_point(|&s| s <= v);
            Ok(split_to_lt(split, rank_to_sym.len(), false))
        }
        BytePredicate::Gt(v) => {
            pivco_ensure!(
                tree.is_order_preserving(),
                "Range predicate Gt requires an OrderPreserving PivcoTree"
            );
            let split = rank_to_sym.partition_point(|&s| s <= v);
            Ok(split_to_lt(split, rank_to_sym.len(), true))
        }
        BytePredicate::Gte(v) => {
            pivco_ensure!(
                tree.is_order_preserving(),
                "Range predicate Gte requires an OrderPreserving PivcoTree"
            );
            let split = rank_to_sym.partition_point(|&s| s < v);
            Ok(split_to_lt(split, rank_to_sym.len(), true))
        }
    }
}

fn split_to_lt(split: usize, num_leaves: usize, negate: bool) -> ResolvedBytePred {
    if split == 0 {
        ResolvedBytePred::Const(negate)
    } else if split >= num_leaves {
        ResolvedBytePred::Const(!negate)
    } else {
        ResolvedBytePred::Spine {
            pred: RankPredicate::Lt(split as u8),
            negate,
        }
    }
}

/// Multi-block PIVCO-Huffman encoded byte buffer supporting fast full decode, sliced range decode,
/// `O(depth)` point access, direct bitmap predicate pushdown, and compact binary serialization.
///
/// Every read goes through [`Self::as_view`], the borrowed [`BytesView`] a host that stores the
/// trees, block offsets and payload in buffers of its own builds with [`BytesView::try_new`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedBytes {
    len: usize,
    block_size: usize,
    /// The trees blocks are coded with; `trees[0]` is the stream's first tree.
    trees: Vec<PivcoTree>,
    /// One little-endian `u16` index into `trees` per block, or empty when there is one tree.
    block_trees: Vec<u8>,
    /// `num_blocks + 1` little-endian `u32` offsets into `payload` (empty when `len == 0`).
    block_offsets: Vec<u8>,
    payload: Vec<u8>,
}

impl EncodedBytes {
    /// Encodes `input` into a multi-block [`EncodedBytes`] using a tree fitted to `input`'s byte
    /// histogram. If every block is already guaranteed raw, a single-leaf placeholder
    /// replaces the unused tree metadata; its alphabet does not describe the raw bytes.
    pub fn encode(input: &[u8], opts: ByteOptions) -> Result<Self> {
        let block_size = opts.resolved_block_size()?;
        let max_depth = opts.resolved_max_depth()?;
        let plan = plan_trees(input, opts, block_size, max_depth)?;
        Self::encode_with_plan(input, plan, opts, true)
    }

    /// Encodes `input` using a caller-supplied [`PivcoTree`] (for example, built from a sample
    /// histogram or [`PivcoTree::from_code_lens`]).
    pub fn encode_with_tree(input: &[u8], tree: PivcoTree, opts: ByteOptions) -> Result<Self> {
        Self::encode_with_plan(
            input,
            TreePlan {
                trees: vec![tree],
                block_trees: Vec::new(),
                raw_segs: Vec::new(),
                segment_blocks: 0,
            },
            opts,
            false,
        )
    }

    fn encode_with_plan(
        input: &[u8],
        mut plan: TreePlan,
        opts: ByteOptions,
        trusted_symbols: bool,
    ) -> Result<Self> {
        let block_size = opts.resolved_block_size()?;
        let block_size = plan.adapt_block_size(input.len(), block_size, opts);
        let _ = opts.resolved_max_depth()?;
        let len = input.len();
        if len == 0 {
            return Ok(Self {
                len: 0,
                block_size,
                trees: plan.trees,
                block_trees: Vec::new(),
                block_offsets: Vec::new(),
                payload: Vec::new(),
            });
        }

        let num_blocks = len.div_ceil(block_size);
        let mut block_offsets = Vec::with_capacity(4 * (num_blocks + 1));
        let mut payload = Vec::with_capacity(payload_capacity(len, block_size));
        let mut encoder = ByteEncoder::empty();
        encoder.encode_payload(
            |b| plan.tree_of(b),
            |b| plan.block_force_raw(b),
            input,
            opts.pha_enabled,
            trusted_symbols,
            block_size,
            &mut payload,
            |off| block_offsets.extend_from_slice(&off.to_le_bytes()),
        )?;

        Ok(Self {
            len,
            block_size,
            trees: plan.trees,
            block_trees: plan.block_trees,
            block_offsets,
            payload,
        })
    }

    /// Borrows this stream as a [`BytesView`], through which every read is served.
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> BytesView<'_> {
        BytesView {
            len: self.len,
            block_size: self.block_size,
            trees: &self.trees,
            block_trees: &self.block_trees,
            offsets: &self.block_offsets,
            payload: &self.payload,
        }
    }

    /// Total uncompressed byte length.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the encoded stream is empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Per-block byte capacity used to partition the stream.
    #[inline]
    #[must_use]
    pub const fn block_size(&self) -> usize {
        self.block_size
    }

    /// Number of encoded blocks.
    #[inline]
    #[must_use]
    pub fn num_blocks(&self) -> usize {
        self.as_view().num_blocks()
    }

    /// The stream's first tree, which codes non-raw blocks unless the stream is segmented.
    /// Automatically encoded all-raw streams may store a single-leaf placeholder.
    #[inline]
    #[must_use]
    pub fn tree(&self) -> &PivcoTree {
        &self.trees[0]
    }

    /// Every tree in the stream, in the order the container stores them.
    #[inline]
    #[must_use]
    pub fn trees(&self) -> &[PivcoTree] {
        &self.trees
    }

    /// The tree associated with block `block_idx`; raw blocks do not use its alphabet.
    #[inline]
    #[must_use]
    pub fn block_tree(&self, block_idx: usize) -> &PivcoTree {
        &self.trees[block_tree_index(&self.block_trees, block_idx)]
    }

    /// One little-endian `u16` index into [`Self::trees`] per block, or empty when the stream has
    /// a single tree.
    #[inline]
    #[must_use]
    pub fn block_trees_le(&self) -> &[u8] {
        &self.block_trees
    }

    /// Raw 4-byte-aligned concatenated block payload bytes.
    #[inline]
    #[must_use]
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }

    /// Sentinel block byte offsets (`num_blocks + 1` entries, or none when the stream is empty)
    /// into [`Self::payload`].
    #[inline]
    #[allow(clippy::must_use_candidate)]
    pub fn block_offsets(&self) -> impl ExactSizeIterator<Item = u32> + Clone + '_ {
        self.block_offsets
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
    }

    /// [`Self::block_offsets`] as the little-endian `u32` words a host stores and passes back to
    /// [`BytesView::try_new`].
    #[inline]
    #[must_use]
    pub fn block_offsets_le(&self) -> &[u8] {
        &self.block_offsets
    }

    /// Compressed payload size in bytes (excluding the tree and block offset table).
    #[inline]
    #[must_use]
    pub fn compressed_bytes(&self) -> usize {
        self.payload.len()
    }

    /// Decodes the full byte stream into a newly allocated `Vec<u8>`.
    pub fn decode(&self) -> Result<Vec<u8>> {
        self.as_view().decode()
    }

    /// Decodes the full byte stream into `out` (`out.len()` must equal [`Self::len`]).
    pub fn decode_into(&self, out: &mut [u8]) -> Result<()> {
        self.as_view().decode_into(out)
    }

    /// Decodes only the blocks overlapping `start..end`, returning the sliced byte range.
    pub fn decode_range(&self, start: usize, end: usize) -> Result<Vec<u8>> {
        self.as_view().decode_range(start, end)
    }

    /// Decodes bytes `start..end` into `out[..end - start]` through a reusable `decoder`, without
    /// allocating once the decoder has grown to this container's block size.
    ///
    /// # Errors
    /// Returns an error if the range is out of bounds, `out` is shorter than the range, or a
    /// block is malformed.
    pub fn decode_range_into(
        &self,
        start: usize,
        end: usize,
        decoder: &mut ByteDecoder,
        out: &mut [u8],
    ) -> Result<()> {
        self.as_view().decode_range_into(start, end, decoder, out)
    }

    /// Decodes a single byte at `index` in `O(depth)` time without decoding the surrounding block.
    pub fn get(&self, index: usize) -> Result<u8> {
        self.as_view().get(index)
    }

    /// Evaluates `pred` across all bytes by walking only the `O(depth)` wavelet-tree spine of
    /// each block (never decoding sibling subtrees).
    ///
    /// Returns an LSB-first packed bitmask of length `self.len().div_ceil(8)` with trailing bits
    /// above `self.len()` cleared to zero.
    pub fn evaluate_predicate(&self, pred: BytePredicate) -> Result<Vec<u8>> {
        self.as_view().evaluate_predicate(pred)
    }

    /// Writes the packed bitmask of [`Self::evaluate_predicate`] into
    /// `out[..self.len().div_ceil(8)]` through a reusable workspace, without allocating once `ws`
    /// has grown to this container's trees and block size.
    ///
    /// # Errors
    /// Returns an error if `out` is shorter than `self.len().div_ceil(8)` bytes, the predicate
    /// does not apply to a tree, or a block is malformed.
    pub fn evaluate_predicate_into(
        &self,
        pred: BytePredicate,
        ws: &mut DecodeWorkspace,
        out: &mut [u8],
    ) -> Result<()> {
        self.as_view().evaluate_predicate_into(pred, ws, out)
    }

    /// Serializes this [`EncodedBytes`] into a self-contained binary representation.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let plan = TreePlanRef {
            trees: &self.trees,
            block_trees: &self.block_trees,
        };
        let block_size_u16 = u16::try_from(self.block_size)
            .map_err(|_| pivco_err!("Pivco block_size exceeds u16::MAX"))?;
        let mut out = Vec::with_capacity(
            ContainerHeader::BYTES
                + 512 * self.trees.len()
                + self.block_trees.len()
                + 3
                + self.block_offsets.len()
                + self.payload.len(),
        );
        out.resize(ContainerHeader::BYTES, 0);
        let tree_start = out.len();
        self.tree().write_to(&mut out);
        let tree_len = u16::try_from(out.len() - tree_start)
            .map_err(|_| pivco_err!("PivcoTree metadata exceeds u16::MAX"))?;
        plan.write_section_to(&mut out)?;
        let header = ContainerHeader {
            features: plan.features(),
            block_size: block_size_u16,
            len: self.len as u64,
            tree_len,
        };
        out[..ContainerHeader::BYTES].copy_from_slice(&header.to_bytes()?);
        if self.len > 0 {
            let offsets_pad = (4 - (out.len() & 3)) & 3;
            out.resize(out.len() + offsets_pad, 0);
        }
        out.extend_from_slice(&self.block_offsets);
        out.extend_from_slice(&self.payload);
        Ok(out)
    }

    /// Deserializes and validates an [`EncodedBytes`] produced by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut extra_spans = Vec::new();
        let view = ContainerView::parse(bytes, &mut extra_spans, &mut ())?;
        let mut trees = Vec::with_capacity(1 + extra_spans.len());
        let (lo, hi) = view.first_tree;
        trees.push(PivcoTree::from_bytes(&bytes[lo..hi])?);
        for &(lo, hi) in &extra_spans {
            trees.push(PivcoTree::from_bytes(&bytes[lo..hi])?);
        }
        Ok(Self {
            len: view.len,
            block_size: view.block_size,
            trees,
            block_trees: view.block_trees.to_vec(),
            block_offsets: view.offsets.to_vec(),
            payload: view.payload.to_vec(),
        })
    }
}

/// A validated PIVCO byte stream that borrows its trees, block offsets and payload from buffers
/// its host owns, such as the separate buffers of a columnar array.
///
/// A view reads exactly as the [`EncodedBytes`] its parts came from: [`EncodedBytes`] serves every
/// read through [`EncodedBytes::as_view`]. Build one from parts with [`Self::try_new`], or from a
/// [`compress_bytes`] container with [`Self::parse`].
///
/// Block `b` covers bytes `b * block_size..min((b + 1) * block_size, len)` and its encoded
/// payload is `payload[offsets[b]..offsets[b + 1]]`. The offsets need not start at `0` nor end at
/// `payload.len()`, so [`Self::slice_blocks`], or a host, can keep a run of blocks by slicing the
/// offsets (and block tree indices) alone, without copying or rewriting the payload.
#[derive(Clone, Copy, Debug)]
pub struct BytesView<'a> {
    len: usize,
    block_size: usize,
    trees: &'a [PivcoTree],
    /// One little-endian `u16` index into `trees` per block, or empty when there is one tree.
    block_trees: &'a [u8],
    /// `num_blocks + 1` little-endian `u32` offsets into `payload` (or none when `len == 0`).
    offsets: &'a [u8],
    payload: &'a [u8],
}

impl<'a> BytesView<'a> {
    /// Builds a view over a stream of `len` bytes in `block_size` blocks from its parts:
    ///
    /// - `trees`: the trees its blocks are coded with (at least one).
    /// - `block_trees`: one little-endian `u16` index into `trees` per block, or empty when every
    ///   block uses `trees[0]` ([`EncodedBytes::block_trees_le`]).
    /// - `block_offsets`: `ceil(len / block_size) + 1` little-endian `u32` offsets into `payload`
    ///   ([`EncodedBytes::block_offsets_le`]); may be empty when `len == 0`.
    /// - `payload`: the block payloads ([`EncodedBytes::payload`]).
    ///
    /// # Errors
    /// Returns an error unless `block_size` is in `1..=MAX_BYTE_BLOCK_SIZE`, `trees` is not
    /// empty, there is one offset per block plus one, the offsets are 4-byte aligned,
    /// non-decreasing and at most `payload.len()`, and `block_trees` names an existing tree for
    /// every block. Malformed block payloads are reported by the reads that decode them.
    pub fn try_new(
        len: usize,
        block_size: usize,
        trees: &'a [PivcoTree],
        block_trees: &'a [u8],
        block_offsets: &'a [u8],
        payload: &'a [u8],
    ) -> Result<Self> {
        pivco_ensure!(
            (1..=MAX_BYTE_BLOCK_SIZE).contains(&block_size),
            "Invalid Pivco byte block_size {block_size}"
        );
        pivco_ensure!(!trees.is_empty(), "Pivco byte stream has no trees");
        let num_blocks = len.div_ceil(block_size);
        if !(len == 0 && block_offsets.is_empty()) {
            let expected = num_blocks
                .checked_add(1)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| pivco_err!("Pivco block_offsets byte length overflow"))?;
            pivco_ensure_eq!(
                block_offsets.len(),
                expected,
                "Pivco block_offsets has {} bytes, expected {expected} for {num_blocks} blocks",
                block_offsets.len()
            );
            validate_block_offsets(block_offsets, payload, len, block_size, false)?;
        }
        if !block_trees.is_empty() {
            pivco_ensure_eq!(
                block_trees.len(),
                2 * num_blocks,
                "Pivco block tree indices have {} bytes, expected {} for {num_blocks} blocks",
                block_trees.len(),
                2 * num_blocks
            );
            for (b, c) in block_trees.as_chunks::<2>().0.iter().enumerate() {
                let t = usize::from(u16::from_le_bytes(*c));
                pivco_ensure!(
                    t < trees.len(),
                    "Pivco block {b} names tree {t} of {}",
                    trees.len()
                );
            }
        }
        Ok(Self {
            len,
            block_size,
            trees,
            block_trees,
            offsets: block_offsets,
            payload,
        })
    }

    /// Parses a [`compress_bytes`] container into a view that borrows its block offsets and
    /// payload, parsing its trees into `trees` (cleared first).
    pub fn parse(container: &'a [u8], trees: &'a mut Vec<PivcoTree>) -> Result<Self> {
        let mut extra_spans = Vec::new();
        let view = ContainerView::parse(container, &mut extra_spans, &mut ())?;
        trees.clear();
        trees.reserve(1 + extra_spans.len());
        let (lo, hi) = view.first_tree;
        trees.push(PivcoTree::from_bytes(&container[lo..hi])?);
        for &(lo, hi) in &extra_spans {
            trees.push(PivcoTree::from_bytes(&container[lo..hi])?);
        }
        let trees: &'a [PivcoTree] = trees;
        Ok(Self {
            len: view.len,
            block_size: view.block_size,
            trees,
            block_trees: view.block_trees,
            offsets: view.offsets,
            payload: view.payload,
        })
    }

    /// Total uncompressed byte length.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the view holds no bytes.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Per-block byte capacity used to partition the stream.
    #[inline]
    #[must_use]
    pub const fn block_size(&self) -> usize {
        self.block_size
    }

    /// Number of encoded blocks.
    #[inline]
    #[must_use]
    pub const fn num_blocks(&self) -> usize {
        (self.offsets.len() / 4).saturating_sub(1)
    }

    /// The first tree, which codes every block unless the stream is segmented.
    #[inline]
    #[must_use]
    pub fn tree(&self) -> &'a PivcoTree {
        &self.trees[0]
    }

    /// Every tree the blocks may be coded with.
    #[inline]
    #[must_use]
    pub const fn trees(&self) -> &'a [PivcoTree] {
        self.trees
    }

    /// The tree associated with block `block_idx`; raw blocks do not use its alphabet.
    #[inline]
    #[must_use]
    pub fn block_tree(&self, block_idx: usize) -> &'a PivcoTree {
        &self.trees[block_tree_index(self.block_trees, block_idx)]
    }

    /// One little-endian `u16` tree index per block, or empty when there is one tree.
    #[inline]
    #[must_use]
    pub const fn block_trees_le(&self) -> &'a [u8] {
        self.block_trees
    }

    /// The `num_blocks + 1` little-endian `u32` block offsets into [`Self::payload`].
    #[inline]
    #[must_use]
    pub const fn block_offsets_le(&self) -> &'a [u8] {
        self.offsets
    }

    /// The payload the block offsets index into.
    #[inline]
    #[must_use]
    pub const fn payload(&self) -> &'a [u8] {
        self.payload
    }

    /// Byte length of block `block_idx` (`< num_blocks`).
    #[inline]
    #[must_use]
    pub fn block_len(&self, block_idx: usize) -> usize {
        (self.len - block_idx * self.block_size).min(self.block_size)
    }

    /// Returns `true` if block `block_idx` (`< num_blocks`) is stored as raw uncompressed bytes.
    #[inline]
    #[must_use]
    pub fn block_is_raw(&self, block_idx: usize) -> bool {
        (le_u32_at(self.offsets, block_idx + 1) & RAW_BLOCK_BIT) != 0
    }

    /// Encoded payload of block `block_idx` (`< num_blocks`).
    #[inline]
    #[must_use]
    pub fn block_payload(&self, block_idx: usize) -> &'a [u8] {
        let lo = (le_u32_at(self.offsets, block_idx) & BLOCK_OFFSET_MASK) as usize;
        let hi = (le_u32_at(self.offsets, block_idx + 1) & BLOCK_OFFSET_MASK) as usize;
        &self.payload[lo..hi]
    }

    /// The view of blocks `blocks` alone, borrowing the same payload: byte `i` of the result is
    /// byte `blocks.start * block_size + i` of `self`.
    ///
    /// # Errors
    /// Returns an error if `blocks` is not a range within `0..=num_blocks`.
    pub fn slice_blocks(&self, blocks: core::ops::Range<usize>) -> Result<Self> {
        let core::ops::Range { start, end } = blocks;
        pivco_ensure!(
            start <= end && end <= self.num_blocks(),
            "Pivco block range {start}..{end} out of bounds for {} blocks",
            self.num_blocks()
        );
        if start == end {
            return Ok(Self {
                len: 0,
                offsets: &[],
                block_trees: &[],
                ..*self
            });
        }
        let len = (self.len - start * self.block_size).min((end - start) * self.block_size);
        let block_trees = if self.block_trees.is_empty() {
            self.block_trees
        } else {
            &self.block_trees[2 * start..2 * end]
        };
        Ok(Self {
            len,
            offsets: &self.offsets[4 * start..4 * (end + 1)],
            block_trees,
            ..*self
        })
    }

    /// Decodes the full byte stream into a newly allocated `Vec<u8>`.
    pub fn decode(&self) -> Result<Vec<u8>> {
        let mut out = vec![0u8; self.len];
        self.decode_into(&mut out)?;
        Ok(out)
    }

    /// Decodes the full byte stream into `out` (`out.len()` must equal [`Self::len`]).
    pub fn decode_into(&self, out: &mut [u8]) -> Result<()> {
        pivco_ensure_eq!(
            out.len(),
            self.len,
            "Output buffer length {} != encoded length {}",
            out.len(),
            self.len
        );
        if self.len == 0 {
            return Ok(());
        }
        let mut ws = DecodeWorkspace::for_tree(self.tree(), self.block_size.min(self.len));
        for b in 0..self.num_blocks() {
            let start = b * self.block_size;
            let block_len = self.block_len(b);
            let lo = (le_u32_at(self.offsets, b) & BLOCK_OFFSET_MASK) as usize;
            let hi = (le_u32_at(self.offsets, b + 1) & BLOCK_OFFSET_MASK) as usize;
            if self.block_is_raw(b) {
                out[start..start + block_len].copy_from_slice(&self.payload[lo..lo + block_len]);
            } else {
                ws.decode_block_symbols_exact_with_tail(
                    self.block_tree(b),
                    block_len,
                    &self.payload[lo..hi],
                    &self.payload[lo..],
                    &mut out[start..start + block_len],
                )?;
            }
        }
        Ok(())
    }

    /// Decodes only the blocks overlapping `start..end`, returning the sliced byte range.
    pub fn decode_range(&self, start: usize, end: usize) -> Result<Vec<u8>> {
        pivco_ensure!(
            start <= end && end <= self.len,
            "Pivco byte range {start}..{end} out of bounds for len {}",
            self.len
        );
        let mut out = vec![0u8; end - start];
        if start < end {
            let mut decoder = ByteDecoder::for_tree(self.tree(), self.block_size.min(self.len));
            self.decode_range_into(start, end, &mut decoder, &mut out)?;
        }
        Ok(out)
    }

    /// Decodes bytes `start..end` into `out[..end - start]` through a reusable `decoder`, without
    /// allocating once the decoder has grown to this stream's block size.
    ///
    /// # Errors
    /// Returns an error if the range is out of bounds, `out` is shorter than the range, or a
    /// block is malformed.
    pub fn decode_range_into(
        &self,
        start: usize,
        end: usize,
        decoder: &mut ByteDecoder,
        out: &mut [u8],
    ) -> Result<()> {
        pivco_ensure!(
            start <= end && end <= self.len,
            "Pivco byte range {start}..{end} out of bounds for len {}",
            self.len
        );
        pivco_ensure!(
            out.len() >= end - start,
            "Output buffer length {} < range length {}",
            out.len(),
            end - start
        );
        if start == end {
            return Ok(());
        }
        let first_block = start / self.block_size;
        let last_block = (end - 1) / self.block_size;
        let mut w = 0usize;
        for block_idx in first_block..=last_block {
            let block_start = block_idx * self.block_size;
            let block_len = self.block_len(block_idx);
            let lo = start.saturating_sub(block_start);
            let hi = (end - block_start).min(block_len);
            let wire = self.block_payload(block_idx);
            let slice = if self.block_is_raw(block_idx) {
                &wire[lo..hi]
            } else {
                let block_bytes =
                    decoder.decode_block_slice(self.block_tree(block_idx), wire, block_len)?;
                &block_bytes[lo..hi]
            };
            out[w..w + slice.len()].copy_from_slice(slice);
            w += slice.len();
        }
        Ok(())
    }

    /// Decodes a single byte at `index` in `O(depth)` time without decoding the surrounding block.
    pub fn get(&self, index: usize) -> Result<u8> {
        pivco_ensure!(
            index < self.len,
            "Pivco byte index {index} out of bounds for len {}",
            self.len
        );
        let block_idx = index / self.block_size;
        let pos_in_block = index % self.block_size;
        let wire = self.block_payload(block_idx);
        if self.block_is_raw(block_idx) {
            return Ok(wire[pos_in_block]);
        }
        decode_symbol_at(
            self.block_tree(block_idx),
            wire,
            self.block_len(block_idx),
            pos_in_block,
        )
    }

    /// Evaluates `pred` across all bytes by walking only the `O(depth)` wavelet-tree spine of
    /// each block (never decoding sibling subtrees).
    ///
    /// Returns an LSB-first packed bitmask of length `self.len().div_ceil(8)` with trailing bits
    /// above `self.len()` cleared to zero.
    pub fn evaluate_predicate(&self, pred: BytePredicate) -> Result<Vec<u8>> {
        for tree in self.trees {
            resolve_byte_predicate(tree, pred)?;
        }
        let out_bytes = self.len.div_ceil(8);
        let mut out = Vec::with_capacity(out_bytes);
        if self.len > 0 {
            let mut ws = DecodeWorkspace::empty();
            self.evaluate_predicate_uninit(
                pred,
                &mut ws,
                &mut out.spare_capacity_mut()[..out_bytes],
            )?;
        }
        // SAFETY: `evaluate_predicate_uninit` returned `Ok`, so it wrote all `out_bytes` bytes.
        unsafe { out.set_len(out_bytes) };
        Ok(out)
    }

    /// Writes the packed bitmask of [`Self::evaluate_predicate`] into
    /// `out[..self.len().div_ceil(8)]` through a reusable workspace, without allocating once `ws`
    /// has grown to this stream's trees and block size.
    ///
    /// # Errors
    /// Returns an error if `out` is shorter than `self.len().div_ceil(8)` bytes, the predicate
    /// does not apply to a tree, or a block is malformed.
    pub fn evaluate_predicate_into(
        &self,
        pred: BytePredicate,
        ws: &mut DecodeWorkspace,
        out: &mut [u8],
    ) -> Result<()> {
        let out_bytes = self.len.div_ceil(8);
        pivco_ensure!(
            out.len() >= out_bytes,
            "Predicate output length {} < {out_bytes}",
            out.len()
        );
        for tree in self.trees {
            resolve_byte_predicate(tree, pred)?;
        }
        // SAFETY: `[u8]` and `[MaybeUninit<u8>]` share a layout, and the callee writes only
        // initialized bytes, so `out` stays initialized.
        let out =
            unsafe { &mut *(core::ptr::from_mut(&mut out[..out_bytes]) as *mut [MaybeUninit<u8>]) };
        self.evaluate_predicate_uninit(pred, ws, out)
    }

    /// Writes the packed predicate bitmask into all of `out`, which must be exactly
    /// `self.len.div_ceil(8)` bytes long. Returns `Ok` only once every byte is written.
    fn evaluate_predicate_uninit(
        &self,
        pred: BytePredicate,
        ws: &mut DecodeWorkspace,
        out: &mut [MaybeUninit<u8>],
    ) -> Result<()> {
        let mut bits = PackedBits::new(out);
        let mut current = usize::MAX;
        let mut resolved = ResolvedBytePred::Const(false);
        for block_idx in 0..self.num_blocks() {
            let block_len = self.block_len(block_idx);
            if self.block_is_raw(block_idx) {
                let wire = &self.block_payload(block_idx)[..block_len];
                bits.push_raw_predicate(wire, pred);
                continue;
            }
            let t = block_tree_index(self.block_trees, block_idx);
            if t != current {
                resolved = resolve_byte_predicate(&self.trees[t], pred)?;
                current = t;
            }
            match resolved {
                ResolvedBytePred::Const(val) => bits.push_const(block_len, val),
                ResolvedBytePred::Spine { pred, negate } => {
                    ws.eval_spine_block_into_bits(
                        &self.trees[t],
                        block_len,
                        pred,
                        negate,
                        self.block_payload(block_idx),
                        &mut bits,
                    )?;
                }
            }
        }
        bits.finish()
    }
}

/// Checks that `offsets` holds 4-byte-aligned, non-decreasing little-endian `u32` offsets (with
/// optional [`RAW_BLOCK_BIT`] on `offsets[b + 1]`) at most `payload.len()`, validates raw-block
/// spans and zero padding, and when `exact`, checks that `offsets[0] == 0` and the final offset
/// equals `payload.len()`.
fn validate_block_offsets(
    offsets: &[u8],
    payload: &[u8],
    len: usize,
    block_size: usize,
    exact: bool,
) -> Result<()> {
    pivco_ensure!(
        offsets.len().is_multiple_of(4),
        "Pivco block_offsets length {} is not a multiple of 4",
        offsets.len()
    );
    let mut prev = 0u32;
    for (i, c) in offsets.as_chunks::<4>().0.iter().enumerate() {
        let raw_entry = u32::from_le_bytes(*c);
        let is_raw = (raw_entry & RAW_BLOCK_BIT) != 0;
        let off = raw_entry & BLOCK_OFFSET_MASK;
        if i == 0 {
            if exact {
                pivco_ensure_eq!(raw_entry, 0, "First Pivco block offset must be 0");
            }
        } else {
            pivco_ensure!(
                off >= prev,
                "Pivco block_offsets not monotonic at {i} ({prev} > {off})"
            );
        }
        pivco_ensure!(
            off.is_multiple_of(4),
            "Pivco block offset {off} at {i} must be 4-byte aligned"
        );
        pivco_ensure!(
            (off as usize) <= payload.len(),
            "Pivco block offset {off} at {i} exceeds payload length ({})",
            payload.len()
        );
        if i > 0 && is_raw {
            let b = i - 1;
            let blen = (len - b * block_size).min(block_size);
            let expected = (blen + 3) & !3;
            pivco_ensure_eq!(
                (off - prev) as usize,
                expected,
                "Pivco raw block {b} byte span ({}) != padded block_len ({expected})",
                off - prev
            );
            pivco_ensure!(
                payload[prev as usize + blen..off as usize]
                    .iter()
                    .all(|&pad| pad == 0),
                "Pivco raw block {b} has non-zero alignment padding"
            );
        }
        prev = off;
    }
    if exact {
        pivco_ensure_eq!(
            prev as usize,
            payload.len(),
            "Pivco final block offset ({prev}) != payload length ({})",
            payload.len()
        );
    } else {
        pivco_ensure!(
            prev as usize <= payload.len(),
            "Pivco final block offset ({prev}) > payload length ({})",
            payload.len()
        );
    }
    Ok(())
}

/// Index of the tree that codes block `block_idx`, given one little-endian `u16` tree index per
/// block (or none, when every block uses tree `0`).
#[inline]
fn block_tree_index(block_trees: &[u8], block_idx: usize) -> usize {
    block_trees
        .get(2 * block_idx..2 * block_idx + 2)
        .map_or(0, |c| usize::from(u16::from_le_bytes([c[0], c[1]])))
}

/// Reads the little-endian `u32` at index `i` of `words`.
#[inline]
fn le_u32_at(words: &[u8], i: usize) -> u32 {
    let c = &words[4 * i..4 * i + 4];
    u32::from_le_bytes([c[0], c[1], c[2], c[3]])
}

/// The trees a container codes its blocks with, and which tree each block uses.
struct TreePlan {
    trees: Vec<PivcoTree>,
    /// Little-endian `u16` tree index per block, or empty when there is one tree.
    block_trees: Vec<u8>,
    /// Per-segment hint: `true` when the chosen tree cannot beat 8 bits/byte on the segment so
    /// encoding can bypass straight to raw without running a wasted wavelet pass.
    raw_segs: Vec<bool>,
    segment_blocks: usize,
}

impl TreePlan {
    /// Raw blocks ignore their tree alphabet. Compact only when the existing plan
    /// already forces every block raw, including the unconditional Flat8 bypass.
    fn compact_raw_tree(&mut self, num_blocks: usize) {
        if num_blocks == 0 {
            return;
        }
        let is_flat8 = |tree: &PivcoTree| matches!(tree.nodes[0], PivcoNode::Flat { depth: 8, .. });
        let all_raw = if self.segment_blocks == 0 {
            is_flat8(&self.trees[0])
        } else {
            self.raw_segs
                .iter()
                .enumerate()
                .all(|(segment, &raw)| raw || is_flat8(self.tree_of(segment * self.segment_blocks)))
        };
        if all_raw {
            self.trees.truncate(1);
            self.trees[0] = PivcoTree::single_symbol(0);
            self.block_trees.clear();
            self.raw_segs.clear();
            self.raw_segs.push(true);
            // Preserve the bypass after replacing the Flat8 tree with a leaf.
            self.segment_blocks = num_blocks;
        }
    }

    /// Reuses planning hints instead of recounting input or building replacement trees.
    fn adapt_block_size(&mut self, len: usize, block_size: usize, opts: ByteOptions) -> usize {
        const SMALL: usize = 8192;
        if !opts.adaptive_block_size
            || !opts.pha_enabled
            || opts.joint_effort != JointEffort::FastDecode
            || opts.tree_mode != PivcoTreeMode::Huffman
            || block_size <= SMALL
            || !block_size.is_multiple_of(SMALL)
            || !self.raw_segs.iter().any(|&raw| raw)
            || !self.raw_segs.iter().any(|&raw| !raw)
        {
            return block_size;
        }
        let factor = block_size / SMALL;
        let Some(segment_blocks) = self.segment_blocks.checked_mul(factor) else {
            return block_size;
        };
        if !self.block_trees.is_empty() {
            let mut indices = Vec::with_capacity(2 * len.div_ceil(SMALL));
            for b in 0..len.div_ceil(SMALL) {
                let old = 2 * (b / factor);
                indices.extend_from_slice(&self.block_trees[old..old + 2]);
            }
            self.block_trees = indices;
        }
        self.segment_blocks = segment_blocks;
        SMALL
    }

    fn tree_of(&self, block_idx: usize) -> &PivcoTree {
        &self.trees[block_tree_index(&self.block_trees, block_idx)]
    }

    fn block_force_raw(&self, block_idx: usize) -> bool {
        self.segment_blocks > 0
            && self
                .raw_segs
                .get(block_idx / self.segment_blocks)
                .copied()
                .unwrap_or(false)
    }

    fn as_ref(&self) -> TreePlanRef<'_> {
        TreePlanRef {
            trees: &self.trees,
            block_trees: &self.block_trees,
        }
    }

    fn features(&self) -> FormatFeatures {
        self.as_ref().features()
    }

    fn write_section_to(&self, out: &mut Vec<u8>) -> Result<()> {
        self.as_ref().write_section_to(out)
    }
}

#[derive(Clone, Copy)]
struct TreePlanRef<'a> {
    trees: &'a [PivcoTree],
    /// Little-endian `u16` tree index per block, or empty when there is one tree.
    block_trees: &'a [u8],
}

impl TreePlanRef<'_> {
    fn features(self) -> FormatFeatures {
        if self.trees.len() > 1 {
            FormatFeatures::SEGMENT_TREES
        } else {
            FormatFeatures::NONE
        }
    }

    /// Appends the `SEGMENT_TREES` section that follows the first tree: the number of extra trees
    /// (`u16`), each as a `u16` length and its bytes, then one `u16` tree index per block.
    /// Writes nothing when there is one tree.
    fn write_section_to(self, out: &mut Vec<u8>) -> Result<()> {
        if self.trees.len() <= 1 {
            return Ok(());
        }
        let extra = u16::try_from(self.trees.len() - 1)
            .map_err(|_| pivco_err!("Pivco byte container has more than 65,536 trees"))?;
        out.extend_from_slice(&extra.to_le_bytes());
        for tree in &self.trees[1..] {
            let len_pos = out.len();
            out.extend_from_slice(&[0, 0]);
            let tree_start = out.len();
            tree.write_to(out);
            let len = u16::try_from(out.len() - tree_start)
                .map_err(|_| pivco_err!("PivcoTree metadata exceeds u16::MAX"))?;
            out[len_pos..len_pos + 2].copy_from_slice(&len.to_le_bytes());
        }
        out.extend_from_slice(self.block_trees);
        Ok(())
    }
}

/// Shortest segment for which [`plan_trees`] retains per-segment `[u64; 256]` histograms (`2 KiB`
/// each) across one pass rather than recounting on a second pass: bounds scratch to `<= 0.5x` the
/// input size even for tiny `block_size`.
const MIN_SEGMENT_LEN_FOR_ONE_PASS: usize = 4096;

/// Samples tree frequencies while preserving complete alphabet coverage. Exact counts remain
/// available for size-sensitive callers and for distributions where the sample is unreliable.
fn planning_histogram(
    input: &[u8],
    sample: bool,
    sampling: HistogramSampling,
) -> [u64; MAX_SYMBOLS] {
    if sample && input.len() >= 32_768 {
        let mut counts = [0; MAX_SYMBOLS];
        if let Some(active) = crate::tree::sample_histogram_stratified(input, &mut counts, sampling)
        {
            let budget = input.len() >> 8;
            if active == MAX_SYMBOLS
                || crate::simd::patch_unseen_counts(input, &mut counts, budget) <= budget
            {
                return counts;
            }
        }
    }
    histogram(input)
}

/// Plans which tree codes each block: one tree from the whole input's histogram, plus a tree of
/// its own for any `segment_blocks`-block segment where that tree saves more than it costs to
/// store. Costs use each tree's code lengths, as `pivco-huffman` does.
fn plan_trees(
    input: &[u8],
    opts: ByteOptions,
    block_size: usize,
    max_depth: u8,
) -> Result<TreePlan> {
    let mut plan = fit_trees(input, opts, block_size, max_depth)?;
    plan.compact_raw_tree(input.len().div_ceil(block_size));
    Ok(plan)
}

fn fit_trees(
    input: &[u8],
    opts: ByteOptions,
    block_size: usize,
    max_depth: u8,
) -> Result<TreePlan> {
    fit_trees_with_histograms(
        input,
        opts,
        block_size,
        max_depth,
        1,
        serial_planning_histograms,
    )
}

type PlanningHistograms = fn(&[u8], ByteOptions, usize, usize) -> Result<Vec<[u64; MAX_SYMBOLS]>>;

#[expect(
    clippy::unnecessary_wraps,
    reason = "matches the fallible parallel histogram callback"
)]
fn serial_planning_histograms(
    input: &[u8],
    opts: ByteOptions,
    seg_len: usize,
    _threads: usize,
) -> Result<Vec<[u64; MAX_SYMBOLS]>> {
    Ok(input
        .chunks(seg_len)
        .map(|chunk| planning_histogram(chunk, opts.sample_histogram, opts.histogram_sampling))
        .collect())
}

fn fit_trees_with_histograms(
    input: &[u8],
    opts: ByteOptions,
    block_size: usize,
    max_depth: u8,
    threads: usize,
    histograms: PlanningHistograms,
) -> Result<TreePlan> {
    if opts.sampled_histograms {
        return sampled::fit_trees(input, opts, block_size, max_depth, &mut Vec::new());
    }
    let build = |counts: &[u64; MAX_SYMBOLS]| {
        PivcoTree::from_histogram_with_options(
            counts,
            opts.tree_mode,
            opts.allow_flat,
            max_depth,
            opts.joint_effort,
            opts.pha_enabled,
            block_size,
        )
    };
    let seg_len = opts.segment_blocks.saturating_mul(block_size);
    if seg_len == 0 || input.len() <= seg_len {
        return Ok(TreePlan {
            trees: vec![build(&planning_histogram(
                input,
                opts.sample_histogram,
                opts.histogram_sampling,
            ))?],
            block_trees: Vec::new(),
            raw_segs: Vec::new(),
            segment_blocks: 0,
        });
    }

    // A segment codes at most `max_depth` bits per byte, so when even that cannot clear the
    // switching margin, no segment can ever get its own tree.
    let max_seg_bits = u64::from(max_depth).saturating_mul(seg_len as u64);
    if max_seg_bits <= SEGMENT_TREE_MIN_GAIN_BITS {
        return Ok(TreePlan {
            trees: vec![build(&planning_histogram(
                input,
                opts.sample_histogram,
                opts.histogram_sampling,
            ))?],
            block_trees: Vec::new(),
            raw_segs: Vec::new(),
            segment_blocks: 0,
        });
    }

    let (seg_hists, total) = if seg_len >= MIN_SEGMENT_LEN_FOR_ONE_PASS {
        let hists = histograms(input, opts, seg_len, threads)?;
        let mut total = [0u64; MAX_SYMBOLS];
        for counts in &hists {
            for (t, &c) in total.iter_mut().zip(counts) {
                *t += c;
            }
        }
        (Some(hists), total)
    } else {
        (
            None,
            planning_histogram(input, opts.sample_histogram, opts.histogram_sampling),
        )
    };
    let effective_effort = if opts.allow_flat && opts.tree_mode == PivcoTreeMode::Huffman {
        opts.joint_effort
    } else {
        JointEffort::Plain
    };
    let (first_tree, baseline_lens) =
        if effective_effort == JointEffort::Plain || effective_effort.is_shallow_flat() {
            let t0 = build(&total)?;
            let l0 = t0.code_lens();
            (t0, l0)
        } else {
            let base = huffman_code_lens(
                &total,
                max_depth,
                JointEffort::Plain,
                opts.pha_enabled,
                block_size,
            );
            let joint = apply_joint_code_lens(
                &total,
                &base,
                max_depth,
                effective_effort,
                opts.pha_enabled,
                block_size,
            );
            let t0 = match PivcoTree::from_code_lens(&joint, opts.allow_flat) {
                Ok(tree) => tree,
                Err(_) => build(&total)?,
            };
            debug_assert_eq!(t0.to_bytes(), build(&total)?.to_bytes());
            (t0, base)
        };
    let mut trees = vec![first_tree];
    let first_tree_bits = 8 * trees[0].serialized_len() as u64;
    if max_seg_bits <= first_tree_bits + SEGMENT_TREE_MIN_GAIN_BITS {
        return Ok(TreePlan {
            trees,
            block_trees: Vec::new(),
            raw_segs: Vec::new(),
            segment_blocks: 0,
        });
    }
    let mut lens = vec![trees[0].code_lens()];
    // A segment's own tree is assumed to miss its entropy by as much per byte as the first tree
    // misses the whole input's, and to take as many bytes to store: building one only pays when
    // the tree in force misses by more than that.
    let first_excess = coded_bits(&total, &baseline_lens).saturating_sub(entropy_bits(&total));
    let num_segs = input.len().div_ceil(seg_len);
    let mut seg_tree = Vec::with_capacity(num_segs);
    let mut raw_segs = Vec::with_capacity(num_segs);
    let mut current = 0usize;
    let mut scratch_counts;
    for (seg_idx, seg_bytes) in input.chunks(seg_len).enumerate() {
        let counts = if let Some(ref hists) = seg_hists {
            &hists[seg_idx]
        } else {
            scratch_counts =
                planning_histogram(seg_bytes, opts.sample_histogram, opts.histogram_sampling);
            &scratch_counts
        };
        // Stay with the tree in force or go back to the first one, whichever is cheaper.
        // Raw block bypass caps any covering tree's cost at 8 bits/byte.
        let raw_bits = 8 * seg_bytes.len() as u64;
        let mut best = current;
        let cur_bits = coded_bits(counts, &lens[current]);
        let mut best_bits = if cur_bits == u64::MAX {
            u64::MAX
        } else {
            cur_bits.min(raw_bits)
        };
        let first_bits = coded_bits(counts, &lens[0]).min(raw_bits);
        if first_bits < best_bits {
            best = 0;
            best_bits = first_bits;
        }
        let ref_bits = if best == 0
            && effective_effort != JointEffort::Plain
            && !effective_effort.is_shallow_flat()
        {
            coded_bits(counts, &baseline_lens).min(best_bits)
        } else {
            best_bits
        };
        let seg_len = counts.iter().sum::<u64>();
        let own_excess = first_excess.saturating_mul(seg_len) / input.len() as u64;
        if u16::try_from(trees.len()).is_ok()
            && ref_bits.saturating_sub(entropy_bits(counts))
                > own_excess + first_tree_bits + SEGMENT_TREE_MIN_GAIN_BITS
        {
            // Price plain Huffman lengths before running joint optimization, and keep an
            // `OrderPreserving` candidate rather than solving its DP twice.
            match opts.tree_mode {
                PivcoTreeMode::Huffman if effective_effort.is_shallow_flat() => {
                    let own = build(counts)?;
                    let own_lens = own.code_lens();
                    let total_own = coded_bits(counts, &own_lens).saturating_add(
                        8 * own.serialized_len() as u64 + SEGMENT_TREE_MIN_GAIN_BITS,
                    );
                    if total_own < best_bits {
                        trees.push(own);
                        lens.push(own_lens);
                        best = trees.len() - 1;
                    }
                }
                PivcoTreeMode::Huffman => {
                    let plain_lens = huffman_code_lens(
                        counts,
                        max_depth,
                        JointEffort::Plain,
                        opts.pha_enabled,
                        block_size,
                    );
                    let plain_bits = coded_bits(counts, &plain_lens);
                    if plain_bits.saturating_add(first_tree_bits + SEGMENT_TREE_MIN_GAIN_BITS)
                        < ref_bits
                    {
                        let own_lens = if effective_effort == JointEffort::Plain {
                            plain_lens
                        } else {
                            apply_joint_code_lens(
                                counts,
                                &plain_lens,
                                max_depth,
                                effective_effort,
                                opts.pha_enabled,
                                block_size,
                            )
                        };
                        let own_bits = coded_bits(counts, &own_lens);
                        if own_bits.saturating_add(first_tree_bits + SEGMENT_TREE_MIN_GAIN_BITS)
                            < best_bits
                        {
                            let own = match PivcoTree::from_code_lens(&own_lens, opts.allow_flat) {
                                Ok(tree) => tree,
                                Err(_) => build(counts)?,
                            };
                            debug_assert_eq!(own.to_bytes(), build(counts)?.to_bytes());
                            let total_own = own_bits.saturating_add(
                                8 * own.serialized_len() as u64 + SEGMENT_TREE_MIN_GAIN_BITS,
                            );
                            if total_own < best_bits {
                                trees.push(own);
                                lens.push(own_lens);
                                best = trees.len() - 1;
                            }
                        }
                    }
                }
                PivcoTreeMode::OrderPreserving => {
                    let own = build(counts)?;
                    let own_lens = own.code_lens();
                    let total_own = coded_bits(counts, &own_lens).saturating_add(
                        8 * own.serialized_len() as u64 + SEGMENT_TREE_MIN_GAIN_BITS,
                    );
                    if total_own < best_bits {
                        trees.push(own);
                        lens.push(own_lens);
                        best = trees.len() - 1;
                    }
                }
            }
        }
        current = best;
        seg_tree.push(best as u16);
        raw_segs.push(coded_bits(counts, &lens[best]) >= raw_bits);
    }
    if trees.len() == 1 {
        return Ok(TreePlan {
            trees,
            block_trees: Vec::new(),
            raw_segs,
            segment_blocks: opts.segment_blocks,
        });
    }
    let num_blocks = input.len().div_ceil(block_size);
    let block_trees = (0..num_blocks)
        .flat_map(|b| seg_tree[b / opts.segment_blocks].to_le_bytes())
        .collect();
    Ok(TreePlan {
        trees,
        block_trees,
        raw_segs,
        segment_blocks: opts.segment_blocks,
    })
}

/// Least saving, beyond its own bytes, for which a segment gets its own tree: about what
/// switching trees costs the decoder.
const SEGMENT_TREE_MIN_GAIN_BITS: u64 = 8 * 128;

/// Bits to code `counts` with code lengths `lens`, or `u64::MAX` if a counted symbol has none.
fn coded_bits(counts: &[u64; MAX_SYMBOLS], lens: &[u8; MAX_SYMBOLS]) -> u64 {
    let mut bits = 0u64;
    for (&c, &l) in counts.iter().zip(lens) {
        if c != 0 {
            if l == 0 {
                return u64::MAX;
            }
            bits += c * u64::from(l);
        }
    }
    bits
}

/// Self-contained `no_std` IEEE-754 `log2(x)` for positive finite `f64`.
#[inline]
pub(crate) fn log2_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let (bits, exp_adj) = {
        let raw = x.to_bits();
        if (raw >> 52) == 0 {
            ((x * ((1u64 << 54) as f64)).to_bits(), -54i32)
        } else {
            (raw, 0i32)
        }
    };
    let mut exp = ((bits >> 52) & 0x7FF) as i32 - 1023 + exp_adj;
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        exp += 1;
    }
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let poly = 1.0
        + t2 * ((1.0 / 3.0)
            + t2 * ((1.0 / 5.0)
                + t2 * ((1.0 / 7.0)
                    + t2 * ((1.0 / 9.0)
                        + t2 * ((1.0 / 11.0)
                            + t2 * ((1.0 / 13.0)
                                + t2 * ((1.0 / 15.0) + t2 * ((1.0 / 17.0) + t2 / 19.0))))))));
    let ln_m = 2.0 * t * poly;
    f64::from(exp) + ln_m * core::f64::consts::LOG2_E
}

/// Order-0 entropy of `counts` in bits, rounded down: no prefix code beats it.
fn entropy_bits(counts: &[u64; MAX_SYMBOLS]) -> u64 {
    let n: u64 = counts.iter().sum();
    if n == 0 {
        return 0;
    }
    let log_n = log2_f64(n as f64);
    let mut bits = 0.0f64;
    for &c in counts {
        if c != 0 {
            bits += c as f64 * (log_n - log2_f64(c as f64));
        }
    }
    FloatCore::floor(bits) as u64
}

/// A validated [`compress_bytes`] container that borrows its block offsets and payload.
pub(crate) struct ContainerView<'a> {
    pub(crate) len: usize,
    pub(crate) block_size: usize,
    /// Byte span of tree `0` inside the container (`ContainerHeader::BYTES..tree_end`).
    pub(crate) first_tree: (usize, usize),
    /// One little-endian `u16` tree index per block, or empty when the stream has one tree.
    block_trees: &'a [u8],
    /// `num_blocks + 1` little-endian `u32` offsets into `payload`, validated monotonic,
    /// 4-byte aligned, starting at `0` and ending at `payload.len()`.
    offsets: &'a [u8],
    pub(crate) payload: &'a [u8],
}

/// Sink for optional extra segment tree spans (`1..`) collected during [`ContainerView::parse`].
pub(crate) trait SpanSink {
    fn clear(&mut self);
    fn reserve(&mut self, additional: usize);
    fn push(&mut self, span: (usize, usize));
}

impl SpanSink for Vec<(usize, usize)> {
    #[inline]
    fn clear(&mut self) {
        Self::clear(self);
    }
    #[inline]
    fn reserve(&mut self, additional: usize) {
        Self::reserve(self, additional);
    }
    #[inline]
    fn push(&mut self, span: (usize, usize)) {
        Self::push(self, span);
    }
}

/// Stack-inline span buffer for one-shot container parsing (`0` heap allocs up to `8` extra trees).
enum InlineSpanBuf {
    Inline {
        spans: [(usize, usize); 8],
        len: usize,
    },
    Heap(Vec<(usize, usize)>),
}

impl InlineSpanBuf {
    #[inline]
    const fn new() -> Self {
        Self::Inline {
            spans: [(0, 0); 8],
            len: 0,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[(usize, usize)] {
        match self {
            Self::Inline { spans, len } => &spans[..*len],
            Self::Heap(v) => v,
        }
    }
}

impl SpanSink for InlineSpanBuf {
    #[inline]
    fn clear(&mut self) {
        match self {
            Self::Inline { len, .. } => *len = 0,
            Self::Heap(v) => v.clear(),
        }
    }
    #[inline]
    fn reserve(&mut self, additional: usize) {
        match self {
            Self::Inline { spans, len } => {
                if *len + additional > spans.len() {
                    let mut v = Vec::with_capacity(*len + additional);
                    v.extend_from_slice(&spans[..*len]);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.reserve(additional),
        }
    }
    #[inline]
    fn push(&mut self, span: (usize, usize)) {
        match self {
            Self::Inline { spans, len } => {
                if *len < spans.len() {
                    spans[*len] = span;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(*len + 1);
                    v.extend_from_slice(&spans[..*len]);
                    v.push(span);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(span),
        }
    }
}

/// Zero-alloc [`SpanSink`] that discards extra segment tree spans.
struct DiscardSpans;

impl SpanSink for DiscardSpans {
    #[inline]
    fn clear(&mut self) {}
    #[inline]
    fn reserve(&mut self, _additional: usize) {}
    #[inline]
    fn push(&mut self, _span: (usize, usize)) {}
}

/// Reads a little-endian `u16` at `*pos`, advancing it.
fn read_u16(bytes: &[u8], pos: &mut usize) -> Result<u16> {
    let end = pos
        .checked_add(2)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| pivco_err!("Truncated Pivco byte container tree section"))?;
    let v = u16::from_le_bytes([bytes[*pos], bytes[*pos + 1]]);
    *pos = end;
    Ok(v)
}

impl<'a> ContainerView<'a> {
    /// Parses and validates `bytes`, recording the first tree inline and any extra segment tree
    /// spans into `extra_spans` (`0` heap allocations when single-tree or inline-buffered).
    /// Each field read is reported to `trace`.
    pub(crate) fn parse(
        bytes: &'a [u8],
        extra_spans: &mut impl SpanSink,
        trace: &mut impl Trace,
    ) -> Result<Self> {
        extra_spans.clear();
        let header = ContainerHeader::parse_traced(bytes, trace)?;
        let block_size = usize::from(header.block_size);
        pivco_ensure!(
            (1..=MAX_BYTE_BLOCK_SIZE).contains(&block_size),
            "Invalid Pivco byte block_size {block_size}"
        );
        let len = usize::try_from(header.len)
            .map_err(|_| pivco_err!("Pivco byte length {} exceeds usize", header.len))?;
        let tree_len = usize::from(header.tree_len);

        let tree_start = ContainerHeader::BYTES;
        let tree_end = tree_start
            .checked_add(tree_len)
            .ok_or_else(|| pivco_err!("Pivco tree length overflow"))?;
        pivco_ensure!(
            tree_end <= bytes.len(),
            "Truncated Pivco byte container tree metadata"
        );
        let first_tree = (tree_start, tree_end);
        let mut num_trees = 1usize;
        let num_blocks = len.div_ceil(block_size);

        let mut pos = tree_end;
        if len == 0 {
            pivco_ensure!(
                !header.features.contains(FormatFeatures::SEGMENT_TREES),
                "Empty Pivco byte container must not set SEGMENT_TREES"
            );
            pivco_ensure_eq!(
                pos,
                bytes.len(),
                "Empty Pivco byte container must not have trailing payload bytes"
            );
            return Ok(Self {
                len: 0,
                block_size,
                first_tree,
                block_trees: &[],
                offsets: &[],
                payload: &[],
            });
        }

        let mut block_trees: &[u8] = &[];
        if header.features.contains(FormatFeatures::SEGMENT_TREES) {
            let extra = read_u16(bytes, &mut pos)?;
            trace.field(pos - 2, pos, Field::ExtraTrees(extra));
            pivco_ensure!(
                extra > 0,
                "Segmented Pivco byte container has no extra trees"
            );
            extra_spans.reserve(usize::from(extra));
            for _ in 0..extra {
                let n = usize::from(read_u16(bytes, &mut pos)?);
                trace.field(
                    pos - 2,
                    pos,
                    Field::ExtraTreeLen {
                        tree: num_trees as u16,
                    },
                );
                let end = pos
                    .checked_add(n)
                    .filter(|&e| e <= bytes.len())
                    .ok_or_else(|| pivco_err!("Truncated Pivco byte container tree metadata"))?;
                extra_spans.push((pos, end));
                num_trees += 1;
                pos = end;
            }
            let idx_end = num_blocks
                .checked_mul(2)
                .and_then(|n| n.checked_add(pos))
                .filter(|&e| e <= bytes.len())
                .ok_or_else(|| pivco_err!("Truncated Pivco byte container block tree indices"))?;
            block_trees = &bytes[pos..idx_end];
            for (b, c) in block_trees.as_chunks::<2>().0.iter().enumerate() {
                let t = usize::from(u16::from_le_bytes(*c));
                pivco_ensure!(
                    t < num_trees,
                    "Pivco block {b} names tree {t} of {num_trees}"
                );
                trace.field(
                    pos + 2 * b,
                    pos + 2 * b + 2,
                    Field::BlockTree {
                        block: b,
                        tree: t as u16,
                    },
                );
            }
            pos = idx_end;
        }

        let offsets_pad = (4 - (pos & 3)) & 3;
        let offsets_start = pos
            .checked_add(offsets_pad)
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| pivco_err!("Truncated Pivco byte container offsets pad"))?;
        pivco_ensure!(
            bytes[pos..offsets_start].iter().all(|&b| b == 0),
            "Non-zero Pivco byte container offsets pad byte"
        );
        if offsets_pad > 0 {
            trace.field(pos, offsets_start, Field::OffsetsPad);
        }
        pos = offsets_start;

        let offsets_bytes = num_blocks
            .checked_add(1)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| pivco_err!("Pivco block_offsets byte length overflow"))?;
        let payload_start = pos
            .checked_add(offsets_bytes)
            .ok_or_else(|| pivco_err!("Pivco payload offset overflow"))?;
        pivco_ensure!(
            payload_start <= bytes.len(),
            "Truncated Pivco byte container block_offsets"
        );

        let offsets = &bytes[pos..payload_start];
        let payload = &bytes[payload_start..];
        for (i, c) in offsets.as_chunks::<4>().0.iter().enumerate() {
            let raw_entry = u32::from_le_bytes(*c);
            trace.field(
                pos + 4 * i,
                pos + 4 * i + 4,
                Field::BlockOffset {
                    entry: i,
                    offset: raw_entry & BLOCK_OFFSET_MASK,
                    is_raw: (raw_entry & RAW_BLOCK_BIT) != 0,
                },
            );
        }
        validate_block_offsets(offsets, payload, len, block_size, true)?;

        Ok(Self {
            len,
            block_size,
            first_tree,
            block_trees,
            offsets,
            payload,
        })
    }

    #[inline]
    pub(crate) fn tree_span(&self, t: usize, extra_spans: &[(usize, usize)]) -> (usize, usize) {
        if t == 0 {
            self.first_tree
        } else {
            extra_spans[t - 1]
        }
    }

    #[inline]
    pub(crate) fn num_blocks(&self) -> usize {
        (self.offsets.len() / 4).saturating_sub(1)
    }

    /// Index of the tree that codes block `block_idx`.
    #[inline]
    pub(crate) fn block_tree(&self, block_idx: usize) -> usize {
        block_tree_index(self.block_trees, block_idx)
    }

    #[inline]
    fn offset(&self, i: usize) -> usize {
        (le_u32_at(self.offsets, i) & BLOCK_OFFSET_MASK) as usize
    }

    #[inline]
    fn all_blocks_raw(&self) -> bool {
        self.num_blocks() != 0 && (0..self.num_blocks()).all(|b| self.block_is_raw(b))
    }

    #[inline]
    pub(crate) fn block_is_raw(&self, block_idx: usize) -> bool {
        (le_u32_at(self.offsets, block_idx + 1) & RAW_BLOCK_BIT) != 0
    }

    #[inline]
    pub(crate) fn block_wire(&self, block_idx: usize) -> &'a [u8] {
        &self.payload[self.offset(block_idx)..self.offset(block_idx + 1)]
    }

    #[inline]
    fn block_wire_with_tail(&self, block_idx: usize) -> (&'a [u8], &'a [u8]) {
        let lo = self.offset(block_idx);
        let hi = self.offset(block_idx + 1);
        (&self.payload[lo..hi], &self.payload[lo..])
    }
}

/// Copies an all-raw container after validating every tree, including unused segment trees.
/// `ContainerView` already checked each raw span and its zero alignment padding.
fn decompress_raw_container(
    encoded: &[u8],
    view: &ContainerView<'_>,
    extra_spans: &[(usize, usize)],
    out: &mut [u8],
) -> Result<usize> {
    let (lo, hi) = view.first_tree;
    crate::tree::validate_tree_bytes(&encoded[lo..hi])?;
    for &(lo, hi) in extra_spans {
        crate::tree::validate_tree_bytes(&encoded[lo..hi])?;
    }
    if view.block_size.is_multiple_of(4) || view.num_blocks() == 1 {
        // Full blocks have no padding; only the final block may have up to three pad bytes.
        out.copy_from_slice(&view.payload[..view.len]);
    } else {
        for b in 0..view.num_blocks() {
            let start = b * view.block_size;
            let n = (view.len - start).min(view.block_size);
            out[start..start + n].copy_from_slice(&view.block_wire(b)[..n]);
        }
    }
    Ok(view.len)
}

/// Validates any `SEGMENT_TREES` trees that were not referenced by any block, so
/// [`decompress_bytes`] and [`ByteDecoder::decompress_into`] match [`EncodedBytes::from_bytes`].
#[inline]
fn validate_unvisited_trees(
    encoded: &[u8],
    view: &ContainerView<'_>,
    extra_spans: &[(usize, usize)],
    checked_lo: u64,
    tree: &mut PivcoTree,
) -> Result<()> {
    if extra_spans.is_empty() {
        return Ok(());
    }
    if checked_lo & 1 == 0 {
        let (lo, hi) = view.first_tree;
        tree.parse_for_decode_into(&encoded[lo..hi])?;
    }
    for (idx, &(lo, hi)) in extra_spans.iter().enumerate() {
        let t = idx + 1;
        if t >= 64 || (checked_lo >> t) & 1 == 0 {
            tree.parse_for_decode_into(&encoded[lo..hi])?;
        }
    }
    Ok(())
}

/// Stack-backed fast path for one-shot [`decompress_bytes_into`] when `max_block_len <= 16_384`
/// (covering `DEFAULT_BYTE_BLOCK_SIZE` on `aarch64` macOS): performs zero heap allocations and
/// lazily zeroes only the symbol scratch prefix actually needed across blocks.
const STACK_FAST_BLOCK_SIZE: usize = 16_384;
const STACK_SYM_BYTES: usize = sym_arena_bytes(STACK_FAST_BLOCK_SIZE, true);
const STACK_BM_BYTES: usize =
    (MAX_TREE_DEPTH as usize * (STACK_FAST_BLOCK_SIZE / 8)) + MAX_TREE_NODES;

#[expect(
    clippy::large_stack_arrays,
    reason = "bounded ~64 KiB stack workspace avoids per-call heap allocations on <=16 KiB blocks"
)]
#[inline(never)]
fn decompress_view_stack_16k(
    encoded: &[u8],
    view: &ContainerView<'_>,
    extra_spans: &[(usize, usize)],
    out: &mut [u8],
) -> Result<()> {
    let mut tree = PivcoTree::single_symbol(0);
    let mut sym_raw = [MaybeUninit::<u8>::uninit(); STACK_SYM_BYTES];
    let mut sym_buf = LazyZeroBuf::new(&mut sym_raw);
    let mut bm_buf = [MaybeUninit::<u8>::uninit(); STACK_BM_BYTES];
    let mut ops_raw = [MaybeUninit::<PlanOp>::uninit(); MAX_TREE_NODES];
    let mut ops_init = 0usize;
    let mut current = usize::MAX;
    let mut checked_lo = 0u64;
    for b in 0..view.num_blocks() {
        let t = view.block_tree(b);
        if t != current {
            let (lo, hi) = view.tree_span(t, extra_spans);
            tree.parse_for_decode_into(&encoded[lo..hi])?;
            if t < 64 {
                checked_lo |= 1u64 << t;
            }
            current = t;
        }
        let start = b * view.block_size;
        let block_len = (view.len - start).min(view.block_size);
        let (wire, wire_tail) = view.block_wire_with_tail(b);
        if view.block_is_raw(b) {
            out[start..start + block_len].copy_from_slice(&wire[..block_len]);
        } else {
            let need_ops = tree.nodes.len();
            if ops_init < need_ops {
                for slot in &mut ops_raw[ops_init..need_ops] {
                    slot.write(PlanOp::EMPTY);
                }
                ops_init = need_ops;
            }
            // SAFETY: `ops_raw[..ops_init]` was initialized above.
            let ops_buf = unsafe {
                core::slice::from_raw_parts_mut(ops_raw.as_mut_ptr().cast::<PlanOp>(), ops_init)
            };
            decode_block_with_slices(
                &tree,
                block_len,
                wire,
                wire_tail,
                &mut out[start..start + block_len],
                &mut sym_buf,
                ops_buf,
                BmArena::from_uninit(&mut bm_buf),
            )?;
        }
    }
    validate_unvisited_trees(encoded, view, extra_spans, checked_lo, &mut tree)
}

/// Returns the decompressed length of a [`compress_bytes`] container.
///
/// The container's header, tree section and block offsets are validated first (without allocating),
/// so the returned length is at most [`MAX_BYTE_BLOCK_SIZE`] bytes per 4 bytes of `encoded`, and it
/// is safe to allocate an output buffer of that size for untrusted input.
pub fn decompressed_len(encoded: &[u8]) -> Result<usize> {
    Ok(ContainerView::parse(encoded, &mut DiscardSpans, &mut ())?.len)
}

/// Compresses `input` bytes into a self-contained PIVCO-Huffman binary buffer.
pub fn compress_bytes(input: &[u8], opts: ByteOptions) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    compress_bytes_into(input, opts, &mut out)?;
    Ok(out)
}

/// Compresses `input` into a self-contained PIVCO-Huffman buffer appended to `out`.
///
/// Use [`ByteEncoder::compress_into`] to reuse scratch buffers across calls.
pub fn compress_bytes_into(input: &[u8], opts: ByteOptions, out: &mut Vec<u8>) -> Result<()> {
    ByteEncoder::empty().compress_into(input, opts, out)
}

/// Bytes to reserve for the payload of `len` input bytes: raw bitmaps cost at most about 1.4
/// bits per byte above the input on 11-level trees, so a little over the input covers nearly
/// every stream without regrowing.
fn payload_capacity(len: usize, block_size: usize) -> usize {
    len + len / 4 + 64 * len.div_ceil(block_size)
}

/// Decompresses a self-contained PIVCO-Huffman binary buffer produced by [`compress_bytes`].
pub fn decompress_bytes(encoded: &[u8]) -> Result<Vec<u8>> {
    let mut out = vec![0u8; decompressed_len(encoded)?];
    decompress_bytes_into(encoded, &mut out)?;
    Ok(out)
}

/// Decompresses a [`compress_bytes`] buffer into `out` without copying the payload, returning
/// the number of bytes written. Use [`ByteDecoder::decompress_into`] to reuse scratch buffers
/// across calls.
pub fn decompress_bytes_into(encoded: &[u8], out: &mut [u8]) -> Result<usize> {
    let mut extra_spans = InlineSpanBuf::new();
    let view = ContainerView::parse(encoded, &mut extra_spans, &mut ())?;
    decompress_view_into(encoded, &view, extra_spans.as_slice(), out)
}

fn decompress_view_into(
    encoded: &[u8],
    view: &ContainerView<'_>,
    extra_spans: &[(usize, usize)],
    out: &mut [u8],
) -> Result<usize> {
    pivco_ensure!(
        out.len() >= view.len,
        "Output buffer length {} < decompressed length {}",
        out.len(),
        view.len
    );
    let out = &mut out[..view.len];
    if view.all_blocks_raw() {
        return decompress_raw_container(encoded, view, extra_spans, out);
    }
    if view.num_blocks() == 0 {
        let mut tree = PivcoTree::single_symbol(0);
        let (lo, hi) = view.first_tree;
        tree.parse_for_decode_into(&encoded[lo..hi])?;
        for &(lo, hi) in extra_spans {
            tree.parse_for_decode_into(&encoded[lo..hi])?;
        }
        return Ok(0);
    }
    if view.block_size.min(view.len) <= STACK_FAST_BLOCK_SIZE {
        decompress_view_stack_16k(encoded, view, extra_spans, out)?;
        return Ok(view.len);
    }
    let mut ws = DecodeWorkspace::empty();
    let mut tree = PivcoTree::single_symbol(0);
    let mut current = usize::MAX;
    let mut checked_lo = 0u64;
    for b in 0..view.num_blocks() {
        let t = view.block_tree(b);
        if t != current {
            let (lo, hi) = view.tree_span(t, extra_spans);
            tree.parse_for_decode_into(&encoded[lo..hi])?;
            if t < 64 {
                checked_lo |= 1u64 << t;
            }
            current = t;
        }
        let start = b * view.block_size;
        let block_len = (view.len - start).min(view.block_size);
        let (wire, wire_tail) = view.block_wire_with_tail(b);
        if view.block_is_raw(b) {
            out[start..start + block_len].copy_from_slice(&wire[..block_len]);
        } else {
            ws.decode_block_symbols_exact_with_tail(
                &tree,
                block_len,
                wire,
                wire_tail,
                &mut out[start..start + block_len],
            )?;
        }
    }
    validate_unvisited_trees(encoded, view, extra_spans, checked_lo, &mut tree)?;
    Ok(view.len)
}

/// Estimates total compressed payload bits for `total_len` bytes with histogram `counts` under
/// `opts`, returning `(estimated_bits, is_order_preserving)`.
pub fn estimate_byte_compressed_bits(
    counts: &[u64; MAX_SYMBOLS],
    total_len: usize,
    block_len: usize,
    opts: ByteOptions,
) -> Result<(usize, bool)> {
    pivco_ensure!(
        (1..=MAX_BYTE_BLOCK_SIZE).contains(&block_len),
        "Pivco byte block_len {block_len} must be in 1..={MAX_BYTE_BLOCK_SIZE}"
    );
    let max_depth = opts.resolved_max_depth()?;
    if total_len == 0 {
        return Ok((0, true));
    }

    let tree = PivcoTree::from_histogram_with_options(
        counts,
        opts.tree_mode,
        opts.allow_flat,
        max_depth,
        opts.joint_effort,
        opts.pha_enabled,
        block_len,
    )?;
    let mut rank_counts = vec![0u64; tree.rank_to_sym().len()];
    let mut count_sum = 0u64;
    for (rank, &sym) in tree.rank_to_sym().iter().enumerate() {
        let c = counts[usize::from(sym)];
        rank_counts[rank] = c;
        count_sum = count_sum.saturating_add(c);
    }
    pivco_ensure!(
        count_sum > 0,
        "estimate_byte_compressed_bits: non-zero total_len ({total_len}) with zero symbol counts"
    );

    let tree_bits = estimate_subtree_bits(
        &tree,
        0,
        0,
        tree.rank_to_sym().len(),
        &rank_counts,
        total_len,
        block_len,
        opts.pha_enabled,
    );
    let total_bits = FloatCore::ceil(tree_bits).min(usize::MAX as f64) as usize;
    Ok((total_bits, tree.is_order_preserving()))
}

#[cfg(test)]
mod ph_size_tests {
    use super::*;

    #[test]
    fn ph_size_matches_encoded_blocks_with_empty_branches_and_tails() -> Result<()> {
        let mut encoder = ByteEncoder::new();
        let mut proved_raw = 0;
        for sigma in [1usize, 2, 3, 4, 31, 256] {
            let mut train = [0u64; MAX_SYMBOLS];
            for (sym, count) in train.iter_mut().enumerate().take(sigma) {
                *count = 1 + ((sym * 37 + 19) % 97) as u64;
            }
            for mode in [PivcoTreeMode::Huffman, PivcoTreeMode::OrderPreserving] {
                for allow_flat in [false, true] {
                    let tree = PivcoTree::from_histogram_with_options(
                        &train,
                        mode,
                        allow_flat,
                        11,
                        JointEffort::Plain,
                        false,
                        32768,
                    )?;
                    for len in [1, 7, 8, 9, 8191, 8192, 32767, 32768] {
                        for distribution in 0..4 {
                            let mut state = 0x1234_5678u32;
                            let input: Vec<u8> = (0..len)
                                .map(|i| {
                                    state ^= state << 13;
                                    state ^= state >> 17;
                                    state ^= state << 5;
                                    let symbol = match distribution {
                                        0 => 0,
                                        1 => {
                                            if i % 127 == 0 {
                                                sigma - 1
                                            } else {
                                                0
                                            }
                                        }
                                        2 => i % sigma,
                                        _ => state as usize % sigma,
                                    };
                                    symbol as u8
                                })
                                .collect();
                            let mut payload = Vec::new();
                            encoder.encode_block(&tree, &input, false, &mut payload)?;
                            assert_eq!(
                                ph_block_size(&tree, &histogram(&input)),
                                payload.len(),
                                "sigma={sigma} mode={mode:?} flat={allow_flat} len={len} distribution={distribution}"
                            );
                            let mut sample = [0u16; MAX_SYMBOLS];
                            for &symbol in input.iter().step_by((len / 128).max(1)).take(128) {
                                sample[usize::from(symbol)] += 1;
                            }
                            assert!(ph_sample_lower_bound(&tree, &input, &sample) <= payload.len());
                            if len >= 8192
                                && tree.has_all_256
                                && (tree.nodes.len() >= 64 || tree.max_internal_depth <= 3)
                                && matches!(tree.nodes[0], PivcoNode::Internal { .. })
                                && ph_block_would_be_raw(&tree, &input, &mut PhRawProbe::default())
                            {
                                assert!(payload.len() >= ((len + 3) & !3));
                                proved_raw += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(proved_raw > 0, "exercise a positive raw-size proof");
        Ok(())
    }
}
