// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! General 256-symbol (`0..=255`) PIVCO-Huffman byte codec (`PH`, `PHA`, and `OP-PHA`).
//!
//! Modeled directly on Marcin Żukowski's [`pivco-huffman`] reference C implementation and paper
//! (*"PivCo-Huffman"*, `arXiv:2606.05765`):
//! - Full 256-byte alphabet (`0..=255`) with length-limited (`<= 11`) flat-aware Huffman trees
//!   (`PIVCO_TREE_MODE_OPTIMIZED`) or alphabet-ordered trees (`OrderPreserving`).
//! - Reusable allocation-free block encoder ([`ByteEncoder`]) and bottom-up SIMD ping-pong
//!   decoder ([`ByteDecoder`]) supporting blocks up to [`MAX_BYTE_BLOCK_SIZE`] (`32,768` bytes).
//! - Zero-heap-allocation `O(depth)` point access ([`decode_symbol_at`]) and direct spine-walking
//!   bitmap predicate pushdown ([`EncodedBytes::evaluate_predicate`]).
//! - Self-contained multi-block container ([`EncodedBytes`], [`compress_bytes`],
//!   [`decompress_bytes`], and the zero-copy [`decompress_bytes_into`]).
//!
//! [`pivco-huffman`]: https://github.com/MarcinZukowski/pivco-huffman

#![expect(clippy::cast_possible_truncation)]

use alloc::vec;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

use num_traits::float::FloatCore;

use crate::bitmap_rans::BmArena;
use crate::bitmap_rans::LazyZeroBuf;
use crate::codec::DecodeWorkspace;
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
use crate::simd::all_bytes_eq;
use crate::simd::map_bytes_lut_bounded;
use crate::simd::map_bytes_lut_checked;
use crate::simd::map_bytes_lut_unchecked;
use crate::simd::pack_64_bytes01;
use crate::simd::patch_unseen_counts;
use crate::tree::ChildSpec;
use crate::tree::MAX_SYMBOLS;
use crate::tree::MAX_TREE_DEPTH;
use crate::tree::MAX_TREE_NODES;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;
use crate::tree::PivcoTreeMode;
use crate::tree::accumulate_histogram;
use crate::tree::huffman_code_lens;
use crate::tree::sample_histogram_stratified;
use crate::tree::sample_histogram_stratified_for_writer;
use crate::tree::sample_histogram_unpatched;
use crate::wire::ContainerHeader;
use crate::wire::TreeOpcode;

/// Default per-block byte count, matching `PIVCO_BLOCK_SIZE` in `pivco-huffman`:
/// `16,384` on Apple Silicon (`macos` + `aarch64`) and `32,768` on other targets.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub const DEFAULT_BYTE_BLOCK_SIZE: usize = 16_384;

/// Default per-block byte count, matching `PIVCO_BLOCK_SIZE` in `pivco-huffman`:
/// `16,384` on Apple Silicon (`macos` + `aarch64`) and `32,768` on other targets.
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub const DEFAULT_BYTE_BLOCK_SIZE: usize = 32_768;

/// Default byte size of a tree segment (`128 KiB`, matching `PIVCOHUF_SEGMENT_BYTES_DEFAULT` in
/// `pivco-huffman`).
pub const DEFAULT_SEGMENT_BYTES: usize = 131_072;

/// Default blocks per tree segment (`128 KiB / DEFAULT_BYTE_BLOCK_SIZE`: `8` on Apple Silicon
/// `16 KiB` blocks, `4` on `32 KiB` blocks), matching `pivcohuf_default_seg_blocks`.
pub const DEFAULT_SEGMENT_BLOCKS: usize = DEFAULT_SEGMENT_BYTES / DEFAULT_BYTE_BLOCK_SIZE;

/// Flag in `block_offsets[b + 1]` indicating block `b` is stored as raw uncompressed bytes
/// (`block_len` bytes followed by `0..3` zero pad bytes to 4-byte alignment).
const RAW_BLOCK_BIT: u32 = 1 << 31;

/// Mask extracting the 4-byte-aligned payload byte offset (`< 2 GiB`) from `block_offsets[i]`.
const BLOCK_OFFSET_MASK: u32 = !RAW_BLOCK_BIT;

/// Require a compressed block to save more than 1/64 of its padded raw size. Replacing
/// a near-raw block increases its payload by at most 1/63, while avoiding its decode work.
const RAW_BLOCK_MIN_GAIN_SHIFT: u32 = 6;

/// Large or segmented unused metadata costs more to validate than a singleton. Single small
/// trees and canonical tables keep their framing, avoiding a payload move for a tiny saving.
fn has_unused_expensive_raw_metadata(tree_bytes: usize, segmented: bool, offsets: &[u8]) -> bool {
    (segmented || tree_bytes > 1 + TreeOpcode::CANONICAL_NIBBLES_BYTES)
        && offsets.len() > 4
        && offsets
            .as_chunks::<4>()
            .0
            .iter()
            .skip(1)
            .all(|entry| u32::from_le_bytes(*entry) & RAW_BLOCK_BIT != 0)
}

/// Maximum per-block byte count supported by the byte codec (`32,768`).
pub const MAX_BYTE_BLOCK_SIZE: usize = 32_768;

/// Maximum bytes in a single byte-block bitmap (`32,768 / 8 = 4,096`).
const MAX_BYTE_BM_BYTES: usize = MAX_BYTE_BLOCK_SIZE / 8;

/// Maximum internal-node recursion stack depth (`MAX_TREE_DEPTH = 11`).
const MAX_STACK_DEPTH: usize = MAX_TREE_DEPTH as usize;

/// Configuration for the 256-symbol PIVCO-Huffman byte codec.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ByteOptions {
    /// Tree construction strategy (`Huffman` or `OrderPreserving`).
    pub tree_mode: PivcoTreeMode,
    /// Enable adaptive skewed per-node bitmap compression (`PHA`: sparse indices + 32-lane static
    /// byte-rANS). Disable (`PH`) for maximum decode throughput.
    pub pha_enabled: bool,
    /// Enable equal-depth flat-subtree (`D in 2..=8`) SIMD packing.
    pub allow_flat: bool,
    /// Number of bytes per independent block (`1..=MAX_BYTE_BLOCK_SIZE`, or `0` for
    /// [`DEFAULT_BYTE_BLOCK_SIZE`]).
    pub block_size: usize,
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
    /// Enables stratified segment histogram sampling; false retains exact histograms.
    pub sampled_histograms: bool,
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
            segment_blocks: DEFAULT_SEGMENT_BLOCKS,
            max_depth: MAX_TREE_DEPTH,
            joint_effort: JointEffort::Fast,
            sampled_histograms: false,
        }
    }

    /// Adaptive skewed-bitmap wavelet tree (`PHA` mode: breaks Huffman's `1.0` bit/symbol floor
    /// on skewed distributions while preserving fast SIMD decode).
    #[must_use]
    pub const fn pha() -> Self {
        Self {
            tree_mode: PivcoTreeMode::Huffman,
            pha_enabled: true,
            allow_flat: true,
            block_size: DEFAULT_BYTE_BLOCK_SIZE,
            segment_blocks: DEFAULT_SEGMENT_BLOCKS,
            max_depth: MAX_TREE_DEPTH,
            joint_effort: JointEffort::Fast,
            sampled_histograms: false,
        }
    }

    /// Order-preserving alphabet tree + raw wavelet-tree bitmaps (`OP-PH` mode: enables direct
    /// `<` / `<=` / `>` / `>=` predicate pushdown on encoded byte blocks).
    /// With flat nodes enabled, planning may use up to 2% more modeled bits than the
    /// unconstrained alphabetic optimum to avoid a height-limited DP solve. This bounds the
    /// histogram's raw bit cost, not the final container size.
    #[must_use]
    pub const fn op_ph() -> Self {
        Self {
            tree_mode: PivcoTreeMode::OrderPreserving,
            pha_enabled: false,
            allow_flat: true,
            block_size: DEFAULT_BYTE_BLOCK_SIZE,
            segment_blocks: DEFAULT_SEGMENT_BLOCKS,
            max_depth: MAX_TREE_DEPTH,
            joint_effort: JointEffort::Plain,
            sampled_histograms: false,
        }
    }

    /// Order-preserving alphabet tree + adaptive skewed-bitmap coding (`OP-PHA` mode: enables
    /// direct `<` / `<=` / `>` / `>=` predicate pushdown on encoded byte blocks).
    #[must_use]
    pub const fn op_pha() -> Self {
        Self::op_ph().with_pha(true)
    }

    /// Enables (`true`) or disables (`false`) adaptive skewed per-node bitmap coding (`PHA`).
    #[must_use]
    pub const fn with_pha(mut self, pha_enabled: bool) -> Self {
        self.pha_enabled = pha_enabled;
        self
    }

    /// Overrides the tree construction strategy (`Huffman` or `OrderPreserving`).
    #[must_use]
    pub const fn with_tree_mode(mut self, tree_mode: PivcoTreeMode) -> Self {
        self.tree_mode = tree_mode;
        self
    }

    /// Enables (`true`) or disables (`false`) flat-subtree (`D in 2..=8`) packing.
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

    /// Enables or disables stratified segment histogram sampling.
    #[must_use]
    pub const fn with_sampled_histograms(mut self, sampled_histograms: bool) -> Self {
        self.sampled_histograms = sampled_histograms;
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

/// Tests a cached model without changing its code lengths. The zero-hit budget
/// lets the existing bounded SIMD unseen-symbol scan stop at the first missing byte.
fn all_bytes_covered(input: &[u8], lens: &[u8; MAX_SYMBOLS]) -> bool {
    let mut counts = lens.map(|len| u64::from(len != 0));
    patch_unseen_counts(input, &mut counts, 0) == 0
}

/// Reusable single-threaded block encoder for 256-symbol byte streams (analogous to
/// `pivco_encoder_t` in `pivco-huffman`).
///
/// Pre-allocates scratch arenas once and reuses them across [`Self::encode_block`] and
/// [`Self::compress_into`] calls without per-block heap allocations.
pub struct ByteEncoder {
    ranks_root: Vec<u8>,
    /// Ping-pong partner buffer for internal-node partitioning.
    part_arena: Vec<u8>,
    bm_scratch: Vec<u8>,
    rans_words: Vec<u16>,
    hdr_buf: Vec<u8>,
    seg_counts: Vec<[u64; MAX_SYMBOLS]>,
    seg_lens: Vec<[u8; MAX_SYMBOLS]>,
    seg_tree: Vec<u16>,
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
            seg_counts: Vec::new(),
            seg_lens: Vec::new(),
            seg_tree: Vec::new(),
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
            // Grown on first internal-node use to a single ping-pong partner buffer
            // (`cap + PARTITION_SLACK`, matching `DecodeWorkspace`).
            part_arena: Vec::new(),
            bm_scratch: vec![0u8; 2 * cap.div_ceil(8)],
            rans_words: Vec::with_capacity(cap / 16),
            hdr_buf: Vec::new(),
            seg_counts: Vec::new(),
            seg_lens: Vec::new(),
            seg_tree: Vec::new(),
        }
    }

    /// Grows the scratch buffers for blocks of `block_len` bytes under a tree with
    /// `internal_levels` levels of internal nodes (a single ping-pong partner buffer suffices
    /// across all depths because left children compact in place).
    #[inline]
    fn ensure_capacity(&mut self, block_len: usize, internal_levels: usize) {
        let needed_ranks = block_len + PARTITION_SLACK;
        if self.ranks_root.len() < needed_ranks {
            self.ranks_root.resize(needed_ranks, 0);
        }
        if internal_levels > 0 {
            let needed_part = if internal_levels >= 2 && block_len >= 128 {
                2 * needed_ranks
            } else {
                needed_ranks
            };
            if self.part_arena.len() < needed_part {
                self.part_arena.resize(needed_part, 0);
            }
            let needed_bm = 2 * block_len.div_ceil(8);
            if self.bm_scratch.len() < needed_bm {
                self.bm_scratch.resize(needed_bm, 0);
            }
        }
    }

    /// Encodes a single container block (`chunk`), falling back to raw uncompressed bytes (flagged
    /// with [`RAW_BLOCK_BIT`] on the returned end offset) whenever the encoded block (after 4-byte
    /// alignment) would not save more than 1/64 of the 4-byte-aligned raw `chunk`.
    fn encode_container_block(
        &mut self,
        tree: &PivcoTree,
        chunk: &[u8],
        pha_enabled: bool,
        trusted_symbols: bool,
        payload_base: usize,
        out: &mut Vec<u8>,
    ) -> Result<u32> {
        let block_start = out.len();
        let raw_padded = (chunk.len() + 3) & !3;
        let is_raw = if matches!(tree.nodes[0], PivcoNode::Flat { depth: 8, .. }) {
            out.extend_from_slice(chunk);
            true
        } else {
            if !self.try_encode_block_inner(tree, chunk, pha_enabled, trusted_symbols, out)? {
                let sym = chunk
                    .iter()
                    .copied()
                    .find(|&b| tree.rank_of(b).is_none())
                    .unwrap_or_default();
                return Err(pivco_err!("Byte {sym:#04x} is not present in PivcoTree"));
            }
            let enc_padded = ((out.len() - block_start) + 3) & !3;
            if enc_padded >= raw_padded - (raw_padded >> RAW_BLOCK_MIN_GAIN_SHIFT) {
                out.truncate(block_start);
                out.extend_from_slice(chunk);
                true
            } else {
                false
            }
        };
        let pad = (4 - ((out.len() - payload_base) & 3)) & 3;
        if pad > 0 {
            out.extend_from_slice(&[0u8; 3][..pad]);
        }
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

    /// Encodes `input` in `block_size` blocks, appending each block's bytes (padded to 4 bytes)
    /// to `out` and passing `on_offset` every block's sentinel entry (`0`, then each block's end
    /// offset combined with [`RAW_BLOCK_BIT`] when stored uncompressed).
    #[expect(clippy::too_many_arguments)]
    fn encode_payload<'t>(
        &mut self,
        tree_of: impl Fn(usize) -> &'t PivcoTree,
        input: &[u8],
        pha_enabled: bool,
        trusted_symbols: bool,
        block_size: usize,
        out: &mut Vec<u8>,
        mut on_offset: impl FnMut(u32),
    ) -> Result<()> {
        let base = out.len();
        on_offset(0);
        for (b, chunk) in input.chunks(block_size).enumerate() {
            let end_entry = self.encode_container_block(
                tree_of(b),
                chunk,
                pha_enabled,
                trusted_symbols,
                base,
                out,
            )?;
            on_offset(end_entry);
        }
        Ok(())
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
        populate_segment_counts(input, &mut counts, opts.allow_flat, true);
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
                populate_segment_counts(input, &mut counts, opts.allow_flat, true);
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
            populate_segment_counts(input, &mut counts, opts.allow_flat, true);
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
                entropy_bits_with_len(counts, counts.iter().sum())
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
                let sampled = sample_histogram_unpatched(input, &mut counts);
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
                        patch_unseen_counts(input, &mut counts, input.len());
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
                let sampled = sample_histogram_unpatched(input, &mut counts);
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
                        patch_unseen_counts(input, &mut counts, input.len());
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
                    patch_unseen_counts(input, &mut counts, input.len());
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
                populate_segment_counts(input, &mut counts, opts.allow_flat, true);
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
            for (block_idx, chunk) in input.chunks(block_size).enumerate() {
                let entry = self.encode_container_block(
                    tree,
                    chunk,
                    opts.pha_enabled,
                    trusted,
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

    /// Compresses `input` into a [`compress_bytes`] container appended to `out`, reusing this
    /// encoder's scratch buffers.
    ///
    /// The container is written in place: no intermediate payload, tree, or offset buffer is
    /// built or copied. All-raw output with large unused tree metadata compacts its framing
    /// in place after encoding.
    pub fn compress_into(
        &mut self,
        input: &[u8],
        opts: ByteOptions,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let block_size = opts.resolved_block_size()?;
        let max_depth = opts.resolved_max_depth()?;
        let len = input.len();
        let block_size_u16 = u16::try_from(block_size)
            .map_err(|_| pivco_err!("Pivco block_size exceeds u16::MAX"))?;
        if len == 0 {
            let empty_tree = PivcoTree::from_histogram_with_options(
                &[0u64; MAX_SYMBOLS],
                opts.tree_mode,
                opts.allow_flat,
                max_depth,
                opts.joint_effort,
                opts.pha_enabled,
                block_size,
            )?;
            out.reserve(ContainerHeader::BYTES + 16);
            let header_start = out.len();
            out.resize(header_start + ContainerHeader::BYTES, 0);
            let tree_start = out.len();
            empty_tree.write_to(out);
            let tree_len = u16::try_from(out.len() - tree_start)
                .map_err(|_| pivco_err!("PivcoTree metadata exceeds u16::MAX"))?;
            let header = ContainerHeader {
                features: FormatFeatures::NONE,
                block_size: block_size_u16,
                len: 0,
                tree_len,
            };
            out[header_start..header_start + ContainerHeader::BYTES]
                .copy_from_slice(&header.to_bytes()?);
            return Ok(());
        }
        let plan = plan_trees_with_scratch(
            input,
            opts,
            block_size,
            max_depth,
            &mut self.seg_counts,
            &mut self.seg_lens,
            &mut self.seg_tree,
        )?;
        let num_blocks = len.div_ceil(block_size);
        let num_offsets = num_blocks + 1;
        out.reserve(
            ContainerHeader::BYTES
                + 512 * plan.num_trees()
                + plan.block_trees.len()
                + 4 * num_offsets
                + payload_capacity(len, block_size),
        );
        let header_start = out.len();
        out.resize(header_start + ContainerHeader::BYTES, 0);
        let tree_start = out.len();
        plan.first_tree.write_to(out);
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
        out[offsets_start..offsets_start + 4].copy_from_slice(&0u32.to_le_bytes());
        for (block_idx, chunk) in input.chunks(block_size).enumerate() {
            let end_entry = self.encode_container_block(
                plan.tree_of(block_idx),
                chunk,
                opts.pha_enabled,
                true,
                payload_base,
                out,
            )?;
            let p = offsets_start + 4 * (block_idx + 1);
            out[p..p + 4].copy_from_slice(&end_entry.to_le_bytes());
        }
        // Every payload is literal, so no compressed block uses the fitted tree. Keep the
        // existing singleton metadata form when replacing a large preorder tree pays off.
        if has_unused_expensive_raw_metadata(
            usize::from(tree_len),
            plan.num_trees() > 1,
            &out[offsets_start..payload_base],
        ) {
            let new_offsets_start = header_start + ((tree_start + 2 - header_start + 3) & !3);
            let new_end = out.len() - (offsets_start - new_offsets_start);
            out.copy_within(offsets_start.., new_offsets_start);
            out.truncate(new_end);
            out[tree_start] = TreeOpcode::Leaf.to_byte();
            out[tree_start + 1] = input[0];
            out[tree_start + 2..new_offsets_start].fill(0);
            let raw_header = ContainerHeader {
                features: FormatFeatures::NONE,
                tree_len: 2,
                ..header
            };
            out[header_start..header_start + ContainerHeader::BYTES]
                .copy_from_slice(&raw_header.to_bytes()?);
        }
        Ok(())
    }

    /// Encodes a single block of `symbols` (`1..=MAX_BYTE_BLOCK_SIZE`) under `tree`, appending
    /// the encoded bytes to `out`.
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
        let start = out.len();
        if !self.try_encode_block_inner(tree, symbols, pha_enabled, false, out)? {
            out.truncate(start);
            let sym = symbols
                .iter()
                .copied()
                .find(|&b| tree.rank_of(b).is_none())
                .unwrap_or_default();
            return Err(pivco_err!("Byte {sym:#04x} is not present in PivcoTree"));
        }
        let pad = (4 - ((out.len() - start) & 3)) & 3;
        out.resize(out.len() + pad, 0);
        Ok(())
    }

    // Keep ordered-tree setup out of the general encoder's stack frame.
    #[cfg(target_arch = "x86_64")]
    #[inline(never)]
    fn try_encode_ordered(
        &mut self,
        tree: &PivcoTree,
        symbols: &[u8],
        pha_enabled: bool,
        out: &mut Vec<u8>,
    ) -> Result<bool> {
        let n = symbols.len();
        debug_assert!(tree.is_order_preserving);
        match tree.nodes[0] {
            PivcoNode::Flat { depth, base_rank } => {
                let base = usize::from(base_rank);
                let count = 1usize << depth;
                let first = tree.rank_to_sym()[base];
                let last = tree.rank_to_sym()[base + count - 1];
                if usize::from(last) - usize::from(first) + 1 != count {
                    return Ok(false);
                }
                let start = out.len();
                crate::simd::pack_flat_codes(depth, symbols, first, out);
                let pad = (4 - ((out.len() - start) & 3)) & 3;
                out.resize(out.len() + pad, 0);
            }
            PivcoNode::Internal {
                left_child: ChildSpec::Node(_),
                right_child: ChildSpec::Node(_),
                ..
            } => {
                self.ensure_capacity(n, usize::from(tree.max_internal_depth));
                self.ranks_root[..n].copy_from_slice(symbols);
                // Noncontiguous Flat leaves need rank mapping; reuse the bitmap storage
                // after the parent planes have been emitted. This grows by at most 24 KiB.
                if self.bm_scratch.len() < n {
                    self.bm_scratch.resize(n, 0);
                }
                encode_block_ranks(
                    true,
                    tree,
                    &mut self.ranks_root[..n + PARTITION_SLACK],
                    n,
                    pha_enabled,
                    &mut self.bm_scratch,
                    &mut self.rans_words,
                    &mut self.part_arena,
                    &mut self.hdr_buf,
                    out,
                )?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn try_encode_block_inner(
        &mut self,
        tree: &PivcoTree,
        symbols: &[u8],
        pha_enabled: bool,
        trusted_symbols: bool,
        out: &mut Vec<u8>,
    ) -> Result<bool> {
        let n = symbols.len();
        pivco_ensure!(
            (1..=MAX_BYTE_BLOCK_SIZE).contains(&n),
            "Pivco byte block length {n} must be in 1..={MAX_BYTE_BLOCK_SIZE}"
        );

        // Fast-path root `Flat(8)` (`256` symbols, `1` byte per code) and `SingleLeaf`:
        // - Identity order (`sym_to_rank[i] == i`): payload is `symbols` verbatim (`memcpy`).
        // - Permuted order (`base_rank == 0`): map `symbols` straight into `out` without `ranks_root`.
        if tree.is_identity_flat8 {
            out.extend_from_slice(symbols);
            return Ok(true);
        }
        match tree.nodes[0] {
            PivcoNode::Flat {
                depth: 8,
                base_rank: 0,
            } => {
                let start = out.len();
                out.reserve(n);
                // SAFETY: `out` reserved at least `n` spare bytes, and `map_bytes_lut_unchecked`
                // writes every byte in `0..n` without reading from the destination.
                unsafe {
                    let dst_slice = core::slice::from_raw_parts_mut(out.as_mut_ptr().add(start), n);
                    map_bytes_lut_unchecked(symbols, &tree.sym_to_rank, dst_slice);
                    out.set_len(start + n);
                }
                return Ok(true);
            }
            PivcoNode::SingleLeaf { sym } => {
                if !trusted_symbols && !all_bytes_eq(symbols, sym) {
                    return Ok(false);
                }
                return Ok(true);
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
                encode_two_leaf_block_trusted(
                    symbols,
                    right_sym,
                    pha_enabled,
                    &mut self.bm_scratch,
                    &mut self.rans_words,
                    &mut self.hdr_buf,
                    out,
                )?;
                return Ok(true);
            }
            PivcoNode::Flat { .. } | PivcoNode::Internal { .. } => {}
        }

        #[cfg(target_arch = "x86_64")]
        if trusted_symbols && tree.is_order_preserving && n >= 128 {
            let feats = crate::simd::x86::features();
            // VBMI/VBMI2 mapping is already cheap; avoid replacing it with extra copies.
            if feats.avx2
                && !feats.avx512
                && self.try_encode_ordered(tree, symbols, pha_enabled, out)?
            {
                return Ok(true);
            }
        }
        if trusted_symbols
            && crate::codec::encode_block_symbols_spine(
                tree,
                symbols,
                pha_enabled,
                &mut self.bm_scratch,
                &mut self.rans_words,
                &mut self.hdr_buf,
                out,
            )?
        {
            return Ok(true);
        }
        self.ensure_capacity(n, usize::from(tree.max_internal_depth));
        if trusted_symbols
            && crate::codec::encode_block_symbols_one_child(
                tree,
                symbols,
                &mut self.ranks_root,
                pha_enabled,
                &mut self.bm_scratch,
                &mut self.rans_words,
                &mut self.part_arena,
                &mut self.hdr_buf,
                out,
            )?
        {
            return Ok(true);
        }

        if trusted_symbols
            && crate::simd::mapped_root_available()
            && crate::codec::encode_block_symbols_two_children(
                tree,
                symbols,
                &mut self.ranks_root,
                pha_enabled,
                &mut self.bm_scratch,
                &mut self.rans_words,
                &mut self.part_arena,
                &mut self.hdr_buf,
                out,
            )?
        {
            return Ok(true);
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
            return Ok(false);
        }

        encode_block_ranks(
            false,
            tree,
            &mut self.ranks_root[..n + PARTITION_SLACK],
            n,
            pha_enabled,
            &mut self.bm_scratch,
            &mut self.rans_words,
            &mut self.part_arena,
            &mut self.hdr_buf,
            out,
        )?;
        Ok(true)
    }
}

/// Reusable single-threaded bottom-up SIMD block decoder for 256-symbol byte streams (analogous to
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
    /// Creates a new [`ByteDecoder`] with lazily grown scratch buffers (`0` upfront heap allocs).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            ws: DecodeWorkspace::empty(),
            tree: PivcoTree::placeholder(),
            extra_tree_spans: Vec::new(),
        }
    }

    /// Creates a new [`ByteDecoder`] pre-sized for `tree` and `max_block_len`.
    #[must_use]
    pub fn for_tree(tree: &PivcoTree, max_block_len: usize) -> Self {
        Self {
            ws: DecodeWorkspace::for_tree(tree, max_block_len.min(MAX_BYTE_BLOCK_SIZE)),
            tree: PivcoTree::placeholder(),
            extra_tree_spans: Vec::new(),
        }
    }

    /// Decompresses a [`compress_bytes`] container straight into `out`, returning the number of
    /// bytes written.
    ///
    /// Unlike [`decompress_bytes`], this neither copies the payload nor allocates once the
    /// decoder has warmed up, and each block's root merge writes directly into `out`. `out` must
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
            return decompress_raw_container(
                encoded,
                &view,
                &self.extra_tree_spans,
                &mut self.tree,
                out,
            );
        }
        if view.num_blocks() == 0 {
            let (lo, hi) = view.tree_span(0, &self.extra_tree_spans);
            self.tree.parse_for_decode_into(&encoded[lo..hi])?;
            for &(lo, hi) in &self.extra_tree_spans {
                self.tree.parse_for_decode_into(&encoded[lo..hi])?;
            }
            return Ok(0);
        }
        let mut current = usize::MAX;
        let mut checked_lo = 0u64;
        for b in 0..view.num_blocks() {
            let start = b * view.block_size;
            let block_len = (view.len - start).min(view.block_size);
            let (wire, wire_tail) = view.block_wire_with_tail(b);
            if view.block_is_raw(b) {
                out[start..start + block_len].copy_from_slice(&wire[..block_len]);
            } else {
                let t = view.block_tree(b);
                if t != current {
                    let (lo, hi) = view.tree_span(t, &self.extra_tree_spans);
                    self.tree.parse_for_decode_into(&encoded[lo..hi])?;
                    if t < 64 {
                        checked_lo |= 1u64 << t;
                    }
                    current = t;
                }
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
    let mut bm_scratch = [MaybeUninit::<u8>::uninit(); MAX_BYTE_BM_BYTES];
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

/// Writes LSB-first packed bits into a possibly uninitialized byte buffer, one `u64` word at a
/// time.
pub(crate) struct PackedBits<'a> {
    out: &'a mut [MaybeUninit<u8>],
    written: usize,
    acc: u64,
    acc_bits: u32,
}

#[inline]
fn write_word(dst: &mut [MaybeUninit<u8>], word: u64) {
    for (d, b) in dst.iter_mut().zip(word.to_le_bytes()) {
        d.write(b);
    }
}

impl<'a> PackedBits<'a> {
    pub(crate) const fn new(out: &'a mut [MaybeUninit<u8>]) -> Self {
        Self {
            out,
            written: 0,
            acc: 0,
            acc_bits: 0,
        }
    }

    #[inline]
    fn push_bit(&mut self, bit: bool) {
        self.acc |= u64::from(bit) << self.acc_bits;
        self.acc_bits += 1;
        if self.acc_bits == 64 {
            write_word(&mut self.out[self.written..self.written + 8], self.acc);
            self.written += 8;
            self.acc = 0;
            self.acc_bits = 0;
        }
    }

    /// Appends `words` whole words, the `w`th being `word_at(w)`.
    #[inline]
    fn push_words(&mut self, words: usize, mut word_at: impl FnMut(usize) -> u64) {
        debug_assert!(words == 0 || self.acc_bits == 0);
        let dst = &mut self.out[self.written..self.written + words * 8];
        for (w, d) in dst.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            write_word(d, word_at(w));
        }
        self.written += words * 8;
    }

    fn push_comparison<const LT: bool>(&mut self, src: &[u8], target: u8, invert: bool) {
        let hit = |v| (if LT { v < target } else { v == target }) ^ invert;
        let mut i = 0;
        while self.acc_bits != 0 && i < src.len() {
            self.push_bit(hit(src[i]));
            i += 1;
        }
        let rest = &src[i..];
        let words = rest.len() / 64;
        if words > 0 {
            crate::simd::byte_predicate_words_into::<LT>(
                &rest[..words * 64],
                target,
                invert,
                &mut self.out[self.written..self.written + words * 8],
            );
            self.written += words * 8;
        }
        for &v in &rest[words * 64..] {
            self.push_bit(hit(v));
        }
    }

    /// Compares raw-bypass blocks without expanding an intermediate byte-per-row result.
    fn push_byte_predicate(&mut self, src: &[u8], pred: BytePredicate) {
        match pred {
            BytePredicate::Eq(v) => self.push_comparison::<false>(src, v, false),
            BytePredicate::NotEq(v) => self.push_comparison::<false>(src, v, true),
            BytePredicate::Lt(v) => self.push_comparison::<true>(src, v, false),
            BytePredicate::Gte(v) => self.push_comparison::<true>(src, v, true),
            BytePredicate::Lte(u8::MAX) => self.push_const(src.len(), true),
            BytePredicate::Gt(u8::MAX) => self.push_const(src.len(), false),
            BytePredicate::Lte(v) => self.push_comparison::<true>(src, v + 1, false),
            BytePredicate::Gt(v) => self.push_comparison::<true>(src, v + 1, true),
        }
    }

    /// Appends one bit per byte of `bytes01` (each `0` or `1`), xor-ed with `negate`.
    pub(crate) fn push_bytes01(&mut self, bytes01: &[u8], negate: bool) {
        let mut i = 0usize;
        while self.acc_bits != 0 && i < bytes01.len() {
            self.push_bit((bytes01[i] != 0) ^ negate);
            i += 1;
        }
        let rest = &bytes01[i..];
        let words = rest.len() / 64;
        if words > 1
            && cfg!(any(
                target_arch = "x86_64",
                all(target_arch = "aarch64", target_feature = "neon")
            ))
        {
            debug_assert!(rest[..words * 64].iter().all(|&b| b <= 1));
            // A zero comparison followed by inversion packs nonzero boolean bytes.
            crate::simd::byte_predicate_words_into::<false>(
                &rest[..words * 64],
                0,
                !negate,
                &mut self.out[self.written..self.written + words * 8],
            );
            self.written += words * 8;
        } else {
            let xor = if negate { !0u64 } else { 0 };
            self.push_words(words, |w| pack_64_bytes01(&rest[w * 64..w * 64 + 64]) ^ xor);
        }
        for &b in &rest[words * 64..] {
            self.push_bit((b != 0) ^ negate);
        }
    }

    /// Appends `n` packed LSB-first bits, xor-ed with `invert`.
    pub(crate) fn push_packed_bits(&mut self, bm: &[u8], n: usize, invert: bool) {
        if self.acc_bits == 0 {
            let full_words = n / 64;
            let xor = if invert { !0u64 } else { 0 };
            let nbytes = full_words * 8;
            crate::simd::copy_xor_bytes_into(
                &bm[..nbytes],
                xor as u8,
                &mut self.out[self.written..self.written + nbytes],
            );
            self.written += nbytes;
            let rem = n & 63;
            if rem > 0 {
                let tail_bytes = rem.div_ceil(8);
                let mut buf = [0u8; 8];
                buf[..tail_bytes].copy_from_slice(&bm[full_words * 8..full_words * 8 + tail_bytes]);
                self.acc = (u64::from_le_bytes(buf) ^ xor) & ((1u64 << rem) - 1);
                self.acc_bits = rem as u32;
            }
        } else {
            self.push_packed_unaligned(bm, n, invert);
        }
    }

    #[inline(never)]
    fn push_packed_unaligned(&mut self, bm: &[u8], n: usize, invert: bool) {
        let shift = self.acc_bits;
        debug_assert!((1..64).contains(&shift));
        let words = n / 64;
        let bytes = words * 8;
        let xor = if invert { u64::MAX } else { 0 };

        if bytes != 0 {
            self.acc = crate::simd::copy_shift_packed_words(
                &bm[..bytes],
                invert,
                shift,
                self.acc,
                &mut self.out[self.written..self.written + bytes],
            );
            self.written += bytes;
        }

        let rem = n & 63;
        if rem != 0 {
            let mut last = [0u8; 8];
            last[..rem.div_ceil(8)].copy_from_slice(&bm[bytes..bytes + rem.div_ceil(8)]);
            let word = (u64::from_le_bytes(last) ^ xor) & ((1u64 << rem) - 1);
            self.acc |= word << shift;
            let total = shift + rem as u32;
            if total >= 64 {
                write_word(&mut self.out[self.written..self.written + 8], self.acc);
                self.written += 8;
                self.acc = word >> (64 - shift);
                self.acc_bits = total - 64;
            } else {
                self.acc_bits = total;
            }
        }
    }
    /// Appends `n` copies of `bit`.
    pub(crate) fn push_const(&mut self, mut n: usize, bit: bool) {
        while self.acc_bits != 0 && n > 0 {
            self.push_bit(bit);
            n -= 1;
        }
        let word = if bit { !0u64 } else { 0 };
        self.push_words(n / 64, |_| word);
        for _ in 0..n % 64 {
            self.push_bit(bit);
        }
    }

    /// Flushes the partial word, leaving bits past the last pushed one cleared, and checks that
    /// every byte of the buffer was written.
    pub(crate) fn finish(self) -> Result<()> {
        let trailing = (self.acc_bits as usize).div_ceil(8);
        let bytes = self.acc.to_le_bytes();
        for (d, &b) in self.out[self.written..self.written + trailing]
            .iter_mut()
            .zip(&bytes)
        {
            d.write(b);
        }
        pivco_ensure_eq!(
            self.written + trailing,
            self.out.len(),
            "Predicate wrote {} of {} bitmask bytes",
            self.written + trailing,
            self.out.len()
        );
        Ok(())
    }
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
    /// histogram. If every block is raw, large unused tree metadata is reduced to a singleton.
    pub fn encode(input: &[u8], opts: ByteOptions) -> Result<Self> {
        let block_size = opts.resolved_block_size()?;
        let max_depth = opts.resolved_max_depth()?;
        let mut enc = ByteEncoder::empty();
        let plan = plan_trees_with_scratch(
            input,
            opts,
            block_size,
            max_depth,
            &mut enc.seg_counts,
            &mut enc.seg_lens,
            &mut enc.seg_tree,
        )?;
        Self::encode_with_plan(input, plan, opts, true, &mut enc)
    }

    /// Encodes `input` using a caller-supplied [`PivcoTree`] (for example, built from a sample
    /// histogram or [`PivcoTree::from_code_lens`]). The supplied tree is retained even when all
    /// blocks are raw.
    pub fn encode_with_tree(input: &[u8], tree: PivcoTree, opts: ByteOptions) -> Result<Self> {
        let mut enc = ByteEncoder::empty();
        Self::encode_with_plan(
            input,
            TreePlan {
                first_tree: tree,
                extra_trees: Vec::new(),
                block_trees: Vec::new(),
            },
            opts,
            false,
            &mut enc,
        )
    }

    fn encode_with_plan(
        input: &[u8],
        mut plan: TreePlan,
        opts: ByteOptions,
        trusted_symbols: bool,
        encoder: &mut ByteEncoder,
    ) -> Result<Self> {
        let block_size = opts.resolved_block_size()?;
        let _ = opts.resolved_max_depth()?;
        let len = input.len();
        if len == 0 {
            return Ok(Self {
                len: 0,
                block_size,
                trees: plan.into_trees(),
                block_trees: Vec::new(),
                block_offsets: Vec::new(),
                payload: Vec::new(),
            });
        }

        let num_blocks = len.div_ceil(block_size);
        let mut block_offsets = Vec::with_capacity(4 * (num_blocks + 1));
        let mut payload = Vec::with_capacity(payload_capacity(len, block_size));
        encoder.encode_payload(
            |b| plan.tree_of(b),
            input,
            opts.pha_enabled,
            trusted_symbols,
            block_size,
            &mut payload,
            |off| block_offsets.extend_from_slice(&off.to_le_bytes()),
        )?;
        // Preserve caller-supplied trees. Automatically fitted trees carry no payload
        // semantics when every block is raw, so keep only the existing singleton form.
        if trusted_symbols
            && has_unused_expensive_raw_metadata(
                plan.first_tree.serialized_len(),
                plan.num_trees() > 1,
                &block_offsets,
            )
        {
            plan.first_tree = PivcoTree::from_bytes(&[TreeOpcode::Leaf.to_byte(), input[0]])?;
            plan.extra_trees.clear();
            plan.block_trees.clear();
        }
        let block_trees = plan.block_trees.clone();
        Ok(Self {
            len,
            block_size,
            trees: plan.into_trees(),
            block_trees,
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

    /// The stream's first tree, which codes compressed blocks unless the stream is segmented.
    /// An all-raw stream may carry an unused singleton tree.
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

    /// The tree that codes block `block_idx`.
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
            extra_trees: &self.trees[1..],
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
        let (lo0, hi0) = view.first_tree;
        trees.push(PivcoTree::from_bytes(&bytes[lo0..hi0])?);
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
        let (lo0, hi0) = view.first_tree;
        trees.push(PivcoTree::from_bytes(&container[lo0..hi0])?);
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

    /// The tree that codes block `block_idx`.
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

    #[inline]
    fn block_payload_with_tail(&self, block_idx: usize) -> (&'a [u8], &'a [u8]) {
        let lo = (le_u32_at(self.offsets, block_idx) & BLOCK_OFFSET_MASK) as usize;
        let hi = (le_u32_at(self.offsets, block_idx + 1) & BLOCK_OFFSET_MASK) as usize;
        (&self.payload[lo..hi], &self.payload[lo..])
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
        let mut ws = DecodeWorkspace::empty();
        for b in 0..self.num_blocks() {
            let start = b * self.block_size;
            let block_len = self.block_len(b);
            let (wire, wire_tail) = self.block_payload_with_tail(b);
            if self.block_is_raw(b) {
                out[start..start + block_len].copy_from_slice(&wire[..block_len]);
            } else {
                ws.decode_block_symbols_exact_with_tail(
                    self.block_tree(b),
                    block_len,
                    wire,
                    wire_tail,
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
        self.decode_range_into(start, end, &mut ByteDecoder::new(), &mut out)?;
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
        let block_len = self.block_len(block_idx);
        let wire = self.block_payload(block_idx);
        if self.block_is_raw(block_idx) {
            return Ok(wire[pos_in_block]);
        }
        decode_symbol_at(self.block_tree(block_idx), wire, block_len, pos_in_block)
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
        if out_bytes == 0 {
            return Ok(out);
        }
        let mut ws = DecodeWorkspace::empty();
        self.evaluate_predicate_uninit(pred, &mut ws, &mut out.spare_capacity_mut()[..out_bytes])?;
        // SAFETY: `evaluate_predicate_uninit` returned `Ok`, so every byte in `..out_bytes` was
        // initialized.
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
                bits.push_byte_predicate(wire, pred);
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
///
/// Stores `first_tree` inline so the common single-tree case allocates zero heap memory.
struct TreePlan {
    first_tree: PivcoTree,
    extra_trees: Vec<PivcoTree>,
    /// Little-endian `u16` tree index per block, or empty when there is one tree.
    block_trees: Vec<u8>,
}

impl TreePlan {
    #[inline]
    fn num_trees(&self) -> usize {
        1 + self.extra_trees.len()
    }

    #[inline]
    fn tree_of(&self, block_idx: usize) -> &PivcoTree {
        let t = block_tree_index(&self.block_trees, block_idx);
        if t == 0 {
            &self.first_tree
        } else {
            &self.extra_trees[t - 1]
        }
    }

    fn into_trees(self) -> Vec<PivcoTree> {
        let mut trees = Vec::with_capacity(1 + self.extra_trees.len());
        trees.push(self.first_tree);
        trees.extend(self.extra_trees);
        trees
    }

    fn as_ref(&self) -> TreePlanRef<'_> {
        TreePlanRef {
            extra_trees: &self.extra_trees,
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
    extra_trees: &'a [PivcoTree],
    /// Little-endian `u16` tree index per block, or empty when there is one tree.
    block_trees: &'a [u8],
}

impl TreePlanRef<'_> {
    fn features(self) -> FormatFeatures {
        if self.extra_trees.is_empty() {
            FormatFeatures::NONE
        } else {
            FormatFeatures::SEGMENT_TREES
        }
    }

    /// Appends the `SEGMENT_TREES` section that follows the first tree: the number of extra trees
    /// (`u16`), each as a `u16` length and its bytes, then one `u16` tree index per block.
    /// Writes nothing when there is one tree.
    fn write_section_to(self, out: &mut Vec<u8>) -> Result<()> {
        if self.extra_trees.is_empty() {
            return Ok(());
        }
        let extra = u16::try_from(self.extra_trees.len())
            .map_err(|_| pivco_err!("Pivco byte container has more than 65,536 trees"))?;
        out.extend_from_slice(&extra.to_le_bytes());
        for tree in self.extra_trees {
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

/// Minimum segment byte length (`32 KiB`) at which [`plan_trees_with_scratch`] samples evenly
/// spaced slices instead of histogramming every byte up front.
const SEGMENT_SAMPLE_MIN_BYTES: usize = 32_768;

/// Writer-side OP candidates may use at most 2% more modeled bits than the unconstrained
/// optimum (a lower bound on the exact height-limited cost). No wire interpretation changes.
const OP_TREE_MAX_EXCESS_PER_MILLE: u16 = 20;

/// Flat-enabled x86 segments containing a constant byte or only zero and one use one
/// validated SIMD pass for their exact histogram. Other segments retain the stratified sample and full unseen scan.
/// Populates `slot` for segment `chunk`: samples evenly spaced `192`-byte slices (`24 KiB` on
/// `>= 64 KiB` segments, `12 KiB` on `32..64 KiB` segments) when `chunk.len() >= 32_768`, scanning
/// `chunk` with the 256-bit SIMD unseen-byte detector so every byte present in `chunk` has a
/// non-zero count (falling back to exact [`accumulate_histogram`] if unseen bytes exceed `1 / 256`
/// of `chunk`).
fn populate_segment_counts(
    chunk: &[u8],
    slot: &mut [u64; MAX_SYMBOLS],
    allow_narrow_mixed_runs: bool,
    sampled_histograms: bool,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if allow_narrow_mixed_runs
        && chunk.len() >= SEGMENT_SAMPLE_MIN_BYTES
        && chunk[0] > 1
        && let Some(symbol) = crate::simd::constant_byte(chunk)
    {
        slot.fill(0);
        slot[usize::from(symbol)] = chunk.len() as u64;
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    if allow_narrow_mixed_runs
        && chunk.len() >= SEGMENT_SAMPLE_MIN_BYTES
        && let Some(ones) = crate::simd::count_zero_one_bytes(chunk)
    {
        slot.fill(0);
        slot[0] = (chunk.len() - ones) as u64;
        slot[1] = ones as u64;
        return false;
    }
    let sampled = if sampled_histograms && chunk.len() >= SEGMENT_SAMPLE_MIN_BYTES {
        if allow_narrow_mixed_runs {
            sample_histogram_stratified_for_writer(chunk, slot)
        } else {
            sample_histogram_stratified(chunk, slot)
        }
    } else {
        None
    };
    if let Some(active) = sampled {
        if active < MAX_SYMBOLS {
            let max_unseen = chunk.len() >> 8;
            let unseen_hits = patch_unseen_counts(chunk, slot, max_unseen);
            if unseen_hits > max_unseen {
                slot.fill(0);
                accumulate_histogram(chunk, slot);
                return false;
            }
        }
        true
    } else {
        slot.fill(0);
        accumulate_histogram(chunk, slot);
        false
    }
}

/// Residual finite-sample overfitting guard (in scaled segment bits) for integer-length Huffman
/// tables fitted to a stratified sample.
#[inline]
fn sample_overfit_guard_bits(counts: &[u64; MAX_SYMBOLS], seg_bytes: usize, sampled: bool) -> u64 {
    if !sampled {
        return 0;
    }
    let active = counts.iter().filter(|&&c| c != 0).count() as u64;
    (active * seg_bytes as u64) >> 17
}

/// Plans which tree codes each block (`pivcohuf_file.c:206-239`): builds `first_tree` from Segment
/// 0's histogram so heterogeneous inputs (e.g. TAR headers + binary payloads) never pollute
/// Segment 0's tree, adds a new tree for any subsequent segment where its own code lengths save
/// more than [`SEGMENT_TREE_MIN_GAIN_BITS`] (`128` bytes), and collapses back to a single
/// whole-input tree only if multiple trees fail to pay for their wire framing, reusing caller
/// scratch buffers across calls.
#[expect(clippy::too_many_lines)]
fn plan_trees_with_scratch(
    input: &[u8],
    opts: ByteOptions,
    block_size: usize,
    max_depth: u8,
    seg_counts: &mut Vec<[u64; MAX_SYMBOLS]>,
    lens: &mut Vec<[u8; MAX_SYMBOLS]>,
    seg_tree: &mut Vec<u16>,
) -> Result<TreePlan> {
    let build = |counts: &[u64; MAX_SYMBOLS]| {
        if opts.tree_mode == PivcoTreeMode::OrderPreserving
            && opts.allow_flat
            && let Some(tree) =
                PivcoTree::from_histogram_fast_op(counts, max_depth, OP_TREE_MAX_EXCESS_PER_MILLE)
        {
            return Ok(tree);
        }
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
    let effective_effort = if opts.allow_flat && opts.tree_mode == PivcoTreeMode::Huffman {
        opts.joint_effort
    } else {
        JointEffort::Plain
    };
    let finish_lens =
        |counts: &[u64; MAX_SYMBOLS], mut out: [u8; MAX_SYMBOLS]| -> [u8; MAX_SYMBOLS] {
            if effective_effort != JointEffort::Plain && !effective_effort.is_shallow_flat() {
                let eff_max_depth = max_depth.max(out.iter().copied().max().unwrap_or(1));
                let _ = crate::joint::joint_optimize_lengths_bounded(
                    counts,
                    &mut out,
                    effective_effort,
                    opts.pha_enabled,
                    block_size,
                    MAX_SYMBOLS,
                    eff_max_depth,
                );
            }
            if opts.allow_flat && counts.iter().all(|&c| c > 0) {
                let seg_n: u64 = counts.iter().sum();
                let seg_blocks_here = usize::try_from(seg_n)
                    .unwrap_or(usize::MAX)
                    .div_ceil(block_size) as u64;
                if coded_bits(counts, &out).saturating_add(32 * seg_blocks_here) >= 8 * seg_n {
                    out = [8u8; MAX_SYMBOLS];
                }
            }
            out
        };
    let plain_lens_of = |counts: &[u64; MAX_SYMBOLS]| -> Result<[u8; MAX_SYMBOLS]> {
        match opts.tree_mode {
            PivcoTreeMode::Huffman => Ok(huffman_code_lens(
                counts,
                max_depth,
                if effective_effort.is_shallow_flat() {
                    effective_effort
                } else {
                    JointEffort::Plain
                },
                opts.pha_enabled,
                block_size,
            )),
            PivcoTreeMode::OrderPreserving => Ok(build(counts)?.code_lens()),
        }
    };
    let lens_of = |counts: &[u64; MAX_SYMBOLS]| -> Result<[u8; MAX_SYMBOLS]> {
        Ok(finish_lens(counts, plain_lens_of(counts)?))
    };
    let build_from_lens = |counts: &[u64; MAX_SYMBOLS],
                           code_lens: &[u8; MAX_SYMBOLS]|
     -> Result<PivcoTree> {
        if *code_lens == [8u8; MAX_SYMBOLS] && opts.allow_flat {
            return Ok(PivcoTree::from_histogram(
                &[1u64; MAX_SYMBOLS],
                PivcoTreeMode::Huffman,
                true,
            ));
        }
        match opts.tree_mode {
            PivcoTreeMode::Huffman => match PivcoTree::from_code_lens(code_lens, opts.allow_flat) {
                Ok(tree) => Ok(tree),
                Err(_) => build(counts),
            },
            PivcoTreeMode::OrderPreserving => build(counts),
        }
    };
    let build_segment = |counts: &[u64; MAX_SYMBOLS]| -> Result<PivcoTree> {
        if opts.allow_flat && counts.iter().all(|&c| c > 0) {
            if opts.tree_mode == PivcoTreeMode::OrderPreserving {
                let tree = build(counts)?;
                let seg_n: u64 = counts.iter().sum();
                let seg_blocks_here = usize::try_from(seg_n)
                    .unwrap_or(usize::MAX)
                    .div_ceil(block_size) as u64;
                if coded_bits(counts, &tree.code_lens()).saturating_add(32 * seg_blocks_here)
                    >= 8 * seg_n
                {
                    return Ok(PivcoTree::from_histogram(
                        &[1u64; MAX_SYMBOLS],
                        PivcoTreeMode::Huffman,
                        true,
                    ));
                }
                return Ok(tree);
            }
            let cl = lens_of(counts)?;
            return build_from_lens(counts, &cl);
        }
        build(counts)
    };

    let seg_len = opts.segment_blocks.saturating_mul(block_size);
    let max_seg_bits = u64::from(max_depth) * seg_len as u64;
    if seg_len == 0 || input.len() <= seg_len || max_seg_bits <= SEGMENT_TREE_MIN_GAIN_BITS {
        seg_counts.resize(1, [0u64; MAX_SYMBOLS]);
        populate_segment_counts(
            input,
            &mut seg_counts[0],
            opts.allow_flat,
            opts.sampled_histograms,
        );
        return Ok(TreePlan {
            first_tree: build_segment(&seg_counts[0])?,
            extra_trees: Vec::new(),
            block_trees: Vec::new(),
        });
    }

    let n_segs = input.len().div_ceil(seg_len);
    seg_counts.resize(n_segs, [0u64; MAX_SYMBOLS]);
    let mut sampled_mask = 0u64;
    for (s, (slot, chunk)) in seg_counts[..n_segs]
        .iter_mut()
        .zip(input.chunks(seg_len))
        .enumerate()
    {
        if populate_segment_counts(chunk, slot, opts.allow_flat, opts.sampled_histograms) && s < 64
        {
            sampled_mask |= 1u64 << s;
        }
    }

    if opts.tree_mode != PivcoTreeMode::Huffman {
        // Order-preserving DP is O(sigma^2 * D), so avoid redundant solves:
        // 1. Build a single tree over `total` first (1 solve).
        // 2. Only build a per-segment tree when a segment's coding loss under the active trees
        //    exceeds the global tree's alphabetical-order excess plus the switching margin.
        // 3. Never build the same segment's tree twice (`own.code_lens()` reuses `own`).
        let mut total = [0u64; MAX_SYMBOLS];
        for counts in &seg_counts[..n_segs] {
            for (t, &c) in total.iter_mut().zip(counts) {
                *t += c;
            }
        }
        let total_len: u64 = total.iter().sum();
        let total_tree = build_segment(&total)?;
        let first_tree_wire_bits = 8 * (2 + total_tree.serialized_len()) as u64;
        let total_lens = total_tree.code_lens();
        let total_bits = coded_bits(&total, &total_lens);
        let total_excess = total_bits.saturating_sub(entropy_bits_with_len(&total, total_len));

        lens.clear();
        lens.push(total_lens);
        seg_tree.clear();
        seg_tree.reserve(n_segs);
        let mut extra_trees: Vec<PivcoTree> = Vec::new();
        let mut extra_tree_bytes = 0usize;
        let mut seg_coded_bits = 0u64;
        let mut total_fallback_bits = 0u64;

        for (s, counts) in seg_counts[..n_segs].iter().enumerate() {
            let is_sampled = if s < 64 {
                ((sampled_mask >> s) & 1) != 0
            } else {
                true
            };
            let this_seg_bytes = (input.len() - s * seg_len).min(seg_len);
            let guard_bits = sample_overfit_guard_bits(counts, this_seg_bytes, is_sampled);
            let min_gain = SEGMENT_TREE_MIN_GAIN_BITS + guard_bits;
            let count_sum: u64 = counts.iter().sum();
            let raw_bits = 8 * count_sum;
            total_fallback_bits =
                total_fallback_bits.saturating_add(coded_bits(counts, &total_lens).min(raw_bits));
            let own_excess = total_excess
                .saturating_mul(count_sum)
                .checked_div(total_len)
                .unwrap_or(0);
            let mut best = 0usize;
            let mut best_bits = u64::MAX;
            for (t_idx, t_lens) in lens.iter().enumerate() {
                let b = coded_bits(counts, t_lens);
                let b = if b == u64::MAX { b } else { b.min(raw_bits) };
                if b < best_bits {
                    best_bits = b;
                    best = t_idx;
                }
            }
            let candidate_loss = best_bits.saturating_sub(entropy_bits_with_len(counts, count_sum));
            let margin = min_gain.saturating_add(own_excess);
            // Wide alphabets make rejected DP solves expensive. Price their metadata before
            // solving; keep the existing policy for cheap narrow or majority-symbol layouts,
            // whose specialized merges can benefit from even a small extra tree.
            let price_metadata = candidate_loss > margin
                && counts.iter().filter(|&&c| c != 0).count() > 64
                && counts.iter().copied().max().unwrap_or(0) <= count_sum / 2;
            let wire_gate = if price_metadata {
                first_tree_wire_bits
            } else {
                0
            };
            if u16::try_from(1 + extra_trees.len()).is_ok()
                && best_bits > margin.saturating_add(wire_gate)
                && candidate_loss > margin.saturating_add(wire_gate)
            {
                let own = build_segment(counts)?;
                let own_lens = own.code_lens();
                let own_bits = coded_bits(counts, &own_lens);
                let own_wire_bits = if price_metadata {
                    8 * (2 + own.serialized_len()) as u64
                } else {
                    0
                };
                if own_bits
                    .saturating_add(min_gain)
                    .saturating_add(own_wire_bits)
                    < best_bits
                {
                    extra_tree_bytes += 2 + own.serialized_len();
                    extra_trees.push(own);
                    lens.push(own_lens);
                    best = extra_trees.len();
                    best_bits = own_bits;
                }
            }
            seg_coded_bits = seg_coded_bits.saturating_add(best_bits);
            seg_tree.push(best as u16);
        }

        if extra_trees.is_empty() {
            return Ok(TreePlan {
                first_tree: total_tree,
                extra_trees,
                block_trees: Vec::new(),
            });
        }

        let num_blocks = input.len().div_ceil(block_size);
        let seg_wire_overhead_bits = 8 * (2 + extra_tree_bytes + 2 * num_blocks) as u64;
        if total_fallback_bits <= seg_coded_bits.saturating_add(seg_wire_overhead_bits) {
            extra_trees.clear();
            return Ok(TreePlan {
                first_tree: total_tree,
                extra_trees,
                block_trees: Vec::new(),
            });
        }
        let block_trees = (0..num_blocks)
            .flat_map(|b| seg_tree[b / opts.segment_blocks].to_le_bytes())
            .collect();
        return Ok(TreePlan {
            first_tree: total_tree,
            extra_trees,
            block_trees,
        });
    }

    // Fast two-phase Huffman segment planning:
    // 1. Decide single-tree vs per-segment trees using plain `O(sigma)` Huffman lengths in `lens`
    //    (zero heap allocations, zero wasted `PivcoTree` builds or joint solves on discarded trees).
    // 2. Run `finish_lens` + `build_from_lens` ONLY on the surviving tree(s)!
    let first_plain = plain_lens_of(&seg_counts[0])?;
    let mut seg_plain_bits = coded_bits(&seg_counts[0], &first_plain);
    lens.clear();
    lens.push(first_plain);
    seg_tree.clear();
    seg_tree.reserve(n_segs);
    seg_tree.push(0u16);
    // Canonical nibble tree is 129 bytes; single-leaf is 2 bytes; pre-order `!allow_flat` <= 511 B.
    let est_one_tree_bytes = if opts.allow_flat { 129usize } else { 320usize };
    let mut est_extra_bytes = 0usize;

    for (rel_idx, counts) in seg_counts[1..n_segs].iter().enumerate() {
        let s = rel_idx + 1;
        let is_sampled = if s < 64 {
            ((sampled_mask >> s) & 1) != 0
        } else {
            true
        };
        let this_seg_bytes = (input.len() - s * seg_len).min(seg_len);
        let guard_bits = sample_overfit_guard_bits(counts, this_seg_bytes, is_sampled);
        let min_gain = SEGMENT_TREE_MIN_GAIN_BITS + guard_bits;
        let count_sum: u64 = counts.iter().sum();
        let mut best = 0usize;
        let mut best_bits = u64::MAX;
        for (t_idx, t_lens) in lens.iter().enumerate() {
            let b = coded_bits(counts, t_lens);
            if b < best_bits {
                best_bits = b;
                best = t_idx;
            }
        }
        if u16::try_from(lens.len()).is_ok()
            && (best_bits == u64::MAX
                || (best_bits > min_gain
                    && best_bits.saturating_sub(entropy_bits_with_len(counts, count_sum))
                        > min_gain))
        {
            let plain_own = plain_lens_of(counts)?;
            let plain_own_bits = coded_bits(counts, &plain_own);
            if best_bits == u64::MAX || plain_own_bits.saturating_add(min_gain) < best_bits {
                est_extra_bytes += 2 + est_one_tree_bytes;
                best = lens.len();
                lens.push(plain_own);
                best_bits = plain_own_bits;
            }
        }
        seg_plain_bits = seg_plain_bits.saturating_add(best_bits);
        seg_tree.push(best as u16);
    }

    let mut total = [0u64; MAX_SYMBOLS];
    for counts in &seg_counts[..n_segs] {
        for (t, &c) in total.iter_mut().zip(counts) {
            *t += c;
        }
    }
    let plain_total = plain_lens_of(&total)?;

    if lens.len() == 1 {
        let shaped = finish_lens(&total, plain_total);
        return Ok(TreePlan {
            first_tree: build_from_lens(&total, &shaped)?,
            extra_trees: Vec::new(),
            block_trees: Vec::new(),
        });
    }

    let num_blocks = input.len().div_ceil(block_size);
    let est_overhead_bits = 8 * (2 + est_extra_bytes + 2 * num_blocks) as u64;
    if coded_bits(&total, &plain_total) <= seg_plain_bits.saturating_add(est_overhead_bits) {
        let total_lens = finish_lens(&total, plain_total);
        return Ok(TreePlan {
            first_tree: build_from_lens(&total, &total_lens)?,
            extra_trees: Vec::new(),
            block_trees: Vec::new(),
        });
    }

    // Genuinely multi-modal input: shape only the `lens.len()` distinct segment trees.
    // Aggregate histograms per chosen segment tree on the stack so shaping weights reflect all assigned segments.
    let n_trees = lens.len();
    let sum_tree_hist = |target_idx: usize| -> [u64; MAX_SYMBOLS] {
        let mut th = [0u64; MAX_SYMBOLS];
        for (seg_idx, counts) in seg_counts[..n_segs].iter().enumerate() {
            if usize::from(seg_tree[seg_idx]) == target_idx {
                for (dst, &c) in th.iter_mut().zip(counts) {
                    *dst += c;
                }
            }
        }
        th
    };
    let th0 = sum_tree_hist(0);
    let first_shaped = finish_lens(&th0, lens[0]);
    let mut first_tree = build_from_lens(&th0, &first_shaped)?;
    let mut seg_coded_bits = 0u64;
    lens[0] = first_tree.code_lens();
    let mut extra_trees = Vec::with_capacity(n_trees - 1);
    let mut extra_tree_bytes = 0usize;
    for t_idx in 1..n_trees {
        let th = sum_tree_hist(t_idx);
        let shaped = finish_lens(&th, lens[t_idx]);
        let own = build_from_lens(&th, &shaped)?;
        lens[t_idx] = own.code_lens();
        extra_tree_bytes += 2 + own.serialized_len();
        extra_trees.push(own);
    }
    for (seg_idx, counts) in seg_counts[..n_segs].iter().enumerate() {
        let t_idx = usize::from(seg_tree[seg_idx]);
        seg_coded_bits = seg_coded_bits.saturating_add(coded_bits(counts, &lens[t_idx]));
    }
    let seg_wire_overhead_bits = 8 * (2 + extra_tree_bytes + 2 * num_blocks) as u64;
    let seg_limit_bits = seg_coded_bits.saturating_add(seg_wire_overhead_bits);
    if coded_bits(&total, &plain_total) <= seg_limit_bits {
        let total_lens = finish_lens(&total, plain_total);
        if coded_bits(&total, &total_lens) <= seg_limit_bits {
            first_tree = build_from_lens(&total, &total_lens)?;
            extra_trees.clear();
            return Ok(TreePlan {
                first_tree,
                extra_trees,
                block_trees: Vec::new(),
            });
        }
    }

    let block_trees = (0..num_blocks)
        .flat_map(|b| seg_tree[b / opts.segment_blocks].to_le_bytes())
        .collect();
    Ok(TreePlan {
        first_tree,
        extra_trees,
        block_trees,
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

/// Order-0 entropy of `counts` (with total count `n`) in bits, rounded down: no prefix code beats it.
fn entropy_bits_with_len(counts: &[u64; MAX_SYMBOLS], n: u64) -> u64 {
    if n == 0 {
        return 0;
    }
    let log_n = log2_f64(n as f64);
    let bits: f64 = counts
        .iter()
        .filter(|&&c| c != 0)
        .map(|&c| c as f64 * (log_n - log2_f64(c as f64)))
        .sum();
    FloatCore::floor(bits) as u64
}

/// A validated [`compress_bytes`] container that borrows its block offsets and payload.
pub(crate) struct ContainerView<'a> {
    pub(crate) len: usize,
    pub(crate) block_size: usize,
    pub(crate) first_tree: (usize, usize),
    /// One little-endian `u16` tree index per block, or empty when the stream has one tree.
    block_trees: &'a [u8],
    /// `num_blocks + 1` little-endian `u32` offsets into `payload`, validated monotonic,
    /// 4-byte aligned, starting at `0` and ending at `payload.len()`.
    offsets: &'a [u8],
    pub(crate) payload: &'a [u8],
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

pub(crate) trait SpanSink {
    fn clear(&mut self);
    fn reserve(&mut self, additional: usize);
    fn push(&mut self, span: (usize, usize));
    fn as_slice(&self) -> &[(usize, usize)];
    fn len(&self) -> usize;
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
    #[inline]
    fn as_slice(&self) -> &[(usize, usize)] {
        self
    }
    #[inline]
    fn len(&self) -> usize {
        Self::len(self)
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
    #[inline]
    fn as_slice(&self) -> &[(usize, usize)] {
        match self {
            Self::Inline { spans, len } => &spans[..*len],
            Self::Heap(v) => v,
        }
    }
    #[inline]
    fn len(&self) -> usize {
        self.as_slice().len()
    }
}

/// Zero-alloc [`SpanSink`] that counts extra segment trees without storing their spans.
struct DiscardSpans(usize);

impl SpanSink for DiscardSpans {
    #[inline]
    fn clear(&mut self) {
        self.0 = 0;
    }
    #[inline]
    fn reserve(&mut self, _additional: usize) {}
    #[inline]
    fn push(&mut self, _span: (usize, usize)) {
        self.0 += 1;
    }
    #[inline]
    fn as_slice(&self) -> &[(usize, usize)] {
        &[]
    }
    #[inline]
    fn len(&self) -> usize {
        self.0
    }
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
            for extra_idx in 0..extra {
                let n = usize::from(read_u16(bytes, &mut pos)?);
                trace.field(
                    pos - 2,
                    pos,
                    Field::ExtraTreeLen {
                        tree: 1 + extra_idx,
                    },
                );
                let end = pos
                    .checked_add(n)
                    .filter(|&e| e <= bytes.len())
                    .ok_or_else(|| pivco_err!("Truncated Pivco byte container tree metadata"))?;
                extra_spans.push((pos, end));
                pos = end;
            }
            let total_trees = 1 + extra_spans.len();
            let idx_end = num_blocks
                .checked_mul(2)
                .and_then(|n| n.checked_add(pos))
                .filter(|&e| e <= bytes.len())
                .ok_or_else(|| pivco_err!("Truncated Pivco byte container block tree indices"))?;
            block_trees = &bytes[pos..idx_end];
            for (b, c) in block_trees.as_chunks::<2>().0.iter().enumerate() {
                let t = usize::from(u16::from_le_bytes(*c));
                pivco_ensure!(
                    t < total_trees,
                    "Pivco block {b} names tree {t} of {total_trees}"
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
    fn tree_span(&self, t: usize, extra_spans: &[(usize, usize)]) -> (usize, usize) {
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
    tree: &mut PivcoTree,
    out: &mut [u8],
) -> Result<usize> {
    validate_unvisited_trees(encoded, view, extra_spans, 0, tree)?;
    if view.block_size.is_multiple_of(4) || view.num_blocks() == 1 {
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

/// Validates trees not compiled for compressed blocks, including raw-only referenced trees
/// and unreferenced `SEGMENT_TREES` entries, so
/// [`decompress_bytes`] and [`ByteDecoder::decompress_into`] match [`EncodedBytes::from_bytes`].
#[inline]
fn validate_unvisited_trees(
    encoded: &[u8],
    view: &ContainerView<'_>,
    extra_spans: &[(usize, usize)],
    checked_lo: u64,
    tree: &mut PivcoTree,
) -> Result<()> {
    if checked_lo & 1 == 0 {
        let (lo, hi) = view.first_tree;
        tree.validate_unused_for_decode(&encoded[lo..hi])?;
    }
    for (idx, &(lo, hi)) in extra_spans.iter().enumerate() {
        let t = idx + 1;
        if t >= 64 || (checked_lo >> t) & 1 == 0 {
            tree.validate_unused_for_decode(&encoded[lo..hi])?;
        }
    }
    Ok(())
}

/// Stack-backed fast path for one-shot [`decompress_bytes_into`] when `max_block_len <= 16_384`
/// (covering `DEFAULT_BYTE_BLOCK_SIZE` on `aarch64` macOS): performs zero heap allocations and
/// lazily zeroes only the symbol scratch prefix actually needed across blocks.
const STACK_FAST_BLOCK_SIZE: usize = 16_384;
const STACK_SYM_BYTES: usize = sym_arena_bytes(STACK_FAST_BLOCK_SIZE, true);
const STACK_BM_BYTES: usize = (MAX_STACK_DEPTH * (STACK_FAST_BLOCK_SIZE / 8)) + MAX_TREE_NODES;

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
    let mut tree = PivcoTree::placeholder();
    let mut sym_raw = [MaybeUninit::<u8>::uninit(); STACK_SYM_BYTES];
    let mut sym_buf = LazyZeroBuf::new(&mut sym_raw);
    let mut bm_buf = [MaybeUninit::<u8>::uninit(); STACK_BM_BYTES];
    let mut ops_raw = [MaybeUninit::<PlanOp>::uninit(); MAX_TREE_NODES];
    let mut ops_init = 0usize;
    let mut current = usize::MAX;
    let mut checked_lo = 0u64;
    for b in 0..view.num_blocks() {
        let start = b * view.block_size;
        let block_len = (view.len - start).min(view.block_size);
        let (wire, wire_tail) = view.block_wire_with_tail(b);
        if view.block_is_raw(b) {
            out[start..start + block_len].copy_from_slice(&wire[..block_len]);
        } else {
            let t = view.block_tree(b);
            if t != current {
                let (lo, hi) = view.tree_span(t, extra_spans);
                tree.parse_for_decode_into(&encoded[lo..hi])?;
                if t < 64 {
                    checked_lo |= 1u64 << t;
                }
                current = t;
            }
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

/// Pure-Rust `no_std` base-2 logarithm (`log2`) accurate to ~1e-12 for positive finite inputs.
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
                    + t2 * ((1.0 / 9.0) + t2 * ((1.0 / 11.0) + t2 * (1.0 / 13.0))))));
    let ln_m = 2.0 * t * poly;
    f64::from(exp) + ln_m * core::f64::consts::LOG2_E
}

/// Returns the decompressed length of a [`compress_bytes`] container.
///
/// The container's header, tree section and block offsets are validated first (without allocating),
/// so the returned length is at most [`MAX_BYTE_BLOCK_SIZE`] bytes per 4 bytes of `encoded`, and it
/// is safe to allocate an output buffer of that size for untrusted input.
pub fn decompressed_len(encoded: &[u8]) -> Result<usize> {
    Ok(ContainerView::parse(encoded, &mut DiscardSpans(0), &mut ())?.len)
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
    let extra_spans = extra_spans.as_slice();
    pivco_ensure!(
        out.len() >= view.len,
        "Output buffer length {} < decompressed length {}",
        out.len(),
        view.len
    );
    let out = &mut out[..view.len];
    if view.all_blocks_raw() {
        return decompress_raw_container(
            encoded,
            &view,
            extra_spans,
            &mut PivcoTree::placeholder(),
            out,
        );
    }
    if view.num_blocks() == 0 {
        let mut tree = PivcoTree::placeholder();
        let (lo, hi) = view.first_tree;
        tree.parse_for_decode_into(&encoded[lo..hi])?;
        for &(lo, hi) in extra_spans {
            tree.parse_for_decode_into(&encoded[lo..hi])?;
        }
        return Ok(0);
    }
    if view.block_size.min(view.len) <= STACK_FAST_BLOCK_SIZE {
        decompress_view_stack_16k(encoded, &view, extra_spans, out)?;
        return Ok(view.len);
    }
    let mut ws = DecodeWorkspace::empty();
    let mut tree = PivcoTree::placeholder();
    let mut current = usize::MAX;
    let mut checked_lo = 0u64;
    for b in 0..view.num_blocks() {
        let start = b * view.block_size;
        let block_len = (view.len - start).min(view.block_size);
        let (wire, wire_tail) = view.block_wire_with_tail(b);
        if view.block_is_raw(b) {
            out[start..start + block_len].copy_from_slice(&wire[..block_len]);
        } else {
            let t = view.block_tree(b);
            if t != current {
                let (lo, hi) = view.tree_span(t, extra_spans);
                tree.parse_for_decode_into(&encoded[lo..hi])?;
                if t < 64 {
                    checked_lo |= 1u64 << t;
                }
                current = t;
            }
            ws.decode_block_symbols_exact_with_tail(
                &tree,
                block_len,
                wire,
                wire_tail,
                &mut out[start..start + block_len],
            )?;
        }
    }
    validate_unvisited_trees(encoded, &view, extra_spans, checked_lo, &mut tree)?;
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
mod packed_bits_tests {
    use super::*;

    #[test]
    fn packed_append_matches_bits_with_every_word_alignment() -> Result<()> {
        let packed = [
            0xA5, 0x03, 0xFE, 0x17, 0x80, 0x55, 0xAC, 0x19, 0xFF, 0x00, 0x9E, 0xD4, 0x31, 0x62,
            0x07, 0xFA, 0xD3,
        ];
        for prefix in 0usize..64 {
            for n in 0usize..=130 {
                for invert in [false, true] {
                    let len = prefix + n + 5;
                    let mut expected = vec![0u8; len.div_ceil(8)];
                    for i in 0..len {
                        let bit = if i < prefix {
                            i % 3 == 0
                        } else if i < prefix + n {
                            let p = i - prefix;
                            ((packed[p / 8] >> (p % 8)) & 1 != 0) ^ invert
                        } else {
                            true
                        };
                        expected[i / 8] |= u8::from(bit) << (i % 8);
                    }
                    let mut actual = vec![0xD3; expected.len()];
                    let uninit = unsafe {
                        &mut *(core::ptr::from_mut(actual.as_mut_slice())
                            as *mut [MaybeUninit<u8>])
                    };
                    let mut bits = PackedBits::new(uninit);
                    for i in 0..prefix {
                        bits.push_bit(i % 3 == 0);
                    }
                    bits.push_packed_bits(&packed, n, invert);
                    bits.push_const(5, true);
                    bits.finish()?;
                    assert_eq!(actual, expected, "prefix={prefix} n={n} invert={invert}");
                }
            }
        }
        Ok(())
    }
    #[test]
    fn packed_unaligned_long_inputs_and_uninit_output_guards() -> Result<()> {
        let run = || -> Result<()> {
            for prefix in 0usize..64 {
                for n in [
                    0usize, 1, 7, 31, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513,
                    4097, 16319, 16320, 16321, 16383, 16384, 16385, 32767, 65535,
                ] {
                    for invert in [false, true] {
                        let offset = [1usize, 15, 63][prefix % 3];
                        let m = (n / 3).min(513);
                        let len = prefix + n + m + 7;
                        let bytes = len.div_ceil(8);
                        let mut src = vec![0xD7u8; offset + n.div_ceil(8)];
                        for (i, b) in src[offset..].iter_mut().enumerate() {
                            *b = (i.wrapping_mul(73) + i / 11 + prefix) as u8;
                        }
                        let bm = &src[offset..];
                        let mut expected = vec![0u8; bytes];
                        for i in 0..len {
                            let bit = if i < prefix {
                                i % 3 == 0
                            } else if i < prefix + n {
                                let at = i - prefix;
                                ((bm[at / 8] >> (at % 8)) & 1 != 0) ^ invert
                            } else if i < prefix + n + m {
                                let at = i - prefix - n;
                                ((bm[at / 8] >> (at % 8)) & 1 != 0) ^ !invert
                            } else {
                                true
                            };
                            expected[i / 8] |= u8::from(bit) << (i % 8);
                        }
                        let mut out = vec![MaybeUninit::<u8>::uninit(); offset + bytes + 17];
                        for b in &mut out[..offset] {
                            b.write(0xA7);
                        }
                        for b in &mut out[offset + bytes..] {
                            b.write(0xA7);
                        }
                        let mut bits = PackedBits::new(&mut out[offset..offset + bytes]);
                        for i in 0..prefix {
                            bits.push_bit(i % 3 == 0);
                        }
                        bits.push_packed_bits(bm, n, invert);
                        bits.push_packed_bits(bm, m, !invert);
                        bits.push_const(7, true);
                        bits.finish()?;
                        // SAFETY: finish checked the whole output and the guard bytes were initialized.
                        let actual: Vec<u8> =
                            out.iter().map(|b| unsafe { b.assume_init() }).collect();
                        assert_eq!(
                            &actual[offset..offset + bytes],
                            expected,
                            "prefix={prefix} n={n} invert={invert}"
                        );
                        assert!(
                            actual[..offset]
                                .iter()
                                .chain(&actual[offset + bytes..])
                                .all(|&b| b == 0xA7)
                        );
                    }
                }
            }
            Ok(())
        };
        run()?;
        #[cfg(all(target_arch = "x86_64", feature = "std"))]
        if crate::simd::test_only::has_avx512_base() {
            crate::simd::set_kernel_cap(crate::simd::KernelCap::V4);
            let result = run();
            crate::simd::set_kernel_cap(crate::simd::KernelCap::Native);
            result?;
            crate::simd::test_only::set_avx512_disabled(true);
            let result = run();
            crate::simd::test_only::set_avx512_disabled(false);
            result?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[cfg(target_arch = "x86_64")]
mod ordered_encoder_tests {
    use super::*;

    #[test]
    fn trusted_ordered_blocks_match_checked_encoder_and_reject_nonmembers() -> Result<()> {
        let mut cases = Vec::new();
        for n in [1usize, 127, 128, 129, 513, 8_191, 32_767, 32_768] {
            for alphabet in [4usize, 5, 8, 17, 65, 128, 255, 256] {
                for gapped in [false, true] {
                    let input: Vec<u8> = (0..n)
                        .map(|i| {
                            let rank = if i % 257 < 3 {
                                (i * 37 + i / 7) % alphabet
                            } else {
                                (i / 313) % alphabet
                            };
                            if !gapped || alphabet == 256 {
                                rank as u8
                            } else if alphabet <= 128 {
                                (rank * 2) as u8
                            } else if rank < 127 {
                                rank as u8
                            } else {
                                (rank + 1) as u8
                            }
                        })
                        .collect();
                    // Exact scaling selects the supported u64 constructor, keeping this
                    // encoder oracle independent of u32 DP scatter instrumentation.
                    let counts = crate::histogram(&input).map(|weight| weight << 32);
                    for flat in [false, true] {
                        let tree = PivcoTree::from_histogram(
                            &counts,
                            PivcoTreeMode::OrderPreserving,
                            flat,
                        );
                        cases.push((tree, input.clone()));
                    }
                }
            }
        }
        let run = || -> Result<()> {
            let mut raw_blocks = 0;
            let mut declined_blocks = 0;
            for (tree, input) in &cases {
                for pha in [false, true] {
                    let mut expected = alloc::vec![0xA7u8; 15];
                    ByteEncoder::new().encode_block(tree, input, pha, &mut expected)?;
                    let mut actual = alloc::vec![0xA7u8; 15];
                    let mut encoder = ByteEncoder::new();
                    assert!(encoder.try_encode_block_inner(tree, input, pha, true, &mut actual)?);
                    let pad = (4 - ((actual.len() - 15) & 3)) & 3;
                    actual.resize(actual.len() + pad, 0);
                    assert_eq!(actual, expected, "trusted n={} pha={pha}", input.len());
                    // Call the ordered helper on every cap, including native AVX-512, even
                    // though production dispatch keeps that machine's fast LUT mapper.
                    let mut direct = alloc::vec![0xA7u8; 15];
                    if encoder.try_encode_ordered(tree, input, pha, &mut direct)? {
                        assert_eq!(direct, expected, "ordered n={} pha={pha}", input.len());
                        raw_blocks += 1;
                    } else {
                        assert_eq!(direct, alloc::vec![0xA7u8; 15]);
                        declined_blocks += 1;
                    }
                    if let Some(missing) = (0u16..=255)
                        .map(|b| b as u8)
                        .find(|&b| tree.rank_of(b).is_none())
                    {
                        let mut invalid = input.clone();
                        let pos = invalid.len() / 2;
                        invalid[pos] = missing;
                        let mut output = alloc::vec![0xA7u8; 15];
                        assert!(
                            encoder
                                .encode_block(tree, &invalid, pha, &mut output)
                                .is_err()
                        );
                        assert_eq!(output, alloc::vec![0xA7u8; 15]);
                    }
                }
            }
            assert!(raw_blocks > 0 && declined_blocks > 0);
            let mut encoder = ByteEncoder::new();
            let tree = &cases[0].0;
            let mut out = alloc::vec![0xA7u8; 15];
            assert!(encoder.encode_block(tree, &[], false, &mut out).is_err());
            assert_eq!(out, alloc::vec![0xA7u8; 15]);
            let invalid = alloc::vec![0u8; MAX_BYTE_BLOCK_SIZE + 1];
            assert!(
                encoder
                    .encode_block(tree, &invalid, false, &mut out)
                    .is_err()
            );
            assert_eq!(out, alloc::vec![0xA7u8; 15]);
            Ok(())
        };
        run()?;
        #[cfg(feature = "std")]
        for cap in [crate::simd::KernelCap::V4, crate::simd::KernelCap::NoAvx512] {
            crate::simd::set_kernel_cap(cap);
            let result = run();
            crate::simd::set_kernel_cap(crate::simd::KernelCap::Native);
            result?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[cfg(target_arch = "x86_64")]
mod direct_spine_encoder_tests {
    use super::*;

    #[test]
    fn direct_three_symbol_bitmaps_match_checked_wire_and_bounds() -> Result<()> {
        if !crate::simd::encode_spine_available() {
            return Ok(());
        }
        let alphabet = [7u8, 79, 240];
        let mut cases = Vec::new();
        for dominant in 0..3 {
            let mut hist = [0u64; 256];
            for i in 0..3 {
                hist[usize::from(alphabet[(i + dominant) % 3])] = (1u64 << (6 * i)) << 32;
            }
            for mode in [PivcoTreeMode::Huffman, PivcoTreeMode::OrderPreserving] {
                cases.push(PivcoTree::from_histogram(&hist, mode, false));
            }
        }
        let run = || -> Result<()> {
            for tree in &cases {
                for n in [
                    1usize, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255,
                    256, 257, 511, 512, 513, 1023, 1024, 1025, 8191, 16384, 32767, 32768,
                ] {
                    for pattern in 0..6 {
                        for alignment in [0usize, 1, 15, 31] {
                            let mut backing = vec![0xA7u8; alignment + n];
                            for (i, b) in backing[alignment..].iter_mut().enumerate() {
                                let rank = match pattern {
                                    0..=2 => pattern,
                                    3 => i % 3,
                                    4 => {
                                        if i % 257 < 3 {
                                            i % 257
                                        } else {
                                            0
                                        }
                                    }
                                    _ => ((i * 37) ^ (i / 7)) % 3,
                                };
                                *b = alphabet[rank];
                            }
                            let input = &backing[alignment..];
                            for pha in [false, true] {
                                let mut expected = vec![0xA7u8; 15];
                                ByteEncoder::new().encode_block(tree, input, pha, &mut expected)?;
                                let mut actual = vec![0xA7u8; 15];
                                let mut enc = ByteEncoder::empty();
                                let plane_bytes = 2 * n.div_ceil(8);
                                enc.bm_scratch = vec![0xA7u8; plane_bytes + 31];
                                assert!(crate::codec::encode_block_symbols_spine(
                                    tree,
                                    input,
                                    pha,
                                    &mut enc.bm_scratch,
                                    &mut enc.rans_words,
                                    &mut enc.hdr_buf,
                                    &mut actual
                                )?);
                                assert_eq!(&enc.bm_scratch[plane_bytes..], &[0xA7u8; 31]);
                                let pad = (4 - ((actual.len() - 15) & 3)) & 3;
                                actual.resize(actual.len() + pad, 0);
                                assert_eq!(
                                    actual, expected,
                                    "n={n} pattern={pattern} alignment={alignment} pha={pha}"
                                );
                                assert!(enc.ranks_root.is_empty() && enc.part_arena.is_empty());
                                let mut trusted = vec![0xA7u8; 15];
                                assert!(enc.try_encode_block_inner(
                                    tree,
                                    input,
                                    pha,
                                    true,
                                    &mut trusted
                                )?);
                                let pad = (4 - ((trusted.len() - 15) & 3)) & 3;
                                trusted.resize(trusted.len() + pad, 0);
                                assert_eq!(trusted, expected);
                            }
                        }
                    }
                }
            }
            Ok(())
        };
        run()?;
        #[cfg(feature = "std")]
        {
            if crate::simd::test_only::has_avx512_base() {
                crate::simd::set_kernel_cap(crate::simd::KernelCap::V4);
                let result = run();
                crate::simd::set_kernel_cap(crate::simd::KernelCap::Native);
                result?;
            }
            crate::simd::test_only::set_avx512_disabled(true);
            let result = run();
            crate::simd::test_only::set_avx512_disabled(false);
            result?;
        }
        Ok(())
    }
}
