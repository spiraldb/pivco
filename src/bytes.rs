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

use alloc::vec;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

use num_traits::float::FloatCore;

use crate::codec::ByteBlock;
use crate::codec::DecodeWorkspace;
use crate::codec::MAX_BM_BYTES;
use crate::codec::MAX_STACK_DEPTH;
pub(crate) use crate::codec::PackedBits;
use crate::codec::RankPredicate;
use crate::codec::decode_symbol_at_block;
use crate::codec::encode_block_ranks;
use crate::codec::encode_block_symbols_spine;
use crate::codec::encode_two_leaf_block_trusted;
use crate::codec::estimate_subtree_bits;
use crate::error::Error;
use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::error::pivco_err;
use crate::format::FormatFeatures;
use crate::format::FormatVersion;
use crate::inspect::Field;
use crate::inspect::Trace;
use crate::joint::JointEffort;
use crate::simd::Level;
use crate::simd::PARTITION_SLACK;
use crate::simd::all_bytes_covered;
use crate::simd::all_bytes_eq;
use crate::simd::level;
use crate::simd::map_bytes_lut_bounded;
use crate::simd::map_bytes_lut_checked;
use crate::simd::map_bytes_lut_unchecked;
use crate::simd::patch_unseen_counts;
use crate::simd::try_encode_flat_root;
use crate::tree::ChildSpec;
use crate::tree::MAX_SYMBOLS;
use crate::tree::MAX_TREE_DEPTH;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;
use crate::tree::PivcoTreeMode;
use crate::tree::accumulate_histogram_at;
use crate::tree::apply_joint_code_lens;
use crate::tree::huffman_code_lens;
use crate::tree::sample_histogram_stratified;
use crate::tree::sample_histogram_unpatched;
use crate::wire::BLOCK_OFFSET_MASK;
use crate::wire::ContainerHeader;
use crate::wire::RAW_BLOCK_BIT;

/// Default per-block byte count, matching `PIVCO_BLOCK_SIZE` in `pivco-huffman`:
/// `16,384` on Apple Silicon (`macos` + `aarch64`) and `32,768` on other targets.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub const DEFAULT_BYTE_BLOCK_SIZE: usize = 16_384;

/// Default per-block byte count, matching `PIVCO_BLOCK_SIZE` in `pivco-huffman`:
/// `16,384` on Apple Silicon (`macos` + `aarch64`) and `32,768` on other targets.
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub const DEFAULT_BYTE_BLOCK_SIZE: usize = 32_768;

/// Default blocks per tree segment: `128 KiB` segments with the default block size (`8` with
/// `16 KiB` blocks, `4` with `32 KiB` blocks), matching `pivco-huffman`.
pub(crate) const DEFAULT_SEGMENT_BLOCKS: usize = (128 * 1024) / DEFAULT_BYTE_BLOCK_SIZE;

/// Maximum per-block byte count supported by the byte codec (`32,768`).
pub const MAX_BYTE_BLOCK_SIZE: usize = 32_768;

/// Configuration for the 256-symbol PIVCO-Huffman byte codec (`PH` / `PHA` / `OP-PH` / `OP-PHA`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ByteOptions {
    /// Tree construction strategy (`Huffman` or `OrderPreserving`).
    pub tree_mode: PivcoTreeMode,
    /// Enable adaptive skewed per-node bitmap compression (`PHA`: sparse indices + 32-lane static
    /// byte-rANS). Disable (`PH`) for maximum decode throughput.
    pub pha_enabled: bool,
    /// Enable equal-depth flat-subtree (`D in 2..=8`) packing.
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
    /// Use `256 × 16 B` stratified segment sampling with SIMD unseen-byte patching instead of
    /// exact full-input histograms (`+29–60%` faster encode for `~0.38%` average size overhead).
    pub sampled_histograms: bool,
    /// Newest wire format version the output may need. Encoding fails rather than write a
    /// value newer than this, which only a caller-supplied tree can require.
    pub version: FormatVersion,
}

impl Default for ByteOptions {
    fn default() -> Self {
        Self::pha()
    }
}

impl ByteOptions {
    fn fit_byte_tree(
        self,
        lvl: crate::simd::Level,
        counts: &[u64; MAX_SYMBOLS],
        max_depth: u8,
        block_size: usize,
    ) -> Result<PivcoTree> {
        // Keep the tree in its result slot. Moving it out and back copies
        // the inline node and rank tables on the fitting path.
        let mut fitted = PivcoTree::from_histogram_bounded(
            lvl,
            counts,
            self.tree_mode,
            self.allow_flat,
            max_depth,
            self.joint_effort,
            self.pha_enabled,
            block_size,
            MAX_SYMBOLS,
        );
        if let Ok(tree) = &mut fitted {
            tree.choose_layouts(counts, block_size);
        }
        fitted
    }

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
            joint_effort: JointEffort::Plain,
            sampled_histograms: false,
            version: FormatVersion::LATEST,
        }
    }

    /// Adaptive skewed-bitmap wavelet tree (`PHA` mode: breaks Huffman's `1.0` bit/symbol floor
    /// on skewed distributions while preserving fast SIMD decode).
    #[must_use]
    pub const fn pha() -> Self {
        Self::ph().with_pha(true)
    }

    /// Throughput-oriented Huffman trees with stratified sampling and raw bitmaps.
    /// Use `with_pha(true)` for adaptive bitmap coding. Uses the existing wire format;
    /// the tree-planning size budget does not guarantee a final container-size bound.
    #[must_use]
    pub const fn fast() -> Self {
        Self::ph()
            .with_joint_effort(JointEffort::Fast)
            .with_sampled_histograms(true)
    }

    /// Order-preserving alphabet tree + raw wavelet-tree bitmaps (`OP-PH` mode: enables direct
    /// `<` / `<=` / `>` / `>=` predicate pushdown on encoded byte blocks).
    #[must_use]
    pub const fn op_ph() -> Self {
        Self::ph().with_tree_mode(PivcoTreeMode::OrderPreserving)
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

    /// Enables or disables `256 × 16 B` stratified histogram sampling during tree planning.
    #[must_use]
    pub const fn with_sampled_histograms(mut self, sampled_histograms: bool) -> Self {
        self.sampled_histograms = sampled_histograms;
        self
    }

    /// Overrides `version`, the newest wire format version the output may need.
    ///
    /// Choose the version that the stream's readers support. Every stream this crate writes
    /// records its own version, the oldest that can read it, which may be older than this.
    #[must_use]
    pub const fn with_version(mut self, version: FormatVersion) -> Self {
        self.version = version;
        self
    }

    /// Fails if `plan` needs a newer format version than these options allow.
    fn ensure_writable(self, plan: TreePlanRef<'_>) -> Result<()> {
        self.version.ensure_supports(plan.version())
    }

    /// Joint length and shape fitting only applies to Huffman trees with flat nodes.
    fn effective_effort(self) -> JointEffort {
        if self.allow_flat && self.tree_mode == PivcoTreeMode::Huffman {
            self.joint_effort
        } else {
            JointEffort::Plain
        }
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
    config: Option<ByteOptions>,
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

impl CachedTreeEntry {
    fn new(
        tree: PivcoTree,
        counts: &[u64; MAX_SYMBOLS],
        ref_bpb_x256: u32,
        last_used: u64,
    ) -> Self {
        let lens = tree.code_lens();
        Self {
            tree,
            lens,
            counts: TreeCache::compress_counts_u32(counts),
            ref_bpb_x256,
            init_bpb_x256: ref_bpb_x256,
            last_used,
        }
    }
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
        let entry = CachedTreeEntry::new(tree, counts, ref_bpb_x256, self.tick);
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

    fn replace_entry(
        &mut self,
        idx: usize,
        tree: PivcoTree,
        counts: &[u64; MAX_SYMBOLS],
        ref_bpb_x256: u32,
    ) {
        self.tick = self.tick.wrapping_add(1);
        self.entries[idx] = CachedTreeEntry::new(tree, counts, ref_bpb_x256, self.tick);
    }

    #[inline]
    fn activate(&mut self, idx: usize) {
        self.tick = self.tick.wrapping_add(1);
        self.active = idx;
        self.entries[idx].last_used = self.tick;
    }

    #[inline]
    fn touch_and_nudge(&mut self, idx: usize, bpb: u32, capped: bool) {
        self.tick = self.tick.wrapping_add(1);
        self.active = idx;
        let entry = &mut self.entries[idx];
        entry.last_used = self.tick;
        let ewma = (3 * entry.ref_bpb_x256 + bpb) / 4;
        entry.ref_bpb_x256 = if capped {
            ewma.min(
                entry
                    .init_bpb_x256
                    .saturating_add(Self::DRIFT_MARGIN_X256 / 2),
            )
        } else {
            ewma
        };
    }

    fn covers(&self, lvl: Level, idx: usize, input: &[u8]) -> bool {
        let entry = &self.entries[idx];
        entry.tree.has_all_256 || all_bytes_covered(lvl, input, &entry.lens)
    }

    fn best_other_entry(
        &self,
        active_idx: usize,
        counts: &[u64; MAX_SYMBOLS],
        raw_bits: u64,
    ) -> Option<(usize, u64)> {
        let mut best: Option<(usize, u64)> = None;
        for (i, entry) in self.entries.iter().enumerate() {
            if i == active_idx {
                continue;
            }
            let cb = coded_bits(counts, &entry.lens);
            if cb != u64::MAX {
                let capped = cb.min(raw_bits);
                if best.is_none_or(|(_, b)| capped < b) {
                    best = Some((i, capped));
                }
            }
        }
        best
    }
}

/// Reusable single-threaded block encoder for 256-symbol byte streams (analogous to
/// `pivco_encoder_t` in `pivco-huffman`).
///
/// Pre-allocates scratch arenas once and reuses them across [`Self::encode_block`] calls without
/// per-block heap allocations.
pub struct ByteEncoder {
    ranks_root: Vec<u8>,
    /// One partition buffer per tree level, grown on demand during block encoding.
    part_arena: Vec<Vec<u8>>,
    bm_scratch: Vec<u8>,
    rans_words: Vec<u16>,
    offsets: Vec<u8>,
    headers: Vec<u8>,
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
            offsets: Vec::new(),
            headers: Vec::new(),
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
            // Grown per level on first use, avoiding zeroing a deep arena on one-shot
            // `compress_bytes` calls.
            part_arena: Vec::new(),
            bm_scratch: vec![0u8; cap.div_ceil(8)],
            rans_words: Vec::with_capacity(cap / 16),
            offsets: Vec::new(),
            headers: Vec::with_capacity(64),
            seg_hists: Vec::new(),
        }
    }

    /// Grows the scratch buffers for blocks of `block_len` bytes under a tree with
    /// `internal_levels` levels of internal nodes, each of which partitions into two strides.
    #[inline]
    fn ensure_capacity(&mut self, block_len: usize, internal_levels: usize) {
        let stride = block_len + PARTITION_SLACK;
        if self.ranks_root.len() < stride {
            self.ranks_root.resize(stride, 0);
        }
        let levels = internal_levels.min(MAX_STACK_DEPTH);
        if self.part_arena.len() < levels {
            self.part_arena.resize_with(levels, Vec::new);
        }
        let needed_bm = block_len.div_ceil(8);
        if self.bm_scratch.len() < needed_bm {
            self.bm_scratch.resize(needed_bm, 0);
        }
    }

    /// Build the directory, node headers and bodies independently. Each offset
    /// is relative to its own stream, even when appending to a container.
    #[expect(clippy::too_many_arguments)]
    fn encode_payload(
        &mut self,
        lvl: Level,
        input: &[u8],
        plan: TreePlanRef<'_>,
        block_size: usize,
        pha_enabled: bool,
        trusted_symbols: bool,
        force_raw: impl Fn(usize) -> bool,
        canary: Option<u32>,
        bodies: &mut Vec<u8>,
    ) -> Result<bool> {
        let directory_len = directory_size(input.len().div_ceil(block_size))?;
        self.headers.clear();
        self.offsets.clear();
        self.offsets
            .try_reserve(directory_len)
            .map_err(|_| pivco_err!("Pivco block directory too large"))?;
        self.offsets.resize(ENTRY_SIZE, 0);
        let base = bodies.len();
        for (i, chunk) in input.chunks(block_size).enumerate() {
            let tree = plan.tree_of(i);
            let header_start = self.headers.len();
            let body_start = bodies.len();
            let raw_len = chunk.len().next_multiple_of(4);
            let mut raw = force_raw(i) || matches!(tree.nodes[0], PivcoNode::Flat { depth: 8, .. });
            if !raw {
                self.encode_block_inner(lvl, tree, chunk, pha_enabled, trusted_symbols, bodies)?;
                let encoded = (self.headers.len() - header_start) + (bodies.len() - body_start);
                raw = encoded >= raw_len;
            }
            if raw {
                self.headers.truncate(header_start);
                bodies.truncate(body_start);
                bodies.extend_from_slice(chunk);
                bodies.resize(body_start + raw_len, 0);
            }
            let header_end = self.headers.len();
            let body_end = bodies.len() - base;
            pivco_ensure!(
                header_end + body_end <= BLOCK_OFFSET_MASK as usize,
                "Pivco byte payload exceeds 2 GiB offset limit"
            );
            if i == 0
                && input.len() > block_size
                && let Some(limit) = canary
                && TreeCache::bpb_x256(header_end + body_end, chunk.len()) > limit
            {
                return Ok(false);
            }
            let entry = body_end as u32 | if raw { RAW_BLOCK_BIT } else { 0 };
            self.offsets
                .extend_from_slice(&(header_end as u32).to_le_bytes());
            self.offsets.extend_from_slice(&entry.to_le_bytes());
        }
        Ok(true)
    }

    /// Compresses `input` into a [`compress_bytes`] container appended to `out`, reusing this
    /// encoder's scratch buffers.
    ///
    /// On error, `out` is truncated back to its original length.
    pub fn compress_into(
        &mut self,
        input: &[u8],
        opts: ByteOptions,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let lvl = level();
        let start = out.len();
        let result = self.write_container(lvl, input, opts, out);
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
        let lvl = level();
        let block_size = opts.resolved_block_size()?;
        let max_depth = opts.resolved_max_depth()?;
        let mut counts = [0u64; MAX_SYMBOLS];
        sample_histogram_stratified(lvl, input, &mut counts);
        if cover_all_256 {
            for c in &mut counts {
                *c = (*c).max(1);
            }
        }
        opts.fit_byte_tree(lvl, &counts, max_depth, block_size)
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
        self.write_container_with_tree(level(), input, tree, opts, out)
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
        let lvl = level();
        match self.write_container_with_tree(lvl, input, tree, opts, out) {
            Ok(()) => return Ok(true),
            Err(e) => {
                if tree.has_all_256 || all_bytes_covered(lvl, input, &tree.code_lens()) {
                    return Err(e);
                }
            }
        }
        let start = out.len();
        if let Err(e) = self.write_container(lvl, input, opts, out) {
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
        let lvl = level();
        match self.write_container_with_tree(lvl, input, tree, opts, out) {
            Ok(()) => Ok(true),
            Err(e) => {
                let prev_lens = tree.code_lens();
                if tree.has_all_256 || all_bytes_covered(lvl, input, &prev_lens) {
                    return Err(e);
                }
                let block_size = opts.resolved_block_size()?;
                let max_depth = opts.resolved_max_depth()?;
                let mut counts = [0u64; MAX_SYMBOLS];
                sample_histogram_stratified(lvl, input, &mut counts);
                // Keep all previously-seen symbols from `tree` present so future chunks stay covered.
                for (sym, &l) in prev_lens.iter().enumerate() {
                    if l != 0 && counts[sym] == 0 {
                        counts[sym] = 1;
                    }
                }
                let expanded = opts.fit_byte_tree(lvl, &counts, max_depth, block_size)?;
                self.write_container_with_tree(lvl, input, &expanded, opts, out)?;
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
    /// The cache fits one sampled tree at a time, ignoring `segment_blocks` and
    /// `sampled_histograms`. A change in effective fitting options clears all entries.
    ///
    /// Returns `Ok(false)` when a tree was built or expanded, and `Ok(true)` otherwise.
    /// Empty input leaves the cache untouched and returns `Ok(true)`.
    pub fn compress_with_tree_cache_into(
        &mut self,
        input: &[u8],
        cache: &mut TreeCache,
        opts: ByteOptions,
        out: &mut Vec<u8>,
    ) -> Result<bool> {
        let lvl = level();
        let start = out.len();
        if input.is_empty() {
            out.extend_from_slice(
                &EncodedBytes::encode_in_at(lvl, input, opts, ByteParts::default())?.to_bytes()?,
            );
            return Ok(true);
        }

        let block_size = opts.resolved_block_size()?;
        let max_depth = opts.resolved_max_depth()?;
        // This path fits a single sampled tree. Only the resolved fitting
        // options affect whether the cached tree can be reused.
        let cfg = ByteOptions {
            block_size,
            max_depth,
            joint_effort: opts.effective_effort(),
            segment_blocks: 0,
            sampled_histograms: true,
            ..opts
        };
        if cache.config != Some(cfg) {
            cache.clear();
            cache.config = Some(cfg);
        }
        let build =
            |counts: &[u64; MAX_SYMBOLS]| cfg.fit_byte_tree(lvl, counts, max_depth, block_size);

        // Cold start: fit initial tree and record its baseline bits/byte.
        if cache.entries.is_empty() {
            let mut counts = [0u64; MAX_SYMBOLS];
            sample_histogram_stratified(lvl, input, &mut counts);
            let tree = build(&counts)?;
            self.encode_and_insert_tree(lvl, input, tree, &counts, cache, opts, start, out)?;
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
            lvl,
            input,
            &cache.entries[active_idx].tree,
            opts,
            Some(canary_max_bpb),
            out,
        );

        let est_fresh_bits = |counts: &[u64; MAX_SYMBOLS], raw_bits: u64| -> u64 {
            if cfg.joint_effort.is_shallow_flat() {
                let cand_lens = huffman_code_lens(
                    lvl,
                    counts,
                    max_depth,
                    cfg.joint_effort,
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
                    cache.touch_and_nudge(active_idx, bpb, true);
                    return Ok(true);
                }

                // Drift detected: moderate drift (`<= SEVERE_DRIFT_X256`) updates the cache
                // lazily for the NEXT chunk without double-encoding `input`; severe drift eagerly
                // re-encodes `input` so hard regime boundaries stay tight.
                let eager_reencode = bpb > severe_max_bpb;
                let mut counts = [0u64; MAX_SYMBOLS];
                let sampled = sample_histogram_unpatched(lvl, input, &mut counts);
                let exact = sampled == input.len();
                let seg_sum: u64 = counts.iter().sum();
                let raw_bits = 8 * seg_sum;
                let active_bits =
                    coded_bits(&counts, &cache.entries[active_idx].lens).min(raw_bits);
                let min_gain_bits =
                    (seg_sum.saturating_mul(u64::from(TreeCache::MIN_GAIN_X256))) >> 8;

                // 1. Check other cached trees in the LRU before building anything new.
                if let Some((best_i, best_bits)) =
                    cache.best_other_entry(active_idx, &counts, raw_bits)
                    && best_bits.saturating_add(min_gain_bits) < active_bits
                {
                    if !eager_reencode {
                        cache.activate(best_i);
                        return Ok(true);
                    }
                    if exact || cache.covers(lvl, best_i, input) {
                        self.switch_and_encode_cached(lvl, input, cache, best_i, opts, start, out)?;
                        return Ok(true);
                    }
                }

                // 2. Check whether a fresh tree beats `active_bits` by `min_gain_bits`.
                let mm_bias = miller_madow_bias_bits(&counts, seg_sum, sampled, exact);
                let est_new = est_fresh_bits(&counts, raw_bits);
                if active_bits > est_new.saturating_add(min_gain_bits + mm_bias) {
                    if !exact {
                        patch_unseen_counts(lvl, input, &mut counts);
                    }
                    let new_tree = build(&counts)?;
                    let new_lens = new_tree.code_lens();
                    let new_bits = coded_bits(&counts, &new_lens).min(raw_bits);
                    if new_bits.saturating_add(min_gain_bits) < active_bits {
                        if eager_reencode {
                            self.encode_and_insert_tree(
                                lvl, input, new_tree, &counts, cache, opts, start, out,
                            )?;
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
                cache.touch_and_nudge(active_idx, bpb, false);
                Ok(true)
            }
            Ok(false) => {
                // Block-0 canary aborted early on severe drift: sample & pick best cached or fresh
                // tree before encoding blocks `1..N-1`.
                out.truncate(start);
                let mut counts = [0u64; MAX_SYMBOLS];
                let sampled = sample_histogram_unpatched(lvl, input, &mut counts);
                let exact = sampled == input.len();
                let seg_sum: u64 = counts.iter().sum();
                let raw_bits = 8 * seg_sum;
                let active_bits =
                    coded_bits(&counts, &cache.entries[active_idx].lens).min(raw_bits);
                let min_gain_bits =
                    (seg_sum.saturating_mul(u64::from(TreeCache::MIN_GAIN_X256))) >> 8;

                // 1. Check other cached trees first.
                if let Some((best_i, best_bits)) =
                    cache.best_other_entry(active_idx, &counts, raw_bits)
                    && best_bits.saturating_add(min_gain_bits) < active_bits
                    && (exact || cache.covers(lvl, best_i, input))
                {
                    self.switch_and_encode_cached(lvl, input, cache, best_i, opts, start, out)?;
                    return Ok(true);
                }

                // 2. Check fresh tree.
                let mm_bias = miller_madow_bias_bits(&counts, seg_sum, sampled, exact);
                let est_new = est_fresh_bits(&counts, raw_bits);
                if active_bits > est_new.saturating_add(min_gain_bits + mm_bias) {
                    if !exact {
                        patch_unseen_counts(lvl, input, &mut counts);
                    }
                    let new_tree = build(&counts)?;
                    self.encode_and_insert_tree(
                        lvl, input, new_tree, &counts, cache, opts, start, out,
                    )?;
                    return Ok(false);
                }

                // Canary fired on a noisy/incompressible chunk: finish with active tree (or raw
                // fallback inside `write_container_with_tree`) and nudge baseline.
                if self
                    .write_container_with_tree(
                        lvl,
                        input,
                        &cache.entries[active_idx].tree,
                        opts,
                        out,
                    )
                    .is_ok()
                {
                    let bpb = TreeCache::bpb_x256(out.len() - start, input.len());
                    cache.touch_and_nudge(active_idx, bpb, false);
                    return Ok(true);
                }
                // Rare: block 1+ had an unseen byte after canary abort; fall through to rebuild.
                if !exact {
                    patch_unseen_counts(lvl, input, &mut counts);
                }
                let new_tree = build(&counts)?;
                self.encode_and_insert_tree(
                    lvl, input, new_tree, &counts, cache, opts, start, out,
                )?;
                Ok(false)
            }
            Err(e) => {
                // Roll back partial output; propagate non-coverage errors (e.g. 2 GiB payload limit).
                out.truncate(start);
                if cache.covers(lvl, active_idx, input) {
                    return Err(e);
                }
                let mut counts = [0u64; MAX_SYMBOLS];
                sample_histogram_stratified(lvl, input, &mut counts);
                let seg_sum: u64 = counts.iter().sum();
                let raw_bits = 8 * seg_sum;
                let min_gain_bits =
                    (seg_sum.saturating_mul(u64::from(TreeCache::MIN_GAIN_X256))) >> 8;
                let est_new = est_fresh_bits(&counts, raw_bits);

                // 1. Check if another cached tree already covers `input` well.
                if let Some((best_i, best_bits)) =
                    cache.best_other_entry(active_idx, &counts, raw_bits)
                    && best_bits <= est_new.saturating_add(min_gain_bits * 2)
                {
                    self.switch_and_encode_cached(lvl, input, cache, best_i, opts, start, out)?;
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
                    self.write_container_with_tree(lvl, input, &expanded, opts, out)?;
                    let new_bpb = TreeCache::bpb_x256(out.len() - start, input.len());
                    cache.replace_entry(active_idx, expanded, &merged, new_bpb);
                } else {
                    let new_tree = build(&counts)?;
                    self.encode_and_insert_tree(
                        lvl, input, new_tree, &counts, cache, opts, start, out,
                    )?;
                }
                Ok(false)
            }
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn switch_and_encode_cached(
        &mut self,
        lvl: Level,
        input: &[u8],
        cache: &mut TreeCache,
        entry_idx: usize,
        opts: ByteOptions,
        start: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        out.truncate(start);
        self.write_container_with_tree(lvl, input, &cache.entries[entry_idx].tree, opts, out)?;
        let new_bpb = TreeCache::bpb_x256(out.len() - start, input.len());
        cache.touch_and_nudge(entry_idx, new_bpb, false);
        Ok(())
    }

    #[expect(clippy::too_many_arguments)]
    fn encode_and_insert_tree(
        &mut self,
        lvl: Level,
        input: &[u8],
        tree: PivcoTree,
        counts: &[u64; MAX_SYMBOLS],
        cache: &mut TreeCache,
        opts: ByteOptions,
        start: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        out.truncate(start);
        self.write_container_with_tree(lvl, input, &tree, opts, out)?;
        let bpb = TreeCache::bpb_x256(out.len() - start, input.len());
        cache.insert_or_evict(tree, counts, bpb);
        Ok(())
    }

    fn write_container_with_tree(
        &mut self,
        lvl: Level,
        input: &[u8],
        tree: &PivcoTree,
        opts: ByteOptions,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let start = out.len();
        if let Err(e) = self.write_container_with_tree_inner(lvl, input, tree, opts, None, out) {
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
        lvl: Level,
        input: &[u8],
        tree: &PivcoTree,
        opts: ByteOptions,
        canary_max_bpb_x256: Option<u32>,
        out: &mut Vec<u8>,
    ) -> Result<bool> {
        let block_size = opts.resolved_block_size()?;
        let _ = opts.resolved_max_depth()?;
        if input.is_empty() {
            out.extend_from_slice(
                &EncodedBytes::encode_with_tree_at(lvl, input, tree.clone(), opts)?.to_bytes()?,
            );
            return Ok(true);
        }
        let plan = TreePlanRef {
            trees: core::slice::from_ref(tree),
            block_trees: &[],
        };
        opts.ensure_writable(plan)?;
        self.write_container_framed(
            lvl,
            input,
            plan,
            block_size,
            opts.pha_enabled,
            tree.has_all_256,
            |_| false,
            canary_max_bpb_x256,
            out,
        )
    }

    fn write_container(
        &mut self,
        lvl: Level,
        input: &[u8],
        opts: ByteOptions,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let block_size = opts.resolved_block_size()?;
        let max_depth = opts.resolved_max_depth()?;
        if input.is_empty() {
            out.extend_from_slice(
                &EncodedBytes::encode_in_at(lvl, input, opts, ByteParts::default())?.to_bytes()?,
            );
            return Ok(());
        }
        let plan = plan_trees(lvl, input, opts, block_size, max_depth, &mut self.seg_hists)?;
        opts.ensure_writable(plan.as_ref())?;
        self.write_container_framed(
            lvl,
            input,
            plan.as_ref(),
            block_size,
            opts.pha_enabled,
            true,
            |b| plan.block_force_raw(b),
            None,
            out,
        )?;
        Ok(())
    }

    /// Writes a non-empty container into `out` (reserving header, writing `plan`'s first tree and
    /// optional segment section, 4-byte aligning `block_offsets`, and encoding every block).
    ///
    /// When `canary_max_bpb_x256` is `Some(max_bpb)` on a multi-block input, returns `Ok(false)`
    /// after block 0 if its compressed bits-per-byte exceeds `max_bpb`. On error, `out` is
    /// truncated back to its original length.
    #[expect(clippy::too_many_arguments)]
    fn write_container_framed(
        &mut self,
        lvl: Level,
        input: &[u8],
        plan: TreePlanRef<'_>,
        block_size: usize,
        pha_enabled: bool,
        trusted_symbols: bool,
        force_raw_of: impl Fn(usize) -> bool,
        canary_max_bpb_x256: Option<u32>,
        out: &mut Vec<u8>,
    ) -> Result<bool> {
        let len = input.len();
        let num_blocks = len.div_ceil(block_size);
        let directory_len = directory_size(num_blocks)?;
        let block_size_u16 = u16::try_from(block_size)
            .map_err(|_| pivco_err!("Pivco block_size exceeds u16::MAX"))?;
        out.try_reserve(
            ContainerHeader::BYTES
                + 512 * plan.trees.len()
                + plan.block_trees.len()
                + directory_len
                + payload_capacity(len, block_size),
        )
        .map_err(|_| pivco_err!("Pivco container too large"))?;
        let header_start = out.len();
        let res = (|| -> Result<bool> {
            out.resize(header_start + ContainerHeader::BYTES, 0);
            let tree_start = out.len();
            plan.trees[0].write_to(out);
            let tree_len = u16::try_from(out.len() - tree_start)
                .map_err(|_| pivco_err!("PivcoTree metadata exceeds u16::MAX"))?;
            plan.write_section_to(out)?;
            let header = ContainerHeader {
                version: plan.version(),
                features: plan.features(),
                block_size: block_size_u16,
                len: len as u64,
                tree_len,
            };
            out[header_start..header_start + ContainerHeader::BYTES]
                .copy_from_slice(&header.to_bytes()?);

            // Align `block_offsets` (and `payload`) to 4 bytes relative to `header_start`.
            let unpadded_len = out.len() - header_start;
            out.resize(header_start + unpadded_len.next_multiple_of(4), 0);

            // Leave room to backfill the directory without moving the payload.
            let directory_start = out.len();
            let body_start = directory_start + directory_len;
            out.resize(body_start, 0);
            if !self.encode_payload(
                lvl,
                input,
                plan,
                block_size,
                pha_enabled,
                trusted_symbols,
                force_raw_of,
                canary_max_bpb_x256,
                out,
            )? {
                return Ok(false);
            }
            out[directory_start..body_start].copy_from_slice(&self.offsets);
            out.extend_from_slice(&self.headers);
            Ok(true)
        })();
        if !matches!(res, Ok(true)) {
            out.truncate(header_start);
        }
        res
    }

    /// Encodes a single block of `symbols` (`1..=MAX_BYTE_BLOCK_SIZE`) under `tree`, appending
    /// node metadata to `headers` and a separately padded byte stream to `body`. Pass the
    /// appended spans to [`ByteDecoder::decode_block`] as a [`ByteBlock`].
    ///
    /// Returns an error if `symbols` is empty, exceeds [`MAX_BYTE_BLOCK_SIZE`], or contains a byte
    /// that is not present in `tree`.
    pub fn encode_block(
        &mut self,
        tree: &PivcoTree,
        symbols: &[u8],
        pha_enabled: bool,
        headers: &mut Vec<u8>,
        body: &mut Vec<u8>,
    ) -> Result<()> {
        let lvl = level();
        let start = body.len();
        self.headers.clear();
        if let Err(error) = self.encode_block_inner(lvl, tree, symbols, pha_enabled, false, body) {
            body.truncate(start);
            return Err(error);
        }
        headers.extend_from_slice(&self.headers);
        Ok(())
    }

    fn encode_block_inner(
        &mut self,
        lvl: Level,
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
            let start = out.len();
            out.extend_from_slice(symbols);
            out.resize(start + n.next_multiple_of(4), 0);
            return Ok(());
        }
        match tree.nodes[0] {
            PivcoNode::Flat {
                depth: 8,
                base_rank: 0,
                ..
            } => {
                let start = out.len();
                out.resize(start + n.next_multiple_of(4), 0);
                map_bytes_lut_unchecked(
                    lvl,
                    symbols,
                    &tree.sym_to_rank,
                    &mut out[start..start + n],
                );
                return Ok(());
            }
            PivcoNode::Flat {
                depth: d @ 2..=7,
                base_rank: 0,
                vertical: false,
            } => {
                let start = out.len();
                if let Some(missing) = try_encode_flat_root(
                    lvl,
                    d,
                    symbols,
                    &tree.sym_to_rank,
                    trusted_symbols || tree.has_all_256,
                    out,
                ) {
                    if missing {
                        out.truncate(start);
                        return Err(missing_symbol_error(tree, symbols));
                    }
                    let nbytes = out.len() - start;
                    out.resize(start + nbytes.next_multiple_of(4), 0);
                    return Ok(());
                }
            }
            PivcoNode::SingleLeaf { sym } => {
                if !trusted_symbols && !all_bytes_eq(lvl, symbols, sym) {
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
                if pha_enabled && self.bm_scratch.len() < needed_bm {
                    self.bm_scratch.resize(needed_bm, 0);
                }
                return encode_two_leaf_block_trusted(
                    lvl,
                    symbols,
                    right_sym,
                    pha_enabled,
                    &mut self.bm_scratch,
                    &mut self.rans_words,
                    &mut self.headers,
                    out,
                );
            }
            PivcoNode::Flat { .. } | PivcoNode::Internal { .. } => {}
        }

        if trusted_symbols
            && tree.rank_to_sym.len() == 3
            && encode_block_symbols_spine(
                lvl,
                tree,
                symbols,
                pha_enabled,
                &mut self.bm_scratch,
                &mut self.rans_words,
                &mut self.headers,
                out,
            )?
        {
            return Ok(());
        }

        self.ensure_capacity(n, usize::from(tree.max_internal_depth));

        let fused = (trusted_symbols || tree.has_all_256)
            && n >= 128
            && matches!(tree.nodes[0], PivcoNode::Internal { .. })
            && crate::simd::mapped_partition_available(lvl);
        if !fused {
            if trusted_symbols || tree.has_all_256 {
                map_bytes_lut_bounded(
                    lvl,
                    symbols,
                    &tree.sym_to_rank,
                    tree.max_sym,
                    &mut self.ranks_root[..n],
                );
            } else if map_bytes_lut_checked(
                lvl,
                symbols,
                &tree.sym_to_rank,
                tree.max_sym,
                &mut self.ranks_root[..n],
            ) {
                return Err(missing_symbol_error(tree, symbols));
            }
        }

        encode_block_ranks(
            lvl,
            tree,
            if fused {
                symbols
            } else {
                &self.ranks_root[..n]
            },
            fused.then_some((&tree.sym_to_rank, tree.max_sym)),
            pha_enabled,
            &mut self.bm_scratch,
            &mut self.part_arena,
            &mut self.rans_words,
            &mut self.headers,
            out,
        )
    }
}

/// The error for the first byte of `symbols` that `tree` does not code.
fn missing_symbol_error(tree: &PivcoTree, symbols: &[u8]) -> Error {
    let sym = symbols
        .iter()
        .copied()
        .find(|&b| tree.sym_to_rank[usize::from(b)] == 0xFF)
        .unwrap_or_default();
    pivco_err!("Byte {sym:#04x} is not present in PivcoTree")
}

/// Reusable single-threaded bottom-up block decoder for 256-symbol byte streams (analogous to
/// `pivco_decoder_t` in `pivco-huffman`).
pub struct ByteDecoder {
    ws: DecodeWorkspace,
    /// Tree re-parsed in place by [`Self::decompress_into`].
    tree: PivcoTree,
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
        }
    }

    /// Creates a new [`ByteDecoder`] pre-sized for `tree` and `max_block_len`.
    #[must_use]
    pub fn for_tree(tree: &PivcoTree, max_block_len: usize) -> Self {
        Self {
            ws: DecodeWorkspace::for_tree(tree, max_block_len),
            tree: PivcoTree::single_symbol(0),
        }
    }

    /// Reserve one allocation for the largest block, up to 68,096 bytes
    /// regardless of how many trees the container uses.
    /// Successful [`Self::decompress_into`] calls with this container need no
    /// further allocations, including the first call. This checks the framing,
    /// leaving the trees and block payloads to be validated during decode.
    pub fn for_container(encoded: &[u8]) -> Result<Self> {
        let view = ContainerView::parse(encoded, &mut ())?;
        Ok(Self {
            ws: DecodeWorkspace::with_bytes(view.workspace_bytes()),
            tree: PivcoTree::single_symbol(0),
        })
    }

    /// Decompresses a [`compress_bytes`] container straight into `out`, returning the number of
    /// bytes written.
    ///
    /// Unlike [`decompress_bytes`], this neither copies the payload nor allocates once the
    /// decoder has warmed up, and each block's last merge writes directly into `out`. `out` must
    /// be at least [`decompressed_len`] bytes long.
    pub fn decompress_into(&mut self, encoded: &[u8], out: &mut [u8]) -> Result<usize> {
        let lvl = level();
        let view = ContainerView::parse(encoded, &mut ())?;
        self.decompress_view(lvl, &view, out)
    }

    fn decompress_view(
        &mut self,
        lvl: Level,
        view: &ContainerView<'_>,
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
            return decompress_raw_container(view, out);
        }
        let mut checked_lo = 0u64;
        if view.num_trees > 1 {
            view.index_extra_trees(&mut self.ws)?;
        }
        let mut current = usize::MAX;
        for b in 0..view.num_blocks() {
            if view.block_is_raw(b) {
                let start = b * view.block_size;
                let block_len = (view.len - start).min(view.block_size);
                out[start..start + block_len].copy_from_slice(&view.block(b).body[..block_len]);
            } else {
                let t = view.block_tree(b);
                if t != current {
                    self.tree
                        .parse_for_decode_into(view.tree_bytes(t, &self.ws))?;
                    if t < 64 {
                        checked_lo |= 1u64 << t;
                    }
                    current = t;
                }
                decode_block_at(
                    lvl,
                    &mut self.ws,
                    &self.tree,
                    b,
                    view.block_size,
                    view.len,
                    view.block(b),
                    out,
                )?;
            }
        }
        for t in 0..view.num_trees.min(64) {
            if (checked_lo >> t) & 1 == 0 {
                crate::tree::validate_tree_bytes(view.tree_bytes(t, &self.ws))?;
            }
        }
        Ok(view.len)
    }

    /// Decodes a single encoded block of `block_len` bytes directly into `out[..block_len]`
    /// without copying the decoded block through an intermediate buffer.
    pub fn decode_block(
        &mut self,
        tree: &PivcoTree,
        block: ByteBlock<'_>,
        block_len: usize,
        out: &mut [u8],
    ) -> Result<()> {
        self.decode_block_lvl(level(), tree, block, block_len, out)
    }

    fn decode_block_lvl(
        &mut self,
        lvl: Level,
        tree: &PivcoTree,
        block: ByteBlock<'_>,
        block_len: usize,
        out: &mut [u8],
    ) -> Result<()> {
        pivco_ensure_eq!(
            out.len(),
            block_len,
            "Output buffer length {} != block_len {block_len}",
            out.len()
        );
        pivco_ensure!(
            (1..=MAX_BYTE_BLOCK_SIZE).contains(&block_len),
            "Pivco byte block length {block_len} must be in 1..={MAX_BYTE_BLOCK_SIZE}"
        );
        self.ws
            .decode_block_symbols_into(lvl, tree, block_len, block, out)
    }

    /// Decodes a single encoded block of `block_len` bytes and returns a borrowed slice into the
    /// decoder's internal ping-pong workspace.
    pub fn decode_block_slice(
        &mut self,
        tree: &PivcoTree,
        block: ByteBlock<'_>,
        block_len: usize,
    ) -> Result<&[u8]> {
        self.decode_block_slice_lvl(level(), tree, block, block_len)
    }

    fn decode_block_slice_lvl(
        &mut self,
        lvl: Level,
        tree: &PivcoTree,
        block: ByteBlock<'_>,
        block_len: usize,
    ) -> Result<&[u8]> {
        pivco_ensure!(
            (1..=MAX_BYTE_BLOCK_SIZE).contains(&block_len),
            "Pivco byte block length {block_len} must be in 1..={MAX_BYTE_BLOCK_SIZE}"
        );
        self.ws.decode_block_symbols(lvl, tree, block_len, block)
    }
}

/// Decodes a single byte at `pos` inside an encoded wavelet-tree block via `O(depth)` top-down
/// traversal without decoding the full block or allocating on the heap.
pub fn decode_symbol_at(
    tree: &PivcoTree,
    block: ByteBlock<'_>,
    block_len: usize,
    pos: usize,
) -> Result<u8> {
    let lvl = level();
    pivco_ensure!(
        (1..=MAX_BYTE_BLOCK_SIZE).contains(&block_len),
        "Pivco byte block length {block_len} must be in 1..={MAX_BYTE_BLOCK_SIZE}"
    );
    let mut bm_scratch = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
    decode_symbol_at_block(lvl, tree, block, block_len, pos, &mut bm_scratch)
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

/// Two little-endian u32 offsets, each relative to its own buffer.
const ENTRY_SIZE: usize = 8;

fn directory_size(blocks: usize) -> Result<usize> {
    blocks
        .checked_add(1)
        .and_then(|n| n.checked_mul(ENTRY_SIZE))
        .ok_or_else(|| pivco_err!("Pivco block directory length overflow"))
}

fn directory_entries(offsets: &[u8]) -> impl ExactSizeIterator<Item = (u32, u32)> + Clone + '_ {
    offsets
        .as_chunks::<ENTRY_SIZE>()
        .0
        .iter()
        .map(|entry| (le_u32_at(entry, 0), le_u32_at(entry, 1)))
}

#[inline]
fn body_entry(offsets: &[u8], i: usize) -> u32 {
    le_u32_at(offsets, 2 * i + 1)
}

#[inline]
fn block_at<'a>(offsets: &[u8], headers: &'a [u8], bodies: &'a [u8], i: usize) -> ByteBlock<'a> {
    let pair = &offsets[i * ENTRY_SIZE..(i + 2) * ENTRY_SIZE];
    let h0 = le_u32_at(pair, 0) as usize;
    let h1 = le_u32_at(pair, 2) as usize;
    let b0 = (le_u32_at(pair, 1) & BLOCK_OFFSET_MASK) as usize;
    let b1 = (le_u32_at(pair, 3) & BLOCK_OFFSET_MASK) as usize;
    ByteBlock {
        headers: &headers[h0..h1],
        body: &bodies[b0..b1],
    }
}

/// Independently owned buffers for a byte stream. A host can move these
/// allocations into its own storage with [`EncodedBytes::into_parts`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ByteParts {
    /// Decoded byte length.
    pub len: usize,
    /// Maximum decoded bytes per block.
    pub block_size: usize,
    /// Compiled trees, shared by all blocks that use them.
    pub trees: Vec<PivcoTree>,
    /// Little-endian u16 tree indices, empty for a single tree.
    pub block_trees: Vec<u8>,
    /// Little-endian pairs of offsets into `headers` and `bodies`.
    pub offsets: Vec<u8>,
    /// Unpadded node metadata in block order.
    pub headers: Vec<u8>,
    /// Block bodies in block order, each padded to a multiple of four bytes.
    pub bodies: Vec<u8>,
}

impl ByteParts {
    /// Checks the directory and borrows all buffers without copying them.
    /// Keep the returned view for repeated reads.
    pub fn try_view(&self) -> Result<BytesView<'_>> {
        BytesView::try_new(
            self.len,
            self.block_size,
            &self.trees,
            &self.block_trees,
            &self.offsets,
            &self.headers,
            &self.bodies,
        )
    }
}

/// Owned, validated byte stream. [`Self::as_view`] borrows its buffers in
/// constant time. [`BytesView`] implements all read operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedBytes {
    parts: ByteParts,
}

impl EncodedBytes {
    /// Encodes `input` into a multi-block [`EncodedBytes`] using a tree fitted to `input`'s byte
    /// histogram.
    pub fn encode(input: &[u8], opts: ByteOptions) -> Result<Self> {
        Self::encode_in(input, opts, ByteParts::default())
    }

    /// Encodes into the supplied directory, header and body allocations. The
    /// vectors may grow. Tree information is replaced for the new input.
    ///
    /// ```
    /// use pivco::{ByteOptions, EncodedBytes};
    /// let opts = ByteOptions::ph();
    /// let first = EncodedBytes::encode(b"first", opts)?;
    /// let next = EncodedBytes::encode_in(b"second", opts, first.into_parts())?;
    /// let view = next.as_view();
    /// assert_eq!(view.get(1)?, b'e');
    /// assert_eq!(view.decode()?, b"second");
    /// # Ok::<(), pivco::Error>(())
    /// ```
    pub fn encode_in(input: &[u8], opts: ByteOptions, parts: ByteParts) -> Result<Self> {
        Self::encode_in_at(level(), input, opts, parts)
    }

    fn encode_in_at(lvl: Level, input: &[u8], opts: ByteOptions, parts: ByteParts) -> Result<Self> {
        let block_size = opts.resolved_block_size()?;
        let max_depth = opts.resolved_max_depth()?;
        let plan = plan_trees(lvl, input, opts, block_size, max_depth, &mut Vec::new())?;
        Self::encode_with_plan(lvl, input, plan, opts, true, parts)
    }

    /// Encodes `input` using a caller-supplied [`PivcoTree`] (for example, built from a sample
    /// histogram or [`PivcoTree::from_code_lens`]).
    pub fn encode_with_tree(input: &[u8], tree: PivcoTree, opts: ByteOptions) -> Result<Self> {
        Self::encode_with_tree_at(level(), input, tree, opts)
    }

    fn encode_with_tree_at(
        lvl: Level,
        input: &[u8],
        tree: PivcoTree,
        opts: ByteOptions,
    ) -> Result<Self> {
        Self::encode_with_plan(
            lvl,
            input,
            TreePlan::unsegmented(vec![tree]),
            opts,
            false,
            ByteParts::default(),
        )
    }

    fn encode_with_plan(
        lvl: Level,
        input: &[u8],
        plan: TreePlan,
        opts: ByteOptions,
        trusted_symbols: bool,
        parts: ByteParts,
    ) -> Result<Self> {
        let block_size = opts.resolved_block_size()?;
        let _ = opts.resolved_max_depth()?;
        opts.ensure_writable(plan.as_ref())?;
        let len = input.len();
        let mut bodies = parts.bodies;
        bodies.clear();
        let mut encoder = ByteEncoder {
            offsets: parts.offsets,
            headers: parts.headers,
            ..ByteEncoder::empty()
        };
        if len == 0 {
            encoder.headers.clear();
            encoder.offsets.clear();
        } else {
            bodies.reserve(payload_capacity(len, block_size));
            encoder.encode_payload(
                lvl,
                input,
                plan.as_ref(),
                block_size,
                opts.pha_enabled,
                trusted_symbols,
                |b| plan.block_force_raw(b),
                None,
                &mut bodies,
            )?;
        }
        Ok(Self {
            parts: ByteParts {
                len,
                block_size,
                trees: plan.trees,
                block_trees: plan.block_trees,
                offsets: encoder.offsets,
                headers: encoder.headers,
                bodies,
            },
        })
    }

    /// Transfers ownership of the trees and buffers without copying their contents.
    #[must_use]
    pub fn into_parts(self) -> ByteParts {
        self.parts
    }

    /// The oldest format version that can read this stream. See [`BytesView::version`].
    #[must_use]
    pub fn version(&self) -> FormatVersion {
        self.as_view().version()
    }

    /// Borrows this stream without allocating or revalidating the directory.
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> BytesView<'_> {
        let p = &self.parts;
        BytesView {
            len: p.len,
            block_size: p.block_size,
            trees: &p.trees,
            block_trees: &p.block_trees,
            offsets: &p.offsets,
            headers: &p.headers,
            bodies: &p.bodies,
        }
    }

    /// Total uncompressed byte length.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.parts.len
    }

    /// Returns `true` if the encoded stream is empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.parts.len == 0
    }

    /// Per-block byte capacity used to partition the stream.
    #[inline]
    #[must_use]
    pub const fn block_size(&self) -> usize {
        self.parts.block_size
    }

    /// Number of encoded blocks.
    #[inline]
    #[must_use]
    pub fn num_blocks(&self) -> usize {
        self.as_view().num_blocks()
    }

    /// The stream's first tree, which codes every block unless the stream is segmented.
    #[inline]
    #[must_use]
    pub fn tree(&self) -> &PivcoTree {
        &self.parts.trees[0]
    }

    /// Every tree in the stream, in the order the container stores them.
    #[inline]
    #[must_use]
    pub fn trees(&self) -> &[PivcoTree] {
        &self.parts.trees
    }

    /// The tree that codes block `block_idx`.
    #[inline]
    #[must_use]
    pub fn block_tree(&self, block_idx: usize) -> &PivcoTree {
        &self.parts.trees[block_tree_index(&self.parts.block_trees, block_idx)]
    }

    /// One little-endian `u16` index into [`Self::trees`] per block, or empty when the stream has
    /// a single tree.
    #[inline]
    #[must_use]
    pub fn block_trees_le(&self) -> &[u8] {
        &self.parts.block_trees
    }

    /// Unpadded node headers in block order.
    #[must_use]
    pub fn headers(&self) -> &[u8] {
        &self.parts.headers
    }

    /// Block bodies in block order.
    #[inline]
    #[must_use]
    pub fn bodies(&self) -> &[u8] {
        &self.parts.bodies
    }

    /// Pairs of header and body offsets, including the end sentinel. The high bit of
    /// a block's ending body offset marks uncompressed bytes.
    #[inline]
    #[must_use = "iterate over the offsets to read the block directory"]
    pub fn block_offsets(&self) -> impl ExactSizeIterator<Item = (u32, u32)> + Clone + '_ {
        directory_entries(&self.parts.offsets)
    }

    /// Serialized directory for [`BytesView::try_new`], with two little-endian `u32`s per entry.
    #[inline]
    #[must_use]
    pub fn block_offsets_le(&self) -> &[u8] {
        &self.parts.offsets
    }

    /// Compressed payload size in bytes (excluding the tree and block offset table).
    #[inline]
    #[must_use]
    pub fn compressed_bytes(&self) -> usize {
        self.parts.headers.len() + self.parts.bodies.len()
    }

    /// Decodes the full byte stream into a newly allocated `Vec<u8>`.
    pub fn decode(&self) -> Result<Vec<u8>> {
        self.as_view().decode()
    }

    /// Decodes the full byte stream into `out` (`out.len()` must equal [`Self::len`]).
    ///
    /// To reuse scratch across calls, use [`Self::as_view`] followed by
    /// [`BytesView::decode_into_with_workspace`].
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

    /// Returns the exact byte length that [`Self::to_bytes`] writes, without allocating.
    #[must_use]
    pub fn serialized_len(&self) -> usize {
        let plan = TreePlanRef {
            trees: &self.parts.trees,
            block_trees: &self.parts.block_trees,
        };
        let mut len = ContainerHeader::BYTES + self.tree().serialized_len() + plan.section_len();
        if self.parts.len > 0 {
            len = len.next_multiple_of(4);
        }
        len + self.parts.offsets.len() + self.compressed_bytes()
    }

    /// Serializes this [`EncodedBytes`] into a self-contained binary representation.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let plan = TreePlanRef {
            trees: &self.parts.trees,
            block_trees: &self.parts.block_trees,
        };
        let block_size_u16 = u16::try_from(self.parts.block_size)
            .map_err(|_| pivco_err!("Pivco block_size exceeds u16::MAX"))?;
        let mut out = Vec::with_capacity(self.serialized_len());
        out.resize(ContainerHeader::BYTES, 0);
        let tree_start = out.len();
        self.tree().write_to(&mut out);
        let tree_len = u16::try_from(out.len() - tree_start)
            .map_err(|_| pivco_err!("PivcoTree metadata exceeds u16::MAX"))?;
        plan.write_section_to(&mut out)?;
        let header = ContainerHeader {
            version: plan.version(),
            features: plan.features(),
            block_size: block_size_u16,
            len: self.parts.len as u64,
            tree_len,
        };
        out[..ContainerHeader::BYTES].copy_from_slice(&header.to_bytes()?);
        if self.parts.len > 0 {
            out.resize(out.len().next_multiple_of(4), 0);
        }
        out.extend_from_slice(&self.parts.offsets);
        out.extend_from_slice(self.bodies());
        out.extend_from_slice(self.headers());
        Ok(out)
    }

    /// Copies the buffers from a standalone container into owned storage.
    /// Use [`BytesView::parse`] when the container can be borrowed.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut trees = Vec::new();
        let view = BytesView::parse(bytes, &mut trees)?;
        Ok(Self {
            parts: ByteParts {
                len: view.len,
                block_size: view.block_size,
                block_trees: view.block_trees.to_vec(),
                offsets: view.offsets.to_vec(),
                headers: view.headers.to_vec(),
                bodies: view.bodies.to_vec(),
                trees,
            },
        })
    }
}

/// A validated PIVCO byte stream that borrows its trees, directory, headers and bodies from buffers
/// its host owns, such as the separate buffers of a columnar array.
///
/// A view reads exactly as the [`EncodedBytes`] its parts came from: [`EncodedBytes`] serves every
/// read through [`EncodedBytes::as_view`]. Build one from parts with [`Self::try_new`], or from a
/// [`compress_bytes`] container with [`Self::parse`].
///
/// Block `b` covers bytes `b * block_size..min((b + 1) * block_size, len)` and its encoded
/// body and node headers are located through the directory. Offsets may span only part of
/// each buffer, so [`Self::slice_blocks`], or a host, can keep a run of blocks by slicing the
/// offsets (and block tree indices) alone, without copying or rewriting either stream.
#[derive(Clone, Copy, Debug)]
pub struct BytesView<'a> {
    len: usize,
    block_size: usize,
    trees: &'a [PivcoTree],
    /// One little-endian `u16` index into `trees` per block, or empty when there is one tree.
    block_trees: &'a [u8],
    /// Serialized directory, possibly a subrange of a larger column.
    offsets: &'a [u8],
    headers: &'a [u8],
    bodies: &'a [u8],
}

impl<'a> BytesView<'a> {
    /// Builds a view from whole encoded blocks. For a slice, offsets stay relative to
    /// their original buffers. Only the original final block can be short.
    ///
    /// - `trees`: the trees its blocks are coded with (at least one).
    /// - `block_trees`: one little-endian `u16` index into `trees` per block, or empty when every
    ///   block uses `trees[0]` ([`EncodedBytes::block_trees_le`]).
    /// - `block_offsets`: `ceil(len / block_size) + 1` pairs of little-endian `u32` offsets
    ///   ([`EncodedBytes::block_offsets_le`]); may be empty when `len == 0`.
    /// - `headers`: unpadded node headers ([`EncodedBytes::headers`]).
    /// - `bodies`: block bodies ([`EncodedBytes::bodies`]).
    ///
    /// Each offset is relative to its own buffer. The buffers may have unrelated
    /// addresses and alignments. Construction validates the directory once.
    ///
    /// # Errors
    /// Returns an error unless `block_size` is in `1..=MAX_BYTE_BLOCK_SIZE`, `trees` is not
    /// empty, there is one directory entry per block plus a sentinel, body offsets are aligned,
    /// both offset sequences are non-decreasing, within their buffers and below the 2 GiB limit, and
    /// `block_trees` names an existing tree for every block. Reads check the encoded
    /// contents of each block as they decode it.
    pub fn try_new(
        len: usize,
        block_size: usize,
        trees: &'a [PivcoTree],
        block_trees: &'a [u8],
        block_offsets: &'a [u8],
        headers: &'a [u8],
        bodies: &'a [u8],
    ) -> Result<Self> {
        pivco_ensure!(
            (1..=MAX_BYTE_BLOCK_SIZE).contains(&block_size),
            "Invalid Pivco byte block_size {block_size}"
        );
        pivco_ensure!(!trees.is_empty(), "Pivco byte stream has no trees");
        let num_blocks = len.div_ceil(block_size);
        if !(len == 0 && block_offsets.is_empty()) {
            let expected = directory_size(num_blocks)?;
            pivco_ensure_eq!(
                block_offsets.len(),
                expected,
                "Pivco block_offsets has {} bytes, expected {expected} for {num_blocks} blocks",
                block_offsets.len()
            );
            validate_block_offsets(block_offsets, headers, bodies, len, block_size, false)?;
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
            headers,
            bodies,
        })
    }

    /// Parses a [`compress_bytes`] container into a view that borrows its block offsets and
    /// two streams, parsing its trees into `trees` (cleared first).
    pub fn parse(container: &'a [u8], trees: &'a mut Vec<PivcoTree>) -> Result<Self> {
        let view = ContainerView::parse(container, &mut ())?;
        trees.clear();
        trees.reserve(view.num_trees);
        for tree in view.trees() {
            trees.push(PivcoTree::from_bytes(tree)?);
        }
        let trees: &'a [PivcoTree] = trees;
        Ok(Self {
            len: view.len,
            block_size: view.block_size,
            trees,
            block_trees: view.block_trees,
            offsets: view.offsets,
            headers: view.headers,
            bodies: view.bodies,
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
        (self.offsets.len() / ENTRY_SIZE).saturating_sub(1)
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

    /// The serialized directory. See [`EncodedBytes::block_offsets_le`].
    #[inline]
    #[must_use]
    pub const fn block_offsets_le(&self) -> &'a [u8] {
        self.offsets
    }

    /// The oldest format version that can read this stream: the newest version among the
    /// opcodes of its trees and the features it uses.
    ///
    /// [`Self::try_new`] accepts every version this crate reads. A host that stores the
    /// independent buffers records no version of its own, so it compares this with the version
    /// it promises its readers:
    ///
    /// ```
    /// use pivco::{ByteOptions, EncodedBytes, FormatVersion};
    ///
    /// let encoded = EncodedBytes::encode(b"banana", ByteOptions::pha())?;
    /// assert!(encoded.as_view().version() <= FormatVersion::V1);
    /// # Ok::<(), pivco::Error>(())
    /// ```
    #[must_use]
    pub fn version(&self) -> FormatVersion {
        TreePlanRef {
            trees: self.trees,
            block_trees: self.block_trees,
        }
        .version()
    }

    /// The borrowed node header buffer.
    #[must_use]
    pub const fn headers(&self) -> &'a [u8] {
        self.headers
    }

    /// The borrowed block body buffer.
    #[must_use]
    pub const fn bodies(&self) -> &'a [u8] {
        self.bodies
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
        (body_entry(self.offsets, block_idx + 1) & RAW_BLOCK_BIT) != 0
    }

    /// Offset into the original body buffer, including for a sliced view.
    #[cfg(feature = "gpu")]
    pub(crate) fn block_body_offset(&self, block_idx: usize) -> u32 {
        body_entry(self.offsets, block_idx) & BLOCK_OFFSET_MASK
    }

    /// Borrow the header and body spans for one block. Check [`Self::block_is_raw`]
    /// before passing a block to a decoder.
    #[inline]
    #[must_use]
    pub fn block(&self, block_idx: usize) -> ByteBlock<'a> {
        block_at(self.offsets, self.headers, self.bodies, block_idx)
    }

    /// The view of blocks `blocks` alone, borrowing the same buffers: byte `i` of the result is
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
            offsets: &self.offsets[ENTRY_SIZE * start..ENTRY_SIZE * (end + 1)],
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
    ///
    /// This creates one workspace per call and reuses it across all blocks.
    /// Use [`Self::decode_into_with_workspace`] to reuse it across calls.
    pub fn decode_into(&self, out: &mut [u8]) -> Result<()> {
        self.decode_into_with_workspace(&mut DecodeWorkspace::empty(), out)
    }

    /// Decodes the full byte stream into `out` (`out.len()` must equal [`Self::len`]).
    ///
    /// Reuse one [`DecodeWorkspace`] across sequential calls, even for views with
    /// different trees or block sizes. It retains scratch buffers and grows them
    /// as needed. The view borrows the trees and compressed buffers. Each
    /// concurrent decode needs its own workspace.
    ///
    /// ```
    /// use pivco::{ByteOptions, DecodeWorkspace, EncodedBytes};
    ///
    /// let mut workspace = DecodeWorkspace::default();
    /// let mut out = Vec::new();
    /// for input in [b"abc".repeat(1024), b"xyzzy".repeat(1024)] {
    ///     let encoded = EncodedBytes::encode(&input, ByteOptions::ph())?;
    ///     let view = encoded.as_view();
    ///     out.resize(view.len(), 0);
    ///     view.decode_into_with_workspace(&mut workspace, &mut out)?;
    ///     assert_eq!(out, input);
    /// }
    /// # Ok::<(), pivco::Error>(())
    /// ```
    pub fn decode_into_with_workspace(
        &self,
        ws: &mut DecodeWorkspace,
        out: &mut [u8],
    ) -> Result<()> {
        self.decode_into_ws(level(), ws, out)
    }

    fn decode_into_ws(&self, lvl: Level, ws: &mut DecodeWorkspace, out: &mut [u8]) -> Result<()> {
        pivco_ensure_eq!(
            out.len(),
            self.len,
            "Output buffer length {} != encoded length {}",
            out.len(),
            self.len
        );
        for b in 0..self.num_blocks() {
            if self.block_is_raw(b) {
                let start = b * self.block_size;
                let block_len = self.block_len(b);
                out[start..start + block_len].copy_from_slice(&self.block(b).body[..block_len]);
            } else {
                decode_block_at(
                    lvl,
                    ws,
                    self.block_tree(b),
                    b,
                    self.block_size,
                    self.len,
                    self.block(b),
                    out,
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
        let lvl = level();
        if start == 0 && end == self.len {
            return self.decode_into_ws(lvl, &mut decoder.ws, &mut out[..end]);
        }
        let first_block = start / self.block_size;
        let last_block = (end - 1) / self.block_size;
        let mut w = 0usize;
        for block_idx in first_block..=last_block {
            let block_start = block_idx * self.block_size;
            let block_len = self.block_len(block_idx);
            let lo = start.saturating_sub(block_start);
            let hi = (end - block_start).min(block_len);
            let block = self.block(block_idx);
            let dst = &mut out[w..w + hi - lo];
            if self.block_is_raw(block_idx) {
                dst.copy_from_slice(&block.body[lo..hi]);
            } else if lo == 0 && hi == block_len {
                decoder.decode_block_lvl(lvl, self.block_tree(block_idx), block, block_len, dst)?;
            } else {
                let symbols = decoder.decode_block_slice_lvl(
                    lvl,
                    self.block_tree(block_idx),
                    block,
                    block_len,
                )?;
                dst.copy_from_slice(&symbols[lo..hi]);
            }
            w += hi - lo;
        }
        Ok(())
    }

    /// Decodes a single byte at `index` in `O(depth)` time without decoding the surrounding block.
    pub fn get(&self, index: usize) -> Result<u8> {
        let lvl = level();
        pivco_ensure!(
            index < self.len,
            "Pivco byte index {index} out of bounds for len {}",
            self.len
        );
        let block_idx = index / self.block_size;
        let pos_in_block = index % self.block_size;
        if self.block_is_raw(block_idx) {
            let start = (body_entry(self.offsets, block_idx) & BLOCK_OFFSET_MASK) as usize;
            return Ok(self.bodies[start + pos_in_block]);
        }
        decode_symbol_at_block(
            lvl,
            self.block_tree(block_idx),
            self.block(block_idx),
            self.block_len(block_idx),
            pos_in_block,
            &mut [MaybeUninit::uninit(); MAX_BM_BYTES],
        )
    }

    /// Evaluates `pred` across all bytes by walking only the `O(depth)` wavelet-tree spine of
    /// each block (never decoding sibling subtrees).
    ///
    /// Returns an LSB-first packed bitmask of length `self.len().div_ceil(8)` with trailing bits
    /// above `self.len()` cleared to zero.
    pub fn evaluate_predicate(&self, pred: BytePredicate) -> Result<Vec<u8>> {
        let lvl = level();
        for tree in self.trees {
            resolve_byte_predicate(tree, pred)?;
        }
        let out_bytes = self.len.div_ceil(8);
        let mut out = Vec::with_capacity(out_bytes);
        if self.len > 0 {
            let mut ws = DecodeWorkspace::empty();
            self.evaluate_predicate_uninit(
                lvl,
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
        let lvl = level();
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
        self.evaluate_predicate_uninit(lvl, pred, ws, out)
    }

    /// Writes the packed predicate bitmask into all of `out`, which must be exactly
    /// `self.len.div_ceil(8)` bytes long. Returns `Ok` only once every byte is written.
    fn evaluate_predicate_uninit(
        &self,
        lvl: Level,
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
                let wire = &self.block(block_idx).body[..block_len];
                for &b in wire {
                    bits.push_bit(match pred {
                        BytePredicate::Eq(v) => b == v,
                        BytePredicate::NotEq(v) => b != v,
                        BytePredicate::Lt(v) => b < v,
                        BytePredicate::Lte(v) => b <= v,
                        BytePredicate::Gt(v) => b > v,
                        BytePredicate::Gte(v) => b >= v,
                    });
                }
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
                        lvl,
                        &self.trees[t],
                        block_len,
                        pred,
                        negate,
                        self.block(block_idx),
                        &mut bits,
                    )?;
                }
            }
        }
        bits.finish()
    }
}

/// Validate both streams, allowing sliced directories to retain absolute offsets.
fn validate_block_offsets(
    offsets: &[u8],
    headers: &[u8],
    bodies: &[u8],
    len: usize,
    block_size: usize,
    exact: bool,
) -> Result<()> {
    let mut prev = 0u32;
    let mut hdr = 0u32;
    pivco_ensure!(offsets.len() >= ENTRY_SIZE, "Missing Pivco block directory");
    for (i, (next, raw_entry)) in directory_entries(offsets).enumerate() {
        let is_raw = (raw_entry & RAW_BLOCK_BIT) != 0;
        let off = raw_entry & BLOCK_OFFSET_MASK;
        pivco_ensure!(
            next >= hdr && next as usize <= headers.len(),
            "Invalid Pivco header offset at {i}"
        );
        if i == 0 {
            pivco_ensure!(
                !exact || next == 0,
                "First Pivco header offset must be zero"
            );
            pivco_ensure!(!exact || off == 0, "First Pivco body offset must be zero");
            pivco_ensure!(!exact || !is_raw, "First Pivco block offset has raw flag");
        } else {
            pivco_ensure!(!is_raw || next == hdr, "Pivco raw block has node headers");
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
            off as usize <= bodies.len(),
            "Pivco body offset {off} at {i} exceeds the body buffer"
        );
        if i > 0 && is_raw {
            let b = i - 1;
            let blen = (len - b * block_size).min(block_size);
            let expected = blen.next_multiple_of(4);
            pivco_ensure_eq!(
                (off - prev) as usize,
                expected,
                "Pivco raw block {b} byte span ({}) != padded block_len ({expected})",
                off - prev
            );
            pivco_ensure!(
                bodies[prev as usize + blen..off as usize]
                    .iter()
                    .all(|&pad| pad == 0),
                "Pivco raw block {b} has non-zero alignment padding"
            );
        }
        hdr = next;
        prev = off;
    }
    pivco_ensure!(
        hdr <= BLOCK_OFFSET_MASK - prev,
        "Pivco byte payload exceeds 2 GiB offset limit"
    );
    if exact {
        pivco_ensure_eq!(
            hdr as usize,
            headers.len(),
            "Pivco final header offset must equal header length"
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
    /// Codes every block with `trees[0]`, without raw-block hints.
    fn unsegmented(trees: Vec<PivcoTree>) -> Self {
        Self {
            trees,
            block_trees: Vec::new(),
            raw_segs: Vec::new(),
            segment_blocks: 0,
        }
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
}

#[derive(Clone, Copy)]
struct TreePlanRef<'a> {
    trees: &'a [PivcoTree],
    /// Little-endian `u16` tree index per block, or empty when there is one tree.
    block_trees: &'a [u8],
}

impl<'a> TreePlanRef<'a> {
    #[inline]
    fn tree_of(self, block_idx: usize) -> &'a PivcoTree {
        &self.trees[block_tree_index(self.block_trees, block_idx)]
    }

    fn features(self) -> FormatFeatures {
        if self.trees.len() > 1 {
            FormatFeatures::SEGMENT_TREES
        } else {
            FormatFeatures::NONE
        }
    }

    /// The oldest format version that can read every tree and feature of the stream.
    fn version(self) -> FormatVersion {
        self.trees
            .iter()
            .map(PivcoTree::version)
            .fold(self.features().since(), FormatVersion::max)
    }

    /// Exact byte length that [`Self::write_section_to`] appends, without allocating.
    fn section_len(self) -> usize {
        if self.trees.len() <= 1 {
            return 0;
        }
        let extra_trees_len: usize = self.trees[1..].iter().map(|t| 2 + t.serialized_len()).sum();
        2 + extra_trees_len + self.block_trees.len()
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

/// Plans which tree codes each block: one tree from the whole input's histogram, plus a tree of
/// its own for any `segment_blocks`-block segment where that tree saves more than it costs to
/// store. Costs use each tree's code lengths, as `pivco-huffman` does.
fn plan_trees(
    lvl: Level,
    input: &[u8],
    mut opts: ByteOptions,
    block_size: usize,
    max_depth: u8,
    seg_hists_scratch: &mut Vec<[u64; MAX_SYMBOLS]>,
) -> Result<TreePlan> {
    if opts.joint_effort == JointEffort::Fast && opts.sampled_histograms && input.len() <= 524_288 {
        let mut sample = [0u64; MAX_SYMBOLS];
        sample_histogram_unpatched(lvl, input, &mut sample);
        let total: u64 = sample.iter().sum();
        // A short skewed input can hide many rare symbols from 4 KiB of samples. Exact
        // counting and plain Huffman avoid both sampling inflation and unamortized DP work.
        if sample.iter().filter(|&&n| n > 0).count() > 64
            && sample.iter().copied().max().unwrap_or(0) > total / 2
        {
            opts.sampled_histograms = false;
            opts.joint_effort = JointEffort::Plain;
        }
    }
    let build =
        |counts: &[u64; MAX_SYMBOLS]| opts.fit_byte_tree(lvl, counts, max_depth, block_size);
    // Joint fitting can supply the lengths directly. Use the same layout policy
    // as the histogram path, including for trees local to one segment.
    let from_lens = |lens: &[u8; MAX_SYMBOLS], counts: &[u64; MAX_SYMBOLS]| -> Result<PivcoTree> {
        let mut fitted = PivcoTree::from_code_lens(lens, opts.allow_flat);
        let Ok(tree) = &mut fitted else {
            return build(counts);
        };
        tree.choose_layouts(counts, block_size);
        debug_assert_eq!(tree.to_bytes(), build(counts)?.to_bytes());
        fitted
    };
    let seg_len = opts.segment_blocks.saturating_mul(block_size);
    // A segment codes at most `max_depth` bits per byte, so when even that cannot clear the
    // switching margin, no segment can ever get its own tree.
    let max_seg_bits = u64::from(max_depth).saturating_mul(seg_len as u64);
    if seg_len == 0 || input.len() <= seg_len || max_seg_bits <= SEGMENT_TREE_MIN_GAIN_BITS {
        let mut counts = [0u64; MAX_SYMBOLS];
        if opts.sampled_histograms {
            sample_histogram_stratified(lvl, input, &mut counts);
        } else {
            accumulate_histogram_at(lvl, input, &mut counts);
        }
        return Ok(TreePlan::unsegmented(vec![build(&counts)?]));
    }

    let num_segs = input.len().div_ceil(seg_len);
    let (use_seg_hists, total) = if seg_len >= MIN_SEGMENT_LEN_FOR_ONE_PASS {
        if seg_hists_scratch.len() < num_segs {
            seg_hists_scratch.resize(num_segs, [0u64; MAX_SYMBOLS]);
        }
        let mut total = [0u64; MAX_SYMBOLS];
        let mut exact = true;
        for (seg_idx, seg_bytes) in input.chunks(seg_len).enumerate() {
            let counts = &mut seg_hists_scratch[seg_idx];
            if opts.sampled_histograms {
                exact &= sample_histogram_unpatched(lvl, seg_bytes, counts) == seg_bytes.len();
            } else {
                counts.fill(0);
                accumulate_histogram_at(lvl, seg_bytes, counts);
            }
            for (t, &c) in total.iter_mut().zip(counts.iter()) {
                *t += c;
            }
        }
        if !exact {
            patch_unseen_counts(lvl, input, &mut total);
        }
        (true, total)
    } else {
        let mut total = [0u64; MAX_SYMBOLS];
        if opts.sampled_histograms {
            sample_histogram_stratified(lvl, input, &mut total);
        } else {
            accumulate_histogram_at(lvl, input, &mut total);
        }
        (false, total)
    };
    let total_sum: u64 = total.iter().sum();
    let effective_effort = opts.effective_effort();
    let (first_tree, baseline_lens) = if effective_effort == JointEffort::Plain
        || effective_effort == JointEffort::Fast
        || effective_effort.is_shallow_flat()
    {
        let t0 = build(&total)?;
        let l0 = t0.code_lens();
        (t0, l0)
    } else {
        let base = huffman_code_lens(
            lvl,
            &total,
            max_depth,
            JointEffort::Plain,
            opts.pha_enabled,
            block_size,
        );
        let joint = apply_joint_code_lens(
            lvl,
            &total,
            &base,
            max_depth,
            effective_effort,
            opts.pha_enabled,
            block_size,
        );
        (from_lens(&joint, &total)?, base)
    };
    let mut trees = vec![first_tree];
    let first_tree_bits = 8 * trees[0].serialized_len() as u64;
    // Even a single-symbol tree is priced at one bit per byte. With at most
    // two leaves the global tree already hits that floor on every segment,
    // so neither switching trees nor forcing raw blocks can pay.
    if trees[0].rank_to_sym.len() <= 2
        || max_seg_bits <= first_tree_bits + SEGMENT_TREE_MIN_GAIN_BITS
    {
        return Ok(TreePlan::unsegmented(trees));
    }
    let mut lens = vec![trees[0].code_lens()];
    // A segment's own tree is assumed to miss its entropy by as much per byte as the first tree
    // misses the whole input's, and to take as many bytes to store: building one only pays when
    // the tree in force misses by more than that.
    let first_excess = coded_bits(&total, &baseline_lens).saturating_sub(entropy_bits(&total));
    let mut seg_tree = Vec::with_capacity(num_segs);
    let mut raw_segs = Vec::with_capacity(num_segs);
    let mut current = 0usize;
    let mut scratch_counts = [0u64; MAX_SYMBOLS];
    for (seg_idx, seg_bytes) in input.chunks(seg_len).enumerate() {
        let counts = if use_seg_hists {
            &seg_hists_scratch[seg_idx]
        } else {
            if opts.sampled_histograms {
                sample_histogram_stratified(lvl, seg_bytes, &mut scratch_counts);
            } else {
                scratch_counts.fill(0);
                accumulate_histogram_at(lvl, seg_bytes, &mut scratch_counts);
            }
            &scratch_counts
        };
        let seg_exact = !opts.sampled_histograms || seg_bytes.len() <= 8_192;
        // Stay with the tree in force, a recent tree, or the first one, whichever is cheaper.
        // Raw block bypass caps any covering tree's cost at 8 bits/byte.
        let seg_sum = counts.iter().sum::<u64>();
        let raw_bits = 8 * seg_sum;
        let first_bits = coded_bits(counts, &lens[0]).min(raw_bits);
        let mut best = 0usize;
        let mut best_bits = first_bits;
        // Gather up to 5 candidates (`current` + 4 most recent trees) cheaper than (or tied with,
        // for `current`) the global tree, then check coverage in cost order.
        let mut cands = [(0usize, u64::MAX); 5];
        let mut n_cands = 0usize;
        let recent_start = trees.len().saturating_sub(4).max(1);
        for cand in recent_start..trees.len() {
            let cand_bits = coded_bits(counts, &lens[cand]);
            if cand_bits != u64::MAX {
                let cand_capped = cand_bits.min(raw_bits);
                if cand_capped < first_bits || (cand == current && cand_capped == first_bits) {
                    cands[n_cands] = (cand, cand_capped);
                    n_cands += 1;
                }
            }
        }
        if current != 0 && current < recent_start {
            let cur_bits = coded_bits(counts, &lens[current]);
            if cur_bits != u64::MAX {
                let cur_capped = cur_bits.min(raw_bits);
                if cur_capped <= first_bits {
                    cands[n_cands] = (current, cur_capped);
                    n_cands += 1;
                }
            }
        }
        cands[..n_cands].sort_unstable_by_key(|&(cand, bits)| (bits, cand != current));
        for &(cand, cand_bits) in &cands[..n_cands] {
            if seg_exact
                || trees[cand].has_all_256
                || all_bytes_covered(lvl, seg_bytes, &lens[cand])
            {
                best = cand;
                best_bits = cand_bits;
                break;
            }
        }
        let ref_bits = if best == 0
            && effective_effort != JointEffort::Plain
            && !effective_effort.is_shallow_flat()
        {
            coded_bits(counts, &baseline_lens).min(best_bits)
        } else {
            best_bits
        };
        let own_excess = first_excess.saturating_mul(seg_sum) / total_sum.max(1);
        // Finite-sample bias + variance guard for `4 KiB` stratified sampling: prevents building
        // overfit segment trees from sampling noise while preserving true regime switches.
        let mm_bias_bits = miller_madow_bias_bits(counts, seg_sum, 4_096, seg_exact);
        let switch_margin = first_tree_bits + SEGMENT_TREE_MIN_GAIN_BITS + mm_bias_bits;
        if u16::try_from(trees.len()).is_ok()
            && ref_bits.saturating_sub(entropy_bits(counts)) > own_excess + switch_margin
        {
            // Ensure the candidate segment tree covers every byte in `seg_bytes`.
            let mut patched_counts;
            let own_counts = if seg_exact {
                counts
            } else {
                patched_counts = *counts;
                patch_unseen_counts(lvl, seg_bytes, &mut patched_counts);
                &patched_counts
            };
            // Price plain Huffman lengths before running joint optimization, and keep an
            // `OrderPreserving` candidate rather than solving its DP twice.
            match opts.tree_mode {
                PivcoTreeMode::Huffman => {
                    let candidate_lens = if effective_effort == JointEffort::Fast
                        || effective_effort.is_shallow_flat()
                    {
                        Some(huffman_code_lens(
                            lvl,
                            own_counts,
                            max_depth,
                            effective_effort,
                            opts.pha_enabled,
                            block_size,
                        ))
                    } else {
                        let plain_lens = huffman_code_lens(
                            lvl,
                            own_counts,
                            max_depth,
                            JointEffort::Plain,
                            opts.pha_enabled,
                            block_size,
                        );
                        let plain_bits = coded_bits(own_counts, &plain_lens);
                        (plain_bits.saturating_add(switch_margin) < ref_bits).then(|| {
                            if effective_effort == JointEffort::Plain {
                                plain_lens
                            } else {
                                apply_joint_code_lens(
                                    lvl,
                                    own_counts,
                                    &plain_lens,
                                    max_depth,
                                    effective_effort,
                                    opts.pha_enabled,
                                    block_size,
                                )
                            }
                        })
                    };
                    if let Some(own_lens) = candidate_lens {
                        let own_bits = coded_bits(own_counts, &own_lens);
                        if own_bits.saturating_add(switch_margin) < best_bits {
                            let own = from_lens(&own_lens, own_counts)?;
                            let total_own = own_bits.saturating_add(
                                8 * own.serialized_len() as u64
                                    + SEGMENT_TREE_MIN_GAIN_BITS
                                    + mm_bias_bits,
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
                    let own = build(own_counts)?;
                    let own_lens = own.code_lens();
                    let total_own = coded_bits(own_counts, &own_lens).saturating_add(
                        8 * own.serialized_len() as u64 + SEGMENT_TREE_MIN_GAIN_BITS + mm_bias_bits,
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

/// Finite-sample Miller-Madow entropy bias guard in bits for stratified sampling (`0` when `exact`).
#[inline]
fn miller_madow_bias_bits(
    counts: &[u64; MAX_SYMBOLS],
    seg_sum: u64,
    sampled: usize,
    exact: bool,
) -> u64 {
    if exact {
        return 0;
    }
    let active = counts.iter().filter(|&&c| c != 0).count() as u64;
    (seg_sum.saturating_mul(active.saturating_sub(1)) * 144) / (100 * sampled as u64)
}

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
    first_tree: &'a [u8],
    /// Consecutive length-prefixed trees, excluding the tree count and block indices.
    extra_trees: &'a [u8],
    pub(crate) num_trees: usize,
    pub(crate) len: usize,
    pub(crate) block_size: usize,
    /// One little-endian `u16` tree index per block, or empty when the stream has one tree.
    block_trees: &'a [u8],
    /// Validated pairs of node header and body offsets.
    offsets: &'a [u8],
    headers: &'a [u8],
    bodies: &'a [u8],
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
    /// Validate the framing and tree lengths. Callers parse the trees they need.
    pub(crate) fn parse(bytes: &'a [u8], trace: &mut impl Trace) -> Result<Self> {
        let header = ContainerHeader::parse_traced(bytes, trace)?;
        let block_size = usize::from(header.block_size);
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
        let first_tree = &bytes[tree_start..tree_end];
        let mut extra_trees: &[u8] = &[];
        // Every opcode this crate parses is in the latest version, so only a container that
        // declares an older version needs its trees checked against it.
        let check_tree = |tree: &[u8]| -> Result<()> {
            if header.version < FormatVersion::LATEST {
                header
                    .version
                    .ensure_supports(crate::tree::validate_tree_bytes(tree)?)?;
            }
            Ok(())
        };
        check_tree(first_tree)?;
        let mut num_trees = 1usize;
        let num_blocks = len.div_ceil(block_size);

        let mut pos = tree_end;
        if len == 0 {
            pivco_ensure!(
                header.features.is_empty(),
                "Empty Pivco byte container must not set feature bits"
            );
            pivco_ensure_eq!(
                pos,
                bytes.len(),
                "Empty Pivco byte container must not have trailing payload bytes"
            );
            return Ok(Self {
                first_tree,
                extra_trees,
                num_trees,
                len: 0,
                block_size,
                block_trees: &[],
                offsets: &[],
                headers: &[],
                bodies: &[],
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
            let extra_start = pos;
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
                check_tree(&bytes[pos..end])?;
                num_trees += 1;
                pos = end;
            }
            extra_trees = &bytes[extra_start..pos];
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

        let offsets_bytes = directory_size(num_blocks)?;
        let payload_start = pos
            .checked_add(offsets_bytes)
            .ok_or_else(|| pivco_err!("Pivco payload offset overflow"))?;
        pivco_ensure!(
            payload_start <= bytes.len(),
            "Truncated Pivco byte container block_offsets"
        );

        let offsets = &bytes[pos..payload_start];
        let payload = &bytes[payload_start..];
        for (i, (offset, raw_entry)) in directory_entries(offsets).enumerate() {
            let end = pos + (i + 1) * ENTRY_SIZE;
            trace.field(
                end - ENTRY_SIZE,
                end - 4,
                Field::HeaderOffset { entry: i, offset },
            );
            trace.field(
                end - 4,
                end,
                Field::BlockOffset {
                    entry: i,
                    offset: raw_entry & BLOCK_OFFSET_MASK,
                    is_raw: (raw_entry & RAW_BLOCK_BIT) != 0,
                },
            );
        }
        let body_len = (body_entry(offsets, num_blocks) & BLOCK_OFFSET_MASK) as usize;
        let (bodies, headers) = payload
            .split_at_checked(body_len)
            .ok_or_else(|| pivco_err!("Truncated Pivco block bodies"))?;
        validate_block_offsets(offsets, headers, bodies, len, block_size, true)?;
        Ok(Self {
            first_tree,
            extra_trees,
            num_trees,
            len,
            block_size,
            block_trees,
            offsets,
            headers,
            bodies,
        })
    }

    // These lengths and bounds have already been checked by parse.
    fn extra_tree(&self, offset: usize) -> &'a [u8] {
        let data = &self.extra_trees[offset..];
        let len = u16::from_le_bytes([data[0], data[1]]);
        &data[2..2 + usize::from(len)]
    }

    pub(crate) fn trees(&self) -> impl Iterator<Item = &'a [u8]> {
        let mut offset = 0;
        core::iter::once(self.first_tree).chain((1..self.num_trees).map(move |_| {
            let tree = self.extra_tree(offset);
            offset += 2 + tree.len();
            tree
        }))
    }

    fn workspace_bytes(&self) -> usize {
        if self.len == 0 {
            return 0;
        }
        crate::codec::scratch_capacity(self.block_size.min(self.len))
    }

    // The alignment prefix fits 256 offsets even after rounding down by 63 bytes.
    // Both the number of extra trees and each tree's length are u16, so the
    // entire length-prefixed region fits in u32 (65535 * 65537 bytes).
    const INDEX_SLOTS: usize = 256;

    fn index_stride(&self) -> usize {
        (self.num_trees - 1).div_ceil(Self::INDEX_SLOTS)
    }

    fn index_extra_trees(&self, ws: &mut DecodeWorkspace) -> Result<()> {
        const BYTES: usize = ContainerView::INDEX_SLOTS * size_of::<u32>();
        const _: () = assert!(BYTES <= crate::codec::ROOT_SYM_OFFSET - 63);
        let slots = ws.buffer(BYTES).as_chunks_mut::<4>().0;
        let stride = self.index_stride();
        let mut offset = 0usize;
        for i in 0..self.num_trees - 1 {
            if i.is_multiple_of(stride) {
                slots[i / stride] = (offset as u32).to_ne_bytes();
            }
            let tree = self.extra_tree(offset);
            // The decoder tracks validation of the first 64 trees in a bitset.
            if i + 1 >= 64 {
                crate::tree::validate_tree_bytes(tree)?;
            }
            offset += 2 + tree.len();
        }
        Ok(())
    }

    fn tree_bytes(&self, t: usize, ws: &DecodeWorkspace) -> &'a [u8] {
        if t == 0 {
            return self.first_tree;
        }
        // Direct lookup for up to 256 extra trees. For larger containers
        // skip at most 255 length prefixes when switching trees.
        let stride = self.index_stride();
        let slot = ws.scratch.as_chunks::<4>().0[(t - 1) / stride];
        let mut offset = u32::from_ne_bytes(slot) as usize;
        for _ in 0..(t - 1) % stride {
            offset += 2 + self.extra_tree(offset).len();
        }
        self.extra_tree(offset)
    }

    #[inline]
    pub(crate) fn num_blocks(&self) -> usize {
        (self.offsets.len() / ENTRY_SIZE).saturating_sub(1)
    }

    /// Index of the tree that codes block `block_idx`.
    #[inline]
    pub(crate) fn block_tree(&self, block_idx: usize) -> usize {
        block_tree_index(self.block_trees, block_idx)
    }

    #[inline]
    pub(crate) fn block(&self, i: usize) -> ByteBlock<'a> {
        block_at(self.offsets, self.headers, self.bodies, i)
    }

    #[inline]
    fn all_blocks_raw(&self) -> bool {
        self.num_blocks() != 0 && (0..self.num_blocks()).all(|b| self.block_is_raw(b))
    }

    #[inline]
    pub(crate) fn block_is_raw(&self, block_idx: usize) -> bool {
        (body_entry(self.offsets, block_idx + 1) & RAW_BLOCK_BIT) != 0
    }
}

/// Copies an all-raw container after validating every tree, including unused segment trees.
/// `ContainerView` already checked each raw span and its zero alignment padding.
fn decompress_raw_container(view: &ContainerView<'_>, out: &mut [u8]) -> Result<usize> {
    for tree in view.trees() {
        crate::tree::validate_tree_bytes(tree)?;
    }
    if view.block_size.is_multiple_of(4) || view.num_blocks() == 1 {
        // Full blocks have no padding; only the final block may have up to three pad bytes.
        out.copy_from_slice(&view.bodies[..view.len]);
    } else {
        for b in 0..view.num_blocks() {
            let start = b * view.block_size;
            let n = (view.len - start).min(view.block_size);
            out[start..start + n].copy_from_slice(&view.block(b).body[..n]);
        }
    }
    Ok(view.len)
}

/// Decodes block `block_idx` of a stream of length `stream_len` into `out` (`out.len() >=
/// stream_len`).
///
/// Decode directly at the final offset, including the last block.
#[inline]
#[expect(clippy::too_many_arguments)]
fn decode_block_at(
    lvl: Level,
    ws: &mut DecodeWorkspace,
    tree: &PivcoTree,
    block_idx: usize,
    block_size: usize,
    stream_len: usize,
    wire: ByteBlock<'_>,
    out: &mut [u8],
) -> Result<()> {
    let start = block_idx * block_size;
    let block_len = (stream_len - start).min(block_size);
    if let Some(sym) = wire.constant_symbol(tree) {
        out[start..start + block_len].fill(sym);
        return Ok(());
    }
    ws.decode_block_symbols_into(lvl, tree, block_len, wire, &mut out[start..])
}

/// Returns the decompressed length of a [`compress_bytes`] container.
///
/// The container's header, tree section and block offsets are validated first (without allocating),
/// so the returned length is at most [`MAX_BYTE_BLOCK_SIZE`] bytes per 8 bytes of `encoded`, and it
/// is safe to allocate an output buffer of that size for untrusted input.
pub fn decompressed_len(encoded: &[u8]) -> Result<usize> {
    Ok(ContainerView::parse(encoded, &mut ())?.len)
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

/// Each block falls back to raw if its headers and body exceed its padded input.
/// Allow one block of scratch space for an encoding that expands before fallback.
fn payload_capacity(len: usize, block_size: usize) -> usize {
    (len / block_size) * block_size.next_multiple_of(4)
        + (len % block_size).next_multiple_of(4)
        + len.min(block_size) / 4
        + 64
}

/// Decompresses a self-contained PIVCO-Huffman binary buffer produced by [`compress_bytes`].
pub fn decompress_bytes(encoded: &[u8]) -> Result<Vec<u8>> {
    let mut decoder = ByteDecoder::new();
    let view = ContainerView::parse(encoded, &mut ())?;
    let mut out = vec![0u8; view.len];
    decoder.decompress_view(level(), &view, &mut out)?;
    Ok(out)
}

/// Decompresses a [`compress_bytes`] buffer into `out` without copying the payload, returning
/// the number of bytes written. Use [`ByteDecoder::decompress_into`] to reuse scratch buffers
/// across calls.
pub fn decompress_bytes_into(encoded: &[u8], out: &mut [u8]) -> Result<usize> {
    ByteDecoder::new().decompress_into(encoded, out)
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
