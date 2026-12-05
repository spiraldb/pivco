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

use alloc::vec;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

use num_traits::float::FloatCore;

use crate::codec::DecodeWorkspace;
use crate::codec::MAX_BM_BYTES;
use crate::codec::MAX_STACK_DEPTH;
use crate::codec::RankPredicate;
use crate::codec::decode_symbol_at_block;
use crate::codec::encode_block_ranks;
use crate::codec::encode_two_leaf_block_trusted;
use crate::codec::estimate_subtree_bits;
use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::error::pivco_err;
use crate::format::FormatFeatures;
use crate::inspect::Field;
use crate::inspect::Trace;
use crate::joint::JointEffort;
use crate::simd::MERGE_OVERREAD;
use crate::simd::PARTITION_SLACK;
use crate::simd::all_bytes_eq;
use crate::simd::map_bytes_lut_bounded;
use crate::simd::map_bytes_lut_checked;
use crate::simd::map_bytes_lut_unchecked;
use crate::simd::pack_bytes01_words;
use crate::simd::patch_unseen_counts;
use crate::simd::try_encode_flat_root;
use crate::tree::ChildSpec;
use crate::tree::MAX_SYMBOLS;
use crate::tree::MAX_TREE_DEPTH;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;
use crate::tree::PivcoTreeMode;
use crate::tree::accumulate_histogram;
use crate::tree::huffman_code_lens;
use crate::tree::sample_histogram_stratified;
use crate::wire::ContainerHeader;

/// Default per-block byte count, matching `PIVCO_BLOCK_SIZE` in `pivco-huffman`:
/// `16,384` on Apple Silicon (`macos` + `aarch64`) and `32,768` on other targets.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub const DEFAULT_BYTE_BLOCK_SIZE: usize = 16_384;

/// Default per-block byte count, matching `PIVCO_BLOCK_SIZE` in `pivco-huffman`:
/// `16,384` on Apple Silicon (`macos` + `aarch64`) and `32,768` on other targets.
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub const DEFAULT_BYTE_BLOCK_SIZE: usize = 32_768;

/// Default blocks per tree segment: `4`, so `128 KiB` segments with the default block size, as
/// in `pivco-huffman`.
pub const DEFAULT_SEGMENT_BLOCKS: usize = 4;

/// Flag in `block_offsets[b + 1]` indicating block `b` is stored as raw uncompressed bytes
/// (`block_len` bytes followed by `0..3` zero pad bytes to 4-byte alignment).
const RAW_BLOCK_BIT: u32 = 1 << 31;

/// Mask extracting the 4-byte-aligned payload byte offset (`< 2 GiB`) from `block_offsets[i]`.
const BLOCK_OFFSET_MASK: u32 = !RAW_BLOCK_BIT;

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
            segment_blocks: DEFAULT_SEGMENT_BLOCKS,
            max_depth: MAX_TREE_DEPTH,
            joint_effort: JointEffort::Plain,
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

/// Reusable single-threaded block encoder for 256-symbol byte streams (analogous to
/// `pivco_encoder_t` in `pivco-huffman`).
///
/// Pre-allocates scratch arenas once and reuses them across [`Self::encode_block`] calls without
/// per-block heap allocations.
pub struct ByteEncoder {
    ranks_root: Vec<u8>,
    /// One partition buffer per tree level, grown on demand (see `encode_subtree`).
    part_arena: Vec<Vec<u8>>,
    bm_scratch: Vec<u8>,
    rans_words: Vec<u16>,
    hdr_buf: Vec<u8>,
    body_buf: Vec<u8>,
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
            body_buf: Vec::new(),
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
            // Grown per level on first use, avoiding zeroing a deep arena on one-shot
            // `compress_bytes` calls.
            part_arena: Vec::new(),
            bm_scratch: vec![0u8; cap.div_ceil(8)],
            rans_words: Vec::with_capacity(cap / 16),
            hdr_buf: Vec::with_capacity(64),
            body_buf: Vec::with_capacity(cap),
            seg_counts: Vec::new(),
            seg_lens: Vec::new(),
            seg_tree: Vec::new(),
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

    /// Encodes a single container block (`chunk`), falling back to raw uncompressed bytes (flagged
    /// with [`RAW_BLOCK_BIT`] on the returned end offset) whenever `force_raw` is set, the root is
    /// `Flat(8)`, or the encoded block (after 4-byte alignment) would not be strictly smaller than
    /// the 4-byte-aligned raw `chunk`.
    fn encode_container_block(
        &mut self,
        tree: &PivcoTree,
        chunk: &[u8],
        pha_enabled: bool,
        force_raw: bool,
        payload_base: usize,
        out: &mut Vec<u8>,
    ) -> Result<u32> {
        let block_start = out.len();
        let raw_padded = (chunk.len() + 3) & !3;
        let is_raw = if force_raw || matches!(tree.nodes[0], PivcoNode::Flat { depth: 8, .. }) {
            out.extend_from_slice(chunk);
            let pad = (4 - ((out.len() - payload_base) & 3)) & 3;
            if pad > 0 {
                out.extend_from_slice(&[0u8; 3][..pad]);
            }
            true
        } else {
            self.encode_block_inner(tree, chunk, pha_enabled, true, out)?;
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
        block_size: usize,
        out: &mut Vec<u8>,
        mut on_offset: impl FnMut(u32),
    ) -> Result<()> {
        let base = out.len();
        on_offset(0);
        for (b, chunk) in input.chunks(block_size).enumerate() {
            let entry = self.encode_container_block(
                tree_of(b),
                chunk,
                pha_enabled,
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
        let block_size_u16 = u16::try_from(block_size)
            .map_err(|_| pivco_err!("Pivco block_size exceeds u16::MAX"))?;
        out.reserve(
            ContainerHeader::BYTES
                + 512 * (1 + plan.extra_trees.len())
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

        let offsets_start = out.len();
        out.resize(offsets_start + 4 * num_offsets, 0);
        let payload_base = out.len();
        for (block_idx, chunk) in input.chunks(block_size).enumerate() {
            let entry = self.encode_container_block(
                plan.tree_of(block_idx),
                chunk,
                opts.pha_enabled,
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
                if let Some(missing) =
                    try_encode_flat_root(d, symbols, &tree.sym_to_rank, tree.has_all_256, out)
                {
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
                    &mut self.body_buf,
                    out,
                );
            }
            PivcoNode::Flat { .. } | PivcoNode::Internal { .. } => {}
        }

        self.ensure_capacity(n, usize::from(tree.max_internal_depth));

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
            &self.ranks_root[..n],
            pha_enabled,
            &mut self.bm_scratch,
            &mut self.part_arena,
            &mut self.rans_words,
            &mut self.hdr_buf,
            &mut self.body_buf,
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
    /// Byte ranges of a segmented container's trees, reused across calls.
    tree_spans: Vec<(usize, usize)>,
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
            tree_spans: Vec::new(),
        }
    }

    /// Creates a new [`ByteDecoder`] pre-sized for `tree` and `max_block_len`.
    #[must_use]
    pub fn for_tree(tree: &PivcoTree, max_block_len: usize) -> Self {
        Self {
            ws: DecodeWorkspace::for_tree(tree, max_block_len.min(MAX_BYTE_BLOCK_SIZE)),
            tree: PivcoTree::single_symbol(0),
            tree_spans: Vec::new(),
        }
    }

    /// Decompresses a [`compress_bytes`] container straight into `out`, returning the number of
    /// bytes written.
    ///
    /// Unlike [`decompress_bytes`], this neither copies the payload nor allocates once the
    /// decoder has warmed up, and each block's last merge writes directly into `out`. `out` must
    /// be at least [`decompressed_len`] bytes long.
    pub fn decompress_into(&mut self, encoded: &[u8], out: &mut [u8]) -> Result<usize> {
        let view = ContainerView::parse(encoded, Some(&mut self.tree_spans), &mut ())?;
        self.decompress_view(encoded, &view, out)
    }

    fn decompress_view(
        &mut self,
        encoded: &[u8],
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
        let mut checked_lo = 0u64;
        if self.tree_spans.len() > 64 {
            for &(lo, hi) in &self.tree_spans[64..] {
                self.tree.parse_into(&encoded[lo..hi], MAX_SYMBOLS)?;
            }
        }
        let mut current = usize::MAX;
        for b in 0..view.num_blocks() {
            let t = view.block_tree(b);
            if t != current {
                let (lo, hi) = self.tree_spans[t];
                self.tree.parse_into(&encoded[lo..hi], MAX_SYMBOLS)?;
                if t < 64 {
                    checked_lo |= 1u64 << t;
                }
                current = t;
            }
            if view.block_is_raw(b) {
                let start = b * view.block_size;
                let block_len = (view.len - start).min(view.block_size);
                out[start..start + block_len].copy_from_slice(&view.block_wire(b)[..block_len]);
            } else {
                decode_block_at(
                    &mut self.ws,
                    &self.tree,
                    b,
                    view.block_size,
                    view.len,
                    view.block_wire(b),
                    out,
                )?;
            }
        }
        for (t, &(lo, hi)) in self.tree_spans.iter().take(64).enumerate() {
            if (checked_lo >> t) & 1 == 0 {
                self.tree.parse_into(&encoded[lo..hi], MAX_SYMBOLS)?;
            }
        }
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

    /// Appends one bit per byte of `bytes01` (each `0` or `1`), xor-ed with `negate`.
    #[inline]
    pub(crate) fn push_bytes01(&mut self, bytes01: &[u8], negate: bool) {
        let mut i = 0usize;
        while self.acc_bits != 0 && i < bytes01.len() {
            self.push_bit((bytes01[i] != 0) ^ negate);
            i += 1;
        }
        let xor = if negate { !0u64 } else { 0 };
        let (chunks, tail) = bytes01[i..].as_chunks::<64>();
        let dst = &mut self.out[self.written..self.written + chunks.len() * 8];
        pack_bytes01_words(chunks, xor, dst.as_chunks_mut::<8>().0);
        self.written += chunks.len() * 8;
        for &b in tail {
            self.push_bit((b != 0) ^ negate);
        }
    }

    /// Appends `n` copies of `bit`.
    fn push_const(&mut self, mut n: usize, bit: bool) {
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
    /// histogram.
    pub fn encode(input: &[u8], opts: ByteOptions) -> Result<Self> {
        let block_size = opts.resolved_block_size()?;
        let max_depth = opts.resolved_max_depth()?;
        let mut seg_counts = Vec::new();
        let mut seg_lens = Vec::new();
        let mut seg_tree = Vec::new();
        let plan = plan_trees_with_scratch(
            input,
            opts,
            block_size,
            max_depth,
            &mut seg_counts,
            &mut seg_lens,
            &mut seg_tree,
        )?;
        Self::encode_with_plan(input, plan, opts)
    }

    /// Encodes `input` using a caller-supplied [`PivcoTree`] (for example, built from a sample
    /// histogram or [`PivcoTree::from_code_lens`]).
    pub fn encode_with_tree(input: &[u8], tree: PivcoTree, opts: ByteOptions) -> Result<Self> {
        Self::encode_with_plan(
            input,
            TreePlan {
                first_tree: tree,
                extra_trees: Vec::new(),
                block_trees: Vec::new(),
                raw_segs: Vec::new(),
                segment_blocks: 0,
            },
            opts,
        )
    }

    fn encode_with_plan(input: &[u8], plan: TreePlan, opts: ByteOptions) -> Result<Self> {
        let block_size = opts.resolved_block_size()?;
        let _ = opts.resolved_max_depth()?;
        let len = input.len();
        if len == 0 {
            let mut trees = Vec::with_capacity(1 + plan.extra_trees.len());
            trees.push(plan.first_tree);
            trees.extend(plan.extra_trees);
            return Ok(Self {
                len: 0,
                block_size,
                trees,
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
            block_size,
            &mut payload,
            |off| block_offsets.extend_from_slice(&off.to_le_bytes()),
        )?;

        let mut trees = Vec::with_capacity(1 + plan.extra_trees.len());
        trees.push(plan.first_tree);
        trees.extend(plan.extra_trees);
        Ok(Self {
            len,
            block_size,
            trees,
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

    /// The stream's first tree, which codes every block unless the stream is segmented.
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
        out.extend_from_slice(&self.block_offsets);
        out.extend_from_slice(&self.payload);
        Ok(out)
    }

    /// Deserializes and validates an [`EncodedBytes`] produced by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut spans = Vec::new();
        let view = ContainerView::parse(bytes, Some(&mut spans), &mut ())?;
        let mut trees = Vec::with_capacity(spans.len());
        for &(lo, hi) in &spans {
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
        let mut spans = Vec::new();
        let view = ContainerView::parse(container, Some(&mut spans), &mut ())?;
        trees.clear();
        trees.reserve(spans.len());
        for &(lo, hi) in &spans {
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
            if self.block_is_raw(b) {
                let start = b * self.block_size;
                let block_len = self.block_len(b);
                out[start..start + block_len].copy_from_slice(&self.block_payload(b)[..block_len]);
            } else {
                decode_block_at(
                    &mut ws,
                    self.block_tree(b),
                    b,
                    self.block_size,
                    self.len,
                    self.block_payload(b),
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
                    bits.push_bytes01(
                        ws.eval_spine_block(
                            &self.trees[t],
                            block_len,
                            pred,
                            self.block_payload(block_idx),
                        )?,
                        negate,
                    );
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

/// Stores `first_tree` inline so the common single-tree case allocates zero heap memory.
struct TreePlan {
    first_tree: PivcoTree,
    extra_trees: Vec<PivcoTree>,
    /// Little-endian `u16` tree index per block, or empty when there is one tree.
    block_trees: Vec<u8>,
    /// Per-segment hint: `true` when the chosen tree cannot beat 8 bits/byte on the segment so
    /// encoding can bypass straight to raw without running a wasted wavelet pass.
    raw_segs: Vec<bool>,
    segment_blocks: usize,
}

impl TreePlan {
    #[inline]
    fn tree_of(&self, block_idx: usize) -> &PivcoTree {
        let t = block_tree_index(&self.block_trees, block_idx);
        if t == 0 {
            &self.first_tree
        } else {
            &self.extra_trees[t - 1]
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

/// Populates `slot` for segment `chunk`: samples evenly spaced `192`-byte slices (`24 KiB` on
/// `>= 64 KiB` segments, `12 KiB` on `32..64 KiB` segments) when `chunk.len() >= 32_768`, scanning
/// `chunk` with the 256-bit SIMD unseen-byte detector so every byte present in `chunk` has a
/// non-zero count (falling back to exact [`accumulate_histogram`] if unseen bytes exceed `1 / 256`
/// of `chunk`).
fn populate_segment_counts(chunk: &[u8], slot: &mut [u64; MAX_SYMBOLS]) -> bool {
    if chunk.len() >= SEGMENT_SAMPLE_MIN_BYTES
        && let Some(active) = sample_histogram_stratified(chunk, slot)
    {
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
            if effective_effort != JointEffort::Plain {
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
                JointEffort::Plain,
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
        populate_segment_counts(input, &mut seg_counts[0]);
        return Ok(TreePlan {
            first_tree: build_segment(&seg_counts[0])?,
            extra_trees: Vec::new(),
            block_trees: Vec::new(),
            raw_segs: Vec::new(),
            segment_blocks: 0,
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
        if populate_segment_counts(chunk, slot) && s < 64 {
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
            let own_excess = total_excess
                .saturating_mul(count_sum)
                .checked_div(total_len)
                .unwrap_or(0);
            let mut best = 0usize;
            let mut best_bits = u64::MAX;
            for (t_idx, t_lens) in lens.iter().enumerate() {
                let b = coded_bits(counts, t_lens);
                if b < best_bits {
                    best_bits = b;
                    best = t_idx;
                }
            }
            if u16::try_from(1 + extra_trees.len()).is_ok()
                && best_bits > min_gain.saturating_add(own_excess)
                && best_bits.saturating_sub(entropy_bits_with_len(counts, count_sum))
                    > min_gain.saturating_add(own_excess)
            {
                let own = build_segment(counts)?;
                let own_lens = own.code_lens();
                let own_bits = coded_bits(counts, &own_lens);
                if own_bits.saturating_add(min_gain) < best_bits {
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
                raw_segs: Vec::new(),
                segment_blocks: 0,
            });
        }

        let num_blocks = input.len().div_ceil(block_size);
        let seg_wire_overhead_bits = 8 * (2 + extra_tree_bytes + 2 * num_blocks) as u64;
        if total_bits <= seg_coded_bits.saturating_add(seg_wire_overhead_bits) {
            extra_trees.clear();
            return Ok(TreePlan {
                first_tree: total_tree,
                extra_trees,
                block_trees: Vec::new(),
                raw_segs: Vec::new(),
                segment_blocks: 0,
            });
        }
        let block_trees = (0..num_blocks)
            .flat_map(|b| seg_tree[b / opts.segment_blocks].to_le_bytes())
            .collect();
        return Ok(TreePlan {
            first_tree: total_tree,
            extra_trees,
            block_trees,
            raw_segs: Vec::new(),
            segment_blocks: 0,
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
    // Pre-order flat tree is up to 257 bytes; single-leaf is 2 bytes; pre-order `!allow_flat` <= 511 B.
    let est_one_tree_bytes = if opts.allow_flat { 257usize } else { 320usize };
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
            raw_segs: Vec::new(),
            segment_blocks: 0,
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
            raw_segs: Vec::new(),
            segment_blocks: 0,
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
                raw_segs: Vec::new(),
                segment_blocks: 0,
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
        raw_segs: Vec::new(),
        segment_blocks: 0,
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

impl<'a> ContainerView<'a> {
    /// Parses and validates `bytes`, optionally writing the byte range of each of its trees into
    /// `spans` (the first tree first). The trees themselves are parsed by the caller. Each field
    /// read is reported to `trace`.
    pub(crate) fn parse(
        bytes: &'a [u8],
        mut spans: Option<&mut Vec<(usize, usize)>>,
        trace: &mut impl Trace,
    ) -> Result<Self> {
        if let Some(s) = spans.as_deref_mut() {
            s.clear();
        }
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
        if let Some(s) = spans.as_deref_mut() {
            s.push((tree_start, tree_end));
        }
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
                if let Some(s) = spans.as_deref_mut() {
                    s.push((pos, end));
                }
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
            block_trees,
            offsets,
            payload,
        })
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
    pub(crate) fn block_is_raw(&self, block_idx: usize) -> bool {
        (le_u32_at(self.offsets, block_idx + 1) & RAW_BLOCK_BIT) != 0
    }

    #[inline]
    pub(crate) fn block_wire(&self, block_idx: usize) -> &'a [u8] {
        &self.payload[self.offset(block_idx)..self.offset(block_idx + 1)]
    }
}

/// Decodes block `block_idx` of a stream of length `stream_len` into `out` (`out.len() >=
/// stream_len`).
///
/// A block with at least `MERGE_OVERREAD` bytes of `out` after it decodes in place. One without
/// that slack but with `MERGE_OVERREAD` bytes of `out` before it decodes in place shifted back by
/// the missing slack, then moves forward over the bytes it shifted into, which are saved and put
/// back. A single block (or early block) lacking both writes its root merge directly into
/// `out[start..start + block_len]` without copying `ws.root_syms -> out`.
fn decode_block_at(
    ws: &mut DecodeWorkspace,
    tree: &PivcoTree,
    block_idx: usize,
    block_size: usize,
    stream_len: usize,
    wire: &[u8],
    out: &mut [u8],
) -> Result<()> {
    let start = block_idx * block_size;
    let block_len = (stream_len - start).min(block_size);
    let shift = (start + block_len + MERGE_OVERREAD).saturating_sub(out.len());
    if shift == 0 {
        ws.decode_block_symbols_into(tree, block_len, wire, &mut out[start..])
    } else if shift <= start {
        let lo = start - shift;
        let mut saved = [0u8; MERGE_OVERREAD];
        saved[..shift].copy_from_slice(&out[lo..start]);
        let res = ws.decode_block_symbols_into(tree, block_len, wire, &mut out[lo..]);
        if res.is_ok() {
            out.copy_within(lo..lo + block_len, start);
        }
        out[lo..start].copy_from_slice(&saved[..shift]);
        res
    } else {
        ws.decode_block_symbols_exact(tree, block_len, wire, &mut out[start..start + block_len])
    }
}

/// Returns the decompressed length of a [`compress_bytes`] container.
///
/// The container's header, tree section and block offsets are validated first (without allocating),
/// so the returned length is at most [`MAX_BYTE_BLOCK_SIZE`] bytes per 4 bytes of `encoded`, and it
/// is safe to allocate an output buffer of that size for untrusted input.
pub fn decompressed_len(encoded: &[u8]) -> Result<usize> {
    Ok(ContainerView::parse(encoded, None, &mut ())?.len)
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
    let mut decoder = ByteDecoder::new();
    let view = ContainerView::parse(encoded, Some(&mut decoder.tree_spans), &mut ())?;
    let mut out = vec![0u8; view.len];
    decoder.decompress_view(encoded, &view, &mut out)?;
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
