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

use crate::codec::DecodeWorkspace;
use crate::codec::RankPredicate;
use crate::codec::decode_symbol_at_block;
use crate::codec::encode_subtree;
use crate::codec::estimate_subtree_bits;
use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::error::pivco_err;
use crate::format::FormatFeatures;
use crate::simd::MERGE_OVERREAD;
use crate::simd::PARTITION_SLACK;
use crate::simd::map_bytes_lut;
use crate::simd::pack_64_bytes01;
use crate::tree::MAX_SYMBOLS;
use crate::tree::MAX_TREE_DEPTH;
use crate::tree::PivcoTree;
use crate::tree::PivcoTreeMode;
use crate::tree::histogram;
use crate::wire::ContainerHeader;

/// Default per-block byte count, matching `PIVCO_BLOCK_SIZE` in `pivco-huffman`:
/// `16,384` on Apple Silicon (`macos` + `aarch64`) and `32,768` on other targets.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub const DEFAULT_BYTE_BLOCK_SIZE: usize = 16_384;

/// Default per-block byte count, matching `PIVCO_BLOCK_SIZE` in `pivco-huffman`:
/// `16,384` on Apple Silicon (`macos` + `aarch64`) and `32,768` on other targets.
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub const DEFAULT_BYTE_BLOCK_SIZE: usize = 32_768;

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
        }
    }

    /// Order-preserving alphabet tree + adaptive skewed-bitmap coding (`OP-PHA` mode: enables
    /// direct `<` / `<=` / `>` / `>=` predicate pushdown on encoded byte blocks).
    #[must_use]
    pub const fn op_pha() -> Self {
        Self {
            tree_mode: PivcoTreeMode::OrderPreserving,
            pha_enabled: true,
            allow_flat: true,
            block_size: DEFAULT_BYTE_BLOCK_SIZE,
        }
    }

    /// Overrides `block_size` (`1..=MAX_BYTE_BLOCK_SIZE`, or `0` for [`DEFAULT_BYTE_BLOCK_SIZE`]).
    #[must_use]
    pub const fn with_block_size(mut self, block_size: usize) -> Self {
        self.block_size = block_size;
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
}

/// Reusable single-threaded block encoder for 256-symbol byte streams (analogous to
/// `pivco_encoder_t` in `pivco-huffman`).
///
/// Pre-allocates scratch arenas once and reuses them across [`Self::encode_block`] calls without
/// per-block heap allocations.
pub struct ByteEncoder {
    ranks_root: Vec<u8>,
    part_arena: Vec<u8>,
    bm_scratch: Vec<u8>,
    rans_words: Vec<u16>,
}

impl Default for ByteEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ByteEncoder {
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
            part_arena: vec![0u8; 2 * MAX_STACK_DEPTH * (cap + PARTITION_SLACK)],
            bm_scratch: vec![0u8; cap.div_ceil(8)],
            rans_words: Vec::with_capacity(cap / 16),
        }
    }

    fn ensure_capacity(&mut self, block_len: usize) {
        let needed_ranks = block_len + PARTITION_SLACK;
        if self.ranks_root.len() < needed_ranks {
            self.ranks_root.resize(needed_ranks, 0);
        }
        let needed_arena = 2 * MAX_STACK_DEPTH * (block_len + PARTITION_SLACK);
        if self.part_arena.len() < needed_arena {
            self.part_arena.resize(needed_arena, 0);
        }
        let needed_bm = block_len.div_ceil(8);
        if self.bm_scratch.len() < needed_bm {
            self.bm_scratch.resize(needed_bm, 0);
        }
    }

    /// Encodes `input` in `block_size` blocks, appending each block's bytes (padded to 4 bytes)
    /// to `out` and passing `on_offset` every block's start, and finally the end, relative to
    /// where `out` ended on entry.
    fn encode_payload(
        &mut self,
        tree: &PivcoTree,
        input: &[u8],
        pha_enabled: bool,
        block_size: usize,
        out: &mut Vec<u8>,
        mut on_offset: impl FnMut(u32),
    ) -> Result<()> {
        let base = out.len();
        let offset = |out: &Vec<u8>| {
            u32::try_from(out.len() - base)
                .map_err(|_| pivco_err!("Pivco byte payload exceeds 4 GiB u32 offset limit"))
        };
        for chunk in input.chunks(block_size) {
            on_offset(offset(out)?);
            self.encode_block(tree, chunk, pha_enabled, out)?;
            let pad = (4 - ((out.len() - base) & 3)) & 3;
            out.resize(out.len() + pad, 0);
        }
        on_offset(offset(out)?);
        Ok(())
    }

    /// Compresses `input` into a [`compress_bytes`] container appended to `out`, reusing this
    /// encoder's scratch buffers.
    ///
    /// The container is written in place: no intermediate payload buffer is built or copied.
    pub fn compress_into(
        &mut self,
        input: &[u8],
        opts: ByteOptions,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let block_size = opts.resolved_block_size()?;
        let len = input.len();
        let counts = histogram(input);
        let tree = PivcoTree::from_histogram(&counts, opts.tree_mode, opts.allow_flat);
        if len == 0 {
            out.extend_from_slice(&EncodedBytes::encode_with_tree(input, tree, opts)?.to_bytes()?);
            return Ok(());
        }
        let tree_bytes = tree.to_bytes();
        let header = ContainerHeader {
            // This container uses no format features yet.
            features: FormatFeatures::NONE,
            block_size: u16::try_from(block_size)
                .map_err(|_| pivco_err!("Pivco block_size exceeds u16::MAX"))?,
            len: len as u64,
            tree_len: u16::try_from(tree_bytes.len())
                .map_err(|_| pivco_err!("PivcoTree metadata exceeds u16::MAX"))?,
        };
        let num_offsets = len.div_ceil(block_size) + 1;
        out.reserve(
            ContainerHeader::BYTES
                + tree_bytes.len()
                + 4 * num_offsets
                + payload_capacity(len, block_size),
        );
        out.extend_from_slice(&header.to_bytes()?);
        out.extend_from_slice(&tree_bytes);
        let offsets_start = out.len();
        out.resize(offsets_start + 4 * num_offsets, 0);
        let mut offsets = Vec::with_capacity(num_offsets);
        self.encode_payload(&tree, input, opts.pha_enabled, block_size, out, |off| {
            offsets.push(off);
        })?;
        for (i, off) in offsets.iter().enumerate() {
            let p = offsets_start + 4 * i;
            out[p..p + 4].copy_from_slice(&off.to_le_bytes());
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
        let n = symbols.len();
        pivco_ensure!(
            (1..=MAX_BYTE_BLOCK_SIZE).contains(&n),
            "Pivco byte block length {n} must be in 1..={MAX_BYTE_BLOCK_SIZE}"
        );
        self.ensure_capacity(n);

        let lut = rank_lut(tree);
        let missing = map_bytes_lut(symbols, &lut, &mut self.ranks_root[..n]);
        // `0xFF` is a real rank only in a full 256-leaf tree, where every byte is present.
        if missing && tree.rank_to_sym().len() < MAX_SYMBOLS {
            let sym = symbols
                .iter()
                .copied()
                .find(|&b| tree.rank_of(b).is_none())
                .unwrap_or_default();
            return Err(pivco_err!("Byte {sym:#04x} is not present in PivcoTree"));
        }

        let origin = out.len();
        encode_subtree(
            tree,
            0,
            &self.ranks_root[..n],
            pha_enabled,
            &mut self.bm_scratch,
            &mut self.rans_words,
            &mut self.part_arena,
            out,
            origin,
        )
    }
}

/// Builds the byte-to-rank table for `tree`, with `0xFF` for bytes the tree lacks.
fn rank_lut(tree: &PivcoTree) -> [u8; MAX_SYMBOLS] {
    let mut lut = [0xFFu8; MAX_SYMBOLS];
    for (rank, &sym) in tree.rank_to_sym().iter().enumerate() {
        lut[usize::from(sym)] = rank as u8;
    }
    lut
}

/// Reusable single-threaded bottom-up SIMD block decoder for 256-symbol byte streams (analogous to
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
        Self::for_tree(&PivcoTree::single_symbol(0), 0)
    }

    /// Creates a new [`ByteDecoder`] pre-sized for `tree` and `max_block_len`.
    #[must_use]
    pub fn for_tree(tree: &PivcoTree, max_block_len: usize) -> Self {
        Self {
            ws: DecodeWorkspace::for_tree(tree, max_block_len.min(MAX_BYTE_BLOCK_SIZE)),
            tree: PivcoTree::single_symbol(0),
        }
    }

    /// Decompresses a [`compress_bytes`] container straight into `out`, returning the number of
    /// bytes written.
    ///
    /// Unlike [`decompress_bytes`], this neither copies the payload nor allocates once the
    /// decoder has warmed up, and each block's last merge writes directly into `out`. `out` must
    /// be at least [`decompressed_len`] bytes long.
    pub fn decompress_into(&mut self, encoded: &[u8], out: &mut [u8]) -> Result<usize> {
        let view = ContainerView::parse(encoded, &mut self.tree)?;
        pivco_ensure!(
            out.len() >= view.len,
            "Output buffer length {} < decompressed length {}",
            out.len(),
            view.len
        );
        decode_blocks_into(
            &mut self.ws,
            &self.tree,
            view.len,
            view.block_size,
            |b| view.block_wire(b),
            &mut out[..view.len],
        )?;
        Ok(view.len)
    }

    /// Decodes a single encoded block of `block_len` bytes into `out[..block_len]`.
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
        let decoded = self.decode_block_slice(tree, wire, block_len)?;
        out.copy_from_slice(decoded);
        Ok(())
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
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedBytes {
    len: usize,
    block_size: usize,
    tree: PivcoTree,
    block_offsets: Vec<u32>,
    payload: Vec<u8>,
}

impl EncodedBytes {
    /// Encodes `input` into a multi-block [`EncodedBytes`] using a tree fitted to `input`'s byte
    /// histogram.
    pub fn encode(input: &[u8], opts: ByteOptions) -> Result<Self> {
        let counts = histogram(input);
        let tree = PivcoTree::from_histogram(&counts, opts.tree_mode, opts.allow_flat);
        Self::encode_with_tree(input, tree, opts)
    }

    /// Encodes `input` using a caller-supplied [`PivcoTree`] (for example, built from a sample
    /// histogram or [`PivcoTree::from_code_lens`]).
    pub fn encode_with_tree(input: &[u8], tree: PivcoTree, opts: ByteOptions) -> Result<Self> {
        let block_size = opts.resolved_block_size()?;
        let len = input.len();
        if len == 0 {
            return Ok(Self {
                len: 0,
                block_size,
                tree,
                block_offsets: Vec::new(),
                payload: Vec::new(),
            });
        }

        let num_blocks = len.div_ceil(block_size);
        let mut block_offsets = Vec::with_capacity(num_blocks + 1);
        let mut payload = Vec::with_capacity(payload_capacity(len, block_size));
        let mut encoder = ByteEncoder::with_capacity(block_size.min(len));
        encoder.encode_payload(
            &tree,
            input,
            opts.pha_enabled,
            block_size,
            &mut payload,
            |off| block_offsets.push(off),
        )?;

        Ok(Self {
            len,
            block_size,
            tree,
            block_offsets,
            payload,
        })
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
        self.block_offsets.len().saturating_sub(1)
    }

    /// Shared wavelet tree used across all blocks.
    #[inline]
    #[must_use]
    pub const fn tree(&self) -> &PivcoTree {
        &self.tree
    }

    /// Raw 4-byte-aligned concatenated block payload bytes.
    #[inline]
    #[must_use]
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }

    /// Sentinel block byte offsets (`num_blocks + 1` entries) into [`Self::payload`].
    #[inline]
    #[must_use]
    pub fn block_offsets(&self) -> &[u32] {
        &self.block_offsets
    }

    /// Compressed payload size in bytes (excluding the tree and block offset table).
    #[inline]
    #[must_use]
    pub fn compressed_bytes(&self) -> usize {
        self.payload.len()
    }

    #[inline]
    fn block_len(&self, block_idx: usize) -> usize {
        let start = block_idx * self.block_size;
        (self.len - start).min(self.block_size)
    }

    #[inline]
    fn block_slice(&self, block_idx: usize) -> &[u8] {
        let lo = self.block_offsets[block_idx] as usize;
        let hi = self.block_offsets[block_idx + 1] as usize;
        &self.payload[lo..hi]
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
        let mut ws = DecodeWorkspace::for_tree(&self.tree, self.block_size.min(self.len));
        decode_blocks_into(
            &mut ws,
            &self.tree,
            self.len,
            self.block_size,
            |b| self.block_slice(b),
            out,
        )
    }

    /// Decodes only the blocks overlapping `start..end`, returning the sliced byte range.
    pub fn decode_range(&self, start: usize, end: usize) -> Result<Vec<u8>> {
        pivco_ensure!(
            start <= end && end <= self.len,
            "Pivco byte range {start}..{end} out of bounds for len {}",
            self.len
        );
        if start == end {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(end - start);
        let first_block = start / self.block_size;
        let last_block = (end - 1) / self.block_size;
        let mut decoder = ByteDecoder::for_tree(&self.tree, self.block_size.min(self.len));

        for block_idx in first_block..=last_block {
            let block_start = block_idx * self.block_size;
            let block_len = self.block_len(block_idx);
            let lo = start.saturating_sub(block_start);
            let hi = (end - block_start).min(block_len);
            let wire = self.block_slice(block_idx);
            let block_bytes = decoder.decode_block_slice(&self.tree, wire, block_len)?;
            out.extend_from_slice(&block_bytes[lo..hi]);
        }
        Ok(out)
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
        let wire = self.block_slice(block_idx);
        decode_symbol_at(&self.tree, wire, block_len, pos_in_block)
    }

    /// Evaluates `pred` across all bytes by walking only the `O(depth)` wavelet-tree spine of
    /// each block (never decoding sibling subtrees).
    ///
    /// Returns an LSB-first packed bitmask of length `self.len().div_ceil(8)` with trailing bits
    /// above `self.len()` cleared to zero.
    pub fn evaluate_predicate(&self, pred: BytePredicate) -> Result<Vec<u8>> {
        if self.len == 0 {
            return Ok(Vec::new());
        }
        let out_bytes = self.len.div_ceil(8);
        match resolve_byte_predicate(&self.tree, pred)? {
            ResolvedBytePred::Const(val) => {
                let mut out = vec![if val { 0xFF } else { 0x00 }; out_bytes];
                let rem = self.len & 7;
                if val
                    && rem != 0
                    && let Some(last) = out.last_mut()
                {
                    *last = (1u8 << rem) - 1;
                }
                Ok(out)
            }
            ResolvedBytePred::Spine { pred, negate } => {
                let mut ws = DecodeWorkspace::for_tree(&self.tree, self.block_size.min(self.len));
                let mut packed_out = Vec::with_capacity(out_bytes);
                let xor_u64 = if negate { !0u64 } else { 0u64 };
                let mut bit_acc = 0u64;
                let mut acc_bits = 0u32;

                for block_idx in 0..self.num_blocks() {
                    let block_len = self.block_len(block_idx);
                    let wire = self.block_slice(block_idx);
                    let slice01 = ws.eval_spine_block(&self.tree, block_len, pred, wire)?;
                    let mut i = 0usize;
                    if acc_bits != 0 {
                        let need = ((64 - acc_bits) as usize).min(slice01.len());
                        for &b in &slice01[..need] {
                            if (b != 0) ^ negate {
                                bit_acc |= 1u64 << acc_bits;
                            }
                            acc_bits += 1;
                        }
                        i = need;
                        if acc_bits == 64 {
                            packed_out.extend_from_slice(&bit_acc.to_le_bytes());
                            bit_acc = 0;
                            acc_bits = 0;
                        }
                    }
                    if acc_bits == 0 {
                        while i + 64 <= slice01.len() {
                            let w = pack_64_bytes01(&slice01[i..i + 64]) ^ xor_u64;
                            packed_out.extend_from_slice(&w.to_le_bytes());
                            i += 64;
                        }
                    }
                    while i < slice01.len() {
                        if (slice01[i] != 0) ^ negate {
                            bit_acc |= 1u64 << acc_bits;
                        }
                        acc_bits += 1;
                        i += 1;
                    }
                }
                if acc_bits > 0 {
                    let trailing_bytes = (acc_bits as usize).div_ceil(8);
                    packed_out.extend_from_slice(&bit_acc.to_le_bytes()[..trailing_bytes]);
                }
                Ok(packed_out)
            }
        }
    }

    /// Serializes this [`EncodedBytes`] into a self-contained binary representation.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let tree_bytes = self.tree.to_bytes();
        let tree_len = u16::try_from(tree_bytes.len())
            .map_err(|_| pivco_err!("PivcoTree metadata exceeds u16::MAX"))?;
        let block_size_u16 = u16::try_from(self.block_size)
            .map_err(|_| pivco_err!("Pivco block_size exceeds u16::MAX"))?;
        let offsets_bytes = self.block_offsets.len() * 4;
        let header = ContainerHeader {
            // This container uses no format features yet.
            features: FormatFeatures::NONE,
            block_size: block_size_u16,
            len: self.len as u64,
            tree_len,
        };
        let mut out = Vec::with_capacity(
            ContainerHeader::BYTES + tree_bytes.len() + offsets_bytes + self.payload.len(),
        );
        out.extend_from_slice(&header.to_bytes()?);
        out.extend_from_slice(&tree_bytes);
        for &off in &self.block_offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        out.extend_from_slice(&self.payload);
        Ok(out)
    }

    /// Deserializes and validates an [`EncodedBytes`] produced by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut tree = PivcoTree::single_symbol(0);
        let view = ContainerView::parse(bytes, &mut tree)?;
        let block_offsets = view
            .offsets
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        Ok(Self {
            len: view.len,
            block_size: view.block_size,
            tree,
            block_offsets,
            payload: view.payload.to_vec(),
        })
    }
}

/// A validated [`compress_bytes`] container that borrows its block offsets and payload.
struct ContainerView<'a> {
    len: usize,
    block_size: usize,
    /// `num_blocks + 1` little-endian `u32` offsets into `payload`, validated monotonic,
    /// 4-byte aligned, starting at `0` and ending at `payload.len()`.
    offsets: &'a [u8],
    payload: &'a [u8],
}

impl<'a> ContainerView<'a> {
    /// Parses and validates `bytes`, writing its tree into `tree`.
    fn parse(bytes: &'a [u8], tree: &mut PivcoTree) -> Result<Self> {
        let header = ContainerHeader::parse(bytes)?;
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
        tree.parse_into(&bytes[tree_start..tree_end], MAX_SYMBOLS)?;

        if len == 0 {
            pivco_ensure_eq!(
                tree_end,
                bytes.len(),
                "Empty Pivco byte container must not have trailing payload bytes"
            );
            return Ok(Self {
                len: 0,
                block_size,
                offsets: &[],
                payload: &[],
            });
        }

        let num_blocks = len.div_ceil(block_size);
        let num_offsets = num_blocks + 1;
        let offsets_bytes = num_offsets
            .checked_mul(4)
            .ok_or_else(|| pivco_err!("Pivco block_offsets byte length overflow"))?;
        let payload_start = tree_end
            .checked_add(offsets_bytes)
            .ok_or_else(|| pivco_err!("Pivco payload offset overflow"))?;
        pivco_ensure!(
            payload_start <= bytes.len(),
            "Truncated Pivco byte container block_offsets"
        );

        let offsets = &bytes[tree_end..payload_start];
        let payload = &bytes[payload_start..];
        let mut prev = 0u32;
        for (i, c) in offsets.as_chunks::<4>().0.iter().enumerate() {
            let off = u32::from_le_bytes(*c);
            if i == 0 {
                pivco_ensure_eq!(off, 0, "First Pivco block offset must be 0");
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
            prev = off;
        }
        pivco_ensure_eq!(
            prev as usize,
            payload.len(),
            "Pivco final block offset ({prev}) != payload length ({})",
            payload.len()
        );

        Ok(Self {
            len,
            block_size,
            offsets,
            payload,
        })
    }

    #[inline]
    fn offset(&self, i: usize) -> usize {
        let c = &self.offsets[4 * i..4 * i + 4];
        u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize
    }

    #[inline]
    fn block_wire(&self, block_idx: usize) -> &'a [u8] {
        &self.payload[self.offset(block_idx)..self.offset(block_idx + 1)]
    }
}

/// Decodes every block of a `len`-byte stream into `out` (`out.len() == len`).
///
/// Every block but the last has at least `MERGE_OVERREAD` bytes of `out` after it, so it
/// decodes in place. Only the last block goes through the workspace and is copied.
fn decode_blocks_into<'w>(
    ws: &mut DecodeWorkspace,
    tree: &PivcoTree,
    len: usize,
    block_size: usize,
    block_wire: impl Fn(usize) -> &'w [u8],
    out: &mut [u8],
) -> Result<()> {
    pivco_ensure_eq!(
        out.len(),
        len,
        "Output buffer length {} != encoded length {len}",
        out.len()
    );
    let mut start = 0usize;
    let mut block_idx = 0usize;
    while start < len {
        let block_len = (len - start).min(block_size);
        let wire = block_wire(block_idx);
        if start + block_len + MERGE_OVERREAD <= len {
            ws.decode_block_symbols_into(tree, block_len, wire, &mut out[start..])?;
        } else {
            let decoded = ws.decode_block_symbols(tree, block_len, wire)?;
            out[start..start + block_len].copy_from_slice(decoded);
        }
        start += block_len;
        block_idx += 1;
    }
    Ok(())
}

/// Returns the decompressed length recorded in a [`compress_bytes`] container header.
pub fn decompressed_len(encoded: &[u8]) -> Result<usize> {
    let header = ContainerHeader::parse(encoded)?;
    usize::try_from(header.len)
        .map_err(|_| pivco_err!("Pivco byte length {} exceeds usize", header.len))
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
    let block_size = opts.resolved_block_size()?;
    ByteEncoder::with_capacity(block_size.min(input.len())).compress_into(input, opts, out)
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
    ByteDecoder::new().decompress_into(encoded, &mut out)?;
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
    if total_len == 0 {
        return Ok((0, true));
    }

    let tree = PivcoTree::from_histogram(counts, opts.tree_mode, opts.allow_flat);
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
    let total_bits = FloatCore::ceil(tree_bits) as usize;
    Ok((total_bits, tree.is_order_preserving()))
}
