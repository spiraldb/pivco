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
//!   ([`ByteDecoder`]) using [`BYTE_BLOCK_SIZE`] (32,768 bytes) and a possibly shorter final block.
//! - Zero-heap-allocation `O(depth)` point access ([`decode_symbol_at`]) and direct spine-walking
//!   bitmap predicate pushdown ([`BytesView::evaluate_predicate`]).
//! - Self-contained multi-block container ([`EncodedBytes`], [`compress_bytes`],
//!   [`decompress_bytes`], and the zero-copy [`decompress_bytes_into`]).
//!
//! [`pivco-huffman`]: https://github.com/MarcinZukowski/pivco-huffman

mod container;
mod plan;
mod view;
use crate::codec::ByteBlock;
use crate::codec::DecodeWorkspace;
use crate::codec::MAX_BM_BYTES;
use crate::codec::MAX_STACK_DEPTH;
use crate::codec::decode_symbol_at_block;
use crate::codec::encode_block_ranks;
use crate::codec::encode_block_symbols_spine;
use crate::codec::encode_two_leaf_block_trusted;
use crate::codec::estimate_subtree_bits;
use crate::error::Error;
use crate::error::Result;
use crate::error::ensure_argument;
use crate::format::FormatVersion;
use crate::simd::Level;
use crate::simd::PARTITION_SLACK;
use crate::simd::all_bytes_eq;
use crate::simd::level;
use crate::simd::map_bytes_lut_bounded;
use crate::simd::map_bytes_lut_checked;
use crate::simd::map_bytes_lut_unchecked;
use crate::simd::try_encode_flat_root;
use crate::tree::ChildSpec;
use crate::tree::MAX_SYMBOLS;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;
use crate::tree::sample_histogram_stratified;
use crate::wire::BLOCK_OFFSET_MASK;
use crate::wire::ContainerHeader;
use crate::wire::RAW_BLOCK_BIT;
use alloc::vec;
use alloc::vec::Vec;
pub(crate) use container::ContainerView;
use container::{ENTRY_SIZE, TreePlanRef, decompress_raw_container, directory_size};
use core::mem::MaybeUninit;
use num_traits::float::FloatCore;
pub use plan::ByteOptions;
pub(crate) use plan::log2_f64;
use plan::{TreePlan, plan_trees};
pub use view::{BytePredicate, BytesView};

/// Bytes in every full block. Only the final block may be shorter.
pub const BYTE_BLOCK_SIZE: usize = 32_768;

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
    #[inline]
    pub(crate) const fn empty() -> Self {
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

    /// Creates a new [`ByteEncoder`] sized for [`BYTE_BLOCK_SIZE`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(BYTE_BLOCK_SIZE)
    }

    /// Creates a new [`ByteEncoder`] pre-allocated for blocks up to `max_block_len` bytes.
    #[must_use]
    pub fn with_capacity(max_block_len: usize) -> Self {
        let cap = max_block_len.clamp(1, BYTE_BLOCK_SIZE);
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
        pha_enabled: bool,
        trusted_symbols: bool,
        force_raw: impl Fn(usize) -> bool,
        bodies: &mut Vec<u8>,
    ) -> Result<()> {
        let directory_len = directory_size(input.len().div_ceil(BYTE_BLOCK_SIZE))?;
        self.headers.clear();
        self.offsets.clear();
        self.offsets
            .try_reserve(directory_len)
            .map_err(|_| Error::LimitExceeded("Pivco block directory too large".into()))?;
        self.offsets.resize(ENTRY_SIZE, 0);
        let base = bodies.len();
        for (i, chunk) in input.chunks(BYTE_BLOCK_SIZE).enumerate() {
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
            if header_end + body_end > BLOCK_OFFSET_MASK as usize {
                return Err(Error::LimitExceeded(
                    "Pivco byte payload exceeds 2 GiB offset limit".into(),
                ));
            }
            let entry = body_end as u32 | if raw { RAW_BLOCK_BIT } else { 0 };
            self.offsets
                .extend_from_slice(&(header_end as u32).to_le_bytes());
            self.offsets.extend_from_slice(&entry.to_le_bytes());
        }
        Ok(())
    }

    /// Compresses `input` into a [`compress_bytes`] container appended to `out`, reusing this
    /// encoder's scratch buffers.
    ///
    /// On error, `out` is truncated back to its original length.
    #[inline]
    pub fn compress_into(
        &mut self,
        input: &[u8],
        opts: ByteOptions,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        self.write_container(level(), input, opts, out)
    }

    pub(crate) fn fit_single(&mut self, input: &[u8], opts: ByteOptions) -> Result<PivcoTree> {
        let mut plan = plan_trees(
            level(),
            input,
            opts,
            opts.resolved_max_depth()?,
            &mut self.seg_hists,
        )?;
        opts.ensure_writable(plan.as_ref())?;
        Ok(plan.trees.swap_remove(0))
    }

    /// Fits a sampled tree for reuse. Set `cover_all_256` to include every byte.
    pub fn fit_tree(input: &[u8], opts: ByteOptions, cover_all_256: bool) -> Result<PivcoTree> {
        let lvl = level();
        let max_depth = opts.resolved_max_depth()?;
        let mut counts = [0u64; MAX_SYMBOLS];
        sample_histogram_stratified(lvl, input, &mut counts);
        if cover_all_256 {
            for c in &mut counts {
                *c = (*c).max(1);
            }
        }
        opts.fit_byte_tree(lvl, &counts, max_depth)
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
        let lvl = level();
        let _ = opts.resolved_max_depth()?;
        let plan = TreePlanRef {
            trees: core::slice::from_ref(tree),
            block_trees: &[],
        };
        opts.ensure_writable(plan)?;
        self.write_container_framed(
            lvl,
            input,
            plan,
            opts.pha_enabled,
            tree.has_all_256,
            |_| false,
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
        let max_depth = opts.resolved_max_depth()?;
        let plan = plan_trees(lvl, input, opts, max_depth, &mut self.seg_hists)?;
        opts.ensure_writable(plan.as_ref())?;
        self.write_container_framed(
            lvl,
            input,
            plan.as_ref(),
            opts.pha_enabled,
            true,
            |b| plan.block_force_raw(b),
            out,
        )
    }

    /// Writes a container into `out` (reserving header, writing `plan`'s first tree and
    /// optional segment section, 4-byte aligning `block_offsets`, and encoding every block).
    ///
    /// On error the output is restored to its original length.
    #[expect(clippy::too_many_arguments)]
    fn write_container_framed(
        &mut self,
        lvl: Level,
        input: &[u8],
        plan: TreePlanRef<'_>,
        pha_enabled: bool,
        trusted_symbols: bool,
        force_raw_of: impl Fn(usize) -> bool,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let len = input.len();
        let header_start = out.len();
        let res = (|| -> Result<()> {
            if input.is_empty() {
                return plan.write_prefix(len, out);
            }
            let directory_len = directory_size(len.div_ceil(BYTE_BLOCK_SIZE))?;
            out.try_reserve(
                ContainerHeader::BYTES
                    + 512 * plan.trees.len()
                    + plan.block_trees.len()
                    + directory_len
                    + payload_capacity(len),
            )
            .map_err(|_| Error::LimitExceeded("Pivco container too large".into()))?;
            plan.write_prefix(len, out)?;

            // Leave room to backfill the directory without moving the payload.
            let directory_start = out.len();
            let body_start = directory_start + directory_len;
            out.resize(body_start, 0);
            self.encode_payload(
                lvl,
                input,
                plan,
                pha_enabled,
                trusted_symbols,
                force_raw_of,
                out,
            )?;
            out[directory_start..body_start].copy_from_slice(&self.offsets);
            out.extend_from_slice(&self.headers);
            Ok(())
        })();
        if res.is_err() {
            out.truncate(header_start);
        }
        res
    }

    /// Encodes a single block of `symbols` (`1..=BYTE_BLOCK_SIZE`) under `tree`, appending
    /// node metadata to `headers` and a separately padded byte stream to `body`. Pass the
    /// appended spans to [`ByteDecoder::decode_block`] as a [`ByteBlock`].
    ///
    /// Returns an error if `symbols` is empty, exceeds [`BYTE_BLOCK_SIZE`], or contains a byte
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
        ensure_argument!(
            (1..=BYTE_BLOCK_SIZE).contains(&n),
            "Pivco byte block length {n} must be in 1..={BYTE_BLOCK_SIZE}"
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
                    return Err(Error::MissingSymbol { symbol: bad });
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
    Error::MissingSymbol { symbol: sym }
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
        if out.len() < view.len {
            return Err(Error::OutputLength {
                required: view.len,
                actual: out.len(),
            });
        }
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
                let start = b * BYTE_BLOCK_SIZE;
                let block_len = (view.len - start).min(BYTE_BLOCK_SIZE);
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
        if out.len() != block_len {
            return Err(Error::OutputLength {
                required: block_len,
                actual: out.len(),
            });
        }
        ensure_argument!(
            (1..=BYTE_BLOCK_SIZE).contains(&block_len),
            "Pivco byte block length {block_len} must be in 1..={BYTE_BLOCK_SIZE}"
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
        ensure_argument!(
            (1..=BYTE_BLOCK_SIZE).contains(&block_len),
            "Pivco byte block length {block_len} must be in 1..={BYTE_BLOCK_SIZE}"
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
    ensure_argument!(
        (1..=BYTE_BLOCK_SIZE).contains(&block_len),
        "Pivco byte block length {block_len} must be in 1..={BYTE_BLOCK_SIZE}"
    );
    ensure_argument!(
        pos < block_len,
        "Position {pos} outside block of {block_len} bytes"
    );
    let mut bm_scratch = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
    decode_symbol_at_block(lvl, tree, block, block_len, pos, &mut bm_scratch)
}

/// Independently owned buffers for a byte stream. A host can move these
/// allocations into its own storage with [`EncodedBytes::into_parts`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ByteParts {
    /// Decoded byte length.
    pub len: usize,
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
    pub fn encode_with_options(input: &[u8], opts: ByteOptions) -> Result<Self> {
        Self::encode_options_in(input, opts, ByteParts::default())
    }

    pub(crate) fn encode_options_in(
        input: &[u8],
        opts: ByteOptions,
        parts: ByteParts,
    ) -> Result<Self> {
        let lvl = level();
        let max_depth = opts.resolved_max_depth()?;
        let plan = plan_trees(lvl, input, opts, max_depth, &mut Vec::new())?;
        Self::encode_with_plan(lvl, input, plan, opts, true, parts)
    }

    /// Encodes `input` using a caller-supplied [`PivcoTree`] (for example, built from a sample
    /// histogram or [`PivcoTree::from_code_lens`]).
    pub fn encode_with_tree(input: &[u8], tree: PivcoTree, opts: ByteOptions) -> Result<Self> {
        let lvl = level();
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
            bodies.reserve(payload_capacity(len));
            encoder.encode_payload(
                lvl,
                input,
                plan.as_ref(),
                opts.pha_enabled,
                trusted_symbols,
                |b| plan.block_force_raw(b),
                &mut bodies,
            )?;
        }
        Ok(Self {
            parts: ByteParts {
                len,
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

    /// Returns the exact byte length that [`Self::to_bytes`] writes, without allocating.
    #[must_use]
    pub fn serialized_len(&self) -> usize {
        let plan = TreePlanRef {
            trees: &self.parts.trees,
            block_trees: &self.parts.block_trees,
        };
        plan.prefix_len(self.parts.len)
            + self.parts.offsets.len()
            + self.parts.headers.len()
            + self.parts.bodies.len()
    }

    /// Serializes this [`EncodedBytes`] into a self-contained binary representation.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let plan = TreePlanRef {
            trees: &self.parts.trees,
            block_trees: &self.parts.block_trees,
        };
        let mut out = Vec::with_capacity(self.serialized_len());
        plan.write_prefix(self.parts.len, &mut out)?;
        out.extend_from_slice(&self.parts.offsets);
        out.extend_from_slice(&self.parts.bodies);
        out.extend_from_slice(&self.parts.headers);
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
                block_trees: view.block_trees.to_vec(),
                offsets: view.offsets.to_vec(),
                headers: view.headers.to_vec(),
                bodies: view.bodies.to_vec(),
                trees,
            },
        })
    }
}

/// Decodes block `block_idx` of a stream of length `stream_len` into `out` (`out.len() >=
/// stream_len`).
///
/// Decode directly at the final offset, including the last block.
#[inline]
fn decode_block_at(
    lvl: Level,
    ws: &mut DecodeWorkspace,
    tree: &PivcoTree,
    block_idx: usize,
    stream_len: usize,
    wire: ByteBlock<'_>,
    out: &mut [u8],
) -> Result<()> {
    let start = block_idx * BYTE_BLOCK_SIZE;
    let block_len = (stream_len - start).min(BYTE_BLOCK_SIZE);
    if let Some(sym) = wire.constant_symbol(tree) {
        out[start..start + block_len].fill(sym);
        return Ok(());
    }
    ws.decode_block_symbols_into(lvl, tree, block_len, wire, &mut out[start..])
}

/// Returns the decompressed length of a [`compress_bytes`] container.
///
/// The container's header, tree section and block offsets are validated first (without allocating),
/// so the returned length is at most [`BYTE_BLOCK_SIZE`] bytes per 8 bytes of `encoded`, and it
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
fn payload_capacity(len: usize) -> usize {
    len.next_multiple_of(4) + len.min(BYTE_BLOCK_SIZE) / 4 + 64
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
    opts: ByteOptions,
) -> Result<(usize, bool)> {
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
    )?;
    let mut rank_counts = vec![0u64; tree.rank_to_sym().len()];
    let mut count_sum = 0u64;
    for (rank, &sym) in tree.rank_to_sym().iter().enumerate() {
        let c = counts[usize::from(sym)];
        rank_counts[rank] = c;
        count_sum = count_sum.saturating_add(c);
    }
    ensure_argument!(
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
        BYTE_BLOCK_SIZE,
        opts.pha_enabled,
    );
    let total_bits = FloatCore::ceil(tree_bits).min(usize::MAX as f64) as usize;
    Ok((total_bits, tree.is_order_preserving()))
}
