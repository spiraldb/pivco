// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Borrowed block access, decoded ranges and compressed predicates.
use super::container::{
    ContainerView, ENTRY_SIZE, TreePlanRef, block_at, block_tree_index, body_entry,
    directory_entries, directory_size, le_u32_at, validate_block_offsets,
};
use super::{BYTE_BLOCK_SIZE, ByteDecoder, decode_block_at};
use crate::codec::ByteBlock;
use crate::codec::DecodeWorkspace;
use crate::codec::MAX_BM_BYTES;
use crate::codec::PackedBits;
use crate::codec::RankPredicate;
use crate::codec::decode_symbol_at_block;
use crate::error::Error;
use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::format::FormatVersion;
use crate::simd::Level;
use crate::simd::level;
use crate::tree::PivcoTree;
use crate::wire::BLOCK_OFFSET_MASK;
use crate::wire::RAW_BLOCK_BIT;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

/// Byte comparison evaluated directly on a [`BytesView`] with [`BytesView::evaluate_predicate`].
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
            if !tree.is_order_preserving() {
                return Err(Error::UnorderedTree);
            }
            let split = rank_to_sym.partition_point(|&s| s < v);
            Ok(split_to_lt(split, rank_to_sym.len(), false))
        }
        BytePredicate::Lte(v) => {
            if !tree.is_order_preserving() {
                return Err(Error::UnorderedTree);
            }
            let split = rank_to_sym.partition_point(|&s| s <= v);
            Ok(split_to_lt(split, rank_to_sym.len(), false))
        }
        BytePredicate::Gt(v) => {
            if !tree.is_order_preserving() {
                return Err(Error::UnorderedTree);
            }
            let split = rank_to_sym.partition_point(|&s| s <= v);
            Ok(split_to_lt(split, rank_to_sym.len(), true))
        }
        BytePredicate::Gte(v) => {
            if !tree.is_order_preserving() {
                return Err(Error::UnorderedTree);
            }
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

/// A validated PIVCO byte stream that borrows its trees, directory, headers and bodies from buffers
/// its host owns, such as the separate buffers of a columnar array.
///
/// Borrow an owned stream with [`super::EncodedBytes::as_view`], build a view from parts with
/// [`Self::try_new`], or parse a standalone container with [`Self::parse`].
///
/// Block `b` covers bytes `b * BYTE_BLOCK_SIZE..min((b + 1) * BYTE_BLOCK_SIZE, len)` and its encoded
/// body and node headers are located through the directory. Offsets may span only part of
/// each buffer, so [`Self::slice_blocks`], or a host, can keep a run of blocks by slicing the
/// offsets (and block tree indices) alone, without copying or rewriting either stream.
#[derive(Clone, Copy, Debug)]
pub struct BytesView<'a> {
    pub(super) len: usize,
    pub(super) trees: &'a [PivcoTree],
    /// One little-endian `u16` index into `trees` per block, or empty when there is one tree.
    pub(super) block_trees: &'a [u8],
    /// Serialized directory, possibly a subrange of a larger column.
    pub(super) offsets: &'a [u8],
    pub(super) headers: &'a [u8],
    pub(super) bodies: &'a [u8],
}

impl<'a> BytesView<'a> {
    /// Pairs of header and body offsets, including the end sentinel. The high bit of
    /// a block's ending body offset marks uncompressed bytes.
    #[inline]
    #[must_use = "iterate over the offsets to read the block directory"]
    pub fn block_offsets(&self) -> impl ExactSizeIterator<Item = (u32, u32)> + Clone + '_ {
        directory_entries(self.offsets)
    }

    /// Combined size of the headers and bodies spanned by this view.
    #[must_use]
    pub fn compressed_bytes(&self) -> usize {
        if self.is_empty() {
            return 0;
        }
        let n = self.num_blocks();
        let headers = le_u32_at(self.offsets, 2 * n) - le_u32_at(self.offsets, 0);
        let bodies = (body_entry(self.offsets, n) & BLOCK_OFFSET_MASK)
            - (body_entry(self.offsets, 0) & BLOCK_OFFSET_MASK);
        (headers + bodies) as usize
    }

    /// Builds a view from whole encoded blocks. For a slice, offsets stay relative to
    /// their original buffers. Only the original final block can be short.
    ///
    /// - `trees`: the trees its blocks are coded with (at least one).
    /// - `block_trees`: one little-endian `u16` index into `trees` per block, or empty when every
    ///   block uses `trees[0]` ([`BytesView::block_trees_le`]).
    /// - `block_offsets`: `ceil(len / BYTE_BLOCK_SIZE) + 1` pairs of little-endian `u32` offsets
    ///   ([`BytesView::block_offsets_le`]); may be empty when `len == 0`.
    /// - `headers`: unpadded node headers ([`BytesView::headers`]).
    /// - `bodies`: block bodies ([`BytesView::bodies`]).
    ///
    /// Each offset is relative to its own buffer. The buffers may have unrelated
    /// addresses and alignments. Construction validates the directory once.
    ///
    /// # Errors
    /// Returns an error unless `trees` is nonempty, there is one directory entry per block plus a sentinel, body offsets are aligned,
    /// both offset sequences are non-decreasing, within their buffers and below the 2 GiB limit, and
    /// `block_trees` names an existing tree for every block. Reads check the encoded
    /// contents of each block as they decode it.
    pub fn try_new(
        len: usize,
        trees: &'a [PivcoTree],
        block_trees: &'a [u8],
        block_offsets: &'a [u8],
        headers: &'a [u8],
        bodies: &'a [u8],
    ) -> Result<Self> {
        pivco_ensure!(!trees.is_empty(), "Pivco byte stream has no trees");
        let num_blocks = len.div_ceil(BYTE_BLOCK_SIZE);
        if !(len == 0 && block_offsets.is_empty()) {
            let expected = directory_size(num_blocks)?;
            pivco_ensure_eq!(
                block_offsets.len(),
                expected,
                "Pivco block_offsets has {} bytes, expected {expected} for {num_blocks} blocks",
                block_offsets.len()
            );
            validate_block_offsets(block_offsets, headers, bodies, len, false)?;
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
            trees,
            block_trees,
            offsets: block_offsets,
            headers,
            bodies,
        })
    }

    /// Parses a [`crate::compress`] container into a view that borrows its block offsets and
    /// two streams, parsing its trees into `trees` (cleared first).
    pub fn parse(container: &'a [u8], trees: &'a mut Vec<PivcoTree>) -> Result<Self> {
        let view = ContainerView::parse(container, &mut ())?;
        trees.clear();
        trees.reserve(view.num_trees);
        for tree in view.trees() {
            trees.push(PivcoTree::from_bytes(tree)?);
        }
        Ok(Self::from_container(&view, trees))
    }

    // Only used inside the GPU planner. Decode-only trees omit the reverse
    // symbol map and encoder flags and must not escape as public views.
    #[cfg(feature = "gpu")]
    pub(crate) fn parse_for_gpu(
        container: &'a [u8],
        trees: &'a mut Vec<PivcoTree>,
    ) -> Result<Self> {
        let view = ContainerView::parse(container, &mut ())?;
        if trees.len() < view.num_trees {
            trees.resize_with(view.num_trees, || PivcoTree::single_symbol(0));
        }
        let active = &mut trees[..view.num_trees];
        for (tree, bytes) in active.iter_mut().zip(view.trees()) {
            tree.parse_for_decode_into(bytes)?;
        }
        Ok(Self::from_container(&view, active))
    }

    fn from_container(view: &ContainerView<'a>, trees: &'a [PivcoTree]) -> Self {
        Self {
            len: view.len,
            trees,
            block_trees: view.block_trees,
            offsets: view.offsets,
            headers: view.headers,
            bodies: view.bodies,
        }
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

    /// The serialized directory of little-endian offset pairs.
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
    /// use pivco::{EncodedBytes, FormatVersion, Strategy};
    ///
    /// let encoded = EncodedBytes::encode(b"banana", Strategy::Balanced)?;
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
        (self.len - block_idx * BYTE_BLOCK_SIZE).min(BYTE_BLOCK_SIZE)
    }

    /// Returns `true` if block `block_idx` (`< num_blocks`) is stored as raw uncompressed bytes.
    #[inline]
    #[must_use]
    pub fn block_is_raw(&self, block_idx: usize) -> bool {
        (body_entry(self.offsets, block_idx + 1) & RAW_BLOCK_BIT) != 0
    }

    /// Offset into the original node headers, including for a sliced view.
    #[cfg(feature = "gpu")]
    pub(crate) fn block_header_offset(&self, block_idx: usize) -> u32 {
        le_u32_at(self.offsets, 2 * block_idx)
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn block_tree_index(&self, block_idx: usize) -> usize {
        block_tree_index(self.block_trees, block_idx)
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
    /// byte `blocks.start * BYTE_BLOCK_SIZE + i` of `self`.
    ///
    /// # Errors
    /// Returns an error if `blocks` is not a range within `0..=num_blocks`.
    pub fn slice_blocks(&self, blocks: core::ops::Range<usize>) -> Result<Self> {
        let core::ops::Range { start, end } = blocks;
        if !(start <= end && end <= self.num_blocks()) {
            return Err(Error::InvalidArgument(alloc::format!(
                "Pivco block range {start}..{end} out of bounds for {} blocks",
                self.num_blocks()
            )));
        }
        if start == end {
            return Ok(Self {
                len: 0,
                offsets: &[],
                block_trees: &[],
                ..*self
            });
        }
        let len = (self.len - start * BYTE_BLOCK_SIZE).min((end - start) * BYTE_BLOCK_SIZE);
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
    /// different trees. It retains scratch buffers and grows them
    /// as needed. The view borrows the trees and compressed buffers. Each
    /// concurrent decode needs its own workspace.
    ///
    /// ```
    /// use pivco::{advanced::ByteOptions, DecodeWorkspace, EncodedBytes};
    ///
    /// let mut workspace = DecodeWorkspace::default();
    /// let mut out = Vec::new();
    /// for input in [b"abc".repeat(1024), b"xyzzy".repeat(1024)] {
    ///     let encoded = EncodedBytes::encode_with_options(&input, ByteOptions::ph())?;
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
        if out.len() != self.len {
            return Err(Error::OutputLength {
                required: self.len,
                actual: out.len(),
            });
        }
        for b in 0..self.num_blocks() {
            if self.block_is_raw(b) {
                let start = b * BYTE_BLOCK_SIZE;
                let block_len = self.block_len(b);
                out[start..start + block_len].copy_from_slice(&self.block(b).body[..block_len]);
            } else {
                decode_block_at(lvl, ws, self.block_tree(b), b, self.len, self.block(b), out)?;
            }
        }
        Ok(())
    }

    /// Decodes only the blocks overlapping `start..end`, returning the sliced byte range.
    pub fn decode_range(&self, start: usize, end: usize) -> Result<Vec<u8>> {
        if !(start <= end && end <= self.len) {
            return Err(Error::InvalidArgument(alloc::format!(
                "Pivco byte range {start}..{end} out of bounds for len {}",
                self.len
            )));
        }
        let mut out = vec![0u8; end - start];
        if start < end {
            let mut decoder = ByteDecoder::for_tree(self.tree(), BYTE_BLOCK_SIZE.min(self.len));
            self.decode_range_into(start, end, &mut decoder, &mut out)?;
        }
        Ok(out)
    }

    /// Decodes bytes `start..end` into `out[..end - start]` through a reusable `decoder`, without
    /// allocating once the decoder has grown to a full block.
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
        if !(start <= end && end <= self.len) {
            return Err(Error::InvalidArgument(alloc::format!(
                "Pivco byte range {start}..{end} out of bounds for len {}",
                self.len
            )));
        }
        if out.len() < end - start {
            return Err(Error::OutputLength {
                required: end - start,
                actual: out.len(),
            });
        }
        if start == end {
            return Ok(());
        }
        let lvl = level();
        if start == 0 && end == self.len {
            return self.decode_into_ws(lvl, &mut decoder.ws, &mut out[..end]);
        }
        let first_block = start / BYTE_BLOCK_SIZE;
        let last_block = (end - 1) / BYTE_BLOCK_SIZE;
        let mut w = 0usize;
        for block_idx in first_block..=last_block {
            let block_start = block_idx * BYTE_BLOCK_SIZE;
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
        if index >= self.len {
            return Err(Error::InvalidArgument(alloc::format!(
                "Pivco byte index {index} out of bounds for len {}",
                self.len
            )));
        }
        let block_idx = index / BYTE_BLOCK_SIZE;
        let pos_in_block = index % BYTE_BLOCK_SIZE;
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
    /// has grown to a full block.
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
        if out.len() < out_bytes {
            return Err(Error::OutputLength {
                required: out_bytes,
                actual: out.len(),
            });
        }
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
