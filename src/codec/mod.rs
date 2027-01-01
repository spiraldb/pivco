// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! The symbol codec: one block of leaf ranks in, one wavelet-tree payload out, and back. It
//! knows nothing about what the symbols mean.

#![forbid(unsafe_code)]
mod bits;
mod decode;
mod encode;
mod node_wire;
mod plan;
mod spine;

use alloc::vec;
use alloc::vec::Vec;

use num_traits::float::FloatCore;

pub(crate) use bits::PackedBits;

pub(crate) use decode::decode_symbol_at_block;
pub(crate) use encode::MAX_STACK_DEPTH;
pub(crate) use encode::encode_block_ranks;
pub(crate) use encode::encode_block_symbols_spine;
pub(crate) use encode::encode_two_leaf_block_trusted;
#[cfg(feature = "gpu")]
pub(crate) use plan::trace_block_framing;
pub use spine::RankPredicate;

use crate::bitmap_rans::estimate_node_bitmap_bits;
use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::error::pivco_err;
use crate::simd::MERGE_OVERREAD;
use crate::tree::ChildSpec;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;
use crate::wire::BitmapMarker;

const _: () = assert!(crate::bytes::BYTE_BLOCK_SIZE <= u16::MAX as usize);

/// Maximum bytes in one block's bitmap (`32,768 / 8 = 4,096`).
pub(crate) const MAX_BM_BYTES: usize = crate::bytes::BYTE_BLOCK_SIZE / 8;

#[expect(clippy::too_many_arguments)]
pub(crate) fn estimate_subtree_bits(
    tree: &PivcoTree,
    node_idx: u16,
    lo_rank: usize,
    hi_rank: usize,
    rank_counts: &[u64],
    total_rows: usize,
    block_len: usize,
    pha_enabled: bool,
) -> f64 {
    let total_sample: u128 = rank_counts.iter().map(|&c| u128::from(c)).sum();
    if total_sample == 0 || total_rows == 0 {
        return 0.0;
    }
    let row_scale = (total_rows as f64) / (total_sample as f64);
    estimate_subtree_bits_scaled(
        tree,
        node_idx,
        lo_rank,
        hi_rank,
        rank_counts,
        total_rows,
        block_len,
        row_scale,
        pha_enabled,
    )
}

#[expect(clippy::too_many_arguments)]
fn estimate_subtree_bits_scaled(
    tree: &PivcoTree,
    node_idx: u16,
    lo_rank: usize,
    hi_rank: usize,
    rank_counts: &[u64],
    total_rows: usize,
    block_len: usize,
    row_scale: f64,
    pha_enabled: bool,
) -> f64 {
    let n_sample: u128 = rank_counts[lo_rank..hi_rank]
        .iter()
        .map(|&c| u128::from(c))
        .sum();
    if n_sample == 0 {
        return 0.0;
    }
    let n_est = (n_sample as f64) * row_scale;
    match &tree.nodes[usize::from(node_idx)] {
        PivcoNode::SingleLeaf { .. } => 0.0,
        PivcoNode::Flat { depth, .. } => n_est * f64::from(*depth),
        PivcoNode::Internal {
            tree_depth,
            pivot_rank,
            left_child,
            right_child,
        } => {
            let piv = usize::from(*pivot_rank);
            let k_left_sample: u128 = rank_counts[lo_rank..piv]
                .iter()
                .map(|&c| u128::from(c))
                .sum();
            let k_right_sample = n_sample - k_left_sample;
            let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                && matches!(right_child, ChildSpec::Leaf(_));
            let depth = usize::from(*tree_depth);

            let num_blocks = if total_rows > block_len {
                (total_rows as f64) / (block_len as f64)
            } else {
                1.0
            };
            let max_in_block = total_rows.min(block_len);
            let n_block =
                FloatCore::round(n_est / num_blocks).clamp(1.0, max_in_block as f64) as usize;
            let k_right_block = if k_right_sample == 0 {
                0
            } else if k_right_sample == n_sample {
                n_block
            } else {
                FloatCore::round(((k_right_sample as f64) / (n_sample as f64)) * (n_block as f64))
                    .clamp(1.0, n_block.saturating_sub(1).max(1) as f64) as usize
            };
            let bm_bits =
                estimate_node_bitmap_bits(n_block, k_right_block, depth, both_leaves, pha_enabled)
                    as f64
                    * num_blocks;

            let l_bits = match left_child {
                ChildSpec::Leaf(_) => 0.0,
                ChildSpec::Node(l_idx) => estimate_subtree_bits_scaled(
                    tree,
                    *l_idx,
                    lo_rank,
                    piv,
                    rank_counts,
                    total_rows,
                    block_len,
                    row_scale,
                    pha_enabled,
                ),
            };
            let r_bits = match right_child {
                ChildSpec::Leaf(_) => 0.0,
                ChildSpec::Node(r_idx) => estimate_subtree_bits_scaled(
                    tree,
                    *r_idx,
                    piv,
                    hi_rank,
                    rank_counts,
                    total_rows,
                    block_len,
                    row_scale,
                    pha_enabled,
                ),
            };
            bm_bits + l_bits + r_bits
        }
    }
}

/// The two borrowed spans of a byte block. A compressed block's headers describe its
/// bitmaps and counts. Its body contains the bitmap data and flat codes, padded to four
/// bytes. Raw blocks have empty headers and hold the original bytes in the body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteBlock<'a> {
    /// Node metadata in preorder, with no padding.
    pub headers: &'a [u8],
    /// Data for this block, including its zero tail padding.
    pub body: &'a [u8],
}

impl ByteBlock<'_> {
    /// Oldest reader that understands this block under the supplied tree.
    #[must_use]
    pub fn version(self, tree: &PivcoTree) -> crate::FormatVersion {
        if self.headers.first() == Some(&crate::unstable::BLOCK_TAG) {
            crate::FormatVersion::Unstable
        } else {
            tree.version()
        }
    }

    /// A bodyless block is constant when the root or the only visited child is a leaf.
    #[inline]
    pub(crate) fn constant_symbol(self, tree: &PivcoTree) -> Option<u8> {
        if !self.body.is_empty() {
            return None;
        }
        match (&tree.nodes[0], self.headers) {
            (PivcoNode::SingleLeaf { sym }, []) => Some(*sym),
            (
                PivcoNode::Internal {
                    left_child,
                    right_child,
                    ..
                },
                [tag],
            ) => match (BitmapMarker::from_byte(*tag).ok()?, left_child, right_child) {
                (BitmapMarker::AllZero, ChildSpec::Leaf(sym), _)
                | (BitmapMarker::AllOne, _, ChildSpec::Leaf(sym)) => Some(*sym),
                _ => None,
            },
            _ => None,
        }
    }

    #[inline]
    fn check_root(self, tree: &PivcoTree) -> Result<()> {
        pivco_ensure!(
            self.body.len().is_multiple_of(4),
            "Pivco block body must be 4-byte aligned"
        );
        pivco_ensure!(
            self.headers.is_empty() != matches!(tree.nodes[0], PivcoNode::Internal { .. }),
            "Pivco block headers disagree with root"
        );
        Ok(())
    }
}

/// Validates that `wire[used..]` has `< 4` trailing pad bytes and that every pad byte is `0`.
#[inline]
pub(super) fn verify_zero_tail_pad(wire: &[u8], used: usize) -> Result<()> {
    let trailing = wire.len().checked_sub(used).ok_or_else(|| {
        pivco_err!(
            "PIVCO block cursor {used} exceeds slice length {}",
            wire.len()
        )
    })?;
    pivco_ensure!(
        trailing < 4,
        "PIVCO block payload has unexpected trailing bytes ({trailing})"
    );
    for &pad in &wire[used..] {
        pivco_ensure_eq!(pad, 0, "Non-zero PIVCO block trailing pad byte {pad:#04x}");
    }
    Ok(())
}

/// Reads one little-endian `u16` from `hdr[*hcur..]` and advances `*hcur`.
#[inline]
pub(super) fn read_hdr_u16(hdr: &[u8], hcur: &mut usize) -> Result<u16> {
    let end = hcur
        .checked_add(2)
        .filter(|&e| e <= hdr.len())
        .ok_or_else(|| pivco_err!("Truncated PIVCO block node_headers u16"))?;
    let val = u16::from_le_bytes([hdr[*hcur], hdr[*hcur + 1]]);
    *hcur = end;
    Ok(val)
}

/// Reusable storage for decoding blocks and evaluating predicates. Numbered
/// formats share one allocation. Experimental flat codes can grow a second buffer.
/// Share the immutable view between workers, with one workspace per concurrent decode.
pub struct DecodeWorkspace {
    pub(super) scratch: Vec<u8>,
    flat: crate::unstable::FlatScratch,
}

// Stagger the two work areas to reduce cache conflicts.
pub(super) const ROOT_SYM_OFFSET: usize = 64 * 19;
pub(super) const SCRATCH_SYM_OFFSET: usize = 64 * 39;

/// Round the working address down within the reserved prefix. Recompute
/// after growth because Vec<u8> does not guarantee cache-line alignment.
#[inline]
pub(super) fn aligned_symbols(buf: &mut [u8], prefix: usize) -> &mut [u8] {
    debug_assert!(prefix >= 64 && prefix.is_multiple_of(64));
    let start = prefix - (buf.as_ptr().addr() & 63);
    &mut buf[start..]
}

#[inline]
const fn root_capacity(block_len: usize) -> usize {
    ROOT_SYM_OFFSET + block_len + MERGE_OVERREAD
}

#[inline]
pub(crate) const fn scratch_capacity(block_len: usize) -> usize {
    SCRATCH_SYM_OFFSET + block_len * 2 + MERGE_OVERREAD
}

impl Default for DecodeWorkspace {
    /// Preallocate symbol buffers for any tree at the standard 32 KiB block size.
    fn default() -> Self {
        Self::with_bytes(scratch_capacity(crate::BYTE_BLOCK_SIZE))
    }
}

impl DecodeWorkspace {
    /// Creates an empty workspace that allocates nothing until a decode grows it.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            scratch: Vec::new(),
            flat: crate::unstable::FlatScratch::new(),
        }
    }

    /// Reserves one allocation for this tree, omitting the second symbol region
    /// when no merge has two non-leaf children.
    #[must_use]
    pub fn for_tree(tree: &PivcoTree, block_values: usize) -> Self {
        let n = block_values.min(crate::BYTE_BLOCK_SIZE);
        if tree.has_vec_vec {
            Self::with_bytes(scratch_capacity(n))
        } else {
            Self::with_bytes(root_capacity(n))
        }
    }

    pub(crate) fn with_bytes(bytes: usize) -> Self {
        Self {
            scratch: vec![0; bytes],
            flat: crate::unstable::FlatScratch::new(),
        }
    }

    /// Heap bytes retained by the workspace, including any spare capacity.
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        self.scratch.capacity() + self.flat.allocated_bytes()
    }

    /// The standalone decoder keeps its segment index before the aligned symbols.
    #[inline]
    pub(crate) fn buffer(&mut self, bytes: usize) -> &mut [u8] {
        self.buffers(bytes).0
    }

    #[inline]
    fn buffers(&mut self, bytes: usize) -> (&mut [u8], &mut crate::unstable::FlatScratch) {
        if self.scratch.len() < bytes {
            self.scratch.resize(bytes, 0);
        }
        (&mut self.scratch[..bytes], &mut self.flat)
    }

    #[inline]
    fn root(&mut self, n: usize) -> &mut [u8] {
        aligned_symbols(self.buffer(root_capacity(n)), ROOT_SYM_OFFSET)
    }

    /// Both an exact-size final merge and a borrowed block need two padded
    /// symbol slices. Stagger the cache-line aligned starts within the same
    /// allocation used for direct merges.
    #[inline]
    fn symbols(
        &mut self,
        n: usize,
        pair: bool,
    ) -> (&mut [u8], &mut [u8], &mut crate::unstable::FlatScratch) {
        if !pair {
            let (buf, flat) = self.buffers(root_capacity(n));
            return (aligned_symbols(buf, ROOT_SYM_OFFSET), &mut [], flat);
        }
        let (buf, flat) = self.buffers(scratch_capacity(n));
        let (root, other) = buf.split_at_mut(root_capacity(n));
        (
            aligned_symbols(root, ROOT_SYM_OFFSET),
            aligned_symbols(other, SCRATCH_SYM_OFFSET - ROOT_SYM_OFFSET - MERGE_OVERREAD),
            flat,
        )
    }
}
