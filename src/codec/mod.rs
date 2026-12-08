// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! The symbol codec: one block of leaf ranks in, one wavelet-tree payload out, and back. Shared by
//! the byte container and the integer codec; it knows nothing about what the symbols mean.

#![forbid(unsafe_code)]
#![expect(clippy::cast_possible_truncation)]

mod decode;
mod encode;
mod plan;
mod spine;

use alloc::vec;
use alloc::vec::Vec;

use num_traits::float::FloatCore;

pub(crate) use crate::bitmap_rans::estimate_node_bitmap_bits;
use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::error::pivco_err;
use crate::simd::MERGE_OVERREAD;
use crate::tree::ChildSpec;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;
use crate::wire::BitmapMarker;
pub(crate) use decode::decode_symbol_at_block;
pub(crate) use decode::decode_symbol_at_inner;
pub(crate) use decode::prefix_weight_sum;
pub(crate) use decode::skip_subtree;
pub(crate) use encode::encode_block_ranks;
pub(crate) use encode::encode_block_symbols_one_child;
pub(crate) use encode::encode_block_symbols_spine;
pub(crate) use encode::encode_block_symbols_two_children;
pub(crate) use encode::encode_two_leaf_block_trusted;
pub(crate) use plan::PlanOp;
pub(crate) use plan::decode_block_with_slices;
pub use spine::RankPredicate;
#[cfg(test)]
pub(crate) use spine::root_only_decision;

const _: () = assert!(crate::bytes::MAX_BYTE_BLOCK_SIZE <= u16::MAX as usize);

/// Maximum supported `log2(block_values)` (`2^13 = 8,192`).
pub const MAX_BLOCK_SHIFT: u8 = 13;

/// Maximum number of elements per block (`8,192`).
pub const MAX_BLOCK_VALUES: usize = 1 << MAX_BLOCK_SHIFT;

/// Maximum bytes in one block's bitmap (`32,768 / 8 = 4,096`).
pub(crate) const MAX_BM_BYTES: usize = crate::bytes::MAX_BYTE_BLOCK_SIZE / 8;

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
            let root_hdr_bits = if node_idx == 0 { 16usize } else { 0usize };

            let num_blocks = if total_rows > block_len {
                (total_rows as f64) / (block_len as f64)
            } else {
                1.0
            };
            let n_block =
                FloatCore::round(n_est / num_blocks).clamp(1.0, block_len as f64) as usize;
            let k_right_block = if k_right_sample == 0 {
                0
            } else if k_right_sample == n_sample {
                n_block
            } else {
                FloatCore::round(((k_right_sample as f64) * (n_block as f64)) / (n_sample as f64))
                    .clamp(1.0, n_block.saturating_sub(1).max(1) as f64) as usize
            };
            let bm_bits = ((root_hdr_bits
                + estimate_node_bitmap_bits(
                    n_block,
                    k_right_block,
                    usize::from(*tree_depth),
                    both_leaves,
                    pha_enabled,
                )) as f64)
                * num_blocks;

            let l_bits = match left_child {
                ChildSpec::Leaf(_) => 0.0,
                ChildSpec::Node(l_idx) => estimate_subtree_bits_scaled(
                    tree,
                    u16::from(*l_idx),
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
                    u16::from(*r_idx),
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

/// Validates and reads a `BitmapMarker::RawQuad` (`0x05`) node across `hdr[*hcur..]` and
/// `body[*bcur..]`, returning `(grandchildren, [n0, n1, n2, n3], [piv_l, piv_p, piv_r], plane0, plane1)`.
#[expect(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn read_raw_quad_planes<'a>(
    tree: &PivcoTree,
    piv_p: u8,
    left_child: ChildSpec,
    right_child: ChildSpec,
    hdr: &[u8],
    hcur: &mut usize,
    body: &'a [u8],
    bcur: &mut usize,
    len: usize,
) -> Result<([ChildSpec; 4], [usize; 4], [u8; 3], &'a [u8], &'a [u8])> {
    debug_assert_eq!(
        hdr.get(*hcur).copied(),
        Some(BitmapMarker::RawQuad.to_byte())
    );
    let (ChildSpec::Node(l_idx), ChildSpec::Node(r_idx)) = (left_child, right_child) else {
        return Err(pivco_err!(
            "PIVCO RawQuad marker requires two internal child nodes"
        ));
    };
    let (
        PivcoNode::Internal {
            pivot_rank: piv_l,
            left_child: c0,
            right_child: c1,
            ..
        },
        PivcoNode::Internal {
            pivot_rank: piv_r,
            left_child: c2,
            right_child: c3,
            ..
        },
    ) = (
        &tree.nodes[usize::from(l_idx)],
        &tree.nodes[usize::from(r_idx)],
    )
    else {
        return Err(pivco_err!(
            "PIVCO RawQuad marker requires two internal child nodes"
        ));
    };
    pivco_ensure!(*hcur + 7 <= hdr.len(), "Truncated PIVCO RawQuad header");
    let n1 = usize::from(u16::from_le_bytes([hdr[*hcur + 1], hdr[*hcur + 2]]));
    let n2 = usize::from(u16::from_le_bytes([hdr[*hcur + 3], hdr[*hcur + 4]]));
    let n3 = usize::from(u16::from_le_bytes([hdr[*hcur + 5], hdr[*hcur + 6]]));
    *hcur += 7;
    let n123 = n1 + n2 + n3;
    pivco_ensure!(
        n123 <= len,
        "PIVCO RawQuad counts ({n1}+{n2}+{n3}) exceed node length ({len})"
    );
    let n0 = len - n123;
    let nbytes = len.div_ceil(8);
    pivco_ensure!(
        *bcur + 2 * nbytes <= body.len(),
        "Truncated PIVCO RawQuad bitplanes ({} bytes)",
        2 * nbytes
    );
    let plane0 = &body[*bcur..*bcur + nbytes];
    let plane1 = &body[*bcur + nbytes..*bcur + 2 * nbytes];
    if len & 7 != 0 {
        pivco_ensure_eq!(
            plane0[nbytes - 1] >> (len & 7),
            0,
            "Non-zero PIVCO raw bitmap tail padding"
        );
        pivco_ensure_eq!(
            plane1[nbytes - 1] >> (len & 7),
            0,
            "Non-zero PIVCO raw bitmap tail padding"
        );
    }
    *bcur += 2 * nbytes;
    Ok((
        [*c0, *c1, *c2, *c3],
        [n0, n1, n2, n3],
        [*piv_l, piv_p, *piv_r],
        plane0,
        plane1,
    ))
}

/// Splits an internal-root block payload into `(node_headers, body)`, validating `hdr_len`,
/// `b0 = (2 + hdr_len + 3) & !3 <= wire.len()`, and zero header pad bytes `wire[2 + hdr_len..b0]`.
#[inline]
pub(crate) fn split_internal_block(wire: &[u8]) -> Result<(&[u8], &[u8])> {
    pivco_ensure!(
        wire.len() >= 2,
        "Truncated PIVCO internal block header ({} bytes)",
        wire.len()
    );
    let hdr_len = usize::from(u16::from_le_bytes([wire[0], wire[1]]));
    let hdr_end = 2 + hdr_len;
    let b0 = (hdr_end + 3) & !3;
    pivco_ensure!(
        b0 <= wire.len(),
        "Truncated PIVCO block node_headers (b0={b0} > wire_len={})",
        wire.len()
    );
    for &pad in &wire[hdr_end..b0] {
        pivco_ensure_eq!(pad, 0, "Non-zero PIVCO block header pad byte {pad:#04x}");
    }
    Ok((&wire[2..hdr_end], &wire[b0..]))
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

/// Bytes that hold every non-raw bitmap of one block: the nodes at each internal depth split the
/// block's values, so their bitmaps fit in `bm_stride` plus one rounding byte per node.
#[inline]
pub(crate) fn bitmap_arena_bytes(tree: &PivcoTree, bm_stride: usize) -> usize {
    usize::from(tree.max_internal_depth) * bm_stride + tree.nodes.len()
}

/// Headroom bytes reserved per symbol workspace half so `base + block_len` can shift by 512 bytes
/// whenever it would fall inside Apple Silicon's `[-64, +256)` 16 KiB page-boundary split band.
pub(crate) const PAGE_SPLIT_HEADROOM: usize = 512;

/// Returns `512` if `addr + block_len` lies within `[-64, +256)` of a 16 KiB page boundary, else `0`.
#[inline]
pub(crate) const fn page_split_shift(addr: usize, block_len: usize) -> usize {
    let end_rem = addr.wrapping_add(block_len) & 16_383;
    if end_rem.wrapping_add(64) & 16_383 < 320 {
        PAGE_SPLIT_HEADROOM
    } else {
        0
    }
}

/// Byte capacity required in `sym_arena` for one (`need_second == false`) or both (`true`)
/// page-shifted ping-pong halves of `block_len` symbols. On x86, trailing initialized slack
/// covers the largest 256-byte SIMD batch; kernels check actual capacities before full loads
/// and clamp the tail. Other targets retain a full-block guard for their bulk loops.
#[inline]
pub(crate) const fn sym_arena_bytes(block_len: usize, need_second: bool) -> usize {
    let one = block_len + MERGE_OVERREAD + PAGE_SPLIT_HEADROOM;
    let guard = if cfg!(target_arch = "x86_64") && block_len > 256 {
        256
    } else {
        block_len
    };
    (if need_second { 2 * one } else { one }) + guard
}

/// Grows a zero-initialized buffer to at least `needed` bytes in a single allocation.
#[inline]
pub(crate) fn grow_sym_arena(buf: &mut Vec<u8>, needed: usize) {
    if buf.len() < needed {
        if buf.is_empty() {
            *buf = vec![0u8; needed];
        } else {
            buf.resize(needed, 0);
        }
    }
}

/// L1-resident reusable in-place ping-pong scratch buffers for multi-block `pivco` decoding
/// and spine predicate pushdown.
///
/// Larger children decode in-place into `out`'s tail while smaller children ping-pong through
/// `scratch`, bounding both symbol buffers to `block_values + MERGE_OVERREAD` regardless of tree
/// alphabet width. Buffers are shifted away from 16 KiB page boundaries, and `bm_stack` is
/// allocated lazily only when non-raw bitmaps are decoded.
pub struct DecodeWorkspace {
    /// Page-shifted ping-pong symbol workspace (`root_syms` + optional `scratch`).
    pub(super) sym_arena: Vec<u8>,
    /// Bitmap scratch: per-level slots for spine walks, a bump arena for non-raw block bitmaps.
    pub(super) bm_stack: Vec<u8>,
    /// Byte stride of one bitmap level (`block_values.div_ceil(8)`).
    pub(super) bm_stride: usize,
    /// Reusable block plan buffer (`MAX_TREE_NODES` slots), lazily allocated on first internal root.
    pub(super) plan_ops: Vec<plan::PlanOp>,
}

impl DecodeWorkspace {
    /// Creates an empty [`DecodeWorkspace`] that performs zero heap allocations until needed.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            sym_arena: Vec::new(),
            bm_stack: Vec::new(),
            bm_stride: 0,
            plan_ops: Vec::new(),
        }
    }

    /// Allocates an L1-resident workspace sized tightly to `tree` and `block_values`.
    #[must_use]
    pub fn for_tree(tree: &PivcoTree, block_values: usize) -> Self {
        if block_values == 0 {
            return Self::empty();
        }
        let mut sym_arena = Vec::new();
        if tree.max_internal_depth > 0 {
            let has_vec_vec = tree.nodes.iter().any(|n| {
                matches!(
                    n,
                    PivcoNode::Internal {
                        left_child: ChildSpec::Node(_),
                        right_child: ChildSpec::Node(_),
                        ..
                    }
                )
            });
            grow_sym_arena(&mut sym_arena, sym_arena_bytes(block_values, has_vec_vec));
        }
        Self {
            sym_arena,
            bm_stack: Vec::new(),
            bm_stride: block_values.div_ceil(8),
            plan_ops: Vec::new(),
        }
    }

    /// Total heap bytes reserved across the ping-pong symbol and bitmap scratch buffers.
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        self.sym_arena.capacity() + self.bm_stack.capacity()
    }
}
