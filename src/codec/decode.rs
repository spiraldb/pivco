// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Zero-heap-allocation top-down point access: one symbol at a position, and weighted prefix sums
//! over a block (used by layers on top, such as the integer codec, to locate side data).

use core::mem::MaybeUninit;

use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::error::pivco_err;

use super::MAX_BM_BYTES;
use super::read_left_subtree_bytes;
use crate::bitmap_rans::NodeBitmap;
use crate::simd::popcount_bits;
use crate::tree::ChildSpec;
use crate::tree::NodeWeights;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;

/// Decodes a single symbol byte at `pos_in_block` inside an encoded wavelet-tree block via
/// top-down `O(depth)` traversal with zero heap allocation.
pub(crate) fn decode_symbol_at_block(
    tree: &PivcoTree,
    block_tree_bytes: &[u8],
    block_len: usize,
    pos_in_block: usize,
    bm_scratch: &mut [MaybeUninit<u8>],
) -> Result<u8> {
    pivco_ensure!(
        pos_in_block < block_len,
        "Pivco point access pos_in_block {pos_in_block} >= block_len {block_len}"
    );
    let (sym, _) = decode_symbol_at_inner(
        tree,
        block_tree_bytes,
        block_len,
        pos_in_block,
        bm_scratch,
        None,
    )?;
    Ok(sym)
}

// ============================================================================
// Zero-Heap-Alloc Top-Down `O(depth)` Point Access (`scalar_at`)
// ============================================================================

/// Inner top-down symbol walk sharing [`NodeBitmap`] validation and rank math.
pub(crate) fn decode_symbol_at_inner(
    tree: &PivcoTree,
    payload_bytes: &[u8],
    block_len: usize,
    pos_in_block: usize,
    bm_scratch: &mut [MaybeUninit<u8>],
    mut root_rans_cache: Option<(&mut [MaybeUninit<u8>; MAX_BM_BYTES], &mut usize, &mut usize)>,
) -> Result<(u8, bool)> {
    pivco_ensure!(
        pos_in_block < block_len,
        "Pivco point access pos_in_block {pos_in_block} >= block_len {block_len}"
    );
    let mut node_idx = 0u16;
    let mut len = block_len;
    let mut pos = pos_in_block;
    let mut cursor = 0usize;
    let mut frame_end = payload_bytes.len();
    let mut cached_root = false;

    loop {
        let frame = &payload_bytes[..frame_end];
        match &tree.nodes[usize::from(node_idx)] {
            PivcoNode::SingleLeaf { sym } => return Ok((*sym, cached_root)),
            PivcoNode::Flat { depth, base_rank } => {
                let c2s = tree.flat_c2s(*base_rank);
                let depth_usize = usize::from(*depth);
                let nbytes = (len * depth_usize).div_ceil(8);
                pivco_ensure!(
                    cursor
                        .checked_add(nbytes)
                        .is_some_and(|end| end <= frame_end),
                    "Truncated Pivco flat subtree ({nbytes} bytes)"
                );
                let packed = &frame[cursor..cursor + nbytes];
                let bit_pos = pos * depth_usize;
                let byte_idx = bit_pos >> 3;
                let bit_off = bit_pos & 7;
                let mut val = u32::from(packed[byte_idx]);
                if bit_off + depth_usize > 8 && byte_idx + 1 < packed.len() {
                    val |= u32::from(packed[byte_idx + 1]) << 8;
                }
                let code = ((val >> bit_off) & ((1u32 << depth_usize) - 1)) as usize;
                return Ok((c2s[code], cached_root));
            }
            PivcoNode::Internal {
                left_child,
                right_child,
                ..
            } => {
                let is_root = node_idx == 0;
                let bm = NodeBitmap::read(frame, &mut cursor, len, bm_scratch)?;
                let left_bytes = if matches!(left_child, ChildSpec::Node(_)) {
                    Some(read_left_subtree_bytes(frame, &mut cursor)?)
                } else {
                    None
                };

                if is_root
                    && matches!(bm, NodeBitmap::Scratch)
                    && let Some((cache_buf, after_cursor, cached_left_bytes)) =
                        root_rans_cache.take()
                {
                    let nbytes = len.div_ceil(8);
                    cache_buf[..nbytes].copy_from_slice(&bm_scratch[..nbytes]);
                    *after_cursor = cursor;
                    *cached_left_bytes = left_bytes.unwrap_or(0);
                    cached_root = true;
                }

                // SAFETY: `bm_scratch` was just initialized by `NodeBitmap::read` for `bm`.
                let (go_right, ones_before, total_ones) =
                    unsafe { bm.bit_and_ranks(bm_scratch, len, pos) };
                let k_left = len - total_ones;
                let left_end = if let Some(lb) = left_bytes {
                    if k_left == 0 {
                        pivco_ensure_eq!(
                            lb,
                            0,
                            "Empty left subtree must have 0 left_subtree_bytes"
                        );
                    } else {
                        pivco_ensure!(
                            lb > 0,
                            "Non-empty left subtree must have positive left_subtree_bytes"
                        );
                    }
                    cursor
                        .checked_add(lb)
                        .filter(|&end| end <= frame_end)
                        .ok_or_else(|| {
                            pivco_err!(
                                "Pivco left_subtree_bytes ({lb}) exceeds remaining subtree frame"
                            )
                        })?
                } else {
                    cursor
                };

                if go_right {
                    match right_child {
                        ChildSpec::Leaf(sym) => return Ok((*sym, cached_root)),
                        ChildSpec::Node(r_idx) => {
                            cursor = left_end;
                            pos = ones_before;
                            len = total_ones;
                            node_idx = *r_idx;
                        }
                    }
                } else {
                    match left_child {
                        ChildSpec::Leaf(sym) => return Ok((*sym, cached_root)),
                        ChildSpec::Node(l_idx) => {
                            frame_end = left_end;
                            pos -= ones_before;
                            len = k_left;
                            node_idx = *l_idx;
                        }
                    }
                }
            }
        }
    }
}

/// Computes `sum_{i = 0 .. prefix_len} weights.per_sym[sym_i]` inside `node_idx` with zero heap
/// allocation, pruning uniform-weight subtrees and jumping over skipped left subtrees in `O(1)`.
#[expect(clippy::too_many_arguments)]
pub(crate) fn prefix_weight_sum(
    tree: &PivcoTree,
    weights: &NodeWeights,
    node_idx: u16,
    len: usize,
    prefix_len: usize,
    cached_bm: Option<(&[u8], usize, usize)>,
    wire: &[u8],
    cursor: &mut usize,
    bm_scratch: &mut [MaybeUninit<u8>],
) -> Result<usize> {
    if len == 0 || prefix_len == 0 {
        return Ok(0);
    }
    if let Some(uniform_eb) = weights.uniform[usize::from(node_idx)] {
        return Ok(prefix_len * usize::from(uniform_eb));
    }

    match &tree.nodes[usize::from(node_idx)] {
        PivcoNode::SingleLeaf { sym } => {
            Ok(prefix_len * usize::from(weights.per_sym[usize::from(*sym)]))
        }
        PivcoNode::Flat { depth, base_rank } => {
            let c2s = tree.flat_c2s(*base_rank);
            let depth_usize = usize::from(*depth);
            let nbytes = (len * depth_usize).div_ceil(8);
            pivco_ensure!(
                *cursor + nbytes <= wire.len(),
                "Truncated Pivco flat subtree ({nbytes} bytes)"
            );
            let packed = &wire[*cursor..*cursor + nbytes];
            *cursor += nbytes;
            let mask = (1u32 << depth_usize) - 1;
            let mut sum = 0usize;
            for idx in 0..prefix_len {
                let bit_pos = idx * depth_usize;
                let byte_idx = bit_pos >> 3;
                let bit_off = bit_pos & 7;
                let mut val = u32::from(packed[byte_idx]);
                if bit_off + depth_usize > 8 && byte_idx + 1 < packed.len() {
                    val |= u32::from(packed[byte_idx + 1]) << 8;
                }
                let code = ((val >> bit_off) & mask) as usize;
                sum += usize::from(weights.per_sym[usize::from(c2s[code])]);
            }
            Ok(sum)
        }
        PivcoNode::Internal {
            left_child,
            right_child,
            ..
        } => {
            let (prefix_right, total_right, left_bytes) =
                if let Some((bm_slice, after_cursor, cached_left_bytes)) = cached_bm {
                    *cursor = after_cursor;
                    (
                        popcount_bits(bm_slice, prefix_len),
                        popcount_bits(bm_slice, len),
                        matches!(left_child, ChildSpec::Node(_)).then_some(cached_left_bytes),
                    )
                } else {
                    let bm = NodeBitmap::read(wire, cursor, len, bm_scratch)?;
                    let left_bytes = if matches!(left_child, ChildSpec::Node(_)) {
                        Some(read_left_subtree_bytes(wire, cursor)?)
                    } else {
                        None
                    };
                    // SAFETY: `bm_scratch` was just initialized by `NodeBitmap::read` for `bm`.
                    let (pr, tr) = unsafe { bm.rank1_and_count1(bm_scratch, len, prefix_len) };
                    (pr, tr, left_bytes)
                };

            let prefix_left = prefix_len - prefix_right;
            let k_left = len - total_right;
            let k_right = total_right;
            let right_start = if let Some(lb) = left_bytes {
                if k_left == 0 {
                    pivco_ensure_eq!(lb, 0, "Empty left subtree must have 0 left_subtree_bytes");
                } else {
                    pivco_ensure!(
                        lb > 0,
                        "Non-empty left subtree must have positive left_subtree_bytes"
                    );
                }
                (*cursor)
                    .checked_add(lb)
                    .filter(|&end| end <= wire.len())
                    .ok_or_else(|| {
                        pivco_err!(
                            "Pivco left_subtree_bytes ({lb}) exceeds remaining subtree frame"
                        )
                    })?
            } else {
                *cursor
            };

            let left_sum = match left_child {
                ChildSpec::Leaf(sym) => {
                    prefix_left * usize::from(weights.per_sym[usize::from(*sym)])
                }
                ChildSpec::Node(l_idx) => {
                    if k_left == 0 || prefix_left == 0 {
                        0
                    } else {
                        prefix_weight_sum(
                            tree,
                            weights,
                            *l_idx,
                            k_left,
                            prefix_left,
                            None,
                            &wire[..right_start],
                            cursor,
                            bm_scratch,
                        )?
                    }
                }
            };

            *cursor = right_start;

            let right_sum = match right_child {
                ChildSpec::Leaf(sym) => {
                    prefix_right * usize::from(weights.per_sym[usize::from(*sym)])
                }
                ChildSpec::Node(r_idx) => {
                    if k_right == 0 || prefix_right == 0 {
                        0
                    } else {
                        prefix_weight_sum(
                            tree,
                            weights,
                            *r_idx,
                            k_right,
                            prefix_right,
                            None,
                            wire,
                            cursor,
                            bm_scratch,
                        )?
                    }
                }
            };

            Ok(left_sum + right_sum)
        }
    }
}
