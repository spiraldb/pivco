// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Zero-heap-allocation top-down point access: one symbol at a position, subtree skipping across
//! `node_headers` + `body`, and weighted prefix sums over a block.

use core::mem::MaybeUninit;

use crate::error::Result;
use crate::error::pivco_bail;
use crate::error::pivco_ensure;
use crate::error::pivco_err;
use crate::simd::popcount_bits;
use crate::tree::ChildSpec;
use crate::tree::NodeWeights;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;
use crate::wire::BitmapMarker;

use super::MAX_BM_BYTES;
use super::split_internal_block;
use super::verify_zero_tail_pad;

/// Optional root-bitmap cache `(bm_buf, after_hcur, after_bcur, cached_n_right)` for callers that
/// follow a root decode with [`prefix_weight_sum`].
pub(crate) type RootBmCache<'a> = (
    &'a mut [MaybeUninit<u8>; MAX_BM_BYTES],
    &'a mut usize,
    &'a mut usize,
    &'a mut usize,
);

/// Advances `hcur` and `bcur` past `root_idx` receiving `root_n` values without reading any
/// skipped bitmaps in `body`, using a fixed non-recursive stack.
pub(super) fn skip_subtree(
    tree: &PivcoTree,
    root_idx: u16,
    root_n: usize,
    hdr: &[u8],
    hcur: &mut usize,
    body_len: usize,
    bcur: &mut usize,
) -> Result<()> {
    if root_n == 0 {
        return Ok(());
    }
    let mut stack = [(0u16, 0usize); 16];
    stack[0] = (root_idx, root_n);
    let mut sp = 1usize;

    while sp > 0 {
        sp -= 1;
        let (node_idx, n) = stack[sp];
        if n == 0 {
            continue;
        }
        match &tree.nodes[usize::from(node_idx)] {
            PivcoNode::SingleLeaf { .. } => {}
            PivcoNode::Flat { depth, .. } => {
                let nbytes = (n * usize::from(*depth)).div_ceil(8);
                *bcur = bcur
                    .checked_add(nbytes)
                    .filter(|&end| end <= body_len)
                    .ok_or_else(|| {
                        pivco_err!("Truncated PIVCO skipped flat subtree ({nbytes} bytes)")
                    })?;
            }
            PivcoNode::Internal {
                left_child,
                right_child,
                ..
            } => {
                pivco_ensure!(*hcur < hdr.len(), "Truncated PIVCO node_headers in skip");
                let marker_byte = hdr[*hcur];
                let marker = BitmapMarker::from_byte(marker_byte)?;
                *hcur += 1;
                match marker {
                    BitmapMarker::AllZero => {
                        if let ChildSpec::Node(l_idx) = *left_child {
                            pivco_ensure!(sp < stack.len(), "PIVCO skip_subtree stack overflow");
                            stack[sp] = (l_idx, n);
                            sp += 1;
                        }
                    }
                    BitmapMarker::AllOne => {
                        if let ChildSpec::Node(r_idx) = *right_child {
                            pivco_ensure!(sp < stack.len(), "PIVCO skip_subtree stack overflow");
                            stack[sp] = (r_idx, n);
                            sp += 1;
                        }
                    }
                    BitmapMarker::SparseOnes
                    | BitmapMarker::SparseZeros
                    | BitmapMarker::Rans { .. } => {
                        pivco_bail!(
                            "PIVCO skewed bitmap marker {marker_byte:#04x} is not supported without PHA"
                        );
                    }
                    BitmapMarker::Raw => {
                        let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                            && matches!(right_child, ChildSpec::Leaf(_));
                        let k_right = if both_leaves {
                            0
                        } else {
                            pivco_ensure!(
                                hcur.checked_add(2).is_some_and(|end| end <= hdr.len()),
                                "Truncated PIVCO node_headers n_right in skip"
                            );
                            let kr = usize::from(u16::from_le_bytes([hdr[*hcur], hdr[*hcur + 1]]));
                            *hcur += 2;
                            pivco_ensure!(
                                kr <= n,
                                "PIVCO n_right ({kr}) exceeds node length ({n}) in skip"
                            );
                            kr
                        };
                        let nbytes = n.div_ceil(8);
                        *bcur = bcur
                            .checked_add(nbytes)
                            .filter(|&end| end <= body_len)
                            .ok_or_else(|| {
                                pivco_err!("Truncated PIVCO skipped raw bitmap ({nbytes} bytes)")
                            })?;
                        if !both_leaves {
                            let k_left = n - k_right;
                            // Push right before left so left is popped first (DFS pre-order).
                            if k_right > 0
                                && let ChildSpec::Node(r_idx) = *right_child
                            {
                                pivco_ensure!(
                                    sp < stack.len(),
                                    "PIVCO skip_subtree stack overflow"
                                );
                                stack[sp] = (r_idx, k_right);
                                sp += 1;
                            }
                            if k_left > 0
                                && let ChildSpec::Node(l_idx) = *left_child
                            {
                                pivco_ensure!(
                                    sp < stack.len(),
                                    "PIVCO skip_subtree stack overflow"
                                );
                                stack[sp] = (l_idx, k_left);
                                sp += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[inline]
fn decode_flat_at(packed: &[u8], depth_usize: usize, pos: usize, c2s: &[u8; 256]) -> u8 {
    let bit_pos = pos * depth_usize;
    let byte_idx = bit_pos >> 3;
    let bit_off = bit_pos & 7;
    let mut val = u32::from(packed[byte_idx]);
    if bit_off + depth_usize > 8 && byte_idx + 1 < packed.len() {
        val |= u32::from(packed[byte_idx + 1]) << 8;
    }
    let code = ((val >> bit_off) & ((1u32 << depth_usize) - 1)) as usize;
    c2s[code]
}

/// Decodes a single symbol byte at `pos_in_block` inside an encoded wavelet-tree block via
/// top-down `O(depth)` traversal with zero heap allocation.
pub(crate) fn decode_symbol_at_block(
    tree: &PivcoTree,
    block_tree_bytes: &[u8],
    block_len: usize,
    pos_in_block: usize,
    bm_scratch: &mut [MaybeUninit<u8>],
) -> Result<u8> {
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

/// Inner top-down symbol walk over an encoded block payload.
pub(crate) fn decode_symbol_at_inner(
    tree: &PivcoTree,
    payload_bytes: &[u8],
    block_len: usize,
    pos_in_block: usize,
    _bm_scratch: &mut [MaybeUninit<u8>],
    _root_rans_cache: Option<RootBmCache<'_>>,
) -> Result<(u8, bool)> {
    pivco_ensure!(
        pos_in_block < block_len,
        "Pivco point access pos_in_block {pos_in_block} >= block_len {block_len}"
    );

    match &tree.nodes[0] {
        PivcoNode::SingleLeaf { sym } => {
            verify_zero_tail_pad(payload_bytes, 0)?;
            return Ok((*sym, false));
        }
        PivcoNode::Flat { depth, base_rank } => {
            let depth_usize = usize::from(*depth);
            let nbytes = (block_len * depth_usize).div_ceil(8);
            pivco_ensure!(
                nbytes <= payload_bytes.len(),
                "Truncated PIVCO flat root ({nbytes} bytes)"
            );
            verify_zero_tail_pad(payload_bytes, nbytes)?;
            let c2s = tree.flat_c2s(*base_rank);
            return Ok((
                decode_flat_at(&payload_bytes[..nbytes], depth_usize, pos_in_block, c2s),
                false,
            ));
        }
        PivcoNode::Internal { .. } => {}
    }

    let (hdr, body) = split_internal_block(payload_bytes)?;
    let mut node_idx = 0u16;
    let mut len = block_len;
    let mut pos = pos_in_block;
    let mut hcur = 0usize;
    let mut bcur = 0usize;

    loop {
        pivco_ensure!(
            pos < len,
            "PIVCO point access pos {pos} >= node length {len}"
        );
        match &tree.nodes[usize::from(node_idx)] {
            PivcoNode::SingleLeaf { sym } => return Ok((*sym, false)),
            PivcoNode::Flat { depth, base_rank } => {
                let depth_usize = usize::from(*depth);
                let nbytes = (len * depth_usize).div_ceil(8);
                let end = bcur
                    .checked_add(nbytes)
                    .filter(|&e| e <= body.len())
                    .ok_or_else(|| pivco_err!("Truncated PIVCO flat subtree ({nbytes} bytes)"))?;
                let c2s = tree.flat_c2s(*base_rank);
                return Ok((
                    decode_flat_at(&body[bcur..end], depth_usize, pos, c2s),
                    false,
                ));
            }
            PivcoNode::Internal {
                left_child,
                right_child,
                ..
            } => {
                pivco_ensure!(hcur < hdr.len(), "Truncated PIVCO block node_headers");
                let marker_byte = hdr[hcur];
                let marker = BitmapMarker::from_byte(marker_byte)?;
                hcur += 1;

                match marker {
                    BitmapMarker::AllZero => match *left_child {
                        ChildSpec::Leaf(sym) => return Ok((sym, false)),
                        ChildSpec::Node(l_idx) => node_idx = l_idx,
                    },
                    BitmapMarker::AllOne => match *right_child {
                        ChildSpec::Leaf(sym) => return Ok((sym, false)),
                        ChildSpec::Node(r_idx) => node_idx = r_idx,
                    },
                    BitmapMarker::SparseOnes
                    | BitmapMarker::SparseZeros
                    | BitmapMarker::Rans { .. } => {
                        pivco_bail!(
                            "PIVCO skewed bitmap marker {marker_byte:#04x} is not supported without PHA"
                        );
                    }
                    BitmapMarker::Raw => {
                        let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                            && matches!(right_child, ChildSpec::Leaf(_));
                        let nbytes = len.div_ceil(8);
                        if both_leaves {
                            let (ChildSpec::Leaf(l_sym), ChildSpec::Leaf(r_sym)) =
                                (*left_child, *right_child)
                            else {
                                unreachable!("both_leaves implies two leaf children");
                            };
                            let end = bcur
                                .checked_add(nbytes)
                                .filter(|&e| e <= body.len())
                                .ok_or_else(|| {
                                    pivco_err!("Truncated PIVCO raw bitmap ({nbytes} bytes)")
                                })?;
                            let bm = &body[bcur..end];
                            let bit = (bm[pos >> 3] >> (pos & 7)) & 1;
                            return Ok((if bit != 0 { r_sym } else { l_sym }, false));
                        }

                        pivco_ensure!(
                            hcur.checked_add(2).is_some_and(|end| end <= hdr.len()),
                            "Truncated PIVCO node_headers n_right"
                        );
                        let n_right = usize::from(u16::from_le_bytes([hdr[hcur], hdr[hcur + 1]]));
                        hcur += 2;
                        pivco_ensure!(
                            n_right <= len,
                            "PIVCO node n_right ({n_right}) exceeds node length ({len})"
                        );
                        let n_left = len - n_right;

                        let end = bcur
                            .checked_add(nbytes)
                            .filter(|&e| e <= body.len())
                            .ok_or_else(|| {
                                pivco_err!("Truncated PIVCO raw bitmap ({nbytes} bytes)")
                            })?;
                        let bm = &body[bcur..end];
                        bcur = end;

                        let bit = (bm[pos >> 3] >> (pos & 7)) & 1;
                        let ones_before = popcount_bits(bm, pos);
                        if bit == 0 {
                            let left_pos = pos - ones_before;
                            pivco_ensure!(
                                ones_before <= n_right && left_pos < n_left,
                                "Corrupt PIVCO bitmap rank at pos {pos} (ones_before={ones_before}, n_right={n_right}, n_left={n_left})"
                            );
                            match *left_child {
                                ChildSpec::Leaf(sym) => return Ok((sym, false)),
                                ChildSpec::Node(l_idx) => {
                                    pos = left_pos;
                                    len = n_left;
                                    node_idx = l_idx;
                                }
                            }
                        } else {
                            let zeros_before = pos - ones_before;
                            pivco_ensure!(
                                ones_before < n_right && zeros_before <= n_left,
                                "Corrupt PIVCO bitmap rank at pos {pos} (ones_before={ones_before}, n_right={n_right}, n_left={n_left})"
                            );
                            if n_left > 0
                                && let ChildSpec::Node(l_idx) = *left_child
                            {
                                skip_subtree(
                                    tree,
                                    l_idx,
                                    n_left,
                                    hdr,
                                    &mut hcur,
                                    body.len(),
                                    &mut bcur,
                                )?;
                            }
                            match *right_child {
                                ChildSpec::Leaf(sym) => return Ok((sym, false)),
                                ChildSpec::Node(r_idx) => {
                                    pos = ones_before;
                                    len = n_right;
                                    node_idx = r_idx;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Computes `sum_{i = 0 .. prefix_len} weights.per_sym[sym_i]` over an encoded block payload with
/// zero heap allocation, pruning uniform-weight subtrees and skipping left subtrees via
/// `node_headers`.
pub(crate) fn prefix_weight_sum(
    tree: &PivcoTree,
    weights: &NodeWeights,
    block_len: usize,
    prefix_len: usize,
    cached_root_bm: Option<(&[u8], usize, usize, usize)>,
    payload_bytes: &[u8],
    _bm_scratch: &mut [MaybeUninit<u8>],
) -> Result<usize> {
    pivco_ensure!(
        prefix_len <= block_len,
        "PIVCO prefix_len {prefix_len} > block_len {block_len}"
    );
    if block_len == 0 {
        verify_zero_tail_pad(payload_bytes, 0)?;
        return Ok(0);
    }

    match &tree.nodes[0] {
        PivcoNode::SingleLeaf { sym } => {
            verify_zero_tail_pad(payload_bytes, 0)?;
            return Ok(prefix_len * usize::from(weights.per_sym[usize::from(*sym)]));
        }
        PivcoNode::Flat { depth, base_rank } => {
            let depth_usize = usize::from(*depth);
            let nbytes = (block_len * depth_usize).div_ceil(8);
            pivco_ensure!(
                nbytes <= payload_bytes.len(),
                "Truncated PIVCO flat root ({nbytes} bytes)"
            );
            verify_zero_tail_pad(payload_bytes, nbytes)?;
            if prefix_len == 0 {
                return Ok(0);
            }
            if let Some(uniform_eb) = weights.uniform[0] {
                return Ok(prefix_len * usize::from(uniform_eb));
            }
            let c2s = tree.flat_c2s(*base_rank);
            let packed = &payload_bytes[..nbytes];
            let mut sum = 0usize;
            for idx in 0..prefix_len {
                let sym = decode_flat_at(packed, depth_usize, idx, c2s);
                sum += usize::from(weights.per_sym[usize::from(sym)]);
            }
            return Ok(sum);
        }
        PivcoNode::Internal { .. } => {}
    }

    let (hdr, body) = split_internal_block(payload_bytes)?;
    if prefix_len == 0 {
        return Ok(0);
    }
    let mut hcur = 0usize;
    let mut bcur = 0usize;
    prefix_weight_sum_node(
        tree,
        weights,
        0,
        block_len,
        prefix_len,
        cached_root_bm,
        hdr,
        &mut hcur,
        body,
        &mut bcur,
        false,
    )
}

#[expect(clippy::too_many_arguments)]
fn prefix_weight_sum_node(
    tree: &PivcoTree,
    weights: &NodeWeights,
    node_idx: u16,
    len: usize,
    prefix_len: usize,
    cached_bm: Option<(&[u8], usize, usize, usize)>,
    hdr: &[u8],
    hcur: &mut usize,
    body: &[u8],
    bcur: &mut usize,
    advance_end: bool,
) -> Result<usize> {
    if len == 0 {
        return Ok(0);
    }
    if prefix_len == 0 {
        if advance_end {
            skip_subtree(tree, node_idx, len, hdr, hcur, body.len(), bcur)?;
        }
        return Ok(0);
    }
    if cached_bm.is_none()
        && let Some(uniform_eb) = weights.uniform[usize::from(node_idx)]
    {
        if advance_end {
            skip_subtree(tree, node_idx, len, hdr, hcur, body.len(), bcur)?;
        }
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
            let end = bcur
                .checked_add(nbytes)
                .filter(|&e| e <= body.len())
                .ok_or_else(|| pivco_err!("Truncated PIVCO flat subtree ({nbytes} bytes)"))?;
            let packed = &body[*bcur..end];
            *bcur = end;
            let mut sum = 0usize;
            for idx in 0..prefix_len {
                let sym = decode_flat_at(packed, depth_usize, idx, c2s);
                sum += usize::from(weights.per_sym[usize::from(sym)]);
            }
            Ok(sum)
        }
        PivcoNode::Internal {
            left_child,
            right_child,
            ..
        } => {
            let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                && matches!(right_child, ChildSpec::Leaf(_));

            let (prefix_right, n_right) = if let Some((
                bm_slice,
                after_hcur,
                after_bcur,
                cached_nr,
            )) = cached_bm
            {
                *hcur = after_hcur;
                *bcur = after_bcur;
                let nr = if both_leaves {
                    popcount_bits(bm_slice, len)
                } else {
                    pivco_ensure!(
                        cached_nr <= len,
                        "PIVCO cached n_right ({cached_nr}) exceeds node length ({len})"
                    );
                    cached_nr
                };
                (popcount_bits(bm_slice, prefix_len), nr)
            } else {
                pivco_ensure!(*hcur < hdr.len(), "Truncated PIVCO block node_headers");
                let marker_byte = hdr[*hcur];
                let marker = BitmapMarker::from_byte(marker_byte)?;
                *hcur += 1;
                match marker {
                    BitmapMarker::AllZero => (0, 0),
                    BitmapMarker::AllOne => (prefix_len, len),
                    BitmapMarker::SparseOnes
                    | BitmapMarker::SparseZeros
                    | BitmapMarker::Rans { .. } => {
                        pivco_bail!(
                            "PIVCO skewed bitmap marker {marker_byte:#04x} is not supported without PHA"
                        );
                    }
                    BitmapMarker::Raw => {
                        let nbytes = len.div_ceil(8);
                        if both_leaves {
                            let (ChildSpec::Leaf(l_sym), ChildSpec::Leaf(r_sym)) =
                                (*left_child, *right_child)
                            else {
                                unreachable!("both_leaves implies two leaf children");
                            };
                            let end = bcur
                                .checked_add(nbytes)
                                .filter(|&e| e <= body.len())
                                .ok_or_else(|| {
                                    pivco_err!("Truncated PIVCO raw bitmap ({nbytes} bytes)")
                                })?;
                            let bm = &body[*bcur..end];
                            *bcur = end;
                            let pr = popcount_bits(bm, prefix_len);
                            let pl = prefix_len - pr;
                            return Ok(pl * usize::from(weights.per_sym[usize::from(l_sym)])
                                + pr * usize::from(weights.per_sym[usize::from(r_sym)]));
                        }

                        pivco_ensure!(
                            hcur.checked_add(2).is_some_and(|end| end <= hdr.len()),
                            "Truncated PIVCO node_headers n_right"
                        );
                        let nr = usize::from(u16::from_le_bytes([hdr[*hcur], hdr[*hcur + 1]]));
                        *hcur += 2;
                        pivco_ensure!(
                            nr <= len,
                            "PIVCO node n_right ({nr}) exceeds node length ({len})"
                        );
                        let end = bcur
                            .checked_add(nbytes)
                            .filter(|&e| e <= body.len())
                            .ok_or_else(|| {
                                pivco_err!("Truncated PIVCO raw bitmap ({nbytes} bytes)")
                            })?;
                        let bm = &body[*bcur..end];
                        *bcur = end;
                        (popcount_bits(bm, prefix_len), nr)
                    }
                }
            };

            let prefix_left = prefix_len - prefix_right;
            let n_left = len - n_right;
            pivco_ensure!(
                prefix_right <= n_right && prefix_left <= n_left,
                "Corrupt PIVCO bitmap prefix rank (prefix_right={prefix_right}, n_right={n_right}, prefix_left={prefix_left}, n_left={n_left})"
            );

            let need_after_left = advance_end
                || (prefix_right > 0 && n_right > 0 && matches!(right_child, ChildSpec::Node(_)));

            let left_sum = match *left_child {
                ChildSpec::Leaf(sym) => {
                    prefix_left * usize::from(weights.per_sym[usize::from(sym)])
                }
                ChildSpec::Node(l_idx) => {
                    if n_left == 0 {
                        0
                    } else if prefix_left == 0 {
                        if need_after_left {
                            skip_subtree(tree, l_idx, n_left, hdr, hcur, body.len(), bcur)?;
                        }
                        0
                    } else if let Some(uw) = weights.uniform[usize::from(l_idx)] {
                        if need_after_left {
                            skip_subtree(tree, l_idx, n_left, hdr, hcur, body.len(), bcur)?;
                        }
                        prefix_left * usize::from(uw)
                    } else {
                        prefix_weight_sum_node(
                            tree,
                            weights,
                            l_idx,
                            n_left,
                            prefix_left,
                            None,
                            hdr,
                            hcur,
                            body,
                            bcur,
                            need_after_left,
                        )?
                    }
                }
            };

            let right_sum = match *right_child {
                ChildSpec::Leaf(sym) => {
                    prefix_right * usize::from(weights.per_sym[usize::from(sym)])
                }
                ChildSpec::Node(r_idx) => {
                    if n_right == 0 {
                        0
                    } else if prefix_right == 0 {
                        if advance_end {
                            skip_subtree(tree, r_idx, n_right, hdr, hcur, body.len(), bcur)?;
                        }
                        0
                    } else if let Some(uw) = weights.uniform[usize::from(r_idx)] {
                        if advance_end {
                            skip_subtree(tree, r_idx, n_right, hdr, hcur, body.len(), bcur)?;
                        }
                        prefix_right * usize::from(uw)
                    } else {
                        prefix_weight_sum_node(
                            tree,
                            weights,
                            r_idx,
                            n_right,
                            prefix_right,
                            None,
                            hdr,
                            hcur,
                            body,
                            bcur,
                            advance_end,
                        )?
                    }
                }
            };

            Ok(left_sum + right_sum)
        }
    }
}
