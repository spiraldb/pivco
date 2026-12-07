// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Zero-heap-allocation top-down point access: one symbol at a position, subtree skipping across
//! `node_headers` + `body`, and weighted prefix sums over a block.

use core::mem::MaybeUninit;

use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_err;

use super::MAX_BM_BYTES;
use super::read_raw_quad_planes;
use super::split_internal_block;
use super::verify_zero_tail_pad;
use crate::bitmap_rans::NodeBitmap;
use crate::bitmap_rans::skip_node_bitmap;
use crate::simd::popcount_bits;
use crate::simd::quad_counts;
use crate::simd::read_flat_code;
use crate::tree::ChildSpec;
use crate::tree::NodeWeights;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;
use crate::wire::BitmapMarker;

/// Optional root-rANS cache `(bm_buf, after_hcur, after_bcur, cached_n_right)` for callers that
/// follow a root decode with [`prefix_weight_sum`].
pub(crate) type RootBmCache<'a> = (
    &'a mut [MaybeUninit<u8>; MAX_BM_BYTES],
    &'a mut usize,
    &'a mut usize,
    &'a mut usize,
);

/// Advances `hcur` and `bcur` past `root_idx` receiving `root_n` values without decoding any
/// skipped bitmaps in `body`, using a fixed non-recursive stack.
pub(crate) fn skip_subtree(
    tree: &PivcoTree,
    root_idx: u16,
    root_n: usize,
    hdr: &[u8],
    hcur: &mut usize,
    body: &[u8],
    bcur: &mut usize,
) -> Result<()> {
    if root_n == 0 {
        return Ok(());
    }
    let mut stack = [(0u16, 0usize); 32];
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
                    .filter(|&end| end <= body.len())
                    .ok_or_else(|| {
                        pivco_err!("Truncated PIVCO skipped flat subtree ({nbytes} bytes)")
                    })?;
            }
            PivcoNode::Internal {
                pivot_rank,
                left_child,
                right_child,
                ..
            } => {
                pivco_ensure!(*hcur < hdr.len(), "Truncated PIVCO node_headers in skip");
                if hdr[*hcur] == BitmapMarker::RawQuad.to_byte() {
                    let (specs, ns, _, _, _) = read_raw_quad_planes(
                        tree,
                        *pivot_rank,
                        *left_child,
                        *right_child,
                        hdr,
                        hcur,
                        body,
                        bcur,
                        n,
                    )?;
                    for q in (0..4).rev() {
                        if ns[q] > 0
                            && let ChildSpec::Node(c_idx) = specs[q]
                        {
                            pivco_ensure!(sp < stack.len(), "PIVCO skip_subtree stack overflow");
                            stack[sp] = (u16::from(c_idx), ns[q]);
                            sp += 1;
                        }
                    }
                    continue;
                }
                let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                    && matches!(right_child, ChildSpec::Leaf(_));
                let (constant, k_right) = skip_node_bitmap(hdr, hcur, body, bcur, n, both_leaves)?;
                match constant {
                    Some(false) => {
                        if let ChildSpec::Node(l_idx) = *left_child {
                            pivco_ensure!(sp < stack.len(), "PIVCO skip_subtree stack overflow");
                            stack[sp] = (u16::from(l_idx), n);
                            sp += 1;
                        }
                    }
                    Some(true) => {
                        if let ChildSpec::Node(r_idx) = *right_child {
                            pivco_ensure!(sp < stack.len(), "PIVCO skip_subtree stack overflow");
                            stack[sp] = (u16::from(r_idx), n);
                            sp += 1;
                        }
                    }
                    None => {
                        if !both_leaves {
                            let k_left = n - k_right;
                            // Push right before left so left pops first (DFS pre-order).
                            if k_right > 0
                                && let ChildSpec::Node(r_idx) = *right_child
                            {
                                pivco_ensure!(
                                    sp < stack.len(),
                                    "PIVCO skip_subtree stack overflow"
                                );
                                stack[sp] = (u16::from(r_idx), k_right);
                                sp += 1;
                            }
                            if k_left > 0
                                && let ChildSpec::Node(l_idx) = *left_child
                            {
                                pivco_ensure!(
                                    sp < stack.len(),
                                    "PIVCO skip_subtree stack overflow"
                                );
                                stack[sp] = (u16::from(l_idx), k_left);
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
fn decode_flat_at(packed: &[u8], len: usize, depth: u8, pos: usize, c2s: &[u8; 256]) -> u8 {
    c2s[read_flat_code(packed, len, depth, pos)]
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

/// Inner top-down symbol walk sharing [`NodeBitmap`] validation and rank math.
pub(crate) fn decode_symbol_at_inner(
    tree: &PivcoTree,
    payload_bytes: &[u8],
    block_len: usize,
    pos_in_block: usize,
    bm_scratch: &mut [MaybeUninit<u8>],
    mut root_rans_cache: Option<RootBmCache<'_>>,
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
                "Truncated Pivco flat subtree ({nbytes} bytes)"
            );
            verify_zero_tail_pad(payload_bytes, nbytes)?;
            let c2s = tree.flat_c2s(*base_rank);
            return Ok((
                decode_flat_at(
                    &payload_bytes[..nbytes],
                    block_len,
                    *depth,
                    pos_in_block,
                    c2s,
                ),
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
    let mut cached_root = false;

    loop {
        pivco_ensure!(
            pos < len,
            "Pivco point access pos {pos} >= node length {len}"
        );
        match &tree.nodes[usize::from(node_idx)] {
            PivcoNode::SingleLeaf { sym } => return Ok((*sym, cached_root)),
            PivcoNode::Flat { depth, base_rank } => {
                let depth_usize = usize::from(*depth);
                let nbytes = (len * depth_usize).div_ceil(8);
                let end = bcur
                    .checked_add(nbytes)
                    .filter(|&e| e <= body.len())
                    .ok_or_else(|| pivco_err!("Truncated Pivco flat subtree ({nbytes} bytes)"))?;
                let c2s = tree.flat_c2s(*base_rank);
                return Ok((
                    decode_flat_at(&body[bcur..end], len, *depth, pos, c2s),
                    cached_root,
                ));
            }
            PivcoNode::Internal {
                pivot_rank,
                left_child,
                right_child,
                ..
            } => {
                pivco_ensure!(hcur < hdr.len(), "Truncated PIVCO node bitmap marker");
                if hdr[hcur] == BitmapMarker::RawQuad.to_byte() {
                    let (specs, ns, _, plane0, plane1) = read_raw_quad_planes(
                        tree,
                        *pivot_rank,
                        *left_child,
                        *right_child,
                        hdr,
                        &mut hcur,
                        body,
                        &mut bcur,
                        len,
                    )?;
                    let b0 = (plane0[pos >> 3] >> (pos & 7)) & 1;
                    let b1 = (plane1[pos >> 3] >> (pos & 7)) & 1;
                    let q = usize::from((b0 << 1) | b1);
                    match specs[q] {
                        ChildSpec::Leaf(sym) => return Ok((sym, cached_root)),
                        ChildSpec::Node(c_idx) => {
                            for j in 0..q {
                                if ns[j] > 0
                                    && let ChildSpec::Node(skip_idx) = specs[j]
                                {
                                    skip_subtree(
                                        tree,
                                        u16::from(skip_idx),
                                        ns[j],
                                        hdr,
                                        &mut hcur,
                                        body,
                                        &mut bcur,
                                    )?;
                                }
                            }
                            pos = quad_counts(plane0, plane1, pos)[q];
                            len = ns[q];
                            node_idx = u16::from(c_idx);
                            continue;
                        }
                    }
                }
                let is_root = node_idx == 0;
                let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                    && matches!(right_child, ChildSpec::Leaf(_));
                let (bm, hdr_nr) = NodeBitmap::read(
                    hdr,
                    &mut hcur,
                    body,
                    &mut bcur,
                    len,
                    both_leaves,
                    bm_scratch,
                )?;

                if is_root
                    && let NodeBitmap::Decoded(bm_slice) = bm
                    && let Some((cache_buf, after_hcur, after_bcur, cached_nr)) =
                        root_rans_cache.take()
                {
                    let nbytes = len.div_ceil(8);
                    for (dst, &src) in cache_buf[..nbytes].iter_mut().zip(&bm_slice[..nbytes]) {
                        dst.write(src);
                    }
                    *after_hcur = hcur;
                    *after_bcur = bcur;
                    *cached_nr = hdr_nr.unwrap_or(0);
                    cached_root = true;
                }

                let (go_right, maybe_ones) = bm.bit_at(pos);
                let chosen = if go_right { *right_child } else { *left_child };
                let next_idx = match chosen {
                    ChildSpec::Leaf(sym) => return Ok((sym, cached_root)),
                    ChildSpec::Node(idx) => idx,
                };

                let ones_before = maybe_ones.unwrap_or_else(|| bm.rank1(pos));
                let n_right = match bm {
                    NodeBitmap::AllZero => 0,
                    NodeBitmap::AllOne => len,
                    _ => hdr_nr.unwrap_or(0),
                };
                let k_left = len - n_right;

                if go_right {
                    if k_left > 0
                        && let ChildSpec::Node(l_idx) = *left_child
                    {
                        skip_subtree(
                            tree,
                            u16::from(l_idx),
                            k_left,
                            hdr,
                            &mut hcur,
                            body,
                            &mut bcur,
                        )?;
                    }
                    pos = ones_before;
                    len = n_right;
                } else {
                    pos -= ones_before;
                    len = k_left;
                }
                node_idx = u16::from(next_idx);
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
    bm_scratch: &mut [MaybeUninit<u8>],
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
                "Truncated Pivco flat subtree ({nbytes} bytes)"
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
                let sym = decode_flat_at(packed, block_len, *depth, idx, c2s);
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
        bm_scratch,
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
    bm_scratch: &mut [MaybeUninit<u8>],
    advance_end: bool,
) -> Result<usize> {
    if len == 0 {
        return Ok(0);
    }
    if prefix_len == 0 {
        if advance_end {
            skip_subtree(tree, node_idx, len, hdr, hcur, body, bcur)?;
        }
        return Ok(0);
    }
    if cached_bm.is_none()
        && let Some(uniform_eb) = weights.uniform[usize::from(node_idx)]
    {
        if advance_end {
            skip_subtree(tree, node_idx, len, hdr, hcur, body, bcur)?;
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
                .ok_or_else(|| pivco_err!("Truncated Pivco flat subtree ({nbytes} bytes)"))?;
            let packed = &body[*bcur..end];
            *bcur = end;
            let mut sum = 0usize;
            for idx in 0..prefix_len {
                let sym = decode_flat_at(packed, len, *depth, idx, c2s);
                sum += usize::from(weights.per_sym[usize::from(sym)]);
            }
            Ok(sum)
        }
        PivcoNode::Internal {
            pivot_rank,
            left_child,
            right_child,
            ..
        } => {
            if cached_bm.is_none() && hdr.get(*hcur) == Some(&BitmapMarker::RawQuad.to_byte()) {
                let (specs, ns, _, plane0, plane1) = read_raw_quad_planes(
                    tree,
                    *pivot_rank,
                    *left_child,
                    *right_child,
                    hdr,
                    hcur,
                    body,
                    bcur,
                    len,
                )?;
                pivco_ensure!(
                    quad_counts(plane0, plane1, len) == ns,
                    "Corrupt PIVCO RawQuad bitmap popcount mismatch"
                );
                let pfxs = quad_counts(plane0, plane1, prefix_len);
                let mut total_sum = 0usize;
                for q in 0..4 {
                    let need_after_q = advance_end
                        || ((q + 1)..4).any(|j| {
                            pfxs[j] > 0 && ns[j] > 0 && matches!(specs[j], ChildSpec::Node(_))
                        });
                    total_sum += match specs[q] {
                        ChildSpec::Leaf(sym) => {
                            pfxs[q] * usize::from(weights.per_sym[usize::from(sym)])
                        }
                        ChildSpec::Node(c_idx) => {
                            if ns[q] == 0 {
                                0
                            } else if pfxs[q] == 0 {
                                if need_after_q {
                                    skip_subtree(
                                        tree,
                                        u16::from(c_idx),
                                        ns[q],
                                        hdr,
                                        hcur,
                                        body,
                                        bcur,
                                    )?;
                                }
                                0
                            } else if let Some(uw) = weights.uniform[usize::from(c_idx)] {
                                if need_after_q {
                                    skip_subtree(
                                        tree,
                                        u16::from(c_idx),
                                        ns[q],
                                        hdr,
                                        hcur,
                                        body,
                                        bcur,
                                    )?;
                                }
                                pfxs[q] * usize::from(uw)
                            } else {
                                prefix_weight_sum_node(
                                    tree,
                                    weights,
                                    u16::from(c_idx),
                                    ns[q],
                                    pfxs[q],
                                    None,
                                    hdr,
                                    hcur,
                                    body,
                                    bcur,
                                    bm_scratch,
                                    need_after_q,
                                )?
                            }
                        }
                    };
                }
                return Ok(total_sum);
            }
            let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                && matches!(right_child, ChildSpec::Leaf(_));

            let (prefix_right, n_right) =
                if let Some((bm_slice, after_hcur, after_bcur, cached_nr)) = cached_bm {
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
                    let (bm, hdr_nr) =
                        NodeBitmap::read(hdr, hcur, body, bcur, len, both_leaves, bm_scratch)?;
                    let (pr, tr) = bm.rank1_and_count1(len, prefix_len);
                    if let Some(nr) = hdr_nr {
                        pivco_ensure!(
                            tr == nr,
                            "Corrupt PIVCO bitmap popcount mismatch ({tr} != {nr})"
                        );
                    }
                    (pr, tr)
                };

            let prefix_left = prefix_len - prefix_right;
            let n_left = len - n_right;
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
                            skip_subtree(tree, u16::from(l_idx), n_left, hdr, hcur, body, bcur)?;
                        }
                        0
                    } else if let Some(uw) = weights.uniform[usize::from(l_idx)] {
                        if need_after_left {
                            skip_subtree(tree, u16::from(l_idx), n_left, hdr, hcur, body, bcur)?;
                        }
                        prefix_left * usize::from(uw)
                    } else {
                        prefix_weight_sum_node(
                            tree,
                            weights,
                            u16::from(l_idx),
                            n_left,
                            prefix_left,
                            None,
                            hdr,
                            hcur,
                            body,
                            bcur,
                            bm_scratch,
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
                            skip_subtree(tree, u16::from(r_idx), n_right, hdr, hcur, body, bcur)?;
                        }
                        0
                    } else if let Some(uw) = weights.uniform[usize::from(r_idx)] {
                        if advance_end {
                            skip_subtree(tree, u16::from(r_idx), n_right, hdr, hcur, body, bcur)?;
                        }
                        prefix_right * usize::from(uw)
                    } else {
                        prefix_weight_sum_node(
                            tree,
                            weights,
                            u16::from(r_idx),
                            n_right,
                            prefix_right,
                            None,
                            hdr,
                            hcur,
                            body,
                            bcur,
                            bm_scratch,
                            advance_end,
                        )?
                    }
                }
            };

            Ok(left_sum + right_sum)
        }
    }
}
