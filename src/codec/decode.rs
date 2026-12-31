// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Zero-heap-allocation top-down point access: one symbol at a position and subtree skipping
//! across `node_headers` + `body` (`PH` and `PHA`).

use core::mem::MaybeUninit;

use crate::bitmap_rans::scan_sparse_at;
use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::error::pivco_err;
use crate::simd::Level;
use crate::simd::popcount_bits;
use crate::simd::rank_before;
use crate::tree::ChildSpec;
use crate::tree::MAX_TREE_DEPTH;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;

use super::ByteBlock;
use super::node_wire::EncodedBitmap;
use super::node_wire::ParsedNode;
use super::node_wire::parse_internal_node_traced;
use super::verify_zero_tail_pad;

/// Advances `hcur` and `bcur` past `root_idx` receiving `root_n` values without reading any
/// skipped bitmaps in `body` (verifying zero alignment pad bytes on skipped `Sparse*` and `Rans`
/// nodes), using a fixed non-recursive stack.
pub(super) fn skip_subtree(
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
    let mut stack = [(0u16, 0usize); MAX_TREE_DEPTH as usize + 1];
    stack[0] = (root_idx, root_n);
    let mut sp = 1usize;

    while sp > 0 {
        sp -= 1;
        let (node_idx, n) = stack[sp];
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
                left_child,
                right_child,
                ..
            } => {
                let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                    && matches!(right_child, ChildSpec::Leaf(_));
                let n_right = match parse_internal_node_traced(
                    both_leaves,
                    n,
                    hdr,
                    hcur,
                    body,
                    bcur,
                    &mut (),
                )? {
                    ParsedNode::AllZero => 0,
                    ParsedNode::AllOne => n,
                    ParsedNode::Coded { n_right, .. } => usize::from(n_right),
                };
                // The wire stores the left subtree first, so push it last.
                for (child, count) in [(*right_child, n_right), (*left_child, n - n_right)] {
                    if count > 0
                        && let ChildSpec::Node(idx) = child
                    {
                        pivco_ensure!(sp < stack.len(), "PIVCO skip_subtree stack overflow");
                        stack[sp] = (idx, count);
                        sp += 1;
                    }
                }
            }
        }
    }
    Ok(())
}

#[inline]
fn decode_flat_at(
    vertical: bool,
    n: usize,
    packed: &[u8],
    depth_usize: usize,
    pos: usize,
    c2s: &[u8; 256],
) -> u8 {
    if vertical && let Some(code) = crate::vertical::code_at(packed, n, depth_usize, pos) {
        return c2s[usize::from(code)];
    }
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
    lvl: Level,
    tree: &PivcoTree,
    block: ByteBlock<'_>,
    block_len: usize,
    pos_in_block: usize,
    bm_scratch: &mut [MaybeUninit<u8>],
) -> Result<u8> {
    pivco_ensure!(
        pos_in_block < block_len,
        "Pivco point access pos_in_block {pos_in_block} >= block_len {block_len}"
    );

    block.check_root(tree)?;
    match &tree.nodes[0] {
        PivcoNode::SingleLeaf { sym } => {
            verify_zero_tail_pad(block.body, 0)?;
            return Ok(*sym);
        }
        PivcoNode::Flat {
            depth,
            base_rank,
            vertical,
        } => {
            let depth_usize = usize::from(*depth);
            let nbytes = (block_len * depth_usize).div_ceil(8);
            pivco_ensure!(
                nbytes <= block.body.len(),
                "Truncated PIVCO flat root ({nbytes} bytes)"
            );
            verify_zero_tail_pad(block.body, nbytes)?;
            let c2s = tree.flat_c2s(*base_rank);
            return Ok(decode_flat_at(
                *vertical,
                block_len,
                &block.body[..nbytes],
                depth_usize,
                pos_in_block,
                c2s,
            ));
        }
        PivcoNode::Internal { .. } => {}
    }

    let (hdr, body) = (block.headers, block.body);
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
            PivcoNode::SingleLeaf { sym } => return Ok(*sym),
            PivcoNode::Flat {
                depth,
                base_rank,
                vertical,
            } => {
                let depth_usize = usize::from(*depth);
                let nbytes = (len * depth_usize).div_ceil(8);
                let end = bcur
                    .checked_add(nbytes)
                    .filter(|&e| e <= body.len())
                    .ok_or_else(|| pivco_err!("Truncated PIVCO flat subtree ({nbytes} bytes)"))?;
                let c2s = tree.flat_c2s(*base_rank);
                return Ok(decode_flat_at(
                    *vertical,
                    len,
                    &body[bcur..end],
                    depth_usize,
                    pos,
                    c2s,
                ));
            }
            PivcoNode::Internal {
                left_child,
                right_child,
                ..
            } => {
                let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                    && matches!(right_child, ChildSpec::Leaf(_));
                let (n_right, bm) = match parse_internal_node_traced(
                    both_leaves,
                    len,
                    hdr,
                    &mut hcur,
                    body,
                    &mut bcur,
                    &mut (),
                )? {
                    ParsedNode::AllZero => {
                        match *left_child {
                            ChildSpec::Leaf(sym) => return Ok(sym),
                            ChildSpec::Node(l_idx) => node_idx = l_idx,
                        }
                        continue;
                    }
                    ParsedNode::AllOne => {
                        match *right_child {
                            ChildSpec::Leaf(sym) => return Ok(sym),
                            ChildSpec::Node(r_idx) => node_idx = r_idx,
                        }
                        continue;
                    }
                    ParsedNode::Coded { n_right, bm, .. } => (usize::from(n_right), bm),
                };

                let (go_right, ones_before) = match bm {
                    EncodedBitmap::Raw(bm) => {
                        let bit = ((bm[pos >> 3] >> (pos & 7)) & 1) != 0;
                        let chosen = if bit { *right_child } else { *left_child };
                        if let ChildSpec::Leaf(sym) = chosen {
                            return Ok(sym);
                        }
                        (bit, rank_before(lvl, bm, pos))
                    }
                    EncodedBitmap::Sparse { idx_bytes, invert } => {
                        let (bit, ob) = scan_sparse_at(idx_bytes, len, pos, invert)?;
                        let chosen = if bit { *right_child } else { *left_child };
                        if let ChildSpec::Leaf(sym) = chosen {
                            return Ok(sym);
                        }
                        (bit, ob)
                    }
                    EncodedBitmap::Experimental(..) => {
                        return Err(pivco_err!(
                            "Unexpected experimental bitmap in numbered block"
                        ));
                    }
                    EncodedBitmap::Rans { .. } => {
                        let bm = bm.materialize(lvl, len, bm_scratch, &mut ())?;
                        if !both_leaves {
                            pivco_ensure_eq!(
                                popcount_bits(lvl, bm, len),
                                n_right,
                                "Corrupt PIVCO bitmap popcount mismatch"
                            );
                        }
                        let bit = ((bm[pos >> 3] >> (pos & 7)) & 1) != 0;
                        let chosen = if bit { *right_child } else { *left_child };
                        if let ChildSpec::Leaf(sym) = chosen {
                            return Ok(sym);
                        }
                        (bit, rank_before(lvl, bm, pos))
                    }
                };

                let n_left = len - n_right;
                if go_right {
                    let zeros_before = pos.checked_sub(ones_before).ok_or_else(|| {
                        pivco_err!("Corrupt PIVCO bitmap rank underflow at pos {pos}")
                    })?;
                    pivco_ensure!(
                        ones_before < n_right && zeros_before <= n_left,
                        "Corrupt PIVCO bitmap rank at pos {pos} (ones_before={ones_before}, n_right={n_right}, n_left={n_left})"
                    );
                    if n_left > 0
                        && let ChildSpec::Node(l_idx) = *left_child
                    {
                        skip_subtree(tree, l_idx, n_left, hdr, &mut hcur, body, &mut bcur)?;
                    }
                    let ChildSpec::Node(r_idx) = *right_child else {
                        unreachable!("leaf child returned above");
                    };
                    pos = ones_before;
                    len = n_right;
                    node_idx = r_idx;
                } else {
                    let left_pos = pos.checked_sub(ones_before).ok_or_else(|| {
                        pivco_err!("Corrupt PIVCO bitmap rank underflow at pos {pos}")
                    })?;
                    pivco_ensure!(
                        ones_before <= n_right && left_pos < n_left,
                        "Corrupt PIVCO bitmap rank at pos {pos} (ones_before={ones_before}, n_right={n_right}, n_left={n_left})"
                    );
                    let ChildSpec::Node(l_idx) = *left_child else {
                        unreachable!("leaf child returned above");
                    };
                    pos = left_pos;
                    len = n_left;
                    node_idx = l_idx;
                }
            }
        }
    }
}
