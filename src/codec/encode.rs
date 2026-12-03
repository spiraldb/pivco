// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Inside-Block Split `PH` block encoder: partitions a block's leaf ranks down the tree and
//! emits a 4-byte-padded block payload matching `FORMAT.md`.

use alloc::vec::Vec;

use crate::error::Result;
use crate::error::pivco_err;
use crate::simd::PARTITION_SLACK;
use crate::simd::pack_flat_codes;
use crate::simd::partition_ranks_for_children;
use crate::tree::ChildSpec;
use crate::tree::MAX_TREE_DEPTH;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;
use crate::wire::BitmapMarker;

/// Maximum internal-node recursion stack depth (`MAX_TREE_DEPTH = 11`).
pub(crate) const MAX_STACK_DEPTH: usize = MAX_TREE_DEPTH as usize;

/// Encodes one non-empty block of leaf `ranks` (`1..=MAX_BYTE_BLOCK_SIZE`) under `tree` into
/// `dst`, padded to a multiple of `4` bytes.
pub(crate) fn encode_block_ranks(
    tree: &PivcoTree,
    ranks: &[u8],
    bm_scratch: &mut [u8],
    arena: &mut [u8],
    hdr_buf: &mut Vec<u8>,
    body_buf: &mut Vec<u8>,
    dst: &mut Vec<u8>,
) -> Result<()> {
    let n = ranks.len();
    if n == 0 {
        return Ok(());
    }

    match &tree.nodes[0] {
        PivcoNode::SingleLeaf { .. } => Ok(()),
        PivcoNode::Flat {
            depth, base_rank, ..
        } => {
            let start = dst.len();
            pack_flat_codes(*depth, ranks, *base_rank, dst);
            let nbytes = dst.len() - start;
            let pad = (4 - (nbytes & 3)) & 3;
            dst.resize(dst.len() + pad, 0);
            Ok(())
        }
        PivcoNode::Internal { .. } => {
            hdr_buf.clear();
            body_buf.clear();
            encode_internal_node(tree, 0, ranks, bm_scratch, arena, hdr_buf, body_buf)?;

            let hdr_len = hdr_buf.len();
            let hdr_len_u16 = u16::try_from(hdr_len)
                .map_err(|_| pivco_err!("PIVCO block hdr_len {hdr_len} exceeds u16::MAX"))?;
            let b0 = (2 + hdr_len + 3) & !3;
            let hdr_pad = b0 - (2 + hdr_len);
            let body_pad = (4 - (body_buf.len() & 3)) & 3;

            dst.reserve(b0 + body_buf.len() + body_pad);
            dst.extend_from_slice(&hdr_len_u16.to_le_bytes());
            dst.extend_from_slice(hdr_buf);
            dst.extend(core::iter::repeat_n(0u8, hdr_pad));
            dst.extend_from_slice(body_buf);
            dst.extend(core::iter::repeat_n(0u8, body_pad));
            Ok(())
        }
    }
}

fn encode_internal_node(
    tree: &PivcoTree,
    node_idx: u16,
    ranks: &[u8],
    bm_scratch: &mut [u8],
    arena: &mut [u8],
    hdr_out: &mut Vec<u8>,
    body_out: &mut Vec<u8>,
) -> Result<()> {
    let n = ranks.len();
    if n == 0 {
        return Ok(());
    }

    match &tree.nodes[usize::from(node_idx)] {
        PivcoNode::SingleLeaf { .. } => Ok(()),
        PivcoNode::Flat {
            depth, base_rank, ..
        } => {
            pack_flat_codes(*depth, ranks, *base_rank, body_out);
            Ok(())
        }
        PivcoNode::Internal {
            pivot_rank,
            left_child,
            right_child,
            ..
        } => {
            let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                && matches!(right_child, ChildSpec::Leaf(_));
            let nbytes = n.div_ceil(8);
            let stride = n + PARTITION_SLACK;
            let (left_buf, rest1) = arena.split_at_mut(stride);
            let (right_buf, rest2) = rest1.split_at_mut(stride);
            let k_right = partition_ranks_for_children(
                ranks,
                *pivot_rank,
                &mut bm_scratch[..nbytes],
                left_buf,
                right_buf,
                matches!(left_child, ChildSpec::Node(_)),
                matches!(right_child, ChildSpec::Node(_)),
            );
            if n & 7 != 0 {
                bm_scratch[nbytes - 1] &= (1u8 << (n & 7)) - 1;
            }

            if k_right == 0 {
                hdr_out.push(BitmapMarker::AllZero.to_byte());
                if let ChildSpec::Node(l_idx) = *left_child {
                    encode_internal_node(
                        tree,
                        l_idx,
                        &left_buf[..n],
                        bm_scratch,
                        rest2,
                        hdr_out,
                        body_out,
                    )?;
                }
            } else if k_right == n {
                hdr_out.push(BitmapMarker::AllOne.to_byte());
                if let ChildSpec::Node(r_idx) = *right_child {
                    encode_internal_node(
                        tree,
                        r_idx,
                        &right_buf[..n],
                        bm_scratch,
                        rest2,
                        hdr_out,
                        body_out,
                    )?;
                }
            } else {
                let k_left = n - k_right;
                hdr_out.push(BitmapMarker::Raw.to_byte());
                if !both_leaves {
                    let kr_u16 = u16::try_from(k_right)
                        .map_err(|_| pivco_err!("PIVCO node n_right {k_right} exceeds u16::MAX"))?;
                    hdr_out.extend_from_slice(&kr_u16.to_le_bytes());
                }
                body_out.extend_from_slice(&bm_scratch[..nbytes]);

                if let ChildSpec::Node(l_idx) = *left_child {
                    encode_internal_node(
                        tree,
                        l_idx,
                        &left_buf[..k_left],
                        bm_scratch,
                        rest2,
                        hdr_out,
                        body_out,
                    )?;
                }
                if let ChildSpec::Node(r_idx) = *right_child {
                    encode_internal_node(
                        tree,
                        r_idx,
                        &right_buf[..k_right],
                        bm_scratch,
                        rest2,
                        hdr_out,
                        body_out,
                    )?;
                }
            }
            Ok(())
        }
    }
}
