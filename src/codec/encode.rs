// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Subtree encoder: partitions a block's leaf ranks down the tree and writes each node's bitmap
//! or flat codes.

use alloc::vec::Vec;

use crate::bitmap_rans::write_node_bitmap;
use crate::error::Result;
use crate::error::pivco_err;
use crate::simd::PARTITION_SLACK;
use crate::simd::pack_flat_codes;
use crate::simd::partition_ranks_for_children;
use crate::tree::ChildSpec;
use crate::tree::MAX_TREE_DEPTH;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;

/// Maximum internal-node recursion stack depth (`MAX_TREE_DEPTH = 11`).
pub(crate) const MAX_STACK_DEPTH: usize = MAX_TREE_DEPTH as usize;

#[expect(clippy::too_many_arguments)]
pub(crate) fn encode_subtree(
    tree: &PivcoTree,
    node_idx: u16,
    ranks: &[u8],
    pha_enabled: bool,
    bm_scratch: &mut [u8],
    rans_words: &mut Vec<u16>,
    arena: &mut [Vec<u8>],
    dst: &mut Vec<u8>,
    origin: usize,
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
            pack_flat_codes(*depth, ranks, *base_rank, dst);
            Ok(())
        }
        PivcoNode::Internal {
            tree_depth,
            pivot_rank,
            left_child,
            right_child,
        } => {
            // One buffer per tree level, grown to the largest node met at that level: deep levels
            // hold few ranks, so this zeroes far less than sizing every level for a full block.
            let (level, rest2) = arena
                .split_first_mut()
                .ok_or_else(|| pivco_err!("Pivco tree is deeper than its partition arena"))?;
            let stride = n + PARTITION_SLACK;
            if level.len() < 2 * stride {
                level.resize(2 * stride, 0);
            }
            let (left_buf, right_buf) = level.split_at_mut(stride);
            let k_right = partition_ranks_for_children(
                ranks,
                *pivot_rank,
                &mut bm_scratch[..n.div_ceil(8)],
                left_buf,
                right_buf,
                matches!(left_child, ChildSpec::Node(_)),
                matches!(right_child, ChildSpec::Node(_)),
            );
            let k_left = n - k_right;
            write_node_bitmap(
                &bm_scratch[..n.div_ceil(8)],
                n,
                k_right,
                usize::from(*tree_depth),
                pha_enabled,
                rans_words,
                dst,
                origin,
            );

            if let ChildSpec::Node(l_idx) = left_child {
                let len_pos = dst.len();
                dst.extend_from_slice(&0u16.to_le_bytes());
                let left_start = dst.len();
                if k_left > 0 {
                    encode_subtree(
                        tree,
                        *l_idx,
                        &left_buf[..k_left],
                        pha_enabled,
                        bm_scratch,
                        rans_words,
                        rest2,
                        dst,
                        origin,
                    )?;
                }
                let left_bytes = dst.len() - left_start;
                let left_bytes_u16 = u16::try_from(left_bytes).map_err(|_| {
                    pivco_err!("Pivco left_subtree_bytes {left_bytes} exceeds u16::MAX")
                })?;
                dst[len_pos..len_pos + 2].copy_from_slice(&left_bytes_u16.to_le_bytes());
            }
            if let ChildSpec::Node(r_idx) = right_child
                && k_right > 0
            {
                encode_subtree(
                    tree,
                    *r_idx,
                    &right_buf[..k_right],
                    pha_enabled,
                    bm_scratch,
                    rans_words,
                    rest2,
                    dst,
                    origin,
                )?;
            }
            Ok(())
        }
    }
}
