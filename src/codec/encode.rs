// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Encodes `PH` and `PHA` blocks into separate header and body streams.

use alloc::vec::Vec;

use crate::bitmap_rans::write_split_node_bitmap;
use crate::error::Result;
use crate::error::pivco_err;
use crate::simd::Level;
use crate::simd::PARTITION_SLACK;
use crate::simd::pack_eq_bytes;
use crate::simd::partition_ranks_for_children;
use crate::tree::ChildSpec;
use crate::tree::MAX_TREE_DEPTH;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;
use crate::vertical::pack_flat_codes;
use crate::wire::BitmapMarker;

/// Maximum internal-node recursion stack depth (`MAX_TREE_DEPTH = 11`).
pub(crate) const MAX_STACK_DEPTH: usize = MAX_TREE_DEPTH as usize;

#[path = "encode_spine.rs"]
mod three_symbol;
pub(crate) use three_symbol::encode_block_symbols_spine;

/// Pad the current block independently of any prefix already in the body stream.
fn pad_body(body: &mut Vec<u8>, start: usize) {
    let len = body.len() - start;
    body.resize(start + len.next_multiple_of(4), 0);
}

/// Pack a trusted two-leaf block directly from symbols, bypassing rank mapping and partitioning.
#[expect(clippy::too_many_arguments)]
pub(crate) fn encode_two_leaf_block_trusted(
    lvl: Level,
    symbols: &[u8],
    right_sym: u8,
    pha_enabled: bool,
    bm_scratch: &mut [u8],
    rans_words: &mut Vec<u16>,
    headers: &mut Vec<u8>,
    body: &mut Vec<u8>,
) -> Result<()> {
    let n = symbols.len();
    if n == 0 {
        return Ok(());
    }
    let start = body.len();
    let nbytes = n.div_ceil(8);
    if !pha_enabled {
        // PH only needs the raw bitmap unless every symbol goes to the same leaf.
        body.resize(start + nbytes.next_multiple_of(4), 0);
        let k_right = pack_eq_bytes(lvl, symbols, right_sym, &mut body[start..start + nbytes]);
        let marker = if k_right == 0 {
            BitmapMarker::AllZero
        } else if k_right == n {
            BitmapMarker::AllOne
        } else {
            BitmapMarker::Raw
        };
        if marker != BitmapMarker::Raw {
            body.truncate(start);
        }
        headers.push(marker.to_byte());
        return Ok(());
    }
    let k_right = pack_eq_bytes(lvl, symbols, right_sym, &mut bm_scratch[..nbytes]);
    write_split_node_bitmap(
        lvl,
        &bm_scratch[..nbytes],
        n,
        k_right,
        0,
        true,
        pha_enabled,
        rans_words,
        headers,
        body,
        start,
    )?;
    pad_body(body, start);
    Ok(())
}

/// Append one block of leaf ranks, padding only the body to a multiple of four bytes.
#[expect(clippy::too_many_arguments)]
pub(crate) fn encode_block_ranks(
    lvl: Level,
    tree: &PivcoTree,
    ranks: &[u8],
    root_mapping: Option<(&[u8; 256], u8)>,
    pha_enabled: bool,
    bm_scratch: &mut [u8],
    arena: &mut [Vec<u8>],
    rans_words: &mut Vec<u16>,
    headers: &mut Vec<u8>,
    body: &mut Vec<u8>,
    selector: Option<&mut crate::unstable::Selector<'_>>,
) -> Result<()> {
    let start = body.len();
    encode_node(
        lvl,
        tree,
        0,
        ranks,
        root_mapping,
        pha_enabled,
        bm_scratch,
        arena,
        rans_words,
        headers,
        body,
        start,
        selector,
    )?;
    pad_body(body, start);
    Ok(())
}

#[expect(clippy::too_many_arguments)]
fn encode_node(
    lvl: Level,
    tree: &PivcoTree,
    node_idx: u16,
    ranks: &[u8],
    root_mapping: Option<(&[u8; 256], u8)>,
    pha_enabled: bool,
    bm_scratch: &mut [u8],
    arena: &mut [Vec<u8>],
    rans_words: &mut Vec<u16>,
    headers: &mut Vec<u8>,
    body: &mut Vec<u8>,
    body_start: usize,
    mut selector: Option<&mut crate::unstable::Selector<'_>>,
) -> Result<()> {
    let n = ranks.len();
    if n == 0 {
        return Ok(());
    }

    match &tree.nodes[usize::from(node_idx)] {
        PivcoNode::SingleLeaf { .. } => Ok(()),
        PivcoNode::Flat {
            depth,
            base_rank,
            vertical,
        } => {
            let start = body.len();
            pack_flat_codes(lvl, *vertical, *depth, ranks, *base_rank, body);
            if let Some(selector) = selector {
                selector.flat(node_idx, headers, body, start);
            }
            Ok(())
        }
        PivcoNode::Internal {
            tree_depth,
            pivot_rank,
            left_child,
            right_child,
        } => {
            let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                && matches!(right_child, ChildSpec::Leaf(_));
            let nbytes = n.div_ceil(8);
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
            let k_right = if let Some((lut, max_sym)) = root_mapping {
                crate::simd::partition_mapped_root(
                    lvl,
                    ranks,
                    lut,
                    max_sym,
                    *pivot_rank,
                    &mut bm_scratch[..nbytes],
                    left_buf,
                    right_buf,
                    matches!(left_child, ChildSpec::Node(_)),
                    matches!(right_child, ChildSpec::Node(_)),
                )
            } else {
                partition_ranks_for_children(
                    lvl,
                    ranks,
                    *pivot_rank,
                    &mut bm_scratch[..nbytes],
                    left_buf,
                    right_buf,
                    matches!(left_child, ChildSpec::Node(_)),
                    matches!(right_child, ChildSpec::Node(_)),
                )
            };
            if n & 7 != 0 {
                bm_scratch[nbytes - 1] &= (1u8 << (n & 7)) - 1;
            }

            let before = (headers.len(), body.len());
            write_split_node_bitmap(
                lvl,
                &bm_scratch[..nbytes],
                n,
                k_right,
                usize::from(*tree_depth),
                both_leaves,
                pha_enabled,
                rans_words,
                headers,
                body,
                body_start,
            )?;

            if k_right != 0
                && k_right != n
                && let Some(s) = selector.as_deref_mut()
            {
                s.bitmap(
                    &bm_scratch[..nbytes],
                    headers,
                    body,
                    before,
                    (!both_leaves).then_some(k_right as u16),
                );
            }

            let k_left = n - k_right;
            if k_left > 0
                && let ChildSpec::Node(l_idx) = *left_child
            {
                encode_node(
                    lvl,
                    tree,
                    l_idx,
                    &left_buf[..k_left],
                    None,
                    pha_enabled,
                    bm_scratch,
                    rest2,
                    rans_words,
                    headers,
                    body,
                    body_start,
                    selector.as_deref_mut(),
                )?;
            }
            if k_right > 0
                && let ChildSpec::Node(r_idx) = *right_child
            {
                encode_node(
                    lvl,
                    tree,
                    r_idx,
                    &right_buf[..k_right],
                    None,
                    pha_enabled,
                    bm_scratch,
                    rest2,
                    rans_words,
                    headers,
                    body,
                    body_start,
                    selector,
                )?;
            }
            Ok(())
        }
    }
}
