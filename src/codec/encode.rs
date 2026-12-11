// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Inside-Block Split `PH` / `PHA` block encoder: partitions a block's leaf ranks down the tree
//! and emits a 4-byte-padded block payload matching `FORMAT.md`.

use alloc::vec::Vec;

use crate::bitmap_rans::BM_PHA_MIN_BYTES;
use crate::bitmap_rans::write_split_node_bitmap;
use crate::error::Result;
use crate::error::pivco_err;
use crate::simd::PARTITION_SLACK;
use crate::simd::pack_eq_bytes;
use crate::simd::pack_flat_codes;
use crate::simd::partition_ranks_for_children;
use crate::tree::ChildSpec;
use crate::tree::MAX_TREE_DEPTH;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;
use crate::wire::BitmapMarker;

/// Maximum internal-node recursion stack depth (`MAX_TREE_DEPTH = 11`).
pub(crate) const MAX_STACK_DEPTH: usize = MAX_TREE_DEPTH as usize;

fn finish_direct_ph_frame(
    hdr_buf: &[u8],
    dst: &mut Vec<u8>,
    block_start: usize,
    b0_max: usize,
) -> Result<()> {
    let hdr_len = hdr_buf.len();
    let hdr_len_u16 = u16::try_from(hdr_len)
        .map_err(|_| pivco_err!("PIVCO block hdr_len {hdr_len} exceeds u16::MAX"))?;
    let b0 = (2 + hdr_len + 3) & !3;
    let body_end = dst.len();
    let body_len = body_end - (block_start + b0_max);
    if b0 < b0_max {
        crate::simd::shift_ph_body_left(dst, block_start + b0_max, block_start + b0);
        dst.truncate(block_start + b0 + body_len);
    }
    dst[block_start..block_start + 2].copy_from_slice(&hdr_len_u16.to_le_bytes());
    dst[block_start + 2..block_start + 2 + hdr_len].copy_from_slice(hdr_buf);
    dst[block_start + 2 + hdr_len..block_start + b0].fill(0);
    let body_pad = (4 - (body_len & 3)) & 3;
    dst.extend(core::iter::repeat_n(0u8, body_pad));
    Ok(())
}

fn finish_buffered_frame(hdr_buf: &[u8], body_buf: &[u8], dst: &mut Vec<u8>) -> Result<()> {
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

/// Fast path for a 2-leaf root internal node when every byte in `symbols` is already known to be
/// one of the tree's two leaves: packs `symbols[i] == right_sym` directly into `bm_scratch` and
/// emits the 4-byte-padded block payload into `dst` without touching `ranks_root` or `part_arena`.
#[expect(clippy::too_many_arguments)]
pub(crate) fn encode_two_leaf_block_trusted(
    symbols: &[u8],
    right_sym: u8,
    pha_enabled: bool,
    _bm_scratch: &mut [u8],
    rans_words: &mut Vec<u16>,
    hdr_buf: &mut Vec<u8>,
    body_buf: &mut Vec<u8>,
    dst: &mut Vec<u8>,
) -> Result<()> {
    let n = symbols.len();
    if n == 0 {
        return Ok(());
    }
    let nbytes = n.div_ceil(8);
    let padded_nbytes = nbytes.next_multiple_of(4);
    let start = dst.len();
    dst.resize(start + 4 + padded_nbytes, 0);
    let k_right = pack_eq_bytes(symbols, right_sym, &mut dst[start + 4..start + 4 + nbytes]);
    if k_right == 0 {
        dst.truncate(start + 4);
        dst[start..start + 4].copy_from_slice(&[1, 0, BitmapMarker::AllZero.to_byte(), 0]);
        return Ok(());
    }
    if k_right == n {
        dst.truncate(start + 4);
        dst[start..start + 4].copy_from_slice(&[1, 0, BitmapMarker::AllOne.to_byte(), 0]);
        return Ok(());
    }
    if !pha_enabled || nbytes < BM_PHA_MIN_BYTES {
        dst[start..start + 4].copy_from_slice(&[1, 0, BitmapMarker::Raw.to_byte(), 0]);
        return Ok(());
    }

    hdr_buf.clear();
    body_buf.clear();
    write_split_node_bitmap(
        &dst[start + 4..start + 4 + nbytes],
        n,
        k_right,
        0,
        true,
        true,
        rans_words,
        hdr_buf,
        body_buf,
    )?;
    if hdr_buf.first().copied() == Some(BitmapMarker::Raw.to_byte()) {
        dst[start..start + 4].copy_from_slice(&[1, 0, BitmapMarker::Raw.to_byte(), 0]);
        return Ok(());
    }
    dst.truncate(start);
    finish_buffered_frame(hdr_buf, body_buf, dst)
}

/// Encodes one non-empty block of leaf `ranks` (`1..=MAX_BYTE_BLOCK_SIZE`) under `tree` into
/// `dst`, padded to a multiple of `4` bytes.
#[expect(clippy::too_many_arguments)]
pub(crate) fn encode_block_ranks(
    tree: &PivcoTree,
    ranks: &[u8],
    root_mapping: Option<(&[u8; 256], u8)>,
    pha_enabled: bool,
    bm_scratch: &mut [u8],
    arena: &mut [Vec<u8>],
    rans_words: &mut Vec<u16>,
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
            if !pha_enabled {
                // Direct-to-`dst` for all `PH` blocks: every internal node emits at most 1 byte
                // (`both_leaves`) or 3 bytes (`Raw` + `k_right: u16`), so we reserve the exact
                // 4-byte-aligned header slot `b0_max` up front and write the entire body straight
                // into `dst` (zero `body_buf` copy when no node collapses to `AllZero`/`AllOne`).
                let max_hdr_len = usize::from(tree.ph_max_hdr_len);
                let b0_max = (2 + max_hdr_len + 3) & !3;
                let block_start = dst.len();
                dst.resize(block_start + b0_max, 0);
                hdr_buf.clear();
                encode_internal_node(
                    tree,
                    0,
                    ranks,
                    root_mapping,
                    false,
                    bm_scratch,
                    arena,
                    rans_words,
                    hdr_buf,
                    dst,
                )?;
                return finish_direct_ph_frame(hdr_buf, dst, block_start, b0_max);
            }

            hdr_buf.clear();
            body_buf.clear();
            encode_internal_node(
                tree,
                0,
                ranks,
                root_mapping,
                pha_enabled,
                bm_scratch,
                arena,
                rans_words,
                hdr_buf,
                body_buf,
            )?;

            finish_buffered_frame(hdr_buf, body_buf, dst)
        }
    }
}

#[expect(clippy::too_many_arguments)]
fn encode_internal_node(
    tree: &PivcoTree,
    node_idx: u16,
    ranks: &[u8],
    root_mapping: Option<(&[u8; 256], u8)>,
    pha_enabled: bool,
    bm_scratch: &mut [u8],
    arena: &mut [Vec<u8>],
    rans_words: &mut Vec<u16>,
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

            write_split_node_bitmap(
                &bm_scratch[..nbytes],
                n,
                k_right,
                usize::from(*tree_depth),
                both_leaves,
                pha_enabled,
                rans_words,
                hdr_out,
                body_out,
            )?;

            let k_left = n - k_right;
            if k_left > 0
                && let ChildSpec::Node(l_idx) = *left_child
            {
                encode_internal_node(
                    tree,
                    l_idx,
                    &left_buf[..k_left],
                    None,
                    pha_enabled,
                    bm_scratch,
                    rest2,
                    rans_words,
                    hdr_out,
                    body_out,
                )?;
            }
            if k_right > 0
                && let ChildSpec::Node(r_idx) = *right_child
            {
                encode_internal_node(
                    tree,
                    r_idx,
                    &right_buf[..k_right],
                    None,
                    pha_enabled,
                    bm_scratch,
                    rest2,
                    rans_words,
                    hdr_out,
                    body_out,
                )?;
            }
            Ok(())
        }
    }
}
