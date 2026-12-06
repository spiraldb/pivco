// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Inside-Block Split `PH` / `PHA` block encoder: partitions a block's leaf ranks down the tree
//! and emits a 4-byte-padded block payload matching `FORMAT.md`.

use alloc::vec::Vec;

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

/// Fast path for a 2-leaf root internal node when every byte in `symbols` is already known to be
/// one of the tree's two leaves: packs `symbols[i] == right_sym` directly into `bm_scratch` and
/// emits the 4-byte-padded block payload into `dst` without touching `ranks_root` or `part_arena`.
#[expect(clippy::too_many_arguments)]
pub(crate) fn encode_two_leaf_block_trusted(
    symbols: &[u8],
    right_sym: u8,
    pha_enabled: bool,
    bm_scratch: &mut [u8],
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
    hdr_buf.clear();
    body_buf.clear();
    let k_right = pack_eq_bytes(symbols, right_sym, &mut bm_scratch[..nbytes]);
    write_split_node_bitmap(
        &bm_scratch[..nbytes],
        n,
        k_right,
        0,
        true,
        pha_enabled,
        rans_words,
        hdr_buf,
        body_buf,
    )?;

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

/// Encodes one non-empty block of leaf `ranks` (`1..=MAX_BYTE_BLOCK_SIZE`) under `tree` into
/// `dst`, padded to a multiple of `4` bytes.
#[expect(clippy::too_many_arguments)]
pub(crate) fn encode_block_ranks(
    tree: &PivcoTree,
    ranks: &[u8],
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
        PivcoNode::Internal {
            pivot_rank,
            left_child,
            right_child,
            ..
        } => {
            if !pha_enabled
                && try_encode_one_split_ph_block(
                    tree,
                    ranks,
                    *pivot_rank,
                    *left_child,
                    *right_child,
                    bm_scratch,
                    arena,
                    dst,
                )?
            {
                return Ok(());
            }

            hdr_buf.clear();
            body_buf.clear();
            encode_internal_node(
                tree,
                0,
                ranks,
                pha_enabled,
                bm_scratch,
                arena,
                rans_words,
                hdr_buf,
                body_buf,
            )?;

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

/// Direct-to-`dst` fast path for 1-split `PH` blocks (`I(Flat/Leaf, Flat/Leaf)`): header length is
/// known immediately from `k_right`, so we write the header, raw bitmap, and both flat payloads
/// straight into `dst` with zero `body_buf` copy.
#[expect(clippy::too_many_arguments)]
fn try_encode_one_split_ph_block(
    tree: &PivcoTree,
    ranks: &[u8],
    pivot_rank: u8,
    left_child: ChildSpec,
    right_child: ChildSpec,
    bm_scratch: &mut [u8],
    arena: &mut [Vec<u8>],
    dst: &mut Vec<u8>,
) -> Result<bool> {
    let left_flat = match left_child {
        ChildSpec::Leaf(_) => Some(None),
        ChildSpec::Node(idx) => match tree.nodes[usize::from(idx)] {
            PivcoNode::Flat {
                depth, base_rank, ..
            } => Some(Some((depth, base_rank))),
            _ => None,
        },
    };
    let right_flat = match right_child {
        ChildSpec::Leaf(_) => Some(None),
        ChildSpec::Node(idx) => match tree.nodes[usize::from(idx)] {
            PivcoNode::Flat {
                depth, base_rank, ..
            } => Some(Some((depth, base_rank))),
            _ => None,
        },
    };
    let (Some(lf), Some(rf)) = (left_flat, right_flat) else {
        return Ok(false);
    };

    let n = ranks.len();
    let keep_left = lf.is_some();
    let keep_right = rf.is_some();
    let (level, _) = arena
        .split_first_mut()
        .ok_or_else(|| pivco_err!("Pivco tree is deeper than its partition arena"))?;
    let stride = n + PARTITION_SLACK;
    if level.len() < 2 * stride {
        level.resize(2 * stride, 0);
    }
    let (left_buf, right_buf) = level.split_at_mut(stride);
    let nbytes = n.div_ceil(8);
    let k_right = partition_ranks_for_children(
        ranks,
        pivot_rank,
        &mut bm_scratch[..nbytes],
        left_buf,
        right_buf,
        keep_left,
        keep_right,
    );
    if n & 7 != 0 {
        bm_scratch[nbytes - 1] &= (1u8 << (n & 7)) - 1;
    }
    let k_left = n - k_right;
    let body_start;
    if k_right == 0 || k_right == n {
        let marker = if k_right == 0 {
            BitmapMarker::AllZero.to_byte()
        } else {
            BitmapMarker::AllOne.to_byte()
        };
        dst.extend_from_slice(&[1, 0, marker, 0]);
        body_start = dst.len();
    } else if !keep_left && !keep_right {
        dst.extend_from_slice(&[1, 0, BitmapMarker::Raw.to_byte(), 0]);
        body_start = dst.len();
        dst.extend_from_slice(&bm_scratch[..nbytes]);
    } else {
        let kr_u16 = u16::try_from(k_right)
            .map_err(|_| pivco_err!("PIVCO node n_right {k_right} exceeds u16::MAX"))?;
        let [lo, hi] = kr_u16.to_le_bytes();
        dst.extend_from_slice(&[3, 0, BitmapMarker::Raw.to_byte(), lo, hi, 0, 0, 0]);
        body_start = dst.len();
        dst.extend_from_slice(&bm_scratch[..nbytes]);
    }
    if k_left > 0
        && let Some((depth, base_rank)) = lf
    {
        pack_flat_codes(depth, &left_buf[..k_left], base_rank, dst);
    }
    if k_right > 0
        && let Some((depth, base_rank)) = rf
    {
        pack_flat_codes(depth, &right_buf[..k_right], base_rank, dst);
    }
    let body_pad = (4 - ((dst.len() - body_start) & 3)) & 3;
    dst.extend(core::iter::repeat_n(0u8, body_pad));
    Ok(true)
}

#[expect(clippy::too_many_arguments)]
fn encode_internal_node(
    tree: &PivcoTree,
    node_idx: u16,
    ranks: &[u8],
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
