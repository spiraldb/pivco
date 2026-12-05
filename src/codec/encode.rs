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
    if !pha_enabled || nbytes < crate::bitmap_rans::BM_PHA_MIN_BYTES {
        let body_pad = (4 - (nbytes & 3)) & 3;
        let start = dst.len();
        dst.resize(start + 4 + nbytes + body_pad, 0);
        let k_right = pack_eq_bytes(symbols, right_sym, &mut dst[start + 4..start + 4 + nbytes]);
        dst[start] = 1;
        dst[start + 1] = 0;
        if k_right == 0 {
            dst[start + 2] = crate::wire::BitmapMarker::AllZero.to_byte();
            dst.truncate(start + 4);
        } else if k_right == n {
            dst[start + 2] = crate::wire::BitmapMarker::AllOne.to_byte();
            dst.truncate(start + 4);
        } else {
            dst[start + 2] = crate::wire::BitmapMarker::Raw.to_byte();
        }
        return Ok(());
    }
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
        PivcoNode::Internal { .. } => {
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
            let need_left = matches!(left_child, ChildSpec::Node(_));
            let need_right = matches!(right_child, ChildSpec::Node(_));
            let both_leaves = !need_left && !need_right;
            let nbytes = n.div_ceil(8);
            let direct_raw = !pha_enabled || nbytes < crate::bitmap_rans::BM_PHA_MIN_BYTES;

            let (k_right, rest2_opt, child_buf_len) = if both_leaves {
                let k_right = if direct_raw {
                    let body_start = body_out.len();
                    body_out.resize(body_start + nbytes, 0);
                    let bm_dst = &mut body_out[body_start..body_start + nbytes];
                    let kr = partition_ranks_for_children(
                        ranks,
                        *pivot_rank,
                        bm_dst,
                        &mut [],
                        &mut [],
                        false,
                        false,
                    );
                    if kr == 0 {
                        body_out.truncate(body_start);
                        hdr_out.push(crate::wire::BitmapMarker::AllZero.to_byte());
                    } else if kr == n {
                        body_out.truncate(body_start);
                        hdr_out.push(crate::wire::BitmapMarker::AllOne.to_byte());
                    } else {
                        if n & 7 != 0 {
                            bm_dst[nbytes - 1] &= (1u8 << (n & 7)) - 1;
                        }
                        hdr_out.push(crate::wire::BitmapMarker::Raw.to_byte());
                    }
                    return Ok(());
                } else {
                    partition_ranks_for_children(
                        ranks,
                        *pivot_rank,
                        &mut bm_scratch[..nbytes],
                        &mut [],
                        &mut [],
                        false,
                        false,
                    )
                };
                (k_right, None, 0usize)
            } else {
                let (level, rest2) = arena
                    .split_first_mut()
                    .ok_or_else(|| pivco_err!("Pivco tree is deeper than its partition arena"))?;
                let stride = n + PARTITION_SLACK;
                let need_bufs = usize::from(need_left) + usize::from(need_right);
                let needed = need_bufs * stride;
                if level.len() < needed {
                    level.resize(needed, 0);
                }
                let (left_buf, right_buf) = match (need_left, need_right) {
                    (true, true) => level.split_at_mut(stride),
                    (true, false) => (&mut level[..stride], &mut [][..]),
                    (false, true) => (&mut [][..], &mut level[..stride]),
                    (false, false) => unreachable!(),
                };
                let kr = if direct_raw {
                    let body_start = body_out.len();
                    body_out.resize(body_start + nbytes, 0);
                    let bm_dst = &mut body_out[body_start..body_start + nbytes];
                    let kr = partition_ranks_for_children(
                        ranks,
                        *pivot_rank,
                        bm_dst,
                        left_buf,
                        right_buf,
                        need_left,
                        need_right,
                    );
                    if kr == 0 {
                        body_out.truncate(body_start);
                        hdr_out.push(crate::wire::BitmapMarker::AllZero.to_byte());
                    } else if kr == n {
                        body_out.truncate(body_start);
                        hdr_out.push(crate::wire::BitmapMarker::AllOne.to_byte());
                    } else {
                        if n & 7 != 0 {
                            bm_dst[nbytes - 1] &= (1u8 << (n & 7)) - 1;
                        }
                        let kr_u16 = u16::try_from(kr)
                            .map_err(|_| pivco_err!("PIVCO node n_right {kr} exceeds u16::MAX"))?;
                        hdr_out.push(crate::wire::BitmapMarker::Raw.to_byte());
                        hdr_out.extend_from_slice(&kr_u16.to_le_bytes());
                    }
                    kr
                } else {
                    let kr = partition_ranks_for_children(
                        ranks,
                        *pivot_rank,
                        &mut bm_scratch[..nbytes],
                        left_buf,
                        right_buf,
                        need_left,
                        need_right,
                    );
                    if n & 7 != 0 {
                        bm_scratch[nbytes - 1] &= (1u8 << (n & 7)) - 1;
                    }
                    write_split_node_bitmap(
                        &bm_scratch[..nbytes],
                        n,
                        kr,
                        usize::from(*tree_depth),
                        false,
                        pha_enabled,
                        rans_words,
                        hdr_out,
                        body_out,
                    )?;
                    kr
                };
                (kr, Some((level, rest2)), stride)
            };

            if both_leaves {
                if n & 7 != 0 {
                    bm_scratch[nbytes - 1] &= (1u8 << (n & 7)) - 1;
                }
                write_split_node_bitmap(
                    &bm_scratch[..nbytes],
                    n,
                    k_right,
                    usize::from(*tree_depth),
                    true,
                    pha_enabled,
                    rans_words,
                    hdr_out,
                    body_out,
                )?;
                return Ok(());
            }

            let Some((level, rest2)) = rest2_opt else {
                unreachable!()
            };
            let k_left = n - k_right;
            let (left_buf, right_buf) = match (need_left, need_right) {
                (true, true) => level.split_at_mut(child_buf_len),
                (true, false) => (&mut level[..child_buf_len], &mut [][..]),
                (false, true) => (&mut [][..], &mut level[..child_buf_len]),
                (false, false) => unreachable!(),
            };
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
