// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Inside-Block Split block encoder: partitions a block's leaf ranks down the tree using 2-buffer
//! in-place ping-pong compaction and emits a 4-byte-padded block payload
//! (`[hdr_len: u16][node_headers][pad 0..3][body][pad 0..3]` for internal-root trees).

use alloc::vec::Vec;

use crate::bitmap_rans::write_node_bitmap;
use crate::error::Result;
use crate::error::pivco_err;
use crate::simd::PARTITION_SLACK;
use crate::simd::pack_eq_bytes;
use crate::simd::pack_flat_codes;
use crate::simd::partition_ranks_in_place_for_children;
use crate::tree::ChildSpec;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;

/// Predicts `hdr_buf.len()` assuming every internal node emits a `Raw` bitmap header
/// (`1` marker byte, plus `2` `k_right: u16` bytes whenever `!both_leaves`).
#[inline]
fn predicted_raw_hdr_len(tree: &PivcoTree) -> usize {
    let mut len = 0usize;
    for node in &tree.nodes {
        if let PivcoNode::Internal {
            left_child,
            right_child,
            ..
        } = node
        {
            let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                && matches!(right_child, ChildSpec::Leaf(_));
            len += 1 + 2 * usize::from(!both_leaves);
        }
    }
    len
}

#[inline]
fn finish_direct_internal_frame(
    hdr_buf: &[u8],
    dst: &mut Vec<u8>,
    start: usize,
    b0_pred: usize,
) -> Result<()> {
    let body_base = start + b0_pred;
    let hdr_len = hdr_buf.len();
    let Ok(hdr_len_u16) = u16::try_from(hdr_len) else {
        dst.truncate(start);
        return Err(pivco_err!("PIVCO block hdr_len {hdr_len} exceeds u16::MAX"));
    };
    let actual_b0 = (2 + hdr_len + 3) & !3;
    let body_len = dst.len() - body_base;

    if actual_b0 < b0_pred {
        dst.copy_within(body_base..body_base + body_len, start + actual_b0);
        dst.truncate(start + actual_b0 + body_len);
        dst[start + 2 + hdr_len..start + actual_b0].fill(0);
    } else if actual_b0 > b0_pred {
        dst.resize(start + actual_b0 + body_len, 0);
        dst.copy_within(body_base..body_base + body_len, start + actual_b0);
        dst[start + 2 + hdr_len..start + actual_b0].fill(0);
    }
    dst[start..start + 2].copy_from_slice(&hdr_len_u16.to_le_bytes());
    dst[start + 2..start + 2 + hdr_len].copy_from_slice(hdr_buf);

    let body_pad = (4 - (body_len & 3)) & 3;
    if body_pad > 0 {
        dst.extend_from_slice(&[0u8; 3][..body_pad]);
    }
    Ok(())
}

/// Fast-path encoder for 2-symbol (`both_leaves`) root trees on trusted input bytes: builds the
/// root bitmap directly from `symbols[i] == right_sym` in a single SIMD pass and writes the block
/// straight into `dst` without touching `ranks_root`, `alt_buf`, or a `body_buf`.
pub(crate) fn encode_two_leaf_block_trusted(
    symbols: &[u8],
    right_sym: u8,
    pha_enabled: bool,
    bm_scratch: &mut [u8],
    rans_words: &mut Vec<u16>,
    hdr_buf: &mut Vec<u8>,
    dst: &mut Vec<u8>,
) -> Result<()> {
    let n = symbols.len();
    if n == 0 {
        return Ok(());
    }
    let nbytes = n.div_ceil(8);
    hdr_buf.clear();
    if hdr_buf.capacity() < 16 {
        hdr_buf.reserve(16 - hdr_buf.capacity());
    }
    let start = dst.len();
    let b0_pred = 4usize;
    let body_base = start + b0_pred;
    dst.reserve(b0_pred + nbytes + 8);
    dst.resize(body_base, 0);

    let k_right = pack_eq_bytes(symbols, right_sym, &mut bm_scratch[..nbytes]);
    write_node_bitmap(
        &bm_scratch[..nbytes],
        n,
        k_right,
        0,
        true,
        pha_enabled,
        rans_words,
        hdr_buf,
        dst,
        body_base,
    );
    finish_direct_internal_frame(hdr_buf, dst, start, b0_pred)
}

/// Encodes one non-empty block of `n` leaf ranks (`ranks_buf[..n]`, with `PARTITION_SLACK`
/// writable bytes past `n`) under `tree` directly into `dst`, padded to a multiple of `4` bytes.
#[expect(clippy::too_many_arguments)]
pub(crate) fn encode_block_ranks(
    tree: &PivcoTree,
    ranks_buf: &mut [u8],
    n: usize,
    pha_enabled: bool,
    bm_scratch: &mut [u8],
    rans_words: &mut Vec<u16>,
    alt_buf: &mut [u8],
    hdr_buf: &mut Vec<u8>,
    dst: &mut Vec<u8>,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    debug_assert!(ranks_buf.len() >= n + PARTITION_SLACK);

    match &tree.nodes[0] {
        PivcoNode::SingleLeaf { .. } => Ok(()),
        PivcoNode::Flat {
            depth, base_rank, ..
        } => {
            let start = dst.len();
            pack_flat_codes(*depth, &ranks_buf[..n], *base_rank, dst);
            let nbytes = dst.len() - start;
            let pad = (4 - (nbytes & 3)) & 3;
            if pad > 0 {
                dst.extend_from_slice(&[0u8; 3][..pad]);
            }
            Ok(())
        }
        PivcoNode::Internal { .. } => {
            hdr_buf.clear();
            if hdr_buf.capacity() < 256 {
                hdr_buf.reserve(256 - hdr_buf.capacity());
            }

            let start = dst.len();
            let b0_pred = (2 + predicted_raw_hdr_len(tree) + 3) & !3;
            let body_base = start + b0_pred;
            dst.reserve(b0_pred + n + (n >> 2) + 64);
            dst.resize(body_base, 0);

            encode_internal_node(
                tree,
                0,
                ranks_buf,
                n,
                pha_enabled,
                bm_scratch,
                rans_words,
                alt_buf,
                hdr_buf,
                dst,
                body_base,
            );
            finish_direct_internal_frame(hdr_buf, dst, start, b0_pred)
        }
    }
}

#[expect(clippy::too_many_arguments)]
fn encode_internal_node(
    tree: &PivcoTree,
    node_idx: u16,
    ranks_buf: &mut [u8],
    n: usize,
    pha_enabled: bool,
    bm_scratch: &mut [u8],
    rans_words: &mut Vec<u16>,
    alt_buf: &mut [u8],
    hdr_out: &mut Vec<u8>,
    body_out: &mut Vec<u8>,
    body_base: usize,
) {
    if n == 0 {
        return;
    }
    debug_assert!(ranks_buf.len() >= n + PARTITION_SLACK);

    match &tree.nodes[usize::from(node_idx)] {
        PivcoNode::SingleLeaf { .. } => {}
        PivcoNode::Flat {
            depth, base_rank, ..
        } => {
            pack_flat_codes(*depth, &ranks_buf[..n], *base_rank, body_out);
        }
        PivcoNode::Internal {
            tree_depth,
            pivot_rank,
            left_child,
            right_child,
        } => {
            let nbytes = n.div_ceil(8);
            let stride = n + PARTITION_SLACK;

            let need_left = matches!(left_child, ChildSpec::Node(_));
            let need_right = matches!(right_child, ChildSpec::Node(_));
            let both_leaves = !need_left && !need_right;
            debug_assert!(!need_right || alt_buf.len() >= stride);
            let k_right = partition_ranks_in_place_for_children(
                &mut ranks_buf[..stride],
                n,
                *pivot_rank,
                &mut bm_scratch[..nbytes],
                if need_right {
                    &mut alt_buf[..stride]
                } else {
                    &mut []
                },
                need_left,
                need_right,
            );
            if n & 7 != 0 {
                bm_scratch[nbytes - 1] &= (1u8 << (n & 7)) - 1;
            }
            let k_left = n - k_right;
            write_node_bitmap(
                &bm_scratch[..nbytes],
                n,
                k_right,
                usize::from(*tree_depth),
                both_leaves,
                pha_enabled,
                rans_words,
                hdr_out,
                body_out,
                body_base,
            );

            if let ChildSpec::Node(l_idx) = left_child
                && k_left > 0
            {
                let alt_for_left = if need_right {
                    &mut alt_buf[k_right..]
                } else {
                    &mut alt_buf[..]
                };
                encode_internal_node(
                    tree,
                    *l_idx,
                    &mut ranks_buf[..k_left + PARTITION_SLACK],
                    k_left,
                    pha_enabled,
                    bm_scratch,
                    rans_words,
                    alt_for_left,
                    hdr_out,
                    body_out,
                    body_base,
                );
            }
            if let ChildSpec::Node(r_idx) = right_child
                && k_right > 0
            {
                match tree.nodes[usize::from(*r_idx)] {
                    PivcoNode::SingleLeaf { .. } => {}
                    PivcoNode::Flat { depth, base_rank } => {
                        pack_flat_codes(depth, &alt_buf[..k_right], base_rank, body_out);
                    }
                    PivcoNode::Internal { .. } => {
                        ranks_buf[..k_right].copy_from_slice(&alt_buf[..k_right]);
                        encode_internal_node(
                            tree,
                            *r_idx,
                            &mut ranks_buf[..k_right + PARTITION_SLACK],
                            k_right,
                            pha_enabled,
                            bm_scratch,
                            rans_words,
                            &mut alt_buf[..],
                            hdr_out,
                            body_out,
                            body_base,
                        );
                    }
                }
            }
        }
    }
}
