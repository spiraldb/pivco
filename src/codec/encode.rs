// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Inside-Block Split block encoder: partitions a block's leaf ranks down the tree using 2-buffer
//! in-place ping-pong compaction and emits a 4-byte-padded block payload
//! (`[hdr_len: u16][node_headers][pad 0..3][body][pad 0..3]` for internal-root trees).

use alloc::vec::Vec;

use crate::bitmap_rans::node_may_compress_pha;
use crate::bitmap_rans::write_node_bitmap;
use crate::error::Result;
use crate::error::pivco_err;
use crate::simd::PARTITION_SLACK;
use crate::simd::pack_eq_bytes;
use crate::simd::pack_flat_codes;
use crate::simd::part_quad;
use crate::simd::partition_ranks_in_place_for_children;
use crate::simd::quad_stratified64;
use crate::tree::ChildSpec;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;
use crate::wire::BitmapMarker;

/// Minimum active node length at which 2-level `RawQuad` (`0x05`) encoding is emitted.
const MIN_RAW_QUAD_LEN: usize = 128;

/// Maximum number of non-leaf grandchildren (`0..=2`) at which `RawQuad` is emitted.
const MAX_RAW_QUAD_SLOTS: usize = 2;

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
/// straight into `dst` without touching `ranks_root`, `part_arena`, or a `body_buf`.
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

            if n >= MIN_RAW_QUAD_LEN
                && let (ChildSpec::Node(l_idx), ChildSpec::Node(r_idx)) =
                    (*left_child, *right_child)
                && let (
                    PivcoNode::Internal {
                        tree_depth: depth_l,
                        pivot_rank: piv_l,
                        left_child: c0,
                        right_child: c1,
                    },
                    PivcoNode::Internal {
                        tree_depth: depth_r,
                        pivot_rank: piv_r,
                        left_child: c2,
                        right_child: c3,
                    },
                ) = (
                    tree.nodes[usize::from(l_idx)],
                    tree.nodes[usize::from(r_idx)],
                )
            {
                let specs = [c0, c1, c2, c3];
                let mut emit_mask = 0u8;
                let mut slot_of = [0usize; 4];
                let mut n_slots = 0usize;
                for q in 0..4 {
                    if matches!(specs[q], ChildSpec::Node(_)) {
                        emit_mask |= 1u8 << q;
                        slot_of[q] = n_slots;
                        n_slots += 1;
                    }
                }
                // Emit `RawQuad` only when neither `L` nor `R` has two `Node` children (i.e., both
                // `L` and `R` have at least one `Leaf` child, so 2-level binary cannot exploit
                // `P16REV` 2-for-1 partition or `VecVec` complement merge on a `(Node, Node)` child).
                let shape_ok = n_slots <= MAX_RAW_QUAD_SLOTS
                    && (emit_mask & 0b0011) != 0b0011
                    && (emit_mask & 0b1100) != 0b1100;
                let pre_ok = shape_ok
                    && if pha_enabled {
                        let qs = quad_stratified64(&ranks_buf[..n], piv_l, *pivot_rank, piv_r);
                        let s_left = qs[0] + qs[1];
                        let s_right = qs[2] + qs[3];
                        let min_root = s_left.min(s_right);
                        let min_left = qs[0].min(qs[1]);
                        let min_right = qs[2].min(qs[3]);
                        let est_left = (n * s_left) >> 6;
                        let est_right = n - est_left;
                        let p_ok = if n <= 1144 {
                            min_root > 2
                        } else {
                            min_root > 15
                        };
                        let l_ok = s_left > 0
                            && if est_left <= 1144 {
                                min_left * 16 > s_left
                            } else {
                                min_left * 4 >= s_left
                            };
                        let r_ok = s_right > 0
                            && if est_right <= 1144 {
                                min_right * 16 > s_right
                            } else {
                                min_right * 4 >= s_right
                            };
                        p_ok && l_ok && r_ok
                    } else {
                        true
                    };
                if pre_ok {
                    debug_assert!(alt_buf.len() >= n_slots * stride);
                    debug_assert!(bm_scratch.len() >= 2 * nbytes);
                    let (plane0, plane1_rest) = bm_scratch.split_at_mut(nbytes);
                    let plane1 = &mut plane1_rest[..nbytes];
                    let ns = part_quad(
                        &ranks_buf[..n],
                        piv_l,
                        *pivot_rank,
                        piv_r,
                        plane0,
                        plane1,
                        emit_mask,
                        alt_buf,
                        slot_of,
                        stride,
                    );
                    let non_const = ns[0] > 0 && ns[1] > 0 && ns[2] > 0 && ns[3] > 0;
                    let pha_ok = !pha_enabled || {
                        let l_both_leaves =
                            matches!(c0, ChildSpec::Leaf(_)) && matches!(c1, ChildSpec::Leaf(_));
                        let r_both_leaves =
                            matches!(c2, ChildSpec::Leaf(_)) && matches!(c3, ChildSpec::Leaf(_));
                        !node_may_compress_pha(n, ns[2] + ns[3], usize::from(*tree_depth), false)
                            && !node_may_compress_pha(
                                ns[0] + ns[1],
                                ns[1],
                                usize::from(depth_l),
                                l_both_leaves,
                            )
                            && !node_may_compress_pha(
                                ns[2] + ns[3],
                                ns[3],
                                usize::from(depth_r),
                                r_both_leaves,
                            )
                    };
                    if non_const && pha_ok {
                        hdr_out.push(BitmapMarker::RawQuad.to_byte());
                        hdr_out.extend_from_slice(&(ns[1] as u16).to_le_bytes());
                        hdr_out.extend_from_slice(&(ns[2] as u16).to_le_bytes());
                        hdr_out.extend_from_slice(&(ns[3] as u16).to_le_bytes());
                        body_out.extend_from_slice(plane0);
                        body_out.extend_from_slice(plane1);

                        let mut q = 0usize;
                        while q < 4 {
                            match specs[q] {
                                ChildSpec::Leaf(_) => {}
                                ChildSpec::Node(c_idx) => match tree.nodes[usize::from(c_idx)] {
                                    PivcoNode::SingleLeaf { .. } => {}
                                    PivcoNode::Flat { depth, base_rank } => {
                                        let base = slot_of[q] * stride;
                                        pack_flat_codes(
                                            depth,
                                            &alt_buf[base..base + ns[q]],
                                            base_rank,
                                            body_out,
                                        );
                                    }
                                    PivcoNode::Internal { .. } => break,
                                },
                            }
                            q += 1;
                        }
                        if q < 4 {
                            // If `q` is the only remaining non-leaf child (`((emit_mask >> (q + 1)) == 0)`),
                            // swap `alt_buf[base..base + child_stride]` and `ranks_buf` with ZERO copies!
                            if (emit_mask >> (q + 1)) == 0 {
                                let ChildSpec::Node(c_idx) = specs[q] else {
                                    unreachable!()
                                };
                                let base = slot_of[q] * stride;
                                let len_q = ns[q];
                                let child_stride = len_q + PARTITION_SLACK;
                                if alt_buf.len().saturating_sub(base + child_stride)
                                    >= 2 * child_stride
                                {
                                    let (head, tail) = alt_buf.split_at_mut(base + child_stride);
                                    encode_internal_node(
                                        tree,
                                        c_idx,
                                        &mut head[base..base + child_stride],
                                        len_q,
                                        pha_enabled,
                                        bm_scratch,
                                        rans_words,
                                        tail,
                                        hdr_out,
                                        body_out,
                                        body_base,
                                    );
                                } else if base == 0 && ranks_buf.len() >= 2 * child_stride {
                                    encode_internal_node(
                                        tree,
                                        c_idx,
                                        &mut alt_buf[..child_stride],
                                        len_q,
                                        pha_enabled,
                                        bm_scratch,
                                        rans_words,
                                        ranks_buf,
                                        hdr_out,
                                        body_out,
                                        body_base,
                                    );
                                } else {
                                    ranks_buf[..len_q]
                                        .copy_from_slice(&alt_buf[base..base + len_q]);
                                    encode_internal_node(
                                        tree,
                                        c_idx,
                                        &mut ranks_buf[..child_stride],
                                        len_q,
                                        pha_enabled,
                                        bm_scratch,
                                        rans_words,
                                        alt_buf,
                                        hdr_out,
                                        body_out,
                                        body_base,
                                    );
                                }
                            } else {
                                let mut packed_off = 0usize;
                                let mut rem_offs = [0usize; 4];
                                for j in q..4 {
                                    if ((emit_mask >> j) & 1) != 0 {
                                        let src_base = slot_of[j] * stride;
                                        debug_assert!(src_base >= packed_off);
                                        if src_base != packed_off {
                                            alt_buf.copy_within(
                                                src_base..src_base + ns[j],
                                                packed_off,
                                            );
                                        }
                                        rem_offs[j] = packed_off;
                                        packed_off += ns[j] + PARTITION_SLACK;
                                    }
                                }

                                for j in q..4 {
                                    if let ChildSpec::Node(c_idx) = specs[j] {
                                        let off = rem_offs[j];
                                        let len_j = ns[j];
                                        let child_stride = len_j + PARTITION_SLACK;
                                        match tree.nodes[usize::from(c_idx)] {
                                            PivcoNode::SingleLeaf { .. } => {}
                                            PivcoNode::Flat { depth, base_rank } => {
                                                pack_flat_codes(
                                                    depth,
                                                    &alt_buf[off..off + len_j],
                                                    base_rank,
                                                    body_out,
                                                );
                                            }
                                            PivcoNode::Internal { .. } => {
                                                if alt_buf.len().saturating_sub(packed_off)
                                                    >= 2 * child_stride
                                                {
                                                    let (head, tail) =
                                                        alt_buf.split_at_mut(packed_off);
                                                    encode_internal_node(
                                                        tree,
                                                        c_idx,
                                                        &mut head[off..off + child_stride],
                                                        len_j,
                                                        pha_enabled,
                                                        bm_scratch,
                                                        rans_words,
                                                        tail,
                                                        hdr_out,
                                                        body_out,
                                                        body_base,
                                                    );
                                                } else {
                                                    ranks_buf[..len_j].copy_from_slice(
                                                        &alt_buf[off..off + len_j],
                                                    );
                                                    encode_internal_node(
                                                        tree,
                                                        c_idx,
                                                        &mut ranks_buf[..child_stride],
                                                        len_j,
                                                        pha_enabled,
                                                        bm_scratch,
                                                        rans_words,
                                                        &mut alt_buf[packed_off..],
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
                        }
                        return;
                    }
                }
            }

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
