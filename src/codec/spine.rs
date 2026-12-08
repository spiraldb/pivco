// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Direct spine-walking bitmap predicate pushdown (`Eq` / `NotEq` and `Lt`..`Gte`).

#![expect(clippy::cast_possible_truncation)]

use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;

use super::DecodeWorkspace;
use super::grow_sym_arena;
use super::page_split_shift;
use super::read_raw_quad_planes;
use super::skip_subtree;
use super::split_internal_block;
use super::verify_zero_tail_pad;
use crate::bitmap_rans::DenseBitmap;
use crate::bitmap_rans::read_dense_bitmap_into_bytes;
use crate::bytes::PackedBits;
use crate::simd::MERGE_OVERREAD;
use crate::simd::merge_cst_cst;
use crate::simd::merge_cst_vec_in_place;
use crate::simd::merge_quad;
use crate::simd::merge_quad_in_place_single;
use crate::simd::merge_vec_cst_in_place;
use crate::simd::popcount_bits;
use crate::simd::quad_counts;
use crate::simd::unpack_flat_codes;
use crate::tree::ChildSpec;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;
use crate::wire::BitmapMarker;

/// Spine predicate target in DFS rank space (`0..num_leaves`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RankPredicate {
    /// `rank == target_rank` (valid in all tree modes).
    Eq(u8),
    /// `rank < split_rank` (exact range `< threshold` in `OrderPreserving` mode).
    Lt(u8),
}

impl DecodeWorkspace {
    /// Adapts the direct packed-result path from PR #89 to the shared validated bitmap reader.
    /// A predicate answered by the root already has its result in packed form.
    pub(crate) fn eval_spine_block_into_bits(
        &mut self,
        tree: &PivcoTree,
        block_len: usize,
        pred: RankPredicate,
        negate: bool,
        wire: &[u8],
        bits: &mut PackedBits<'_>,
    ) -> Result<()> {
        if block_len == 0 {
            return verify_zero_tail_pad(wire, 0);
        }
        if let Some(invert) = root_only_decision(tree, pred) {
            let (hdr, body) = split_internal_block(wire)?;
            // RawQuad combines two tree levels and needs the existing four-way evaluator.
            let marker = hdr
                .first()
                .copied()
                .ok_or_else(|| crate::error::pivco_err!("Truncated PIVCO node_headers in spine"))?;
            let marker = BitmapMarker::from_byte(marker)?;
            if marker != BitmapMarker::RawQuad {
                let PivcoNode::Internal {
                    left_child,
                    right_child,
                    ..
                } = &tree.nodes[0]
                else {
                    unreachable!("root_only_decision requires an internal root")
                };
                let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                    && matches!(right_child, ChildSpec::Leaf(_));
                // Raw and constant bitmaps borrow the wire directly. Only
                // compressed bitmaps need a materialized scratch bitmap.
                let scratch_bytes = if matches!(
                    marker,
                    BitmapMarker::Rans { .. }
                        | BitmapMarker::SparseOnes
                        | BitmapMarker::SparseZeros
                ) {
                    block_len.div_ceil(8)
                } else {
                    0
                };
                grow_sym_arena(&mut self.bm_stack, scratch_bytes);
                let (bm, hdr_nr) = read_dense_bitmap_into_bytes(
                    hdr,
                    &mut 0,
                    body,
                    &mut 0,
                    block_len,
                    both_leaves,
                    &mut self.bm_stack[..scratch_bytes],
                )?;
                let invert = invert ^ negate;
                match bm {
                    DenseBitmap::AllZero => bits.push_const(block_len, invert),
                    DenseBitmap::AllOne => bits.push_const(block_len, !invert),
                    DenseBitmap::Bytes(bitmap) => {
                        if let Some(nr) = hdr_nr {
                            pivco_ensure_eq!(
                                popcount_bits(bitmap, block_len),
                                nr,
                                "Corrupt PIVCO bitmap popcount mismatch"
                            );
                        }
                        bits.push_packed_bits(bitmap, block_len, invert);
                    }
                }
                return Ok(());
            }
        }
        bits.push_bytes01(self.eval_spine_block(tree, block_len, pred, wire)?, negate);
        Ok(())
    }

    pub(crate) fn eval_spine_block(
        &mut self,
        tree: &PivcoTree,
        block_len: usize,
        pred: RankPredicate,
        block_tree_bytes: &[u8],
    ) -> Result<&[u8]> {
        if block_len == 0 {
            verify_zero_tail_pad(block_tree_bytes, 0)?;
            return Ok(&[]);
        }
        // Each active child occupies the tail of its parent's output: its end
        // stays at `block_len` throughout the spine. The x86 merge kernels bound
        // all reads by the actual slice capacity, so only their trailing SIMD
        // guard is needed. Retain the full-block guard on other architectures.
        let sym_len = if cfg!(target_arch = "x86_64") {
            super::sym_arena_bytes(block_len, false) - super::PAGE_SPLIT_HEADROOM
        } else {
            2 * block_len + MERGE_OVERREAD
        };
        grow_sym_arena(&mut self.sym_arena, sym_len + super::PAGE_SPLIT_HEADROOM);
        let shift0 = page_split_shift(self.sym_arena.as_ptr() as usize, block_len);

        let num_leaves = tree.rank_to_sym.len() as u16;
        match &tree.nodes[0] {
            PivcoNode::SingleLeaf { .. } => {
                verify_zero_tail_pad(block_tree_bytes, 0)?;
                let v = rank_outcome(0, num_leaves, pred).unwrap_or(0);
                self.sym_arena[shift0..shift0 + block_len].fill(v);
                return Ok(&self.sym_arena[shift0..shift0 + block_len]);
            }
            PivcoNode::Flat {
                depth, base_rank, ..
            } => {
                let nbytes = (block_len * usize::from(*depth)).div_ceil(8);
                pivco_ensure!(
                    nbytes <= block_tree_bytes.len(),
                    "Truncated Pivco flat eval"
                );
                verify_zero_tail_pad(block_tree_bytes, nbytes)?;
                if let Some(cst) = rank_outcome(0, num_leaves, pred) {
                    self.sym_arena[shift0..shift0 + block_len].fill(cst);
                } else {
                    eval_flat_mask(
                        *depth,
                        *base_rank,
                        block_len,
                        pred,
                        block_tree_bytes,
                        &mut self.sym_arena[shift0..shift0 + block_len],
                    );
                }
                return Ok(&self.sym_arena[shift0..shift0 + block_len]);
            }
            PivcoNode::Internal { .. } => {}
        }

        let needed_stride = block_len.div_ceil(8);
        if self.bm_stride < needed_stride {
            self.bm_stride = needed_stride;
        }
        let needed_bm = spine_internal_depth(tree, pred) * self.bm_stride;
        grow_sym_arena(&mut self.bm_stack, needed_bm);

        let (hdr, body) = split_internal_block(block_tree_bytes)?;
        let mut hcur = 0usize;
        let mut bcur = 0usize;
        eval_spine_node(
            tree,
            0,
            0,
            num_leaves,
            block_len,
            pred,
            hdr,
            &mut hcur,
            body,
            &mut bcur,
            &mut self.sym_arena[shift0..shift0 + sym_len],
            &mut self.bm_stack,
            self.bm_stride,
        )?;
        Ok(&self.sym_arena[shift0..shift0 + block_len])
    }
}

fn eval_flat_mask(
    depth: u8,
    base_rank: u8,
    n: usize,
    pred: RankPredicate,
    packed: &[u8],
    out01: &mut [u8],
) {
    let mut c2s_mask = [0u8; 256];
    for (code, slot) in c2s_mask.iter_mut().enumerate().take(1usize << depth) {
        let rank = base_rank + (code as u8);
        *slot = match pred {
            RankPredicate::Eq(target) => u8::from(rank == target),
            RankPredicate::Lt(split) => u8::from(rank < split),
        };
    }
    unpack_flat_codes(depth, n, packed, &c2s_mask, out01);
}

/// Returns `Some(invert)` if `pred` is 100% answered by the root node's bitmap (`false` => `bit == 1`
/// is true, `true` => `bit == 0` is true), or `None` if deeper nodes are required.
pub(crate) fn root_only_decision(tree: &PivcoTree, pred: RankPredicate) -> Option<bool> {
    let PivcoNode::Internal {
        pivot_rank,
        left_child,
        right_child,
        ..
    } = &tree.nodes[0]
    else {
        return None;
    };

    match pred {
        RankPredicate::Eq(target_rank) => {
            if target_rank == 0 && *pivot_rank == 1 && matches!(left_child, ChildSpec::Leaf(_)) {
                Some(true) // bit == 0 => true!
            } else if target_rank == *pivot_rank
                && usize::from(*pivot_rank) + 1 == tree.rank_to_sym.len()
                && matches!(right_child, ChildSpec::Leaf(_))
            {
                Some(false) // bit == 1 => true!
            } else {
                None
            }
        }
        RankPredicate::Lt(split_rank) => (split_rank == *pivot_rank).then_some(true),
    }
}

#[inline]
fn rank_outcome(lo_rank: u16, hi_rank: u16, pred: RankPredicate) -> Option<u8> {
    match pred {
        RankPredicate::Eq(t) => {
            let t = u16::from(t);
            if t < lo_rank || t >= hi_rank {
                Some(0)
            } else if lo_rank + 1 == hi_rank && lo_rank == t {
                Some(1)
            } else {
                None
            }
        }
        RankPredicate::Lt(s) => {
            let s = u16::from(s);
            if hi_rank <= s {
                Some(1)
            } else if lo_rank >= s {
                Some(0)
            } else {
                None
            }
        }
    }
}

#[expect(clippy::too_many_arguments)]
fn eval_spine_node(
    tree: &PivcoTree,
    node_idx: u16,
    lo_rank: u16,
    hi_rank: u16,
    n: usize,
    pred: RankPredicate,
    hdr: &[u8],
    hcur: &mut usize,
    body: &[u8],
    bcur: &mut usize,
    out01: &mut [u8],
    bm_stack: &mut [u8],
    bm_stride: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    if let Some(cst) = rank_outcome(lo_rank, hi_rank, pred) {
        out01[..n].fill(cst);
        return Ok(());
    }

    match &tree.nodes[usize::from(node_idx)] {
        PivcoNode::SingleLeaf { .. } => {
            let v = rank_outcome(lo_rank, hi_rank, pred).unwrap_or(0);
            out01[..n].fill(v);
            Ok(())
        }
        PivcoNode::Flat {
            depth, base_rank, ..
        } => {
            let nbytes = (n * usize::from(*depth)).div_ceil(8);
            pivco_ensure!(*bcur + nbytes <= body.len(), "Truncated Pivco flat eval");
            let packed = &body[*bcur..];
            *bcur += nbytes;
            eval_flat_mask(*depth, *base_rank, n, pred, packed, &mut out01[..n]);
            Ok(())
        }
        PivcoNode::Internal {
            pivot_rank,
            left_child,
            right_child,
            ..
        } => {
            if hdr.get(*hcur) == Some(&BitmapMarker::RawQuad.to_byte()) {
                let (specs, ns, [piv_l, piv_p, piv_r], plane0, plane1) = read_raw_quad_planes(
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
                pivco_ensure_eq!(
                    quad_counts(plane0, plane1, n),
                    ns,
                    "Corrupt PIVCO RawQuad bitmap popcount mismatch"
                );
                let bounds = [
                    lo_rank,
                    u16::from(piv_l),
                    u16::from(piv_p),
                    u16::from(piv_r),
                    hi_rank,
                ];
                let outcomes: [Option<u8>; 4] =
                    core::array::from_fn(|q| rank_outcome(bounds[q], bounds[q + 1], pred));
                let leaf_c2s = [
                    outcomes[0].unwrap_or(0),
                    outcomes[1].unwrap_or(0),
                    outcomes[2].unwrap_or(0),
                    outcomes[3].unwrap_or(0),
                ];
                if let Some(aq) = outcomes.iter().position(Option::is_none) {
                    for j in 0..aq {
                        if ns[j] > 0
                            && let ChildSpec::Node(c_idx) = specs[j]
                        {
                            skip_subtree(tree, u16::from(c_idx), ns[j], hdr, hcur, body, bcur)?;
                        }
                    }
                    if ns[aq] > 0 {
                        let ChildSpec::Node(c_idx) = specs[aq] else {
                            unreachable!("single-rank leaf has Some outcome")
                        };
                        let sub_off = n - ns[aq];
                        eval_spine_node(
                            tree,
                            u16::from(c_idx),
                            bounds[aq],
                            bounds[aq + 1],
                            ns[aq],
                            pred,
                            hdr,
                            hcur,
                            body,
                            bcur,
                            &mut out01[sub_off..],
                            bm_stack,
                            bm_stride,
                        )?;
                        let _ = merge_quad_in_place_single(
                            plane0, plane1, n, aq, sub_off, leaf_c2s, out01,
                        );
                    } else {
                        let _ = merge_quad(plane0, plane1, n, 0, leaf_c2s, &[], [0; 4], out01);
                    }
                } else {
                    let _ = merge_quad(plane0, plane1, n, 0, leaf_c2s, &[], [0; 4], out01);
                }
                return Ok(());
            }
            let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                && matches!(right_child, ChildSpec::Leaf(_));
            pivco_ensure!(bm_stack.len() >= bm_stride, "Pivco spine stack overflow");
            let (bm_head, bm_tail) = bm_stack.split_at_mut(bm_stride);
            let (bm, hdr_nr) =
                read_dense_bitmap_into_bytes(hdr, hcur, body, bcur, n, both_leaves, bm_head)?;
            let pivot = u16::from(*pivot_rank);
            let left_const = rank_outcome(lo_rank, pivot, pred);
            let right_const = rank_outcome(pivot, hi_rank, pred);

            let bm_slice: &[u8] = match bm {
                DenseBitmap::AllZero => {
                    if let Some(lc) = left_const {
                        out01[..n].fill(lc);
                        return Ok(());
                    }
                    return match *left_child {
                        ChildSpec::Leaf(_) => unreachable!("single-rank leaf has Some(left_const)"),
                        ChildSpec::Node(l_idx) => eval_spine_node(
                            tree,
                            u16::from(l_idx),
                            lo_rank,
                            pivot,
                            n,
                            pred,
                            hdr,
                            hcur,
                            body,
                            bcur,
                            out01,
                            bm_tail,
                            bm_stride,
                        ),
                    };
                }
                DenseBitmap::AllOne => {
                    if let Some(rc) = right_const {
                        out01[..n].fill(rc);
                        return Ok(());
                    }
                    return match *right_child {
                        ChildSpec::Leaf(_) => {
                            unreachable!("single-rank leaf has Some(right_const)")
                        }
                        ChildSpec::Node(r_idx) => eval_spine_node(
                            tree,
                            u16::from(r_idx),
                            pivot,
                            hi_rank,
                            n,
                            pred,
                            hdr,
                            hcur,
                            body,
                            bcur,
                            out01,
                            bm_tail,
                            bm_stride,
                        ),
                    };
                }
                DenseBitmap::Bytes(slice) => slice,
            };
            let actual_kr = popcount_bits(bm_slice, n);
            if let Some(nr) = hdr_nr {
                pivco_ensure_eq!(actual_kr, nr, "Corrupt PIVCO bitmap popcount mismatch");
            }
            let k_right = actual_kr;
            let k_left = n - k_right;

            match (left_const, right_const) {
                (Some(lc), Some(rc)) => {
                    merge_cst_cst(bm_slice, n, lc, rc, &mut out01[..n]);
                    Ok(())
                }
                (None, Some(rc)) => {
                    if k_left > 0 {
                        match *left_child {
                            ChildSpec::Leaf(_) => {
                                unreachable!("single-rank leaf has Some(left_const)")
                            }
                            ChildSpec::Node(l_idx) => eval_spine_node(
                                tree,
                                u16::from(l_idx),
                                lo_rank,
                                pivot,
                                k_left,
                                pred,
                                hdr,
                                hcur,
                                body,
                                bcur,
                                &mut out01[k_right..],
                                bm_tail,
                                bm_stride,
                            )?,
                        }
                    }
                    let _ = merge_vec_cst_in_place(bm_slice, n, k_right, rc, out01);
                    Ok(())
                }
                (Some(lc), None) => {
                    if k_left > 0
                        && let ChildSpec::Node(l_idx) = *left_child
                    {
                        skip_subtree(tree, u16::from(l_idx), k_left, hdr, hcur, body, bcur)?;
                    }
                    if k_right > 0 {
                        match *right_child {
                            ChildSpec::Leaf(_) => {
                                unreachable!("single-rank leaf has Some(right_const)")
                            }
                            ChildSpec::Node(r_idx) => eval_spine_node(
                                tree,
                                u16::from(r_idx),
                                pivot,
                                hi_rank,
                                k_right,
                                pred,
                                hdr,
                                hcur,
                                body,
                                bcur,
                                &mut out01[k_left..],
                                bm_tail,
                                bm_stride,
                            )?,
                        }
                    }
                    let _ = merge_cst_vec_in_place(bm_slice, n, lc, k_left, out01);
                    Ok(())
                }
                (None, None) => {
                    unreachable!("Eq(t) and Lt(s) have at most one non-constant child")
                }
            }
        }
    }
}

/// Bounds bitmap slots along the one non-constant predicate path. `RawQuad` can
/// consume two of these tree levels without a slot, so this remains conservative.
fn spine_internal_depth(tree: &PivcoTree, pred: RankPredicate) -> usize {
    let mut node = 0usize;
    let mut lo = 0u16;
    let mut hi = tree.rank_to_sym.len() as u16;
    let mut depth = 0;
    while rank_outcome(lo, hi, pred).is_none() {
        let PivcoNode::Internal {
            pivot_rank,
            left_child,
            right_child,
            ..
        } = tree.nodes[node]
        else {
            break;
        };
        depth += 1;
        let pivot = u16::from(pivot_rank);
        let child = if rank_outcome(lo, pivot, pred).is_none() {
            hi = pivot;
            left_child
        } else if rank_outcome(pivot, hi, pred).is_none() {
            lo = pivot;
            right_child
        } else {
            break;
        };
        let ChildSpec::Node(next) = child else {
            break;
        };
        node = usize::from(next);
    }
    depth
}
