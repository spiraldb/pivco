// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Direct spine-walking bitmap predicate pushdown (`Eq` / `NotEq` and `Lt`..`Gte`).

#![expect(clippy::cast_possible_truncation)]

use crate::error::Result;
use crate::error::pivco_bail;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::error::pivco_err;
use crate::simd::MERGE_OVERREAD;
use crate::simd::merge_cst_cst;
use crate::simd::merge_cst_vec_in_place;
use crate::simd::merge_vec_cst_in_place;
use crate::simd::popcount_bits;
use crate::simd::unpack_flat_codes;
use crate::tree::ChildSpec;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;
use crate::wire::BitmapMarker;

use super::DecodeWorkspace;
use super::decode::skip_subtree;
use super::split_internal_block;
use super::verify_zero_tail_pad;

/// Spine predicate target in DFS rank space (`0..num_leaves`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RankPredicate {
    /// `rank == target_rank` (valid in all tree modes).
    Eq(u8),
    /// `rank < split_rank` (exact range `< threshold` in `OrderPreserving` mode).
    Lt(u8),
}

impl DecodeWorkspace {
    pub(crate) fn eval_spine_block(
        &mut self,
        tree: &PivcoTree,
        block_len: usize,
        pred: RankPredicate,
        block_tree_bytes: &[u8],
    ) -> Result<&[u8]> {
        self.ensure_for_tree(tree, block_len, true);
        let num_leaves = tree.rank_to_sym.len() as u16;
        if block_len == 0 {
            verify_zero_tail_pad(block_tree_bytes, 0)?;
            return Ok(&self.root_syms[..0]);
        }

        match &tree.nodes[0] {
            PivcoNode::SingleLeaf { .. } => {
                verify_zero_tail_pad(block_tree_bytes, 0)?;
                let v = rank_outcome(0, num_leaves, pred).unwrap_or(0);
                self.root_syms[..block_len].fill(v);
                return Ok(&self.root_syms[..block_len]);
            }
            PivcoNode::Flat {
                depth, base_rank, ..
            } => {
                let nbytes = (block_len * usize::from(*depth)).div_ceil(8);
                pivco_ensure!(
                    nbytes <= block_tree_bytes.len(),
                    "Truncated PIVCO flat root eval ({nbytes} bytes)"
                );
                verify_zero_tail_pad(block_tree_bytes, nbytes)?;
                if let Some(cst) = rank_outcome(0, num_leaves, pred) {
                    self.root_syms[..block_len].fill(cst);
                    return Ok(&self.root_syms[..block_len]);
                }
                eval_flat(
                    *depth,
                    *base_rank,
                    block_len,
                    pred,
                    &block_tree_bytes[..nbytes],
                    &mut self.root_syms[..block_len],
                );
                return Ok(&self.root_syms[..block_len]);
            }
            PivcoNode::Internal { .. } => {}
        }

        let (hdr, body) = split_internal_block(block_tree_bytes)?;
        if let Some(invert) = root_only_decision(tree, pred)
            && let Some(&first_marker) = hdr.first()
        {
            match BitmapMarker::from_byte(first_marker)? {
                BitmapMarker::AllZero => {
                    self.root_syms[..block_len].fill(u8::from(invert));
                    return Ok(&self.root_syms[..block_len]);
                }
                BitmapMarker::AllOne => {
                    self.root_syms[..block_len].fill(u8::from(!invert));
                    return Ok(&self.root_syms[..block_len]);
                }
                BitmapMarker::Raw
                | BitmapMarker::SparseOnes
                | BitmapMarker::SparseZeros
                | BitmapMarker::Rans { .. } => {}
            }
        }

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
            &mut self.root_syms[..block_len + MERGE_OVERREAD],
        )?;
        Ok(&self.root_syms[..block_len])
    }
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
                Some(true)
            } else if target_rank == *pivot_rank
                && usize::from(*pivot_rank) + 1 == tree.rank_to_sym.len()
                && matches!(right_child, ChildSpec::Leaf(_))
            {
                Some(false)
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

fn eval_flat(
    depth: u8,
    base_rank: u8,
    n: usize,
    pred: RankPredicate,
    packed: &[u8],
    out01: &mut [u8],
) {
    let mut c2s_mask = [0u8; 256];
    for (code, slot) in c2s_mask.iter_mut().enumerate().take(1usize << depth) {
        let rank = base_rank.wrapping_add(code as u8);
        *slot = match pred {
            RankPredicate::Eq(target) => u8::from(rank == target),
            RankPredicate::Lt(split) => u8::from(rank < split),
        };
    }
    unpack_flat_codes(depth, n, packed, &c2s_mask, &mut out01[..n]);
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
            let end = bcur
                .checked_add(nbytes)
                .filter(|&e| e <= body.len())
                .ok_or_else(|| pivco_err!("Truncated PIVCO flat eval ({nbytes} bytes)"))?;
            let packed = &body[*bcur..end];
            *bcur = end;
            eval_flat(*depth, *base_rank, n, pred, packed, &mut out01[..n]);
            Ok(())
        }
        PivcoNode::Internal {
            pivot_rank,
            left_child,
            right_child,
            ..
        } => {
            pivco_ensure!(*hcur < hdr.len(), "Truncated PIVCO node_headers in spine");
            let marker_byte = hdr[*hcur];
            let marker = BitmapMarker::from_byte(marker_byte)?;
            *hcur += 1;
            let pivot = u16::from(*pivot_rank);
            let left_const = rank_outcome(lo_rank, pivot, pred);
            let right_const = rank_outcome(pivot, hi_rank, pred);

            match marker {
                BitmapMarker::AllZero => {
                    if let Some(lc) = left_const {
                        out01[..n].fill(lc);
                        return Ok(());
                    }
                    match *left_child {
                        ChildSpec::Leaf(_) => {
                            unreachable!("single-rank leaf has Some(left_const)")
                        }
                        ChildSpec::Node(l_idx) => eval_spine_node(
                            tree, l_idx, lo_rank, pivot, n, pred, hdr, hcur, body, bcur, out01,
                        ),
                    }
                }
                BitmapMarker::AllOne => {
                    if let Some(rc) = right_const {
                        out01[..n].fill(rc);
                        return Ok(());
                    }
                    match *right_child {
                        ChildSpec::Leaf(_) => {
                            unreachable!("single-rank leaf has Some(right_const)")
                        }
                        ChildSpec::Node(r_idx) => eval_spine_node(
                            tree, r_idx, pivot, hi_rank, n, pred, hdr, hcur, body, bcur, out01,
                        ),
                    }
                }
                BitmapMarker::SparseOnes
                | BitmapMarker::SparseZeros
                | BitmapMarker::Rans { .. } => {
                    pivco_bail!(
                        "PIVCO skewed bitmap marker {marker_byte:#04x} is not supported without PHA"
                    );
                }
                BitmapMarker::Raw => {
                    let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                        && matches!(right_child, ChildSpec::Leaf(_));
                    let nbytes = n.div_ceil(8);
                    if both_leaves {
                        let end = bcur
                            .checked_add(nbytes)
                            .filter(|&e| e <= body.len())
                            .ok_or_else(|| {
                                pivco_err!("Truncated PIVCO raw bitmap ({nbytes} bytes)")
                            })?;
                        let bm_slice = &body[*bcur..end];
                        *bcur = end;
                        let (Some(lc), Some(rc)) = (left_const, right_const) else {
                            unreachable!("both_leaves implies constant outcomes on both children");
                        };
                        merge_cst_cst(bm_slice, n, lc, rc, &mut out01[..n]);
                        return Ok(());
                    }

                    pivco_ensure!(
                        hcur.checked_add(2).is_some_and(|end| end <= hdr.len()),
                        "Truncated PIVCO node_headers n_right"
                    );
                    let k_right = usize::from(u16::from_le_bytes([hdr[*hcur], hdr[*hcur + 1]]));
                    *hcur += 2;
                    pivco_ensure!(
                        k_right <= n,
                        "PIVCO node n_right ({k_right}) exceeds node length ({n})"
                    );
                    let k_left = n - k_right;

                    let end = bcur
                        .checked_add(nbytes)
                        .filter(|&e| e <= body.len())
                        .ok_or_else(|| pivco_err!("Truncated PIVCO raw bitmap ({nbytes} bytes)"))?;
                    let bm_slice = &body[*bcur..end];
                    *bcur = end;

                    match (left_const, right_const) {
                        (Some(lc), Some(rc)) => {
                            pivco_ensure_eq!(
                                popcount_bits(bm_slice, n),
                                k_right,
                                "Corrupt PIVCO bitmap popcount mismatch"
                            );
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
                                        l_idx,
                                        lo_rank,
                                        pivot,
                                        k_left,
                                        pred,
                                        hdr,
                                        hcur,
                                        body,
                                        bcur,
                                        &mut out01[k_right..],
                                    )?,
                                }
                            }
                            // SAFETY: `out01.len() >= n` and `k_right <= n`; merge clamps reads.
                            let vc =
                                unsafe { merge_vec_cst_in_place(bm_slice, n, k_right, rc, out01) };
                            pivco_ensure_eq!(vc, k_left, "Corrupt PIVCO bitmap popcount mismatch");
                            Ok(())
                        }
                        (Some(lc), None) => {
                            if k_left > 0
                                && let ChildSpec::Node(l_idx) = *left_child
                            {
                                skip_subtree(tree, l_idx, k_left, hdr, hcur, body.len(), bcur)?;
                            }
                            if k_right > 0 {
                                match *right_child {
                                    ChildSpec::Leaf(_) => {
                                        unreachable!("single-rank leaf has Some(right_const)")
                                    }
                                    ChildSpec::Node(r_idx) => eval_spine_node(
                                        tree,
                                        r_idx,
                                        pivot,
                                        hi_rank,
                                        k_right,
                                        pred,
                                        hdr,
                                        hcur,
                                        body,
                                        bcur,
                                        &mut out01[k_left..],
                                    )?,
                                }
                            }
                            // SAFETY: `out01.len() >= n` and `k_left <= n`; merge clamps reads.
                            let vc =
                                unsafe { merge_cst_vec_in_place(bm_slice, n, lc, k_left, out01) };
                            pivco_ensure_eq!(vc, k_right, "Corrupt PIVCO bitmap popcount mismatch");
                            Ok(())
                        }
                        (None, None) => {
                            unreachable!("Eq(t) and Lt(s) have at most one non-constant child")
                        }
                    }
                }
            }
        }
    }
}
