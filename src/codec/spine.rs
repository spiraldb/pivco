// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Direct spine-walking bitmap predicate pushdown (`Eq` / `NotEq` and `Lt`..`Gte`).

#![expect(clippy::cast_possible_truncation)]

use core::mem::MaybeUninit;

use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::error::pivco_err;
use crate::simd::Level;
use crate::simd::MERGE_OVERREAD;
use crate::simd::merge_cst_cst;
use crate::simd::merge_cst_vec_in_place;
use crate::simd::merge_vec_cst_in_place;
use crate::simd::popcount_bits;
use crate::tree::ChildSpec;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;
use crate::vertical::unpack_flat_codes;

use super::ByteBlock;
use super::DecodeWorkspace;
use super::MAX_BM_BYTES;
use super::PackedBits;
use super::ROOT_SYM_OFFSET;
use super::aligned_symbols;
use super::decode::skip_subtree;
use super::node_wire::EncodedBitmap;
use super::node_wire::ParsedNode;
use super::node_wire::parse_internal_node_traced;
use super::root_capacity;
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
    /// Evaluates `pred` (xor-ed with `negate`) over one block directly into `bits`, bypassing
    /// byte-per-row expansion whenever the root node answers the predicate directly or the block
    /// is constant.
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn eval_spine_block_into_bits(
        &mut self,
        lvl: Level,
        tree: &PivcoTree,
        block_len: usize,
        pred: RankPredicate,
        negate: bool,
        block: ByteBlock<'_>,
        bits: &mut PackedBits<'_>,
    ) -> Result<()> {
        pivco_ensure!(block_len > 0, "Empty Pivco block");
        block.check_root(tree)?;
        let num_leaves = tree.rank_to_sym.len() as u16;
        if let PivcoNode::SingleLeaf { .. } = &tree.nodes[0] {
            verify_zero_tail_pad(block.body, 0)?;
            let v = (rank_outcome(0, num_leaves, pred).unwrap_or(0) != 0) ^ negate;
            bits.push_const(block_len, v);
            return Ok(());
        }
        if let Some(root_invert) = root_only_decision(tree, pred) {
            let (hdr, body) = (block.headers, block.body);
            let PivcoNode::Internal {
                left_child,
                right_child,
                ..
            } = &tree.nodes[0]
            else {
                unreachable!("root_only_decision implies Internal root");
            };
            let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                && matches!(right_child, ChildSpec::Leaf(_));
            let invert = root_invert ^ negate;
            let mut hcur = 0usize;
            let mut bcur = 0usize;
            match parse_internal_node_traced(
                both_leaves,
                block_len,
                hdr,
                &mut hcur,
                body,
                &mut bcur,
                &mut (),
            )? {
                ParsedNode::AllZero => {
                    bits.push_const(block_len, invert);
                    return Ok(());
                }
                ParsedNode::AllOne => {
                    bits.push_const(block_len, !invert);
                    return Ok(());
                }
                ParsedNode::Coded { n_right, bm, .. } => {
                    let mut bm_buf = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
                    let bm_slice = bm.materialize(lvl, block_len, &mut bm_buf, &mut ())?;
                    if !both_leaves && !matches!(bm, EncodedBitmap::Sparse { .. }) {
                        pivco_ensure_eq!(
                            popcount_bits(lvl, bm_slice, block_len),
                            usize::from(n_right),
                            "Corrupt PIVCO bitmap popcount mismatch"
                        );
                    }
                    bits.push_packed_bits(bm_slice, block_len, invert);
                    return Ok(());
                }
            }
        }
        let block01 = self.eval_spine_block(lvl, tree, block_len, pred, block)?;
        bits.push_bytes01(lvl, block01, negate);
        Ok(())
    }

    // The caller has checked the root and handled empty blocks and leaf roots.
    fn eval_spine_block(
        &mut self,
        lvl: Level,
        tree: &PivcoTree,
        block_len: usize,
        pred: RankPredicate,
        block: ByteBlock<'_>,
    ) -> Result<&[u8]> {
        let sym_cap = root_capacity(block_len);
        if self.root_syms.len() < sym_cap {
            self.root_syms.resize(sym_cap, 0);
        }
        let root = aligned_symbols(&mut self.root_syms, ROOT_SYM_OFFSET);
        let num_leaves = tree.rank_to_sym.len() as u16;
        if let PivcoNode::Flat {
            depth,
            base_rank,
            vertical,
        } = &tree.nodes[0]
        {
            let nbytes = (block_len * usize::from(*depth)).div_ceil(8);
            pivco_ensure!(
                nbytes <= block.body.len(),
                "Truncated PIVCO flat root eval ({nbytes} bytes)"
            );
            verify_zero_tail_pad(block.body, nbytes)?;
            if let Some(cst) = rank_outcome(0, num_leaves, pred) {
                root[..block_len].fill(cst);
                return Ok(&root[..block_len]);
            }
            eval_flat(
                lvl,
                *vertical,
                *depth,
                *base_rank,
                block_len,
                pred,
                &block.body[..nbytes],
                &mut root[..block_len],
            );
            return Ok(&root[..block_len]);
        }

        let (hdr, body) = (block.headers, block.body);
        let mut bm_buf = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
        let mut hcur = 0usize;
        let mut bcur = 0usize;
        eval_spine_node(
            lvl,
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
            &mut root[..block_len + MERGE_OVERREAD],
            &mut bm_buf,
        )?;
        Ok(&root[..block_len])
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

#[expect(clippy::too_many_arguments)]
fn eval_flat(
    lvl: Level,
    vertical: bool,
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
    unpack_flat_codes(lvl, vertical, depth, n, packed, &c2s_mask, &mut out01[..n]);
}

#[expect(clippy::too_many_arguments)]
fn eval_spine_node(
    lvl: Level,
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
    bm_scratch: &mut [MaybeUninit<u8>],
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
            depth,
            base_rank,
            vertical,
        } => {
            let nbytes = (n * usize::from(*depth)).div_ceil(8);
            let end = bcur
                .checked_add(nbytes)
                .filter(|&e| e <= body.len())
                .ok_or_else(|| pivco_err!("Truncated PIVCO flat eval ({nbytes} bytes)"))?;
            let packed = &body[*bcur..end];
            *bcur = end;
            eval_flat(
                lvl,
                *vertical,
                *depth,
                *base_rank,
                n,
                pred,
                packed,
                &mut out01[..n],
            );
            Ok(())
        }
        PivcoNode::Internal {
            pivot_rank,
            left_child,
            right_child,
            ..
        } => {
            let pivot = u16::from(*pivot_rank);
            let left_const = rank_outcome(lo_rank, pivot, pred);
            let right_const = rank_outcome(pivot, hi_rank, pred);
            let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                && matches!(right_child, ChildSpec::Leaf(_));

            let (k_right, bm_src) =
                match parse_internal_node_traced(both_leaves, n, hdr, hcur, body, bcur, &mut ())? {
                    ParsedNode::AllZero => {
                        if let Some(lc) = left_const {
                            out01[..n].fill(lc);
                            return Ok(());
                        }
                        return match *left_child {
                            ChildSpec::Leaf(_) => {
                                unreachable!("single-rank leaf has Some(left_const)")
                            }
                            ChildSpec::Node(l_idx) => eval_spine_node(
                                lvl, tree, l_idx, lo_rank, pivot, n, pred, hdr, hcur, body, bcur,
                                out01, bm_scratch,
                            ),
                        };
                    }
                    ParsedNode::AllOne => {
                        if let Some(rc) = right_const {
                            out01[..n].fill(rc);
                            return Ok(());
                        }
                        return match *right_child {
                            ChildSpec::Leaf(_) => {
                                unreachable!("single-rank leaf has Some(right_const)")
                            }
                            ChildSpec::Node(r_idx) => eval_spine_node(
                                lvl, tree, r_idx, pivot, hi_rank, n, pred, hdr, hcur, body, bcur,
                                out01, bm_scratch,
                            ),
                        };
                    }
                    ParsedNode::Coded { n_right, bm, .. } => (usize::from(n_right), bm),
                };
            let k_left = n - k_right;

            if both_leaves {
                let (Some(lc), Some(rc)) = (left_const, right_const) else {
                    unreachable!("both_leaves implies constant outcomes on both children");
                };
                let bm_slice = bm_src.materialize(lvl, n, bm_scratch, &mut ())?;
                merge_cst_cst(lvl, bm_slice, n, lc, rc, &mut out01[..n]);
                return Ok(());
            }

            match (left_const, right_const) {
                (Some(lc), Some(rc)) => {
                    let bm_slice = bm_src.materialize(lvl, n, bm_scratch, &mut ())?;
                    pivco_ensure_eq!(
                        popcount_bits(lvl, bm_slice, n),
                        k_right,
                        "Corrupt PIVCO bitmap popcount mismatch"
                    );
                    merge_cst_cst(lvl, bm_slice, n, lc, rc, &mut out01[..n]);
                    Ok(())
                }
                (None, Some(rc)) => {
                    if k_left > 0 {
                        match *left_child {
                            ChildSpec::Leaf(_) => {
                                unreachable!("single-rank leaf has Some(left_const)")
                            }
                            ChildSpec::Node(l_idx) => eval_spine_node(
                                lvl,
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
                                bm_scratch,
                            )?,
                        }
                    }
                    let bm_slice = bm_src.materialize(lvl, n, bm_scratch, &mut ())?;
                    let vc = merge_vec_cst_in_place(lvl, bm_slice, n, k_right, rc, out01);
                    pivco_ensure_eq!(vc, k_left, "Corrupt PIVCO bitmap popcount mismatch");
                    Ok(())
                }
                (Some(lc), None) => {
                    if k_left > 0
                        && let ChildSpec::Node(l_idx) = *left_child
                    {
                        skip_subtree(tree, l_idx, k_left, hdr, hcur, body, bcur)?;
                    }
                    if k_right > 0 {
                        match *right_child {
                            ChildSpec::Leaf(_) => {
                                unreachable!("single-rank leaf has Some(right_const)")
                            }
                            ChildSpec::Node(r_idx) => eval_spine_node(
                                lvl,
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
                                bm_scratch,
                            )?,
                        }
                    }
                    let bm_slice = bm_src.materialize(lvl, n, bm_scratch, &mut ())?;
                    let vc = merge_cst_vec_in_place(lvl, bm_slice, n, lc, k_left, out01);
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
