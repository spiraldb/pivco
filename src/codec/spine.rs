// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Direct spine-walking bitmap predicate pushdown (`Eq` / `NotEq` and `Lt`..`Gte`).

#![expect(clippy::cast_possible_truncation)]

use core::mem::MaybeUninit;

use crate::bitmap_rans::decode_static_byte_rans;
use crate::bitmap_rans::parse_rans_body;
use crate::bitmap_rans::parse_sparse_body;
use crate::bitmap_rans::scatter_sparse_indices;
use crate::bytes::PackedBits;
use crate::error::Result;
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
use super::ROOT_SYM_OFFSET;
use super::decode::skip_subtree;
use super::read_hdr_u16;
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
    /// Evaluates `pred` (xor-ed with `negate`) over one block directly into `bits`, bypassing
    /// byte-per-row expansion whenever the root node answers the predicate directly or the block
    /// is constant.
    pub(crate) fn eval_spine_block_into_bits(
        &mut self,
        tree: &PivcoTree,
        block_len: usize,
        pred: RankPredicate,
        negate: bool,
        block_tree_bytes: &[u8],
        bits: &mut PackedBits<'_>,
    ) -> Result<()> {
        if block_len == 0 {
            return verify_zero_tail_pad(block_tree_bytes, 0);
        }
        let num_leaves = tree.rank_to_sym.len() as u16;
        if let PivcoNode::SingleLeaf { .. } = &tree.nodes[0] {
            verify_zero_tail_pad(block_tree_bytes, 0)?;
            let v = (rank_outcome(0, num_leaves, pred).unwrap_or(0) != 0) ^ negate;
            bits.push_const(block_len, v);
            return Ok(());
        }
        if let Some(root_invert) = root_only_decision(tree, pred) {
            let (hdr, body) = split_internal_block(block_tree_bytes)?;
            pivco_ensure!(!hdr.is_empty(), "Truncated PIVCO node_headers in spine");
            let marker = BitmapMarker::from_byte(hdr[0])?;
            let invert = root_invert ^ negate;
            match marker {
                BitmapMarker::AllZero => {
                    bits.push_const(block_len, invert);
                    return Ok(());
                }
                BitmapMarker::AllOne => {
                    bits.push_const(block_len, !invert);
                    return Ok(());
                }
                BitmapMarker::Raw
                | BitmapMarker::SparseOnes
                | BitmapMarker::SparseZeros
                | BitmapMarker::Rans { .. } => {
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
                    let mut hcur = 1usize;
                    let mut bcur = 0usize;
                    let k_right = if both_leaves {
                        0
                    } else {
                        let kr = usize::from(read_hdr_u16(hdr, &mut hcur)?);
                        pivco_ensure!(
                            kr <= block_len,
                            "PIVCO node n_right ({kr}) exceeds node length ({block_len})"
                        );
                        kr
                    };
                    let nbytes = block_len.div_ceil(8);
                    let bm_slice = match marker {
                        BitmapMarker::Raw => {
                            let end = bcur
                                .checked_add(nbytes)
                                .filter(|&e| e <= body.len())
                                .ok_or_else(|| {
                                    pivco_err!("Truncated PIVCO raw bitmap ({nbytes} bytes)")
                                })?;
                            &body[bcur..end]
                        }
                        sparse @ (BitmapMarker::SparseOnes | BitmapMarker::SparseZeros) => {
                            let sparse_inv = sparse == BitmapMarker::SparseZeros;
                            let count = if both_leaves {
                                usize::from(read_hdr_u16(hdr, &mut hcur)?)
                            } else if sparse_inv {
                                block_len - k_right
                            } else {
                                k_right
                            };
                            let (_, idx_bytes) =
                                parse_sparse_body(body, &mut bcur, count, block_len)?;
                            if self.bm_stack.len() < nbytes {
                                self.bm_stack.resize(nbytes, MaybeUninit::uninit());
                            }
                            scatter_sparse_indices(
                                idx_bytes,
                                block_len,
                                sparse_inv,
                                &mut self.bm_stack[..nbytes],
                            )?
                        }
                        BitmapMarker::Rans { flip, table } => {
                            let coded_len = usize::from(read_hdr_u16(hdr, &mut hcur)?);
                            let (_, payload) = parse_rans_body(body, &mut bcur, coded_len)?;
                            if self.bm_stack.len() < nbytes {
                                self.bm_stack.resize(nbytes, MaybeUninit::uninit());
                            }
                            decode_static_byte_rans(
                                payload,
                                block_len,
                                flip,
                                usize::from(table),
                                &mut self.bm_stack[..nbytes],
                            )?
                        }
                        BitmapMarker::AllZero | BitmapMarker::AllOne => unreachable!(),
                    };
                    if !both_leaves
                        && !matches!(marker, BitmapMarker::SparseOnes | BitmapMarker::SparseZeros)
                    {
                        pivco_ensure_eq!(
                            popcount_bits(bm_slice, block_len),
                            k_right,
                            "Corrupt PIVCO bitmap popcount mismatch"
                        );
                    }
                    bits.push_packed_bits(bm_slice, block_len, invert);
                    return Ok(());
                }
            }
        }
        let block01 = self.eval_spine_block(tree, block_len, pred, block_tree_bytes)?;
        bits.push_bytes01(block01, negate);
        Ok(())
    }

    pub(crate) fn eval_spine_block(
        &mut self,
        tree: &PivcoTree,
        block_len: usize,
        pred: RankPredicate,
        block_tree_bytes: &[u8],
    ) -> Result<&[u8]> {
        let sym_cap = ROOT_SYM_OFFSET + block_len + MERGE_OVERREAD;
        if self.root_syms.len() < sym_cap {
            self.root_syms.resize(sym_cap, 0);
        }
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

        let nbytes = block_len.div_ceil(8);
        if self.bm_stack.len() < nbytes {
            self.bm_stack.resize(nbytes, MaybeUninit::uninit());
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
            &mut self.root_syms[ROOT_SYM_OFFSET..ROOT_SYM_OFFSET + block_len + MERGE_OVERREAD],
            &mut self.bm_stack,
        )?;
        Ok(&self.root_syms[ROOT_SYM_OFFSET..ROOT_SYM_OFFSET + block_len])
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

#[derive(Clone, Copy)]
enum SpineBmSlice<'a> {
    Raw(&'a [u8]),
    Sparse {
        idx_bytes: &'a [u8],
        invert: bool,
    },
    Rans {
        payload: &'a [u8],
        flip: bool,
        table: u8,
    },
}

impl<'a> SpineBmSlice<'a> {
    #[inline]
    fn materialize<'s>(self, len: usize, bm_scratch: &'s mut [MaybeUninit<u8>]) -> Result<&'s [u8]>
    where
        'a: 's,
    {
        let nbytes = len.div_ceil(8);
        match self {
            Self::Raw(slice) => Ok(slice),
            Self::Sparse { idx_bytes, invert } => {
                let dense =
                    scatter_sparse_indices(idx_bytes, len, invert, &mut bm_scratch[..nbytes])?;
                Ok(dense)
            }
            Self::Rans {
                payload,
                flip,
                table,
            } => {
                let dense = decode_static_byte_rans(
                    payload,
                    len,
                    flip,
                    usize::from(table),
                    &mut bm_scratch[..nbytes],
                )?;
                Ok(dense)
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
                    return match *left_child {
                        ChildSpec::Leaf(_) => {
                            unreachable!("single-rank leaf has Some(left_const)")
                        }
                        ChildSpec::Node(l_idx) => eval_spine_node(
                            tree, l_idx, lo_rank, pivot, n, pred, hdr, hcur, body, bcur, out01,
                            bm_scratch,
                        ),
                    };
                }
                BitmapMarker::AllOne => {
                    if let Some(rc) = right_const {
                        out01[..n].fill(rc);
                        return Ok(());
                    }
                    return match *right_child {
                        ChildSpec::Leaf(_) => {
                            unreachable!("single-rank leaf has Some(right_const)")
                        }
                        ChildSpec::Node(r_idx) => eval_spine_node(
                            tree, r_idx, pivot, hi_rank, n, pred, hdr, hcur, body, bcur, out01,
                            bm_scratch,
                        ),
                    };
                }
                BitmapMarker::Raw
                | BitmapMarker::SparseOnes
                | BitmapMarker::SparseZeros
                | BitmapMarker::Rans { .. } => {}
            }

            let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                && matches!(right_child, ChildSpec::Leaf(_));
            let k_right = if both_leaves {
                0
            } else {
                let kr = usize::from(read_hdr_u16(hdr, hcur)?);
                pivco_ensure!(
                    kr <= n,
                    "PIVCO node n_right ({kr}) exceeds node length ({n})"
                );
                kr
            };
            let k_left = n - k_right;

            let bm_src = match marker {
                BitmapMarker::Raw => {
                    let nbytes = n.div_ceil(8);
                    let end = bcur
                        .checked_add(nbytes)
                        .filter(|&e| e <= body.len())
                        .ok_or_else(|| pivco_err!("Truncated PIVCO raw bitmap ({nbytes} bytes)"))?;
                    let slice = &body[*bcur..end];
                    *bcur = end;
                    SpineBmSlice::Raw(slice)
                }
                sparse @ (BitmapMarker::SparseOnes | BitmapMarker::SparseZeros) => {
                    let invert = sparse == BitmapMarker::SparseZeros;
                    let count = if both_leaves {
                        usize::from(read_hdr_u16(hdr, hcur)?)
                    } else if invert {
                        k_left
                    } else {
                        k_right
                    };
                    let (_, idx_bytes) = parse_sparse_body(body, bcur, count, n)?;
                    SpineBmSlice::Sparse { idx_bytes, invert }
                }
                BitmapMarker::Rans { flip, table } => {
                    let coded_len = usize::from(read_hdr_u16(hdr, hcur)?);
                    let (_, payload) = parse_rans_body(body, bcur, coded_len)?;
                    SpineBmSlice::Rans {
                        payload,
                        flip,
                        table,
                    }
                }
                BitmapMarker::AllZero | BitmapMarker::AllOne => {
                    unreachable!("constant markers handled above")
                }
            };

            if both_leaves {
                let (Some(lc), Some(rc)) = (left_const, right_const) else {
                    unreachable!("both_leaves implies constant outcomes on both children");
                };
                let bm_slice = bm_src.materialize(n, bm_scratch)?;
                merge_cst_cst(bm_slice, n, lc, rc, &mut out01[..n]);
                return Ok(());
            }

            match (left_const, right_const) {
                (Some(lc), Some(rc)) => {
                    let bm_slice = bm_src.materialize(n, bm_scratch)?;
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
                                bm_scratch,
                            )?,
                        }
                    }
                    let bm_slice = bm_src.materialize(n, bm_scratch)?;
                    let vc = merge_vec_cst_in_place(bm_slice, n, k_right, rc, out01);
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
                    let bm_slice = bm_src.materialize(n, bm_scratch)?;
                    let vc = merge_cst_vec_in_place(bm_slice, n, lc, k_left, out01);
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
