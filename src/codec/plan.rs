// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Two-phase Inside-Block Split block decoder (`PH` and `PHA`).
//!
//! Splits block decoding into two loops over the same ping-pong buffers:
//!
//! 1. [`DecodeWorkspace::plan_block`] walks `node_headers` and `body` in pre-order with an
//!    explicit stack, reading `n_right`, sparse `count`, and rANS `coded_len` from `node_headers`
//!    and verifying zero alignment pad bytes and slice bounds in `body` without materializing any
//!    `Sparse*` or `Rans` bitmaps during planning.
//! 2. [`DecodeWorkspace::run_plan`] executes the ops backwards so every merge runs after both of
//!    its subtrees, materializing each `Sparse*` or `Rans` bitmap into a single reusable
//!    `bm_stride` (`<= 4,096` B) L1 buffer immediately before its merge and verifying that each
//!    `!both_leaves` merge consumed the exact `n_right` count recorded in `node_headers`.

#![expect(clippy::cast_possible_truncation)]

use core::mem::MaybeUninit;

use crate::bitmap_rans::BM_RANS_STATE_BYTES;
use crate::bitmap_rans::decode_static_byte_rans_traced;
use crate::bitmap_rans::parse_rans_body;
use crate::bitmap_rans::parse_sparse_body;
use crate::bitmap_rans::scatter_sparse_indices;
use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::error::pivco_err;
use crate::inspect::Field;
use crate::inspect::Trace;
use crate::simd::MERGE_OVERREAD;
use crate::simd::map_bytes_lut_unchecked;
use crate::simd::merge_cst_cst;
use crate::simd::merge_cst_vec;
use crate::simd::merge_cst_vec_in_place;
use crate::simd::merge_vec_cst;
use crate::simd::merge_vec_cst_in_place;
use crate::simd::merge_vec_vec;
use crate::simd::merge_vec_vec_in_place_left;
use crate::simd::merge_vec_vec_in_place_right;
use crate::simd::unpack_flat_codes;
use crate::tree::ChildSpec;
use crate::tree::MAX_TREE_DEPTH;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;
use crate::wire::BitmapMarker;

use super::DecodeWorkspace;
use super::MAX_BM_BYTES;
use super::ROOT_SYM_OFFSET;
use super::SCRATCH_SYM_OFFSET;
use super::read_hdr_u16;
use super::split_internal_block;
use super::verify_zero_tail_pad;

/// The kernel one [`PlanOp`] runs.
#[derive(Clone, Copy, Debug)]
enum OpKind {
    /// `out[..n] = a`.
    Fill,
    /// Unpack a flat subtree of depth `a` from `wire[src..]`, with the codes of node `node`.
    Flat,
    /// Merge two leaf symbols `a` (zeros) and `b` (ones) under the bitmap.
    CstCst,
    /// Merge leaf `a` with the right child decoded at `out[k..]`, `k` being `k_left`.
    CstVec,
    /// Merge the left child decoded at `out[k..]` with leaf `b`, `k` being `k_right`.
    VecCst,
    /// Merge the left child at `out[k..]` with the right child at `other[scr..scr + k]`, `k`
    /// being `k_right`.
    VecVecLeft,
    /// Merge the left child at `other[scr..scr + k]` with the right child at `out[k..]`, `k`
    /// being `k_left`.
    VecVecRight,
}

/// Deferred bitmap source in `wire[src..]` for merge ops, materialized right before each merge.
#[derive(Clone, Copy, Debug)]
enum BmSource {
    /// Raw `ceil(n / 8)` bitmap bytes at `wire[src..]`, or unused (`Fill` / `Flat`).
    Raw,
    /// `bm_len` `u16` one-bit positions at `wire[src..src + 2 * bm_len]`.
    SparseOnes,
    /// `bm_len` `u16` zero-bit positions at `wire[src..src + 2 * bm_len]`.
    SparseZeros,
    /// `bm_len` (`coded_len`) 32-lane static byte-rANS bytes at `wire[src..src + bm_len]`.
    Rans { flip: bool, table: u8 },
}

/// One kernel call of a block plan. Offsets index the block's two ping-pong buffers: `out_buf`
/// names the one holding this node's output, and the other one holds its scratch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlanOp {
    kind: OpKind,
    out_buf: u8,
    a: u8,
    b: u8,
    bm_src: BmSource,
    node: u16,
    bm_len: u16,
    n: u32,
    out_off: u32,
    scr_off: u32,
    k: u32,
    src: u32,
}

/// A pending node visit of the plan loop.
#[derive(Clone, Copy, Debug)]
struct Frame {
    node: u16,
    out_buf: u8,
    n: u32,
    out_off: u32,
    scr_off: u32,
}

impl Frame {
    const EMPTY: Self = Self {
        node: 0,
        out_buf: 0,
        n: 0,
        out_off: 0,
        scr_off: 0,
    };
}

const PLAN_STACK_CAP: usize = MAX_TREE_DEPTH as usize + 1;

impl DecodeWorkspace {
    /// Decodes one block's symbols into `root_syms[..block_len]`.
    pub(crate) fn decode_block_symbols(
        &mut self,
        tree: &PivcoTree,
        block_len: usize,
        block_tree_bytes: &[u8],
    ) -> Result<&[u8]> {
        self.ensure_for_tree(tree, block_len, true, false);
        if block_len > 0
            && let Some(res) = try_decode_trivial_root(
                tree,
                block_len,
                block_tree_bytes,
                &mut self.root_syms[ROOT_SYM_OFFSET..ROOT_SYM_OFFSET + block_len],
            )
        {
            res?;
            return Ok(&self.root_syms[ROOT_SYM_OFFSET..ROOT_SYM_OFFSET + block_len]);
        }
        let mut root = core::mem::take(&mut self.root_syms);
        let res = self.decode_block_planned(
            tree,
            block_len,
            block_tree_bytes,
            &mut root[ROOT_SYM_OFFSET..ROOT_SYM_OFFSET + block_len + MERGE_OVERREAD],
            &mut (),
        );
        self.root_syms = root;
        res?;
        Ok(&self.root_syms[ROOT_SYM_OFFSET..ROOT_SYM_OFFSET + block_len])
    }

    /// [`Self::decode_block_symbols`], reporting each node, field and dense node bitmap of the
    /// payload to `trace`. Trivial roots take the planned path too, so their fields are reported.
    pub(crate) fn decode_block_symbols_traced(
        &mut self,
        tree: &PivcoTree,
        block_len: usize,
        block_tree_bytes: &[u8],
        trace: &mut impl Trace,
    ) -> Result<&[u8]> {
        self.ensure_for_tree(tree, block_len, true, false);
        pivco_ensure!(
            u32::try_from(block_tree_bytes.len()).is_ok(),
            "Pivco block tree payload too large ({} bytes)",
            block_tree_bytes.len()
        );
        plan_block(tree, block_len, block_tree_bytes, trace, &mut self.plan_ops)?;
        let mut bm_buf = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
        let mut root = core::mem::take(&mut self.root_syms);
        let res = run_plan(
            &self.plan_ops,
            tree,
            block_tree_bytes,
            &mut root[..block_len + MERGE_OVERREAD],
            &mut self.scratch[SCRATCH_SYM_OFFSET..],
            &mut bm_buf,
        );
        self.root_syms = root;
        res?;
        for op in &self.plan_ops {
            if !matches!(op.kind, OpKind::Fill | OpKind::Flat) {
                let bm =
                    materialize_plan_bm(*op, op.n as usize, block_tree_bytes, &mut bm_buf, trace)?;
                trace.bitmap(op.node, bm);
            }
        }
        Ok(&self.root_syms[..block_len])
    }

    /// Decodes a block straight into `out[..block_len]`, so the caller's buffer receives the
    /// final merge without a copy through the workspace.
    ///
    /// `out` must hold at least `block_len + MERGE_OVERREAD` bytes: SIMD merges may read (but
    /// never write) up to `MERGE_OVERREAD` bytes past `block_len`.
    pub(crate) fn decode_block_symbols_into(
        &mut self,
        tree: &PivcoTree,
        block_len: usize,
        block_tree_bytes: &[u8],
        out: &mut [u8],
    ) -> Result<()> {
        pivco_ensure!(
            out.len() >= block_len + MERGE_OVERREAD,
            "Pivco block output needs {MERGE_OVERREAD} bytes of overread slack"
        );
        if block_len > 0
            && let Some(res) =
                try_decode_trivial_root(tree, block_len, block_tree_bytes, &mut out[..block_len])
        {
            return res;
        }
        self.ensure_for_tree(tree, block_len, false, false);
        self.decode_block_planned(tree, block_len, block_tree_bytes, out, &mut ())
    }

    /// Decodes a single block directly into an exact-length `out` (`out.len() == block_len`)
    /// without requiring `MERGE_OVERREAD` slack on `out` and without copying `root_syms -> out`:
    /// subtree merges execute inside `(self.root_syms, self.scratch)` (both padded with
    /// `MERGE_OVERREAD`) while the final root op writes straight into `out`.
    pub(crate) fn decode_block_symbols_exact(
        &mut self,
        tree: &PivcoTree,
        block_len: usize,
        block_tree_bytes: &[u8],
        out: &mut [u8],
    ) -> Result<()> {
        debug_assert_eq!(out.len(), block_len);
        if block_len == 0 {
            return verify_zero_tail_pad(block_tree_bytes, 0);
        }
        if let Some(res) = try_decode_trivial_root(tree, block_len, block_tree_bytes, out) {
            return res;
        }
        pivco_ensure!(
            u32::try_from(block_tree_bytes.len()).is_ok(),
            "Pivco block tree payload too large ({} bytes)",
            block_tree_bytes.len()
        );
        if self.plan_ops.capacity() < tree.nodes.len() {
            self.plan_ops
                .reserve(tree.nodes.len() - self.plan_ops.len());
        }
        plan_block(
            tree,
            block_len,
            block_tree_bytes,
            &mut (),
            &mut self.plan_ops,
        )?;
        if exact_plan_needs_workspace(&self.plan_ops) {
            self.ensure_for_tree(tree, block_len, true, false);
        }
        self.run_plan_exact(tree, block_len, block_tree_bytes, out)
    }

    /// Plans and runs one block into `out`. The workspace must already be sized for the block
    /// by `ensure_for_tree`: `root_syms` may be moved out while this runs.
    fn decode_block_planned(
        &mut self,
        tree: &PivcoTree,
        block_len: usize,
        block_tree_bytes: &[u8],
        out: &mut [u8],
        trace: &mut impl Trace,
    ) -> Result<()> {
        pivco_ensure!(
            u32::try_from(block_tree_bytes.len()).is_ok(),
            "Pivco block tree payload too large ({} bytes)",
            block_tree_bytes.len()
        );
        plan_block(tree, block_len, block_tree_bytes, trace, &mut self.plan_ops)?;
        let mut bm_buf = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
        run_plan(
            &self.plan_ops,
            tree,
            block_tree_bytes,
            &mut out[..block_len + MERGE_OVERREAD],
            &mut self.scratch[SCRATCH_SYM_OFFSET..],
            &mut bm_buf,
        )
    }

    /// Runs `ops[1..]` in `(self.root_syms, self.scratch)` and writes `ops[0]` directly into
    /// exact-length `caller_out` (`caller_out.len() == block_len`), verifying that every
    /// `!both_leaves` merge consumed the `n_right` count recorded in `node_headers`.
    fn run_plan_exact(
        &mut self,
        tree: &PivcoTree,
        block_len: usize,
        wire: &[u8],
        caller_out: &mut [u8],
    ) -> Result<()> {
        let Self {
            root_syms,
            scratch,
            plan_ops: ops,
            ..
        } = self;
        let Some((&op, tail)) = ops.split_first() else {
            return Ok(());
        };
        let mut bm_buf = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
        let needs_ws = exact_plan_needs_workspace(ops);
        let scratch = if needs_ws {
            &mut scratch[SCRATCH_SYM_OFFSET..]
        } else {
            &mut [][..]
        };
        let root_buf = if needs_ws {
            &mut root_syms[ROOT_SYM_OFFSET..ROOT_SYM_OFFSET + block_len + MERGE_OVERREAD]
        } else {
            &mut [][..]
        };
        for child_op in tail.iter().rev() {
            exec_plan_op(*child_op, tree, wire, root_buf, scratch, &mut bm_buf)?;
        }

        debug_assert_eq!(op.out_buf, 0);
        debug_assert_eq!(op.out_off, 0);
        debug_assert_eq!(op.n as usize, block_len);
        let k = op.k as usize;
        let scr = op.scr_off as usize;
        let src = op.src as usize;
        match op.kind {
            OpKind::Fill => caller_out.fill(op.a),
            OpKind::Flat => {
                let PivcoNode::Flat { base_rank, .. } = &tree.nodes[usize::from(op.node)] else {
                    unreachable!("flat op on a non-flat node");
                };
                let c2s = tree.flat_c2s(*base_rank);
                let nbytes = (block_len * usize::from(op.a)).div_ceil(8);
                unpack_flat_codes(op.a, block_len, &wire[src..src + nbytes], c2s, caller_out);
            }
            OpKind::CstCst => match op.bm_src {
                BmSource::SparseOnes => {
                    let byte_len = usize::from(op.bm_len) * 2;
                    scatter_sparse_cst_cst(
                        &wire[src..src + byte_len],
                        block_len,
                        op.a,
                        op.b,
                        caller_out,
                    )?;
                }
                BmSource::SparseZeros => {
                    let byte_len = usize::from(op.bm_len) * 2;
                    scatter_sparse_cst_cst(
                        &wire[src..src + byte_len],
                        block_len,
                        op.b,
                        op.a,
                        caller_out,
                    )?;
                }
                _ => {
                    let bm = materialize_plan_bm(op, block_len, wire, &mut bm_buf, &mut ())?;
                    merge_cst_cst(bm, block_len, op.a, op.b, caller_out);
                }
            },
            OpKind::CstVec => match op.bm_src {
                BmSource::SparseOnes => {
                    let byte_len = usize::from(op.bm_len) * 2;
                    scatter_sparse_cst_vec(
                        &wire[src..src + byte_len],
                        block_len,
                        op.a,
                        &root_buf[k..block_len],
                        caller_out,
                    )?;
                }
                BmSource::SparseZeros if k <= 64 => {
                    let byte_len = usize::from(op.bm_len) * 2;
                    scatter_sparse_majority_out(
                        &wire[src..src + byte_len],
                        block_len,
                        k,
                        &root_buf[k..block_len],
                        None,
                        op.a,
                        caller_out,
                    )?;
                }
                _ => {
                    let bm = materialize_plan_bm(op, block_len, wire, &mut bm_buf, &mut ())?;
                    let vc = merge_cst_vec(bm, block_len, op.a, &root_buf[k..], caller_out);
                    pivco_ensure_eq!(vc, block_len - k, "Corrupt PIVCO bitmap popcount mismatch");
                }
            },
            OpKind::VecCst => match op.bm_src {
                BmSource::SparseZeros => {
                    let byte_len = usize::from(op.bm_len) * 2;
                    scatter_sparse_cst_vec(
                        &wire[src..src + byte_len],
                        block_len,
                        op.b,
                        &root_buf[k..block_len],
                        caller_out,
                    )?;
                }
                BmSource::SparseOnes if k <= 64 => {
                    let byte_len = usize::from(op.bm_len) * 2;
                    scatter_sparse_majority_out(
                        &wire[src..src + byte_len],
                        block_len,
                        k,
                        &root_buf[k..block_len],
                        None,
                        op.b,
                        caller_out,
                    )?;
                }
                _ => {
                    let bm = materialize_plan_bm(op, block_len, wire, &mut bm_buf, &mut ())?;
                    let vc = merge_vec_cst(bm, block_len, &root_buf[k..], op.b, caller_out);
                    pivco_ensure_eq!(vc, block_len - k, "Corrupt PIVCO bitmap popcount mismatch");
                }
            },
            OpKind::VecVecLeft => {
                if matches!(op.bm_src, BmSource::SparseOnes) && k <= 64 {
                    let byte_len = usize::from(op.bm_len) * 2;
                    scatter_sparse_majority_out(
                        &wire[src..src + byte_len],
                        block_len,
                        k,
                        &root_buf[k..block_len],
                        Some(&scratch[scr..scr + k]),
                        0,
                        caller_out,
                    )?;
                } else {
                    let bm = materialize_plan_bm(op, block_len, wire, &mut bm_buf, &mut ())?;
                    let rc = merge_vec_vec(
                        bm,
                        block_len,
                        &root_buf[k..],
                        &scratch[scr..scr + k + MERGE_OVERREAD],
                        caller_out,
                    );
                    pivco_ensure_eq!(rc, k, "Corrupt PIVCO bitmap popcount mismatch");
                }
            }
            OpKind::VecVecRight => {
                if matches!(op.bm_src, BmSource::SparseZeros) && k <= 64 {
                    let byte_len = usize::from(op.bm_len) * 2;
                    scatter_sparse_majority_out(
                        &wire[src..src + byte_len],
                        block_len,
                        k,
                        &root_buf[k..block_len],
                        Some(&scratch[scr..scr + k]),
                        0,
                        caller_out,
                    )?;
                } else {
                    let bm = materialize_plan_bm(op, block_len, wire, &mut bm_buf, &mut ())?;
                    let rc = merge_vec_vec(
                        bm,
                        block_len,
                        &scratch[scr..scr + k + MERGE_OVERREAD],
                        &root_buf[k..],
                        caller_out,
                    );
                    pivco_ensure_eq!(rc, block_len - k, "Corrupt PIVCO bitmap popcount mismatch");
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn exact_plan_needs_workspace(ops: &[PlanOp]) -> bool {
    ops.len() > 1
        || matches!(
            ops.first().map(|op| op.kind),
            Some(OpKind::CstVec | OpKind::VecCst | OpKind::VecVecLeft | OpKind::VecVecRight)
        )
}

/// Fills `ops` for one block and validates framing, `node_headers` fields, `body`
/// zero alignment pad bytes, and `body` slice bounds without materializing `Sparse*` or
/// `Rans` bitmaps.
fn plan_block(
    tree: &PivcoTree,
    block_len: usize,
    wire: &[u8],
    trace: &mut impl Trace,
    ops: &mut alloc::vec::Vec<PlanOp>,
) -> Result<()> {
    ops.clear();
    if block_len == 0 {
        trace_tail_pad(trace, wire, 0, 0);
        verify_zero_tail_pad(wire, 0)?;
        return Ok(());
    }

    let root_fill = |sym: u8| PlanOp {
        kind: OpKind::Fill,
        out_buf: 0,
        a: sym,
        b: 0,
        bm_src: BmSource::Raw,
        node: 0,
        bm_len: 0,
        n: block_len as u32,
        out_off: 0,
        scr_off: 0,
        k: 0,
        src: 0,
    };

    match &tree.nodes[0] {
        PivcoNode::SingleLeaf { sym } => {
            trace.node(0, block_len);
            trace_tail_pad(trace, wire, 0, 0);
            verify_zero_tail_pad(wire, 0)?;
            ops.push(root_fill(*sym));
            return Ok(());
        }
        PivcoNode::Flat { depth, .. } => {
            let nbytes = (block_len * usize::from(*depth)).div_ceil(8);
            pivco_ensure!(
                nbytes <= wire.len(),
                "Truncated PIVCO flat root ({nbytes} bytes > {})",
                wire.len()
            );
            trace.node(0, block_len);
            trace.field(0, nbytes, Field::FlatCodes);
            trace_tail_pad(trace, wire, 0, nbytes);
            verify_zero_tail_pad(wire, nbytes)?;
            ops.push(PlanOp {
                kind: OpKind::Flat,
                a: *depth,
                src: 0,
                ..root_fill(0)
            });
            return Ok(());
        }
        PivcoNode::Internal { .. } => {}
    }

    let (hdr, body) = split_internal_block(wire)?;
    let b0 = wire.len() - body.len();
    trace.field(0, 2, Field::HdrLen(hdr.len() as u16));
    if b0 > 2 + hdr.len() {
        trace.field(2 + hdr.len(), b0, Field::HeaderPad);
    }
    let mut hcur = 0usize;
    let mut bcur = 0usize;
    let visit = |node: u16, out_buf: u8, n: usize, out_off: u32, scr_off: u32| Frame {
        node,
        out_buf,
        n: n as u32,
        out_off,
        scr_off,
    };
    let mut stack = [Frame::EMPTY; PLAN_STACK_CAP];
    let mut stack_len = 0usize;
    let mut next = Some(visit(0, 0, block_len, 0, 0));

    while let Some(frame) = next.take().or_else(|| {
        (stack_len > 0).then(|| {
            stack_len -= 1;
            stack[stack_len]
        })
    }) {
        let Frame {
            node,
            out_buf,
            n,
            out_off,
            scr_off,
        } = frame;
        if n == 0 {
            continue;
        }
        trace.node(node, n as usize);
        let fill = |sym: u8| PlanOp {
            kind: OpKind::Fill,
            out_buf,
            a: sym,
            b: 0,
            bm_src: BmSource::Raw,
            node,
            bm_len: 0,
            n,
            out_off,
            scr_off,
            k: 0,
            src: 0,
        };
        let len = n as usize;
        let (left_child, right_child) = match &tree.nodes[usize::from(node)] {
            PivcoNode::SingleLeaf { sym } => {
                ops.push(fill(*sym));
                continue;
            }
            PivcoNode::Flat { depth, .. } => {
                let nbytes = (len * usize::from(*depth)).div_ceil(8);
                let next_bcur = bcur
                    .checked_add(nbytes)
                    .filter(|&end| end <= body.len())
                    .ok_or_else(|| pivco_err!("Truncated PIVCO flat subtree ({nbytes} bytes)"))?;
                ops.push(PlanOp {
                    kind: OpKind::Flat,
                    a: *depth,
                    src: (b0 + bcur) as u32,
                    ..fill(0)
                });
                trace.field(b0 + bcur, b0 + next_bcur, Field::FlatCodes);
                bcur = next_bcur;
                continue;
            }
            PivcoNode::Internal {
                left_child,
                right_child,
                ..
            } => (*left_child, *right_child),
        };

        pivco_ensure!(hcur < hdr.len(), "Truncated PIVCO block node_headers");
        let marker_byte = hdr[hcur];
        let marker = BitmapMarker::from_byte(marker_byte)?;
        trace.field(2 + hcur, 3 + hcur, Field::BitmapMarker(marker));
        hcur += 1;

        match marker {
            BitmapMarker::AllZero => {
                trace.routed(0);
                match left_child {
                    ChildSpec::Leaf(sym) => ops.push(fill(sym)),
                    ChildSpec::Node(l_idx) => {
                        next = Some(visit(l_idx, out_buf, len, out_off, scr_off));
                    }
                }
                continue;
            }
            BitmapMarker::AllOne => {
                trace.routed(len);
                match right_child {
                    ChildSpec::Leaf(sym) => ops.push(fill(sym)),
                    ChildSpec::Node(r_idx) => {
                        next = Some(visit(r_idx, out_buf, len, out_off, scr_off));
                    }
                }
                continue;
            }
            BitmapMarker::Raw
            | BitmapMarker::SparseOnes
            | BitmapMarker::SparseZeros
            | BitmapMarker::Rans { .. } => {}
        }

        let both_leaves =
            matches!(left_child, ChildSpec::Leaf(_)) && matches!(right_child, ChildSpec::Leaf(_));
        let k_right = if both_leaves {
            0
        } else {
            let kr = read_hdr_u16(hdr, &mut hcur)?;
            trace.field(hcur, 2 + hcur, Field::NRight(kr));
            trace.routed(usize::from(kr));
            let kr = usize::from(kr);
            pivco_ensure!(
                kr <= len,
                "PIVCO node n_right ({kr}) exceeds node length ({len})"
            );
            kr
        };

        let (bm_src, bm_len, src) = match marker {
            BitmapMarker::Raw => {
                let nbytes = len.div_ceil(8);
                let next_bcur = bcur
                    .checked_add(nbytes)
                    .filter(|&end| end <= body.len())
                    .ok_or_else(|| pivco_err!("Truncated PIVCO raw bitmap ({nbytes} bytes)"))?;
                let at = (b0 + bcur) as u32;
                trace.field(b0 + bcur, b0 + next_bcur, Field::RawBitmap);
                bcur = next_bcur;
                (BmSource::Raw, 0u16, at)
            }
            sparse @ (BitmapMarker::SparseOnes | BitmapMarker::SparseZeros) => {
                let invert = sparse == BitmapMarker::SparseZeros;
                let count = if both_leaves {
                    let count = read_hdr_u16(hdr, &mut hcur)?;
                    trace.field(hcur, 2 + hcur, Field::SparseCount(count));
                    usize::from(count)
                } else if invert {
                    len - k_right
                } else {
                    k_right
                };
                let pad_start = bcur;
                let (idx_start, _) = parse_sparse_body(body, &mut bcur, count, len)?;
                if idx_start > pad_start {
                    trace.field(b0 + pad_start, b0 + idx_start, Field::SparsePad);
                }
                trace.field(b0 + idx_start, b0 + bcur, Field::SparsePositions);
                let src_kind = if invert {
                    BmSource::SparseZeros
                } else {
                    BmSource::SparseOnes
                };
                (src_kind, count as u16, (b0 + idx_start) as u32)
            }
            BitmapMarker::Rans { flip, table } => {
                let coded_len_u16 = read_hdr_u16(hdr, &mut hcur)?;
                trace.field(hcur, 2 + hcur, Field::RansCodedLen(coded_len_u16));
                let pad_start = bcur;
                let (states_start, _) =
                    parse_rans_body(body, &mut bcur, usize::from(coded_len_u16))?;
                if states_start > pad_start {
                    trace.field(b0 + pad_start, b0 + states_start, Field::RansPad);
                }
                let words_start = b0 + states_start + BM_RANS_STATE_BYTES;
                trace.field(b0 + states_start, words_start, Field::RansStates);
                trace.field(words_start, b0 + bcur, Field::RansWords);
                (
                    BmSource::Rans { flip, table },
                    coded_len_u16,
                    (b0 + states_start) as u32,
                )
            }
            BitmapMarker::AllZero | BitmapMarker::AllOne => {
                unreachable!("constant markers handled above")
            }
        };

        let merge = |kind: OpKind, a: u8, b: u8, k: usize| PlanOp {
            kind,
            a,
            b,
            bm_src,
            bm_len,
            k: k as u32,
            src,
            ..fill(0)
        };

        let k_left = len - k_right;
        let other = 1 - out_buf;
        match (left_child, right_child) {
            (ChildSpec::Leaf(l_sym), ChildSpec::Leaf(r_sym)) => {
                ops.push(merge(OpKind::CstCst, l_sym, r_sym, 0));
            }
            (ChildSpec::Leaf(l_sym), ChildSpec::Node(r_idx)) => {
                ops.push(merge(OpKind::CstVec, l_sym, 0, k_left));
                if k_right > 0 {
                    next = Some(visit(
                        r_idx,
                        out_buf,
                        k_right,
                        out_off + k_left as u32,
                        scr_off,
                    ));
                }
            }
            (ChildSpec::Node(l_idx), ChildSpec::Leaf(r_sym)) => {
                ops.push(merge(OpKind::VecCst, 0, r_sym, k_right));
                if k_left > 0 {
                    next = Some(visit(
                        l_idx,
                        out_buf,
                        k_left,
                        out_off + k_right as u32,
                        scr_off,
                    ));
                }
            }
            (ChildSpec::Node(l_idx), ChildSpec::Node(r_idx)) => {
                if k_left >= k_right {
                    ops.push(merge(OpKind::VecVecLeft, 0, 0, k_right));
                    if k_right > 0 {
                        debug_assert!(stack_len < PLAN_STACK_CAP);
                        stack[stack_len] = visit(r_idx, other, k_right, scr_off, out_off);
                        stack_len += 1;
                    }
                    next = Some(visit(
                        l_idx,
                        out_buf,
                        k_left,
                        out_off + k_right as u32,
                        scr_off + k_right as u32,
                    ));
                } else {
                    ops.push(merge(OpKind::VecVecRight, 0, 0, k_left));
                    debug_assert!(stack_len < PLAN_STACK_CAP);
                    stack[stack_len] = visit(
                        r_idx,
                        out_buf,
                        k_right,
                        out_off + k_left as u32,
                        scr_off + k_left as u32,
                    );
                    stack_len += 1;
                    if k_left > 0 {
                        next = Some(visit(l_idx, other, k_left, scr_off, out_off));
                    }
                }
            }
        }
    }

    pivco_ensure_eq!(
        hcur,
        hdr.len(),
        "PIVCO block node_headers has {} trailing bytes",
        hdr.len().saturating_sub(hcur)
    );
    trace_tail_pad(trace, body, b0, bcur);
    verify_zero_tail_pad(body, bcur)
}

/// Runs the recorded plan with `root_syms` as the block's output buffer, materializing
/// `Sparse*` and `Rans` bitmaps into `bm_buf` immediately before each merge and verifying
/// that every `!both_leaves` merge consumed the `n_right` count recorded in `node_headers`.
fn run_plan(
    ops: &[PlanOp],
    tree: &PivcoTree,
    wire: &[u8],
    root_syms: &mut [u8],
    scratch: &mut [u8],
    bm_buf: &mut [MaybeUninit<u8>],
) -> Result<()> {
    for op in ops.iter().rev() {
        exec_plan_op(*op, tree, wire, root_syms, scratch, bm_buf)?;
    }
    Ok(())
}

/// Fast-path for `SingleLeaf` and `Flat` root trees, decoding straight into `out[..block_len]`
/// without touching `DecodeWorkspace` buffers while preserving all wire framing and zero-pad
/// checks.
#[inline]
fn try_decode_trivial_root(
    tree: &PivcoTree,
    block_len: usize,
    wire: &[u8],
    out: &mut [u8],
) -> Option<Result<()>> {
    match &tree.nodes[0] {
        PivcoNode::SingleLeaf { sym } => {
            if u32::try_from(wire.len()).is_err() {
                return Some(Err(pivco_err!(
                    "Pivco block tree payload too large ({} bytes)",
                    wire.len()
                )));
            }
            if let Err(e) = verify_zero_tail_pad(wire, 0) {
                return Some(Err(e));
            }
            out[..block_len].fill(*sym);
            Some(Ok(()))
        }
        PivcoNode::Flat { depth, base_rank } => {
            if u32::try_from(wire.len()).is_err() {
                return Some(Err(pivco_err!(
                    "Pivco block tree payload too large ({} bytes)",
                    wire.len()
                )));
            }
            let nbytes = (block_len * usize::from(*depth)).div_ceil(8);
            if nbytes > wire.len() {
                return Some(Err(pivco_err!(
                    "Truncated PIVCO flat root ({nbytes} bytes > {})",
                    wire.len()
                )));
            }
            if let Err(e) = verify_zero_tail_pad(wire, nbytes) {
                return Some(Err(e));
            }
            if tree.is_identity_flat8 {
                out[..block_len].copy_from_slice(&wire[..block_len]);
            } else if *depth == 8 {
                let c2s = tree.flat_c2s(*base_rank);
                map_bytes_lut_unchecked(&wire[..block_len], c2s, &mut out[..block_len]);
            } else {
                let c2s = tree.flat_c2s(*base_rank);
                unpack_flat_codes(
                    *depth,
                    block_len,
                    &wire[..nbytes],
                    c2s,
                    &mut out[..block_len],
                );
            }
            Some(Ok(()))
        }
        PivcoNode::Internal { .. } => None,
    }
}

/// Reports `wire[used..]`, the zero tail pad of a block or its body at `base`, if there is one.
fn trace_tail_pad(trace: &mut impl Trace, wire: &[u8], base: usize, used: usize) {
    if used < wire.len() {
        trace.field(base + used, base + wire.len(), Field::BlockPad);
    }
}

#[inline]
fn materialize_plan_bm<'a>(
    op: PlanOp,
    len: usize,
    wire: &'a [u8],
    bm_buf: &'a mut [MaybeUninit<u8>],
    trace: &mut impl Trace,
) -> Result<&'a [u8]> {
    let nbytes = len.div_ceil(8);
    let src = op.src as usize;
    match op.bm_src {
        BmSource::Raw => Ok(&wire[src..src + nbytes]),
        BmSource::SparseOnes => {
            let byte_len = usize::from(op.bm_len) * 2;
            let dense = scatter_sparse_indices(
                &wire[src..src + byte_len],
                len,
                false,
                &mut bm_buf[..nbytes],
            )?;
            Ok(dense)
        }
        BmSource::SparseZeros => {
            let byte_len = usize::from(op.bm_len) * 2;
            let dense = scatter_sparse_indices(
                &wire[src..src + byte_len],
                len,
                true,
                &mut bm_buf[..nbytes],
            )?;
            Ok(dense)
        }
        BmSource::Rans { flip, table } => {
            let coded_len = usize::from(op.bm_len);
            let dense = decode_static_byte_rans_traced(
                &wire[src..src + coded_len],
                len,
                flip,
                usize::from(table),
                &mut bm_buf[..nbytes],
                trace,
            )?;
            Ok(dense)
        }
    }
}

#[inline]
fn exec_plan_op(
    op: PlanOp,
    tree: &PivcoTree,
    wire: &[u8],
    root_syms: &mut [u8],
    scratch: &mut [u8],
    bm_buf: &mut [MaybeUninit<u8>],
) -> Result<()> {
    let (out, other) = if op.out_buf == 0 {
        (root_syms, &scratch[..])
    } else {
        (scratch, &*root_syms)
    };
    let n = op.n as usize;
    let k = op.k as usize;
    let out = &mut out[op.out_off as usize..];
    let scr = op.scr_off as usize;
    let src = op.src as usize;
    match op.kind {
        OpKind::Fill => out[..n].fill(op.a),
        OpKind::Flat => {
            let PivcoNode::Flat { base_rank, .. } = &tree.nodes[usize::from(op.node)] else {
                unreachable!("flat op on a non-flat node");
            };
            let c2s = tree.flat_c2s(*base_rank);
            let nbytes = (n * usize::from(op.a)).div_ceil(8);
            unpack_flat_codes(op.a, n, &wire[src..src + nbytes], c2s, &mut out[..n]);
        }
        OpKind::CstCst => match op.bm_src {
            BmSource::SparseOnes => {
                let byte_len = usize::from(op.bm_len) * 2;
                scatter_sparse_cst_cst(&wire[src..src + byte_len], n, op.a, op.b, &mut out[..n])?;
            }
            BmSource::SparseZeros => {
                let byte_len = usize::from(op.bm_len) * 2;
                scatter_sparse_cst_cst(&wire[src..src + byte_len], n, op.b, op.a, &mut out[..n])?;
            }
            _ => {
                let bm = materialize_plan_bm(op, n, wire, bm_buf, &mut ())?;
                merge_cst_cst(bm, n, op.a, op.b, &mut out[..n]);
            }
        },
        OpKind::CstVec => {
            let count = n - k;
            if matches!(op.bm_src, BmSource::SparseOnes) && count <= 256 {
                let byte_len = usize::from(op.bm_len) * 2;
                let mut tmp = [0u8; 256];
                tmp[..count].copy_from_slice(&out[k..n]);
                scatter_sparse_cst_vec(
                    &wire[src..src + byte_len],
                    n,
                    op.a,
                    &tmp[..count],
                    &mut out[..n],
                )?;
            } else if matches!(op.bm_src, BmSource::SparseZeros) && k <= 64 {
                let byte_len = usize::from(op.bm_len) * 2;
                scatter_sparse_majority_in_place(
                    &wire[src..src + byte_len],
                    n,
                    k,
                    None,
                    op.a,
                    &mut out[..n],
                )?;
            } else {
                let bm = materialize_plan_bm(op, n, wire, bm_buf, &mut ())?;
                let vc = merge_cst_vec_in_place(bm, n, op.a, k, out);
                pivco_ensure_eq!(vc, count, "Corrupt PIVCO bitmap popcount mismatch");
            }
        }
        OpKind::VecCst => {
            let count = n - k;
            if matches!(op.bm_src, BmSource::SparseZeros) && count <= 256 {
                let byte_len = usize::from(op.bm_len) * 2;
                let mut tmp = [0u8; 256];
                tmp[..count].copy_from_slice(&out[k..n]);
                scatter_sparse_cst_vec(
                    &wire[src..src + byte_len],
                    n,
                    op.b,
                    &tmp[..count],
                    &mut out[..n],
                )?;
            } else if matches!(op.bm_src, BmSource::SparseOnes) && k <= 64 {
                let byte_len = usize::from(op.bm_len) * 2;
                scatter_sparse_majority_in_place(
                    &wire[src..src + byte_len],
                    n,
                    k,
                    None,
                    op.b,
                    &mut out[..n],
                )?;
            } else {
                let bm = materialize_plan_bm(op, n, wire, bm_buf, &mut ())?;
                let vc = merge_vec_cst_in_place(bm, n, k, op.b, out);
                pivco_ensure_eq!(vc, count, "Corrupt PIVCO bitmap popcount mismatch");
            }
        }
        OpKind::VecVecLeft => {
            if matches!(op.bm_src, BmSource::SparseOnes) && k <= 64 {
                let byte_len = usize::from(op.bm_len) * 2;
                scatter_sparse_majority_in_place(
                    &wire[src..src + byte_len],
                    n,
                    k,
                    Some(&other[scr..scr + k]),
                    0,
                    &mut out[..n],
                )?;
            } else {
                let bm = materialize_plan_bm(op, n, wire, bm_buf, &mut ())?;
                let rc = merge_vec_vec_in_place_left(
                    bm,
                    n,
                    k,
                    &other[scr..scr + k + MERGE_OVERREAD],
                    out,
                );
                pivco_ensure_eq!(rc, k, "Corrupt PIVCO bitmap popcount mismatch");
            }
        }
        OpKind::VecVecRight => {
            if matches!(op.bm_src, BmSource::SparseZeros) && k <= 64 {
                let byte_len = usize::from(op.bm_len) * 2;
                scatter_sparse_majority_in_place(
                    &wire[src..src + byte_len],
                    n,
                    k,
                    Some(&other[scr..scr + k]),
                    0,
                    &mut out[..n],
                )?;
            } else {
                let bm = materialize_plan_bm(op, n, wire, bm_buf, &mut ())?;
                let rc = merge_vec_vec_in_place_right(
                    bm,
                    n,
                    &other[scr..scr + k + MERGE_OVERREAD],
                    k,
                    out,
                );
                pivco_ensure_eq!(rc, n - k, "Corrupt PIVCO bitmap popcount mismatch");
            }
        }
    }
    Ok(())
}

/// Fills `out[..len]` with `maj_sym` and scatters `min_sym` at each strictly-increasing sparse
/// index, avoiding dense bitmap materialization and `merge_cst_cst`.
#[inline]
fn scatter_sparse_cst_cst(
    idx_bytes: &[u8],
    len: usize,
    maj_sym: u8,
    min_sym: u8,
    out: &mut [u8],
) -> Result<()> {
    out[..len].fill(maj_sym);
    let mut prev: Option<usize> = None;
    for &[lo, hi] in idx_bytes.as_chunks::<2>().0 {
        let idx = usize::from(u16::from_le_bytes([lo, hi]));
        pivco_ensure!(
            idx < len,
            "PIVCO sparse index {idx} out of bounds for length {len}"
        );
        if let Some(p) = prev {
            pivco_ensure!(
                idx > p,
                "PIVCO sparse indices must be strictly increasing ({idx} <= {p})"
            );
        }
        prev = Some(idx);
        out[idx] = min_sym;
    }
    Ok(())
}

/// Fills `out[..len]` with `cst_sym` and scatters `vec_src` elements at each strictly-increasing
/// sparse index, avoiding dense bitmap materialization and `merge_cst_vec`/`merge_vec_cst`.
#[inline]
fn scatter_sparse_cst_vec(
    idx_bytes: &[u8],
    len: usize,
    cst_sym: u8,
    vec_src: &[u8],
    out: &mut [u8],
) -> Result<()> {
    let count = idx_bytes.len() / 2;
    pivco_ensure_eq!(
        count,
        vec_src.len(),
        "Corrupt PIVCO bitmap popcount mismatch"
    );
    out[..len].fill(cst_sym);
    let mut prev: Option<usize> = None;
    for (&[lo, hi], &sym) in idx_bytes.as_chunks::<2>().0.iter().zip(vec_src) {
        let idx = usize::from(u16::from_le_bytes([lo, hi]));
        pivco_ensure!(
            idx < len,
            "PIVCO sparse index {idx} out of bounds for length {len}"
        );
        if let Some(p) = prev {
            pivco_ensure!(
                idx > p,
                "PIVCO sparse indices must be strictly increasing ({idx} <= {p})"
            );
        }
        prev = Some(idx);
        out[idx] = sym;
    }
    Ok(())
}

/// In-place sparse merge when the majority child (`len - k` bytes) sits at `out[k..len]` and the
/// minority child (`k` bytes, either constant `min_cst` or `min_vec`) sits at `idx_bytes`.
/// Shifts each untouched majority span backward via `copy_within`; the final suffix after the last
/// sparse index is already in place.
#[inline]
fn scatter_sparse_majority_in_place(
    idx_bytes: &[u8],
    len: usize,
    k: usize,
    min_vec: Option<&[u8]>,
    min_cst: u8,
    out: &mut [u8],
) -> Result<()> {
    let count = idx_bytes.len() / 2;
    pivco_ensure_eq!(count, k, "Corrupt PIVCO bitmap popcount mismatch");
    let mut dst = 0usize;
    let mut src = k;
    let mut prev: Option<usize> = None;
    for (i, &[lo, hi]) in idx_bytes.as_chunks::<2>().0.iter().enumerate() {
        let idx = usize::from(u16::from_le_bytes([lo, hi]));
        pivco_ensure!(
            idx < len,
            "PIVCO sparse index {idx} out of bounds for length {len}"
        );
        if let Some(p) = prev {
            pivco_ensure!(
                idx > p,
                "PIVCO sparse indices must be strictly increasing ({idx} <= {p})"
            );
        }
        prev = Some(idx);
        let span = idx - dst;
        pivco_ensure!(
            src + span <= len,
            "PIVCO sparse index {idx} leaves too few elements"
        );
        if span > 0 {
            out.copy_within(src..src + span, dst);
            src += span;
        }
        out[idx] = min_vec.map_or(min_cst, |v| v[i]);
        dst = idx + 1;
    }
    debug_assert_eq!(src, dst);
    Ok(())
}

/// Out-of-place sparse merge for `run_plan_exact` when the majority child (`len - k` bytes) is in
/// `maj_vec` and the minority child (`k` bytes, either constant `min_cst` or `min_vec`) sits at
/// `idx_bytes`.
#[inline]
fn scatter_sparse_majority_out(
    idx_bytes: &[u8],
    len: usize,
    k: usize,
    maj_vec: &[u8],
    min_vec: Option<&[u8]>,
    min_cst: u8,
    out: &mut [u8],
) -> Result<()> {
    let count = idx_bytes.len() / 2;
    pivco_ensure_eq!(count, k, "Corrupt PIVCO bitmap popcount mismatch");
    let mut dst = 0usize;
    let mut src = 0usize;
    let mut prev: Option<usize> = None;
    for (i, &[lo, hi]) in idx_bytes.as_chunks::<2>().0.iter().enumerate() {
        let idx = usize::from(u16::from_le_bytes([lo, hi]));
        pivco_ensure!(
            idx < len,
            "PIVCO sparse index {idx} out of bounds for length {len}"
        );
        if let Some(p) = prev {
            pivco_ensure!(
                idx > p,
                "PIVCO sparse indices must be strictly increasing ({idx} <= {p})"
            );
        }
        prev = Some(idx);
        let span = idx - dst;
        pivco_ensure!(
            src + span <= maj_vec.len(),
            "PIVCO sparse index {idx} leaves too few elements"
        );
        if span > 0 {
            out[dst..idx].copy_from_slice(&maj_vec[src..src + span]);
            src += span;
        }
        out[idx] = min_vec.map_or(min_cst, |v| v[i]);
        dst = idx + 1;
    }
    if dst < len {
        out[dst..len].copy_from_slice(&maj_vec[src..maj_vec.len()]);
    }
    Ok(())
}
