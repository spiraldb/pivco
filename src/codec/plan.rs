// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Two-phase Inside-Block Split block decoder (`PH` and `PHA`).
//!
//! Splits block decoding into two loops over the same ping-pong buffers:
//!
//! 1. [`plan_block`] walks `node_headers` and `body` in pre-order with an
//!    explicit stack, reading `n_right`, sparse `count`, and rANS `coded_len` from `node_headers`
//!    and verifying zero alignment pad bytes and slice bounds in `body` without materializing any
//!    `Sparse*` or `Rans` bitmaps during planning.
//! 2. [`run_plan`] executes the ops backwards so every merge runs after both of
//!    its subtrees, materializing each `Sparse*` or `Rans` bitmap into a single reusable
//!    stack L1 buffer (`<= 4,096` B) immediately before its merge and verifying that each
//!    `!both_leaves` merge consumed the exact `n_right` count recorded in `node_headers`.

#![expect(clippy::cast_possible_truncation)]

use core::mem::MaybeUninit;

use crate::bytes::MAX_BYTE_BLOCK_SIZE;
use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::error::pivco_err;
use crate::inspect::Field;
use crate::inspect::Trace;
use crate::simd::MERGE_OVERREAD;
use crate::simd::map_bytes_lut_unchecked;
use crate::simd::merge_cst_cst;
use crate::simd::merge_cst_vec_in_place;
use crate::simd::merge_cst_vec_sparse;
use crate::simd::merge_vec_cst_in_place;
use crate::simd::merge_vec_cst_sparse;
use crate::simd::merge_vec_vec;
use crate::simd::merge_vec_vec_in_place_left;
use crate::simd::merge_vec_vec_in_place_right;
use crate::simd::unpack_flat_codes;
use crate::tree::ChildSpec;
use crate::tree::MAX_TREE_DEPTH;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;

use super::DecodeWorkspace;
use super::MAX_BM_BYTES;
use super::ROOT_SYM_OFFSET;
use super::SCRATCH_SYM_OFFSET;
use super::node_wire::EncodedBitmap;
use super::node_wire::ParsedNode;
use super::node_wire::parse_internal_node_traced;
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
        if block_len == 0 {
            verify_zero_tail_pad(block_tree_bytes, 0)?;
            return Ok(&[]);
        }
        pivco_ensure!(
            block_len <= MAX_BYTE_BLOCK_SIZE,
            "Pivco block length {block_len} exceeds maximum {MAX_BYTE_BLOCK_SIZE}"
        );
        self.ensure_for_tree(tree, block_len, true);
        if let Some(res) = try_decode_trivial_root(
            tree,
            block_len,
            block_tree_bytes,
            &mut self.root_syms[ROOT_SYM_OFFSET..ROOT_SYM_OFFSET + block_len],
        ) {
            res?;
            return Ok(&self.root_syms[ROOT_SYM_OFFSET..ROOT_SYM_OFFSET + block_len]);
        }
        let (hdr, body) = split_internal_block(block_tree_bytes)?;
        let mut bm_buf = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
        let scratch = if tree.has_vec_vec {
            &mut self.scratch[SCRATCH_SYM_OFFSET..]
        } else {
            &mut []
        };
        let root_buf = &mut self.root_syms[ROOT_SYM_OFFSET..];
        let mut dec = DirectDec::new(tree, hdr, body, &mut bm_buf);
        dec.decode_node(0, block_len, root_buf, scratch)?;
        dec.finish()?;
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
        self.ensure_for_tree(tree, block_len, true);
        pivco_ensure!(
            u32::try_from(block_tree_bytes.len()).is_ok(),
            "Pivco block tree payload too large ({} bytes)",
            block_tree_bytes.len()
        );
        plan_block(tree, block_len, block_tree_bytes, trace, &mut self.plan_ops)?;
        let mut bm_buf = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
        let mut root = core::mem::take(&mut self.root_syms);
        let scratch = if tree.has_vec_vec {
            &mut self.scratch[SCRATCH_SYM_OFFSET..]
        } else {
            &mut []
        };
        let res = run_plan(
            &self.plan_ops,
            tree,
            block_tree_bytes,
            &mut root[..block_len + MERGE_OVERREAD],
            scratch,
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
        if block_len == 0 {
            return verify_zero_tail_pad(block_tree_bytes, 0);
        }
        pivco_ensure!(
            block_len <= MAX_BYTE_BLOCK_SIZE,
            "Pivco block length {block_len} exceeds maximum {MAX_BYTE_BLOCK_SIZE}"
        );
        if let Some(res) =
            try_decode_trivial_root(tree, block_len, block_tree_bytes, &mut out[..block_len])
        {
            return res;
        }
        self.ensure_for_tree(tree, block_len, false);
        let (hdr, body) = split_internal_block(block_tree_bytes)?;
        let mut bm_buf = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
        let scratch = if tree.has_vec_vec {
            &mut self.scratch[SCRATCH_SYM_OFFSET..]
        } else {
            &mut []
        };
        let mut dec = DirectDec::new(tree, hdr, body, &mut bm_buf);
        dec.decode_node(0, block_len, out, scratch)?;
        dec.finish()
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
        pivco_ensure!(
            block_len <= MAX_BYTE_BLOCK_SIZE,
            "Pivco block length {block_len} exceeds maximum {MAX_BYTE_BLOCK_SIZE}"
        );
        if let Some(res) = try_decode_trivial_root(tree, block_len, block_tree_bytes, out) {
            return res;
        }
        self.ensure_for_tree(tree, block_len, true);
        let (hdr, body) = split_internal_block(block_tree_bytes)?;
        let mut bm_buf = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
        let scratch = if tree.has_vec_vec {
            &mut self.scratch[SCRATCH_SYM_OFFSET..]
        } else {
            &mut []
        };
        let root_buf = &mut self.root_syms[ROOT_SYM_OFFSET..];
        let mut dec = DirectDec::new(tree, hdr, body, &mut bm_buf);
        dec.decode_root_exact(block_len, root_buf, scratch, out)?;
        dec.finish()
    }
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
    pivco_ensure!(
        block_len <= MAX_BYTE_BLOCK_SIZE,
        "Pivco block length {block_len} exceeds maximum {MAX_BYTE_BLOCK_SIZE}"
    );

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
    if ops.capacity() < tree.nodes.len() {
        ops.reserve(tree.nodes.len());
    }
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

        let both_leaves =
            matches!(left_child, ChildSpec::Leaf(_)) && matches!(right_child, ChildSpec::Leaf(_));
        let (k_right, bm_src, bm_len, src) = match parse_internal_node_traced(
            both_leaves,
            len,
            hdr,
            &mut hcur,
            body,
            &mut bcur,
            b0,
            trace,
        )? {
            ParsedNode::AllZero => {
                match left_child {
                    ChildSpec::Leaf(sym) => ops.push(fill(sym)),
                    ChildSpec::Node(l_idx) => {
                        next = Some(visit(l_idx, out_buf, len, out_off, scr_off));
                    }
                }
                continue;
            }
            ParsedNode::AllOne => {
                match right_child {
                    ChildSpec::Leaf(sym) => ops.push(fill(sym)),
                    ChildSpec::Node(r_idx) => {
                        next = Some(visit(r_idx, out_buf, len, out_off, scr_off));
                    }
                }
                continue;
            }
            ParsedNode::Coded {
                n_right,
                body_start,
                bm,
            } => {
                let (bm_src, bm_len) = match bm {
                    EncodedBitmap::Raw(_) => (BmSource::Raw, 0u16),
                    EncodedBitmap::Sparse {
                        idx_bytes,
                        invert: false,
                    } => (BmSource::SparseOnes, (idx_bytes.len() / 2) as u16),
                    EncodedBitmap::Sparse {
                        idx_bytes,
                        invert: true,
                    } => (BmSource::SparseZeros, (idx_bytes.len() / 2) as u16),
                    EncodedBitmap::Rans {
                        payload,
                        flip,
                        table,
                    } => (BmSource::Rans { flip, table }, payload.len() as u16),
                };
                (
                    usize::from(n_right),
                    bm_src,
                    bm_len,
                    (b0 + body_start as usize) as u32,
                )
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
    let bm = match op.bm_src {
        BmSource::Raw => EncodedBitmap::Raw(&wire[src..src + nbytes]),
        BmSource::SparseOnes => EncodedBitmap::Sparse {
            idx_bytes: &wire[src..src + usize::from(op.bm_len) * 2],
            invert: false,
        },
        BmSource::SparseZeros => EncodedBitmap::Sparse {
            idx_bytes: &wire[src..src + usize::from(op.bm_len) * 2],
            invert: true,
        },
        BmSource::Rans { flip, table } => EncodedBitmap::Rans {
            payload: &wire[src..src + usize::from(op.bm_len)],
            flip,
            table,
        },
    };
    bm.materialize(len, bm_buf, trace)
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
        OpKind::CstCst => {
            let bm = materialize_plan_bm(op, n, wire, bm_buf, &mut ())?;
            merge_cst_cst(bm, n, op.a, op.b, &mut out[..n]);
        }
        OpKind::CstVec => {
            let bm = materialize_plan_bm(op, n, wire, bm_buf, &mut ())?;
            let vc = merge_cst_vec_in_place(bm, n, op.a, k, out);
            pivco_ensure_eq!(vc, n - k, "Corrupt PIVCO bitmap popcount mismatch");
        }
        OpKind::VecCst => {
            let bm = materialize_plan_bm(op, n, wire, bm_buf, &mut ())?;
            let vc = merge_vec_cst_in_place(bm, n, k, op.b, out);
            pivco_ensure_eq!(vc, n - k, "Corrupt PIVCO bitmap popcount mismatch");
        }
        OpKind::VecVecLeft => {
            let bm = materialize_plan_bm(op, n, wire, bm_buf, &mut ())?;
            let rc = merge_vec_vec_in_place_left(bm, n, k, &other[scr..], out);
            pivco_ensure_eq!(rc, k, "Corrupt PIVCO bitmap popcount mismatch");
        }
        OpKind::VecVecRight => {
            let bm = materialize_plan_bm(op, n, wire, bm_buf, &mut ())?;
            let rc = merge_vec_vec_in_place_right(bm, n, &other[scr..], k, out);
            pivco_ensure_eq!(rc, n - k, "Corrupt PIVCO bitmap popcount mismatch");
        }
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn err_truncated_flat(nbytes: usize) -> crate::Error {
    pivco_err!("Truncated PIVCO flat subtree ({nbytes} bytes)")
}

#[cold]
#[inline(never)]
fn err_popcount_mismatch(got: usize, expected: usize) -> crate::Error {
    pivco_err!("Corrupt PIVCO bitmap popcount mismatch ({got} != {expected})")
}

#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "hot popcount check with cold error path"
)]
fn check_popcount(got: usize, expected: usize) -> Result<()> {
    if got == expected {
        Ok(())
    } else {
        Err(err_popcount_mismatch(got, expected))
    }
}

/// Compact state for single-pass recursive DFS block decoding. Bundling the invariant tree/wire
/// slices and cursors keeps recursive calls to 5 arguments (7 registers on aarch64 — zero stack
/// argument spills) and avoids constructing a `Vec<PlanOp>` per block.
struct DirectDec<'a> {
    tree: &'a PivcoTree,
    hdr: &'a [u8],
    hcur: usize,
    body: &'a [u8],
    bcur: usize,
    bm_buf: &'a mut [MaybeUninit<u8>; MAX_BM_BYTES],
}

impl<'a> DirectDec<'a> {
    #[inline]
    fn new(
        tree: &'a PivcoTree,
        hdr: &'a [u8],
        body: &'a [u8],
        bm_buf: &'a mut [MaybeUninit<u8>; MAX_BM_BYTES],
    ) -> Self {
        Self {
            tree,
            hdr,
            hcur: 0,
            body,
            bcur: 0,
            bm_buf,
        }
    }

    #[inline]
    fn finish(self) -> Result<()> {
        pivco_ensure_eq!(
            self.hcur,
            self.hdr.len(),
            "PIVCO block node_headers has {} trailing bytes",
            self.hdr.len().saturating_sub(self.hcur)
        );
        verify_zero_tail_pad(self.body, self.bcur)
    }

    /// Decodes the root internal node directly into exact-length `caller_out` while executing
    /// subtrees inside padded `(root_buf, scratch)`.
    fn decode_root_exact(
        &mut self,
        block_len: usize,
        root_buf: &mut [u8],
        scratch: &mut [u8],
        caller_out: &mut [u8],
    ) -> Result<()> {
        let PivcoNode::Internal {
            left_child,
            right_child,
            ..
        } = self.tree.nodes[0]
        else {
            unreachable!("trivial roots handled by try_decode_trivial_root");
        };
        let both_leaves =
            matches!(left_child, ChildSpec::Leaf(_)) && matches!(right_child, ChildSpec::Leaf(_));
        let (k_right, bm) = match parse_internal_node_traced(
            both_leaves,
            block_len,
            self.hdr,
            &mut self.hcur,
            self.body,
            &mut self.bcur,
            0,
            &mut (),
        )? {
            ParsedNode::AllZero => {
                match left_child {
                    ChildSpec::Leaf(sym) => caller_out.fill(sym),
                    ChildSpec::Node(l_idx) => {
                        self.decode_node(l_idx, block_len, root_buf, scratch)?;
                        caller_out.copy_from_slice(&root_buf[..block_len]);
                    }
                }
                return Ok(());
            }
            ParsedNode::AllOne => {
                match right_child {
                    ChildSpec::Leaf(sym) => caller_out.fill(sym),
                    ChildSpec::Node(r_idx) => {
                        self.decode_node(r_idx, block_len, root_buf, scratch)?;
                        caller_out.copy_from_slice(&root_buf[..block_len]);
                    }
                }
                return Ok(());
            }
            ParsedNode::Coded { n_right, bm, .. } => (usize::from(n_right), bm),
        };
        let k_left = block_len - k_right;
        match (left_child, right_child) {
            (ChildSpec::Leaf(l_sym), ChildSpec::Leaf(r_sym)) => {
                let bm_slice = bm.materialize(block_len, self.bm_buf, &mut ())?;
                merge_cst_cst(bm_slice, block_len, l_sym, r_sym, caller_out);
            }
            (ChildSpec::Leaf(l_sym), ChildSpec::Node(r_idx)) => {
                if k_right > 0 {
                    self.decode_node(r_idx, k_right, &mut root_buf[k_left..], scratch)?;
                }
                let bm_slice = bm.materialize(block_len, self.bm_buf, &mut ())?;
                let sparse = k_right.saturating_mul(8) < block_len;
                let vc = merge_cst_vec_sparse(
                    bm_slice,
                    block_len,
                    l_sym,
                    &root_buf[k_left..],
                    sparse,
                    caller_out,
                );
                if vc != k_right {
                    caller_out.fill(0);
                    return Err(err_popcount_mismatch(vc, k_right));
                }
            }
            (ChildSpec::Node(l_idx), ChildSpec::Leaf(r_sym)) => {
                if k_left > 0 {
                    self.decode_node(l_idx, k_left, &mut root_buf[k_right..], scratch)?;
                }
                let bm_slice = bm.materialize(block_len, self.bm_buf, &mut ())?;
                let sparse = k_left.saturating_mul(8) < block_len;
                let vc = merge_vec_cst_sparse(
                    bm_slice,
                    block_len,
                    &root_buf[k_right..],
                    r_sym,
                    sparse,
                    caller_out,
                );
                if vc != k_left {
                    caller_out.fill(0);
                    return Err(err_popcount_mismatch(vc, k_left));
                }
            }
            (ChildSpec::Node(l_idx), ChildSpec::Node(r_idx)) => {
                if k_left >= k_right {
                    self.decode_node(
                        l_idx,
                        k_left,
                        &mut root_buf[k_right..],
                        &mut scratch[k_right..],
                    )?;
                    if k_right > 0 {
                        self.decode_node(r_idx, k_right, scratch, root_buf)?;
                    }
                    let bm_slice = bm.materialize(block_len, self.bm_buf, &mut ())?;
                    let rc = merge_vec_vec(
                        bm_slice,
                        block_len,
                        &root_buf[k_right..],
                        scratch,
                        caller_out,
                    );
                    if rc != k_right {
                        caller_out.fill(0);
                        return Err(err_popcount_mismatch(rc, k_right));
                    }
                } else {
                    if k_left > 0 {
                        self.decode_node(l_idx, k_left, scratch, root_buf)?;
                    }
                    self.decode_node(
                        r_idx,
                        k_right,
                        &mut root_buf[k_left..],
                        &mut scratch[k_left..],
                    )?;
                    let bm_slice = bm.materialize(block_len, self.bm_buf, &mut ())?;
                    let rc = merge_vec_vec(
                        bm_slice,
                        block_len,
                        scratch,
                        &root_buf[k_left..],
                        caller_out,
                    );
                    if rc != k_right {
                        caller_out.fill(0);
                        return Err(err_popcount_mismatch(rc, k_right));
                    }
                }
            }
        }
        Ok(())
    }

    /// Direct single-pass recursive DFS decoder for an internal/flat/leaf subtree into `out[..len]`.
    fn decode_node(
        &mut self,
        node_idx: u16,
        len: usize,
        out: &mut [u8],
        scr: &mut [u8],
    ) -> Result<()> {
        match self.tree.nodes[usize::from(node_idx)] {
            PivcoNode::SingleLeaf { sym } => {
                out[..len].fill(sym);
                Ok(())
            }
            PivcoNode::Flat { depth, base_rank } => {
                let nbytes = (len * usize::from(depth)).div_ceil(8);
                let Some(next_bcur) = self
                    .bcur
                    .checked_add(nbytes)
                    .filter(|&end| end <= self.body.len())
                else {
                    return Err(err_truncated_flat(nbytes));
                };
                let c2s = self.tree.flat_c2s(base_rank);
                unpack_flat_codes(
                    depth,
                    len,
                    &self.body[self.bcur..next_bcur],
                    c2s,
                    &mut out[..len],
                );
                self.bcur = next_bcur;
                Ok(())
            }
            PivcoNode::Internal {
                left_child,
                right_child,
                ..
            } => {
                let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                    && matches!(right_child, ChildSpec::Leaf(_));
                let (k_right, bm) = match parse_internal_node_traced(
                    both_leaves,
                    len,
                    self.hdr,
                    &mut self.hcur,
                    self.body,
                    &mut self.bcur,
                    0,
                    &mut (),
                )? {
                    ParsedNode::AllZero => {
                        return match left_child {
                            ChildSpec::Leaf(sym) => {
                                out[..len].fill(sym);
                                Ok(())
                            }
                            ChildSpec::Node(l_idx) => self.decode_node(l_idx, len, out, scr),
                        };
                    }
                    ParsedNode::AllOne => {
                        return match right_child {
                            ChildSpec::Leaf(sym) => {
                                out[..len].fill(sym);
                                Ok(())
                            }
                            ChildSpec::Node(r_idx) => self.decode_node(r_idx, len, out, scr),
                        };
                    }
                    ParsedNode::Coded { n_right, bm, .. } => (usize::from(n_right), bm),
                };
                let k_left = len - k_right;
                match (left_child, right_child) {
                    (ChildSpec::Leaf(l_sym), ChildSpec::Leaf(r_sym)) => {
                        let bm_slice = bm.materialize(len, self.bm_buf, &mut ())?;
                        merge_cst_cst(bm_slice, len, l_sym, r_sym, &mut out[..len]);
                    }
                    (ChildSpec::Leaf(l_sym), ChildSpec::Node(r_idx)) => {
                        if k_right > 0 {
                            self.decode_node(r_idx, k_right, &mut out[k_left..], scr)?;
                        }
                        let bm_slice = bm.materialize(len, self.bm_buf, &mut ())?;
                        let vc = merge_cst_vec_in_place(bm_slice, len, l_sym, k_left, out);
                        check_popcount(vc, k_right)?;
                    }
                    (ChildSpec::Node(l_idx), ChildSpec::Leaf(r_sym)) => {
                        if k_left > 0 {
                            self.decode_node(l_idx, k_left, &mut out[k_right..], scr)?;
                        }
                        let bm_slice = bm.materialize(len, self.bm_buf, &mut ())?;
                        let vc = merge_vec_cst_in_place(bm_slice, len, k_right, r_sym, out);
                        check_popcount(vc, k_left)?;
                    }
                    (ChildSpec::Node(l_idx), ChildSpec::Node(r_idx)) => {
                        if k_left >= k_right {
                            self.decode_node(
                                l_idx,
                                k_left,
                                &mut out[k_right..],
                                &mut scr[k_right..],
                            )?;
                            if k_right > 0 {
                                self.decode_node(r_idx, k_right, scr, out)?;
                            }
                            let bm_slice = bm.materialize(len, self.bm_buf, &mut ())?;
                            let rc = merge_vec_vec_in_place_left(bm_slice, len, k_right, scr, out);
                            check_popcount(rc, k_right)?;
                        } else {
                            if k_left > 0 {
                                self.decode_node(l_idx, k_left, scr, out)?;
                            }
                            self.decode_node(
                                r_idx,
                                k_right,
                                &mut out[k_left..],
                                &mut scr[k_left..],
                            )?;
                            let bm_slice = bm.materialize(len, self.bm_buf, &mut ())?;
                            let rc = merge_vec_vec_in_place_right(bm_slice, len, scr, k_left, out);
                            check_popcount(rc, k_right)?;
                        }
                    }
                }
                Ok(())
            }
        }
    }
}
