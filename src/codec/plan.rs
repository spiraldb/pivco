// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Two-phase block decoder.
//!
//! The recursive decoder interleaved parsing a block's tree payload with running its merge
//! kernels, so each node paid for a deep call frame, enum dispatch over the bitmap kinds, and
//! result plumbing between kernels. On real columns that walk cost as much as the kernels.
//!
//! This decoder splits the work in two loops over the same ping-pong buffers:
//!
//! 1. A plan loop walks the node bitmaps in wire (pre)order with an explicit stack. It reads raw
//!    bitmaps in place, decodes sparse and rANS bitmaps into a bump arena, counts ones, assigns
//!    each child its `out`/`scratch` regions, and appends one [`PlanOp`] per kernel call as it
//!    reaches the node.
//! 2. An execute loop runs the ops backwards, so each merge runs after the ops of its subtrees.
//!    Every op names its buffers by offset, so the loop is a flat `match` with no parsing.
//!
//! Sibling subtrees write disjoint parts of the two buffers, so the order between them does not
//! matter.
//!
//! The arena fits every non-raw bitmap of a block: the nodes at one internal depth split the
//! block's values between them, so their bitmaps take at most `bm_stride` bytes plus one
//! rounding byte per node.

#![expect(clippy::cast_possible_truncation)]

use crate::bitmap_rans::DenseBitmap;
use crate::bitmap_rans::NodeBitmap;
use crate::bitmap_rans::scratch_as_init;
use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::inspect::Field;
use crate::inspect::Trace;
use crate::simd::MERGE_OVERREAD;
use crate::simd::merge_cst_cst;
use crate::simd::merge_cst_vec_in_place;
use crate::simd::merge_vec_cst_in_place;
use crate::simd::merge_vec_vec_in_place_left;
use crate::simd::merge_vec_vec_in_place_right;
use crate::simd::popcount_bits;
use crate::simd::unpack_flat_codes;
use crate::tree::ChildSpec;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;
use crate::wire::BitmapMarker;

use super::DecodeWorkspace;
use super::read_left_subtree_bytes;

/// Set in [`PlanOp::src`] when the bitmap lives in the workspace arena rather than the wire.
const ARENA_BIT: u32 = 1 << 31;

/// The kernel one [`PlanOp`] runs.
#[derive(Clone, Copy, Debug)]
enum OpKind {
    /// `out[..n] = a`.
    Fill,
    /// Unpack a flat subtree of depth `a` from `wire[src..]`, with the codes of node `node`.
    Flat,
    /// Merge two leaf symbols `a` (zeros) and `b` (ones) under the bitmap.
    CstCst,
    /// Merge leaf `a` with the right child decoded at `out[k..]`, `k` being the left count.
    CstVec,
    /// Merge the left child decoded at `out[k..]` with leaf `b`, `k` being the right count.
    VecCst,
    /// Merge the left child at `out[k..]` with the right child at `other[scr..scr + k]`.
    VecVecLeft,
    /// Merge the left child at `other[scr..scr + k]` with the right child at `out[k..]`.
    VecVecRight,
}

/// One kernel call of a block plan. Offsets index the block's two ping-pong buffers: `out_buf`
/// names the one holding this node's output, and the other one holds its scratch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlanOp {
    kind: OpKind,
    out_buf: u8,
    a: u8,
    b: u8,
    node: u16,
    n: u32,
    out_off: u32,
    scr_off: u32,
    k: u32,
    src: u32,
}

/// A pending step of the plan loop.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Frame {
    /// Decode node `node` with `n` values into `buf[out_buf][out_off..]`, using
    /// `buf[1 - out_buf][scr_off..]` as scratch.
    Visit {
        node: u16,
        out_buf: u8,
        n: u32,
        out_off: u32,
        scr_off: u32,
    },
    /// The left subtree starting at `start` must have taken exactly `len` bytes.
    CheckLeft { start: u32, len: u32 },
}

impl DecodeWorkspace {
    /// Decodes one block's symbols into `root_syms[..block_len]`.
    pub(crate) fn decode_block_symbols(
        &mut self,
        tree: &PivcoTree,
        block_len: usize,
        block_tree_bytes: &[u8],
    ) -> Result<&[u8]> {
        self.decode_block_symbols_traced(tree, block_len, block_tree_bytes, &mut ())
    }

    /// [`Self::decode_block_symbols`], reporting each node and field of the payload to `trace`.
    pub(crate) fn decode_block_symbols_traced(
        &mut self,
        tree: &PivcoTree,
        block_len: usize,
        block_tree_bytes: &[u8],
        trace: &mut impl Trace,
    ) -> Result<&[u8]> {
        self.ensure_for_tree(tree, block_len, true);
        let mut root = core::mem::take(&mut self.root_syms);
        let res = self.decode_block_planned(
            tree,
            block_len,
            block_tree_bytes,
            &mut root[..block_len + MERGE_OVERREAD],
            trace,
        );
        self.root_syms = root;
        res?;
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
        self.ensure_for_tree(tree, block_len, false);
        self.decode_block_planned(tree, block_len, block_tree_bytes, out, &mut ())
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
            block_tree_bytes.len() < ARENA_BIT as usize,
            "Pivco block tree payload too large ({} bytes)",
            block_tree_bytes.len()
        );
        let cursor = self.plan_block(tree, block_len, block_tree_bytes, trace)?;
        let trailing = block_tree_bytes.len().saturating_sub(cursor);
        pivco_ensure!(
            cursor <= block_tree_bytes.len() && trailing < 4,
            "Pivco block tree_payload has unexpected trailing bytes ({trailing})"
        );
        if trailing > 0 {
            trace.field(cursor, block_tree_bytes.len(), Field::BlockPad);
        }
        self.run_plan(
            tree,
            block_tree_bytes,
            &mut out[..block_len + MERGE_OVERREAD],
        );
        Ok(())
    }

    /// Fills `plan_ops` for one block and returns the end of its tree payload.
    fn plan_block<T: Trace>(
        &mut self,
        tree: &PivcoTree,
        block_len: usize,
        wire: &[u8],
        trace: &mut T,
    ) -> Result<usize> {
        let Self {
            bm_stack: arena,
            plan_ops: ops,
            plan_stack: stack,
            ..
        } = self;
        ops.clear();
        stack.clear();
        let mut arena_used = 0usize;
        let mut cursor = 0usize;
        // The child decoded first runs next without a round trip through `stack`.
        let mut next = Some(Frame::Visit {
            node: 0,
            out_buf: 0,
            n: block_len as u32,
            out_off: 0,
            scr_off: 0,
        });

        while let Some(frame) = next.take().or_else(|| stack.pop()) {
            let (node, out_buf, n, out_off, scr_off) = match frame {
                Frame::CheckLeft { start, len } => {
                    pivco_ensure_eq!(
                        cursor - start as usize,
                        len as usize,
                        "Pivco left_subtree_bytes framing mismatch"
                    );
                    continue;
                }
                Frame::Visit {
                    node,
                    out_buf,
                    n,
                    out_off,
                    scr_off,
                } => (node, out_buf, n, out_off, scr_off),
            };
            if n == 0 {
                continue;
            }
            trace.node(node, n as usize);
            let fill = |sym: u8| PlanOp {
                kind: OpKind::Fill,
                out_buf,
                a: sym,
                b: 0,
                node,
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
                    pivco_ensure!(
                        cursor + nbytes <= wire.len(),
                        "Truncated Pivco flat subtree ({nbytes} bytes)"
                    );
                    ops.push(PlanOp {
                        kind: OpKind::Flat,
                        a: *depth,
                        src: cursor as u32,
                        ..fill(0)
                    });
                    trace.field(cursor, cursor + nbytes, Field::FlatCodes);
                    cursor += nbytes;
                    continue;
                }
                PivcoNode::Internal {
                    left_child,
                    right_child,
                    ..
                } => (*left_child, *right_child),
            };

            // Resolve the bitmap to a dense source, or to one of the uniform kinds. A merge of two
            // leaves needs no count, so its raw bitmap is not counted unless a trace wants it.
            let count = T::ROUTES
                || !matches!(
                    (left_child, right_child),
                    (ChildSpec::Leaf(_), ChildSpec::Leaf(_))
                );
            let nbytes = len.div_ceil(8);
            pivco_ensure!(cursor < wire.len(), "Truncated PIVCO node bitmap marker");
            let (src, k_right) = if wire[cursor] == BitmapMarker::Raw.to_byte() {
                let start = cursor + 1;
                pivco_ensure!(
                    start + nbytes <= wire.len(),
                    "Truncated PIVCO raw bitmap ({nbytes} bytes)"
                );
                trace.field(cursor, start, Field::BitmapMarker(BitmapMarker::Raw));
                cursor = start + nbytes;
                trace.field(start, cursor, Field::RawBitmap);
                let k_right = if count {
                    popcount_bits(&wire[start..cursor], len)
                } else {
                    0
                };
                (Some(start as u32), k_right)
            } else {
                pivco_ensure!(
                    arena.len() - arena_used >= nbytes,
                    "Pivco bitmap arena exhausted"
                );
                let slot = &mut arena[arena_used..];
                let bm = NodeBitmap::read_traced(wire, &mut cursor, len, slot, trace)?;
                // SAFETY: `slot` was just initialized by `NodeBitmap::read` for `bm`.
                match unsafe { bm.into_dense(slot, len) } {
                    DenseBitmap::AllZero => (None, 0),
                    DenseBitmap::AllOne => (None, len),
                    DenseBitmap::Bytes(bytes) => {
                        let k_right = if count { popcount_bits(bytes, len) } else { 0 };
                        // A raw marker was handled above, so a dense bitmap lives in `slot`.
                        debug_assert_eq!(bytes.as_ptr(), slot.as_ptr().cast::<u8>());
                        let at = arena_used as u32 | ARENA_BIT;
                        arena_used += nbytes;
                        (Some(at), k_right)
                    }
                }
            };

            trace.routed(k_right);
            let left_len = if matches!(left_child, ChildSpec::Node(_)) {
                let len = read_left_subtree_bytes(wire, &mut cursor)?;
                trace.field(cursor - 2, cursor, Field::LeftLen(len as u16));
                Some(len as u32)
            } else {
                None
            };
            let check_left = |len: u32| Frame::CheckLeft {
                start: cursor as u32,
                len,
            };
            let visit =
                |node: u16, out_buf: u8, n: usize, out_off: u32, scr_off: u32| Frame::Visit {
                    node,
                    out_buf,
                    n: n as u32,
                    out_off,
                    scr_off,
                };

            let Some(src) = src else {
                // A uniform bitmap passes every value to one child, in this node's buffers.
                if k_right == 0 {
                    match left_child {
                        ChildSpec::Leaf(sym) => ops.push(fill(sym)),
                        ChildSpec::Node(l_idx) => {
                            if let Some(lb) = left_len {
                                stack.push(check_left(lb));
                            }
                            next = Some(visit(l_idx, out_buf, len, out_off, scr_off));
                        }
                    }
                } else {
                    if let Some(lb) = left_len {
                        pivco_ensure_eq!(lb, 0, "AllOne Pivco node must have 0 left_subtree_bytes");
                    }
                    match right_child {
                        ChildSpec::Leaf(sym) => ops.push(fill(sym)),
                        ChildSpec::Node(r_idx) => {
                            next = Some(visit(r_idx, out_buf, len, out_off, scr_off));
                        }
                    }
                }
                continue;
            };

            let k_left = len - k_right;
            let other = 1 - out_buf;
            let merge = |kind: OpKind, a: u8, b: u8, k: usize| PlanOp {
                kind,
                a,
                b,
                k: k as u32,
                src,
                ..fill(0)
            };
            // The merge is recorded before its children and the plan runs backwards, so every
            // merge runs after both of its subtrees. The left child (first on the wire) is
            // planned next and the right one waits on the stack.
            match (left_child, right_child) {
                (ChildSpec::Leaf(l_sym), ChildSpec::Leaf(r_sym)) => {
                    ops.push(merge(OpKind::CstCst, l_sym, r_sym, 0));
                }
                (ChildSpec::Leaf(l_sym), ChildSpec::Node(r_idx)) => {
                    ops.push(merge(OpKind::CstVec, l_sym, 0, k_left));
                    next = Some(visit(
                        r_idx,
                        out_buf,
                        k_right,
                        out_off + k_left as u32,
                        scr_off,
                    ));
                }
                (ChildSpec::Node(l_idx), ChildSpec::Leaf(r_sym)) => {
                    ops.push(merge(OpKind::VecCst, 0, r_sym, k_right));
                    if let Some(lb) = left_len {
                        stack.push(check_left(lb));
                    }
                    next = Some(visit(
                        l_idx,
                        out_buf,
                        k_left,
                        out_off + k_right as u32,
                        scr_off,
                    ));
                }
                (ChildSpec::Node(l_idx), ChildSpec::Node(r_idx)) => {
                    if k_left >= k_right {
                        // The larger left child decodes in place at `out[k_right..]` with
                        // `scratch[k_right..]` as partner, and the right one into
                        // `scratch[..k_right]` with `out[..k_right]`: the two touch disjoint
                        // bytes, so they can run in either order.
                        ops.push(merge(OpKind::VecVecLeft, 0, 0, k_right));
                        stack.push(visit(r_idx, other, k_right, scr_off, out_off));
                        if let Some(lb) = left_len {
                            stack.push(check_left(lb));
                        }
                        next = Some(visit(
                            l_idx,
                            out_buf,
                            k_left,
                            out_off + k_right as u32,
                            scr_off + k_right as u32,
                        ));
                    } else {
                        // The smaller left child decodes into `scratch[..k_left]` with
                        // `out[..k_left]` as partner, and the larger right one in place at
                        // `out[k_left..]` with `scratch[k_left..]`.
                        ops.push(merge(OpKind::VecVecRight, 0, 0, k_left));
                        stack.push(visit(
                            r_idx,
                            out_buf,
                            k_right,
                            out_off + k_left as u32,
                            scr_off + k_left as u32,
                        ));
                        if let Some(lb) = left_len {
                            stack.push(check_left(lb));
                        }
                        next = Some(visit(l_idx, other, k_left, scr_off, out_off));
                    }
                }
            }
        }
        Ok(cursor)
    }

    /// Runs the kernels of the plan that [`Self::plan_block`] built for `wire`.
    /// Runs the recorded plan with `root_syms` as the block's output buffer.
    fn run_plan(&mut self, tree: &PivcoTree, wire: &[u8], root_syms: &mut [u8]) {
        let Self {
            scratch,
            bm_stack: arena,
            plan_ops: ops,
            ..
        } = self;
        // Children were recorded after their merge, so running backwards runs them first.
        for op in ops.iter().rev() {
            let (out, other) = if op.out_buf == 0 {
                (&mut *root_syms, &scratch[..])
            } else {
                (&mut scratch[..], &*root_syms)
            };
            let n = op.n as usize;
            let k = op.k as usize;
            let out = &mut out[op.out_off as usize..];
            let scr = op.scr_off as usize;
            let src = (op.src & !ARENA_BIT) as usize;
            let bm = || {
                let nbytes = n.div_ceil(8);
                if op.src & ARENA_BIT == 0 {
                    &wire[src..src + nbytes]
                } else {
                    // SAFETY: `plan_block` initialized this arena range while planning.
                    unsafe { scratch_as_init(&arena[src..], nbytes) }
                }
            };
            match op.kind {
                OpKind::Fill => out[..n].fill(op.a),
                OpKind::Flat => {
                    let PivcoNode::Flat { base_rank, .. } = &tree.nodes[usize::from(op.node)]
                    else {
                        unreachable!("flat op on a non-flat node");
                    };
                    let c2s = tree.flat_c2s(*base_rank);
                    let nbytes = (n * usize::from(op.a)).div_ceil(8);
                    unpack_flat_codes(op.a, n, &wire[src..src + nbytes], c2s, &mut out[..n]);
                }
                OpKind::CstCst => merge_cst_cst(bm(), n, op.a, op.b, &mut out[..n]),
                // SAFETY (all four): `k` is the count `plan_block` took from this same bitmap, and
                // the child regions were planned exactly as the in-place kernels require.
                OpKind::CstVec => unsafe { merge_cst_vec_in_place(bm(), n, op.a, k, out) },
                OpKind::VecCst => unsafe { merge_vec_cst_in_place(bm(), n, k, op.b, out) },
                OpKind::VecVecLeft => unsafe {
                    merge_vec_vec_in_place_left(
                        bm(),
                        n,
                        k,
                        &other[scr..scr + k + MERGE_OVERREAD],
                        out,
                    );
                },
                OpKind::VecVecRight => unsafe {
                    merge_vec_vec_in_place_right(
                        bm(),
                        n,
                        &other[scr..scr + k + MERGE_OVERREAD],
                        k,
                        out,
                    );
                },
            }
        }
    }
}
