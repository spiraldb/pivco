// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Two-phase Inside-Block Split block decoder.
//!
//! Splits block decoding into two allocation-free loops over page-shifted ping-pong buffers:
//!
//! 1. [`plan_block`] walks `node_headers` in pre-order with a stack-resident `[MaybeUninit<Frame>; 32]`
//!    while advancing an arithmetic `body` cursor `bcur`. Raw bitmaps and flat-subtree codes in
//!    `body` are not even touched during planning (zero `body` cache-line loads for `Raw` and
//!    `Flat` nodes!); leaf-pair `Sparse` bitmaps point directly to their `u16` index stream in
//!    `wire`, and only non-leaf `Sparse` and `Rans` bitmaps are materialized into the bump arena.
//! 2. [`run_plan_exact`] / [`exec_plan_op`] run the ops backwards, reading each raw bitmap once,
//!    verifying its popcount against `n_right` and checking zero tail padding on the fly during
//!    the SIMD merge, and writing the root merge straight into the caller's exact-length `out`.

#![expect(clippy::cast_possible_truncation)]

use core::mem::MaybeUninit;

use crate::bitmap_rans::BM_RANS_STATE_BYTES;
use crate::bitmap_rans::BmArena;
use crate::bitmap_rans::LazyZeroBuf;
use crate::bitmap_rans::NodeBitmap;
use crate::bitmap_rans::decode_static_byte_rans_traced;
use crate::bitmap_rans::sparse_to_dense_bytes;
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
use crate::simd::merge_cst_cstcst;
use crate::simd::merge_cst_side;
use crate::simd::merge_cst_side_in_arena;
use crate::simd::merge_vec_vec;
use crate::simd::merge_vec_vec_in_arena;
use crate::simd::popcount_bits;
use crate::simd::unpack_flat_codes;
use crate::tree::ChildSpec;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;
use crate::wire::BitmapMarker;

use super::DecodeWorkspace;
use super::bitmap_arena_bytes;
use super::grow_sym_arena;
use super::page_split_shift;
use super::split_internal_block;
use super::sym_arena_bytes;
use super::verify_zero_tail_pad;

/// Set in [`PlanOp::src`] when the bitmap lives in the workspace arena rather than the wire.
const ARENA_BIT: u32 = 1 << 31;

/// Maximum `plan_block` stack frames (`<= 3 * 5 + 1 = 16` for any valid depth-11 tree).
const MAX_PLAN_STACK: usize = 64;

/// The kernel one [`PlanOp`] runs.
#[derive(Clone, Copy, Debug)]
enum OpKind {
    /// `out[..n] = a`.
    Fill,
    /// Unpack a flat subtree of depth `a` from `wire[src..]`, with the codes of node `node`.
    Flat,
    /// Merge two leaf symbols `a` (zeros) and `b` (ones) under the dense bitmap.
    CstCst,
    /// Fused 2-level 3-leaf merge `(Leaf(a), CstCst(b, c))` (`child_src` in `node | scr_off<<16`).
    CstCstCst,
    /// Fused 2-level 3-leaf merge `(CstCst(b, c), Leaf(a))` (`child_src` in `node | scr_off<<16`).
    CstCstLeaf,
    /// Fill `out[..n]` with majority symbol `a`, then scatter minority symbol `b` at `k` ascending
    /// `u16` little-endian positions in `wire[src..src + 2 * k]`.
    SparseCstCst,
    /// Fill majority symbol `a`, then scatter child symbols `b`/`c` at the sparse parent indices.
    /// `src` holds the index-list offset; `node | scr_off<<16` holds the child bitmap source.
    SparseCstCstCst,
    /// Merge leaf `a` with the right child decoded at `out[k..]`, `k` being the left count.
    CstVec,
    /// Deferred rANS bitmap merged directly with the right child.
    RansCstVec,
    /// Merge the left child decoded at `out[k..]` with leaf `b`, `k` being the right count.
    VecCst,
    /// Deferred rANS bitmap merged directly with the left child.
    RansVecCst,
    /// Merge the left child at `out[k..]` with the right child at `other[scr..scr + k]`.
    VecVecLeft,
    /// Merge the left child at `other[scr..scr + k]` with the right child at `out[k..]`.
    VecVecRight,
}

/// One kernel call of a block plan (`20` bytes). Offsets index the block's two ping-pong buffers:
/// `out_buf` names the one holding this node's output, and the other one holds its scratch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlanOp {
    src: u32,
    node: u16,
    n: u16,
    out_off: u16,
    scr_off: u16,
    k: u16,
    kind: OpKind,
    out_buf: u8,
    a: u8,
    b: u8,
    c: u8,
}

impl PlanOp {
    pub(crate) const EMPTY: Self = Self {
        src: 0,
        node: 0,
        n: 0,
        out_off: 0,
        scr_off: 0,
        k: 0,
        kind: OpKind::Fill,
        out_buf: 0,
        a: 0,
        b: 0,
        c: 0,
    };
}

const _: () = assert!(core::mem::size_of::<PlanOp>() == 20);
// Only ARM has a measured fused kernel; other targets retain separate child merges.
#[inline]
fn can_fuse_three_leaves(len: usize) -> bool {
    cfg!(all(target_arch = "aarch64", target_feature = "neon")) && len <= 32_768
}

/// A pending node visit of the plan loop (`10` bytes).
#[derive(Clone, Copy, Debug)]
struct Frame {
    node: u16,
    n: u16,
    out_off: u16,
    scr_off: u16,
    out_buf: u8,
}

impl Frame {
    const EMPTY: Self = Self {
        node: 0,
        n: 0,
        out_off: 0,
        scr_off: 0,
        out_buf: 0,
    };
}

#[inline]
fn split_sym_offs(base_addr: usize, block_len: usize, need_scratch: bool) -> (usize, usize) {
    let shift0 = page_split_shift(base_addr, block_len);
    let scr_off = if need_scratch {
        let stride0 = shift0 + block_len + MERGE_OVERREAD;
        let shift1 = page_split_shift(base_addr.wrapping_add(stride0), block_len);
        stride0 + shift1
    } else {
        0
    };
    (shift0, scr_off)
}

/// Decodes a single block directly into `out[..block_len]` using caller-provided `sym_buf` (lazily
/// zeroed only when needed), `ops_buf`, and `bm_arena`, with `wire_tail` extending
/// `block_tree_bytes` to the end of the container payload for safe 16B SIMD flat overreads.
#[expect(clippy::too_many_arguments)]
pub(crate) fn decode_block_with_slices(
    tree: &PivcoTree,
    block_len: usize,
    block_tree_bytes: &[u8],
    wire_tail: &[u8],
    out: &mut [u8],
    sym_buf: &mut LazyZeroBuf<'_>,
    ops_buf: &mut [PlanOp],
    mut bm_arena: BmArena<'_>,
) -> Result<()> {
    debug_assert_eq!(out.len(), block_len);
    debug_assert!(wire_tail.len() >= block_tree_bytes.len());
    debug_assert!(core::ptr::eq(wire_tail.as_ptr(), block_tree_bytes.as_ptr()));
    if block_len == 0 {
        return verify_zero_tail_pad(block_tree_bytes, 0);
    }
    if let Some(res) = try_decode_trivial_root(tree, block_len, block_tree_bytes, wire_tail, out) {
        return res;
    }
    pivco_ensure!(
        block_tree_bytes.len() < ARENA_BIT as usize,
        "Pivco block tree payload too large ({} bytes)",
        block_tree_bytes.len()
    );
    let (ops_len, used_scratch) =
        plan_block(tree, block_len, block_tree_bytes, &mut bm_arena, ops_buf)?;
    let ops = &ops_buf[..ops_len];
    let need_sym = !matches!(
        ops[0].kind,
        OpKind::Fill
            | OpKind::Flat
            | OpKind::CstCst
            | OpKind::CstCstCst
            | OpKind::CstCstLeaf
            | OpKind::SparseCstCst
            | OpKind::SparseCstCstCst
    ) || ops.len() > 1
        || used_scratch;
    let (sym_slice, root_off, scr_off) = if need_sym {
        let needed = sym_arena_bytes(block_len, used_scratch);
        let s = sym_buf.ensure_zeroed(needed);
        let (r, sc) = split_sym_offs(s.as_ptr() as usize, block_len, used_scratch);
        (s, r, sc)
    } else {
        (&mut [][..], 0, 0)
    };
    run_plan_exact(
        ops,
        tree,
        block_len,
        block_tree_bytes,
        wire_tail,
        bm_arena.as_init_slice(),
        sym_slice,
        root_off,
        scr_off,
        out,
    )
}

impl DecodeWorkspace {
    /// Decodes one block's symbols into `sym_arena` and returns `&[u8]` of length `block_len`.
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
        if !matches!(tree.nodes[0], PivcoNode::Internal { .. }) {
            grow_sym_arena(&mut self.sym_arena, sym_arena_bytes(block_len, false));
            let shift0 = page_split_shift(self.sym_arena.as_ptr() as usize, block_len);
            if let Some(res) = try_decode_trivial_root(
                tree,
                block_len,
                block_tree_bytes,
                block_tree_bytes,
                &mut self.sym_arena[shift0..shift0 + block_len],
            ) {
                res?;
                return Ok(&self.sym_arena[shift0..shift0 + block_len]);
            }
        }
        pivco_ensure!(
            block_tree_bytes.len() < ARENA_BIT as usize,
            "Pivco block tree payload too large ({} bytes)",
            block_tree_bytes.len()
        );
        let needed_stride = block_len.div_ceil(8);
        if self.bm_stride < needed_stride {
            self.bm_stride = needed_stride;
        }
        let bm_cap = bitmap_arena_bytes(tree, self.bm_stride);
        if self.plan_ops.len() < tree.nodes.len() {
            self.plan_ops.resize(tree.nodes.len(), PlanOp::EMPTY);
        }
        let (ops_len, used_scratch) = plan_block(
            tree,
            block_len,
            block_tree_bytes,
            &mut BmArena::lazy_vec(&mut self.bm_stack, bm_cap),
            &mut self.plan_ops,
        )?;
        let ops = &self.plan_ops[..ops_len];

        grow_sym_arena(
            &mut self.sym_arena,
            sym_arena_bytes(block_len, used_scratch),
        );
        let (root_off, scr_off) =
            split_sym_offs(self.sym_arena.as_ptr() as usize, block_len, used_scratch);
        for op in ops.iter().rev() {
            exec_plan_op(
                *op,
                tree,
                block_tree_bytes,
                block_tree_bytes,
                &self.bm_stack,
                &mut self.sym_arena,
                root_off,
                scr_off,
            )?;
        }
        Ok(&self.sym_arena[root_off..root_off + block_len])
    }

    /// [`Self::decode_block_symbols`], reporting each node, field and dense node bitmap of the
    /// payload to `trace`. Trivial roots take the traced path too, so their fields are reported.
    pub(crate) fn decode_block_symbols_traced(
        &mut self,
        tree: &PivcoTree,
        block_len: usize,
        block_tree_bytes: &[u8],
        trace: &mut impl Trace,
    ) -> Result<&[u8]> {
        trace_block_wire(tree, block_len, block_tree_bytes, trace)?;
        self.decode_block_symbols(tree, block_len, block_tree_bytes)
    }

    /// Decodes a single block directly into an exact-length `out` (`out.len() == block_len`)
    /// without requiring `MERGE_OVERREAD` slack on `out` and without copying `root_syms -> out`:
    /// subtree merges execute inside page-shifted `self.sym_arena` while the final root op writes
    /// straight into `out`.
    #[inline]
    pub(crate) fn decode_block_symbols_exact(
        &mut self,
        tree: &PivcoTree,
        block_len: usize,
        block_tree_bytes: &[u8],
        out: &mut [u8],
    ) -> Result<()> {
        self.decode_block_symbols_exact_with_tail(
            tree,
            block_len,
            block_tree_bytes,
            block_tree_bytes,
            out,
        )
    }

    /// Like [`Self::decode_block_symbols_exact`], with `wire_tail` extending `block_tree_bytes` to
    /// the end of the container payload for safe 16B SIMD flat overreads.
    pub(crate) fn decode_block_symbols_exact_with_tail(
        &mut self,
        tree: &PivcoTree,
        block_len: usize,
        block_tree_bytes: &[u8],
        wire_tail: &[u8],
        out: &mut [u8],
    ) -> Result<()> {
        debug_assert_eq!(out.len(), block_len);
        debug_assert!(wire_tail.len() >= block_tree_bytes.len());
        debug_assert!(core::ptr::eq(wire_tail.as_ptr(), block_tree_bytes.as_ptr()));
        if block_len == 0 {
            return verify_zero_tail_pad(block_tree_bytes, 0);
        }
        if let Some(res) =
            try_decode_trivial_root(tree, block_len, block_tree_bytes, wire_tail, out)
        {
            return res;
        }
        pivco_ensure!(
            block_tree_bytes.len() < ARENA_BIT as usize,
            "Pivco block tree payload too large ({} bytes)",
            block_tree_bytes.len()
        );
        let needed_stride = block_len.div_ceil(8);
        if self.bm_stride < needed_stride {
            self.bm_stride = needed_stride;
        }
        let bm_cap = bitmap_arena_bytes(tree, self.bm_stride);
        if self.plan_ops.len() < tree.nodes.len() {
            self.plan_ops.resize(tree.nodes.len(), PlanOp::EMPTY);
        }
        let (ops_len, used_scratch) = plan_block(
            tree,
            block_len,
            block_tree_bytes,
            &mut BmArena::lazy_vec(&mut self.bm_stack, bm_cap),
            &mut self.plan_ops,
        )?;
        let ops = &self.plan_ops[..ops_len];
        let need_sym = !matches!(
            ops[0].kind,
            OpKind::Fill
                | OpKind::Flat
                | OpKind::CstCst
                | OpKind::CstCstCst
                | OpKind::CstCstLeaf
                | OpKind::SparseCstCst
                | OpKind::SparseCstCstCst
        ) || ops.len() > 1
            || used_scratch;
        let (root_off, scr_off) = if need_sym {
            grow_sym_arena(
                &mut self.sym_arena,
                sym_arena_bytes(block_len, used_scratch),
            );
            split_sym_offs(self.sym_arena.as_ptr() as usize, block_len, used_scratch)
        } else {
            (0, 0)
        };
        run_plan_exact(
            ops,
            tree,
            block_len,
            block_tree_bytes,
            wire_tail,
            &self.bm_stack,
            &mut self.sym_arena,
            root_off,
            scr_off,
            out,
        )
    }
}

/// Fills `ops_buf` for one internal-root block, validating `node_headers` and `body` zero padding
/// without touching `Raw` bitmaps or `Flat` codes in `body`. Returns `(ops_len, used_scratch)`.
fn plan_block(
    tree: &PivcoTree,
    block_len: usize,
    wire: &[u8],
    bm_arena: &mut BmArena<'_>,
    ops_buf: &mut [PlanOp],
) -> Result<(usize, bool)> {
    pivco_ensure!(
        block_len <= MAX_BYTE_BLOCK_SIZE,
        "Pivco block length {block_len} exceeds maximum {MAX_BYTE_BLOCK_SIZE}"
    );
    let (hdr, body) = split_internal_block(wire)?;
    let b0 = wire.len() - body.len();

    let mut ops_len = 0usize;
    let mut stack_buf = [Frame::EMPTY; MAX_PLAN_STACK];
    let mut stack_len = 0usize;
    let mut used_scratch = false;
    let mut arena_used = 0usize;
    let mut hcur = 0usize;
    let mut bcur = 0usize;

    let mut push_op = |op: PlanOp| {
        debug_assert!(ops_len < ops_buf.len());
        ops_buf[ops_len] = op;
        ops_len += 1;
    };
    macro_rules! push_frame {
        ($frame:expr) => {{
            debug_assert!(stack_len < MAX_PLAN_STACK);
            stack_buf[stack_len] = $frame;
            stack_len += 1;
        }};
    }

    let visit = |node: u16, out_buf: u8, n: usize, out_off: u16, scr_off: u16| Frame {
        node,
        n: n as u16,
        out_off,
        scr_off,
        out_buf,
    };
    let mut next = Some(visit(0, 0, block_len, 0, 0));

    while let Some(frame) = next.take().or_else(|| {
        (stack_len > 0).then(|| {
            stack_len -= 1;
            stack_buf[stack_len]
        })
    }) {
        let Frame {
            node,
            n,
            out_off,
            scr_off,
            out_buf,
        } = frame;
        if n == 0 {
            continue;
        }
        let len = usize::from(n);
        let fill = |sym: u8| PlanOp {
            src: 0,
            node,
            n,
            out_off,
            scr_off,
            k: 0,
            kind: OpKind::Fill,
            out_buf,
            a: sym,
            b: 0,
            c: 0,
        };
        let (left_child, right_child) = match &tree.nodes[usize::from(node)] {
            PivcoNode::SingleLeaf { sym } => {
                push_op(fill(*sym));
                continue;
            }
            PivcoNode::Flat { depth, .. } => {
                let nbytes = (len * usize::from(*depth)).div_ceil(8);
                pivco_ensure!(
                    bcur + nbytes <= body.len(),
                    "Truncated Pivco flat subtree ({nbytes} bytes)"
                );
                push_op(PlanOp {
                    kind: OpKind::Flat,
                    a: *depth,
                    src: (b0 + bcur) as u32,
                    ..fill(0)
                });
                bcur += nbytes;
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
        let nbytes = len.div_ceil(8);
        pivco_ensure!(hcur < hdr.len(), "Truncated PIVCO node bitmap marker");

        // Fast path for raw bitmaps (never touches `body` during planning!).
        let (src, k_right) = if hdr[hcur] == BitmapMarker::Raw.to_byte() {
            hcur += 1;
            let start = b0 + bcur;
            pivco_ensure!(
                bcur + nbytes <= body.len(),
                "Truncated PIVCO raw bitmap ({nbytes} bytes)"
            );
            bcur += nbytes;
            if both_leaves {
                let (ChildSpec::Leaf(l_sym), ChildSpec::Leaf(r_sym)) = (left_child, right_child)
                else {
                    unreachable!()
                };
                push_op(PlanOp {
                    kind: OpKind::CstCst,
                    a: l_sym,
                    b: r_sym,
                    src: start as u32,
                    ..fill(0)
                });
                continue;
            }
            pivco_ensure!(
                hcur + 2 <= hdr.len(),
                "Truncated PIVCO node_headers n_right"
            );
            let nr = usize::from(u16::from_le_bytes([hdr[hcur], hdr[hcur + 1]]));
            hcur += 2;
            pivco_ensure!(
                nr <= len,
                "PIVCO node n_right ({nr}) exceeds node length ({len})"
            );
            (Some(start as u32), nr)
        } else {
            let marker = BitmapMarker::from_byte(hdr[hcur])?;
            match marker {
                BitmapMarker::AllZero => {
                    hcur += 1;
                    (None, 0)
                }
                BitmapMarker::AllOne => {
                    hcur += 1;
                    (None, len)
                }
                BitmapMarker::SparseOnes | BitmapMarker::SparseZeros => {
                    let (bm, _) = NodeBitmap::read(
                        hdr,
                        &mut hcur,
                        body,
                        &mut bcur,
                        len,
                        both_leaves,
                        &mut [],
                    )?;
                    let NodeBitmap::Sparse { idx_bytes, invert } = bm else {
                        unreachable!()
                    };
                    let minor = idx_bytes.len() / 2;
                    if minor == 0 {
                        (None, if invert { len } else { 0 })
                    } else if both_leaves {
                        let (ChildSpec::Leaf(l_sym), ChildSpec::Leaf(r_sym)) =
                            (left_child, right_child)
                        else {
                            unreachable!()
                        };
                        let (maj_sym, min_sym) = if invert {
                            (r_sym, l_sym)
                        } else {
                            (l_sym, r_sym)
                        };
                        let idx_off = (b0 + bcur - idx_bytes.len()) as u32;
                        push_op(PlanOp {
                            kind: OpKind::SparseCstCst,
                            a: maj_sym,
                            b: min_sym,
                            k: minor as u16,
                            src: idx_off,
                            ..fill(0)
                        });
                        continue;
                    } else {
                        let kr = if invert { len - minor } else { minor };
                        let (majority, minority) = if invert {
                            (right_child, left_child)
                        } else {
                            (left_child, right_child)
                        };
                        if can_fuse_three_leaves(len)
                            && let (ChildSpec::Leaf(maj), ChildSpec::Node(child)) =
                                (majority, minority)
                            && let PivcoNode::Internal {
                                left_child: ChildSpec::Leaf(s1),
                                right_child: ChildSpec::Leaf(s2),
                                ..
                            } = tree.nodes[usize::from(child)]
                        {
                            let op = PlanOp {
                                kind: OpKind::SparseCstCstCst,
                                a: maj,
                                b: s1,
                                c: s2,
                                k: minor as u16,
                                src: (b0 + bcur - idx_bytes.len()) as u32,
                                ..fill(0)
                            };
                            push_op(plan_sparse_three_child(
                                op,
                                hdr,
                                body,
                                b0,
                                &mut hcur,
                                &mut bcur,
                                bm_arena,
                                &mut arena_used,
                            )?);
                            continue;
                        }
                        if kr == 0 || kr == len {
                            (None, kr)
                        } else {
                            bm_arena.write_sparse(arena_used, idx_bytes, invert, len)?;
                            let at = arena_used as u32 | ARENA_BIT;
                            arena_used += nbytes;
                            (Some(at), kr)
                        }
                    }
                }
                BitmapMarker::Rans { .. } => {
                    let deferred = match (left_child, right_child) {
                        (ChildSpec::Leaf(sym), ChildSpec::Node(child)) => Some((false, sym, child)),
                        (ChildSpec::Node(child), ChildSpec::Leaf(sym)) => Some((true, sym, child)),
                        _ => None,
                    };
                    // Fusion keeps rANS state and merge state live together. It pays when
                    // the constant side dominates; dense vector sides use the separate kernels.
                    // This is only a dispatch probe. The selected parser validates the count.
                    let deferred = deferred.filter(|&(invert, _, _)| {
                        let Some(count) = hdr.get(hcur + 1..hcur + 3) else {
                            return false;
                        };
                        let nr = usize::from(u16::from_le_bytes([count[0], count[1]]));
                        let constant = if invert { nr } else { len.saturating_sub(nr) };
                        nr <= len && constant * 2 >= len
                    });
                    if crate::simd::has_rans_merge()
                        && let Some((invert, sym, child)) = deferred
                        && !matches!(
                            tree.nodes[usize::from(child)],
                            PivcoNode::Internal {
                                left_child: ChildSpec::Leaf(_),
                                right_child: ChildSpec::Leaf(_),
                                ..
                            }
                        )
                    {
                        let super::node_wire::ParsedNode::Coded {
                            n_right,
                            bm:
                                super::node_wire::EncodedBitmap::Rans {
                                    payload,
                                    flip,
                                    table,
                                },
                        } = super::node_wire::parse_internal_node_traced(
                            false,
                            len,
                            hdr,
                            &mut hcur,
                            body,
                            &mut bcur,
                            b0,
                            &mut (),
                        )?
                        else {
                            unreachable!()
                        };
                        let k = if invert {
                            usize::from(n_right)
                        } else {
                            len - usize::from(n_right)
                        };
                        push_op(PlanOp {
                            kind: if invert {
                                OpKind::RansVecCst
                            } else {
                                OpKind::RansCstVec
                            },
                            a: sym,
                            c: table | (u8::from(flip) << 4),
                            k: k as u16,
                            src: (b0 + bcur - payload.len()) as u32,
                            node: payload.len() as u16,
                            ..fill(0)
                        });
                        if len > k {
                            next =
                                Some(visit(child, out_buf, len - k, out_off + k as u16, scr_off));
                        }
                        continue;
                    }
                    let hdr_nr = bm_arena.read_bitmap(
                        arena_used,
                        hdr,
                        &mut hcur,
                        body,
                        &mut bcur,
                        len,
                        both_leaves,
                    )?;
                    let at = arena_used as u32 | ARENA_BIT;
                    arena_used += nbytes;
                    if both_leaves {
                        let (ChildSpec::Leaf(l_sym), ChildSpec::Leaf(r_sym)) =
                            (left_child, right_child)
                        else {
                            unreachable!()
                        };
                        push_op(PlanOp {
                            kind: OpKind::CstCst,
                            a: l_sym,
                            b: r_sym,
                            src: at,
                            ..fill(0)
                        });
                        continue;
                    }
                    (Some(at), hdr_nr.unwrap_or(0))
                }
                BitmapMarker::Raw => unreachable!(),
            }
        };

        let Some(src) = src else {
            // A uniform bitmap passes every value to one child, in this node's buffers.
            if k_right == 0 {
                match left_child {
                    ChildSpec::Leaf(sym) => push_op(fill(sym)),
                    ChildSpec::Node(l_idx) => {
                        next = Some(visit(l_idx, out_buf, len, out_off, scr_off));
                    }
                }
            } else {
                match right_child {
                    ChildSpec::Leaf(sym) => push_op(fill(sym)),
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
            k: k as u16,
            src,
            ..fill(0)
        };
        // The merge is recorded before its children and the plan runs backwards, so every
        // merge runs after both of its subtrees. The left child (first on the wire) is
        // planned next and the right one waits on `stack_buf`.
        match (left_child, right_child) {
            (ChildSpec::Leaf(l_sym), ChildSpec::Leaf(r_sym)) => {
                push_op(merge(OpKind::CstCst, l_sym, r_sym, 0));
            }
            (ChildSpec::Leaf(l_sym), ChildSpec::Node(r_idx)) => {
                if k_right > 0
                    && let PivcoNode::Internal {
                        left_child: ChildSpec::Leaf(s1),
                        right_child: ChildSpec::Leaf(s2),
                        ..
                    } = tree.nodes[usize::from(r_idx)]
                {
                    pivco_ensure!(hcur < hdr.len(), "Truncated PIVCO node bitmap marker");
                    if can_fuse_three_leaves(len) && hdr[hcur] == BitmapMarker::Raw.to_byte() {
                        hcur += 1;
                        let c_start = b0 + bcur;
                        let c_nbytes = k_right.div_ceil(8);
                        pivco_ensure!(
                            bcur + c_nbytes <= body.len(),
                            "Truncated PIVCO raw bitmap ({c_nbytes} bytes)"
                        );
                        bcur += c_nbytes;
                        let c_src = c_start as u32;
                        push_op(PlanOp {
                            kind: OpKind::CstCstCst,
                            a: l_sym,
                            b: s1,
                            c: s2,
                            k: k_right as u16,
                            src,
                            node: c_src as u16,
                            scr_off: (c_src >> 16) as u16,
                            ..fill(0)
                        });
                        continue;
                    }
                    match BitmapMarker::from_byte(hdr[hcur])? {
                        marker @ (BitmapMarker::AllZero | BitmapMarker::AllOne) => {
                            let r_leaf = if marker == BitmapMarker::AllZero {
                                s1
                            } else {
                                s2
                            };
                            hcur += 1;
                            push_op(PlanOp {
                                kind: OpKind::CstCst,
                                a: l_sym,
                                b: r_leaf,
                                c: u8::from(src & ARENA_BIT == 0),
                                k: k_right as u16,
                                src,
                                ..fill(0)
                            });
                            continue;
                        }
                        BitmapMarker::SparseOnes | BitmapMarker::SparseZeros
                            if can_fuse_three_leaves(len) =>
                        {
                            let (bm, _) = NodeBitmap::read(
                                hdr,
                                &mut hcur,
                                body,
                                &mut bcur,
                                k_right,
                                true,
                                &mut [],
                            )?;
                            let NodeBitmap::Sparse { idx_bytes, invert } = bm else {
                                unreachable!()
                            };
                            if idx_bytes.is_empty() {
                                let r_leaf = if invert { s2 } else { s1 };
                                push_op(PlanOp {
                                    kind: OpKind::CstCst,
                                    a: l_sym,
                                    b: r_leaf,
                                    c: u8::from(src & ARENA_BIT == 0),
                                    k: k_right as u16,
                                    src,
                                    ..fill(0)
                                });
                                continue;
                            }
                            let c_nbytes = k_right.div_ceil(8);
                            bm_arena.write_sparse(arena_used, idx_bytes, invert, k_right)?;
                            let c_src = (arena_used as u32) | ARENA_BIT;
                            arena_used += c_nbytes;
                            push_op(PlanOp {
                                kind: OpKind::CstCstCst,
                                a: l_sym,
                                b: s1,
                                c: s2,
                                k: k_right as u16,
                                src,
                                node: c_src as u16,
                                scr_off: (c_src >> 16) as u16,
                                ..fill(0)
                            });
                            continue;
                        }
                        BitmapMarker::Rans { .. } if can_fuse_three_leaves(len) => {
                            let c_nbytes = k_right.div_ceil(8);
                            let _ = bm_arena.read_bitmap(
                                arena_used, hdr, &mut hcur, body, &mut bcur, k_right, true,
                            )?;
                            let c_src = (arena_used as u32) | ARENA_BIT;
                            arena_used += c_nbytes;
                            push_op(PlanOp {
                                kind: OpKind::CstCstCst,
                                a: l_sym,
                                b: s1,
                                c: s2,
                                k: k_right as u16,
                                src,
                                node: c_src as u16,
                                scr_off: (c_src >> 16) as u16,
                                ..fill(0)
                            });
                            continue;
                        }
                        _ => {}
                    }
                }
                push_op(merge(OpKind::CstVec, l_sym, 0, k_left));
                if k_right > 0 {
                    next = Some(visit(
                        r_idx,
                        out_buf,
                        k_right,
                        out_off + k_left as u16,
                        scr_off,
                    ));
                }
            }
            (ChildSpec::Node(l_idx), ChildSpec::Leaf(r_sym)) => {
                if k_left > 0
                    && let PivcoNode::Internal {
                        left_child: ChildSpec::Leaf(s1),
                        right_child: ChildSpec::Leaf(s2),
                        ..
                    } = tree.nodes[usize::from(l_idx)]
                {
                    pivco_ensure!(hcur < hdr.len(), "Truncated PIVCO node bitmap marker");
                    if can_fuse_three_leaves(len) && hdr[hcur] == BitmapMarker::Raw.to_byte() {
                        hcur += 1;
                        let c_start = b0 + bcur;
                        let c_nbytes = k_left.div_ceil(8);
                        pivco_ensure!(
                            bcur + c_nbytes <= body.len(),
                            "Truncated PIVCO raw bitmap ({c_nbytes} bytes)"
                        );
                        bcur += c_nbytes;
                        let c_src = c_start as u32;
                        push_op(PlanOp {
                            kind: OpKind::CstCstLeaf,
                            a: r_sym,
                            b: s1,
                            c: s2,
                            k: k_left as u16,
                            src,
                            node: c_src as u16,
                            scr_off: (c_src >> 16) as u16,
                            ..fill(0)
                        });
                        continue;
                    }
                    match BitmapMarker::from_byte(hdr[hcur])? {
                        marker @ (BitmapMarker::AllZero | BitmapMarker::AllOne) => {
                            let l_leaf = if marker == BitmapMarker::AllZero {
                                s1
                            } else {
                                s2
                            };
                            hcur += 1;
                            push_op(PlanOp {
                                kind: OpKind::CstCst,
                                a: l_leaf,
                                b: r_sym,
                                c: u8::from(src & ARENA_BIT == 0),
                                k: k_right as u16,
                                src,
                                ..fill(0)
                            });
                            continue;
                        }
                        BitmapMarker::SparseOnes | BitmapMarker::SparseZeros
                            if can_fuse_three_leaves(len) =>
                        {
                            let (bm, _) = NodeBitmap::read(
                                hdr,
                                &mut hcur,
                                body,
                                &mut bcur,
                                k_left,
                                true,
                                &mut [],
                            )?;
                            let NodeBitmap::Sparse { idx_bytes, invert } = bm else {
                                unreachable!()
                            };
                            if idx_bytes.is_empty() {
                                let l_leaf = if invert { s2 } else { s1 };
                                push_op(PlanOp {
                                    kind: OpKind::CstCst,
                                    a: l_leaf,
                                    b: r_sym,
                                    c: u8::from(src & ARENA_BIT == 0),
                                    k: k_right as u16,
                                    src,
                                    ..fill(0)
                                });
                                continue;
                            }
                            let c_nbytes = k_left.div_ceil(8);
                            bm_arena.write_sparse(arena_used, idx_bytes, invert, k_left)?;
                            let c_src = (arena_used as u32) | ARENA_BIT;
                            arena_used += c_nbytes;
                            push_op(PlanOp {
                                kind: OpKind::CstCstLeaf,
                                a: r_sym,
                                b: s1,
                                c: s2,
                                k: k_left as u16,
                                src,
                                node: c_src as u16,
                                scr_off: (c_src >> 16) as u16,
                                ..fill(0)
                            });
                            continue;
                        }
                        BitmapMarker::Rans { .. } if can_fuse_three_leaves(len) => {
                            let c_nbytes = k_left.div_ceil(8);
                            let _ = bm_arena.read_bitmap(
                                arena_used, hdr, &mut hcur, body, &mut bcur, k_left, true,
                            )?;
                            let c_src = (arena_used as u32) | ARENA_BIT;
                            arena_used += c_nbytes;
                            push_op(PlanOp {
                                kind: OpKind::CstCstLeaf,
                                a: r_sym,
                                b: s1,
                                c: s2,
                                k: k_left as u16,
                                src,
                                node: c_src as u16,
                                scr_off: (c_src >> 16) as u16,
                                ..fill(0)
                            });
                            continue;
                        }
                        _ => {}
                    }
                }
                push_op(merge(OpKind::VecCst, 0, r_sym, k_right));
                if k_left > 0 {
                    next = Some(visit(
                        l_idx,
                        out_buf,
                        k_left,
                        out_off + k_right as u16,
                        scr_off,
                    ));
                }
            }
            (ChildSpec::Node(l_idx), ChildSpec::Node(r_idx)) => {
                used_scratch = true;
                if k_left >= k_right {
                    push_op(merge(OpKind::VecVecLeft, 0, 0, k_right));
                    if k_right > 0 {
                        push_frame!(visit(r_idx, other, k_right, scr_off, out_off));
                    }
                    if k_left > 0 {
                        next = Some(visit(
                            l_idx,
                            out_buf,
                            k_left,
                            out_off + k_right as u16,
                            scr_off + k_right as u16,
                        ));
                    }
                } else {
                    push_op(merge(OpKind::VecVecRight, 0, 0, k_left));
                    if k_right > 0 {
                        push_frame!(visit(
                            r_idx,
                            out_buf,
                            k_right,
                            out_off + k_left as u16,
                            scr_off + k_left as u16,
                        ));
                    }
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
    verify_zero_tail_pad(body, bcur)?;
    Ok((ops_len, used_scratch))
}

#[inline]
fn clean_bm_tail(bm: &[u8], n: usize) -> bool {
    n.is_multiple_of(8) || (bm[n >> 3] >> (n & 7)) == 0
}

#[cold]
fn bitmap_err(bm: &[u8], n: usize) -> crate::Error {
    if clean_bm_tail(bm, n) {
        pivco_err!("Corrupt PIVCO bitmap popcount mismatch")
    } else {
        pivco_err!("Non-zero PIVCO raw bitmap tail padding")
    }
}

/// Reads the two-leaf minority child without expanding its sparse parent to a bitmap.
#[expect(clippy::too_many_arguments)]
fn plan_sparse_three_child(
    mut op: PlanOp,
    hdr: &[u8],
    body: &[u8],
    body_base: usize,
    hcur: &mut usize,
    bcur: &mut usize,
    arena: &mut BmArena<'_>,
    arena_used: &mut usize,
) -> Result<PlanOp> {
    pivco_ensure!(*hcur < hdr.len(), "Truncated PIVCO node bitmap marker");
    let marker = BitmapMarker::from_byte(hdr[*hcur])?;
    let len = usize::from(op.k);
    let nbytes = len.div_ceil(8);
    let child_src = match marker {
        BitmapMarker::Raw => {
            *hcur += 1;
            pivco_ensure!(
                *bcur + nbytes <= body.len(),
                "Truncated PIVCO raw bitmap ({nbytes} bytes)"
            );
            let at = (body_base + *bcur) as u32;
            *bcur += nbytes;
            at
        }
        BitmapMarker::AllZero | BitmapMarker::AllOne => {
            *hcur += 1;
            op.kind = OpKind::SparseCstCst;
            op.b = if marker == BitmapMarker::AllOne {
                op.c
            } else {
                op.b
            };
            op.c = 0;
            return Ok(op);
        }
        BitmapMarker::SparseOnes | BitmapMarker::SparseZeros => {
            let (bm, _) = NodeBitmap::read(hdr, hcur, body, bcur, len, true, &mut [])?;
            let NodeBitmap::Sparse { idx_bytes, invert } = bm else {
                unreachable!()
            };
            if idx_bytes.is_empty() {
                op.kind = OpKind::SparseCstCst;
                op.b = if invert { op.c } else { op.b };
                op.c = 0;
                return Ok(op);
            }
            arena.write_sparse(*arena_used, idx_bytes, invert, len)?;
            let at = *arena_used as u32 | ARENA_BIT;
            *arena_used += nbytes;
            at
        }
        BitmapMarker::Rans { .. } => {
            let _ = arena.read_bitmap(*arena_used, hdr, hcur, body, bcur, len, true)?;
            let at = *arena_used as u32 | ARENA_BIT;
            *arena_used += nbytes;
            at
        }
    };
    op.node = child_src as u16;
    op.scr_off = (child_src >> 16) as u16;
    Ok(op)
}

#[inline(never)]
fn exec_sparse_cst_cst(out: &mut [u8], n: usize, maj_sym: u8, min_sym: u8, idx_bytes: &[u8]) {
    let out = &mut out[..n];
    out.fill(maj_sym);
    for &[lo, hi] in idx_bytes.as_chunks::<2>().0 {
        let pos = usize::from(u16::from_le_bytes([lo, hi]));
        out[pos] = min_sym;
    }
}

#[inline(never)]
fn exec_sparse_three(out: &mut [u8], op: PlanOp, indices: &[u8], child: &[u8]) -> Result<()> {
    let k = usize::from(op.k);
    if !clean_bm_tail(child, k) {
        return Err(bitmap_err(child, k));
    }
    out.fill(op.a);
    for (i, &[lo, hi]) in indices.as_chunks::<2>().0.iter().enumerate() {
        let pos = usize::from(u16::from_le_bytes([lo, hi]));
        out[pos] = if child[i >> 3] & (1 << (i & 7)) == 0 {
            op.b
        } else {
            op.c
        };
    }
    Ok(())
}

#[expect(clippy::inline_always)]
#[inline(always)]
fn slice_bm<'a>(raw_src: u32, nbytes: usize, wire: &'a [u8], arena: &'a [u8]) -> &'a [u8] {
    let src = (raw_src & !ARENA_BIT) as usize;
    if raw_src & ARENA_BIT == 0 {
        &wire[src..src + nbytes]
    } else {
        &arena[src..src + nbytes]
    }
}

#[expect(clippy::inline_always)]
#[inline(always)]
fn slice_child_bm<'a>(op: PlanOp, wire_tail: &'a [u8], arena: &'a [u8]) -> &'a [u8] {
    let raw_c = u32::from(op.node) | (u32::from(op.scr_off) << 16);
    let c_src = (raw_c & !ARENA_BIT) as usize;
    if raw_c & ARENA_BIT == 0 {
        &wire_tail[c_src..]
    } else {
        let c_nbytes = usize::from(op.k).div_ceil(8);
        &arena[c_src..c_src + c_nbytes]
    }
}

/// Runs `ops[1..]` in `sym_arena` and writes `ops[0]` directly into `caller_out`
/// (`block_len` bytes, zero trailing overread required on `caller_out`).
#[expect(clippy::too_many_arguments)]
#[inline]
fn run_plan_exact(
    ops: &[PlanOp],
    tree: &PivcoTree,
    block_len: usize,
    wire: &[u8],
    wire_tail: &[u8],
    arena: &[u8],
    sym_arena: &mut [u8],
    root_off: usize,
    scr_off: usize,
    caller_out: &mut [u8],
) -> Result<()> {
    for op in ops[1..].iter().rev() {
        exec_plan_op(
            *op, tree, wire, wire_tail, arena, sym_arena, root_off, scr_off,
        )?;
    }

    let op = ops[0];
    debug_assert_eq!(op.out_buf, 0);
    debug_assert_eq!(op.out_off, 0);
    debug_assert_eq!(usize::from(op.n), block_len);
    let k = usize::from(op.k);
    let scr = usize::from(op.scr_off);
    let src = (op.src & !ARENA_BIT) as usize;
    let get_bm = || slice_bm(op.src, block_len.div_ceil(8), wire, arena);
    match op.kind {
        OpKind::Fill => {
            caller_out[..block_len].fill(op.a);
            Ok(())
        }
        OpKind::Flat => {
            let PivcoNode::Flat { base_rank, .. } = tree.nodes[usize::from(op.node)] else {
                unreachable!("flat op on a non-flat node");
            };
            let c2s = tree.flat_c2s(base_rank);
            unpack_flat_codes(op.a, block_len, &wire_tail[src..], c2s, caller_out);
            Ok(())
        }
        OpKind::CstCst => {
            let bm = get_bm();
            merge_cst_cst(bm, block_len, op.a, op.b, caller_out);
            if !clean_bm_tail(bm, block_len) || (op.c != 0 && popcount_bits(bm, block_len) != k) {
                return Err(bitmap_err(bm, block_len));
            }
            Ok(())
        }
        OpKind::CstCstCst => {
            let bm = get_bm();
            let bm_c = slice_child_bm(op, wire_tail, arena);
            let c_bit =
                merge_cst_cstcst::<false>(bm, bm_c, block_len, op.a, op.b, op.c, caller_out);
            if c_bit != k || !clean_bm_tail(bm, block_len) {
                return Err(bitmap_err(bm, block_len));
            }
            if !clean_bm_tail(bm_c, k) {
                return Err(bitmap_err(bm_c, k));
            }
            Ok(())
        }
        OpKind::CstCstLeaf => {
            let bm = get_bm();
            let bm_c = slice_child_bm(op, wire_tail, arena);
            let c_bit = merge_cst_cstcst::<true>(bm, bm_c, block_len, op.a, op.b, op.c, caller_out);
            if c_bit != k || !clean_bm_tail(bm, block_len) {
                return Err(bitmap_err(bm, block_len));
            }
            if !clean_bm_tail(bm_c, k) {
                return Err(bitmap_err(bm_c, k));
            }
            Ok(())
        }
        OpKind::SparseCstCst => {
            exec_sparse_cst_cst(caller_out, block_len, op.a, op.b, &wire[src..src + 2 * k]);
            Ok(())
        }
        OpKind::SparseCstCstCst => exec_sparse_three(
            caller_out,
            op,
            &wire[src..src + 2 * k],
            slice_child_bm(op, wire_tail, arena),
        ),
        OpKind::RansCstVec | OpKind::RansVecCst => {
            let merge = crate::bitmap_rans::RansMerge {
                payload: &wire[src..src + usize::from(op.node)],
                len: block_len,
                flip: op.c & 16 != 0,
                table: usize::from(op.c & 15),
                constant: op.a,
            };
            let values = &sym_arena[root_off + k..];
            let consumed = if matches!(op.kind, OpKind::RansVecCst) {
                merge.write_output::<true>(values, caller_out)?
            } else {
                merge.write_output::<false>(values, caller_out)?
            };
            pivco_ensure_eq!(consumed, block_len - k, "PIVCO rANS vector count mismatch");
            Ok(())
        }
        OpKind::CstVec => {
            let bm = get_bm();
            let rc = merge_cst_side::<false>(
                bm,
                block_len,
                op.a,
                &sym_arena[root_off + k..],
                block_len - k,
                caller_out,
            );
            if rc != block_len - k || !clean_bm_tail(bm, block_len) {
                return Err(bitmap_err(bm, block_len));
            }
            Ok(())
        }
        OpKind::VecCst => {
            let bm = get_bm();
            let lc = merge_cst_side::<true>(
                bm,
                block_len,
                op.b,
                &sym_arena[root_off + k..],
                block_len - k,
                caller_out,
            );
            if lc != block_len - k || !clean_bm_tail(bm, block_len) {
                return Err(bitmap_err(bm, block_len));
            }
            Ok(())
        }
        OpKind::VecVecLeft => {
            let bm = get_bm();
            let rc = merge_vec_vec(
                bm,
                block_len,
                &sym_arena[root_off + k..],
                &sym_arena[scr_off + scr..],
                caller_out,
            );
            if rc != k || !clean_bm_tail(bm, block_len) {
                return Err(bitmap_err(bm, block_len));
            }
            Ok(())
        }
        OpKind::VecVecRight => {
            let bm = get_bm();
            let rc = merge_vec_vec(
                bm,
                block_len,
                &sym_arena[scr_off + scr..],
                &sym_arena[root_off + k..],
                caller_out,
            );
            if rc != block_len - k || !clean_bm_tail(bm, block_len) {
                return Err(bitmap_err(bm, block_len));
            }
            Ok(())
        }
    }
}

/// Fast-path for `SingleLeaf` and `Flat` root trees, decoding straight into `out[..block_len]`
/// without touching `DecodeWorkspace` buffers.
#[inline]
fn try_decode_trivial_root(
    tree: &PivcoTree,
    block_len: usize,
    wire: &[u8],
    wire_tail: &[u8],
    out: &mut [u8],
) -> Option<Result<()>> {
    match &tree.nodes[0] {
        PivcoNode::SingleLeaf { sym } => {
            if wire.len() >= ARENA_BIT as usize {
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
            if wire.len() >= ARENA_BIT as usize {
                return Some(Err(pivco_err!(
                    "Pivco block tree payload too large ({} bytes)",
                    wire.len()
                )));
            }
            let nbytes = (block_len * usize::from(*depth)).div_ceil(8);
            if nbytes > wire.len() {
                return Some(Err(pivco_err!(
                    "Truncated Pivco flat subtree ({nbytes} bytes)"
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
                unpack_flat_codes(*depth, block_len, wire_tail, c2s, out);
            }
            Some(Ok(()))
        }
        PivcoNode::Internal { .. } => None,
    }
}

#[expect(clippy::inline_always, clippy::too_many_arguments)]
#[inline(always)]
fn exec_plan_op(
    op: PlanOp,
    tree: &PivcoTree,
    wire: &[u8],
    wire_tail: &[u8],
    arena: &[u8],
    sym_arena: &mut [u8],
    root_off: usize,
    scr_off: usize,
) -> Result<()> {
    let (dst_base, other_base) = if op.out_buf == 0 {
        (root_off, scr_off)
    } else {
        (scr_off, root_off)
    };
    let n = usize::from(op.n);
    let k = usize::from(op.k);
    let dst_off = dst_base + usize::from(op.out_off);
    let scr = usize::from(op.scr_off);
    let src = (op.src & !ARENA_BIT) as usize;
    let get_bm = || slice_bm(op.src, n.div_ceil(8), wire, arena);
    match op.kind {
        OpKind::Fill => {
            sym_arena[dst_off..dst_off + n].fill(op.a);
            Ok(())
        }
        OpKind::Flat => {
            let PivcoNode::Flat { base_rank, .. } = tree.nodes[usize::from(op.node)] else {
                unreachable!("flat op on a non-flat node");
            };
            let c2s = tree.flat_c2s(base_rank);
            unpack_flat_codes(
                op.a,
                n,
                &wire_tail[src..],
                c2s,
                &mut sym_arena[dst_off..dst_off + n],
            );
            Ok(())
        }
        OpKind::CstCst => {
            let bm = get_bm();
            merge_cst_cst(bm, n, op.a, op.b, &mut sym_arena[dst_off..dst_off + n]);
            if !clean_bm_tail(bm, n) || (op.c != 0 && popcount_bits(bm, n) != k) {
                return Err(bitmap_err(bm, n));
            }
            Ok(())
        }
        OpKind::CstCstCst => {
            let bm = get_bm();
            let bm_c = slice_child_bm(op, wire_tail, arena);
            let c_bit = merge_cst_cstcst::<false>(
                bm,
                bm_c,
                n,
                op.a,
                op.b,
                op.c,
                &mut sym_arena[dst_off..dst_off + n],
            );
            if c_bit != k || !clean_bm_tail(bm, n) {
                return Err(bitmap_err(bm, n));
            }
            if !clean_bm_tail(bm_c, k) {
                return Err(bitmap_err(bm_c, k));
            }
            Ok(())
        }
        OpKind::CstCstLeaf => {
            let bm = get_bm();
            let bm_c = slice_child_bm(op, wire_tail, arena);
            let c_bit = merge_cst_cstcst::<true>(
                bm,
                bm_c,
                n,
                op.a,
                op.b,
                op.c,
                &mut sym_arena[dst_off..dst_off + n],
            );
            if c_bit != k || !clean_bm_tail(bm, n) {
                return Err(bitmap_err(bm, n));
            }
            if !clean_bm_tail(bm_c, k) {
                return Err(bitmap_err(bm_c, k));
            }
            Ok(())
        }
        OpKind::SparseCstCst => {
            exec_sparse_cst_cst(
                &mut sym_arena[dst_off..dst_off + n],
                n,
                op.a,
                op.b,
                &wire[src..src + 2 * k],
            );
            Ok(())
        }
        OpKind::SparseCstCstCst => exec_sparse_three(
            &mut sym_arena[dst_off..dst_off + n],
            op,
            &wire[src..src + 2 * k],
            slice_child_bm(op, wire_tail, arena),
        ),
        OpKind::RansCstVec | OpKind::RansVecCst => {
            let merge = crate::bitmap_rans::RansMerge {
                payload: &wire[src..src + usize::from(op.node)],
                len: n,
                flip: op.c & 16 != 0,
                table: usize::from(op.c & 15),
                constant: op.a,
            };
            let consumed = if matches!(op.kind, OpKind::RansVecCst) {
                merge.in_arena::<true>(dst_off, dst_off + k, sym_arena)?
            } else {
                merge.in_arena::<false>(dst_off, dst_off + k, sym_arena)?
            };
            pivco_ensure_eq!(consumed, n - k, "PIVCO rANS vector count mismatch");
            Ok(())
        }
        OpKind::CstVec => {
            let bm = get_bm();
            let rc = merge_cst_side_in_arena::<false>(
                bm,
                n,
                op.a,
                dst_off,
                dst_off + k,
                n - k,
                sym_arena,
            );
            if rc != n - k || !clean_bm_tail(bm, n) {
                return Err(bitmap_err(bm, n));
            }
            Ok(())
        }
        OpKind::VecCst => {
            let bm = get_bm();
            let lc = merge_cst_side_in_arena::<true>(
                bm,
                n,
                op.b,
                dst_off,
                dst_off + k,
                n - k,
                sym_arena,
            );
            if lc != n - k || !clean_bm_tail(bm, n) {
                return Err(bitmap_err(bm, n));
            }
            Ok(())
        }
        OpKind::VecVecLeft => {
            let bm = get_bm();
            let rc =
                merge_vec_vec_in_arena(bm, n, dst_off, dst_off + k, other_base + scr, sym_arena);
            if rc != k || !clean_bm_tail(bm, n) {
                return Err(bitmap_err(bm, n));
            }
            Ok(())
        }
        OpKind::VecVecRight => {
            let bm = get_bm();
            let rc =
                merge_vec_vec_in_arena(bm, n, dst_off, other_base + scr, dst_off + k, sym_arena);
            if rc != n - k || !clean_bm_tail(bm, n) {
                return Err(bitmap_err(bm, n));
            }
            Ok(())
        }
    }
}

/// Reports `wire[used..]`, the zero tail pad of a block or its body at `base`, if there is one.
fn trace_tail_pad(trace: &mut impl Trace, wire: &[u8], base: usize, used: usize) {
    if used < wire.len() {
        trace.field(base + used, base + wire.len(), Field::BlockPad);
    }
}

/// Walks one encoded block payload in wire order, reporting every field and dense node bitmap to
/// `trace`. Kept separate from [`plan_block`] so the hot decode path pays zero tracing overhead.
#[expect(clippy::too_many_lines)]
fn trace_block_wire(
    tree: &PivcoTree,
    block_len: usize,
    wire: &[u8],
    trace: &mut impl Trace,
) -> Result<()> {
    if block_len == 0 {
        trace_tail_pad(trace, wire, 0, 0);
        verify_zero_tail_pad(wire, 0)?;
        return Ok(());
    }
    match &tree.nodes[0] {
        PivcoNode::SingleLeaf { .. } => {
            trace.node(0, block_len);
            trace_tail_pad(trace, wire, 0, 0);
            verify_zero_tail_pad(wire, 0)?;
            return Ok(());
        }
        PivcoNode::Flat { depth, .. } => {
            let nbytes = (block_len * usize::from(*depth)).div_ceil(8);
            pivco_ensure!(
                nbytes <= wire.len(),
                "Truncated Pivco flat subtree ({nbytes} bytes)"
            );
            trace.node(0, block_len);
            trace.field(0, nbytes, Field::FlatCodes);
            trace_tail_pad(trace, wire, 0, nbytes);
            verify_zero_tail_pad(wire, nbytes)?;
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

    let mut stack = alloc::vec![(0u16, block_len)];
    let mut hcur = 0usize;
    let mut bcur = 0usize;
    let mut sparse_dense = alloc::vec![0u8; block_len.div_ceil(8)];
    let mut rans_dense = alloc::vec![MaybeUninit::<u8>::uninit(); block_len.div_ceil(8)];

    while let Some((node, len)) = stack.pop() {
        if len == 0 {
            continue;
        }
        trace.node(node, len);
        let (left_child, right_child) = match &tree.nodes[usize::from(node)] {
            PivcoNode::SingleLeaf { .. } => continue,
            PivcoNode::Flat { depth, .. } => {
                let nbytes = (len * usize::from(*depth)).div_ceil(8);
                pivco_ensure!(
                    bcur + nbytes <= body.len(),
                    "Truncated Pivco flat subtree ({nbytes} bytes)"
                );
                trace.field(b0 + bcur, b0 + bcur + nbytes, Field::FlatCodes);
                bcur += nbytes;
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
        let nbytes = len.div_ceil(8);
        pivco_ensure!(hcur < hdr.len(), "Truncated PIVCO node bitmap marker");
        let marker = BitmapMarker::from_byte(hdr[hcur])?;
        trace.field(2 + hcur, 3 + hcur, Field::BitmapMarker(marker));
        hcur += 1;

        match marker {
            BitmapMarker::AllZero => {
                trace.routed(0);
                if let ChildSpec::Node(l_idx) = left_child {
                    stack.push((l_idx, len));
                }
            }
            BitmapMarker::AllOne => {
                trace.routed(len);
                if let ChildSpec::Node(r_idx) = right_child {
                    stack.push((r_idx, len));
                }
            }
            non_const => {
                let kr = if both_leaves {
                    0usize
                } else {
                    pivco_ensure!(
                        hcur + 2 <= hdr.len(),
                        "Truncated PIVCO node_headers n_right"
                    );
                    let kr = u16::from_le_bytes([hdr[hcur], hdr[hcur + 1]]);
                    trace.field(2 + hcur, 4 + hcur, Field::NRight(kr));
                    hcur += 2;
                    let kr = usize::from(kr);
                    pivco_ensure!(
                        kr <= len,
                        "PIVCO node n_right ({kr}) exceeds node length ({len})"
                    );
                    trace.routed(kr);
                    kr
                };
                match non_const {
                    BitmapMarker::Raw => {
                        pivco_ensure!(
                            bcur + nbytes <= body.len(),
                            "Truncated PIVCO raw bitmap ({nbytes} bytes)"
                        );
                        trace.field(b0 + bcur, b0 + bcur + nbytes, Field::RawBitmap);
                        trace.bitmap(node, &body[bcur..bcur + nbytes]);
                        bcur += nbytes;
                    }
                    sparse @ (BitmapMarker::SparseOnes | BitmapMarker::SparseZeros) => {
                        let invert = sparse == BitmapMarker::SparseZeros;
                        let count = if both_leaves {
                            pivco_ensure!(hcur + 2 <= hdr.len(), "Truncated PIVCO sparse count");
                            let c = u16::from_le_bytes([hdr[hcur], hdr[hcur + 1]]);
                            trace.field(2 + hcur, 4 + hcur, Field::SparseCount(c));
                            hcur += 2;
                            usize::from(c)
                        } else if invert {
                            len - kr
                        } else {
                            kr
                        };
                        let pad = bcur & 1;
                        if pad != 0 {
                            pivco_ensure!(bcur < body.len(), "Truncated PIVCO sparse pad");
                            trace.field(b0 + bcur, b0 + bcur + 1, Field::SparsePad);
                            bcur += 1;
                        }
                        let byte_len = count * 2;
                        pivco_ensure!(
                            bcur + byte_len <= body.len(),
                            "Truncated PIVCO sparse positions"
                        );
                        let idx_bytes = &body[bcur..bcur + byte_len];
                        let mut prev_pos: Option<usize> = None;
                        for &[lo, hi] in idx_bytes.as_chunks::<2>().0 {
                            let p = usize::from(u16::from_le_bytes([lo, hi]));
                            pivco_ensure!(
                                p < len && prev_pos.is_none_or(|pr| p > pr),
                                "Invalid PIVCO sparse bitmap position {p} for length {len}"
                            );
                            prev_pos = Some(p);
                        }
                        if byte_len > 0 {
                            trace.field(b0 + bcur, b0 + bcur + byte_len, Field::SparsePositions);
                        }
                        sparse_to_dense_bytes(idx_bytes, invert, len, &mut sparse_dense[..nbytes]);
                        trace.bitmap(node, &sparse_dense[..nbytes]);
                        bcur += byte_len;
                    }
                    BitmapMarker::Rans { flip, table } => {
                        pivco_ensure!(hcur + 2 <= hdr.len(), "Truncated PIVCO byte-rANS coded_len");
                        let c_len = u16::from_le_bytes([hdr[hcur], hdr[hcur + 1]]);
                        trace.field(2 + hcur, 4 + hcur, Field::RansCodedLen(c_len));
                        hcur += 2;
                        let c_len = usize::from(c_len);
                        pivco_ensure!(
                            c_len >= BM_RANS_STATE_BYTES
                                && (c_len - BM_RANS_STATE_BYTES).is_multiple_of(2),
                            "Invalid PIVCO byte-rANS payload length {c_len}"
                        );
                        let pad = (4 - (bcur & 3)) & 3;
                        if pad > 0 {
                            pivco_ensure!(
                                bcur + pad <= body.len(),
                                "Truncated PIVCO byte-rANS pad"
                            );
                            trace.field(b0 + bcur, b0 + bcur + pad, Field::RansPad);
                            bcur += pad;
                        }
                        pivco_ensure!(bcur + c_len <= body.len(), "Truncated PIVCO byte-rANS body");
                        trace.field(
                            b0 + bcur,
                            b0 + bcur + BM_RANS_STATE_BYTES,
                            Field::RansStates,
                        );
                        if c_len > BM_RANS_STATE_BYTES {
                            trace.field(
                                b0 + bcur + BM_RANS_STATE_BYTES,
                                b0 + bcur + c_len,
                                Field::RansWords,
                            );
                        }
                        let dense = decode_static_byte_rans_traced(
                            &body[bcur..bcur + c_len],
                            len,
                            flip,
                            usize::from(table),
                            &mut rans_dense[..nbytes],
                            trace,
                        )?;
                        trace.bitmap(node, dense);
                        bcur += c_len;
                    }
                    BitmapMarker::AllZero | BitmapMarker::AllOne => {
                        unreachable!()
                    }
                }
                if !both_leaves {
                    let kl = len - kr;
                    if kr > 0
                        && let ChildSpec::Node(r_idx) = right_child
                    {
                        stack.push((r_idx, kr));
                    }
                    if kl > 0
                        && let ChildSpec::Node(l_idx) = left_child
                    {
                        stack.push((l_idx, kl));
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
