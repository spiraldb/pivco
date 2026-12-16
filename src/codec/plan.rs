// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Single-pass block decoder (`PH` and `PHA`).
//!
//! [`DirectDec`] walks `node_headers` and `body` in pre-order recursion over two ping-pong
//! buffers (`out` and `scr`), decoding larger children in place into `out`'s tail and smaller
//! children into `scr`, materializing each `Sparse*` or `Rans` bitmap into a single reusable
//! stack L1 buffer (`<= 4,096` B) immediately before its merge, and verifying that each
//! `!both_leaves` merge consumed the exact `n_right` count recorded in `node_headers`.

use core::mem::MaybeUninit;

use crate::bitmap_rans::for_each_sparse_index;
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
use crate::simd::merge_cst_vec;
use crate::simd::merge_cst_vec_in_place;
use crate::simd::merge_vec_cst;
use crate::simd::merge_vec_cst_in_place;
use crate::simd::merge_vec_vec;
use crate::simd::merge_vec_vec_in_place_left;
use crate::simd::merge_vec_vec_in_place_right;
use crate::tree::ChildSpec;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;
use crate::vertical::unpack_flat_codes;

use super::ByteBlock;
use super::DecodeWorkspace;
use super::MAX_BM_BYTES;
use super::ROOT_SYM_OFFSET;
use super::SCRATCH_SYM_OFFSET;
use super::node_wire::EncodedBitmap;
use super::node_wire::ParsedNode;
use super::node_wire::parse_internal_node_traced;
use super::verify_zero_tail_pad;

impl DecodeWorkspace {
    /// Decodes one block's symbols into `root_syms[..block_len]`.
    pub(crate) fn decode_block_symbols(
        &mut self,
        tree: &PivcoTree,
        block_len: usize,
        block: ByteBlock<'_>,
    ) -> Result<&[u8]> {
        self.decode_block_symbols_traced(tree, block_len, block, &mut ())
    }

    /// [`Self::decode_block_symbols`], reporting each node, field and dense node bitmap of the
    /// payload to `trace`.
    pub(crate) fn decode_block_symbols_traced(
        &mut self,
        tree: &PivcoTree,
        block_len: usize,
        block: ByteBlock<'_>,
        trace: &mut impl Trace,
    ) -> Result<&[u8]> {
        pivco_ensure!(
            (1..=MAX_BYTE_BLOCK_SIZE).contains(&block_len),
            "Invalid Pivco block length {block_len}"
        );
        self.ensure_for_tree(tree, block_len, true);
        if let Some(res) = try_decode_trivial_root(
            tree,
            block_len,
            block,
            &mut self.root_syms[ROOT_SYM_OFFSET..ROOT_SYM_OFFSET + block_len],
            trace,
        ) {
            res?;
            return Ok(&self.root_syms[ROOT_SYM_OFFSET..ROOT_SYM_OFFSET + block_len]);
        }
        let (hdr, body) = (block.headers, block.body);
        let mut bm_buf = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
        let scratch = if tree.has_vec_vec {
            &mut self.scratch[SCRATCH_SYM_OFFSET..]
        } else {
            &mut []
        };
        let root_buf = &mut self.root_syms[ROOT_SYM_OFFSET..];
        DirectDec::new(tree, hdr, body, &mut bm_buf, trace)
            .decode_padded_root(block_len, root_buf, scratch)?;
        Ok(&self.root_syms[ROOT_SYM_OFFSET..ROOT_SYM_OFFSET + block_len])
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
        block: ByteBlock<'_>,
        out: &mut [u8],
    ) -> Result<()> {
        pivco_ensure!(
            out.len() >= block_len + MERGE_OVERREAD,
            "Pivco block output needs {MERGE_OVERREAD} bytes of overread slack"
        );
        pivco_ensure!(
            (1..=MAX_BYTE_BLOCK_SIZE).contains(&block_len),
            "Invalid Pivco block length {block_len}"
        );
        if let Some(res) =
            try_decode_trivial_root(tree, block_len, block, &mut out[..block_len], &mut ())
        {
            return res;
        }
        self.ensure_for_tree(tree, block_len, false);
        let (hdr, body) = (block.headers, block.body);
        let mut bm_buf = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
        let scratch = if tree.has_vec_vec {
            &mut self.scratch[SCRATCH_SYM_OFFSET..]
        } else {
            &mut []
        };
        let mut no_trace = ();
        DirectDec::new(tree, hdr, body, &mut bm_buf, &mut no_trace)
            .decode_padded_root(block_len, out, scratch)
    }

    /// Decodes a single block directly into an exact-length `out` (`out.len() == block_len`)
    /// without requiring `MERGE_OVERREAD` slack on `out` and without copying `root_syms -> out`:
    /// subtree merges execute inside `(self.root_syms, self.scratch)` (both padded with
    /// `MERGE_OVERREAD`) while the final root op writes straight into `out`.
    pub(crate) fn decode_block_symbols_exact(
        &mut self,
        tree: &PivcoTree,
        block_len: usize,
        block: ByteBlock<'_>,
        out: &mut [u8],
    ) -> Result<()> {
        debug_assert_eq!(out.len(), block_len);
        pivco_ensure!(
            (1..=MAX_BYTE_BLOCK_SIZE).contains(&block_len),
            "Invalid Pivco block length {block_len}"
        );
        if let Some(res) = try_decode_trivial_root(tree, block_len, block, out, &mut ()) {
            return res;
        }
        self.ensure_for_tree(tree, block_len, true);
        let (hdr, body) = (block.headers, block.body);
        let mut bm_buf = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
        let scratch = if tree.has_vec_vec {
            &mut self.scratch[SCRATCH_SYM_OFFSET..]
        } else {
            &mut []
        };
        let root_buf = &mut self.root_syms[ROOT_SYM_OFFSET..];
        let mut no_trace = ();
        let mut dec = DirectDec::new(tree, hdr, body, &mut bm_buf, &mut no_trace);
        dec.decode_root_exact(block_len, root_buf, scratch, out)?;
        dec.finish()
    }
}

/// Fast-path for leaf-only root trees, decoding straight into `out[..block_len]`
/// without touching `DecodeWorkspace` buffers while preserving all wire framing and zero-pad
/// checks.
#[inline]
fn try_decode_trivial_root(
    tree: &PivcoTree,
    block_len: usize,
    block: ByteBlock<'_>,
    out: &mut [u8],
    trace: &mut impl Trace,
) -> Option<Result<()>> {
    if let Err(error) = block.check_root(tree) {
        return Some(Err(error));
    }
    let wire = block.body;
    match &tree.nodes[0] {
        PivcoNode::SingleLeaf { sym } => {
            trace.node(0, block_len);
            trace_tail_pad(trace, wire, 0);
            if let Err(e) = verify_zero_tail_pad(wire, 0) {
                return Some(Err(e));
            }
            out[..block_len].fill(*sym);
            Some(Ok(()))
        }
        PivcoNode::Flat {
            depth,
            base_rank,
            vertical,
        } => {
            let nbytes = (block_len * usize::from(*depth)).div_ceil(8);
            if nbytes > wire.len() {
                return Some(Err(pivco_err!(
                    "Truncated PIVCO flat root ({nbytes} bytes > {})",
                    wire.len()
                )));
            }
            trace.node(0, block_len);
            trace.field(0, nbytes, Field::FlatCodes);
            trace_tail_pad(trace, wire, nbytes);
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
                    *vertical,
                    *depth,
                    block_len,
                    &wire[..nbytes],
                    c2s,
                    &mut out[..block_len],
                );
            }
            Some(Ok(()))
        }
        PivcoNode::Internal {
            left_child: ChildSpec::Leaf(left),
            right_child: ChildSpec::Leaf(right),
            ..
        } => Some(decode_leaf_pair_root(
            tree, block_len, block, out, *left, *right, trace,
        )),
        PivcoNode::Internal { .. } => None,
    }
}

/// A leaf pair needs only the bitmap scratch, and never needs symbol overread slack.
/// Keep its coded-bitmap stack frame out of the flat/single-symbol root paths.
#[inline(never)]
fn decode_leaf_pair_root<T: Trace>(
    tree: &PivcoTree,
    len: usize,
    block: ByteBlock<'_>,
    out: &mut [u8],
    left: u8,
    right: u8,
    trace: &mut T,
) -> Result<()> {
    trace.node(0, len);
    let (hdr, body) = (block.headers, block.body);
    let mut bm_buf = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
    let mut dec = DirectDec::new(tree, hdr, body, &mut bm_buf, trace);
    match parse_internal_node_traced(
        true,
        len,
        dec.hdr,
        &mut dec.hcur,
        dec.body,
        &mut dec.bcur,
        dec.trace,
    )? {
        ParsedNode::AllZero => out[..len].fill(left),
        ParsedNode::AllOne => out[..len].fill(right),
        ParsedNode::Coded {
            bm: EncodedBitmap::Sparse { idx_bytes, invert },
            ..
        } if !T::WANTS_BITMAP => {
            // Each index selects the minority symbol directly. Inspection
            // still takes the dense path so it sees the original bitmap.
            let (common, rare) = if invert { (right, left) } else { (left, right) };
            out[..len].fill(common);
            for_each_sparse_index(idx_bytes, len, |i| out[i] = rare)?;
        }
        ParsedNode::Coded { bm, .. } => {
            let dense = bm.materialize(len, dec.bm_buf, dec.trace)?;
            dec.trace.bitmap(0, dense);
            merge_cst_cst(dense, len, left, right, &mut out[..len]);
        }
    }
    dec.finish()
}

/// Reports `wire[used..]`, the zero tail pad of a block body, if there is one.
#[inline]
fn trace_tail_pad(trace: &mut impl Trace, wire: &[u8], used: usize) {
    if used < wire.len() {
        trace.field(used, wire.len(), Field::BlockPad);
    }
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

/// Compact state for single-pass recursive DFS block decoding. Bundling the invariant tree/wire
/// slices and cursors keeps recursive calls to 5 arguments (7 registers on aarch64 — zero stack
/// argument spills) and avoids constructing a per-block plan buffer.
struct DirectDec<'a, T: Trace> {
    tree: &'a PivcoTree,
    hdr: &'a [u8],
    hcur: usize,
    body: &'a [u8],
    bcur: usize,
    bm_buf: &'a mut [MaybeUninit<u8>; MAX_BM_BYTES],
    trace: &'a mut T,
    err: Option<crate::Error>,
}

impl<'a, T: Trace> DirectDec<'a, T> {
    #[inline]
    fn new(
        tree: &'a PivcoTree,
        hdr: &'a [u8],
        body: &'a [u8],
        bm_buf: &'a mut [MaybeUninit<u8>; MAX_BM_BYTES],
        trace: &'a mut T,
    ) -> Self {
        Self {
            tree,
            hdr,
            hcur: 0,
            body,
            bcur: 0,
            bm_buf,
            trace,
            err: None,
        }
    }

    #[cold]
    #[inline(never)]
    fn fail(&mut self, err: crate::Error) -> bool {
        self.err = Some(err);
        false
    }

    #[cold]
    #[inline(never)]
    fn take_err(&mut self) -> crate::Error {
        self.err
            .take()
            .unwrap_or_else(|| pivco_err!("PIVCO block decode failed"))
    }

    #[inline]
    fn finish(self) -> Result<()> {
        pivco_ensure_eq!(
            self.hcur,
            self.hdr.len(),
            "PIVCO block node_headers has {} trailing bytes",
            self.hdr.len().saturating_sub(self.hcur)
        );
        trace_tail_pad(self.trace, self.body, self.bcur);
        verify_zero_tail_pad(self.body, self.bcur)
    }

    #[inline]
    fn decode_padded_root(mut self, len: usize, out: &mut [u8], scratch: &mut [u8]) -> Result<()> {
        // Fused merges reuse the padded output as scratch for a child.
        // An exact-length destination cannot provide that overread space.
        #[cfg(target_arch = "x86_64")]
        if !T::WANTS_BITMAP
            && len >= 16 * 1024
            && len.is_multiple_of(64)
            && self.try_fused_root(len, out, scratch)?
        {
            return self.finish();
        }
        if !self.decode_node(0, len, out, scratch) {
            return Err(self.take_err());
        }
        self.finish()
    }

    /// Both fused levels require a raw bitmap with a right-child count.
    /// Use trial cursors until we know the whole pattern matches.
    #[cfg(target_arch = "x86_64")]
    fn probe_raw_split(
        &self,
        len: usize,
        h: &mut usize,
        b: &mut usize,
    ) -> Result<Option<(usize, &'a [u8])>> {
        match parse_internal_node_traced(false, len, self.hdr, h, self.body, b, &mut ())? {
            ParsedNode::Coded {
                n_right,
                bm: EncodedBitmap::Raw(mask),
            } if n_right > 0 && usize::from(n_right) < len => {
                Ok(Some((usize::from(n_right), mask)))
            }
            _ => Ok(None),
        }
    }

    /// Only the padded root can supply both the destination and full scratch.
    #[cfg(target_arch = "x86_64")]
    fn try_fused_root(&mut self, len: usize, out: &mut [u8], scratch: &mut [u8]) -> Result<bool> {
        let PivcoNode::Internal {
            left_child: ChildSpec::Node(left),
            right_child: ChildSpec::Node(right),
            ..
        } = self.tree.nodes[0]
        else {
            return Ok(false);
        };
        let PivcoNode::Flat {
            depth: depth @ (3 | 4),
            base_rank,
            vertical,
        } = self.tree.nodes[usize::from(left)]
        else {
            return Ok(false);
        };
        if (depth == 4 && vertical) || !crate::simd::x86::features().avx512 {
            return Ok(false);
        }
        let (mut header_pos, mut body_pos) = (0, 0);
        let Some((right_len, mask)) = self.probe_raw_split(len, &mut header_pos, &mut body_pos)?
        else {
            return Ok(false);
        };
        let packed = &self.body[body_pos..];
        // Flat4 saves the left unpack buffer, so keep it on the larger side.
        // A stacked merge saves the right intermediate even when it holds a majority.
        let max_right = if depth == 4 { len / 2 } else { 3 * len / 4 };
        if right_len > max_right {
            return Ok(false);
        }
        let bytes = ((len - right_len) * usize::from(depth)).div_ceil(8);
        if packed.len() < bytes + MERGE_OVERREAD {
            return Ok(false);
        }
        if depth == 3 {
            let PivcoNode::Internal {
                left_child: ChildSpec::Node(middle),
                right_child: ChildSpec::Node(last),
                ..
            } = self.tree.nodes[usize::from(right)]
            else {
                return Ok(false);
            };
            if !matches!(self.tree.nodes[usize::from(middle)], PivcoNode::Flat { .. }) {
                return Ok(false);
            }
            body_pos += bytes;
            let child = &self.body[body_pos..];
            let Some((last_len, _)) =
                self.probe_raw_split(right_len, &mut header_pos, &mut body_pos)?
            else {
                return Ok(false);
            };
            if self.body.len() - body_pos < 16 {
                return Ok(false);
            }
            self.hcur = header_pos;
            self.bcur = body_pos;
            // C and D are flat. Only E needs the padded suffix and the
            // output as scratch. Keep all three in the existing workspace.
            let (first_buf, rest) = scratch.split_at_mut(len - right_len);
            let (middle_buf, last_buf) = rest.split_at_mut(right_len - last_len);
            unpack_flat_codes(
                vertical,
                depth,
                len - right_len,
                &packed[..bytes],
                self.tree.flat_c2s(base_rank),
                first_buf,
            );
            if !self.decode_node(middle, right_len - last_len, middle_buf, out)
                || !self.decode_node(last, last_len, last_buf, out)
            {
                return Err(self.take_err());
            }
            crate::simd::x86_512::fused::merge_stacked(
                mask,
                child,
                first_buf,
                middle_buf,
                &last_buf[..last_len],
                &mut out[..len],
            )
            .map_err(|(actual, expected)| err_popcount_mismatch(actual, expected))?;
            return Ok(true);
        }
        self.hcur = header_pos;
        self.bcur = body_pos + bytes;
        if !self.decode_node(right, right_len, scratch, out) {
            return Err(self.take_err());
        }
        let count = crate::simd::x86_512::fused::merge_flat4(
            mask,
            packed,
            self.tree.flat_c2s(base_rank),
            &scratch[..right_len],
            &mut out[..len],
        );
        if count != right_len {
            return Err(err_popcount_mismatch(count, right_len));
        }
        Ok(true)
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
            self.trace,
        )? {
            ParsedNode::AllZero => {
                match left_child {
                    ChildSpec::Leaf(sym) => caller_out.fill(sym),
                    ChildSpec::Node(l_idx) => {
                        if !self.decode_node(l_idx, block_len, root_buf, scratch) {
                            return Err(self.take_err());
                        }
                        caller_out.copy_from_slice(&root_buf[..block_len]);
                    }
                }
                return Ok(());
            }
            ParsedNode::AllOne => {
                match right_child {
                    ChildSpec::Leaf(sym) => caller_out.fill(sym),
                    ChildSpec::Node(r_idx) => {
                        if !self.decode_node(r_idx, block_len, root_buf, scratch) {
                            return Err(self.take_err());
                        }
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
                let bm_slice = bm.materialize(block_len, self.bm_buf, self.trace)?;
                merge_cst_cst(bm_slice, block_len, l_sym, r_sym, caller_out);
            }
            (ChildSpec::Leaf(l_sym), ChildSpec::Node(r_idx)) => {
                if k_right > 0
                    && !self.decode_node(r_idx, k_right, &mut root_buf[k_left..], scratch)
                {
                    return Err(self.take_err());
                }
                let bm_slice = bm.materialize(block_len, self.bm_buf, self.trace)?;
                let vc = merge_cst_vec(bm_slice, block_len, l_sym, &root_buf[k_left..], caller_out);
                if vc != k_right {
                    caller_out.fill(0);
                    return Err(err_popcount_mismatch(vc, k_right));
                }
            }
            (ChildSpec::Node(l_idx), ChildSpec::Leaf(r_sym)) => {
                if k_left > 0 && !self.decode_node(l_idx, k_left, &mut root_buf[k_right..], scratch)
                {
                    return Err(self.take_err());
                }
                let bm_slice = bm.materialize(block_len, self.bm_buf, self.trace)?;
                let vc =
                    merge_vec_cst(bm_slice, block_len, &root_buf[k_right..], r_sym, caller_out);
                if vc != k_left {
                    caller_out.fill(0);
                    return Err(err_popcount_mismatch(vc, k_left));
                }
            }
            (ChildSpec::Node(l_idx), ChildSpec::Node(r_idx)) => {
                if k_left >= k_right {
                    if !self.decode_node(
                        l_idx,
                        k_left,
                        &mut root_buf[k_right..],
                        &mut scratch[k_right..],
                    ) {
                        return Err(self.take_err());
                    }
                    if k_right > 0 && !self.decode_node(r_idx, k_right, scratch, root_buf) {
                        return Err(self.take_err());
                    }
                    let bm_slice = bm.materialize(block_len, self.bm_buf, self.trace)?;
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
                    if k_left > 0 && !self.decode_node(l_idx, k_left, scratch, root_buf) {
                        return Err(self.take_err());
                    }
                    if !self.decode_node(
                        r_idx,
                        k_right,
                        &mut root_buf[k_left..],
                        &mut scratch[k_left..],
                    ) {
                        return Err(self.take_err());
                    }
                    let bm_slice = bm.materialize(block_len, self.bm_buf, self.trace)?;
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
    /// Returns `true` on success, or `false` after storing the error in `self.err` (avoids passing
    /// a 24-byte `Result<()>` `sret` pointer across every recursive call).
    fn decode_node(&mut self, node_idx: u16, len: usize, out: &mut [u8], scr: &mut [u8]) -> bool {
        self.trace.node(node_idx, len);
        match self.tree.nodes[usize::from(node_idx)] {
            PivcoNode::SingleLeaf { sym } => {
                out[..len].fill(sym);
                true
            }
            PivcoNode::Flat {
                depth,
                base_rank,
                vertical,
            } => {
                let nbytes = (len * usize::from(depth)).div_ceil(8);
                let Some(next_bcur) = self
                    .bcur
                    .checked_add(nbytes)
                    .filter(|&end| end <= self.body.len())
                else {
                    return self.fail(err_truncated_flat(nbytes));
                };
                self.trace.field(self.bcur, next_bcur, Field::FlatCodes);
                let c2s = self.tree.flat_c2s(base_rank);
                unpack_flat_codes(
                    vertical,
                    depth,
                    len,
                    &self.body[self.bcur..next_bcur],
                    c2s,
                    &mut out[..len],
                );
                self.bcur = next_bcur;
                true
            }
            PivcoNode::Internal {
                left_child,
                right_child,
                ..
            } => {
                let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                    && matches!(right_child, ChildSpec::Leaf(_));
                let parsed = match parse_internal_node_traced(
                    both_leaves,
                    len,
                    self.hdr,
                    &mut self.hcur,
                    self.body,
                    &mut self.bcur,
                    self.trace,
                ) {
                    Ok(p) => p,
                    Err(e) => return self.fail(e),
                };
                let (k_right, bm) = match parsed {
                    ParsedNode::AllZero => {
                        return match left_child {
                            ChildSpec::Leaf(sym) => {
                                out[..len].fill(sym);
                                true
                            }
                            ChildSpec::Node(l_idx) => self.decode_node(l_idx, len, out, scr),
                        };
                    }
                    ParsedNode::AllOne => {
                        return match right_child {
                            ChildSpec::Leaf(sym) => {
                                out[..len].fill(sym);
                                true
                            }
                            ChildSpec::Node(r_idx) => self.decode_node(r_idx, len, out, scr),
                        };
                    }
                    ParsedNode::Coded { n_right, bm, .. } => (usize::from(n_right), bm),
                };
                let k_left = len - k_right;
                match (left_child, right_child) {
                    (ChildSpec::Leaf(l_sym), ChildSpec::Leaf(r_sym)) => {
                        let bm_slice = match bm.materialize(len, self.bm_buf, self.trace) {
                            Ok(s) => s,
                            Err(e) => return self.fail(e),
                        };
                        self.trace.bitmap(node_idx, bm_slice);
                        merge_cst_cst(bm_slice, len, l_sym, r_sym, &mut out[..len]);
                    }
                    (ChildSpec::Leaf(l_sym), ChildSpec::Node(r_idx)) => {
                        if k_right > 0 && !self.decode_node(r_idx, k_right, &mut out[k_left..], scr)
                        {
                            return false;
                        }
                        let bm_slice = match bm.materialize(len, self.bm_buf, self.trace) {
                            Ok(s) => s,
                            Err(e) => return self.fail(e),
                        };
                        self.trace.bitmap(node_idx, bm_slice);
                        let vc = merge_cst_vec_in_place(bm_slice, len, l_sym, k_left, out);
                        if vc != k_right {
                            return self.fail(err_popcount_mismatch(vc, k_right));
                        }
                    }
                    (ChildSpec::Node(l_idx), ChildSpec::Leaf(r_sym)) => {
                        if k_left > 0 && !self.decode_node(l_idx, k_left, &mut out[k_right..], scr)
                        {
                            return false;
                        }
                        let bm_slice = match bm.materialize(len, self.bm_buf, self.trace) {
                            Ok(s) => s,
                            Err(e) => return self.fail(e),
                        };
                        self.trace.bitmap(node_idx, bm_slice);
                        let vc = merge_vec_cst_in_place(bm_slice, len, k_right, r_sym, out);
                        if vc != k_left {
                            return self.fail(err_popcount_mismatch(vc, k_left));
                        }
                    }
                    (ChildSpec::Node(l_idx), ChildSpec::Node(r_idx)) => {
                        if k_left >= k_right {
                            if !self.decode_node(
                                l_idx,
                                k_left,
                                &mut out[k_right..],
                                &mut scr[k_right..],
                            ) {
                                return false;
                            }
                            if k_right > 0 && !self.decode_node(r_idx, k_right, scr, out) {
                                return false;
                            }
                            let bm_slice = match bm.materialize(len, self.bm_buf, self.trace) {
                                Ok(s) => s,
                                Err(e) => return self.fail(e),
                            };
                            self.trace.bitmap(node_idx, bm_slice);
                            let rc = merge_vec_vec_in_place_left(bm_slice, len, k_right, scr, out);
                            if rc != k_right {
                                return self.fail(err_popcount_mismatch(rc, k_right));
                            }
                        } else {
                            if k_left > 0 && !self.decode_node(l_idx, k_left, scr, out) {
                                return false;
                            }
                            if !self.decode_node(
                                r_idx,
                                k_right,
                                &mut out[k_left..],
                                &mut scr[k_left..],
                            ) {
                                return false;
                            }
                            let bm_slice = match bm.materialize(len, self.bm_buf, self.trace) {
                                Ok(s) => s,
                                Err(e) => return self.fail(e),
                            };
                            self.trace.bitmap(node_idx, bm_slice);
                            let rc = merge_vec_vec_in_place_right(bm_slice, len, scr, k_left, out);
                            if rc != k_right {
                                return self.fail(err_popcount_mismatch(rc, k_right));
                            }
                        }
                    }
                }
                true
            }
        }
    }
}
