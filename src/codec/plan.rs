// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Single-pass block decoder (`PH` and `PHA`).
//!
//! [`DirectDec`] reads `node_headers` and `body` in pre-order. Its [`DecodeFold`]
//! combines child results on the way back up. [`Cpu`] uses two ping-pong
//! buffers (`out` and `scr`), decoding larger children in place into `out`'s tail and smaller
//! children into `scr`. Sparse leaf pairs can scatter directly. Other coded bitmaps
//! share one scratch buffer (`<= 4,096` B). Each merge with a vector child checks the
//! right-child count recorded in `node_headers`.

use core::mem::MaybeUninit;

use crate::bitmap_rans::for_each_sparse_index;
use crate::bytes::BYTE_BLOCK_SIZE;
use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::error::pivco_err;
use crate::inspect::Field;
use crate::inspect::Trace;
use crate::simd::Level;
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
use super::SCRATCH_SYM_OFFSET;
use super::aligned_symbols;
use super::node_wire::EncodedBitmap;
use super::node_wire::ParsedNode;
use super::node_wire::parse_internal_node_traced;
use super::scratch_capacity;
use super::verify_zero_tail_pad;

impl DecodeWorkspace {
    /// Decodes one block into the workspace and borrows its symbols.
    pub(crate) fn decode_block_symbols(
        &mut self,
        lvl: Level,
        tree: &PivcoTree,
        block_len: usize,
        block: ByteBlock<'_>,
    ) -> Result<&[u8]> {
        self.decode_block_symbols_traced(lvl, tree, block_len, block, &mut ())
    }

    /// [`Self::decode_block_symbols`], reporting each node, field and dense node bitmap of the
    /// payload to `trace`.
    pub(crate) fn decode_block_symbols_traced(
        &mut self,
        lvl: Level,
        tree: &PivcoTree,
        block_len: usize,
        block: ByteBlock<'_>,
        trace: &mut impl Trace,
    ) -> Result<&[u8]> {
        pivco_ensure!(
            (1..=BYTE_BLOCK_SIZE).contains(&block_len),
            "Invalid Pivco block length {block_len}"
        );
        let (root_buf, scratch, flat) = self.symbols(block_len, tree.has_vec_vec);
        if block.headers.first() == Some(&crate::unstable::BLOCK_TAG) {
            decode_experimental(
                lvl,
                tree,
                block_len,
                block,
                root_buf,
                (scratch, flat),
                trace,
            )?;
            return Ok(&root_buf[..block_len]);
        }
        if let Some(res) = try_decode_trivial_root(
            lvl,
            tree,
            block_len,
            block,
            &mut root_buf[..block_len],
            trace,
        ) {
            res?;
            return Ok(&root_buf[..block_len]);
        }
        let (hdr, body) = (block.headers, block.body);
        let mut bm_buf = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
        DirectDec::new(lvl, tree, hdr, body, &mut bm_buf, trace)
            .decode_root(block_len, root_buf, scratch)?;
        Ok(&root_buf[..block_len])
    }

    /// Place the final merge at the caller's output address. When the
    /// destination ends at the block boundary, keep the children in
    /// workspace storage for kernels that need padded vector loads.
    pub(crate) fn decode_block_symbols_into(
        &mut self,
        lvl: Level,
        tree: &PivcoTree,
        block_len: usize,
        block: ByteBlock<'_>,
        out: &mut [u8],
    ) -> Result<()> {
        pivco_ensure!(out.len() >= block_len, "Pivco block output too short");
        pivco_ensure!(
            (1..=BYTE_BLOCK_SIZE).contains(&block_len),
            "Invalid Pivco block length {block_len}"
        );
        let experimental = block.headers.first() == Some(&crate::unstable::BLOCK_TAG);
        if !experimental
            && let Some(res) =
                try_decode_trivial_root(lvl, tree, block_len, block, &mut out[..block_len], &mut ())
        {
            return res;
        }
        let tight = out.len() - block_len < MERGE_OVERREAD
            && crate::simd::merges_need_overread(lvl, tree.has_vec_vec);
        if experimental && tight {
            // The general walk may merge in place with padded vector loads.
            let decoded = self.decode_block_symbols(lvl, tree, block_len, block)?;
            out[..block_len].copy_from_slice(decoded);
            return Ok(());
        }
        let (scratch, flat) = if !tight && tree.has_vec_vec {
            let (buf, flat) = self.buffers(scratch_capacity(block_len));
            (aligned_symbols(buf, SCRATCH_SYM_OFFSET), flat)
        } else {
            (&mut [][..], &mut self.flat)
        };
        if experimental {
            return decode_experimental(lvl, tree, block_len, block, out, (scratch, flat), &mut ());
        }
        let (hdr, body) = (block.headers, block.body);
        let mut bm_buf = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
        let mut no_trace = ();
        let mut dec = DirectDec::new(lvl, tree, hdr, body, &mut bm_buf, &mut no_trace);
        if tight {
            let (root_buf, scratch, _) = self.symbols(block_len, tree.has_vec_vec);
            dec.decode_root_exact(block_len, root_buf, scratch, &mut out[..block_len])?;
            dec.finish()
        } else {
            dec.decode_root(block_len, out, scratch)
        }
    }
}

/// Tagged blocks can put a record on any node, even a flat or two-leaf
/// root. Walk them without probing the stable fused shapes. Keep the prefix
/// in the header slice so all trace offsets stay relative to the block.
fn decode_experimental(
    lvl: Level,
    tree: &PivcoTree,
    len: usize,
    block: ByteBlock<'_>,
    out: &mut [u8],
    (scratch, flat): (&mut [u8], &mut crate::unstable::FlatScratch),
    trace: &mut impl Trace,
) -> Result<()> {
    trace.header_field(0, 1, Field::ExperimentalBlock);
    pivco_ensure!(
        block.body.len().is_multiple_of(4),
        "Pivco block body must be 4-byte aligned"
    );
    let mut bitmap = [MaybeUninit::uninit(); MAX_BM_BYTES];
    let mut dec = DirectDec::new(lvl, tree, block.headers, block.body, &mut bitmap, trace);
    dec.hcur = 1;
    dec.experimental = Some(flat);
    dec.subtree(0, len, out, scratch)?;
    dec.finish()
}

/// Fast path for roots without internal children (single leaf, flat, or leaf pair), decoding
/// straight into `out[..block_len]`
/// without touching `DecodeWorkspace` buffers while preserving all wire framing and zero-pad
/// checks.
#[inline]
fn try_decode_trivial_root(
    lvl: Level,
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
                map_bytes_lut_unchecked(lvl, &wire[..block_len], c2s, &mut out[..block_len]);
            } else {
                let c2s = tree.flat_c2s(*base_rank);
                unpack_flat_codes(
                    lvl,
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
            lvl, tree, block_len, block, out, *left, *right, trace,
        )),
        PivcoNode::Internal { .. } => None,
    }
}

/// A leaf pair needs only the bitmap scratch, and never needs symbol overread slack.
/// Keep its coded-bitmap stack frame out of the flat/single-symbol root paths.
#[inline(never)]
#[expect(clippy::too_many_arguments)]
fn decode_leaf_pair_root<T: Trace>(
    lvl: Level,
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
    let mut dec = DirectDec::new(lvl, tree, hdr, body, &mut bm_buf, trace);
    dec.leaf_pair(0, len, out, left, right)?;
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

/// Fold in wire order. The CPU writes into two borrowed symbol buffers.
/// The GPU planner records wire fields via Trace and folds child heights
/// into the number of device node visits, without expanding any bitmap.
trait DecodeFold {
    type Buffer: ?Sized;
    type Value;
    /// A terminal node has a descriptor even for a zero-length vector.
    /// A leaf embedded in its parent's descriptor has none.
    const TERMINAL: Self::Value;

    fn suffix(buf: &mut Self::Buffer, start: usize) -> &mut Self::Buffer;
    fn fill(out: &mut Self::Buffer, len: usize, symbol: u8) -> Self::Value;
    fn flat(
        &self,
        out: &mut Self::Buffer,
        len: usize,
        codes: &[u8],
        table: &[u8; 256],
        depth: u8,
        vertical: bool,
    ) -> Self::Value;
    fn pair<T: Trace>(
        &mut self,
        out: &mut Self::Buffer,
        symbols: (u8, u8),
        bits: Bitmap<'_>,
        trace: &mut T,
    ) -> Result<Self::Value>;
    fn merge(
        &mut self,
        out: &mut Self::Buffer,
        scratch: &mut Self::Buffer,
        merge: Merge<Self::Value>,
        bits: Bitmap<'_>,
        trace: &mut impl Trace,
    ) -> Result<Self::Value>;
}

struct Bitmap<'a> {
    node: u16,
    len: usize,
    encoded: EncodedBitmap<'a>,
}

/// The count is the number of symbols preceding the in-place vector.
/// Each vector child contributes one folded value, in left-to-right order.
enum Merge<V> {
    LeftConstant(u8, usize, V),
    RightConstant(u8, usize, V),
    LeftInPlace(usize, V, V),
    RightInPlace(usize, V, V),
}

struct Cpu<'a> {
    lvl: Level,
    bm_buf: &'a mut [MaybeUninit<u8>; MAX_BM_BYTES],
}

impl DecodeFold for Cpu<'_> {
    type Buffer = [u8];
    type Value = ();
    const TERMINAL: () = ();

    #[inline]
    fn suffix(buf: &mut [u8], start: usize) -> &mut [u8] {
        &mut buf[start..]
    }

    #[inline]
    fn fill(out: &mut [u8], len: usize, symbol: u8) {
        out[..len].fill(symbol);
    }

    #[inline]
    fn flat(
        &self,
        out: &mut [u8],
        len: usize,
        codes: &[u8],
        table: &[u8; 256],
        depth: u8,
        vertical: bool,
    ) {
        unpack_flat_codes(
            self.lvl,
            vertical,
            depth,
            len,
            codes,
            table,
            &mut out[..len],
        );
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "specialize the leaf-pair kernel at the root and recursive call sites"
    )]
    fn pair<T: Trace>(
        &mut self,
        out: &mut [u8],
        (left, right): (u8, u8),
        bits: Bitmap<'_>,
        trace: &mut T,
    ) -> Result<()> {
        let len = bits.len;
        let out = &mut out[..len];
        match bits.encoded {
            EncodedBitmap::Sparse { idx_bytes, invert } if !T::WANTS_BITMAP => {
                // Each index selects the minority symbol directly. Inspection
                // still takes the dense path so it sees the original bitmap.
                let (common, rare) = if invert { (right, left) } else { (left, right) };
                out.fill(common);
                for_each_sparse_index(idx_bytes, len, |i| out[i] = rare)?;
            }
            bm => {
                let dense = bm.materialize(self.lvl, len, self.bm_buf, trace)?;
                trace.bitmap(bits.node, dense);
                merge_cst_cst(self.lvl, dense, len, left, right, out);
            }
        }
        Ok(())
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "specialize the in-place kernel for each child combination"
    )]
    fn merge(
        &mut self,
        out: &mut [u8],
        scr: &mut [u8],
        merge: Merge<()>,
        bits: Bitmap<'_>,
        trace: &mut impl Trace,
    ) -> Result<()> {
        let len = bits.len;
        let bm = bits
            .encoded
            .materialize(self.lvl, len, self.bm_buf, trace)?;
        trace.bitmap(bits.node, bm);
        let (actual, expected) = match merge {
            Merge::LeftConstant(sym, left, ()) => (
                merge_cst_vec_in_place(self.lvl, bm, len, sym, left, out),
                len - left,
            ),
            Merge::RightConstant(sym, right, ()) => (
                merge_vec_cst_in_place(self.lvl, bm, len, right, sym, out),
                len - right,
            ),
            Merge::LeftInPlace(right, (), ()) => (
                merge_vec_vec_in_place_left(self.lvl, bm, len, right, scr, out),
                right,
            ),
            Merge::RightInPlace(left, (), ()) => (
                merge_vec_vec_in_place_right(self.lvl, bm, len, scr, left, out),
                len - left,
            ),
        };
        if actual != expected {
            return Err(err_popcount_mismatch(actual, expected));
        }
        Ok(())
    }
}

#[cfg(feature = "gpu")]
struct DeviceDepth;

#[cfg(feature = "gpu")]
impl DecodeFold for DeviceDepth {
    type Buffer = Self;
    type Value = u8;
    const TERMINAL: u8 = 1;

    fn suffix(buf: &mut Self, _: usize) -> &mut Self {
        buf
    }
    // Constants resolve directly to a symbol. The GPU skips bypass nodes.
    fn fill(_: &mut Self, _: usize, _: u8) -> u8 {
        0
    }
    fn flat(&self, _: &mut Self, _: usize, _: &[u8], _: &[u8; 256], _: u8, _: bool) -> u8 {
        1
    }
    fn pair<T: Trace>(
        &mut self,
        _: &mut Self,
        _: (u8, u8),
        _: Bitmap<'_>,
        _: &mut T,
    ) -> Result<u8> {
        Ok(1)
    }
    fn merge(
        &mut self,
        _: &mut Self,
        _: &mut Self,
        merge: Merge<u8>,
        _: Bitmap<'_>,
        _: &mut impl Trace,
    ) -> Result<u8> {
        Ok(1 + match merge {
            Merge::LeftConstant(_, _, child) | Merge::RightConstant(_, _, child) => child,
            Merge::LeftInPlace(_, l, r) | Merge::RightInPlace(_, l, r) => l.max(r),
        })
    }
}

/// Visit active nodes and return the maximum device traversal length.
/// The device checks bitmap contents when it executes the plan.
#[cfg(feature = "gpu")]
pub(crate) fn trace_block_framing(
    tree: &PivcoTree,
    len: usize,
    block: ByteBlock<'_>,
    trace: &mut impl Trace,
) -> Result<u8> {
    pivco_ensure!(
        block.headers.first() != Some(&crate::unstable::BLOCK_TAG),
        "GPU decoding does not support experimental blocks"
    );
    block.check_root(tree)?;
    let mut dec = DirectDec::with_fold(tree, block.headers, block.body, trace, DeviceDepth);
    let depth = dec.subtree(0, len, &mut DeviceDepth, &mut DeviceDepth)?;
    dec.finish()?;
    Ok(depth)
}

/// Keep invariant state out of the recursive call. The CPU borrows its
/// two output slices and the framing fold uses zero-sized buffers.
struct DirectDec<'a, T: Trace, F = Cpu<'a>> {
    fold: F,
    tree: &'a PivcoTree,
    hdr: &'a [u8],
    hcur: usize,
    body: &'a [u8],
    bcur: usize,
    trace: &'a mut T,
    err: Option<crate::Error>,
    experimental: Option<&'a mut crate::unstable::FlatScratch>,
}

impl<'a, T: Trace> DirectDec<'a, T> {
    #[inline]
    fn new(
        lvl: Level,
        tree: &'a PivcoTree,
        hdr: &'a [u8],
        body: &'a [u8],
        bm_buf: &'a mut [MaybeUninit<u8>; MAX_BM_BYTES],
        trace: &'a mut T,
    ) -> Self {
        Self::with_fold(tree, hdr, body, trace, Cpu { lvl, bm_buf })
    }

    #[inline]
    fn decode_root(mut self, len: usize, out: &mut [u8], scratch: &mut [u8]) -> Result<()> {
        if crate::simd::fused_root_available(self.fold.lvl)
            && !T::WANTS_BITMAP
            && len == BYTE_BLOCK_SIZE
            && self.try_fused_root(len, out, scratch)?
        {
            return self.finish();
        }
        self.subtree(0, len, out, scratch)?;
        self.finish()
    }

    /// Both fused levels require a raw bitmap with a right-child count.
    /// Use trial cursors until we know the whole pattern matches.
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

    /// The root can use the full workspace to stage child streams.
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
        if depth == 4 && vertical {
            return Ok(false);
        }
        let (mut header_pos, mut body_pos) = (0, 0);
        let Some((right_len, mask)) = self.probe_raw_split(len, &mut header_pos, &mut body_pos)?
        else {
            return Ok(false);
        };
        let packed = &self.body[body_pos..];
        // Flat4 saves the left unpack buffer, so keep it on the larger side.
        // A stacked merge expands three streams per output vector. Two
        // separate merges expand two, plus two per vector of the right side,
        // so the stacked merge needs a large enough right side to win.
        let (min_right, max_right) = if depth == 4 {
            (1, len / 2)
        } else {
            (3 * len / 8, 3 * len / 4)
        };
        if right_len < min_right || right_len > max_right {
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
            // The three streams fit in one padded block. The merge checks
            // the counts first when the output occupies the other block.
            if child.len() < len / 8 + 16 || scratch.len() < len + MERGE_OVERREAD {
                return Ok(false);
            }
            self.hcur = header_pos;
            self.bcur = body_pos;
            // C and D are flat. Only E needs the padded suffix and the
            // output as scratch. Keep all three in the existing workspace.
            let (first_buf, rest) = scratch.split_at_mut(len - right_len);
            let (middle_buf, last_buf) = rest.split_at_mut(right_len - last_len);
            unpack_flat_codes(
                self.fold.lvl,
                vertical,
                depth,
                len - right_len,
                &packed[..bytes],
                self.tree.flat_c2s(base_rank),
                first_buf,
            );
            self.subtree(middle, right_len - last_len, middle_buf, out)?;
            self.subtree(last, last_len, last_buf, out)?;
            crate::simd::merge_stacked(
                self.fold.lvl,
                mask,
                child,
                scratch,
                right_len,
                last_len,
                &mut out[..len],
            )
            .map_err(|(actual, expected)| err_popcount_mismatch(actual, expected))?;
            return Ok(true);
        }
        self.hcur = header_pos;
        self.bcur = body_pos + bytes;
        self.subtree(right, right_len, scratch, out)?;
        let count = crate::simd::merge_flat4(
            self.fold.lvl,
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
        let parsed = self.parse(false, block_len)?;
        let ParsedNode::Coded { n_right, bm } = parsed else {
            let child = if matches!(parsed, ParsedNode::AllZero) {
                left_child
            } else {
                right_child
            };
            return match child {
                ChildSpec::Leaf(sym) => {
                    caller_out.fill(sym);
                    Ok(())
                }
                ChildSpec::Node(idx) => self.subtree(idx, block_len, caller_out, scratch),
            };
        };
        let lvl = self.fold.lvl;
        let k_right = usize::from(n_right);
        let k_left = block_len - k_right;
        match (left_child, right_child) {
            (ChildSpec::Leaf(_), ChildSpec::Leaf(_)) => {
                unreachable!("trivial roots handled by try_decode_trivial_root")
            }
            (ChildSpec::Leaf(l_sym), ChildSpec::Node(r_idx)) => {
                self.subtree(r_idx, k_right, root_buf, scratch)?;
                let bm_slice = bm.materialize(lvl, block_len, self.fold.bm_buf, self.trace)?;
                let vc = merge_cst_vec(lvl, bm_slice, block_len, l_sym, root_buf, caller_out);
                if vc != k_right {
                    caller_out.fill(0);
                    return Err(err_popcount_mismatch(vc, k_right));
                }
            }
            (ChildSpec::Node(l_idx), ChildSpec::Leaf(r_sym)) => {
                self.subtree(l_idx, k_left, root_buf, scratch)?;
                let bm_slice = bm.materialize(lvl, block_len, self.fold.bm_buf, self.trace)?;
                let vc = merge_vec_cst(lvl, bm_slice, block_len, root_buf, r_sym, caller_out);
                if vc != k_left {
                    caller_out.fill(0);
                    return Err(err_popcount_mismatch(vc, k_left));
                }
            }
            (ChildSpec::Node(l_idx), ChildSpec::Node(r_idx)) => {
                // Output is separate, so both children can start at the front of
                // their buffers. Keep the left result intact while the right
                // subtree uses the remaining k_right symbols as scratch.
                self.subtree(l_idx, k_left, root_buf, scratch)?;
                self.subtree(r_idx, k_right, scratch, &mut root_buf[k_left..])?;
                let bm_slice = bm.materialize(lvl, block_len, self.fold.bm_buf, self.trace)?;
                let rc = merge_vec_vec(lvl, bm_slice, block_len, root_buf, scratch, caller_out);
                if rc != k_right {
                    caller_out.fill(0);
                    return Err(err_popcount_mismatch(rc, k_right));
                }
            }
        }
        Ok(())
    }
}

impl<'a, T: Trace, F: DecodeFold> DirectDec<'a, T, F> {
    fn with_fold(
        tree: &'a PivcoTree,
        hdr: &'a [u8],
        body: &'a [u8],
        trace: &'a mut T,
        fold: F,
    ) -> Self {
        Self {
            tree,
            hdr,
            hcur: 0,
            body,
            bcur: 0,
            trace,
            fold,
            err: None,
            experimental: None,
        }
    }

    #[cold]
    #[inline(never)]
    fn fail(&mut self, err: crate::Error) -> Option<F::Value> {
        self.err = Some(err);
        None
    }

    #[cold]
    #[inline(never)]
    fn take_err(&mut self) -> crate::Error {
        self.err
            .take()
            .unwrap_or_else(|| pivco_err!("PIVCO block decode failed"))
    }

    #[inline]
    fn finish(&mut self) -> Result<()> {
        pivco_ensure_eq!(
            self.hcur,
            self.hdr.len(),
            "PIVCO block node_headers has {} trailing bytes",
            self.hdr.len().saturating_sub(self.hcur)
        );
        trace_tail_pad(self.trace, self.body, self.bcur);
        verify_zero_tail_pad(self.body, self.bcur)
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "propagate the leaf-pair flag to the wire parser"
    )]
    fn parse(&mut self, pair: bool, len: usize) -> Result<ParsedNode<'a>> {
        if self.experimental.is_some()
            && let Some(&id) = self.hdr.get(self.hcur)
            && crate::unstable::BITMAP_TAGS.contains(&id)
        {
            let codec = crate::unstable::Codec::parse(id)?;
            self.trace
                .header_field(self.hcur, self.hcur + 1, Field::ExperimentalCodec(codec));
            self.hcur += 1;
            let n_right = if pair {
                0
            } else {
                let right = super::read_hdr_u16(self.hdr, &mut self.hcur)?;
                self.trace
                    .header_field(self.hcur - 2, self.hcur, Field::NRight(right));
                self.trace.routed(usize::from(right));
                pivco_ensure!(
                    right > 0 && usize::from(right) < len,
                    "Invalid experimental right count"
                );
                right
            };
            let size = super::read_hdr_u16(self.hdr, &mut self.hcur)?;
            self.trace
                .header_field(self.hcur - 2, self.hcur, Field::ExperimentalLen(size));
            let end = self.bcur + usize::from(size);
            pivco_ensure!(end <= self.body.len(), "Truncated experimental bitmap");
            self.trace.field(
                self.bcur,
                end,
                Field::ExperimentalPayload { codec, flat: false },
            );
            let bm = EncodedBitmap::Experimental(codec, &self.body[self.bcur..end]);
            self.bcur = end;
            return Ok(ParsedNode::Coded { n_right, bm });
        }
        parse_internal_node_traced(
            pair,
            len,
            self.hdr,
            &mut self.hcur,
            self.body,
            &mut self.bcur,
            self.trace,
        )
    }

    /// Convert to Result only where the recursive walk meets a root kernel.
    #[inline]
    fn subtree(
        &mut self,
        index: u16,
        len: usize,
        out: &mut F::Buffer,
        scratch: &mut F::Buffer,
    ) -> Result<F::Value> {
        self.child(index, len, out, scratch)
            .ok_or_else(|| self.take_err())
    }

    #[inline]
    fn child(
        &mut self,
        index: u16,
        len: usize,
        out: &mut F::Buffer,
        scr: &mut F::Buffer,
    ) -> Option<F::Value> {
        if len == 0 {
            Some(F::TERMINAL)
        } else {
            self.decode_node(index, len, out, scr)
        }
    }

    // Specializing the parser here removes the right-count checks on
    // terminal pairs, which dominate balanced trees with small nodes.
    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "keep leaf pair parsing specialized at both call sites"
    )]
    fn leaf_pair(
        &mut self,
        node: u16,
        len: usize,
        out: &mut F::Buffer,
        left: u8,
        right: u8,
    ) -> Result<F::Value> {
        match self.parse(true, len)? {
            ParsedNode::AllZero => Ok(F::fill(out, len, left)),
            ParsedNode::AllOne => Ok(F::fill(out, len, right)),
            ParsedNode::Coded { bm, .. } => self.fold.pair(
                out,
                (left, right),
                Bitmap {
                    node,
                    len,
                    encoded: bm,
                },
                self.trace,
            ),
        }
    }

    /// None carries failure through the recursion without a Result out-pointer.
    /// The error is stored once and taken by the root caller.
    fn decode_node(
        &mut self,
        node_idx: u16,
        len: usize,
        out: &mut F::Buffer,
        scr: &mut F::Buffer,
    ) -> Option<F::Value> {
        self.trace.node(node_idx, len);
        let (left, right) = match self.tree.nodes[usize::from(node_idx)] {
            PivcoNode::SingleLeaf { sym } => {
                F::fill(out, len, sym);
                return Some(F::TERMINAL);
            }
            PivcoNode::Flat {
                depth,
                base_rank,
                vertical,
            } => {
                if let Some(flat) = self.experimental.as_deref_mut()
                    && self.hdr[self.hcur..].starts_with(&[crate::unstable::FLAT, node_idx as u8])
                {
                    let h = self.hcur;
                    self.trace
                        .header_field(h, h + 2, Field::ExperimentalFlat(node_idx as u8));
                    let (packed, size, codec) = match flat.read(
                        &self.hdr[self.hcur..],
                        &self.body[self.bcur..],
                        len * usize::from(depth),
                    ) {
                        Ok(record) => record,
                        Err(e) => return self.fail(e),
                    };
                    self.trace
                        .header_field(h + 2, h + 3, Field::ExperimentalCodec(codec));
                    self.trace
                        .header_field(h + 3, h + 5, Field::ExperimentalLen(size as u16));
                    self.trace.field(
                        self.bcur,
                        self.bcur + size,
                        Field::ExperimentalPayload { codec, flat: true },
                    );
                    self.hcur += 5;
                    self.bcur += size;
                    return Some(self.fold.flat(
                        out,
                        len,
                        packed,
                        self.tree.flat_c2s(base_rank),
                        depth,
                        vertical,
                    ));
                }
                let nbytes = (len * usize::from(depth)).div_ceil(8);
                let start = self.bcur;
                let Some(end) = start
                    .checked_add(nbytes)
                    .filter(|&end| end <= self.body.len())
                else {
                    return self.fail(err_truncated_flat(nbytes));
                };
                self.trace.field(start, end, Field::FlatCodes);
                self.bcur = end;
                return Some(self.fold.flat(
                    out,
                    len,
                    &self.body[start..end],
                    self.tree.flat_c2s(base_rank),
                    depth,
                    vertical,
                ));
            }
            PivcoNode::Internal {
                left_child,
                right_child,
                ..
            } => (left_child, right_child),
        };
        if let (ChildSpec::Leaf(l), ChildSpec::Leaf(r)) = (left, right) {
            return match self.leaf_pair(node_idx, len, out, l, r) {
                Ok(value) => Some(value),
                Err(e) => self.fail(e),
            };
        }
        let parsed = match self.parse(false, len) {
            Ok(p) => p,
            Err(e) => return self.fail(e),
        };
        let ParsedNode::Coded { n_right, bm } = parsed else {
            let child = if matches!(parsed, ParsedNode::AllZero) {
                left
            } else {
                right
            };
            return match child {
                ChildSpec::Leaf(sym) => Some(F::fill(out, len, sym)),
                ChildSpec::Node(idx) => self.decode_node(idx, len, out, scr),
            };
        };
        let bits = Bitmap {
            node: node_idx,
            len,
            encoded: bm,
        };
        let n_right = usize::from(n_right);
        let n_left = len - n_right;
        // Read the left payload first even when the right vector is larger.
        // Put the larger vector in the output tail and the smaller in scratch.
        let result = match (left, right) {
            (ChildSpec::Leaf(_), ChildSpec::Leaf(_)) => unreachable!("leaf pair handled above"),
            (ChildSpec::Leaf(sym), ChildSpec::Node(idx)) => {
                let value = self.child(idx, n_right, F::suffix(out, n_left), scr)?;
                self.fold.merge(
                    out,
                    scr,
                    Merge::LeftConstant(sym, n_left, value),
                    bits,
                    self.trace,
                )
            }
            (ChildSpec::Node(idx), ChildSpec::Leaf(sym)) => {
                let value = self.child(idx, n_left, F::suffix(out, n_right), scr)?;
                self.fold.merge(
                    out,
                    scr,
                    Merge::RightConstant(sym, n_right, value),
                    bits,
                    self.trace,
                )
            }
            (ChildSpec::Node(left_idx), ChildSpec::Node(right_idx)) if n_left >= n_right => {
                let left_value = self.decode_node(
                    left_idx,
                    n_left,
                    F::suffix(out, n_right),
                    F::suffix(scr, n_right),
                )?;
                let right_value = self.child(right_idx, n_right, scr, out)?;
                self.fold.merge(
                    out,
                    scr,
                    Merge::LeftInPlace(n_right, left_value, right_value),
                    bits,
                    self.trace,
                )
            }
            (ChildSpec::Node(left_idx), ChildSpec::Node(right_idx)) => {
                let left_value = self.child(left_idx, n_left, scr, out)?;
                let right_value = self.decode_node(
                    right_idx,
                    n_right,
                    F::suffix(out, n_left),
                    F::suffix(scr, n_left),
                )?;
                self.fold.merge(
                    out,
                    scr,
                    Merge::RightInPlace(n_left, left_value, right_value),
                    bits,
                    self.trace,
                )
            }
        };
        match result {
            Ok(value) => Some(value),
            Err(e) => self.fail(e),
        }
    }
}
