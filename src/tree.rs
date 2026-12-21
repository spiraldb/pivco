// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Wavelet-tree builders (`Huffman` and `OrderPreserving`) + maximal flat-subtree detection +
//! compact wire serialization for `pivco`.

#![expect(clippy::cast_possible_truncation)]

use alloc::vec::Vec;
use core::mem::MaybeUninit;

use crate::error::Result;
use crate::error::pivco_bail;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::error::pivco_err;
use crate::format::FormatVersion;
use crate::inspect::Field;
use crate::inspect::NodeRef;
use crate::inspect::Trace;
use crate::joint::JointEffort;
use crate::joint::joint_optimize_lengths_bounded;
use crate::wire::TreeOpcode;

/// Maximum byte-alphabet size (`256`, matching `pivco-huffman`'s `PIVCO_MAX_SYMBOLS = 256`).
pub const MAX_SYMBOLS: usize = 256;

/// Maximum Huffman code length / wavelet-tree depth (`11`, matching `pivco-huffman`'s
/// `PIVCO_MAX_CODE_LEN = 11`).
pub const MAX_CODE_LEN: u8 = 11;

/// Computes a 256-bin byte frequency histogram for `bytes`.
#[must_use]
pub fn histogram(bytes: &[u8]) -> [u64; MAX_SYMBOLS] {
    let mut counts = [0u64; MAX_SYMBOLS];
    accumulate_histogram(bytes, &mut counts);
    counts
}

/// Padded stripe stride (`256 + 16 = 272` `u32`s = `1,088` bytes) so multi-stripe histograms
/// never suffer 1 KiB L1D bank conflicts or 4 KiB load-store-queue false-aliasing stalls.
const HIST_STRIDE: usize = MAX_SYMBOLS + 16;

/// Adds byte frequency counts of `bytes` into `counts` (matching `pivco_histogram`).
///
/// Uses padded `u32` L1 stripes (`4 × 272` `u32` up to `8 KiB` inputs and `8 × 272` `u32` above
/// that) to avoid halfword store-to-load forwarding stalls and 1 KiB / 4 KiB cache-bank / LSQ
/// aliasing, plus a short-circuiting 64-byte repeated-word run coalescer for zero/constant runs.
pub fn accumulate_histogram(bytes: &[u8], counts: &mut [u64; MAX_SYMBOLS]) {
    accumulate_histogram_at(crate::simd::level(), bytes, counts);
}

/// [`accumulate_histogram`] at a CPU level the caller already read.
pub(crate) fn accumulate_histogram_at(
    lvl: crate::simd::Level,
    bytes: &[u8],
    counts: &mut [u64; MAX_SYMBOLS],
) {
    if crate::simd::accumulate_histogram_simd(lvl, bytes, counts) {
        return;
    }
    if bytes.len() < 256 {
        for &b in bytes {
            counts[usize::from(b)] = counts[usize::from(b)].saturating_add(1);
        }
        return;
    }

    if bytes.len() <= 8_192 {
        let mut h = [[0u32; HIST_STRIDE]; 4];
        accumulate_4stripe_u32(bytes, &mut h);
        for i in 0..MAX_SYMBOLS {
            let sum =
                u64::from(h[0][i]) + u64::from(h[1][i]) + u64::from(h[2][i]) + u64::from(h[3][i]);
            counts[i] = counts[i].saturating_add(sum);
        }
        return;
    }

    if crate::simd::HISTOGRAM_FOUR_STRIPES {
        accumulate_4stripe_large(bytes, counts);
    } else {
        accumulate_8stripe_large(bytes, counts);
    }
}

/// Four `u32` stripes with a 256-byte repeated-word coalescer, for inputs over 8 KiB.
fn accumulate_4stripe_large(bytes: &[u8], counts: &mut [u64; MAX_SYMBOLS]) {
    for sub in bytes.chunks(1usize << 30) {
        let mut h = [[0u32; MAX_SYMBOLS]; 4];
        let (blocks256, rem256) = sub.as_chunks::<256>();
        let mut blk_idx = 0usize;
        while blk_idx < blocks256.len() {
            let blk = &blocks256[blk_idx];
            let qw = blk.as_chunks::<8>().0;
            let w0 = u64::from_le_bytes(qw[0]);
            if w0 == u64::from_le_bytes(qw[1])
                && qw[2..].iter().all(|q| u64::from_le_bytes(*q) == w0)
            {
                let mut run = 32u32;
                blk_idx += 1;
                while blk_idx < blocks256.len()
                    && blocks256[blk_idx]
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .all(|q| u64::from_le_bytes(*q) == w0)
                {
                    run += 32;
                    blk_idx += 1;
                }
                // SAFETY: Every `qw[0][i]` is `< 256 == MAX_SYMBOLS`.
                unsafe {
                    for lane in 0..4 {
                        *h[lane].get_unchecked_mut(usize::from(qw[0][lane])) += run;
                        *h[lane].get_unchecked_mut(usize::from(qw[0][lane + 4])) += run;
                    }
                }
                continue;
            }
            for c in blk.as_chunks::<4>().0 {
                // SAFETY: Every `u8` index is `< 256 == MAX_SYMBOLS`.
                unsafe {
                    *h[0].get_unchecked_mut(usize::from(c[0])) += 1;
                    *h[1].get_unchecked_mut(usize::from(c[1])) += 1;
                    *h[2].get_unchecked_mut(usize::from(c[2])) += 1;
                    *h[3].get_unchecked_mut(usize::from(c[3])) += 1;
                }
            }
            blk_idx += 1;
        }
        let (chunks4, tail) = rem256.as_chunks::<4>();
        for c in chunks4 {
            // SAFETY: Every `u8` index is `< 256 == MAX_SYMBOLS`.
            unsafe {
                *h[0].get_unchecked_mut(usize::from(c[0])) += 1;
                *h[1].get_unchecked_mut(usize::from(c[1])) += 1;
                *h[2].get_unchecked_mut(usize::from(c[2])) += 1;
                *h[3].get_unchecked_mut(usize::from(c[3])) += 1;
            }
        }
        for &b in tail {
            h[0][usize::from(b)] += 1;
        }
        for i in 0..MAX_SYMBOLS {
            let sum =
                u64::from(h[0][i]) + u64::from(h[1][i]) + u64::from(h[2][i]) + u64::from(h[3][i]);
            counts[i] = counts[i].saturating_add(sum);
        }
    }
}

/// Eight padded `u32` stripes with a 64-byte repeated-word coalescer, for inputs over 8 KiB.
fn accumulate_8stripe_large(bytes: &[u8], counts: &mut [u64; MAX_SYMBOLS]) {
    // Chunk by `2^30` bytes so no `u32` bin can ever overflow before folding into `u64`.
    for sub in bytes.chunks(1usize << 30) {
        let mut h = [[0u32; HIST_STRIDE]; 8];

        macro_rules! count_u64_8 {
            ($w:expr, $inc:expr) => {{
                let w: u64 = $w;
                let inc: u32 = $inc;
                // SAFETY: Every `(w >> shift) & 0xFF` is `< 256 < HIST_STRIDE`.
                unsafe {
                    *h[0].get_unchecked_mut((w & 0xFF) as usize) += inc;
                    *h[1].get_unchecked_mut(((w >> 8) & 0xFF) as usize) += inc;
                    *h[2].get_unchecked_mut(((w >> 16) & 0xFF) as usize) += inc;
                    *h[3].get_unchecked_mut(((w >> 24) & 0xFF) as usize) += inc;
                    *h[4].get_unchecked_mut(((w >> 32) & 0xFF) as usize) += inc;
                    *h[5].get_unchecked_mut(((w >> 40) & 0xFF) as usize) += inc;
                    *h[6].get_unchecked_mut(((w >> 48) & 0xFF) as usize) += inc;
                    *h[7].get_unchecked_mut((w >> 56) as usize) += inc;
                }
            }};
        }

        let (blocks64, rem64) = sub.as_chunks::<64>();
        let mut blk_idx = 0usize;
        while blk_idx < blocks64.len() {
            let qw = blocks64[blk_idx].as_chunks::<8>().0;
            let w0 = u64::from_le_bytes(qw[0]);
            let w1 = u64::from_le_bytes(qw[1]);
            let w2 = u64::from_le_bytes(qw[2]);
            let w3 = u64::from_le_bytes(qw[3]);
            if ((w0 ^ w1) | (w2 ^ w3) | (w0 ^ w2)) == 0 {
                let w4 = u64::from_le_bytes(qw[4]);
                let w5 = u64::from_le_bytes(qw[5]);
                let w6 = u64::from_le_bytes(qw[6]);
                let w7 = u64::from_le_bytes(qw[7]);
                if ((w0 ^ w4) | (w0 ^ w5) | (w0 ^ w6) | (w0 ^ w7)) == 0 {
                    let mut run = 8u32;
                    blk_idx += 1;
                    while blk_idx < blocks64.len() {
                        let nq = blocks64[blk_idx].as_chunks::<8>().0;
                        let diff = (w0 ^ u64::from_le_bytes(nq[0]))
                            | (w0 ^ u64::from_le_bytes(nq[1]))
                            | (w0 ^ u64::from_le_bytes(nq[2]))
                            | (w0 ^ u64::from_le_bytes(nq[3]))
                            | (w0 ^ u64::from_le_bytes(nq[4]))
                            | (w0 ^ u64::from_le_bytes(nq[5]))
                            | (w0 ^ u64::from_le_bytes(nq[6]))
                            | (w0 ^ u64::from_le_bytes(nq[7]));
                        if diff != 0 {
                            break;
                        }
                        run += 8;
                        blk_idx += 1;
                    }
                    count_u64_8!(w0, run);
                    continue;
                }
                count_u64_8!(w0, 4);
                count_u64_8!(w4, 1);
                count_u64_8!(w5, 1);
                count_u64_8!(w6, 1);
                count_u64_8!(w7, 1);
                blk_idx += 1;
                continue;
            }
            let w4 = u64::from_le_bytes(qw[4]);
            let w5 = u64::from_le_bytes(qw[5]);
            let w6 = u64::from_le_bytes(qw[6]);
            let w7 = u64::from_le_bytes(qw[7]);
            count_u64_8!(w0, 1);
            count_u64_8!(w1, 1);
            count_u64_8!(w2, 1);
            count_u64_8!(w3, 1);
            count_u64_8!(w4, 1);
            count_u64_8!(w5, 1);
            count_u64_8!(w6, 1);
            count_u64_8!(w7, 1);
            blk_idx += 1;
        }
        let (words, tail) = rem64.as_chunks::<8>();
        for chunk in words {
            count_u64_8!(u64::from_le_bytes(*chunk), 1);
        }
        for &b in tail {
            h[0][usize::from(b)] += 1;
        }
        for i in 0..MAX_SYMBOLS {
            let sum = u64::from(h[0][i])
                + u64::from(h[1][i])
                + u64::from(h[2][i])
                + u64::from(h[3][i])
                + u64::from(h[4][i])
                + u64::from(h[5][i])
                + u64::from(h[6][i])
                + u64::from(h[7][i]);
            counts[i] = counts[i].saturating_add(sum);
        }
    }
}

#[inline]
fn accumulate_4stripe_u32(bytes: &[u8], h: &mut [[u32; HIST_STRIDE]; 4]) {
    let (blocks16, rem16) = bytes.as_chunks::<16>();
    for blk in blocks16 {
        let qw = blk.as_chunks::<8>().0;
        let w0 = u64::from_le_bytes(qw[0]);
        let w1 = u64::from_le_bytes(qw[1]);
        // SAFETY: Every `(w >> shift) & 0xFF` is `< 256 < HIST_STRIDE`.
        unsafe {
            *h[0].get_unchecked_mut((w0 & 0xFF) as usize) += 1;
            *h[1].get_unchecked_mut(((w0 >> 8) & 0xFF) as usize) += 1;
            *h[2].get_unchecked_mut(((w0 >> 16) & 0xFF) as usize) += 1;
            *h[3].get_unchecked_mut(((w0 >> 24) & 0xFF) as usize) += 1;

            *h[0].get_unchecked_mut((w1 & 0xFF) as usize) += 1;
            *h[1].get_unchecked_mut(((w1 >> 8) & 0xFF) as usize) += 1;
            *h[2].get_unchecked_mut(((w1 >> 16) & 0xFF) as usize) += 1;
            *h[3].get_unchecked_mut(((w1 >> 24) & 0xFF) as usize) += 1;

            *h[0].get_unchecked_mut(((w0 >> 32) & 0xFF) as usize) += 1;
            *h[1].get_unchecked_mut(((w0 >> 40) & 0xFF) as usize) += 1;
            *h[2].get_unchecked_mut(((w0 >> 48) & 0xFF) as usize) += 1;
            *h[3].get_unchecked_mut((w0 >> 56) as usize) += 1;

            *h[0].get_unchecked_mut(((w1 >> 32) & 0xFF) as usize) += 1;
            *h[1].get_unchecked_mut(((w1 >> 40) & 0xFF) as usize) += 1;
            *h[2].get_unchecked_mut(((w1 >> 48) & 0xFF) as usize) += 1;
            *h[3].get_unchecked_mut((w1 >> 56) as usize) += 1;
        }
    }
    for &b in rem16 {
        h[0][usize::from(b)] += 1;
    }
}

/// Stratified byte histogram for tree planning WITHOUT patching unseen bytes: exact when
/// `bytes.len() <= 8_192`, otherwise samples `4 KiB` (`256 × 16 B`, uniformly strided across the
/// slice to defeat run-clustered data) into a compact 4-stripe `u16` table and scales non-zero
/// bins proportionally to `bytes.len()`. Returns the number of bytes actually counted
/// (`bytes.len()` when exact, `4_096` when sampled).
pub(crate) fn sample_histogram_unpatched(
    lvl: crate::simd::Level,
    bytes: &[u8],
    counts: &mut [u64; MAX_SYMBOLS],
) -> usize {
    const NUM_SLICES: usize = 256;
    const SLICE_LEN: usize = 16;
    counts.fill(0);
    if bytes.len() <= 8_192 {
        accumulate_histogram_at(lvl, bytes, counts);
        return bytes.len();
    }
    let mut h = [[0u16; HIST_STRIDE]; 4];
    let max_start = bytes.len() - SLICE_LEN;
    for i in 0..NUM_SLICES {
        let start = ((i as u64 * max_start as u64) / (NUM_SLICES - 1) as u64) as usize;
        let blk = &bytes[start..start + SLICE_LEN];
        let qw = blk.as_chunks::<8>().0;
        let w0 = u64::from_le_bytes(qw[0]);
        let w1 = u64::from_le_bytes(qw[1]);
        if w0 == w1 {
            let b = (w0 & 0xFF) as u8;
            if w0 == u64::from(b) * 0x0101_0101_0101_0101 {
                h[0][usize::from(b)] += 16;
                continue;
            }
        }
        // SAFETY: Every `(w >> shift) & 0xFF` is `< 256 < HIST_STRIDE`, and total sampled
        // bytes is `4096 < u16::MAX`.
        unsafe {
            *h[0].get_unchecked_mut((w0 & 0xFF) as usize) += 1;
            *h[1].get_unchecked_mut(((w0 >> 8) & 0xFF) as usize) += 1;
            *h[2].get_unchecked_mut(((w0 >> 16) & 0xFF) as usize) += 1;
            *h[3].get_unchecked_mut(((w0 >> 24) & 0xFF) as usize) += 1;

            *h[0].get_unchecked_mut((w1 & 0xFF) as usize) += 1;
            *h[1].get_unchecked_mut(((w1 >> 8) & 0xFF) as usize) += 1;
            *h[2].get_unchecked_mut(((w1 >> 16) & 0xFF) as usize) += 1;
            *h[3].get_unchecked_mut(((w1 >> 24) & 0xFF) as usize) += 1;

            *h[0].get_unchecked_mut(((w0 >> 32) & 0xFF) as usize) += 1;
            *h[1].get_unchecked_mut(((w0 >> 40) & 0xFF) as usize) += 1;
            *h[2].get_unchecked_mut(((w0 >> 48) & 0xFF) as usize) += 1;
            *h[3].get_unchecked_mut((w0 >> 56) as usize) += 1;

            *h[0].get_unchecked_mut(((w1 >> 32) & 0xFF) as usize) += 1;
            *h[1].get_unchecked_mut(((w1 >> 40) & 0xFF) as usize) += 1;
            *h[2].get_unchecked_mut(((w1 >> 48) & 0xFF) as usize) += 1;
            *h[3].get_unchecked_mut((w1 >> 56) as usize) += 1;
        }
    }
    let sampled = (NUM_SLICES * SLICE_LEN) as u64;
    let seg_len = bytes.len() as u64;
    for i in 0..MAX_SYMBOLS {
        let sum = u64::from(h[0][i]) + u64::from(h[1][i]) + u64::from(h[2][i]) + u64::from(h[3][i]);
        if sum != 0 {
            counts[i] = (sum * seg_len).div_ceil(sampled);
        }
    }
    NUM_SLICES * SLICE_LEN
}

/// Stratified byte histogram with guaranteed coverage of every byte occurring in `bytes`.
pub(crate) fn sample_histogram_stratified(
    lvl: crate::simd::Level,
    bytes: &[u8],
    counts: &mut [u64; MAX_SYMBOLS],
) {
    if sample_histogram_unpatched(lvl, bytes, counts) < bytes.len() {
        crate::simd::patch_unseen_counts(lvl, bytes, counts);
    }
}

/// Maximum tree depth (`<= 11`, matching `pivco-huffman`'s `PIVCO_MAX_CODE_LEN = 11`).
pub(crate) const MAX_TREE_DEPTH: u8 = MAX_CODE_LEN;

/// Writer-side tree construction strategy (not serialized on the wire).
///
/// Readers never see the mode: they decode whatever tree shape the stream carries, so new modes
/// can be added without a format change.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PivcoTreeMode {
    /// Frequency-optimal flat-aware Huffman tree (`pivco-huffman` `PIVCO_TREE_MODE_OPTIMIZED`).
    Huffman,
    /// Exact length-limited optimal alphabetic binary tree (`max(left) < min(right)` at every
    /// node), minimizing expected code length while enabling direct `<` / `<=` / `>` / `>=` range
    /// predicate pushdown on node bitmaps.
    OrderPreserving,
}

/// Execution schedule node in DFS pre-order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PivcoNode {
    /// Single-symbol chunk (`root` is a leaf).
    SingleLeaf { sym: u8 },
    /// Equal-depth maximal flat subtree of depth `d in 2..=8` (`2^d` leaves at ranks
    /// `base_rank .. base_rank + (1 << d)`). Its code-to-symbol table is
    /// [`PivcoTree::flat_c2s`]`(base_rank)`.
    Flat {
        depth: u8,
        base_rank: u8,
        vertical: bool,
    },
    /// Binary internal split over ranks `[lo_rank..hi_rank)` with split `pivot_rank`:
    /// `left` handles `< pivot_rank`, `right` handles `>= pivot_rank`.
    Internal {
        tree_depth: u8,
        pivot_rank: u8,
        left_child: ChildSpec,
        right_child: ChildSpec,
    },
}

impl PivcoNode {
    /// Code lengths alone don't determine the number of complete vertical tiles.
    /// The byte writer chooses a layout after fitting the tree.
    fn fitted_flat(depth: u8, base_rank: u8) -> Self {
        Self::Flat {
            depth,
            base_rank,
            vertical: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChildSpec {
    /// Child is a single leaf symbol.
    Leaf(u8),
    /// Child is `nodes[idx]` in the [`PivcoTree`].
    Node(u16),
}

/// Most nodes a tree can have: a tree over at most [`MAX_SYMBOLS`] leaves has at most
/// `MAX_SYMBOLS - 1` internal nodes, and flat subtrees only replace internal nodes.
pub(crate) const MAX_TREE_NODES: usize = MAX_SYMBOLS;

/// `rank_to_sym` capacity: every rank plus a 256-byte window past the last one, so any flat
/// subtree's code-to-symbol table can be borrowed as a full `[u8; 256]`.
const RANK_TO_SYM_CAP: usize = MAX_SYMBOLS + 256;

/// Fixed-capacity vector stored inline with uninitialized spare slots, so that building or parsing
/// a tree neither allocates on the heap nor zero-fills unused capacity.
#[derive(Clone, Copy)]
pub(crate) struct InlineVec<T: Copy, const N: usize> {
    len: u16,
    buf: [MaybeUninit<T>; N],
}

impl<T: Copy, const N: usize> InlineVec<T, N> {
    const fn new() -> Self {
        Self {
            len: 0,
            buf: [MaybeUninit::uninit(); N],
        }
    }

    /// Empties the vector without touching the storage.
    #[inline]
    fn clear(&mut self) {
        self.len = 0;
    }

    /// Appends `value`. Callers keep `len < N`: trees are bounded by their unique symbols.
    #[inline]
    fn push(&mut self, value: T) {
        let idx = usize::from(self.len);
        assert!(idx < N, "InlineVec capacity overflow");
        self.buf[idx].write(value);
        self.len += 1;
    }
}

impl<T: Copy, const N: usize> core::ops::Deref for InlineVec<T, N> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        let len = usize::from(self.len);
        // SAFETY: Elements `0..self.len` were initialized via `push`.
        unsafe { core::slice::from_raw_parts(self.buf.as_ptr().cast::<T>(), len) }
    }
}

impl<T: Copy, const N: usize> core::ops::DerefMut for InlineVec<T, N> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        let len = usize::from(self.len);
        // SAFETY: Elements `0..self.len` were initialized via `push`.
        unsafe { core::slice::from_raw_parts_mut(self.buf.as_mut_ptr().cast::<T>(), len) }
    }
}

impl<'a, T: Copy, const N: usize> IntoIterator for &'a InlineVec<T, N> {
    type Item = &'a T;
    type IntoIter = core::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<T: Copy + PartialEq, const N: usize> PartialEq for InlineVec<T, N> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T: Copy + Eq, const N: usize> Eq for InlineVec<T, N> {}

impl<T: Copy + core::fmt::Debug, const N: usize> core::fmt::Debug for InlineVec<T, N> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

/// Zero-padded inline rank-to-symbol buffer: entries past `len` remain `0` so any flat subtree's
/// 256-byte code-to-symbol window can be borrowed directly without bounds copying.
#[derive(Clone, Copy)]
pub(crate) struct RankVec {
    len: u16,
    buf: [u8; RANK_TO_SYM_CAP],
}

impl RankVec {
    const fn zeroed() -> Self {
        Self {
            len: 0,
            buf: [0; RANK_TO_SYM_CAP],
        }
    }

    #[inline]
    fn clear(&mut self) {
        let prev = usize::from(self.len);
        if prev > 0 {
            self.buf[..prev].fill(0);
            self.len = 0;
        }
    }

    #[inline]
    fn push(&mut self, value: u8) {
        let idx = usize::from(self.len);
        assert!(idx < RANK_TO_SYM_CAP, "RankVec capacity overflow");
        self.buf[idx] = value;
        self.len += 1;
    }
}

impl core::ops::Deref for RankVec {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        &self.buf[..usize::from(self.len)]
    }
}

impl PartialEq for RankVec {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl Eq for RankVec {}

impl core::fmt::Debug for RankVec {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

type NodeVec = InlineVec<PivcoNode, MAX_TREE_NODES>;

const EMPTY_NODE: PivcoNode = PivcoNode::SingleLeaf { sym: 0 };

/// The newest format version among the opcodes of `nodes`.
fn nodes_version(nodes: &[PivcoNode]) -> FormatVersion {
    nodes
        .iter()
        .map(|node| {
            match *node {
                PivcoNode::SingleLeaf { .. } => TreeOpcode::Leaf,
                PivcoNode::Internal { .. } => TreeOpcode::Internal,
                PivcoNode::Flat {
                    depth,
                    vertical: true,
                    ..
                } => TreeOpcode::VerticalFlat { depth },
                PivcoNode::Flat { depth, .. } => TreeOpcode::Flat { depth },
            }
            .since()
        })
        .max()
        .unwrap_or(FormatVersion::OLDEST)
}

/// Compiled chunk-level wavelet tree shared across blocks in an encoded byte stream.
#[derive(Clone, Debug, PartialEq, Eq)]
#[expect(clippy::struct_excessive_bools, reason = "cached tree metadata flags")]
pub struct PivcoTree {
    /// Derived property: `true` iff `rank_to_sym` is strictly increasing, enabling direct
    /// `<` / `<=` / `>` / `>=` spine predicate pushdown regardless of how the writer built the tree.
    pub(crate) is_order_preserving: bool,
    /// `true` iff all 256 byte values (`0..=255`) are leaves in this tree (`rank_to_sym.len() == 256`).
    pub(crate) has_all_256: bool,
    /// `true` iff the root is `Flat { depth: 8, base_rank: 0 }` with identity mapping `rank_to_sym[i] == i`.
    pub(crate) is_identity_flat8: bool,
    /// `true` iff any internal node has two non-leaf children (`VecVec`), requiring a secondary
    /// symbol scratch buffer during block decoding.
    pub(crate) has_vec_vec: bool,
    /// DFS pre-order execution nodes (`nodes[0]` is the root).
    pub(crate) nodes: NodeVec,
    /// Maps symbol `0..256` -> contiguous DFS leaf rank `0..num_leaves` (`0xFF` sentinel for absent symbols).
    pub(crate) sym_to_rank: [u8; MAX_SYMBOLS],
    /// Maps contiguous DFS leaf rank `0..num_leaves` -> symbol byte `0..=255`.
    pub(crate) rank_to_sym: RankVec,
    /// Maximum number of nested `Internal` nodes on any root-to-leaf path (`0` when root is
    /// `SingleLeaf` or `Flat`), bounding per-level bitmap scratch in `DecodeWorkspace`.
    pub(crate) max_internal_depth: u8,
    /// Largest symbol byte present as a leaf in this tree (`0` for an empty/single-zero tree),
    /// allowing bounded SIMD LUT gathers (`< 64`, `< 128`, `< 192`).
    pub(crate) max_sym: u8,
    /// The newest format version among the nodes' opcodes, kept current by every constructor
    /// and by [`Self::choose_layouts`] so that [`Self::version`] is a field read.
    pub(crate) version: FormatVersion,
}

/// Most raw nodes an uncompiled binary tree over at most [`MAX_SYMBOLS`] leaves can hold
/// (`256` leaves + `255` internal branches = `511 < 512`).
const MAX_RAW_NODES: usize = MAX_SYMBOLS * 2;

#[derive(Clone, Copy)]
enum RawNode {
    Leaf(u8),
    /// Complete binary subtree of depth `depth` (`1..=8`) over `complete_syms[start..start + (1 << depth)]`.
    Complete {
        start: u16,
        depth: u8,
    },
    Branch {
        left: u16,
        right: u16,
        min_d: u8,
        max_d: u8,
    },
}

/// Stack-resident arena for zero-heap-allocation `PivcoTree` construction (`<= 511` nodes).
/// Leaves spare node slots uninitialized so callers only write the nodes they push.
struct RawNodeArena {
    nodes: [MaybeUninit<RawNode>; MAX_RAW_NODES],
    complete_syms: [u8; MAX_SYMBOLS],
    len: u16,
}

impl RawNodeArena {
    #[inline]
    const fn new() -> Self {
        Self {
            nodes: [const { MaybeUninit::uninit() }; MAX_RAW_NODES],
            complete_syms: [0u8; MAX_SYMBOLS],
            len: 0,
        }
    }

    #[inline]
    fn get(&self, id: u16) -> RawNode {
        debug_assert!(id < self.len);
        // SAFETY: Every index `< self.len` was initialized by `push_*`.
        unsafe { self.nodes[usize::from(id)].assume_init() }
    }

    #[inline]
    fn push_leaf(&mut self, sym: u8) -> u16 {
        let id = self.len;
        self.nodes[usize::from(id)].write(RawNode::Leaf(sym));
        self.len += 1;
        id
    }

    #[inline]
    fn push_complete(&mut self, start: u16, depth: u8) -> u16 {
        let id = self.len;
        self.nodes[usize::from(id)].write(RawNode::Complete { start, depth });
        self.len += 1;
        id
    }

    #[inline]
    fn push_branch(&mut self, left: u16, right: u16) -> u16 {
        let (lmin, lmax) = self.min_max_depth(left);
        let (rmin, rmax) = self.min_max_depth(right);
        let id = self.len;
        self.nodes[usize::from(id)].write(RawNode::Branch {
            left,
            right,
            min_d: lmin.min(rmin) + 1,
            max_d: lmax.max(rmax) + 1,
        });
        self.len += 1;
        id
    }

    #[inline]
    fn min_max_depth(&self, id: u16) -> (u8, u8) {
        match self.get(id) {
            RawNode::Leaf(_) => (0, 0),
            RawNode::Complete { depth, .. } => (depth, depth),
            RawNode::Branch { min_d, max_d, .. } => (min_d, max_d),
        }
    }
}

/// Returns the minimum binary-tree depth required to represent `num_leaves` distinct symbols
/// (`ceil(log2(num_leaves))`, or `0` for `<= 1` leaf).
#[inline]
pub(crate) const fn min_depth_for_leaves(num_leaves: usize) -> u8 {
    if num_leaves <= 1 {
        0
    } else {
        ((num_leaves - 1).ilog2() as u8) + 1
    }
}

impl PivcoTree {
    /// Builds a [`PivcoTree`] from a 256-entry byte frequency histogram.
    #[must_use]
    pub fn from_histogram(
        counts: &[u64; MAX_SYMBOLS],
        mode: PivcoTreeMode,
        allow_flat: bool,
    ) -> Self {
        Self::from_histogram_inner(
            crate::simd::level(),
            counts,
            mode,
            allow_flat,
            MAX_CODE_LEN,
            JointEffort::Plain,
            false,
            0,
            MAX_SYMBOLS,
        )
    }

    /// Builds a [`PivcoTree`] from a 256-entry byte frequency histogram with leaf depth bounded by
    /// `max_depth` (`1..=MAX_CODE_LEN`).
    ///
    /// When the number of active symbols exceeds `2^max_depth`, the effective depth limit is
    /// automatically floored to `ceil(log2(num_active_symbols))` (`<= 8`), producing the
    /// shallowest valid binary tree for that alphabet.
    pub fn from_histogram_with_max_depth(
        counts: &[u64; MAX_SYMBOLS],
        mode: PivcoTreeMode,
        allow_flat: bool,
        max_depth: u8,
    ) -> Result<Self> {
        Self::from_histogram_with_options(
            counts,
            mode,
            allow_flat,
            max_depth,
            JointEffort::Plain,
            false,
            0,
        )
    }

    /// Builds a [`PivcoTree`] from a 256-entry byte frequency histogram with optional joint
    /// length/shape optimization (`effort != JointEffort::Plain`, only active in
    /// [`PivcoTreeMode::Huffman`] when `allow_flat` is `true`).
    #[must_use]
    pub fn from_histogram_with_effort(
        counts: &[u64; MAX_SYMBOLS],
        mode: PivcoTreeMode,
        allow_flat: bool,
        effort: JointEffort,
        pha_enabled: bool,
        block_size: usize,
    ) -> Self {
        Self::from_histogram_inner(
            crate::simd::level(),
            counts,
            mode,
            allow_flat,
            MAX_CODE_LEN,
            effort,
            pha_enabled,
            block_size,
            MAX_SYMBOLS,
        )
    }

    /// Builds a [`PivcoTree`] from a 256-entry byte frequency histogram with configurable
    /// `max_depth` (`1..=MAX_CODE_LEN`) and joint length/shape optimization (`effort`).
    pub fn from_histogram_with_options(
        counts: &[u64; MAX_SYMBOLS],
        mode: PivcoTreeMode,
        allow_flat: bool,
        max_depth: u8,
        effort: JointEffort,
        pha_enabled: bool,
        block_size: usize,
    ) -> Result<Self> {
        Self::from_histogram_bounded(
            crate::simd::level(),
            counts,
            mode,
            allow_flat,
            max_depth,
            effort,
            pha_enabled,
            block_size,
            MAX_SYMBOLS,
        )
    }

    /// Builds a [`PivcoTree`] over symbols `< max_syms` (`1..=MAX_SYMBOLS`), restricting any
    /// grouped-DP ghost symbols to `< max_syms` so bounded alphabets stay within their symbol range.
    /// valid under [`Self::from_bytes_bounded`].
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn from_histogram_bounded(
        lvl: crate::simd::Level,
        counts: &[u64; MAX_SYMBOLS],
        mode: PivcoTreeMode,
        allow_flat: bool,
        max_depth: u8,
        effort: JointEffort,
        pha_enabled: bool,
        block_size: usize,
        max_syms: usize,
    ) -> Result<Self> {
        pivco_ensure!(
            (1..=MAX_CODE_LEN).contains(&max_depth),
            "PivcoTree max_depth {max_depth} must be in 1..={MAX_CODE_LEN}"
        );
        Ok(Self::from_histogram_inner(
            lvl,
            counts,
            mode,
            allow_flat,
            max_depth,
            effort,
            pha_enabled,
            block_size,
            max_syms,
        ))
    }

    #[expect(clippy::too_many_arguments)]
    fn from_histogram_inner(
        lvl: crate::simd::Level,
        counts: &[u64; MAX_SYMBOLS],
        mode: PivcoTreeMode,
        allow_flat: bool,
        max_depth: u8,
        effort: JointEffort,
        pha_enabled: bool,
        block_size: usize,
        max_syms: usize,
    ) -> Self {
        let mut active_buf = [(0u8, 0u64); MAX_SYMBOLS];
        let mut n_active = 0usize;
        for (s, &c) in counts[..max_syms.min(MAX_SYMBOLS)].iter().enumerate() {
            if c > 0 {
                active_buf[n_active] = (s as u8, c);
                n_active += 1;
            }
        }
        let active = &active_buf[..n_active];

        if active.is_empty() {
            return Self::single_symbol(0);
        }
        if active.len() == 1 {
            return Self::single_symbol(active[0].0);
        }

        let effective_max_depth = max_depth.max(min_depth_for_leaves(active.len()));
        let mut arena = RawNodeArena::new();
        let raw_root = match mode {
            PivcoTreeMode::Huffman => {
                let effective_effort = if allow_flat {
                    effort
                } else {
                    JointEffort::Plain
                };
                build_huffman_raw(
                    lvl,
                    counts,
                    active,
                    effective_max_depth,
                    effective_effort,
                    pha_enabled,
                    block_size,
                    max_syms,
                    &mut arena,
                )
            }
            PivcoTreeMode::OrderPreserving => {
                build_order_preserving_raw(active, effective_max_depth, &mut arena)
            }
        };
        Self::compile_raw_tree(&arena, raw_root, allow_flat)
    }

    /// Builds a flat-aware Huffman [`PivcoTree`] directly from per-symbol code lengths (`0` =
    /// unused, `1..=11` = code length), matching `pivco_build_table_from_code_lens` in
    /// `pivco-huffman`.
    ///
    /// # Errors
    ///
    /// Returns an error if no symbol has a non-zero length, if any length exceeds
    /// [`MAX_CODE_LEN`], or if the code lengths do not form a complete prefix-free code
    /// (Kraft sum `!= 2^max_len`).
    pub fn from_code_lens(code_lens: &[u8; MAX_SYMBOLS], allow_flat: bool) -> Result<Self> {
        let mut sym_count = [0usize; MAX_TREE_DEPTH as usize + 1];
        let mut n_active = 0usize;
        let mut lone_sym = 0u8;
        let mut max_len = 0u8;
        for (sym, &len) in code_lens.iter().enumerate() {
            if len == 0 {
                continue;
            }
            pivco_ensure!(
                len <= MAX_TREE_DEPTH,
                "PivcoTree code length {len} for symbol {sym} exceeds max {MAX_TREE_DEPTH}"
            );
            sym_count[usize::from(len)] += 1;
            n_active += 1;
            lone_sym = sym as u8;
            max_len = max_len.max(len);
        }
        pivco_ensure!(
            n_active > 0,
            "PivcoTree code_lens must have at least one active symbol"
        );
        if n_active == 1 {
            // A lone symbol's tree is a single leaf, which `code_lens` reports as length 1.
            pivco_ensure_eq!(
                max_len,
                1,
                "PivcoTree code_lens gives lone symbol {lone_sym} length {max_len}, not 1"
            );
            return Ok(Self::single_symbol(lone_sym));
        }

        let scale = 1u64 << max_len;
        let mut kraft = 0u64;
        for (len, &c) in sym_count
            .iter()
            .enumerate()
            .take(usize::from(max_len) + 1)
            .skip(1)
        {
            kraft += (c as u64) << (usize::from(max_len) - len);
        }
        pivco_ensure_eq!(
            kraft,
            scale,
            "PivcoTree code_lens Kraft sum {kraft} != {scale} (incomplete or oversubscribed code)"
        );

        let mut arena = RawNodeArena::new();
        let raw_root = build_flat_aware_from_code_lens(
            code_lens,
            &sym_count,
            usize::from(max_len),
            &mut arena,
        );
        Ok(Self::compile_raw_tree(&arena, raw_root, allow_flat))
    }

    /// Maximum number of nested `Internal` nodes on any root-to-leaf path (`0` when the root is
    /// `SingleLeaf` or `Flat`), bounding per-level bitmap scratch in `DecodeWorkspace`.
    #[inline]
    #[must_use]
    pub const fn max_internal_depth(&self) -> u8 {
        self.max_internal_depth
    }

    /// Returns the number of binary `Internal` merge nodes in the compiled tree.
    #[must_use]
    pub fn internal_node_count(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| matches!(n, PivcoNode::Internal { .. }))
            .count()
    }

    /// Returns the number of equal-depth `Flat` (`2^d`, `d in 2..=8`) nodes in the compiled tree.
    #[must_use]
    pub fn flat_node_count(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| matches!(n, PivcoNode::Flat { .. }))
            .count()
    }

    /// Returns the total number of leaves covered by `Flat` subtrees in the compiled tree.
    #[must_use]
    pub fn flat_leaf_count(&self) -> usize {
        self.nodes
            .iter()
            .map(|n| match n {
                PivcoNode::Flat { depth, .. } => 1usize << *depth,
                _ => 0,
            })
            .sum()
    }

    /// Returns `true` iff leaf symbols are strictly increasing in DFS rank order (`rank_to_sym`),
    /// enabling direct `<` / `<=` / `>` / `>=` spine predicate pushdown.
    #[inline]
    #[must_use]
    pub fn is_order_preserving(&self) -> bool {
        self.is_order_preserving
    }

    /// The oldest format version whose opcodes include every opcode in this tree.
    ///
    /// ```
    /// use pivco::{FormatVersion, PivcoTree};
    ///
    /// let tree = PivcoTree::from_bytes(&[0x01, 0x00, b'a', 0x00, b'b'])?;
    /// assert_eq!(tree.version(), FormatVersion::V1);
    /// # Ok::<(), pivco::Error>(())
    /// ```
    #[must_use]
    pub const fn version(&self) -> FormatVersion {
        self.version
    }

    /// Returns the lookup table mapping symbol `0..256` to its DFS rank.
    ///
    /// Use [`Self::rank_of`] to check whether a symbol is present in the tree.
    #[inline]
    #[must_use]
    pub const fn sym_to_rank(&self) -> &[u8; MAX_SYMBOLS] {
        &self.sym_to_rank
    }

    /// Returns the DFS rank of `sym` if it is present in this tree, or `None` if absent.
    #[inline]
    #[must_use]
    pub fn rank_of(&self, sym: u8) -> Option<u8> {
        let rank = self.sym_to_rank[usize::from(sym)];
        (self.rank_to_sym.get(usize::from(rank)) == Some(&sym)).then_some(rank)
    }

    /// Returns the slice mapping DFS rank `0..num_leaves` to symbol byte.
    #[inline]
    #[must_use]
    pub fn rank_to_sym(&self) -> &[u8] {
        &self.rank_to_sym
    }

    /// Returns the code-to-symbol table of the flat subtree whose leaves start at `base_rank`.
    /// Entries past `2^depth` belong to later ranks or unused inline storage, and are never
    /// selected by a valid code.
    #[inline]
    pub(crate) fn flat_c2s(&self, base_rank: u8) -> &[u8; 256] {
        flat_window(&self.rank_to_sym, base_rank)
    }

    /// Returns the per-symbol code length (`0` = unused, `1..=11` = leaf depth; a single-symbol
    /// tree reports length `1` for its lone symbol).
    #[must_use]
    pub fn code_lens(&self) -> [u8; MAX_SYMBOLS] {
        let mut out = [0u8; MAX_SYMBOLS];
        if let PivcoNode::SingleLeaf { sym } = self.nodes[0] {
            out[usize::from(sym)] = 1;
            return out;
        }
        collect_code_lens(self, 0, 0, &mut out);
        out
    }

    /// Builds a single-leaf tree representing only `sym`.
    #[must_use]
    pub fn single_symbol(sym: u8) -> Self {
        let mut sym_to_rank = [0xFFu8; MAX_SYMBOLS];
        sym_to_rank[usize::from(sym)] = 0;
        let mut nodes = NodeVec::new();
        nodes.push(PivcoNode::SingleLeaf { sym });
        let mut rank_to_sym = RankVec::zeroed();
        rank_to_sym.push(sym);
        Self {
            is_order_preserving: true,
            has_all_256: false,
            is_identity_flat8: false,
            has_vec_vec: false,
            nodes,
            sym_to_rank,
            rank_to_sym,
            max_internal_depth: 0,
            max_sym: sym,
            version: TreeOpcode::Leaf.since(),
        }
    }

    /// Keep flat roots horizontal so the writer can map and pack in one pass.
    /// For children, require four full tiles both in the input and per projected block.
    pub(crate) fn choose_layouts(&mut self, counts: &[u64; MAX_SYMBOLS], block_size: usize) {
        const MIN_TILES: usize = 4;
        // A root merge kernel can consume the left child's packed nibbles
        // directly. In DFS order the left child immediately follows the root.
        let children = match &mut self.nodes[..] {
            [
                PivcoNode::Internal {
                    left_child: ChildSpec::Node(_),
                    right_child: ChildSpec::Node(_),
                    ..
                },
                PivcoNode::Flat { depth: 4, .. },
                rest @ ..,
            ] if block_size >= 16 * 1024 => rest,
            [_, rest @ ..] => rest,
            [] => return,
        };
        let mut total = None;
        for node in children {
            // Two-bit codes already have a fast horizontal path that
            // looks up two symbols per nibble and writes them interleaved.
            let PivcoNode::Flat {
                depth: depth @ 3..=7,
                base_rank,
                vertical,
            } = node
            else {
                continue;
            };
            let depth = usize::from(*depth);
            let min_rows = MIN_TILES * crate::vertical::tile_len(depth);
            if block_size < min_rows {
                continue;
            }
            let start = usize::from(*base_rank);
            let mass: u64 = self.rank_to_sym[start..start + (1 << depth)]
                .iter()
                .map(|&s| counts[usize::from(s)])
                .sum();
            if mass >= min_rows as u64 {
                let total = *total.get_or_insert_with(|| counts.iter().sum::<u64>());
                // Compare the projected count without rounding up a partial tile.
                *vertical = mass * block_size as u64 >= total * min_rows as u64;
            }
        }
        self.version = nodes_version(&self.nodes);
    }

    fn compile_raw_tree(arena: &RawNodeArena, raw_root: u16, allow_flat: bool) -> Self {
        let mut rank_to_sym = RankVec::zeroed();
        let mut sym_to_rank = [0xFFu8; MAX_SYMBOLS];
        let mut nodes = NodeVec::new();
        compile_arena_subtree(
            arena,
            raw_root,
            0,
            allow_flat,
            &mut rank_to_sym,
            &mut sym_to_rank,
            &mut nodes,
        );

        let has_all_256 = rank_to_sym.len() == MAX_SYMBOLS;
        let is_order_preserving = rank_to_sym.windows(2).all(|w| w[0] < w[1]);
        let is_identity_flat8 = has_all_256
            && is_order_preserving
            && matches!(
                nodes[0],
                PivcoNode::Flat {
                    depth: 8,
                    base_rank: 0,
                    ..
                }
            );
        let max_internal_depth = compute_max_internal_depth(&nodes);
        let has_vec_vec = nodes.iter().any(|node| {
            matches!(
                node,
                PivcoNode::Internal {
                    left_child: ChildSpec::Node(_),
                    right_child: ChildSpec::Node(_),
                    ..
                }
            )
        });
        let max_sym = rank_to_sym.iter().copied().max().unwrap_or(0);
        Self {
            is_order_preserving,
            has_all_256,
            is_identity_flat8,
            has_vec_vec,
            nodes,
            sym_to_rank,
            rank_to_sym,
            max_internal_depth,
            max_sym,
            version: nodes_version(&nodes),
        }
    }

    /// Compactly serializes the tree as pre-order node opcodes (`0x00` = leaf, `0x01` = internal,
    /// `0x02..=0x08` and `0x12..=0x17` = horizontal and vertical flat subtrees followed by `2^d` symbol bytes).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.serialized_len());
        self.write_to(&mut out);
        out
    }

    /// Appends the serialized pre-order opcode bytes of `self` to `out` without allocating a
    /// temporary `Vec`.
    pub(crate) fn write_to(&self, out: &mut Vec<u8>) {
        serialize_node(self, 0, out);
    }

    /// Exact byte length that [`Self::to_bytes`] writes, without allocating.
    #[must_use]
    pub(crate) fn serialized_len(&self) -> usize {
        serialized_node_len(self, 0)
    }

    /// Reconstructs a validated [`PivcoTree`] from serialized pre-order opcode bytes, accepting
    /// any byte symbol in `0..=255`.
    ///
    /// # Errors
    ///
    /// Returns an error if `bytes` is not a valid serialized tree.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_bytes_bounded(bytes, MAX_SYMBOLS)
    }

    /// Reconstructs a validated [`PivcoTree`] from serialized pre-order opcode bytes, rejecting
    /// any leaf symbol `>= max_syms`, for streams whose alphabet is smaller than a byte.
    ///
    /// # Errors
    ///
    /// Returns an error if `bytes` is not a valid serialized tree or holds a symbol `>= max_syms`.
    pub fn from_bytes_bounded(bytes: &[u8], max_syms: usize) -> Result<Self> {
        let mut tree = Self::single_symbol(0);
        tree.parse_into(bytes, max_syms)?;
        Ok(tree)
    }

    /// Parses serialized tree metadata into `self`, reusing its storage.
    ///
    /// This neither allocates nor moves the tree, so a decoder can keep one `PivcoTree` and
    /// re-parse it for every chunk. On error `self` is reset to [`PivcoTree::single_symbol`]`(0)`.
    ///
    /// # Errors
    /// Returns an error if the metadata is malformed, as [`PivcoTree::from_bytes_bounded`] does.
    pub fn parse_into(&mut self, bytes: &[u8], max_syms: usize) -> Result<()> {
        self.parse_traced(bytes, max_syms, &mut ())
    }

    /// [`Self::parse_into`], reporting each opcode and symbol to `trace` as it is read.
    pub(crate) fn parse_traced(
        &mut self,
        bytes: &[u8],
        max_syms: usize,
        trace: &mut impl Trace,
    ) -> Result<()> {
        let result = self.parse_into_inner::<true>(bytes, max_syms, trace);
        if result.is_err() {
            *self = Self::single_symbol(0);
        }
        result
    }

    /// Lightweight decode-only variant of [`Self::parse_into`] for full-alphabet byte streams
    /// (`max_syms = 256`), skipping `sym_to_rank` population, `is_order_preserving`, and `max_sym`
    /// scans.
    pub(crate) fn parse_for_decode_into(&mut self, bytes: &[u8]) -> Result<()> {
        let result = self.parse_into_inner::<false>(bytes, MAX_SYMBOLS, &mut ());
        if result.is_err() {
            *self = Self::single_symbol(0);
        }
        result
    }

    fn parse_into_inner<const FULL: bool>(
        &mut self,
        bytes: &[u8],
        max_syms: usize,
        trace: &mut impl Trace,
    ) -> Result<()> {
        pivco_ensure!(!bytes.is_empty(), "Empty PivcoTree metadata");
        pivco_ensure!(
            (1..=MAX_SYMBOLS).contains(&max_syms),
            "PivcoTree max_syms {max_syms} must be in 1..={MAX_SYMBOLS}"
        );
        let mut pos = 0usize;
        let mut seen = [0u64; 4];
        if FULL {
            self.sym_to_rank = [0xFFu8; MAX_SYMBOLS];
        }
        self.rank_to_sym.clear();
        self.nodes.clear();
        let mut max_internal_depth = 0u8;
        let mut has_vec_vec = false;

        if FULL {
            let mut parser = TreeParser {
                bytes,
                pos: &mut pos,
                max_syms,
                seen: &mut seen,
                sym_to_rank: &mut self.sym_to_rank,
                rank_to_sym: &mut self.rank_to_sym,
                nodes: &mut self.nodes,
                max_internal_depth: &mut max_internal_depth,
                has_vec_vec: &mut has_vec_vec,
                trace,
            };
            parser.deserialize_root()?;
        } else {
            deserialize_decode(
                bytes,
                &mut pos,
                &mut seen,
                &mut self.rank_to_sym,
                &mut self.nodes,
                &mut max_internal_depth,
                &mut has_vec_vec,
            )?;
        }
        pivco_ensure_eq!(pos, bytes.len(), "Trailing bytes in PivcoTree metadata");

        self.has_all_256 = self.rank_to_sym.len() == MAX_SYMBOLS;
        self.version = nodes_version(&self.nodes);
        self.max_internal_depth = max_internal_depth;
        self.has_vec_vec = has_vec_vec;
        if FULL {
            self.is_order_preserving = self.rank_to_sym.windows(2).all(|w| w[0] < w[1]);
            self.is_identity_flat8 = self.has_all_256
                && self.is_order_preserving
                && matches!(
                    self.nodes[0],
                    PivcoNode::Flat {
                        depth: 8,
                        base_rank: 0,
                        ..
                    }
                );
            self.max_sym = self.rank_to_sym.iter().copied().max().unwrap_or(0);
        } else {
            self.is_order_preserving = false;
            self.is_identity_flat8 = self.has_all_256
                && matches!(
                    self.nodes[0],
                    PivcoNode::Flat {
                        depth: 8,
                        base_rank: 0,
                        ..
                    }
                )
                && self
                    .rank_to_sym
                    .iter()
                    .enumerate()
                    .all(|(i, &s)| usize::from(s) == i);
            self.max_sym = 0;
        }
        Ok(())
    }
}

fn collect_code_lens(tree: &PivcoTree, idx: u16, depth: u8, out: &mut [u8; MAX_SYMBOLS]) {
    match &tree.nodes[usize::from(idx)] {
        PivcoNode::SingleLeaf { sym } => out[usize::from(*sym)] = depth,
        PivcoNode::Flat {
            depth: d,
            base_rank,
            ..
        } => {
            for &sym in &tree.flat_c2s(*base_rank)[..1usize << *d] {
                out[usize::from(sym)] = depth + *d;
            }
        }
        PivcoNode::Internal {
            left_child,
            right_child,
            ..
        } => {
            match left_child {
                ChildSpec::Leaf(sym) => out[usize::from(*sym)] = depth + 1,
                ChildSpec::Node(child) => collect_code_lens(tree, *child, depth + 1, out),
            }
            match right_child {
                ChildSpec::Leaf(sym) => out[usize::from(*sym)] = depth + 1,
                ChildSpec::Node(child) => collect_code_lens(tree, *child, depth + 1, out),
            }
        }
    }
}

#[inline]
fn flat_window(rank_to_sym: &RankVec, base_rank: u8) -> &[u8; 256] {
    rank_to_sym.buf[usize::from(base_rank)..]
        .first_chunk::<256>()
        .unwrap_or_else(|| unreachable!("RANK_TO_SYM_CAP leaves a 256-byte window past every rank"))
}

fn compute_max_internal_depth(nodes: &[PivcoNode]) -> u8 {
    let mut depth = [0u8; MAX_TREE_NODES];
    // Nodes are stored in DFS pre-order so children always have indices > parent.
    for idx in (0..nodes.len()).rev() {
        if let PivcoNode::Internal {
            left_child,
            right_child,
            ..
        } = &nodes[idx]
        {
            let l_depth = match left_child {
                ChildSpec::Leaf(_) => 0u8,
                ChildSpec::Node(c) => depth[usize::from(*c)],
            };
            let r_depth = match right_child {
                ChildSpec::Leaf(_) => 0u8,
                ChildSpec::Node(c) => depth[usize::from(*c)],
            };
            depth[idx] = 1 + l_depth.max(r_depth);
        }
    }
    depth.first().copied().unwrap_or(0)
}

#[inline]
fn record_leaf_rank(sym: u8, rank_to_sym: &mut RankVec, sym_to_rank: &mut [u8; MAX_SYMBOLS]) {
    let rank = rank_to_sym.len() as u8;
    sym_to_rank[usize::from(sym)] = rank;
    rank_to_sym.push(sym);
}

#[inline]
fn record_leaf_slice(syms: &[u8], rank_to_sym: &mut RankVec, sym_to_rank: &mut [u8; MAX_SYMBOLS]) {
    let base = rank_to_sym.len();
    rank_to_sym.buf[base..base + syms.len()].copy_from_slice(syms);
    rank_to_sym.len += syms.len() as u16;
    for (off, &sym) in syms.iter().enumerate() {
        sym_to_rank[usize::from(sym)] = (base + off) as u8;
    }
}

fn emit_arena_leaves(
    arena: &RawNodeArena,
    node_id: u16,
    rank_to_sym: &mut RankVec,
    sym_to_rank: &mut [u8; MAX_SYMBOLS],
) {
    match arena.get(node_id) {
        RawNode::Leaf(sym) => record_leaf_rank(sym, rank_to_sym, sym_to_rank),
        RawNode::Complete { start, depth } => {
            let s = usize::from(start);
            record_leaf_slice(
                &arena.complete_syms[s..s + (1usize << depth)],
                rank_to_sym,
                sym_to_rank,
            );
        }
        RawNode::Branch { left, right, .. } => {
            emit_arena_leaves(arena, left, rank_to_sym, sym_to_rank);
            emit_arena_leaves(arena, right, rank_to_sym, sym_to_rank);
        }
    }
}

fn compile_complete_unflat(
    syms: &[u8],
    tree_depth: u8,
    rank_to_sym: &mut RankVec,
    sym_to_rank: &mut [u8; MAX_SYMBOLS],
    nodes: &mut NodeVec,
) -> u16 {
    debug_assert!(syms.len() >= 2 && syms.len().is_power_of_two());
    let idx = nodes.len() as u16;
    nodes.push(EMPTY_NODE);
    if syms.len() == 2 {
        record_leaf_rank(syms[0], rank_to_sym, sym_to_rank);
        let pivot_rank = rank_to_sym.len() as u8;
        record_leaf_rank(syms[1], rank_to_sym, sym_to_rank);
        nodes[usize::from(idx)] = PivcoNode::Internal {
            tree_depth,
            pivot_rank,
            left_child: ChildSpec::Leaf(syms[0]),
            right_child: ChildSpec::Leaf(syms[1]),
        };
    } else {
        let mid = syms.len() / 2;
        let left_idx = compile_complete_unflat(
            &syms[..mid],
            tree_depth + 1,
            rank_to_sym,
            sym_to_rank,
            nodes,
        );
        let pivot_rank = rank_to_sym.len() as u8;
        let right_idx = compile_complete_unflat(
            &syms[mid..],
            tree_depth + 1,
            rank_to_sym,
            sym_to_rank,
            nodes,
        );
        nodes[usize::from(idx)] = PivcoNode::Internal {
            tree_depth,
            pivot_rank,
            left_child: ChildSpec::Node(left_idx),
            right_child: ChildSpec::Node(right_idx),
        };
    }
    idx
}

fn compile_arena_subtree(
    arena: &RawNodeArena,
    node_id: u16,
    tree_depth: u8,
    allow_flat: bool,
    rank_to_sym: &mut RankVec,
    sym_to_rank: &mut [u8; MAX_SYMBOLS],
    nodes: &mut NodeVec,
) -> u16 {
    match arena.get(node_id) {
        RawNode::Leaf(sym) => {
            let idx = nodes.len() as u16;
            record_leaf_rank(sym, rank_to_sym, sym_to_rank);
            nodes.push(PivcoNode::SingleLeaf { sym });
            idx
        }
        RawNode::Complete { start, depth } => {
            let s = usize::from(start);
            let syms = &arena.complete_syms[s..s + (1usize << depth)];
            if allow_flat && (MIN_FLAT_DEPTH..=MAX_FLAT_DEPTH).contains(&depth) {
                let idx = nodes.len() as u16;
                let base_rank = rank_to_sym.len() as u8;
                record_leaf_slice(syms, rank_to_sym, sym_to_rank);
                nodes.push(PivcoNode::fitted_flat(depth, base_rank));
                idx
            } else {
                compile_complete_unflat(syms, tree_depth, rank_to_sym, sym_to_rank, nodes)
            }
        }
        RawNode::Branch {
            left,
            right,
            min_d,
            max_d,
        } => {
            if allow_flat && min_d == max_d && (MIN_FLAT_DEPTH..=MAX_FLAT_DEPTH).contains(&min_d) {
                let idx = nodes.len() as u16;
                let base_rank = rank_to_sym.len() as u8;
                emit_arena_leaves(arena, node_id, rank_to_sym, sym_to_rank);
                nodes.push(PivcoNode::fitted_flat(min_d, base_rank));
                return idx;
            }

            let idx = nodes.len() as u16;
            nodes.push(EMPTY_NODE);
            let left_spec = if let RawNode::Leaf(sym) = arena.get(left) {
                record_leaf_rank(sym, rank_to_sym, sym_to_rank);
                ChildSpec::Leaf(sym)
            } else {
                ChildSpec::Node(compile_arena_subtree(
                    arena,
                    left,
                    tree_depth + 1,
                    allow_flat,
                    rank_to_sym,
                    sym_to_rank,
                    nodes,
                ))
            };
            let pivot_rank = rank_to_sym.len() as u8;
            let right_spec = if let RawNode::Leaf(sym) = arena.get(right) {
                record_leaf_rank(sym, rank_to_sym, sym_to_rank);
                ChildSpec::Leaf(sym)
            } else {
                ChildSpec::Node(compile_arena_subtree(
                    arena,
                    right,
                    tree_depth + 1,
                    allow_flat,
                    rank_to_sym,
                    sym_to_rank,
                    nodes,
                ))
            };

            nodes[usize::from(idx)] = PivcoNode::Internal {
                tree_depth,
                pivot_rank,
                left_child: left_spec,
                right_child: right_spec,
            };
            idx
        }
    }
}

const MIN_FLAT_DEPTH: u8 = TreeOpcode::MIN_FLAT_DEPTH;
const MAX_FLAT_DEPTH: u8 = TreeOpcode::MAX_FLAT_DEPTH;

/// Canonical serialized tree bytes for an empty array: a leaf for symbol `0`.
pub const EMPTY_TREE_BYTES: [u8; 2] = [TreeOpcode::Leaf.to_byte(), 0];

fn serialized_node_len(tree: &PivcoTree, idx: u16) -> usize {
    match &tree.nodes[usize::from(idx)] {
        PivcoNode::SingleLeaf { .. } => 2,
        PivcoNode::Flat { depth, .. } => 1 + (1usize << *depth),
        PivcoNode::Internal {
            left_child,
            right_child,
            ..
        } => {
            let l = match left_child {
                ChildSpec::Leaf(_) => 2,
                ChildSpec::Node(n) => serialized_node_len(tree, *n),
            };
            let r = match right_child {
                ChildSpec::Leaf(_) => 2,
                ChildSpec::Node(n) => serialized_node_len(tree, *n),
            };
            1 + l + r
        }
    }
}

fn serialize_node(tree: &PivcoTree, idx: u16, out: &mut Vec<u8>) {
    match &tree.nodes[usize::from(idx)] {
        PivcoNode::SingleLeaf { sym } => {
            out.push(TreeOpcode::Leaf.to_byte());
            out.push(*sym);
        }
        PivcoNode::Flat {
            depth,
            base_rank,
            vertical,
        } => {
            let opcode = if *vertical {
                TreeOpcode::VerticalFlat { depth: *depth }
            } else {
                TreeOpcode::Flat { depth: *depth }
            };
            out.push(opcode.to_byte());
            out.extend_from_slice(&tree.flat_c2s(*base_rank)[..1usize << *depth]);
        }
        PivcoNode::Internal {
            left_child,
            right_child,
            ..
        } => {
            out.push(TreeOpcode::Internal.to_byte());
            match left_child {
                ChildSpec::Leaf(s) => {
                    out.push(TreeOpcode::Leaf.to_byte());
                    out.push(*s);
                }
                ChildSpec::Node(n) => serialize_node(tree, *n, out),
            }
            match right_child {
                ChildSpec::Leaf(s) => {
                    out.push(TreeOpcode::Leaf.to_byte());
                    out.push(*s);
                }
                ChildSpec::Node(n) => serialize_node(tree, *n, out),
            }
        }
    }
}

/// Marks `sym` as seen in the 256-bit bitset and returns `true` if it was already present.
#[inline]
fn mark_seen(seen: &mut [u64; 4], sym: u8) -> bool {
    let word = usize::from(sym >> 6);
    let bit = 1u64 << (sym & 63);
    let dup = (seen[word] & bit) != 0;
    seen[word] |= bit;
    dup
}

/// Validates byte-alphabet tree metadata without constructing decode nodes or rank tables.
/// Raw blocks still require valid trees, including trees no block references.
///
/// Returns the oldest format version whose opcodes include every opcode in the tree.
pub(crate) fn validate_tree_bytes(bytes: &[u8]) -> Result<FormatVersion> {
    pivco_ensure!(!bytes.is_empty(), "Empty PivcoTree metadata");
    let mut version = FormatVersion::OLDEST;
    let mut pos = 0usize;
    let mut seen = [0u64; 4];
    let mut pending = [0u8; MAX_TREE_DEPTH as usize];
    let mut pending_len = 0usize;
    let mut depth = 0u8;
    let mut nodes = 0usize;
    loop {
        pivco_ensure!(pos < bytes.len(), "Unexpected EOF in PivcoTree");
        let opcode = TreeOpcode::from_byte(bytes[pos])?;
        version = version.max(opcode.since());
        pos += 1;
        match opcode {
            TreeOpcode::Leaf => {
                pivco_ensure!(pos < bytes.len(), "Unexpected EOF reading PivcoTree leaf");
                let sym = bytes[pos];
                pos += 1;
                pivco_ensure!(!mark_seen(&mut seen, sym), "Duplicate leaf symbol {sym}");
            }
            TreeOpcode::Internal => {
                pivco_ensure!(
                    depth < MAX_TREE_DEPTH,
                    "PivcoTree internal node at depth {depth} exceeds max depth {MAX_TREE_DEPTH}"
                );
                pivco_ensure!(
                    nodes < MAX_TREE_NODES,
                    "PivcoTree has more than {MAX_TREE_NODES} nodes"
                );
                nodes += 1;
                // Each pending right child belongs to an ancestor of the current node.
                // The depth bound therefore also bounds this stack by MAX_TREE_DEPTH.
                pending[pending_len] = depth + 1;
                pending_len += 1;
                depth += 1;
                continue;
            }
            TreeOpcode::Flat { depth: d } | TreeOpcode::VerticalFlat { depth: d } => {
                pivco_ensure!(
                    depth + d <= MAX_TREE_DEPTH,
                    "PivcoTree flat subtree at depth {depth} + {d} exceeds max depth {MAX_TREE_DEPTH}"
                );
                let count = 1usize << d;
                pivco_ensure!(
                    bytes.len() - pos >= count,
                    "Unexpected EOF reading PivcoTree flat subtree of depth {d}"
                );
                let syms = &bytes[pos..pos + count];
                let mut bad = false;
                for &sym in syms {
                    bad |= mark_seen(&mut seen, sym);
                }
                if bad {
                    return Err(flat_symbol_error(syms, MAX_SYMBOLS));
                }
                pos += count;
                pivco_ensure!(
                    nodes < MAX_TREE_NODES,
                    "PivcoTree has more than {MAX_TREE_NODES} nodes"
                );
                nodes += 1;
            }
        }
        if pending_len == 0 {
            break;
        }
        pending_len -= 1;
        depth = pending[pending_len];
    }
    pivco_ensure_eq!(pos, bytes.len(), "Trailing bytes in PivcoTree metadata");
    Ok(version)
}

/// The error for a flat run with a symbol out of range or repeated, worded as
/// [`TreeParser::read_validated_sym`] words it.
#[cold]
fn flat_symbol_error(syms: &[u8], max_syms: usize) -> crate::error::Error {
    let mut seen = [false; MAX_SYMBOLS];
    for &sym in syms {
        if usize::from(sym) >= max_syms {
            return pivco_err!("PivcoTree leaf symbol {sym} >= {max_syms}");
        }
        if seen[usize::from(sym)] {
            return pivco_err!("Duplicate leaf symbol {sym}");
        }
        seen[usize::from(sym)] = true;
    }
    pivco_err!("Duplicate leaf symbol in PivcoTree flat subtree")
}

/// Materializes the byte decoder's tree with an explicit bounded parent stack. Nodes are
/// still appended in preorder; completing a right child fills its parent's placeholder.
/// Full parsing retains the recursive path for symbol maps, bounded alphabets and tracing.
fn deserialize_decode(
    bytes: &[u8],
    pos: &mut usize,
    seen: &mut [u64; 4],
    rank_to_sym: &mut RankVec,
    nodes: &mut NodeVec,
    max_internal_depth: &mut u8,
    has_vec_vec: &mut bool,
) -> Result<()> {
    const WAITING: ChildSpec = ChildSpec::Node(u16::MAX);
    let mut parents = [(0u16, WAITING, 0u8); MAX_TREE_DEPTH as usize];
    let mut depth = 0usize;
    loop {
        pivco_ensure!(*pos < bytes.len(), "Unexpected EOF in PivcoTree");
        let opcode = TreeOpcode::from_byte(bytes[*pos])?;
        *pos += 1;
        let mut child = match opcode {
            TreeOpcode::Internal => {
                pivco_ensure!(
                    depth < parents.len(),
                    "PivcoTree internal node at depth {depth} exceeds max depth {MAX_TREE_DEPTH}"
                );
                pivco_ensure!(
                    nodes.len() < MAX_TREE_NODES,
                    "PivcoTree has more than {MAX_TREE_NODES} nodes"
                );
                parents[depth] = (nodes.len() as u16, WAITING, 0);
                nodes.push(EMPTY_NODE);
                depth += 1;
                *max_internal_depth = (*max_internal_depth).max(depth as u8);
                continue;
            }
            TreeOpcode::Leaf => {
                pivco_ensure!(*pos < bytes.len(), "Unexpected EOF reading PivcoTree leaf");
                let sym = bytes[*pos];
                *pos += 1;
                pivco_ensure!(!mark_seen(seen, sym), "Duplicate leaf symbol {sym}");
                rank_to_sym.push(sym);
                if depth == 0 {
                    nodes.push(PivcoNode::SingleLeaf { sym });
                    return Ok(());
                }
                ChildSpec::Leaf(sym)
            }
            TreeOpcode::Flat { depth: d } | TreeOpcode::VerticalFlat { depth: d } => {
                pivco_ensure!(
                    depth + usize::from(d) <= usize::from(MAX_TREE_DEPTH),
                    "PivcoTree flat subtree at depth {depth} + {d} exceeds max depth {MAX_TREE_DEPTH}"
                );
                let count = 1usize << d;
                pivco_ensure!(
                    bytes.len().saturating_sub(*pos) >= count,
                    "Unexpected EOF reading PivcoTree flat subtree of depth {d}"
                );
                let syms = &bytes[*pos..*pos + count];
                let mut bad = false;
                for &sym in syms {
                    bad |= mark_seen(seen, sym);
                }
                if bad {
                    return Err(flat_symbol_error(syms, MAX_SYMBOLS));
                }
                let base = rank_to_sym.len();
                rank_to_sym.buf[base..base + count].copy_from_slice(syms);
                rank_to_sym.len += count as u16;
                *pos += count;
                pivco_ensure!(
                    nodes.len() < MAX_TREE_NODES,
                    "PivcoTree has more than {MAX_TREE_NODES} nodes"
                );
                let idx = nodes.len() as u16;
                nodes.push(PivcoNode::Flat {
                    vertical: matches!(opcode, TreeOpcode::VerticalFlat { .. }),
                    depth: d,
                    base_rank: base as u8,
                });
                ChildSpec::Node(idx)
            }
        };
        loop {
            if depth == 0 {
                return Ok(());
            }
            let (idx, left_child, pivot_rank) = &mut parents[depth - 1];
            if *left_child == WAITING {
                *left_child = child;
                *pivot_rank = rank_to_sym.len() as u8;
                break;
            }
            *has_vec_vec |= matches!(
                (*left_child, child),
                (ChildSpec::Node(_), ChildSpec::Node(_))
            );
            nodes[usize::from(*idx)] = PivcoNode::Internal {
                tree_depth: (depth - 1) as u8,
                pivot_rank: *pivot_rank,
                left_child: *left_child,
                right_child: child,
            };
            child = ChildSpec::Node(*idx);
            depth -= 1;
        }
    }
}

struct TreeParser<'a, T: Trace> {
    bytes: &'a [u8],
    pos: &'a mut usize,
    max_syms: usize,
    seen: &'a mut [u64; 4],
    sym_to_rank: &'a mut [u8; MAX_SYMBOLS],
    rank_to_sym: &'a mut RankVec,
    nodes: &'a mut NodeVec,
    max_internal_depth: &'a mut u8,
    has_vec_vec: &'a mut bool,
    trace: &'a mut T,
}

impl<T: Trace> TreeParser<'_, T> {
    fn read_validated_sym(&mut self) -> Result<u8> {
        pivco_ensure!(
            *self.pos < self.bytes.len(),
            "Unexpected EOF reading PivcoTree leaf"
        );
        let sym = self.bytes[*self.pos];
        *self.pos += 1;
        let rank = self.rank_to_sym.len() as u8;
        self.trace
            .field(*self.pos - 1, *self.pos, Field::TreeSymbol { sym, rank });
        pivco_ensure!(
            usize::from(sym) < self.max_syms,
            "PivcoTree leaf symbol {sym} >= {}",
            self.max_syms
        );
        pivco_ensure!(!mark_seen(self.seen, sym), "Duplicate leaf symbol {sym}");
        self.sym_to_rank[usize::from(sym)] = rank;
        self.rank_to_sym.push(sym);
        Ok(sym)
    }

    fn deserialize_root(&mut self) -> Result<()> {
        pivco_ensure!(*self.pos < self.bytes.len(), "Unexpected EOF in PivcoTree");
        if TreeOpcode::from_byte(self.bytes[*self.pos])? == TreeOpcode::Leaf {
            self.trace.field(
                *self.pos,
                *self.pos + 1,
                Field::TreeOpcode {
                    node: NodeRef::Node(0),
                    opcode: TreeOpcode::Leaf,
                    depth: 0,
                },
            );
            *self.pos += 1;
            let sym = self.read_validated_sym()?;
            self.nodes.push(PivcoNode::SingleLeaf { sym });
            Ok(())
        } else {
            let _ = self.deserialize_non_leaf(0)?;
            Ok(())
        }
    }

    fn deserialize_child(&mut self, tree_depth: u8) -> Result<ChildSpec> {
        pivco_ensure!(
            tree_depth <= MAX_TREE_DEPTH,
            "PivcoTree exceeds max depth {MAX_TREE_DEPTH}"
        );
        pivco_ensure!(*self.pos < self.bytes.len(), "Unexpected EOF in PivcoTree");
        if TreeOpcode::from_byte(self.bytes[*self.pos])? == TreeOpcode::Leaf {
            *self.pos += 1;
            let sym = self.read_validated_sym()?;
            self.trace.field(
                *self.pos - 2,
                *self.pos - 1,
                Field::TreeOpcode {
                    node: NodeRef::Leaf(sym),
                    opcode: TreeOpcode::Leaf,
                    depth: tree_depth,
                },
            );
            Ok(ChildSpec::Leaf(sym))
        } else {
            let idx = self.deserialize_non_leaf(tree_depth)?;
            Ok(ChildSpec::Node(idx))
        }
    }

    fn deserialize_non_leaf(&mut self, tree_depth: u8) -> Result<u16> {
        pivco_ensure!(*self.pos < self.bytes.len(), "Unexpected EOF in PivcoTree");
        let opcode = TreeOpcode::from_byte(self.bytes[*self.pos])?;
        self.trace.field(
            *self.pos,
            *self.pos + 1,
            Field::TreeOpcode {
                node: NodeRef::Node(self.nodes.len() as u16),
                opcode,
                depth: tree_depth,
            },
        );
        *self.pos += 1;
        match opcode {
            TreeOpcode::Internal => {
                pivco_ensure!(
                    tree_depth < MAX_TREE_DEPTH,
                    "PivcoTree internal node at depth {tree_depth} exceeds max depth {MAX_TREE_DEPTH}"
                );
                pivco_ensure!(
                    self.nodes.len() < MAX_TREE_NODES,
                    "PivcoTree has more than {MAX_TREE_NODES} nodes"
                );
                *self.max_internal_depth = (*self.max_internal_depth).max(tree_depth + 1);
                let idx = self.nodes.len() as u16;
                self.nodes.push(PivcoNode::SingleLeaf { sym: 0 }); // placeholder
                let left_child = self.deserialize_child(tree_depth + 1)?;
                let pivot_rank = self.rank_to_sym.len() as u8;
                let right_child = self.deserialize_child(tree_depth + 1)?;
                if matches!(
                    (left_child, right_child),
                    (ChildSpec::Node(_), ChildSpec::Node(_))
                ) {
                    *self.has_vec_vec = true;
                }
                self.nodes[usize::from(idx)] = PivcoNode::Internal {
                    tree_depth,
                    pivot_rank,
                    left_child,
                    right_child,
                };
                Ok(idx)
            }
            TreeOpcode::Flat { depth: d } | TreeOpcode::VerticalFlat { depth: d } => {
                pivco_ensure!(
                    tree_depth.saturating_add(d) <= MAX_TREE_DEPTH,
                    "PivcoTree flat subtree at depth {tree_depth} + {d} exceeds max depth {MAX_TREE_DEPTH}"
                );
                let count = 1usize << d;
                pivco_ensure!(
                    self.bytes.len().saturating_sub(*self.pos) >= count,
                    "Unexpected EOF reading PivcoTree flat subtree of depth {d}"
                );
                let base = self.rank_to_sym.len();
                let base_rank = base as u8;
                let syms = &self.bytes[*self.pos..*self.pos + count];
                let mut bad = false;
                for (off, &sym) in syms.iter().enumerate() {
                    bad |= usize::from(sym) >= self.max_syms;
                    bad |= mark_seen(self.seen, sym);
                    self.sym_to_rank[usize::from(sym)] = (base + off) as u8;
                }
                if bad {
                    return Err(flat_symbol_error(syms, self.max_syms));
                }
                self.rank_to_sym.buf[base..base + count].copy_from_slice(syms);
                self.rank_to_sym.len += count as u16;
                self.trace.field(
                    *self.pos,
                    *self.pos + count,
                    Field::FlatSymbols {
                        node: self.nodes.len() as u16,
                        base_rank,
                    },
                );
                *self.pos += count;
                pivco_ensure!(
                    self.nodes.len() < MAX_TREE_NODES,
                    "PivcoTree has more than {MAX_TREE_NODES} nodes"
                );
                let idx = self.nodes.len() as u16;
                self.nodes.push(PivcoNode::Flat {
                    vertical: matches!(opcode, TreeOpcode::VerticalFlat { .. }),
                    depth: d,
                    base_rank,
                });
                Ok(idx)
            }
            TreeOpcode::Leaf => pivco_bail!("PivcoTree leaf where a subtree was expected"),
        }
    }
}

/// The code lengths [`PivcoTree::from_histogram_with_options`] gives `counts` in Huffman mode,
/// without building the tree: what a tree would cost before deciding to build it.
pub(crate) fn huffman_code_lens(
    lvl: crate::simd::Level,
    counts: &[u64; MAX_SYMBOLS],
    max_depth: u8,
    effort: JointEffort,
    pha_enabled: bool,
    block_size: usize,
) -> [u8; MAX_SYMBOLS] {
    let mut out = [0u8; MAX_SYMBOLS];
    let mut active_buf = [(0u8, 0u64); MAX_SYMBOLS];
    let mut n_active = 0usize;
    for (s, &c) in counts.iter().enumerate() {
        if c > 0 {
            active_buf[n_active] = (s as u8, c);
            n_active += 1;
        }
    }
    let active = &active_buf[..n_active];
    match *active {
        [] => out[0] = 1,
        [(sym, _)] => out[usize::from(sym)] = 1,
        _ => {
            let eff_max_depth = max_depth.max(min_depth_for_leaves(active.len()));
            if effort.is_shallow_flat()
                && joint_optimize_lengths_bounded(
                    lvl,
                    counts,
                    &mut out,
                    effort,
                    pha_enabled,
                    block_size,
                    MAX_SYMBOLS,
                    eff_max_depth,
                )
            {
                return out;
            }
            let _ = compute_huffman_lengths(active, eff_max_depth, &mut out);
            if effort != JointEffort::Plain {
                let _ = joint_optimize_lengths_bounded(
                    lvl,
                    counts,
                    &mut out,
                    effort,
                    pha_enabled,
                    block_size,
                    MAX_SYMBOLS,
                    eff_max_depth,
                );
            }
        }
    }
    out
}

/// Applies joint flat-shape optimization directly to precomputed `plain_lens`, avoiding a second
/// two-queue Huffman length build when the caller already priced `plain_lens`.
pub(crate) fn apply_joint_code_lens(
    lvl: crate::simd::Level,
    counts: &[u64; MAX_SYMBOLS],
    plain_lens: &[u8; MAX_SYMBOLS],
    max_depth: u8,
    effort: JointEffort,
    pha_enabled: bool,
    block_size: usize,
) -> [u8; MAX_SYMBOLS] {
    let mut out = *plain_lens;
    let n_active = counts.iter().filter(|&&c| c > 0).count();
    if n_active >= 2 && effort != JointEffort::Plain {
        let eff_max_depth = max_depth.max(min_depth_for_leaves(n_active));
        let _ = joint_optimize_lengths_bounded(
            lvl,
            counts,
            &mut out,
            effort,
            pha_enabled,
            block_size,
            MAX_SYMBOLS,
            eff_max_depth,
        );
    }
    out
}

/// Builds a length-limited (`<= max_depth`) flat-aware Huffman tree using van Leeuwen's `O(n)`
/// two-queue length builder, optional joint length/shape optimization, and Marcin Żukowski's
/// set-bit chunk decomposition (`PIVCO_TREE_MODE_OPTIMIZED`).
#[inline]
fn count_code_lens(code_lens: &[u8; MAX_SYMBOLS]) -> ([usize; MAX_TREE_DEPTH as usize + 1], usize) {
    let mut sym_count = [0usize; MAX_TREE_DEPTH as usize + 1];
    let mut max_len = 0usize;
    for &len in code_lens {
        if len > 0 {
            let l = usize::from(len);
            sym_count[l] += 1;
            max_len = max_len.max(l);
        }
    }
    (sym_count, max_len)
}

#[expect(clippy::too_many_arguments)]
fn build_huffman_raw(
    lvl: crate::simd::Level,
    counts: &[u64; MAX_SYMBOLS],
    active: &[(u8, u64)],
    max_depth: u8,
    effort: JointEffort,
    pha_enabled: bool,
    block_size: usize,
    max_syms: usize,
    arena: &mut RawNodeArena,
) -> u16 {
    if effort.is_shallow_flat() {
        let mut code_lens = [0u8; MAX_SYMBOLS];
        if joint_optimize_lengths_bounded(
            lvl,
            counts,
            &mut code_lens,
            effort,
            pha_enabled,
            block_size,
            max_syms,
            max_depth,
        ) {
            let (sym_count, max_len) = count_code_lens(&code_lens);
            return build_flat_aware_from_code_lens(&code_lens, &sym_count, max_len, arena);
        }
    }
    let mut code_lens = [0u8; MAX_SYMBOLS];
    let (mut sym_count, mut max_len) = compute_huffman_lengths(active, max_depth, &mut code_lens);
    if effort != JointEffort::Plain
        && joint_optimize_lengths_bounded(
            lvl,
            counts,
            &mut code_lens,
            effort,
            pha_enabled,
            block_size,
            max_syms,
            max_depth,
        )
    {
        (sym_count, max_len) = count_code_lens(&code_lens);
    }
    build_flat_aware_from_code_lens(&code_lens, &sym_count, max_len, arena)
}

/// Sorts `keys` ascending by `(key >> 8)` while preserving existing byte-0 order on ties.
/// `diff_mask` has a bit set in byte `p` (`p in 0..7`) whenever `(key >> (8 * (p + 1)))` varies
/// across `keys`; constant bytes are skipped automatically.
pub(crate) fn radix_sort_packed_u64(keys: &mut [u64], diff_mask: u64) {
    let n = keys.len();
    if n <= 40 || diff_mask == 0 {
        for i in 1..n {
            let v = keys[i];
            let mut j = i;
            while j > 0 && keys[j - 1] > v {
                keys[j] = keys[j - 1];
                j -= 1;
            }
            keys[j] = v;
        }
        return;
    }

    let mut tmp = [0u64; MAX_SYMBOLS];
    let mut in_tmp = false;
    for (pass, &db) in diff_mask.to_le_bytes().iter().take(7).enumerate() {
        if db == 0 {
            continue;
        }
        let shift = ((pass + 1) * 8) as u32;
        let (src, dst) = if in_tmp {
            (&tmp[..n], &mut keys[..n])
        } else {
            (&keys[..n], &mut tmp[..n])
        };
        let mut count = [0u16; 256];
        for &k in src {
            count[((k >> shift) & 0xFF) as usize] += 1;
        }
        let mut pos = [0u16; 256];
        let mut acc = 0u16;
        for (b, &c) in count.iter().enumerate() {
            pos[b] = acc;
            acc += c;
        }
        for &k in src {
            let b = ((k >> shift) & 0xFF) as usize;
            let idx = usize::from(pos[b]);
            dst[idx] = k;
            pos[b] = (idx + 1) as u16;
        }
        in_tmp = !in_tmp;
    }
    if in_tmp {
        keys.copy_from_slice(&tmp[..n]);
    }
}

/// Packs `(weight_clamped << 8) | sym` from symbol-ordered `active` and sorts ascending.
fn sort_packed_leaves(active: &[(u8, u64)], keys: &mut [u64; MAX_SYMBOLS]) -> usize {
    let n_used = active.len();
    let mut first_w = 0u64;
    let mut diff_mask = 0u64;
    for (i, (slot, &(sym, w))) in keys[..n_used].iter_mut().zip(active).enumerate() {
        let wc = w.clamp(1, u64::MAX >> 8);
        if i == 0 {
            first_w = wc;
        } else {
            diff_mask |= wc ^ first_w;
        }
        *slot = (wc << 8) | u64::from(sym);
    }
    radix_sort_packed_u64(&mut keys[..n_used], diff_mask);
    n_used
}

/// Computes optimal length-limited (`<= max_depth`) Huffman code lengths via van Leeuwen's `O(n)`
/// two-queue merge + `O(n)` Kraft clamping, writing per-symbol lengths directly into `code_lens`
/// and returning `(sym_count_by_len, max_len)`.
fn compute_huffman_lengths(
    active: &[(u8, u64)],
    max_depth: u8,
    code_lens: &mut [u8; MAX_SYMBOLS],
) -> ([usize; MAX_TREE_DEPTH as usize + 1], usize) {
    debug_assert!((2..=MAX_SYMBOLS).contains(&active.len()));

    let mut keys = [0u64; MAX_SYMBOLS];
    let n_used = sort_packed_leaves(active, &mut keys);

    // Nodes `0..n_used` are sorted leaves; `n_used..2*n_used-1` are internal nodes in creation
    // order (monotonically non-decreasing frequency).
    let mut nfreq = [0u64; MAX_SYMBOLS * 2];
    let mut parent = [0u16; MAX_SYMBOLS * 2];
    for i in 0..n_used {
        // Recover unclamped `u64` weight when any count exceeded `u64::MAX >> 8` (`>= 2^56`).
        let sym = (keys[i] & 0xFF) as u8;
        let w_shifted = keys[i] >> 8;
        nfreq[i] = if w_shifted < (u64::MAX >> 8) {
            w_shifted
        } else {
            active
                .binary_search_by_key(&sym, |&(s, _)| s)
                .map_or(w_shifted, |idx| active[idx].1.max(1))
        };
    }
    // If extreme weights `>= 2^56` tied after clamping, finish ordering `0..n_used` by exact `(w, sym)`.
    if nfreq[n_used - 1] >= (u64::MAX >> 8) {
        let mut order: [(u64, u8); MAX_SYMBOLS] = [(0, 0); MAX_SYMBOLS];
        for i in 0..n_used {
            order[i] = (nfreq[i], (keys[i] & 0xFF) as u8);
        }
        order[..n_used].sort_unstable();
        for i in 0..n_used {
            nfreq[i] = order[i].0;
            keys[i] = (order[i].0.min(u64::MAX >> 8) << 8) | u64::from(order[i].1);
        }
    }

    let mut leaf_head = 0usize;
    let mut int_head = n_used;
    let mut next_int = n_used;
    for _ in 0..(n_used - 1) {
        let first = if leaf_head < n_used
            && (int_head == next_int || nfreq[leaf_head] <= nfreq[int_head])
        {
            let idx = leaf_head;
            leaf_head += 1;
            idx
        } else {
            let idx = int_head;
            int_head += 1;
            idx
        };
        let second = if leaf_head < n_used
            && (int_head == next_int || nfreq[leaf_head] <= nfreq[int_head])
        {
            let idx = leaf_head;
            leaf_head += 1;
            idx
        } else {
            let idx = int_head;
            int_head += 1;
            idx
        };
        nfreq[next_int] = nfreq[first].saturating_add(nfreq[second]);
        parent[first] = next_int as u16;
        parent[second] = next_int as u16;
        next_int += 1;
    }

    let root = next_int - 1;
    let mut depth = [0u8; MAX_SYMBOLS * 2];
    depth[root] = 0;
    for i in (0..root).rev() {
        depth[i] = depth[usize::from(parent[i])].saturating_add(1);
    }

    let mut leaf_lens = [0u8; MAX_SYMBOLS];
    let mut needs_clamp = false;
    for i in 0..n_used {
        let d = depth[i].max(1);
        leaf_lens[i] = d;
        needs_clamp |= d > max_depth;
    }

    if needs_clamp {
        clamp_kraft_lengths_presorted(
            &mut keys[..n_used],
            &nfreq[..n_used],
            &mut leaf_lens[..n_used],
            max_depth,
        );
    }

    let mut sym_count = [0usize; MAX_TREE_DEPTH as usize + 1];
    let mut max_len = 0usize;
    for i in 0..n_used {
        let sym = (keys[i] & 0xFF) as usize;
        let len = leaf_lens[i];
        let l = usize::from(len);
        code_lens[sym] = len;
        sym_count[l] += 1;
        if l > max_len {
            max_len = l;
        }
    }
    (sym_count, max_len)
}

/// Reverses contiguous equal-weight runs in `(keys, weights, lens)` in `O(n)` time, converting
/// `(w asc, sym asc)` into `(w asc, sym desc)` (so reversing the whole slice yields
/// `(w desc, sym asc)`!) without calling `sort_unstable_by_key`.
#[inline]
fn reverse_equal_weight_runs(keys: &mut [u64], weights: &[u64], lens: &mut [u8]) {
    let n = keys.len();
    let mut i = 0usize;
    while i < n {
        let w = weights[i];
        let mut j = i + 1;
        while j < n && weights[j] == w {
            j += 1;
        }
        if j - i > 1 {
            keys[i..j].reverse();
            lens[i..j].reverse();
        }
        i = j;
    }
}

/// Clamps pre-sorted leaves (`(w asc, sym asc)`) to `<= max_len` in `O(n)` without re-sorting,
/// producing the **exact** same per-symbol code lengths as sorting by `(w, Reverse(sym))` for
/// lengthening and `(Reverse(w), sym)` for shortening.
fn clamp_kraft_lengths_presorted(keys: &mut [u64], weights: &[u64], lens: &mut [u8], max_len: u8) {
    let scale = 1i64 << max_len;
    let mut kraft = 0i64;
    for len in lens.iter_mut() {
        if *len > max_len {
            *len = max_len;
        }
        kraft += 1i64 << (max_len - *len);
    }
    let mut flipped_ties = false;
    if kraft > scale {
        // Flip equal-weight runs once so `(w asc, sym asc)` becomes `(w asc, sym desc)`.
        reverse_equal_weight_runs(keys, weights, lens);
        flipped_ties = true;
        while kraft > scale {
            for len in lens.iter_mut() {
                if kraft <= scale {
                    break;
                }
                if *len < max_len {
                    let old_w = 1i64 << (max_len - *len);
                    *len += 1;
                    let new_w = 1i64 << (max_len - *len);
                    kraft -= old_w - new_w;
                }
            }
        }
    }
    if kraft < scale {
        // Iterating `(w asc, sym desc)` in reverse visits `(w desc, sym asc)` directly!
        if !flipped_ties {
            reverse_equal_weight_runs(keys, weights, lens);
        }
        let mut changed = true;
        while kraft < scale && changed {
            changed = false;
            for len in lens.iter_mut().rev() {
                if *len > 1 {
                    let delta = 1i64 << (max_len - *len);
                    if kraft + delta <= scale {
                        *len -= 1;
                        kraft += delta;
                        changed = true;
                    }
                }
            }
        }
    }
    debug_assert_eq!(kraft, scale);
}

/// Restructures Huffman code lengths into a tree maximizing `2^D` flat subtrees (`D in 2..=8`)
/// without changing any symbol's code length (`pivco-huffman`'s `PIVCO_TREE_MODE_OPTIMIZED`).
///
/// For each length `L`, the symbol count `c_L` is decomposed by its binary set bits high-to-low:
/// - bits `2..=8` form `D = bit` complete subtrees rooted at `L - bit`,
/// - bit `1` forms a `D = 1` sibling pair rooted at `L - 1`,
/// - bit `0` forms a singleton leaf at depth `L`.
///
/// Chunks are bucketed by root depth `0..=MAX_TREE_DEPTH` (preserving `L` asc and larger-bit-first
/// within ties so lone leaves always land on left children) and paired bottom-up in `O(chunks)`
/// time with zero heap allocations.
fn build_flat_aware_from_code_lens(
    code_lens: &[u8; MAX_SYMBOLS],
    sym_count: &[usize; MAX_TREE_DEPTH as usize + 1],
    max_len: usize,
    arena: &mut RawNodeArena,
) -> u16 {
    let mut per_len_start = [0usize; MAX_TREE_DEPTH as usize + 2];
    let mut cursor = [0usize; MAX_TREE_DEPTH as usize + 2];
    let mut acc = 0usize;
    for len in 1..=max_len {
        per_len_start[len] = acc;
        cursor[len] = acc;
        acc += sym_count[len];
    }
    per_len_start[max_len + 1] = acc;
    for (sym, &len) in code_lens.iter().enumerate() {
        if len > 0 {
            let len_usize = usize::from(len);
            arena.complete_syms[cursor[len_usize]] = sym as u8;
            cursor[len_usize] += 1;
        }
    }

    // At most `55` set-bit chunks exist across all `11` lengths, so no depth bucket can ever
    // exceed `64` entries (`1.5 KiB` stack vs `6 KiB` for `[u16; 256] * 12`).
    let mut buckets = [[0u16; 64]; MAX_TREE_DEPTH as usize + 1];
    let mut bucket_len = [0usize; MAX_TREE_DEPTH as usize + 1];
    for len in 1..=max_len {
        let count = sym_count[len];
        if count == 0 {
            continue;
        }
        let mut cur = per_len_start[len];
        for bit in (0..=usize::from(MAX_TREE_DEPTH)).rev() {
            if (count & (1usize << bit)) == 0 {
                continue;
            }
            if bit > usize::from(MAX_FLAT_DEPTH) {
                let chunk_bits = usize::from(MAX_FLAT_DEPTH);
                let chunk_syms = 1usize << chunk_bits;
                let num_subchunks = 1usize << (bit - chunk_bits);
                let d = len - chunk_bits;
                for _ in 0..num_subchunks {
                    let node = arena.push_complete(cur as u16, chunk_bits as u8);
                    buckets[d][bucket_len[d]] = node;
                    bucket_len[d] += 1;
                    cur += chunk_syms;
                }
            } else if bit == 0 {
                let sym = arena.complete_syms[cur];
                let node = arena.push_leaf(sym);
                buckets[len][bucket_len[len]] = node;
                bucket_len[len] += 1;
                cur += 1;
            } else {
                let n_syms = 1usize << bit;
                let d = len - bit;
                let node = arena.push_complete(cur as u16, bit as u8);
                buckets[d][bucket_len[d]] = node;
                bucket_len[d] += 1;
                cur += n_syms;
            }
        }
    }

    // Bottom-up level-by-level pairing: Kraft completeness guarantees `bucket_len[d]` is even at
    // every depth `d >= 1`, and appending merged pairs to `buckets[d - 1]` matches stable-sort
    // insertion order identically.
    for d in (1..=max_len).rev() {
        let n_d = bucket_len[d];
        debug_assert!(n_d.is_multiple_of(2));
        let mut k = 0usize;
        while k + 1 < n_d {
            let merged = arena.push_branch(buckets[d][k], buckets[d][k + 1]);
            buckets[d - 1][bucket_len[d - 1]] = merged;
            bucket_len[d - 1] += 1;
            k += 2;
        }
    }
    debug_assert_eq!(bucket_len[0], 1);
    buckets[0][0]
}

trait DpWeight: Copy + Ord {
    const ZERO: Self;
    const MAX: Self;
    fn from_u64(v: u64) -> Self;
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
}

impl DpWeight for u32 {
    const ZERO: Self = 0;
    const MAX: Self = Self::MAX;

    #[inline]
    fn from_u64(v: u64) -> Self {
        v as Self
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
}

impl DpWeight for u64 {
    const ZERO: Self = 0;
    const MAX: Self = Self::MAX;

    #[inline]
    fn from_u64(v: u64) -> Self {
        v
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.saturating_add(rhs)
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
}

impl DpWeight for u128 {
    const ZERO: Self = 0;
    const MAX: Self = Self::MAX;

    #[inline]
    fn from_u64(v: u64) -> Self {
        Self::from(v)
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.saturating_add(rhs)
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
}

#[inline]
fn uninit_vec<T>(len: usize) -> Vec<MaybeUninit<T>> {
    let mut v = Vec::with_capacity(len);
    // SAFETY: Elements are `MaybeUninit<T>`, which requires no initialization.
    unsafe { v.set_len(len) };
    v
}

/// Builds an exact length-limited (`<= max_depth`) optimal alphabetic binary tree (`sym` strictly
/// increasing left-to-right), minimizing expected code length `sum(w_i * depth_i)` so
/// `< const` / `<= const` / `> const` / `>= const` predicates evaluate directly on the tree.
///
/// Uses a two-stage anti-diagonal Knuth-Yao dynamic program:
/// 1. Unconstrained `O(n^2)` Knuth-Yao optimal alphabetic DP with anti-diagonal traversal (zero
///    loop-carried dependency across `i`) and branchless 2-split peel. If the unconstrained
///    optimum already satisfies `depth <= max_depth`, it is globally optimal and returned directly.
/// 2. Otherwise, exact height-limited Knuth-Yao DP (`D = max_depth`), exploiting the quadrangle
///    inequality at heights `2..=D - 2` and `O(n log n)` monotone divide-and-conquer on the
///    prefix/suffix rows at height `D - 1`.
fn build_order_preserving_raw(
    active_sorted: &[(u8, u64)],
    max_depth: u8,
    arena: &mut RawNodeArena,
) -> u16 {
    let n = active_sorted.len();
    debug_assert!((1..=MAX_SYMBOLS).contains(&n));
    if n == 1 {
        return arena.push_leaf(active_sorted[0].0);
    }
    if n == 2 {
        let left = arena.push_leaf(active_sorted[0].0);
        let right = arena.push_leaf(active_sorted[1].0);
        return arena.push_branch(left, right);
    }

    let mut min_w = u64::MAX;
    let mut max_w = 0u64;
    let mut total_u128 = 0u128;
    for &(_, raw_w) in active_sorted {
        let w = raw_w.max(1);
        if w < min_w {
            min_w = w;
        }
        if w > max_w {
            max_w = w;
        }
        total_u128 += u128::from(w);
    }

    // Exact global optimality shortcuts:
    // 1. Power-of-two alphabet (`n = 2^k`) with `2 * min_w >= max_w`: no sibling pair at depth
    //    `>= k + 1` can beat any leaf at depth `<= k - 1` (`w_c - (w_a + w_b) <= max_w - 2*min_w <= 0`),
    //    so uniform depth `k` (`<= max_depth`) is globally optimal among ALL binary trees.
    if n.is_power_of_two() && min_w.saturating_mul(2) >= max_w {
        for (slot, &(sym, _)) in arena.complete_syms[..n].iter_mut().zip(active_sorted) {
            *slot = sym;
        }
        return arena.push_complete(0, n.trailing_zeros() as u8);
    }
    // 2. Identical weights (`min_w == max_w`) for arbitrary `n`: `build_uniform_alphabetic`
    //    reproduces Knuth-Yao's exact smallest-split tie-breaking in `O(n)`.
    if min_w == max_w {
        return build_uniform_alphabetic(active_sorted, arena);
    }

    // Unconstrained depth is at most `n - 1 < 256`, so total weighted path length is `< 256 * total`
    // and summing two subproblems is `< 512 * total`. Use `u32` (4 B/cell) up to `total <= 8,388,607`.
    if total_u128 <= u128::from(u32::MAX / 512) {
        build_optimal_alphabetic_dp::<u32>(active_sorted, max_depth, arena)
    } else if total_u128 <= u128::from(u64::MAX / 512) {
        build_optimal_alphabetic_dp::<u64>(active_sorted, max_depth, arena)
    } else {
        build_optimal_alphabetic_dp::<u128>(active_sorted, max_depth, arena)
    }
}

/// Exact `O(n)` optimal alphabetic tree when all active weights are equal (`min_w == max_w`):
/// achieves the global information-theoretic minimum `w * (n * floor(log2 n) + 2 * (n - 2^floor(log2 n)))`
/// at depth `<= ceil(log2 n) <= max_depth`, breaking ties towards the smallest split index
/// `left_len = (n - 2^k).max(2^{k-1})` identically to Knuth-Yao DP.
fn build_uniform_alphabetic(active_sorted: &[(u8, u64)], arena: &mut RawNodeArena) -> u16 {
    let n = active_sorted.len();
    if n == 1 {
        return arena.push_leaf(active_sorted[0].0);
    }
    if n == 2 {
        let l = arena.push_leaf(active_sorted[0].0);
        let r = arena.push_leaf(active_sorted[1].0);
        return arena.push_branch(l, r);
    }
    let left_len = if n.is_power_of_two() {
        n >> 1
    } else {
        let hi_pow2 = n.next_power_of_two() >> 1;
        (n - hi_pow2).max(hi_pow2 >> 1)
    };
    let left = build_uniform_alphabetic(&active_sorted[..left_len], arena);
    let right = build_uniform_alphabetic(&active_sorted[left_len..], arena);
    arena.push_branch(left, right)
}

/// Evaluates `min_{split in lo..=hi} (dp_row[split] + dp_col[split + 1])` (breaking ties towards
/// smaller `split`) with a branchless 2-split peel so `|lo..=hi| in {1, 2}` (~88% of cells) takes
/// zero conditional branches.
///
/// # Safety
/// `lo <= hi`, `dp_row[lo..=hi]` must be initialized, and `dp_col[lo + 1..=hi + 1]` must be initialized.
#[inline]
unsafe fn min_split_peeled<W: DpWeight>(
    dp_row: &[MaybeUninit<W>],
    dp_col: &[MaybeUninit<W>],
    lo: usize,
    hi: usize,
) -> (W, usize) {
    debug_assert!(lo <= hi);
    let mut best_cost = unsafe {
        dp_row
            .get_unchecked(lo)
            .assume_init()
            .add(dp_col.get_unchecked(lo + 1).assume_init())
    };
    let mut best_k = lo;
    let s1 = (lo + 1).min(hi);
    let c1 = unsafe {
        dp_row
            .get_unchecked(s1)
            .assume_init()
            .add(dp_col.get_unchecked(s1 + 1).assume_init())
    };
    if c1 < best_cost {
        best_cost = c1;
        best_k = s1;
    }
    if lo + 2 <= hi {
        for split in (lo + 2)..=hi {
            let cost = unsafe {
                dp_row
                    .get_unchecked(split)
                    .assume_init()
                    .add(dp_col.get_unchecked(split + 1).assume_init())
            };
            if cost < best_cost {
                best_cost = cost;
                best_k = split;
            }
        }
    }
    (best_cost, best_k)
}

const MAX_SMALL_SYMS: usize = 64;
const MAX_SMALL_TRI_CELLS: usize = (MAX_SMALL_SYMS * (MAX_SMALL_SYMS + 1)) / 2;

#[inline]
fn build_tri_row_bases(n_syms: usize) -> [usize; MAX_SYMBOLS] {
    let mut bases = [0usize; MAX_SYMBOLS];
    let mut cursor = 0usize;
    for (i, slot) in bases.iter_mut().enumerate().take(n_syms) {
        *slot = cursor - i;
        cursor += n_syms - i;
    }
    bases
}

#[inline]
fn build_tri_col_offsets(n_syms: usize) -> [usize; MAX_SYMBOLS] {
    let mut cols = [0usize; MAX_SYMBOLS];
    let mut cursor = 0usize;
    for (j, slot) in cols.iter_mut().enumerate().take(n_syms) {
        *slot = cursor;
        cursor += j + 1;
    }
    cols
}

/// Stage 1 unconstrained `O(n^2)` anti-diagonal Knuth-Yao DP over packed upper-triangular
/// row-major `dp` and column-major `dp_col` (`32,896` cells each at `n = 256` = `257 KiB` total
/// for `u32`, eliminating both 1024B L1D set aliasing and macOS's `1 MiB` `vm_allocate` threshold).
///
/// Traversing by anti-diagonal `d = j - i` eliminates the serial `opt[i + 1, j] -> opt[i, j]`
/// store-to-load forwarding chain across `i`, while `min_split_peeled` handles `|lo..=hi| in {1, 2}`
/// branchlessly.
fn run_stage1_alphabetic_dp<W: DpWeight>(
    prefix: &[W],
    n_syms: usize,
    row_base: &[usize; MAX_SYMBOLS],
    col_off: &[usize; MAX_SYMBOLS],
    dp: &mut [MaybeUninit<W>],
    dp_col: &mut [MaybeUninit<W>],
    opt: &mut [MaybeUninit<u8>],
) {
    for i in 0..n_syms {
        dp[row_base[i] + i].write(W::ZERO);
        dp_col[col_off[i] + i].write(W::ZERO);
    }
    for i in 0..(n_syms - 1) {
        let w2 = prefix[i + 2].sub(prefix[i]);
        dp[row_base[i] + (i + 1)].write(w2);
        dp_col[col_off[i + 1] + i].write(w2);
        opt[row_base[i] + (i + 1)].write(i as u8);
    }

    for d in 2..n_syms {
        for i in 0..(n_syms - d) {
            let j = i + d;
            let rb_i = row_base[i];
            let co_j = col_off[j];
            // SAFETY: `(i, j - 1)` and `(i + 1, j)` lie on anti-diagonal `d - 1`, written above.
            let lo = usize::from(unsafe { opt.get_unchecked(rb_i + (j - 1)).assume_init() });
            let hi = usize::from(unsafe { opt.get_unchecked(row_base[i + 1] + j).assume_init() })
                .min(j - 1)
                .max(lo);
            // SAFETY: Every `split in lo..=hi` has `split - i < d` and `j - (split + 1) < d`.
            let (best_cost, best_k) =
                unsafe { min_split_peeled(&dp[rb_i..], &dp_col[co_j..], lo, hi) };
            let total = prefix[j + 1].sub(prefix[i]).add(best_cost);
            dp[rb_i + j].write(total);
            dp_col[co_j + i].write(total);
            opt[rb_i + j].write(best_k as u8);
        }
    }
}

/// Divide-and-conquer monotone optima for prefix intervals `(0, j)` (`j in j_lo..=j_hi`, `j >= 2`)
/// at `height = max_depth - 1`.
#[expect(clippy::too_many_arguments)]
fn dc_prefix_row<W: DpWeight>(
    prefix: &[W],
    dp_prev_row0: &[MaybeUninit<W>],
    dp_prev_col: &[MaybeUninit<W>],
    col_off: &[usize; MAX_SYMBOLS],
    max_child: usize,
    j_lo: usize,
    j_hi: usize,
    k_lo: usize,
    k_hi: usize,
    dp_prefix: &mut [W; MAX_SYMBOLS],
    opt_prefix: &mut [u8; MAX_SYMBOLS],
) {
    if j_lo > j_hi {
        return;
    }
    let j_mid = usize::midpoint(j_lo, j_hi);
    let lo = k_lo.max(j_mid.saturating_sub(max_child));
    let hi = k_hi.min(j_mid - 1).min(max_child - 1).max(lo);
    // SAFETY: `lo..=hi` lies inside the feasible band (`<= max_child`) initialized in `dp_prev`.
    let (best_cost, best_k) =
        unsafe { min_split_peeled(dp_prev_row0, &dp_prev_col[col_off[j_mid]..], lo, hi) };
    dp_prefix[j_mid] = prefix[j_mid + 1].sub(prefix[0]).add(best_cost);
    opt_prefix[j_mid] = best_k as u8;

    if j_mid > j_lo {
        dc_prefix_row(
            prefix,
            dp_prev_row0,
            dp_prev_col,
            col_off,
            max_child,
            j_lo,
            j_mid - 1,
            k_lo,
            best_k,
            dp_prefix,
            opt_prefix,
        );
    }
    if j_mid < j_hi {
        dc_prefix_row(
            prefix,
            dp_prev_row0,
            dp_prev_col,
            col_off,
            max_child,
            j_mid + 1,
            j_hi,
            best_k,
            k_hi,
            dp_prefix,
            opt_prefix,
        );
    }
}

/// Divide-and-conquer monotone optima for suffix intervals `(i, n_syms - 1)` (`i in i_lo..=i_hi`,
/// `i <= n_syms - 3`) at `height = max_depth - 1`.
#[expect(clippy::too_many_arguments)]
fn dc_suffix_col<W: DpWeight>(
    prefix: &[W],
    dp_prev: &[MaybeUninit<W>],
    dp_prev_last_col: &[MaybeUninit<W>],
    row_base: &[usize; MAX_SYMBOLS],
    n_syms: usize,
    max_child: usize,
    i_lo: usize,
    i_hi: usize,
    k_lo: usize,
    k_hi: usize,
    dp_suffix: &mut [W; MAX_SYMBOLS],
    opt_suffix: &mut [u8; MAX_SYMBOLS],
) {
    if i_lo > i_hi {
        return;
    }
    let last = n_syms - 1;
    let i_mid = usize::midpoint(i_lo, i_hi);
    let lo = k_lo.max(i_mid).max(last.saturating_sub(max_child));
    let hi = k_hi.min(last - 1).min(i_mid + max_child - 1).max(lo);
    // SAFETY: `lo..=hi` lies inside the feasible band (`<= max_child`) initialized in `dp_prev`.
    let (best_cost, best_k) =
        unsafe { min_split_peeled(&dp_prev[row_base[i_mid]..], dp_prev_last_col, lo, hi) };
    dp_suffix[i_mid] = prefix[n_syms].sub(prefix[i_mid]).add(best_cost);
    opt_suffix[i_mid] = best_k as u8;

    if i_mid > i_lo {
        dc_suffix_col(
            prefix,
            dp_prev,
            dp_prev_last_col,
            row_base,
            n_syms,
            max_child,
            i_lo,
            i_mid - 1,
            k_lo,
            best_k,
            dp_suffix,
            opt_suffix,
        );
    }
    if i_mid < i_hi {
        dc_suffix_col(
            prefix,
            dp_prev,
            dp_prev_last_col,
            row_base,
            n_syms,
            max_child,
            i_mid + 1,
            i_hi,
            best_k,
            k_hi,
            dp_suffix,
            opt_suffix,
        );
    }
}

fn build_optimal_alphabetic_dp<W: DpWeight>(
    active_sorted: &[(u8, u64)],
    max_depth: u8,
    arena: &mut RawNodeArena,
) -> u16 {
    let n_syms = active_sorted.len();
    debug_assert!(n_syms >= 3 && max_depth >= 2);
    let tri_len = (n_syms * (n_syms + 1)) / 2;
    let row_base = build_tri_row_bases(n_syms);
    let col_off = build_tri_col_offsets(n_syms);
    let mut prefix = [W::ZERO; MAX_SYMBOLS + 1];
    let mut acc = W::ZERO;
    for (idx, &(_, w)) in active_sorted.iter().enumerate() {
        acc = acc.add(W::from_u64(w.max(1)));
        prefix[idx + 1] = acc;
    }

    // Stage 1: unconstrained O(n^2) anti-diagonal packed upper-triangular DP.
    // Keep `n_syms <= 64` (`2,080` cells = `18 KiB` for `u32`) on the stack; for larger alphabets
    // allocate `2 * tri_len` (`<= 257 KiB` for `u32`, well inside thread-local magazine cache with
    // zero `vm_allocate` syscalls or page faults) and reuse it directly as Stage 2's `prev_half`.
    let mut prev_buf: Vec<MaybeUninit<W>> = Vec::new();
    // Stage 2 alone is exact (its feasible set holds every tree of height `<= max_depth`), so
    // Stage 1 is only a shortcut. Once `n_syms > 2^(max_depth - 2)`, a non-near-uniform input
    // (near-uniform ones took the `O(n)` shortcuts above) virtually never has an unconstrained
    // optimum that shallow, so Stage 1 would be wasted work.
    let try_stage1 = n_syms <= (1usize << (max_depth - 2));
    if try_stage1 && n_syms <= MAX_SMALL_SYMS {
        let mut dp_s = [MaybeUninit::<W>::uninit(); MAX_SMALL_TRI_CELLS];
        let mut dp_col_s = [MaybeUninit::<W>::uninit(); MAX_SMALL_TRI_CELLS];
        let mut opt_s = [MaybeUninit::<u8>::uninit(); MAX_SMALL_TRI_CELLS];
        run_stage1_alphabetic_dp(
            &prefix[..=n_syms],
            n_syms,
            &row_base,
            &col_off,
            &mut dp_s[..tri_len],
            &mut dp_col_s[..tri_len],
            &mut opt_s[..tri_len],
        );
        if unconstrained_max_depth(&opt_s[..tri_len], &row_base, 0, n_syms - 1) <= max_depth {
            return reconstruct_unconstrained(
                active_sorted,
                &opt_s[..tri_len],
                &row_base,
                0,
                n_syms - 1,
                arena,
            );
        }
    } else if try_stage1 {
        prev_buf = uninit_vec::<W>(2 * tri_len);
        let mut opt = uninit_vec::<u8>(tri_len);
        let (dp, dp_col) = prev_buf.split_at_mut(tri_len);
        run_stage1_alphabetic_dp(
            &prefix[..=n_syms],
            n_syms,
            &row_base,
            &col_off,
            dp,
            dp_col,
            &mut opt,
        );
        if unconstrained_max_depth(&opt, &row_base, 0, n_syms - 1) <= max_depth {
            return reconstruct_unconstrained(active_sorted, &opt, &row_base, 0, n_syms - 1, arena);
        }
    }

    // Stage 2: exact height-limited packed upper-triangular DP (`2 * 257 KiB`, each `< 512 KiB`
    // magazine threshold so neither buffer triggers `MALLOC_LARGE` `vm_allocate`).
    if prev_buf.is_empty() {
        prev_buf = uninit_vec::<W>(2 * tri_len);
    }
    let mut curr_buf = uninit_vec::<W>(2 * tri_len);
    let (mut dp_prev, mut dp_prev_col) = prev_buf.split_at_mut(tri_len);
    let (mut dp_curr, mut dp_curr_col) = curr_buf.split_at_mut(tri_len);

    for i in 0..n_syms {
        dp_prev[row_base[i] + i].write(W::ZERO);
        dp_prev_col[col_off[i] + i].write(W::ZERO);
        dp_curr[row_base[i] + i].write(W::ZERO);
        dp_curr_col[col_off[i] + i].write(W::ZERO);
    }
    for i in 0..(n_syms - 1) {
        let val = prefix[i + 2].sub(prefix[i]);
        dp_prev[row_base[i] + (i + 1)].write(val);
        dp_prev_col[col_off[i + 1] + i].write(val);
        dp_curr[row_base[i] + (i + 1)].write(val);
        dp_curr_col[col_off[i + 1] + i].write(val);
    }

    let md = usize::from(max_depth);
    let full_tables = md.saturating_sub(3);
    let mut opt_buf = uninit_vec::<u8>(full_tables * tri_len);

    // Heights `2 ..= max_depth - 2`: anti-diagonal band DP over packed upper triangles.
    for height in 2..md.saturating_sub(1) {
        let max_child = 1usize << (height - 1);
        let max_len_h = (1usize << height).min(n_syms);
        let opt_h = &mut opt_buf[(height - 2) * tri_len..(height - 1) * tri_len];

        for i in 0..(n_syms - 1) {
            opt_h[row_base[i] + (i + 1)].write(i as u8);
        }

        for d in 2..max_len_h {
            for i in 0..(n_syms - d) {
                let j = i + d;
                let rb_i = row_base[i];
                let co_j = col_off[j];
                let feas_lo = i.max(j.saturating_sub(max_child));
                let feas_hi = (j - 1).min(i + max_child - 1);
                // SAFETY: `(i, j - 1)` and `(i + 1, j)` lie on anti-diagonal `d - 1`, written above.
                let lo = usize::from(unsafe { opt_h.get_unchecked(rb_i + (j - 1)).assume_init() })
                    .max(feas_lo);
                let hi =
                    usize::from(unsafe { opt_h.get_unchecked(row_base[i + 1] + j).assume_init() })
                        .min(feas_hi)
                        .max(lo);
                // SAFETY: Every `split in lo..=hi` has child lengths `<= max_child`, written in `dp_prev`.
                let (best_cost, best_k) =
                    unsafe { min_split_peeled(&dp_prev[rb_i..], &dp_prev_col[co_j..], lo, hi) };
                let total = prefix[j + 1].sub(prefix[i]).add(best_cost);
                dp_curr[rb_i + j].write(total);
                dp_curr_col[co_j + i].write(total);
                opt_h[rb_i + j].write(best_k as u8);
            }
        }

        core::mem::swap(&mut dp_prev, &mut dp_curr);
        core::mem::swap(&mut dp_prev_col, &mut dp_curr_col);
    }

    // Height `max_depth - 1`: compute prefix `(0, split)` and suffix `(split + 1, n_syms - 1)`
    // in `O(n log n)` via monotone D&C.
    let root_max_child = 1usize << (md - 1);
    let root_feas_lo = (n_syms - 1).saturating_sub(root_max_child);
    let root_feas_hi = (n_syms - 2).min(root_max_child - 1);

    let mut dp_prefix = [W::ZERO; MAX_SYMBOLS];
    let mut opt_prefix = [0u8; MAX_SYMBOLS];
    let mut dp_suffix = [W::ZERO; MAX_SYMBOLS];
    let mut opt_suffix = [0u8; MAX_SYMBOLS];

    dp_prefix[0] = W::ZERO;
    dp_prefix[1] = prefix[2].sub(prefix[0]);
    dp_suffix[n_syms - 1] = W::ZERO;
    dp_suffix[n_syms - 2] = prefix[n_syms].sub(prefix[n_syms - 2]);

    if md >= 3 {
        let sub_max_child = 1usize << (md - 2);
        let j_lo = root_feas_lo.max(2);
        if j_lo <= root_feas_hi {
            dc_prefix_row(
                &prefix[..=n_syms],
                &dp_prev[..n_syms],
                dp_prev_col,
                &col_off,
                sub_max_child,
                j_lo,
                root_feas_hi,
                0,
                sub_max_child - 1,
                &mut dp_prefix,
                &mut opt_prefix,
            );
        }
        let i_lo = root_feas_lo + 1;
        let i_hi = (root_feas_hi + 1).min(n_syms.saturating_sub(3));
        if i_lo <= i_hi {
            dc_suffix_col(
                &prefix[..=n_syms],
                dp_prev,
                &dp_prev_col[col_off[n_syms - 1]..],
                &row_base,
                n_syms,
                sub_max_child,
                i_lo,
                i_hi,
                (n_syms - 1).saturating_sub(sub_max_child),
                n_syms - 2,
                &mut dp_suffix,
                &mut opt_suffix,
            );
        }
    }

    let mut best_cost = W::MAX;
    let mut root_k = root_feas_lo;
    for split in root_feas_lo..=root_feas_hi {
        let cost = dp_prefix[split].add(dp_suffix[split + 1]);
        if cost < best_cost {
            best_cost = cost;
            root_k = split;
        }
    }

    let left = if root_k == 0 {
        arena.push_leaf(active_sorted[0].0)
    } else if root_k == 1 {
        let l = arena.push_leaf(active_sorted[0].0);
        let r = arena.push_leaf(active_sorted[1].0);
        arena.push_branch(l, r)
    } else {
        let lk = usize::from(opt_prefix[root_k]);
        let l = reconstruct_limited(
            active_sorted,
            &opt_buf,
            &row_base,
            tri_len,
            0,
            lk,
            max_depth - 2,
            arena,
        );
        let r = reconstruct_limited(
            active_sorted,
            &opt_buf,
            &row_base,
            tri_len,
            lk + 1,
            root_k,
            max_depth - 2,
            arena,
        );
        arena.push_branch(l, r)
    };

    let r_start = root_k + 1;
    let right = if r_start == n_syms - 1 {
        arena.push_leaf(active_sorted[n_syms - 1].0)
    } else if r_start == n_syms - 2 {
        let l = arena.push_leaf(active_sorted[n_syms - 2].0);
        let r = arena.push_leaf(active_sorted[n_syms - 1].0);
        arena.push_branch(l, r)
    } else {
        let rk = usize::from(opt_suffix[r_start]);
        let l = reconstruct_limited(
            active_sorted,
            &opt_buf,
            &row_base,
            tri_len,
            r_start,
            rk,
            max_depth - 2,
            arena,
        );
        let r = reconstruct_limited(
            active_sorted,
            &opt_buf,
            &row_base,
            tri_len,
            rk + 1,
            n_syms - 1,
            max_depth - 2,
            arena,
        );
        arena.push_branch(l, r)
    };

    arena.push_branch(left, right)
}

fn unconstrained_max_depth(
    opt: &[MaybeUninit<u8>],
    row_base: &[usize; MAX_SYMBOLS],
    lo: usize,
    hi: usize,
) -> u8 {
    if lo == hi {
        return 0;
    }
    // SAFETY: `lo < hi` was written by `run_stage1_alphabetic_dp`.
    let split = usize::from(unsafe { opt[row_base[lo] + hi].assume_init() });
    1 + unconstrained_max_depth(opt, row_base, lo, split).max(unconstrained_max_depth(
        opt,
        row_base,
        split + 1,
        hi,
    ))
}

fn reconstruct_unconstrained(
    active_sorted: &[(u8, u64)],
    opt: &[MaybeUninit<u8>],
    row_base: &[usize; MAX_SYMBOLS],
    lo: usize,
    hi: usize,
    arena: &mut RawNodeArena,
) -> u16 {
    if lo == hi {
        return arena.push_leaf(active_sorted[lo].0);
    }
    // SAFETY: `lo < hi` was written by `run_stage1_alphabetic_dp`.
    let split = usize::from(unsafe { opt[row_base[lo] + hi].assume_init() });
    let left = reconstruct_unconstrained(active_sorted, opt, row_base, lo, split, arena);
    let right = reconstruct_unconstrained(active_sorted, opt, row_base, split + 1, hi, arena);
    arena.push_branch(left, right)
}

#[expect(clippy::too_many_arguments)]
fn reconstruct_limited(
    active_sorted: &[(u8, u64)],
    opt_buf: &[MaybeUninit<u8>],
    row_base: &[usize; MAX_SYMBOLS],
    tri_len: usize,
    lo: usize,
    hi: usize,
    height: u8,
    arena: &mut RawNodeArena,
) -> u16 {
    if lo == hi {
        return arena.push_leaf(active_sorted[lo].0);
    }
    if hi == lo + 1 {
        let left = arena.push_leaf(active_sorted[lo].0);
        let right = arena.push_leaf(active_sorted[hi].0);
        return arena.push_branch(left, right);
    }
    debug_assert!(height >= 2);
    let table_off = (usize::from(height) - 2) * tri_len;
    // SAFETY: `(lo, hi)` (`hi - lo >= 2`) at `height in 2..=max_depth - 2` was written in Stage 2.
    let split = usize::from(unsafe { opt_buf[table_off + row_base[lo] + hi].assume_init() });
    let left = reconstruct_limited(
        active_sorted,
        opt_buf,
        row_base,
        tri_len,
        lo,
        split,
        height - 1,
        arena,
    );
    let right = reconstruct_limited(
        active_sorted,
        opt_buf,
        row_base,
        tri_len,
        split + 1,
        hi,
        height - 1,
        arena,
    );
    arena.push_branch(left, right)
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    #[test]
    fn parse_into_reuses_tree() -> Result<()> {
        let single = PivcoTree::from_bytes(&PivcoTree::single_symbol(9).to_bytes())?;
        let mut reused = PivcoTree::from_bytes(&[
            0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x01, 0x00, 0x02, 0x00, 0x03,
        ])?;
        reused.parse_into(&single.to_bytes(), MAX_SYMBOLS)?;
        assert_eq!(reused, single);
        assert!(reused.parse_into(&[0xff], MAX_SYMBOLS).is_err());
        assert_eq!(reused, PivcoTree::single_symbol(0));
        Ok(())
    }

    #[test]
    fn shifted_equal_length_run_forms_maximal_flat_chunk() -> Result<()> {
        // 1 symbol at depth 2 + 5 symbols at depth 3 + 2 symbols at depth 4
        // (Kraft sum: 1/4 + 5/8 + 2/16 = 1). Pure canonical code assignment fragments the 5
        // depth-3 symbols across the 01* / 10* / 11* boundaries with zero Flat(d=2) chunks;
        // set-bit decomposition must group 4 of them into one Flat(d=2) chunk plus 1 singleton.
        let mut counts = [0u64; MAX_SYMBOLS];
        counts[0] = 250; // len 2
        counts[1] = 130; // len 3
        counts[2] = 128; // len 3
        counts[3] = 126; // len 3
        counts[4] = 124; // len 3
        counts[5] = 122; // len 3
        counts[6] = 60; // len 4
        counts[7] = 60; // len 4

        let tree = PivcoTree::from_histogram(&counts, PivcoTreeMode::Huffman, true);
        let flat_depths: Vec<u8> = tree
            .nodes
            .iter()
            .filter_map(|n| match n {
                PivcoNode::Flat { depth, .. } => Some(*depth),
                _ => None,
            })
            .collect();
        assert_eq!(flat_depths, vec![2]);

        // Verify exact Huffman code lengths are preserved.
        let compiled_depths = tree.code_lens();
        assert_eq!(compiled_depths[0], 2);
        for &d in &compiled_depths[1..=5] {
            assert_eq!(d, 3);
        }
        assert_eq!(compiled_depths[6], 4);
        assert_eq!(compiled_depths[7], 4);

        // Verify lone leaves always sit on the left child in Huffman mode.
        for node in &tree.nodes {
            if let PivcoNode::Internal {
                left_child,
                right_child,
                ..
            } = node
            {
                assert!(
                    !(matches!(left_child, ChildSpec::Node(_))
                        && matches!(right_child, ChildSpec::Leaf(_))),
                    "unexpected LEAF_RIGHT internal node in Huffman mode: {node:?}"
                );
            }
        }

        let roundtrip = PivcoTree::from_bytes(&tree.to_bytes())?;
        assert_eq!(roundtrip, tree);
        Ok(())
    }

    #[test]
    fn multi_tier_shifted_runs_form_all_maximal_flat_chunks() -> Result<()> {
        // 1 sym at depth 2 (1/4) + 10 syms at depth 4 (10/16) + 4 syms at depth 5 (4/32) = 1.
        // c_4 = 10 = 8 + 2 -> Flat(d=3); c_5 = 4 -> Flat(d=2).
        let mut counts = [0u64; MAX_SYMBOLS];
        counts[0] = 2500;
        for slot in &mut counts[1..=10] {
            *slot = 625;
        }
        for slot in &mut counts[11..=14] {
            *slot = 312;
        }

        let tree = PivcoTree::from_histogram(&counts, PivcoTreeMode::Huffman, true);
        let mut flat_depths: Vec<u8> = tree
            .nodes
            .iter()
            .filter_map(|n| match n {
                PivcoNode::Flat { depth, .. } => Some(*depth),
                _ => None,
            })
            .collect();
        flat_depths.sort_unstable();
        assert_eq!(flat_depths, vec![2, 3]);

        let roundtrip = PivcoTree::from_bytes(&tree.to_bytes())?;
        assert_eq!(roundtrip, tree);
        Ok(())
    }

    #[test]
    fn large_uniform_alphabets_build_one_flat7_and_roundtrip() -> Result<()> {
        // 128 uniform symbols -> c_7 = 128 -> one Flat(d=7) subtree.
        let mut counts128 = [0u64; MAX_SYMBOLS];
        counts128[..128].fill(10);
        let tree128 = PivcoTree::from_histogram(&counts128, PivcoTreeMode::Huffman, true);
        let flat128: Vec<u8> = tree128
            .nodes
            .iter()
            .filter_map(|n| match n {
                PivcoNode::Flat { depth, .. } => Some(*depth),
                _ => None,
            })
            .collect();
        assert_eq!(flat128, vec![7]);
        assert_eq!(PivcoTree::from_bytes(&tree128.to_bytes())?, tree128);

        // Full 150 uniform symbols -> c_7 = 106 (64+32+8+2), c_8 = 44 (32+8+4).
        let mut counts150 = [0u64; MAX_SYMBOLS];
        counts150[..150].fill(10);
        let tree150 = PivcoTree::from_histogram(&counts150, PivcoTreeMode::Huffman, true);
        let mut flat150: Vec<u8> = tree150
            .nodes
            .iter()
            .filter_map(|n| match n {
                PivcoNode::Flat { depth, .. } => Some(*depth),
                _ => None,
            })
            .collect();
        flat150.sort_unstable();
        assert_eq!(flat150, vec![2, 3, 3, 5, 5, 6]);
        assert_eq!(PivcoTree::from_bytes(&tree150.to_bytes())?, tree150);

        // Exponentially skewed 40 symbols forcing length clamping to MAX_TREE_DEPTH = 11.
        let mut fib = [0u64; MAX_SYMBOLS];
        let mut a = 1u64;
        let mut b = 1u64;
        for slot in &mut fib[..40] {
            *slot = a;
            let next = a.saturating_add(b);
            a = b;
            b = next;
        }
        let tree_fib = PivcoTree::from_histogram(&fib, PivcoTreeMode::Huffman, true);
        let depths = tree_fib.code_lens();
        assert!(
            depths[..40]
                .iter()
                .all(|&d| (1..=MAX_TREE_DEPTH).contains(&d))
        );
        assert_eq!(PivcoTree::from_bytes(&tree_fib.to_bytes())?, tree_fib);
        Ok(())
    }
}
