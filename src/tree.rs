// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Wavelet-tree builders (`Huffman` and `OrderPreserving`) + maximal flat-subtree detection +
//! compact wire serialization for `vortex-pivco`.

#![expect(clippy::cast_possible_truncation)]

#[path = "tree_fast_op.rs"]
mod fast_op;
#[path = "tree_slot.rs"]
mod slot;

use alloc::vec::Vec;
use core::mem::MaybeUninit;

use crate::bytes::DEFAULT_BYTE_BLOCK_SIZE;
use crate::error::Result;
use crate::error::pivco_bail;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::error::pivco_err;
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
    if crate::simd::accumulate_histogram_simd(bytes, counts) {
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
        let _ = accumulate_4stripe_u32(bytes, &mut h);
        for i in 0..MAX_SYMBOLS {
            let sum =
                u64::from(h[0][i]) + u64::from(h[1][i]) + u64::from(h[2][i]) + u64::from(h[3][i]);
            counts[i] = counts[i].saturating_add(sum);
        }
        return;
    }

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
fn accumulate_4stripe_u32(bytes: &[u8], h: &mut [[u32; HIST_STRIDE]; 4]) -> usize {
    let mut eq_pairs = 0usize;
    let (blocks16, rem16) = bytes.as_chunks::<16>();
    for blk in blocks16 {
        let qw = blk.as_chunks::<8>().0;
        let w0 = u64::from_le_bytes(qw[0]);
        let w1 = u64::from_le_bytes(qw[1]);
        eq_pairs += usize::from(w0 == w1);
        // SAFETY: Every `(w >> shift) & 0xFF` is `< 256 < HIST_STRIDE`.
        unsafe {
            // Equal words contribute the same eight bytes twice. A repeated
            // four-byte pattern contributes once per stripe, four times.
            if w0 == w1 {
                if w0 as u32 == (w0 >> 32) as u32 {
                    *h[0].get_unchecked_mut((w0 & 0xFF) as usize) += 4;
                    *h[1].get_unchecked_mut(((w0 >> 8) & 0xFF) as usize) += 4;
                    *h[2].get_unchecked_mut(((w0 >> 16) & 0xFF) as usize) += 4;
                    *h[3].get_unchecked_mut(((w0 >> 24) & 0xFF) as usize) += 4;
                } else {
                    *h[0].get_unchecked_mut((w0 & 0xFF) as usize) += 2;
                    *h[1].get_unchecked_mut(((w0 >> 8) & 0xFF) as usize) += 2;
                    *h[2].get_unchecked_mut(((w0 >> 16) & 0xFF) as usize) += 2;
                    *h[3].get_unchecked_mut(((w0 >> 24) & 0xFF) as usize) += 2;
                    *h[0].get_unchecked_mut(((w0 >> 32) & 0xFF) as usize) += 2;
                    *h[1].get_unchecked_mut(((w0 >> 40) & 0xFF) as usize) += 2;
                    *h[2].get_unchecked_mut(((w0 >> 48) & 0xFF) as usize) += 2;
                    *h[3].get_unchecked_mut(((w0 >> 56) & 0xFF) as usize) += 2;
                }
            } else {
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
    }
    for &b in rem16 {
        h[0][usize::from(b)] += 1;
    }
    eq_pairs
}

/// Stratified byte histogram for tree planning WITHOUT patching unseen bytes: exact when
/// `bytes.len() <= 8_192`, otherwise samples `4 KiB` (`256 × 16 B`, uniformly strided across the
/// slice to defeat run-clustered data) into a compact 4-stripe `u16` table and scales non-zero
/// bins proportionally to `bytes.len()`. Returns the number of bytes actually counted
/// (`bytes.len()` when exact, `4_096` when sampled).
pub(crate) fn sample_histogram_unpatched(bytes: &[u8], counts: &mut [u64; MAX_SYMBOLS]) -> usize {
    const NUM_SLICES: usize = 256;
    const SLICE_LEN: usize = 16;
    counts.fill(0);
    if bytes.len() <= 8_192 {
        accumulate_histogram(bytes, counts);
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

/// Stratified quasi-random segment histogram sampler: partitions `bytes` (`>= 32_768` B) into
/// `128` (`>= 64 KiB`) or `64` (`32..64 KiB`) equal buckets and samples one `192`-byte slice per
/// bucket at a golden-ratio jittered offset.
///
/// First probes `8` evenly spaced `192`-byte slices (`1.5 KiB`); if `9..78` out of `96` 16-byte
/// pairs have `w0 == w1` (bimodal run-correlated data where `p * (1 - p)` run variance is high),
/// returns `None` immediately so the caller runs exact [`accumulate_histogram`]. Otherwise returns
/// `Some(active)` where `active` is the number of non-zero bins in `counts`.
pub(crate) fn sample_histogram_stratified(
    bytes: &[u8],
    counts: &mut [u64; MAX_SYMBOLS],
) -> Option<usize> {
    sample_histogram_stratified_impl(bytes, counts, 0)
}

/// Writer sampling keeps mixed-run inputs on the sampled path when the octant probe has
/// at most four symbols. Wider probes retain the exact-histogram fallback. The full sample,
/// unseen-symbol verification and tree-gain guard still apply in the writer.
pub(crate) fn sample_histogram_stratified_for_writer(
    bytes: &[u8],
    counts: &mut [u64; MAX_SYMBOLS],
) -> Option<usize> {
    sample_histogram_stratified_impl(bytes, counts, 4)
}

fn sample_histogram_stratified_impl(
    bytes: &[u8],
    counts: &mut [u64; MAX_SYMBOLS],
    max_probe_symbols: usize,
) -> Option<usize> {
    const SLICE_LEN: usize = 192;
    let seg_len = bytes.len();
    let num_slices = if seg_len >= 65_536 { 128usize } else { 64usize };
    let sample_bytes = (SLICE_LEN * num_slices) as u64;
    debug_assert!(seg_len >= num_slices * SLICE_LEN);

    let mut h = [[0u32; HIST_STRIDE]; 4];
    let bucket = seg_len / num_slices;
    let room = bucket - SLICE_LEN;
    let probe_step = num_slices / 8;

    let mut probe_offsets = [0usize; 8];
    for (oct, off) in probe_offsets.iter_mut().enumerate().skip(1) {
        let s = oct * probe_step;
        let jitter = ((s.wrapping_mul(0x9E37_79B9) >> 16) & 0xFFFF) * room / 65_536;
        *off = s * bucket + jitter;
    }
    // The full SIMD sampler builds its own histogram; this probe needs only
    // the initial alphabet and the exact repeated-word guard statistic.
    let fast_probe = crate::simd::probe_sample_symbols(bytes, &probe_offsets);
    let (probe_eq, symbols, n_symbols) = if let Some(probe) = fast_probe {
        probe
    } else {
        let mut eq = 0usize;
        for &off in &probe_offsets {
            eq += accumulate_4stripe_u32(&bytes[off..off + SLICE_LEN], &mut h);
        }
        let mut symbols = [0u8; 5];
        let mut n = 0usize;
        for i in 0..MAX_SYMBOLS {
            if h.iter().any(|stripe| stripe[i] != 0) {
                symbols[n] = i as u8;
                n += 1;
                if n == 5 {
                    break;
                }
            }
        }
        (eq, symbols, n)
    };
    if (9..78).contains(&probe_eq) && (max_probe_symbols == 0 || n_symbols > max_probe_symbols) {
        return None;
    }

    let mut offsets = [0usize; 128];
    for (s, off) in offsets.iter_mut().enumerate().take(num_slices - 1).skip(1) {
        let jitter = ((s.wrapping_mul(0x9E37_79B9) >> 16) & 0xFFFF) * room / 65_536;
        *off = s * bucket + jitter;
    }
    offsets[num_slices - 1] = seg_len - SLICE_LEN;
    let simd = crate::simd::accumulate_sampled_histogram_simd(
        bytes,
        &offsets[..num_slices],
        &symbols[..n_symbols],
        counts,
    );
    if !simd {
        // A SIMD probe skipped histogram updates. Reconstruct them only when
        // the complete sample actually needs the scalar fallback.
        if fast_probe.is_some() {
            for &off in &probe_offsets {
                let _ = accumulate_4stripe_u32(&bytes[off..off + SLICE_LEN], &mut h);
            }
        }

        for s in 1..(num_slices - 1) {
            if s.is_multiple_of(probe_step) {
                continue;
            }
            let off = offsets[s];
            let _ = accumulate_4stripe_u32(&bytes[off..off + SLICE_LEN], &mut h);
        }
        let _ = accumulate_4stripe_u32(&bytes[seg_len - SLICE_LEN..], &mut h);
    }

    let scale_num = seg_len as u64;
    let round = sample_bytes / 2;
    let mut active = 0usize;
    for i in 0..MAX_SYMBOLS {
        let sum = if simd {
            counts[i]
        } else {
            u64::from(h[0][i]) + u64::from(h[1][i]) + u64::from(h[2][i]) + u64::from(h[3][i])
        };
        if sum == 0 {
            counts[i] = 0;
        } else {
            counts[i] = ((sum.saturating_mul(scale_num) + round) / sample_bytes).max(1);
            active += 1;
        }
    }
    Some(active)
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
    /// Alphabetic binary tree (`max(left) < min(right)` at every node), enabling direct
    /// `<` / `<=` / `>` / `>=` range predicate pushdown on node bitmaps. Histogram constructors
    /// find the exact length-limited optimum. The byte encoder may use its bounded-cost planner.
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
    Flat { depth: u8, base_rank: u8 },
    /// Binary internal split over ranks `[lo_rank..hi_rank)` with split `pivot_rank`:
    /// `left` handles `< pivot_rank`, `right` handles `>= pivot_rank`.
    Internal {
        tree_depth: u8,
        pivot_rank: u8,
        left_child: ChildSpec,
        right_child: ChildSpec,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChildSpec {
    /// Child is a single leaf symbol.
    Leaf(u8),
    /// Child is `nodes[idx]` in the [`PivcoTree`].
    Node(u8),
}

/// Most nodes a tree can have: a tree over at most [`MAX_SYMBOLS`] leaves has at most
/// `MAX_SYMBOLS - 1` internal nodes, and flat subtrees only replace internal nodes.
pub(crate) const MAX_TREE_NODES: usize = MAX_SYMBOLS;
const _: () = assert!(MAX_TREE_NODES <= 256);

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
type UniformVec = InlineVec<Option<u8>, MAX_TREE_NODES>;

const EMPTY_NODE: PivcoNode = PivcoNode::SingleLeaf { sym: 0 };

/// How [`PivcoTree::write_to`] / [`PivcoTree::to_bytes`] encodes this tree on the wire.
///
/// Preserves exact `from_bytes` -> `to_bytes` byte roundtrips (whether the stream carried a
/// pre-order tree or a `0x0A` canonical-nibbles table) while letting built trees choose `0x0A`
/// whenever their shape is canonical flat-aware and `129` bytes is strictly shorter than pre-order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TreeWireEncoding {
    PreOrder,
    CanonicalNibbles,
}

/// Wire byte length of a [`TreeOpcode::CanonicalNibbles`] root (`1` opcode + `128` nibble bytes).
const CANONICAL_NIBBLES_WIRE_LEN: usize = 1 + TreeOpcode::CANONICAL_NIBBLES_BYTES;

const IDENTITY_RAMP: [u8; MAX_SYMBOLS] = {
    let mut r = [0u8; MAX_SYMBOLS];
    let mut i = 0;
    while i < MAX_SYMBOLS {
        r[i] = i as u8;
        i += 1;
    }
    r
};

/// Compiled chunk-level wavelet tree shared across all blocks in an encoded byte or integer stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PivcoTree {
    /// Derived property: `true` iff `rank_to_sym` is strictly increasing, enabling direct
    /// `<` / `<=` / `>` / `>=` spine predicate pushdown regardless of how the writer built the tree.
    pub(crate) is_order_preserving: bool,
    /// `true` iff all 256 byte values (`0..=255`) are leaves in this tree (`rank_to_sym.len() == 256`).
    pub(crate) has_all_256: bool,
    /// `true` iff the root is `Flat { depth: 8, base_rank: 0 }` with identity mapping `rank_to_sym[i] == i`.
    pub(crate) is_identity_flat8: bool,
    /// Wire encoding used by [`Self::write_to`] / [`Self::serialized_len`].
    pub(crate) wire_encoding: TreeWireEncoding,
    /// DFS pre-order execution nodes (`nodes[0]` is the root).
    pub(crate) nodes: NodeVec,
    /// Maps symbol `0..256` -> contiguous DFS leaf rank `0..num_leaves` (`0xFF` sentinel for absent symbols).
    pub(crate) sym_to_rank: [u8; MAX_SYMBOLS],
    /// Maps contiguous DFS leaf rank `0..num_leaves` -> symbol byte `0..=255`.
    pub(crate) rank_to_sym: RankVec,
    /// Maximum number of nested `Internal` nodes on any root-to-leaf path (`0` when root is
    /// `SingleLeaf` or `Flat`), bounding per-level bitmap scratch in `DecodeWorkspace`.
    pub(crate) max_internal_depth: u8,
    /// Largest leaf symbol value in `rank_to_sym` (`0` when empty), letting trusted encoder LUTs
    /// use 1-table (`< 64`) or 2-table (`< 128`) NEON shuffles instead of 4-table 256-entry shuffles.
    pub(crate) max_sym: u8,
    /// Upper bound on the unaligned PH block header length for this tree (`1` byte per
    /// both-leaves internal node, `3` bytes per other internal node), precomputed once per tree.
    pub(crate) ph_max_hdr_len: u16,
}

/// Most raw nodes an uncompiled binary tree over at most [`MAX_SYMBOLS`] leaves can hold
/// (`256` leaves + `255` internal branches = `511 < 512`).
const MAX_RAW_NODES: usize = MAX_SYMBOLS * 2;

/// Tight upper bound on raw nodes pushed by [`build_flat_aware_from_code_lens`]: each of the `11`
/// code lengths (`1..=11`) emits at most `6` binary set-bit chunks (`c_L <= 256` has `<= 8` bits,
/// and `256` itself is `1` bit -> `<= 55` chunks total -> `<= 55 + 54 = 109 < 128` raw nodes).
const MAX_FLAT_AWARE_RAW_NODES: usize = 128;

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

/// Stack-resident arena for zero-heap-allocation `PivcoTree` construction (`<= CAP` nodes).
struct RawNodeArena<const CAP: usize = MAX_RAW_NODES> {
    nodes: [RawNode; CAP],
    complete_syms: [u8; MAX_SYMBOLS],
    len: u16,
}

impl<const CAP: usize> RawNodeArena<CAP> {
    #[inline]
    const fn new() -> Self {
        Self {
            nodes: [RawNode::Leaf(0); CAP],
            complete_syms: [0u8; MAX_SYMBOLS],
            len: 0,
        }
    }

    #[inline]
    fn push_leaf(&mut self, sym: u8) -> u16 {
        let id = self.len;
        self.nodes[usize::from(id)] = RawNode::Leaf(sym);
        self.len += 1;
        id
    }

    #[inline]
    fn push_complete(&mut self, start: u16, depth: u8) -> u16 {
        let id = self.len;
        self.nodes[usize::from(id)] = RawNode::Complete { start, depth };
        self.len += 1;
        id
    }

    #[inline]
    fn push_branch(&mut self, left: u16, right: u16) -> u16 {
        let (lmin, lmax) = self.min_max_depth(left);
        let (rmin, rmax) = self.min_max_depth(right);
        let id = self.len;
        self.nodes[usize::from(id)] = RawNode::Branch {
            left,
            right,
            min_d: lmin.min(rmin) + 1,
            max_d: lmax.max(rmax) + 1,
        };
        self.len += 1;
        id
    }

    #[inline]
    const fn min_max_depth(&self, id: u16) -> (u8, u8) {
        match self.nodes[id as usize] {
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
            counts,
            mode,
            allow_flat,
            MAX_CODE_LEN,
            JointEffort::Plain,
            false,
            DEFAULT_BYTE_BLOCK_SIZE,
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
        pivco_ensure!(
            (1..=MAX_CODE_LEN).contains(&max_depth),
            "PivcoTree max_depth {max_depth} must be in 1..={MAX_CODE_LEN}"
        );
        Ok(Self::from_histogram_inner(
            counts,
            mode,
            allow_flat,
            max_depth,
            JointEffort::Plain,
            false,
            DEFAULT_BYTE_BLOCK_SIZE,
            MAX_SYMBOLS,
        ))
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
    /// grouped-DP ghost symbols to `< max_syms` so bounded alphabets (such as `Pow2-Bin`) stay
    /// valid under [`Self::from_bytes_bounded`].
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn from_histogram_bounded(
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
        match mode {
            PivcoTreeMode::Huffman => {
                let effective_effort = if allow_flat {
                    effort
                } else {
                    JointEffort::Plain
                };
                let mut arena = RawNodeArena::<MAX_FLAT_AWARE_RAW_NODES>::new();
                let raw_root = build_huffman_raw(
                    counts,
                    active,
                    effective_max_depth,
                    effective_effort,
                    pha_enabled,
                    block_size,
                    max_syms,
                    &mut arena,
                );
                Self::compile_raw_tree(&arena, raw_root, allow_flat, allow_flat)
            }
            PivcoTreeMode::OrderPreserving => {
                let mut arena = RawNodeArena::<MAX_RAW_NODES>::new();
                let raw_root = build_order_preserving_raw(active, effective_max_depth, &mut arena);
                Self::compile_raw_tree(&arena, raw_root, allow_flat, false)
            }
        }
    }

    /// Builds a flat-aware Huffman [`PivcoTree`] directly from per-symbol code lengths (`0` =
    /// unused, `1..=11` = code length), matching `pivco_build_table_from_code_lens` in
    /// `pivco-huffman`.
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

        let mut arena = RawNodeArena::<MAX_FLAT_AWARE_RAW_NODES>::new();
        let raw_root = build_flat_aware_from_code_lens(
            code_lens,
            &sym_count,
            usize::from(max_len),
            &mut arena,
        );
        Ok(Self::compile_raw_tree(
            &arena, raw_root, allow_flat, allow_flat,
        ))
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
    /// Entries past `2^depth` belong to later ranks or are zero, and are never selected by a
    /// valid code.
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
            wire_encoding: TreeWireEncoding::PreOrder,
            nodes,
            sym_to_rank,
            rank_to_sym,
            max_internal_depth: 0,
            max_sym: sym,
            ph_max_hdr_len: 0,
        }
    }

    /// Minimal valid placeholder tree (`single_symbol(0)`) with uninitialized spare node capacity,
    /// suitable for [`ByteDecoder::new`] and [`Self::from_bytes_bounded`] before [`Self::parse_into`].
    #[inline]
    pub(crate) const fn placeholder() -> Self {
        let mut sym_to_rank = [0xFFu8; MAX_SYMBOLS];
        sym_to_rank[0] = 0;
        let mut nodes = NodeVec::new();
        nodes.buf[0] = MaybeUninit::new(PivcoNode::SingleLeaf { sym: 0 });
        nodes.len = 1;
        let mut rank_to_sym = RankVec::zeroed();
        rank_to_sym.len = 1;
        Self {
            is_order_preserving: true,
            has_all_256: false,
            is_identity_flat8: false,
            wire_encoding: TreeWireEncoding::PreOrder,
            nodes,
            sym_to_rank,
            rank_to_sym,
            max_internal_depth: 0,
            max_sym: 0,
            ph_max_hdr_len: 0,
        }
    }

    fn compile_raw_tree<const CAP: usize>(
        arena: &RawNodeArena<CAP>,
        raw_root: u16,
        allow_flat: bool,
        canonical_flat: bool,
    ) -> Self {
        // Compile into the final object's fields so returning the tree need not first
        // copy separate full-capacity node and symbol buffers into an aggregate.
        let mut tree = Self {
            is_order_preserving: false,
            has_all_256: false,
            is_identity_flat8: false,
            wire_encoding: TreeWireEncoding::PreOrder,
            nodes: NodeVec::new(),
            sym_to_rank: [0xFFu8; MAX_SYMBOLS],
            rank_to_sym: RankVec::zeroed(),
            max_internal_depth: 0,
            max_sym: 0,
            ph_max_hdr_len: 0,
        };
        compile_arena_subtree::<CAP, true>(
            arena,
            raw_root,
            0,
            allow_flat,
            &mut tree.rank_to_sym,
            &mut tree.sym_to_rank,
            &mut tree.nodes,
        );
        tree.has_all_256 = tree.rank_to_sym.len() == MAX_SYMBOLS;
        tree.is_order_preserving = tree.rank_to_sym.windows(2).all(|w| w[0] < w[1]);
        tree.is_identity_flat8 = tree.has_all_256
            && tree.is_order_preserving
            && matches!(
                tree.nodes[0],
                PivcoNode::Flat {
                    depth: 8,
                    base_rank: 0
                }
            );
        tree.max_internal_depth = compute_max_internal_depth(&tree.nodes);
        tree.max_sym = tree.rank_to_sym.iter().copied().max().unwrap_or(0);
        tree.ph_max_hdr_len = compute_ph_max_hdr_len(&tree.nodes);
        if (canonical_flat || tree.is_identity_flat8)
            && tree.rank_to_sym.len() >= 2
            && CANONICAL_NIBBLES_WIRE_LEN < serialized_node_len(&tree, 0)
        {
            tree.wire_encoding = TreeWireEncoding::CanonicalNibbles;
        }
        tree
    }

    /// Compactly serializes the tree (`0x0A` + `128` packed code-length nibble bytes for wide
    /// canonical flat-aware trees, or pre-order node opcodes `0x00` = leaf, `0x01` = internal,
    /// `0x02..=0x08` = flat subtree of depth `d` followed by `2^d` symbol bytes).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.serialized_len());
        self.write_to(&mut out);
        out
    }

    /// Appends the serialized wire bytes of `self` to `out` without allocating a temporary `Vec`.
    pub(crate) fn write_to(&self, out: &mut Vec<u8>) {
        match self.wire_encoding {
            TreeWireEncoding::PreOrder => serialize_node(self, 0, out),
            TreeWireEncoding::CanonicalNibbles => {
                out.push(TreeOpcode::CanonicalNibbles.to_byte());
                if self.is_identity_flat8 {
                    out.extend_from_slice(&[0x88u8; TreeOpcode::CANONICAL_NIBBLES_BYTES]);
                } else {
                    let lens = self.code_lens();
                    let mut packed = [0u8; TreeOpcode::CANONICAL_NIBBLES_BYTES];
                    for (i, slot) in packed.iter_mut().enumerate() {
                        *slot = (lens[2 * i] & 0x0F) | (lens[2 * i + 1] << 4);
                    }
                    out.extend_from_slice(&packed);
                }
            }
        }
    }

    /// Exact byte length that [`Self::to_bytes`] writes, without allocating.
    #[must_use]
    pub(crate) fn serialized_len(&self) -> usize {
        match self.wire_encoding {
            TreeWireEncoding::PreOrder => serialized_node_len(self, 0),
            TreeWireEncoding::CanonicalNibbles => CANONICAL_NIBBLES_WIRE_LEN,
        }
    }

    /// Reconstructs a validated [`PivcoTree`] from serialized pre-order opcode bytes, accepting
    /// any byte symbol in `0..=255`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_bytes_bounded(bytes, MAX_SYMBOLS)
    }

    /// Reconstructs a validated [`PivcoTree`] from serialized pre-order opcode bytes, rejecting
    /// any leaf symbol `>= max_syms`, for streams whose alphabet is smaller than a byte.
    pub fn from_bytes_bounded(bytes: &[u8], max_syms: usize) -> Result<Self> {
        let mut tree = Self::placeholder();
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
            *self = Self::placeholder();
        }
        result
    }

    /// Lightweight decode-only variant of [`Self::parse_into`] for `ByteDecoder` (`max_syms = 256`).
    ///
    /// Validates every wire invariant (opcodes, tree depth `<= 11`, duplicate symbols, trailing
    /// bytes) and populates `nodes`, `rank_to_sym`, `max_internal_depth`, `has_all_256`, and
    /// `is_identity_flat8`, while skipping encoder- and predicate-only work (`sym_to_rank` 256-byte
    /// memset/scatter and `is_order_preserving`). Must only be called on a decoder-private tree.
    pub(crate) fn parse_for_decode_into(&mut self, bytes: &[u8]) -> Result<()> {
        let result = self.parse_into_inner::<false>(bytes, MAX_SYMBOLS, &mut ());
        if result.is_err() {
            *self = Self::placeholder();
        }
        result
    }

    /// Validates an unused byte tree without building its preorder node/rank tables.
    /// `self` is scratch only: canonical tables retain the existing complete parser, and
    /// callers must parse again before using this tree for decoding.
    pub(crate) fn validate_unused_for_decode(&mut self, bytes: &[u8]) -> Result<()> {
        pivco_ensure!(!bytes.is_empty(), "Empty PivcoTree metadata");
        if bytes[0] == TreeOpcode::CanonicalNibbles.to_byte() {
            return self.parse_for_decode_into(bytes);
        }
        let mut pending = [0u8; MAX_TREE_DEPTH as usize + 1];
        let mut pending_len = 1;
        let mut seen = [0u64; 4];
        let mut leaves = 0usize;
        let mut nodes = 0usize;
        let mut pos = 0usize;
        while pending_len != 0 {
            pending_len -= 1;
            let depth = pending[pending_len];
            pivco_ensure!(pos < bytes.len(), "Unexpected EOF in PivcoTree");
            let opcode = TreeOpcode::from_byte(bytes[pos])?;
            pos += 1;
            let count = match opcode {
                TreeOpcode::Internal => {
                    pivco_ensure!(
                        depth < MAX_TREE_DEPTH,
                        "PivcoTree internal node at depth {depth} exceeds max depth {MAX_TREE_DEPTH}"
                    );
                    nodes += 1;
                    pivco_ensure!(
                        nodes <= MAX_TREE_NODES,
                        "PivcoTree has more than {MAX_TREE_NODES} nodes"
                    );
                    // A DFS has at most one pending sibling per ancestor. The depth guard
                    // bounds both pushes even for malformed metadata.
                    debug_assert!(pending_len + 2 <= pending.len());
                    pending[pending_len] = depth + 1;
                    pending[pending_len + 1] = depth + 1;
                    pending_len += 2;
                    continue;
                }
                TreeOpcode::Flat { depth: d } => {
                    pivco_ensure!(
                        depth.saturating_add(d) <= MAX_TREE_DEPTH,
                        "PivcoTree flat subtree at depth {depth} + {d} exceeds max depth {MAX_TREE_DEPTH}"
                    );
                    nodes += 1;
                    pivco_ensure!(
                        nodes <= MAX_TREE_NODES,
                        "PivcoTree has more than {MAX_TREE_NODES} nodes"
                    );
                    1usize << d
                }
                TreeOpcode::Leaf => 1,
                TreeOpcode::CanonicalNibbles => {
                    pivco_bail!(
                        "PivcoTree canonical nibbles opcode 0x0a is only valid at the root"
                    );
                }
            };
            pivco_ensure!(
                bytes.len() - pos >= count,
                "Unexpected EOF reading PivcoTree symbols"
            );
            pivco_ensure!(
                leaves + count <= MAX_SYMBOLS,
                "PivcoTree has more than {MAX_SYMBOLS} leaf symbols"
            );
            for &sym in &bytes[pos..pos + count] {
                let word = usize::from(sym >> 6);
                let bit = 1u64 << (sym & 63);
                pivco_ensure!(seen[word] & bit == 0, "Duplicate leaf symbol {sym}");
                seen[word] |= bit;
            }
            leaves += count;
            pos += count;
        }
        pivco_ensure_eq!(pos, bytes.len(), "Trailing bytes in PivcoTree metadata");
        Ok(())
    }

    #[inline]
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
        if bytes[0] == TreeOpcode::CanonicalNibbles.to_byte() {
            trace.field(
                0,
                1,
                Field::TreeOpcode {
                    node: NodeRef::Node(0),
                    opcode: TreeOpcode::CanonicalNibbles,
                    depth: 0,
                },
            );
            let res = self.parse_canonical_nibbles::<FULL>(&bytes[1..], max_syms);
            if res.is_ok() {
                trace.field(1, bytes.len(), Field::CanonicalNibbles);
            }
            return res;
        }
        let mut pos = 0usize;
        let mut seen = [0u64; 4];
        if FULL {
            self.sym_to_rank = [0xFFu8; MAX_SYMBOLS];
        }
        self.is_identity_flat8 = false;
        self.rank_to_sym.clear();
        self.nodes.clear();
        let mut max_internal_depth = 0u8;

        if FULL {
            deserialize_root::<FULL>(
                bytes,
                &mut pos,
                max_syms,
                &mut seen,
                &mut self.sym_to_rank,
                &mut self.rank_to_sym,
                &mut self.nodes,
                &mut max_internal_depth,
                trace,
            )?;
        } else {
            deserialize_decode(
                bytes,
                &mut pos,
                &mut seen,
                &mut self.rank_to_sym,
                &mut self.nodes,
                &mut max_internal_depth,
            )?;
        }
        pivco_ensure_eq!(pos, bytes.len(), "Trailing bytes in PivcoTree metadata");

        self.has_all_256 = self.rank_to_sym.len() == MAX_SYMBOLS;
        if FULL {
            self.is_order_preserving = self.rank_to_sym.windows(2).all(|w| w[0] < w[1]);
            self.is_identity_flat8 = self.has_all_256
                && self.is_order_preserving
                && matches!(
                    self.nodes[0],
                    PivcoNode::Flat {
                        depth: 8,
                        base_rank: 0
                    }
                );
        } else {
            self.is_order_preserving = false;
            self.is_identity_flat8 = self.has_all_256
                && matches!(
                    self.nodes[0],
                    PivcoNode::Flat {
                        depth: 8,
                        base_rank: 0
                    }
                )
                && self
                    .rank_to_sym
                    .iter()
                    .enumerate()
                    .all(|(i, &s)| usize::from(s) == i);
        }
        debug_assert_eq!(max_internal_depth, compute_max_internal_depth(&self.nodes));
        self.max_internal_depth = max_internal_depth;
        if FULL {
            self.max_sym = self.rank_to_sym.iter().copied().max().unwrap_or(0);
            self.ph_max_hdr_len = compute_ph_max_hdr_len(&self.nodes);
        } else {
            self.max_sym = 0;
            self.ph_max_hdr_len = 0;
        }
        self.wire_encoding = TreeWireEncoding::PreOrder;
        Ok(())
    }

    fn parse_canonical_nibbles<const FULL: bool>(
        &mut self,
        nibbles: &[u8],
        max_syms: usize,
    ) -> Result<()> {
        pivco_ensure!(
            nibbles.len() >= TreeOpcode::CANONICAL_NIBBLES_BYTES,
            "Unexpected EOF reading PivcoTree canonical nibbles"
        );
        pivco_ensure_eq!(
            nibbles.len(),
            TreeOpcode::CANONICAL_NIBBLES_BYTES,
            "Trailing bytes in PivcoTree metadata"
        );

        // Fast path for the uniform 256-symbol identity `Flat(8)` table (`[0x88; 128]`): skips
        // unpacking, histogramming, arena construction, and `compile_arena_subtree` completely, and
        // when `self` already holds the identity `Flat(8)` table (e.g. reused `ByteDecoder`) skips
        // copying the 256-byte ramps as well.
        if nibbles == [0x88u8; TreeOpcode::CANONICAL_NIBBLES_BYTES] {
            pivco_ensure!(
                max_syms == MAX_SYMBOLS,
                "PivcoTree leaf symbol {max_syms} >= {max_syms}"
            );
            let already_populated = self.is_identity_flat8;
            if !already_populated {
                self.rank_to_sym.buf[..MAX_SYMBOLS].copy_from_slice(&IDENTITY_RAMP);
                self.rank_to_sym.len = MAX_SYMBOLS as u16;
                self.nodes.clear();
                self.nodes.push(PivcoNode::Flat {
                    depth: 8,
                    base_rank: 0,
                });
                self.has_all_256 = true;
                self.is_identity_flat8 = true;
                self.max_internal_depth = 0;
            }
            if FULL {
                if !already_populated || !self.is_order_preserving {
                    self.sym_to_rank = IDENTITY_RAMP;
                    self.is_order_preserving = true;
                    self.max_sym = 255;
                }
            } else {
                self.is_order_preserving = false;
                self.max_sym = 0;
            }
            self.ph_max_hdr_len = 0;
            self.wire_encoding = TreeWireEncoding::CanonicalNibbles;
            return Ok(());
        }

        // Branchless unpack + 16-bin nibble histogram: bins `12..16` catch any nibble `> 11` in
        // a single post-loop check instead of branching 256 times inside the unpack loop.
        let mut code_lens = [0u8; MAX_SYMBOLS];
        let mut hist = [0usize; 16];
        crate::simd::decode_canonical_nibbles(
            nibbles.try_into().expect("validated nibble length"),
            &mut code_lens,
            &mut hist,
        );
        if (hist[12] | hist[13] | hist[14] | hist[15]) != 0 {
            return Err(canonical_nibble_len_error(&code_lens));
        }
        if max_syms < MAX_SYMBOLS && code_lens[max_syms..].iter().any(|&l| l != 0) {
            return Err(canonical_nibble_bound_error(&code_lens, max_syms));
        }

        let n_active = MAX_SYMBOLS - hist[0];
        pivco_ensure!(
            n_active >= 2,
            "PivcoTree canonical nibbles requires at least 2 active symbols (got {n_active})"
        );

        let mut sym_count = [0usize; MAX_TREE_DEPTH as usize + 1];
        let mut max_len = 0usize;
        for (len, &c) in hist
            .iter()
            .enumerate()
            .take(usize::from(MAX_TREE_DEPTH) + 1)
            .skip(1)
        {
            sym_count[len] = c;
            if c != 0 {
                max_len = len;
            }
        }
        let scale = 1u64 << max_len;
        let mut kraft = 0u64;
        for (len, &c) in sym_count.iter().enumerate().take(max_len + 1).skip(1) {
            kraft += (c as u64) << (max_len - len);
        }
        pivco_ensure_eq!(
            kraft,
            scale,
            "PivcoTree canonical nibbles Kraft sum {kraft} != {scale}"
        );

        let mut arena = RawNodeArena::<MAX_FLAT_AWARE_RAW_NODES>::new();
        let raw_root = build_flat_aware_from_code_lens(&code_lens, &sym_count, max_len, &mut arena);

        self.has_all_256 = hist[0] == 0;
        if FULL && !self.has_all_256 {
            self.sym_to_rank = [0xFFu8; MAX_SYMBOLS];
        }
        self.is_identity_flat8 = false;
        self.rank_to_sym.clear();
        self.nodes.clear();
        compile_arena_subtree::<MAX_FLAT_AWARE_RAW_NODES, FULL>(
            &arena,
            raw_root,
            0,
            true,
            &mut self.rank_to_sym,
            &mut self.sym_to_rank,
            &mut self.nodes,
        );
        if FULL {
            self.is_order_preserving = self.rank_to_sym.windows(2).all(|w| w[0] < w[1]);
            self.max_sym = self.rank_to_sym.iter().copied().max().unwrap_or(0);
        } else {
            self.is_order_preserving = false;
            self.max_sym = 0;
        }
        self.max_internal_depth = compute_max_internal_depth(&self.nodes);
        self.ph_max_hdr_len = if FULL {
            compute_ph_max_hdr_len(&self.nodes)
        } else {
            0
        };
        self.wire_encoding = TreeWireEncoding::CanonicalNibbles;
        Ok(())
    }
}

fn compute_ph_max_hdr_len(nodes: &[PivcoNode]) -> u16 {
    let mut max_hdr_len = 0usize;
    for node in nodes {
        if let PivcoNode::Internal {
            left_child,
            right_child,
            ..
        } = *node
        {
            let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                && matches!(right_child, ChildSpec::Leaf(_));
            max_hdr_len += if both_leaves { 1 } else { 3 };
        }
    }
    max_hdr_len as u16
}

fn collect_code_lens(tree: &PivcoTree, idx: u16, depth: u8, out: &mut [u8; MAX_SYMBOLS]) {
    match &tree.nodes[usize::from(idx)] {
        PivcoNode::SingleLeaf { sym } => out[usize::from(*sym)] = depth,
        PivcoNode::Flat {
            depth: d,
            base_rank,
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
                ChildSpec::Node(child) => {
                    collect_code_lens(tree, u16::from(*child), depth + 1, out);
                }
            }
            match right_child {
                ChildSpec::Leaf(sym) => out[usize::from(*sym)] = depth + 1,
                ChildSpec::Node(child) => {
                    collect_code_lens(tree, u16::from(*child), depth + 1, out);
                }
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

/// Per-symbol weights, such as raw-bit widths, and for every node the weight that all leaves
/// under it share, if they share one. Lets a caller sum weights over a block prefix and skip whole
/// subtrees in `O(1)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NodeWeights {
    pub(crate) per_sym: [u8; MAX_SYMBOLS],
    pub(crate) uniform: UniformVec,
}

impl NodeWeights {
    /// Computes the uniform weight of every node of `tree` under `per_sym`.
    pub(crate) fn new(tree: &PivcoTree, per_sym: &[u8; MAX_SYMBOLS]) -> Self {
        let mut uniform = UniformVec::new();
        let nodes = &tree.nodes;
        for _ in 0..nodes.len() {
            uniform.push(None);
        }
        let w = |sym: u8| per_sym[usize::from(sym)];
        // Nodes are stored in DFS pre-order so children always have indices > parent.
        for idx in (0..nodes.len()).rev() {
            uniform[idx] = match &nodes[idx] {
                PivcoNode::SingleLeaf { sym } => Some(w(*sym)),
                PivcoNode::Flat { depth, base_rank } => {
                    let c2s = flat_window(&tree.rank_to_sym, *base_rank);
                    let count = 1usize << *depth;
                    let first = w(c2s[0]);
                    c2s[1..count]
                        .iter()
                        .all(|&sym| w(sym) == first)
                        .then_some(first)
                }
                PivcoNode::Internal {
                    left_child,
                    right_child,
                    ..
                } => {
                    let side = |child: &ChildSpec| match child {
                        ChildSpec::Leaf(sym) => Some(w(*sym)),
                        ChildSpec::Node(c) => uniform[usize::from(*c)],
                    };
                    match (side(left_child), side(right_child)) {
                        (Some(l), Some(r)) if l == r => Some(l),
                        _ => None,
                    }
                }
            };
        }
        Self {
            per_sym: *per_sym,
            uniform,
        }
    }
}

#[inline]
fn record_leaf_rank<const FULL: bool>(
    sym: u8,
    rank_to_sym: &mut RankVec,
    sym_to_rank: &mut [u8; MAX_SYMBOLS],
) {
    if FULL {
        let rank = rank_to_sym.len() as u8;
        sym_to_rank[usize::from(sym)] = rank;
    }
    rank_to_sym.push(sym);
}

#[inline]
fn record_leaf_slice<const FULL: bool>(
    syms: &[u8],
    rank_to_sym: &mut RankVec,
    sym_to_rank: &mut [u8; MAX_SYMBOLS],
) {
    let base = rank_to_sym.len();
    rank_to_sym.buf[base..base + syms.len()].copy_from_slice(syms);
    rank_to_sym.len += syms.len() as u16;
    if FULL {
        for (off, &sym) in syms.iter().enumerate() {
            sym_to_rank[usize::from(sym)] = (base + off) as u8;
        }
    }
}

fn emit_arena_leaves<const CAP: usize, const FULL: bool>(
    arena: &RawNodeArena<CAP>,
    node_id: u16,
    rank_to_sym: &mut RankVec,
    sym_to_rank: &mut [u8; MAX_SYMBOLS],
) {
    match arena.nodes[usize::from(node_id)] {
        RawNode::Leaf(sym) => record_leaf_rank::<FULL>(sym, rank_to_sym, sym_to_rank),
        RawNode::Complete { start, depth } => {
            let s = usize::from(start);
            record_leaf_slice::<FULL>(
                &arena.complete_syms[s..s + (1usize << depth)],
                rank_to_sym,
                sym_to_rank,
            );
        }
        RawNode::Branch { left, right, .. } => {
            emit_arena_leaves::<CAP, FULL>(arena, left, rank_to_sym, sym_to_rank);
            emit_arena_leaves::<CAP, FULL>(arena, right, rank_to_sym, sym_to_rank);
        }
    }
}

fn compile_complete_unflat<const FULL: bool>(
    syms: &[u8],
    tree_depth: u8,
    rank_to_sym: &mut RankVec,
    sym_to_rank: &mut [u8; MAX_SYMBOLS],
    nodes: &mut NodeVec,
) -> u8 {
    debug_assert!(syms.len() >= 2 && syms.len().is_power_of_two());
    let idx = u8::try_from(nodes.len()).expect("compiled node index fits u8");
    nodes.push(EMPTY_NODE);
    if syms.len() == 2 {
        record_leaf_rank::<FULL>(syms[0], rank_to_sym, sym_to_rank);
        let pivot_rank = rank_to_sym.len() as u8;
        record_leaf_rank::<FULL>(syms[1], rank_to_sym, sym_to_rank);
        nodes[usize::from(idx)] = PivcoNode::Internal {
            tree_depth,
            pivot_rank,
            left_child: ChildSpec::Leaf(syms[0]),
            right_child: ChildSpec::Leaf(syms[1]),
        };
    } else {
        let mid = syms.len() / 2;
        let left_idx = compile_complete_unflat::<FULL>(
            &syms[..mid],
            tree_depth + 1,
            rank_to_sym,
            sym_to_rank,
            nodes,
        );
        let pivot_rank = rank_to_sym.len() as u8;
        let right_idx = compile_complete_unflat::<FULL>(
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

fn compile_arena_subtree<const CAP: usize, const FULL: bool>(
    arena: &RawNodeArena<CAP>,
    node_id: u16,
    tree_depth: u8,
    allow_flat: bool,
    rank_to_sym: &mut RankVec,
    sym_to_rank: &mut [u8; MAX_SYMBOLS],
    nodes: &mut NodeVec,
) -> u8 {
    match arena.nodes[usize::from(node_id)] {
        RawNode::Leaf(sym) => {
            let idx = u8::try_from(nodes.len()).expect("compiled node index fits u8");
            record_leaf_rank::<FULL>(sym, rank_to_sym, sym_to_rank);
            nodes.push(PivcoNode::SingleLeaf { sym });
            idx
        }
        RawNode::Complete { start, depth } => {
            let s = usize::from(start);
            let syms = &arena.complete_syms[s..s + (1usize << depth)];
            if allow_flat && (MIN_FLAT_DEPTH..=MAX_FLAT_DEPTH).contains(&depth) {
                let idx = u8::try_from(nodes.len()).expect("compiled node index fits u8");
                let base_rank = rank_to_sym.len() as u8;
                record_leaf_slice::<FULL>(syms, rank_to_sym, sym_to_rank);
                nodes.push(PivcoNode::Flat { depth, base_rank });
                idx
            } else {
                compile_complete_unflat::<FULL>(syms, tree_depth, rank_to_sym, sym_to_rank, nodes)
            }
        }
        RawNode::Branch {
            left,
            right,
            min_d,
            max_d,
        } => {
            if allow_flat && min_d == max_d && (MIN_FLAT_DEPTH..=MAX_FLAT_DEPTH).contains(&min_d) {
                let idx = u8::try_from(nodes.len()).expect("compiled node index fits u8");
                let base_rank = rank_to_sym.len() as u8;
                emit_arena_leaves::<CAP, FULL>(arena, node_id, rank_to_sym, sym_to_rank);
                nodes.push(PivcoNode::Flat {
                    depth: min_d,
                    base_rank,
                });
                return idx;
            }

            let idx = u8::try_from(nodes.len()).expect("compiled node index fits u8");
            nodes.push(EMPTY_NODE);
            let left_spec = if let RawNode::Leaf(sym) = arena.nodes[usize::from(left)] {
                record_leaf_rank::<FULL>(sym, rank_to_sym, sym_to_rank);
                ChildSpec::Leaf(sym)
            } else {
                ChildSpec::Node(compile_arena_subtree::<CAP, FULL>(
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
            let right_spec = if let RawNode::Leaf(sym) = arena.nodes[usize::from(right)] {
                record_leaf_rank::<FULL>(sym, rank_to_sym, sym_to_rank);
                ChildSpec::Leaf(sym)
            } else {
                ChildSpec::Node(compile_arena_subtree::<CAP, FULL>(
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
                ChildSpec::Node(n) => serialized_node_len(tree, u16::from(*n)),
            };
            let r = match right_child {
                ChildSpec::Leaf(_) => 2,
                ChildSpec::Node(n) => serialized_node_len(tree, u16::from(*n)),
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
        PivcoNode::Flat { depth, base_rank } => {
            out.push(TreeOpcode::Flat { depth: *depth }.to_byte());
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
                ChildSpec::Node(n) => serialize_node(tree, u16::from(*n), out),
            }
            match right_child {
                ChildSpec::Leaf(s) => {
                    out.push(TreeOpcode::Leaf.to_byte());
                    out.push(*s);
                }
                ChildSpec::Node(n) => serialize_node(tree, u16::from(*n), out),
            }
        }
    }
}

#[cold]
fn canonical_nibble_len_error(code_lens: &[u8; MAX_SYMBOLS]) -> crate::error::Error {
    for (sym, &len) in code_lens.iter().enumerate() {
        if len > MAX_TREE_DEPTH {
            return pivco_err!(
                "PivcoTree canonical nibbles code length {len} for symbol {sym} exceeds max {MAX_TREE_DEPTH}"
            );
        }
    }
    pivco_err!("PivcoTree canonical nibbles code length exceeds max {MAX_TREE_DEPTH}")
}

#[cold]
fn canonical_nibble_bound_error(
    code_lens: &[u8; MAX_SYMBOLS],
    max_syms: usize,
) -> crate::error::Error {
    for (off, &len) in code_lens[max_syms..].iter().enumerate() {
        if len != 0 {
            let sym = max_syms + off;
            return pivco_err!("PivcoTree leaf symbol {sym} >= {max_syms}");
        }
    }
    pivco_err!("PivcoTree leaf symbol >= {max_syms}")
}

/// The error for a flat run with a symbol out of range or repeated, worded as
/// [`read_validated_sym`] words it.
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

#[inline]
fn read_validated_sym<const FULL: bool>(
    bytes: &[u8],
    pos: &mut usize,
    max_syms: usize,
    seen: &mut [u64; 4],
    sym_to_rank: &mut [u8; MAX_SYMBOLS],
    rank_to_sym: &mut RankVec,
    trace: &mut impl Trace,
) -> Result<u8> {
    pivco_ensure!(*pos < bytes.len(), "Unexpected EOF reading PivcoTree leaf");
    let sym = bytes[*pos];
    *pos += 1;
    let rank = rank_to_sym.len() as u8;
    trace.field(*pos - 1, *pos, Field::TreeSymbol { sym, rank });
    pivco_ensure!(
        max_syms == MAX_SYMBOLS || usize::from(sym) < max_syms,
        "PivcoTree leaf symbol {sym} >= {max_syms}"
    );
    let word = usize::from(sym >> 6);
    let bit = 1u64 << (sym & 63);
    pivco_ensure!(seen[word] & bit == 0, "Duplicate leaf symbol {sym}");
    seen[word] |= bit;
    if FULL {
        sym_to_rank[usize::from(sym)] = rank;
    }
    rank_to_sym.push(sym);
    Ok(sym)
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
) -> Result<()> {
    let mut parents = [(0u8, None::<ChildSpec>, 0u8); MAX_TREE_DEPTH as usize];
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
                parents[depth] = (nodes.len() as u8, None, 0);
                nodes.push(EMPTY_NODE);
                depth += 1;
                *max_internal_depth = (*max_internal_depth).max(depth as u8);
                continue;
            }
            TreeOpcode::Leaf => {
                pivco_ensure!(*pos < bytes.len(), "Unexpected EOF reading PivcoTree leaf");
                let sym = bytes[*pos];
                *pos += 1;
                let word = usize::from(sym >> 6);
                let bit = 1u64 << (sym & 63);
                pivco_ensure!((seen[word] & bit) == 0, "Duplicate leaf symbol {sym}");
                seen[word] |= bit;
                rank_to_sym.push(sym);
                if depth == 0 {
                    nodes.push(PivcoNode::SingleLeaf { sym });
                    return Ok(());
                }
                ChildSpec::Leaf(sym)
            }
            TreeOpcode::Flat { depth: d } => {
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
                    let word = usize::from(sym >> 6);
                    let bit = 1u64 << (sym & 63);
                    bad |= (seen[word] & bit) != 0;
                    seen[word] |= bit;
                }
                if bad {
                    return Err(flat_symbol_error(syms, MAX_SYMBOLS));
                }
                let base = rank_to_sym.len();
                pivco_ensure!(
                    base + count <= MAX_SYMBOLS,
                    "PivcoTree has more than {MAX_SYMBOLS} leaf symbols"
                );
                rank_to_sym.buf[base..base + count].copy_from_slice(syms);
                rank_to_sym.len += count as u16;
                *pos += count;
                pivco_ensure!(
                    nodes.len() < MAX_TREE_NODES,
                    "PivcoTree has more than {MAX_TREE_NODES} nodes"
                );
                let idx = nodes.len() as u8;
                nodes.push(PivcoNode::Flat {
                    depth: d,
                    base_rank: base as u8,
                });
                ChildSpec::Node(idx)
            }
            TreeOpcode::CanonicalNibbles => {
                pivco_bail!("PivcoTree canonical nibbles opcode 0x0a is only valid at the root")
            }
        };
        loop {
            if depth == 0 {
                return Ok(());
            }
            let (idx, left_child, pivot_rank) = &mut parents[depth - 1];
            let Some(left) = *left_child else {
                *left_child = Some(child);
                *pivot_rank = rank_to_sym.len() as u8;
                break;
            };
            nodes[usize::from(*idx)] = PivcoNode::Internal {
                tree_depth: (depth - 1) as u8,
                pivot_rank: *pivot_rank,
                left_child: left,
                right_child: child,
            };
            child = ChildSpec::Node(*idx);
            depth -= 1;
        }
    }
}

#[expect(clippy::too_many_arguments)]
fn deserialize_root<const FULL: bool>(
    bytes: &[u8],
    pos: &mut usize,
    max_syms: usize,
    seen: &mut [u64; 4],
    sym_to_rank: &mut [u8; MAX_SYMBOLS],
    rank_to_sym: &mut RankVec,
    nodes: &mut NodeVec,
    max_internal_depth: &mut u8,
    trace: &mut impl Trace,
) -> Result<()> {
    pivco_ensure!(*pos < bytes.len(), "Unexpected EOF in PivcoTree");
    if TreeOpcode::from_byte(bytes[*pos])? == TreeOpcode::Leaf {
        trace.field(
            *pos,
            *pos + 1,
            Field::TreeOpcode {
                node: NodeRef::Node(0),
                opcode: TreeOpcode::Leaf,
                depth: 0,
            },
        );
        *pos += 1;
        let sym = read_validated_sym::<FULL>(
            bytes,
            pos,
            max_syms,
            seen,
            sym_to_rank,
            rank_to_sym,
            trace,
        )?;
        nodes.push(PivcoNode::SingleLeaf { sym });
        Ok(())
    } else {
        let _ = deserialize_non_leaf::<FULL>(
            bytes,
            pos,
            0,
            max_syms,
            seen,
            sym_to_rank,
            rank_to_sym,
            nodes,
            max_internal_depth,
            trace,
        )?;
        Ok(())
    }
}

#[expect(clippy::too_many_arguments)]
fn deserialize_child<const FULL: bool>(
    bytes: &[u8],
    pos: &mut usize,
    tree_depth: u8,
    max_syms: usize,
    seen: &mut [u64; 4],
    sym_to_rank: &mut [u8; MAX_SYMBOLS],
    rank_to_sym: &mut RankVec,
    nodes: &mut NodeVec,
    max_internal_depth: &mut u8,
    trace: &mut impl Trace,
) -> Result<ChildSpec> {
    pivco_ensure!(
        tree_depth <= MAX_TREE_DEPTH,
        "PivcoTree exceeds max depth {MAX_TREE_DEPTH}"
    );
    pivco_ensure!(*pos < bytes.len(), "Unexpected EOF in PivcoTree");
    if TreeOpcode::from_byte(bytes[*pos])? == TreeOpcode::Leaf {
        *pos += 1;
        let sym = read_validated_sym::<FULL>(
            bytes,
            pos,
            max_syms,
            seen,
            sym_to_rank,
            rank_to_sym,
            trace,
        )?;
        trace.field(
            *pos - 2,
            *pos - 1,
            Field::TreeOpcode {
                node: NodeRef::Leaf(sym),
                opcode: TreeOpcode::Leaf,
                depth: tree_depth,
            },
        );
        Ok(ChildSpec::Leaf(sym))
    } else {
        let idx = deserialize_non_leaf::<FULL>(
            bytes,
            pos,
            tree_depth,
            max_syms,
            seen,
            sym_to_rank,
            rank_to_sym,
            nodes,
            max_internal_depth,
            trace,
        )?;
        Ok(ChildSpec::Node(idx))
    }
}

#[expect(clippy::too_many_arguments)]
fn deserialize_non_leaf<const FULL: bool>(
    bytes: &[u8],
    pos: &mut usize,
    tree_depth: u8,
    max_syms: usize,
    seen: &mut [u64; 4],
    sym_to_rank: &mut [u8; MAX_SYMBOLS],
    rank_to_sym: &mut RankVec,
    nodes: &mut NodeVec,
    max_internal_depth: &mut u8,
    trace: &mut impl Trace,
) -> Result<u8> {
    pivco_ensure!(*pos < bytes.len(), "Unexpected EOF in PivcoTree");
    let opcode = TreeOpcode::from_byte(bytes[*pos])?;
    trace.field(
        *pos,
        *pos + 1,
        Field::TreeOpcode {
            node: NodeRef::Node(nodes.len() as u16),
            opcode,
            depth: tree_depth,
        },
    );
    *pos += 1;
    match opcode {
        TreeOpcode::Internal => {
            pivco_ensure!(
                tree_depth < MAX_TREE_DEPTH,
                "PivcoTree internal node at depth {tree_depth} exceeds max depth {MAX_TREE_DEPTH}"
            );
            pivco_ensure!(
                nodes.len() < MAX_TREE_NODES,
                "PivcoTree has more than {MAX_TREE_NODES} nodes"
            );
            *max_internal_depth = (*max_internal_depth).max(tree_depth + 1);
            // The capacity check above bounds the compiled index to one byte.
            let idx = nodes.len() as u8;
            nodes.push(PivcoNode::SingleLeaf { sym: 0 }); // placeholder
            let left_child = deserialize_child::<FULL>(
                bytes,
                pos,
                tree_depth + 1,
                max_syms,
                seen,
                sym_to_rank,
                rank_to_sym,
                nodes,
                max_internal_depth,
                trace,
            )?;
            let pivot_rank = rank_to_sym.len() as u8;
            let right_child = deserialize_child::<FULL>(
                bytes,
                pos,
                tree_depth + 1,
                max_syms,
                seen,
                sym_to_rank,
                rank_to_sym,
                nodes,
                max_internal_depth,
                trace,
            )?;
            nodes[usize::from(idx)] = PivcoNode::Internal {
                tree_depth,
                pivot_rank,
                left_child,
                right_child,
            };
            Ok(idx)
        }
        TreeOpcode::Flat { depth: d } => {
            pivco_ensure!(
                tree_depth.saturating_add(d) <= MAX_TREE_DEPTH,
                "PivcoTree flat subtree at depth {tree_depth} + {d} exceeds max depth {MAX_TREE_DEPTH}"
            );
            let count = 1usize << d;
            pivco_ensure!(
                bytes.len().saturating_sub(*pos) >= count,
                "Unexpected EOF reading PivcoTree flat subtree of depth {d}"
            );
            let base = rank_to_sym.len();
            pivco_ensure!(
                base + count <= MAX_SYMBOLS,
                "PivcoTree has more than {MAX_SYMBOLS} leaf symbols"
            );
            let base_rank = base as u8;
            let syms = &bytes[*pos..*pos + count];
            rank_to_sym.buf[base..base + count].copy_from_slice(syms);
            rank_to_sym.len += count as u16;
            let mut bad = false;
            for (off, &sym) in syms.iter().enumerate() {
                let i = usize::from(sym);
                let word = usize::from(sym >> 6);
                let bit = 1u64 << (sym & 63);
                bad |= (max_syms < MAX_SYMBOLS && i >= max_syms) || (seen[word] & bit != 0);
                seen[word] |= bit;
                if FULL {
                    sym_to_rank[i] = (base + off) as u8;
                }
            }
            if bad {
                return Err(flat_symbol_error(syms, max_syms));
            }
            trace.field(
                *pos,
                *pos + count,
                Field::FlatSymbols {
                    node: nodes.len() as u16,
                    base_rank,
                },
            );
            *pos += count;
            pivco_ensure!(
                nodes.len() < MAX_TREE_NODES,
                "PivcoTree has more than {MAX_TREE_NODES} nodes"
            );
            // The capacity check above bounds the compiled index to one byte.
            let idx = nodes.len() as u8;
            nodes.push(PivcoNode::Flat {
                depth: d,
                base_rank,
            });
            Ok(idx)
        }
        TreeOpcode::Leaf => pivco_bail!("PivcoTree leaf where a subtree was expected"),
        TreeOpcode::CanonicalNibbles => {
            pivco_bail!("PivcoTree canonical nibbles opcode 0x0a is only valid at the root")
        }
    }
}

/// The code lengths [`PivcoTree::from_histogram_with_options`] gives `counts` in Huffman mode,
/// without building the tree: what a tree would cost before deciding to build it.
pub(crate) fn huffman_code_lens(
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

/// Builds a length-limited (`<= max_depth`) flat-aware Huffman tree using van Leeuwen's `O(n)`
/// two-queue length builder, optional joint length/shape optimization, and Marcin Żukowski's
/// set-bit chunk decomposition (`PIVCO_TREE_MODE_OPTIMIZED`).
#[expect(clippy::too_many_arguments)]
fn build_huffman_raw<const CAP: usize>(
    counts: &[u64; MAX_SYMBOLS],
    active: &[(u8, u64)],
    max_depth: u8,
    effort: JointEffort,
    pha_enabled: bool,
    block_size: usize,
    max_syms: usize,
    arena: &mut RawNodeArena<CAP>,
) -> u16 {
    if effort.is_shallow_flat() {
        let mut code_lens = [0u8; MAX_SYMBOLS];
        if joint_optimize_lengths_bounded(
            counts,
            &mut code_lens,
            effort,
            pha_enabled,
            block_size,
            max_syms,
            max_depth,
        ) {
            let mut sym_count = [0usize; MAX_TREE_DEPTH as usize + 1];
            let mut max_len = 0;
            for &len in &code_lens {
                if len > 0 {
                    sym_count[usize::from(len)] += 1;
                    max_len = max_len.max(usize::from(len));
                }
            }
            return build_flat_aware_from_code_lens(&code_lens, &sym_count, max_len, arena);
        }
    }
    let mut code_lens = [0u8; MAX_SYMBOLS];
    let (mut sym_count, mut max_len) = compute_huffman_lengths(active, max_depth, &mut code_lens);
    if effort != JointEffort::Plain
        && joint_optimize_lengths_bounded(
            counts,
            &mut code_lens,
            effort,
            pha_enabled,
            block_size,
            max_syms,
            max_depth,
        )
    {
        sym_count = [0usize; MAX_TREE_DEPTH as usize + 1];
        max_len = 0;
        for &len in &code_lens {
            if len > 0 {
                let l = usize::from(len);
                sym_count[l] += 1;
                if l > max_len {
                    max_len = l;
                }
            }
        }
    }
    build_flat_aware_from_code_lens(&code_lens, &sym_count, max_len, arena)
}

#[inline]
fn radix_scatter_u64(src: &[u64], dst: &mut [u64], shift: u32) {
    let mut count = [0u16; 256];
    for &k in src {
        count[((k >> shift) & 0xFF) as usize] += 1;
    }
    // If every element shares the same byte at this digit, the pass is an identity permutation.
    let mut pos = [0u16; 256];
    let mut acc = 0u16;
    for (b, &c) in count.iter().enumerate() {
        if usize::from(c) == src.len() {
            dst.copy_from_slice(src);
            return;
        }
        pos[b] = acc;
        acc += c;
    }
    for &k in src {
        let b = ((k >> shift) & 0xFF) as usize;
        let idx = usize::from(pos[b]);
        dst[idx] = k;
        pos[b] = (idx + 1) as u16;
    }
}

/// Sorts `keys[..n_used]` ascending where each entry packs `(weight_clamped << 8) | u64::from(sym)`
/// (`weight_clamped = weight.max(1).min(u64::MAX >> 8)`).
///
/// Uses branch-predictable insertion sort for tiny alphabets (`<= 40`) and an 8-bit LSD radix sort
/// over the active weight bytes above byte `0` (`sym` is already strictly ascending in `active`, so
/// starting from `active` in symbol order makes byte `0` pre-sorted for free!).
fn sort_packed_leaves(active: &[(u8, u64)], keys: &mut [u64; MAX_SYMBOLS]) -> usize {
    let n_used = active.len();
    let mut max_w = 0u64;
    for (slot, &(sym, w)) in keys[..n_used].iter_mut().zip(active) {
        let wc = w.clamp(1, u64::MAX >> 8);
        max_w |= wc;
        *slot = (wc << 8) | u64::from(sym);
    }
    if n_used <= 40 || max_w == 0 {
        for i in 1..n_used {
            let v = keys[i];
            let mut j = i;
            while j > 0 && keys[j - 1] > v {
                keys[j] = keys[j - 1];
                j -= 1;
            }
            keys[j] = v;
        }
        return n_used;
    }

    // `active` arrives in strictly ascending `sym` order, so byte 0 (`sym`) is already sorted!
    // Stable LSD radix passes over weight bytes `1..=num_w_bytes` therefore produce exact `(w, sym)`
    // order in `1..=4` linear passes on all real segment histograms (`w < 2^32`).
    let num_w_bytes = ((64 - max_w.leading_zeros()).div_ceil(8) as usize).clamp(1, 7);
    let mut tmp = [0u64; MAX_SYMBOLS];
    let mut in_tmp = false;
    for pass in 0..num_w_bytes {
        let shift = ((pass + 1) * 8) as u32;
        if in_tmp {
            radix_scatter_u64(&tmp[..n_used], &mut keys[..n_used], shift);
        } else {
            radix_scatter_u64(&keys[..n_used], &mut tmp[..n_used], shift);
        }
        in_tmp = !in_tmp;
    }
    if in_tmp {
        keys[..n_used].copy_from_slice(&tmp[..n_used]);
    }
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
            &mut nfreq[..n_used],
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
fn clamp_kraft_lengths_presorted(
    keys: &mut [u64],
    weights: &mut [u64],
    lens: &mut [u8],
    max_len: u8,
) {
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
fn build_flat_aware_from_code_lens<const CAP: usize>(
    code_lens: &[u8; MAX_SYMBOLS],
    sym_count: &[usize; MAX_TREE_DEPTH as usize + 1],
    max_len: usize,
    arena: &mut RawNodeArena<CAP>,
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
    #[inline]
    fn slot_add(self, rhs: Self) -> Self {
        self.add(rhs)
    }
    fn wide_slot_depths(active: &[(u8, u64)], limit: u8) -> Option<[u8; MAX_SYMBOLS]> {
        slot::depths::<Self>(active, limit)
    }

    // Wider costs keep the scalar solver. Only u32 specializes independent cells into SIMD.
    #[expect(clippy::too_many_arguments)]
    fn batch_height(
        _prefix: &[Self],
        _n: usize,
        _rows: &[usize; MAX_SYMBOLS],
        _prev: &[MaybeUninit<Self>],
        _curr: &mut [MaybeUninit<Self>],
        _opt: &mut [MaybeUninit<u8>],
        _child: usize,
        _max_len: usize,
    ) -> bool {
        false
    }
}

impl DpWeight for u32 {
    const ZERO: Self = 0;
    const MAX: Self = Self::MAX;

    fn wide_slot_depths(active: &[(u8, u64)], limit: u8) -> Option<[u8; MAX_SYMBOLS]> {
        #[cfg(target_arch = "x86_64")]
        {
            let features = crate::simd::x86::features();
            // AVX2 wins on the dense width-2 transition. For smaller alphabets,
            // its scalar higher-width transitions need a tighter capacity bound.
            if features.avx512_base
                || (features.avx2 && ((1usize << limit) <= 6 * active.len() || active.len() >= 224))
            {
                return slot::depths_u32(active, limit);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (active, limit);
        None
    }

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

    #[cfg(target_arch = "x86_64")]
    fn batch_height(
        prefix: &[Self],
        n: usize,
        rows: &[usize; MAX_SYMBOLS],
        prev: &[MaybeUninit<Self>],
        curr: &mut [MaybeUninit<Self>],
        opt: &mut [MaybeUninit<u8>],
        child: usize,
        max_len: usize,
    ) -> bool {
        if n >= 32 {
            let f = crate::simd::x86::features();
            if f.avx512_base {
                // SAFETY: this height's previous feasible band and two-cell bases are
                // initialized; row indices cover n<=256, and runtime CPUID verified the ISA.
                unsafe {
                    op_batch::run_avx512(prefix, n, rows, prev, curr, opt, child, max_len);
                }
                return true;
            }
            if f.avx2 {
                // SAFETY: same band/buffer invariants as above; CPUID verified AVX2.
                unsafe {
                    op_batch::run_avx2(prefix, n, rows, prev, curr, opt, child, max_len);
                }
                return true;
            }
        }
        false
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
    #[inline]
    fn slot_add(self, rhs: Self) -> Self {
        // Each saving is bounded by 256 leaves * 11 levels * u64::MAX + marker.
        self + rhs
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
/// Uses two exact stages:
/// 1. Unconstrained Garsia-Wachs for wide alphabets, or a stack-resident Knuth-Yao DP for small
///    alphabets. If that optimum satisfies `depth <= max_depth`, return it directly.
/// 2. For sufficiently dense alphabets, an exact DP over aligned power-of-two leaf intervals
///    uses `2^D - n + 1` states, with SIMD for large narrow-cost tables. Otherwise,
///    height-limited Knuth-Yao DP (`D = max_depth`) exploits the quadrangle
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
    // 1. At full capacity (`n = 2^max_depth`), every leaf must have that depth, regardless
    //    of weight. Otherwise, a power-of-two alphabet (`n = 2^k`) with `2 * min_w >= max_w`:
    //    no sibling pair at depth
    //    `>= k + 1` can beat any leaf at depth `<= k - 1` (`w_c - (w_a + w_b) <= max_w - 2*min_w <= 0`),
    //    so uniform depth `k` (`<= max_depth`) is globally optimal among ALL binary trees.
    if n.is_power_of_two() && (n == 1usize << max_depth || min_w.saturating_mul(2) >= max_w) {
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

/// Garsia-Wachs' unconstrained alphabetic optimum, using a short array of weighted packages.
/// The first phase may reorder packages; its parent links determine each original leaf's depth.
/// Equal-depth adjacent subtrees then recover the alphabetic tree. Only touch `arena` once all
/// leaf depths fit the requested limit, otherwise the height-limited DP remains necessary.
/// See <https://usr.lmf.cnrs.fr/~jcf/publis/gw-wml08.pdf>, section 2.
fn build_garsia_wachs_raw<W: DpWeight>(
    active_sorted: &[(u8, u64)],
    max_depth: u8,
    arena: &mut RawNodeArena,
) -> Option<u16> {
    let depths = garsia_wachs_depths::<W>(active_sorted);
    if depths[..active_sorted.len()]
        .iter()
        .any(|&depth| depth > max_depth)
    {
        return None;
    }
    Some(reconstruct_alphabetic_depths(active_sorted, &depths, arena))
}

fn garsia_wachs_depths<W: DpWeight>(active_sorted: &[(u8, u64)]) -> [u8; MAX_RAW_NODES] {
    let n = active_sorted.len();
    let mut weights = [W::ZERO; MAX_SYMBOLS];
    let mut nodes = [0u16; MAX_SYMBOLS];
    let mut parents = [0u16; MAX_RAW_NODES];
    for (i, &(_, weight)) in active_sorted.iter().enumerate() {
        weights[i] = W::from_u64(weight.max(1));
        nodes[i] = i as u16;
    }
    let mut len = n;
    let mut next = n;
    while len > 1 {
        let mut i = 0;
        while i + 2 < len && weights[i] > weights[i + 2] {
            i += 1;
        }
        let weight = weights[i].add(weights[i + 1]);
        parents[usize::from(nodes[i])] = next as u16;
        parents[usize::from(nodes[i + 1])] = next as u16;
        let mut insert = i;
        while insert > 0 && weights[insert - 1] < weight {
            insert -= 1;
        }
        weights.copy_within(insert..i, insert + 1);
        nodes.copy_within(insert..i, insert + 1);
        weights.copy_within(i + 2..len, i + 1);
        nodes.copy_within(i + 2..len, i + 1);
        weights[insert] = weight;
        nodes[insert] = next as u16;
        next += 1;
        len -= 1;
    }

    let mut depths = [0u8; MAX_RAW_NODES];
    for i in (0..next - 1).rev() {
        depths[i] = depths[usize::from(parents[i])] + 1;
    }
    depths
}

/// Reconstructs an alphabetic tree from a valid Garsia-Wachs leaf-depth sequence.
fn reconstruct_alphabetic_depths(
    active_sorted: &[(u8, u64)],
    depths: &[u8],
    arena: &mut RawNodeArena,
) -> u16 {
    let mut nodes = [0u16; MAX_SYMBOLS];
    let mut levels = [0u8; MAX_SYMBOLS];
    let mut len = 0;
    for (i, &(sym, _)) in active_sorted.iter().enumerate() {
        nodes[len] = arena.push_leaf(sym);
        levels[len] = depths[i];
        len += 1;
        while len >= 2 && levels[len - 2] == levels[len - 1] {
            nodes[len - 2] = arena.push_branch(nodes[len - 2], nodes[len - 1]);
            levels[len - 2] -= 1;
            len -= 1;
        }
    }
    debug_assert_eq!(len, 1);
    debug_assert_eq!(levels[0], 0);
    nodes[0]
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

/// Exact split scan using one row-major cost matrix, preserving the smallest-split tie.
///
/// # Safety
/// `lo <= hi < end < MAX_SYMBOLS`; `dp_row[lo..=hi]` and every
/// `dp_all[rows[k + 1] + end]` for `k in lo..=hi` must be initialized.
#[inline]
unsafe fn min_split_rows<W: DpWeight>(
    dp_row: &[MaybeUninit<W>],
    dp_all: &[MaybeUninit<W>],
    rows: &[usize; MAX_SYMBOLS],
    end: usize,
    lo: usize,
    hi: usize,
) -> (W, usize) {
    debug_assert!(lo <= hi);
    let mut best_cost = unsafe {
        dp_row.get_unchecked(lo).assume_init().add(
            dp_all
                .get_unchecked(*rows.get_unchecked(lo + 1) + end)
                .assume_init(),
        )
    };
    let mut best_k = lo;
    let s1 = (lo + 1).min(hi);
    let c1 = unsafe {
        dp_row.get_unchecked(s1).assume_init().add(
            dp_all
                .get_unchecked(*rows.get_unchecked(s1 + 1) + end)
                .assume_init(),
        )
    };
    if c1 < best_cost {
        best_cost = c1;
        best_k = s1;
    }
    if lo + 2 <= hi {
        for split in (lo + 2)..=hi {
            let cost = unsafe {
                dp_row.get_unchecked(split).assume_init().add(
                    dp_all
                        .get_unchecked(*rows.get_unchecked(split + 1) + end)
                        .assume_init(),
                )
            };
            if cost < best_cost {
                best_cost = cost;
                best_k = split;
            }
        }
    }
    (best_cost, best_k)
}

const MAX_SMALL_SYMS: usize = 16;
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
    debug_assert!((3..=MAX_SYMBOLS).contains(&n_syms) && max_depth >= 2);
    if n_syms > MAX_SMALL_SYMS
        && let Some(root) = build_garsia_wachs_raw::<W>(active_sorted, max_depth, arena)
    {
        return root;
    }
    // Close to capacity, aligned power-of-two leaf intervals need only C-n+1 states,
    // rather than the triangular height tables. Keep the existing solver for wider limits.
    if n_syms >= 32
        && (1usize << max_depth) <= 2 * n_syms
        && let Some(depths) = slot::depths::<W>(active_sorted, max_depth)
    {
        return reconstruct_alphabetic_depths(active_sorted, &depths, arena);
    }
    // Beyond the tight case, large alphabets can replace gathered interval costs
    // with contiguous slot updates. Bound capacity to avoid small, sparse state tables.
    if n_syms >= 128
        && (1usize << max_depth) <= 9 * n_syms
        && let Some(depths) = W::wide_slot_depths(active_sorted, max_depth)
    {
        return reconstruct_alphabetic_depths(active_sorted, &depths, arena);
    }
    let tri_len = (n_syms * (n_syms + 1)) / 2;
    let row_base = build_tri_row_bases(n_syms);
    let col_off = build_tri_col_offsets(n_syms);
    let mut prefix = [W::ZERO; MAX_SYMBOLS + 1];
    let mut acc = W::ZERO;
    for (idx, &(_, w)) in active_sorted.iter().enumerate() {
        acc = acc.add(W::from_u64(w.max(1)));
        prefix[idx + 1] = acc;
    }

    // Wide alphabets already tried Garsia-Wachs. Small alphabets keep the original DP and its
    // smallest-split tie-breaking, with at most 1.2 KiB of stack for u32. Skip this shortcut when
    // the depth limit makes an unconstrained optimum unlikely to fit.
    let try_stage1 = n_syms <= MAX_SMALL_SYMS && n_syms <= (1usize << (max_depth - 2));
    if try_stage1 {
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
    }

    // Stage 2: two row-major upper-triangular cost buffers (257 KiB total for u32, n=256).
    // Only the final prefix/suffix solve needs a column view; transpose the final band into
    // the spare row buffer then, instead of maintaining two column mirrors at every height.
    let mut prev_buf = uninit_vec::<W>(tri_len);
    let mut curr_buf = uninit_vec::<W>(tri_len);
    let mut dp_prev = &mut prev_buf[..];
    let mut dp_curr = &mut curr_buf[..];

    for i in 0..n_syms {
        dp_prev[row_base[i] + i].write(W::ZERO);
        dp_curr[row_base[i] + i].write(W::ZERO);
    }
    for i in 0..(n_syms - 1) {
        let val = prefix[i + 2].sub(prefix[i]);
        dp_prev[row_base[i] + (i + 1)].write(val);
        dp_curr[row_base[i] + (i + 1)].write(val);
    }

    let md = usize::from(max_depth);
    let full_tables = md.saturating_sub(3);
    let mut opt_buf = uninit_vec::<u8>(full_tables * tri_len);

    // Heights `2 ..= max_depth - 2`: anti-diagonal band DP over packed upper triangles.
    for height in 2..md.saturating_sub(1) {
        let max_child = 1usize << (height - 1);
        let max_len_h = (1usize << height).min(n_syms);
        let opt_h = &mut opt_buf[(height - 2) * tri_len..(height - 1) * tri_len];

        if W::batch_height(
            &prefix[..=n_syms],
            n_syms,
            &row_base,
            dp_prev,
            dp_curr,
            opt_h,
            max_child,
            max_len_h,
        ) {
            core::mem::swap(&mut dp_prev, &mut dp_curr);
            continue;
        }

        // The two Knuth neighbors belong to the previous anti-diagonal. In increasing
        // i order, overwriting slot i preserves the next iteration's slots i+1 and i+2.
        let mut opt_diag = [0u8; MAX_SYMBOLS];
        for i in 0..(n_syms - 1) {
            opt_h[row_base[i] + (i + 1)].write(i as u8);
            opt_diag[i] = i as u8;
        }

        for d in 2..max_len_h {
            for i in 0..(n_syms - d) {
                let j = i + d;
                // SAFETY: i < j < n_syms <= MAX_SYMBOLS; each table stores the complete
                // upper triangle. The anti-diagonal below reads only the previous diagonal.
                let rb_i = unsafe { *row_base.get_unchecked(i) };
                let feas_lo = i.max(j.saturating_sub(max_child));
                let feas_hi = (j - 1).min(i + max_child - 1);
                // SAFETY: slots i and i+1 still hold opt(i,j-1) and opt(i+1,j),
                // respectively. Both were initialized by the preceding diagonal.
                let lo = usize::from(unsafe { *opt_diag.get_unchecked(i) }).max(feas_lo);
                // SAFETY: i+1 < n_syms <= MAX_SYMBOLS; this slot has not been overwritten.
                let hi = usize::from(unsafe { *opt_diag.get_unchecked(i + 1) })
                    .min(feas_hi)
                    .max(lo);
                // SAFETY: Every `split in lo..=hi` has child lengths `<= max_child`, written in `dp_prev`.
                let (best_cost, best_k) = unsafe {
                    min_split_rows(dp_prev.get_unchecked(rb_i..), dp_prev, &row_base, j, lo, hi)
                };
                // SAFETY: prefix has n_syms+1 entries; row/column addresses are the same
                // allocated upper-triangle cell (i,j), within their tri_len allocations.
                unsafe {
                    let total = prefix
                        .get_unchecked(j + 1)
                        .sub(*prefix.get_unchecked(i))
                        .add(best_cost);
                    dp_curr.get_unchecked_mut(rb_i + j).write(total);
                    opt_h.get_unchecked_mut(rb_i + j).write(best_k as u8);
                    *opt_diag.get_unchecked_mut(i) = best_k as u8;
                }
            }
        }

        core::mem::swap(&mut dp_prev, &mut dp_curr);
    }

    // Reuse the preceding height's spare row buffer for the one final transpose.
    let (last_row, mut final_col) = if md.saturating_sub(3) & 1 == 0 {
        (prev_buf, curr_buf)
    } else {
        (curr_buf, prev_buf)
    };
    let dp_prev = &last_row[..];
    // Build only the initialized final band for the penultimate prefix/suffix solve.
    let final_max_len = (1usize << (md.saturating_sub(2))).min(n_syms);
    for span in 0..final_max_len {
        for i in 0..n_syms - span {
            let j = i + span;
            // SAFETY: spans shorter than final_max_len are initialized in the final row band.
            let value = unsafe { dp_prev[row_base[i] + j].assume_init() };
            final_col[col_off[j] + i].write(value);
        }
    }
    let dp_prev_col = &final_col[..];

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

    fn collect_compiled_depths(
        tree: &PivcoTree,
        node_idx: u16,
        cur_depth: u8,
        out: &mut [u8; MAX_SYMBOLS],
    ) {
        match &tree.nodes[usize::from(node_idx)] {
            PivcoNode::SingleLeaf { sym } => {
                out[usize::from(*sym)] = cur_depth;
            }
            PivcoNode::Flat { depth, base_rank } => {
                for &sym in &tree.flat_c2s(*base_rank)[..1usize << *depth] {
                    out[usize::from(sym)] = cur_depth + *depth;
                }
            }
            PivcoNode::Internal {
                left_child,
                right_child,
                ..
            } => {
                match left_child {
                    ChildSpec::Leaf(sym) => out[usize::from(*sym)] = cur_depth + 1,
                    ChildSpec::Node(idx) => {
                        collect_compiled_depths(tree, u16::from(*idx), cur_depth + 1, out);
                    }
                }
                match right_child {
                    ChildSpec::Leaf(sym) => out[usize::from(*sym)] = cur_depth + 1,
                    ChildSpec::Node(idx) => {
                        collect_compiled_depths(tree, u16::from(*idx), cur_depth + 1, out);
                    }
                }
            }
        }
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
        let mut compiled_depths = [0u8; MAX_SYMBOLS];
        collect_compiled_depths(&tree, 0, 0, &mut compiled_depths);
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
        let mut depths = [0u8; MAX_SYMBOLS];
        collect_compiled_depths(&tree_fib, 0, 0, &mut depths);
        assert!(
            depths[..40]
                .iter()
                .all(|&d| (1..=MAX_TREE_DEPTH).contains(&d))
        );
        assert_eq!(PivcoTree::from_bytes(&tree_fib.to_bytes())?, tree_fib);
        Ok(())
    }
}

#[cfg(target_arch = "x86_64")]
#[path = "tree_simd_op.rs"]
mod op_batch;
