// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Joint Huffman code-length / flat-subtree shape optimization (`JointEffort`).
//!
//! Reshapes length-limited (`<= 11`) Huffman code lengths before flat-aware tree construction to
//! favor larger `2^d` (`d in 2..=8`) flat subtrees and fewer internal wavelet-tree merges while
//! guarding compressed size within `+1.5%` and requiring at least a `10%` modeled decode speedup.

use alloc::vec::Vec;
use core::mem::MaybeUninit;

use num_traits::float::FloatCore;

use crate::bytes::log2_f64;
use crate::tree::MAX_SYMBOLS;
use crate::tree::MAX_TREE_DEPTH;
use crate::tree::min_depth_for_leaves;
use crate::tree::radix_sort_packed_u64;
use crate::wire::TreeOpcode;

/// Maximum internal split depth for shallow flat-skeleton trees ([`JointEffort::Shallow`]).
///
/// Each step trades compression ratio for higher encode/decode throughput while remaining 100%
/// wire-compatible with standard `PivcoTree` decoders:
/// - [`ShallowDepth::D0`]: 0 internal splits — single `Flat(ceil(log2(sigma)))` root for
///   `sigma >= 3` (1 fused pass; binary `sigma == 2` uses a single 1-bit split since flat opcodes
///   start at depth 2).
/// - [`ShallowDepth::D1`]: `<= 1` internal split (`I(F(a), F(b))`).
/// - [`ShallowDepth::D2`]: `<= 2` internal splits (up to 4 flat buckets).
/// - [`ShallowDepth::D3`]: globally optimal depth-3 flat skeleton (up to 8 flat/leaf buckets).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum ShallowDepth {
    /// 0 internal splits — single `Flat` root (fastest encode/decode, bitpacking tier).
    D0 = 0,
    /// `<= 1` internal split — 2 flat buckets.
    D1 = 1,
    /// `<= 2` internal splits — 2–4 flat buckets.
    D2 = 2,
    /// Depth-3 Lagrangian DP — up to 8 flat/leaf buckets (near-Huffman ratio, ~1.5x faster).
    D3 = 3,
}

/// Effort tier for joint Huffman code-length / flat-subtree shape optimization
/// (inspired by `pivco_joint_optimize_lengths` in `pivco-huffman`).
///
/// Encoder-side only: reshapes per-symbol code lengths (`<= 11`) before flat-aware tree
/// construction, producing zero wire-format changes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum JointEffort {
    /// Plain length-limited Huffman (no joint length/shape optimization).
    #[default]
    Plain,
    /// Guarded flat-skeleton search for throughput. Tries shallow candidates within 3%
    /// of plain Huffman's modeled raw code bits, then retains plain Huffman if none fit.
    /// This is a tree-planning budget, not a bound on final container size or PHA payloads.
    Fast,
    /// Coarse grouped slot-DP (`g = 2` for `sigma <= 64`, `g = 4` for `<= 128`, `g = 8` for `> 128`).
    Coarse,
    /// Auto-grouped slot-DP (`g = 1` for `sigma <= 64`, `g = 2` for `<= 128`, `g = 4` for `> 128`).
    Auto,
    /// Exact ungrouped slot-DP (`g = 1` for all alphabet sizes).
    Exact,
    /// Shallow flat-skeleton tree bounded to [`ShallowDepth`] (`D0..=D3`), bypassing plain Huffman
    /// and full slot-DP to trade compression ratio for encode/decode speed.
    Shallow(ShallowDepth),
}

impl JointEffort {
    /// Returns `true` for [`Self::Shallow`] modes that bypass plain Huffman and full slot-DP.
    #[inline]
    #[must_use]
    pub const fn is_shallow_flat(self) -> bool {
        matches!(self, Self::Shallow(_))
    }
}

/// Maximum chunk power `b` in the slot-DP (`2^8 = 256 = MAX_SYMBOLS`).
const JL_MAX_FLAT: usize = TreeOpcode::MAX_FLAT_DEPTH as usize;
/// Upper bound on realized chunks for one Kraft-complete decomposition.
const JL_MAX_CHUNKS: usize = 64;

const JL_LAMBDA: f64 = 0.1;
const JL_GUARD_BITS: f64 = 1.015;
const JL_GUARD_TIME: f64 = 0.90;
const JL_GAMMA: f64 = 170.0;
const JL_MU_CST: f64 = 1.0;
const JL_FSE_TAU: f64 = 4.0;
const JL_FSE_ETA: f64 = 0.85;
const JL_FSE_WMIN: f64 = 64.0;

/// Effective per-symbol flat-kernel overhead `kappa[b]`: every `b in 0..=8` maps directly to a
/// native leaf, sibling pair, or `Flat(2..=8)` node without splitting (`MAX_FLAT_DEPTH = 8`),
/// matching `joint_defaults.kappa = {0}` in `pivco-huffman`.
const JL_KAPPA_EFF: [f64; JL_MAX_FLAT + 1] = [0.0; JL_MAX_FLAT + 1];

/// Valid terminal powers `a` in shallow flat skeletons: single leaf (`0`) or `Flat(2..=7)`.
const FLAT_POWS: [u8; 7] = [0, 2, 3, 4, 5, 6, 7];

#[derive(Clone, Copy, Default)]
struct JlChunk {
    depth: u8,
    bit: u8,
    weight: f64,
}

/// Simulates the exact bottom-up merge tree realized by `build_flat_aware_tree` on a
/// `depth`-sorted slice of chunks, returning `(time, weight, is_internal)`.
fn sim_subtree_time(
    chunks: &[JlChunk],
    idx: &mut usize,
    depth: u8,
    scale: f64,
    pha_enabled: bool,
    recs: &mut usize,
) -> (f64, f64, bool) {
    if depth > MAX_TREE_DEPTH {
        return (0.0, 0.0, true);
    }
    if *idx < chunks.len() && chunks[*idx].depth == depth {
        let c = chunks[*idx];
        *idx += 1;
        if c.bit == 0 {
            return (0.0, c.weight, false);
        }
        *recs += 1;
        return (c.weight * JL_KAPPA_EFF[usize::from(c.bit)], c.weight, true);
    }

    *recs += 1;
    let (tl, wl, kl) = sim_subtree_time(chunks, idx, depth + 1, scale, pha_enabled, recs);
    let (tr, wr, kr) = sim_subtree_time(chunks, idx, depth + 1, scale, pha_enabled, recs);
    let w = wl + wr;
    let mut t = if !kl || !kr { w * JL_MU_CST } else { w };

    if pha_enabled && JL_FSE_TAU > 0.0 && w > 0.0 {
        let wb = w * scale;
        if wb >= JL_FSE_WMIN {
            let q = wl / w;
            if q > 0.0 && q < 1.0 {
                let h2 = -(q * log2_f64(q) + (1.0 - q) * log2_f64(1.0 - q));
                if 1.0 - h2 > (1.0 - JL_FSE_ETA) + 16.0 / wb {
                    t += JL_FSE_TAU * w;
                }
            }
        }
    }
    (t + tl + tr, w, true)
}

/// Scales a count down into `u32` range using the histogram-wide `shift`.
#[inline]
fn scaled_count(count: u64, shift: u32) -> u64 {
    if count == 0 {
        0
    } else {
        (count >> shift).max(1)
    }
}

/// Computes the realized chunk list for `code_lens` matching `build_flat_aware_tree` (ascending
/// symbol order within each length class, largest set bit first, up to `MAX_FLAT_DEPTH = 8`).
fn realized_chunks(
    code_lens: &[u8; MAX_SYMBOLS],
    counts: &[u64; MAX_SYMBOLS],
    shift: u32,
    out: &mut [JlChunk; JL_MAX_CHUNKS],
) -> Option<(usize, f64)> {
    let max_l = usize::from(MAX_TREE_DEPTH);
    let mut cnt = [0usize; MAX_TREE_DEPTH as usize + 1];
    for &len in code_lens {
        let l = usize::from(len);
        if (1..=max_l).contains(&l) {
            cnt[l] += 1;
        } else if l > max_l {
            return None;
        }
    }

    let mut start = [0usize; MAX_TREE_DEPTH as usize + 1];
    let mut end = [0usize; MAX_TREE_DEPTH as usize + 1];
    let mut rem = [0usize; MAX_TREE_DEPTH as usize + 1];
    let mut n = 0usize;

    for l in 1..=max_l {
        start[l] = n;
        for b in (0..=JL_MAX_FLAT).rev() {
            if (cnt[l] & (1usize << b)) == 0 {
                continue;
            }
            let depth = l.checked_sub(b)?;
            if n >= JL_MAX_CHUNKS {
                return None;
            }
            out[n] = JlChunk {
                depth: depth as u8,
                bit: b as u8,
                weight: 0.0,
            };
            n += 1;
        }
        end[l] = n;
        if start[l] < end[l] {
            rem[l] = 1usize << out[start[l]].bit;
        }
    }

    let mut weights = [0u64; JL_MAX_CHUNKS];
    for sym in 0..MAX_SYMBOLS {
        let l = usize::from(code_lens[sym]);
        if l == 0 || start[l] >= end[l] {
            continue;
        }
        let f = scaled_count(counts[sym], shift);
        weights[start[l]] = weights[start[l]].saturating_add(f);
        rem[l] -= 1;
        if rem[l] == 0 {
            start[l] += 1;
            if start[l] < end[l] {
                rem[l] = 1usize << out[start[l]].bit;
            }
        }
    }

    let mut total_bits = 0.0f64;
    for i in 0..n {
        let w = weights[i] as f64;
        out[i].weight = w;
        total_bits += w * f64::from(out[i].depth + out[i].bit);
    }
    Some((n, total_bits))
}

/// Kind-aware decode-time score for a realized chunk list.
fn chunk_list_time(
    chunks: &mut [JlChunk],
    pha_enabled: bool,
    block_size: usize,
    total_weight: f64,
) -> Option<f64> {
    if chunks.is_empty() {
        return None;
    }
    // Stable insertion sort by `depth` ascending (matches `build_flat_aware_tree`).
    for i in 1..chunks.len() {
        let cur = chunks[i];
        let mut j = i;
        while j > 0 && chunks[j - 1].depth > cur.depth {
            chunks[j] = chunks[j - 1];
            j -= 1;
        }
        chunks[j] = cur;
    }

    let bs = block_size.max(1) as f64;
    let scale = if total_weight > 0.0 {
        bs / total_weight
    } else {
        0.0
    };
    let mut idx = 0usize;
    let mut recs = 0usize;
    let (mut t, _, _) = sim_subtree_time(chunks, &mut idx, 0, scale, pha_enabled, &mut recs);
    if idx != chunks.len() {
        return None;
    }
    if JL_GAMMA > 0.0 {
        let blocks = FloatCore::ceil(total_weight / bs).max(1.0);
        t += JL_GAMMA * (recs as f64) * blocks;
    }
    Some(t)
}

/// Exact 32-bit reciprocal multipliers `ceil(2^32 / ((1 << h) - 1))` for `h in 2..=11`
/// (exact for all numerators `<= 256 << 11 = 524_288`).
const H_RECIP: [u64; 12] = {
    let mut t = [0u64; 12];
    let mut h = 2usize;
    while h < 12 {
        t[h] = (1u64 << 32).div_ceil((1u64 << h) - 1);
        h += 1;
    }
    t
};

/// Largest compact index `j` on diagonal `t` whose `k = 2*j + (t & 1)` can still place `sigma - k`
/// leaves through `t - k` open slots `h` levels above the deepest level.
#[inline]
fn dp_row_cap(t: usize, h: usize, sigma: usize) -> Option<usize> {
    let p = t & 1;
    let kcap = if h == 0 {
        t
    } else {
        let lhs = t << h;
        if lhs < sigma {
            return None;
        }
        let num = lhs - sigma;
        let q = if h == 1 {
            num
        } else {
            (((num as u64) * H_RECIP[h]) >> 32) as usize
        };
        q.min(t)
    };
    if kcap < p {
        return None;
    }
    Some((kcap - p) >> 1)
}

/// Validates global chunk-cost monotonicity and returns `b in 1..=bcap` sorted by ascending
/// `g(b) = lam * (kap[b] - b)` (ties broken by larger `b` first).
fn dp_take_order(
    lam: f64,
    kap: &[f64],
    bcap: usize,
    border: &mut [usize; JL_MAX_FLAT],
) -> Option<usize> {
    let mut g = [0.0f64; JL_MAX_FLAT + 1];
    let mut gmin = 0.0f64;
    let mut gmax = 0.0f64;
    for b in 0..=bcap {
        let val = lam * (kap[b] - (b as f64));
        g[b] = val;
        if b == 0 || val < gmin {
            gmin = val;
        }
        if b == 0 || val > gmax {
            gmax = val;
        }
    }
    if gmax - gmin > (1.0 + lam) * (1.0 - 1e-9) {
        return None;
    }
    let mut n = 0usize;
    for b in 1..=bcap {
        if g[b] > g[0] + 1e-12 {
            return None;
        }
        let mut i = n;
        n += 1;
        while i > 0
            && (g[border[i - 1]] > g[b]
                || (g[border[i - 1]].to_bits() == g[b].to_bits() && border[i - 1] < b))
        {
            border[i] = border[i - 1];
            i -= 1;
        }
        border[i] = b;
    }
    Some(n)
}

/// Maximum `sigma` kept entirely on the stack in [`solve_slot_dp`] (`80` covers every
/// [`JointEffort::Auto`] and [`JointEffort::Coarse`] call across `1..=256` symbols, including
/// grouped padding for bounded alphabets).
const MAX_STACK_DP_SIGMA: usize = 80;
const MAX_STACK_DP_W: usize = (MAX_STACK_DP_SIGMA >> 1) + 2;
const MAX_STACK_DP_PLANE: usize = (MAX_STACK_DP_SIGMA + 1) * MAX_STACK_DP_W;
const MAX_DP_W: usize = (MAX_SYMBOLS >> 1) + 2;
const MIN_SIMD_DPT_STRIDE: usize = 36;

/// Exact diagonal-major slot-ledger DP over `(k symbols placed, s open slots)` for
/// `J = sum_s n_s * (L_s + lam * (L_s - b_s + kap[b_s])) + tc`.
#[expect(clippy::too_many_arguments)]
fn solve_slot_dp(
    p_prefix: &[f64],
    sigma: usize,
    lam: f64,
    lmax: usize,
    bcap: usize,
    kap: &[f64],
    tc0: f64,
    tc1: f64,
    out_bl: &mut [u16; MAX_TREE_DEPTH as usize + 1],
) -> Option<f64> {
    solve_slot_dp_with_layout(
        p_prefix,
        sigma,
        lam,
        lmax,
        bcap,
        kap,
        tc0,
        tc1,
        out_bl,
        cfg!(target_arch = "x86_64"),
    )
}

#[expect(clippy::too_many_arguments, clippy::large_stack_arrays)]
fn solve_slot_dp_with_layout(
    p_prefix: &[f64],
    sigma: usize,
    lam: f64,
    lmax: usize,
    bcap: usize,
    kap: &[f64],
    tc0: f64,
    tc1: f64,
    out_bl: &mut [u16; MAX_TREE_DEPTH as usize + 1],
    triangular: bool,
) -> Option<f64> {
    if lmax == 0 || sigma < 2 || sigma > (1usize << lmax) {
        return None;
    }
    let mut border = [0usize; JL_MAX_FLAT];
    let nb = dp_take_order(lam, kap, bcap, &mut border)?;

    // Align row stride `w` to the register-resident SIMD sweep widths (`20` for `sigma <= 32`,
    // `36` for `sigma <= 64`) so `dp_sweep_row_simd` loads/stores full SIMD groups directly in
    // place without bounce buffers.
    let w = if sigma <= 32 {
        20
    } else {
        ((sigma >> 1) + 2).max(36)
    };
    let dpt_stride = w.max(MIN_SIMD_DPT_STRIDE);
    // Reachable column j never exceeds t/2. Compacting both cost and traceback
    // halves the wide Exact working set; non-x86 retains its padded SIMD rows.
    let mut row_offsets = [0usize; MAX_SYMBOLS + 2];
    for t in 0..=sigma {
        row_offsets[t + 1] = row_offsets[t] + if triangular { t / 2 + 1 } else { w };
    }
    let plane = row_offsets[sigma + 1];
    let dpt_len = 2 * (bcap + 1) * dpt_stride;

    let mut dpt = [MaybeUninit::<f32>::uninit(); 2 * (JL_MAX_FLAT + 1) * MAX_DP_W];
    if sigma <= MAX_STACK_DP_SIGMA {
        // Leave `cost` and `arch` uninitialized up front (`~88 KiB` saved): `solve_slot_dp_inner`
        // primes `tlo[1]..=thi[1]` of `cost` and writes every reachable `(l, t)` row before read.
        let mut cost = [MaybeUninit::<f32>::uninit(); MAX_STACK_DP_PLANE];
        let mut arch =
            [MaybeUninit::<u16>::uninit(); (MAX_TREE_DEPTH as usize) * MAX_STACK_DP_PLANE];
        solve_slot_dp_inner(
            p_prefix,
            sigma,
            lam,
            lmax,
            bcap,
            kap,
            tc0,
            tc1,
            &border[..nb],
            &row_offsets,
            triangular,
            w,
            dpt_stride,
            plane,
            &mut cost[..plane],
            &mut arch[..lmax * plane],
            &mut dpt[..dpt_len],
            out_bl,
        )
    } else {
        let mut cost = Vec::<MaybeUninit<f32>>::with_capacity(plane);
        let mut arch = Vec::<MaybeUninit<u16>>::with_capacity(lmax * plane);
        // SAFETY: `MaybeUninit<T>` requires no initialization; `solve_slot_dp_inner` initializes
        // every reachable `(l, t)` row before reading it.
        unsafe {
            cost.set_len(plane);
            arch.set_len(lmax * plane);
        }
        solve_slot_dp_inner(
            p_prefix,
            sigma,
            lam,
            lmax,
            bcap,
            kap,
            tc0,
            tc1,
            &border[..nb],
            &row_offsets,
            triangular,
            w,
            dpt_stride,
            plane,
            &mut cost,
            &mut arch,
            &mut dpt[..dpt_len],
            out_bl,
        )
    }
}

#[inline]
const fn dp_simd_row_len(jcap: usize, triangular: bool) -> usize {
    if triangular {
        jcap + 1
    } else if jcap < 20 {
        20
    } else if jcap < 36 {
        36
    } else {
        jcap + 1
    }
}

#[expect(clippy::too_many_arguments, clippy::many_single_char_names)]
fn solve_slot_dp_inner(
    p_prefix: &[f64],
    sigma: usize,
    lam: f64,
    lmax: usize,
    bcap: usize,
    kap: &[f64],
    tc0: f64,
    tc1: f64,
    border: &[usize],
    row_offsets: &[usize; MAX_SYMBOLS + 2],
    triangular: bool,
    w: usize,
    dpt_stride: usize,
    plane: usize,
    cost: &mut [MaybeUninit<f32>],
    arch: &mut [MaybeUninit<u16>],
    dpt: &mut [MaybeUninit<f32>],
    out_bl: &mut [u16; MAX_TREE_DEPTH as usize + 1],
) -> Option<f64> {
    // Precompute chunk frequency slices `dpt[parity][b][j] = P[k + 2^b] - P[k]`.
    for p in 0..2 {
        let b0_base = p * (bcap + 1) * dpt_stride;
        dpt[b0_base..b0_base + dpt_stride].fill(MaybeUninit::new(0.0));
        for b in 1..=bcap {
            let cnk = 1usize << b;
            let base = (p * (bcap + 1) + b) * dpt_stride;
            // The live frequency range is contiguous. Bound it once, leaving
            // a branch-free subtraction loop and a vectorizable zero suffix.
            let live = if cnk + p <= sigma {
                (sigma - cnk - p) / 2 + 1
            } else {
                0
            };
            debug_assert!(live <= w);
            for j in 0..live {
                let k = 2 * j + p;
                dpt[base + j].write((p_prefix[k + cnk] - p_prefix[k]) as f32);
            }
            dpt[base + live..base + dpt_stride].fill(MaybeUninit::new(0.0));
        }
    }
    // SAFETY: Every element of `dpt[..2 * (bcap + 1) * dpt_stride]` was initialized above.
    let dpt = unsafe { core::slice::from_raw_parts(dpt.as_ptr().cast::<f32>(), dpt.len()) };
    let wide_avx2 = sigma >= 128 && crate::simd::packed_dp_available();
    let mut dp0 = [0.0f32; MAX_SYMBOLS + 1];
    for k in 1..=sigma {
        dp0[k] = (p_prefix[k] - p_prefix[k - 1]) as f32;
    }

    let mut tlo = [0usize; MAX_TREE_DEPTH as usize + 1];
    let mut thi = [0usize; MAX_TREE_DEPTH as usize + 1];
    for l in 1..=lmax {
        let h = lmax - l;
        thi[l] = (1usize << l).min(sigma);
        tlo[l] = ((sigma + (1usize << h) - 1) >> h).max(1);
    }

    // Lazy init: only the level-1 band rows (`t in tlo[1]..=thi[1]`) need priming; the doubling
    // transition initializes every reachable row `[0..=jcap2]` of subsequent levels before read.
    for t in tlo[1]..=thi[1] {
        cost[row_offsets[t]..row_offsets[t + 1]].fill(MaybeUninit::new(f32::INFINITY));
    }
    cost[row_offsets[2]] = MaybeUninit::new(0.0f32);

    for l in 1..=lmax {
        let h = lmax - l;
        let bmax = l.min(bcap);
        let arch_l_off = (l - 1) * plane;

        let mut a_row = [0.0f32; 9];
        for &b in border {
            if b <= bmax {
                a_row[b] = ((l as f64) + lam * (((l - b) as f64) + kap[b])) as f32;
            }
        }
        let packed_sweep = if wide_avx2 {
            let parity_len = (bcap + 1) * dpt_stride;
            Some(crate::simd::PackedDpSweep::new(
                border,
                bmax,
                &a_row,
                tc1 as f32,
                [&dpt[..parity_len], &dpt[parity_len..]],
                dpt_stride,
            )?)
        } else {
            None
        };
        for t in tlo[l]..=thi[l] {
            let Some(jcap) = dp_row_cap(t, h, sigma) else {
                continue;
            };
            let p = t & 1;
            let row_off = row_offsets[t];
            let prow_off = arch_l_off + row_off;
            let simd_len = dp_simd_row_len(jcap, triangular);
            let dpt_p_off = p * (bcap + 1) * dpt_stride;
            let dpt_p_end = dpt_p_off + (bcap + 1) * dpt_stride;
            // SAFETY: Every `cost[row_off..row_off + simd_len]` was initialized either by the
            // level-1 priming loop (`l == 1`) or by level `l - 1`'s doubling transition (`l >= 2`),
            // with `+inf` beyond `jcap`.
            let simd_row = unsafe {
                core::slice::from_raw_parts_mut(
                    cost[row_off..row_off + simd_len].as_mut_ptr().cast::<f32>(),
                    simd_len,
                )
            };
            let simd_picks = &mut arch[prow_off..prow_off + simd_len];
            if wide_avx2 && jcap >= 32 {
                let packed_len = 8 * (jcap + 1).div_ceil(8);
                // SAFETY: At jcap >= 32 the packed planes take at most jcap+8
                // bytes, fitting the 2*(jcap+1) bytes of this archived u16 row.
                // The kernel initializes every byte before any traceback read.
                let marks = unsafe {
                    core::slice::from_raw_parts_mut(
                        simd_picks.as_mut_ptr().cast::<MaybeUninit<u8>>(),
                        packed_len,
                    )
                };
                packed_sweep.as_ref()?.apply(p, simd_row, marks, jcap);
                continue;
            }
            if crate::simd::dp_sweep_row_simd(
                simd_row,
                simd_picks,
                jcap,
                border,
                bmax,
                &a_row[..=bmax],
                tc1 as f32,
                &dpt[dpt_p_off..dpt_p_end],
                dpt_stride,
            ) {
                continue;
            }

            let row = &mut simd_row[..=jcap];
            let prow = &mut simd_picks[..=jcap];

            prow.fill(MaybeUninit::new(0));
            // SAFETY: `prow[..=jcap]` was just initialized to `0`.
            let prow_init = unsafe {
                core::slice::from_raw_parts_mut(prow.as_mut_ptr().cast::<u16>(), jcap + 1)
            };

            for &b in border {
                if b > bmax {
                    continue;
                }
                let jstep = 1usize << (b - 1);
                if jcap < jstep {
                    continue;
                }
                let jhi = jcap - jstep;
                let a = a_row[b];
                let tc = tc1 as f32;
                let dpb_off = dpt_p_off + b * dpt_stride;
                let bit = 1u16 << b;

                // 0/1 in-place sweep: iterate `j` descending so written destinations are never
                // re-read as sources for the same chunk type.
                for j in (0..=jhi).rev() {
                    let v = row[j];
                    if !v.is_finite() {
                        continue;
                    }
                    let cand = v + a * dpt[dpb_off + j] + tc;
                    let dst = j + jstep;
                    if cand < row[dst] {
                        row[dst] = cand;
                        prow_init[dst] = prow_init[j] | bit;
                    }
                }
            }
        }

        if l == lmax {
            break;
        }

        // Doubling transition `s' = 2s` with the `b = 0` lone-leaf take folded into parity.
        let a0 = ((l as f64) * (1.0 + lam) + lam * kap[0]) as f32;
        let tcz = tc0 as f32;
        for tp in (tlo[l + 1]..=thi[l + 1]).rev() {
            let Some(jcap2) = dp_row_cap(tp, h - 1, sigma) else {
                continue;
            };
            let pp = tp & 1;
            let nrow_off = row_offsets[tp];
            let row_end = dp_simd_row_len(jcap2, triangular);
            let t0 = usize::midpoint(tp, pp);
            if thi[l] < t0 {
                cost[nrow_off..nrow_off + row_end].fill(MaybeUninit::new(f32::INFINITY));
                continue;
            }
            let jlo = tlo[l].saturating_sub(t0);
            let jhi2 = (thi[l] - t0).min(jcap2);
            if jhi2 + 1 < row_end {
                cost[nrow_off + jhi2 + 1..nrow_off + row_end].fill(MaybeUninit::new(f32::INFINITY));
            }
            if jlo > 0 {
                cost[nrow_off..nrow_off + jlo].fill(MaybeUninit::new(f32::INFINITY));
            }
            // SAFETY: Every source cell read for `jp2 in jlo..=jhi2` has `t1 in tlo[l]..=thi[l]`
            // and `src_j <= dp_row_cap(t1, h, sigma)`, so it was initialized at level `l`.
            if jlo <= jhi2
                && unsafe {
                    if triangular {
                        crate::simd::dp_double_row_triangular_simd(
                            cost, nrow_off, jlo, jhi2, t0, pp, a0, tcz, &dp0,
                        )
                    } else {
                        crate::simd::dp_double_row_simd(
                            cost, w, nrow_off, jlo, jhi2, t0, pp, a0, tcz, &dp0,
                        )
                    }
                }
            {
                continue;
            }
            for jp2 in (jlo..=jhi2).rev() {
                let k1 = 2 * jp2 + pp;
                let t1 = t0 + jp2;
                // SAFETY: `t1 in tlo[l]..=thi[l]` and `src_j <= dp_row_cap(t1, h, sigma)` because
                // `(k1, tp - k1)` descends from `(k1 or k1 - 1, t1 - k1_prev)` which can still
                // place `sigma - k1` leaves in `h` remaining doublings.
                let val = if ((t1 ^ k1) & 1) == 0 {
                    let src_j = (k1 - (t1 & 1)) >> 1;
                    unsafe { cost[row_offsets[t1] + src_j].assume_init() }
                } else if k1 == 0 {
                    f32::INFINITY
                } else {
                    let src_j = (k1 - 1 - (t1 & 1)) >> 1;
                    (unsafe { cost[row_offsets[t1] + src_j].assume_init() }) + a0 * dp0[k1] + tcz
                };
                cost[nrow_off + jp2] = MaybeUninit::new(val);
            }
        }
    }

    let term_j = sigma >> 1;
    // SAFETY: `sigma in tlo[lmax]..=thi[lmax]` and `term_j <= dp_row_cap(sigma, 0, sigma)`.
    let total_j = f64::from(unsafe { cost[row_offsets[sigma] + term_j].assume_init() });
    if !total_j.is_finite() {
        return None;
    }

    // Backtrack from terminal `(k = sigma, s = 0)` to level-1 entry `(k = 0, s = 2)`.
    let mut k = sigma;
    let mut s = 0usize;
    for l in (1..=lmax).rev() {
        let t = k + s;
        let p = t & 1;
        let arow_off = (l - 1) * plane + row_offsets[t];
        // SAFETY: Every state visited on the optimal path from `cost[row_offsets[sigma] + term_j] < +inf`
        // lies inside `tlo[l]..=thi[l]` and `<= dp_row_cap(t, lmax - l, sigma)`, so `arch` was initialized.
        let odd = ((k ^ t) & 1) != 0;
        let j = if odd { (k - 1 - p) >> 1 } else { (k - p) >> 1 };
        let jcap = dp_row_cap(t, lmax - l, sigma)?;
        let picked = if wide_avx2 && jcap >= 32 {
            // SAFETY: This level/row used the packed kernel, which initialized
            // all eight decision planes before returning.
            let marks = unsafe {
                core::slice::from_raw_parts(
                    arch.as_ptr().add(arow_off).cast::<u8>(),
                    8 * (jcap + 1).div_ceil(8),
                )
            };
            crate::simd::dp_trace_packed(marks, jcap, border, l.min(bcap), j)
        } else {
            unsafe { arch[arow_off + j].assume_init() }
        };
        let bl = picked | u16::from(odd);
        out_bl[l] = bl;
        let mut c_l = 0usize;
        for b in 0..=JL_MAX_FLAT {
            if (bl & (1u16 << b)) != 0 {
                c_l += 1usize << b;
            }
        }
        k -= c_l;
        s += c_l;
        if l > 1 {
            s >>= 1;
        }
    }
    debug_assert_eq!(k, 0);
    debug_assert_eq!(s, 2);
    Some(total_j)
}

#[derive(Clone, Copy, Default)]
struct DealChunk {
    cost: f64,
    len: u8,
    b: u8,
    size: usize,
}

/// Scales `counts[..sym_bound]` into `<= max_bits`-bit positive frequencies, packs
/// `(u64::from(!f) << 8) | sym` into `keys[..sigma]`, and sorts descending by frequency
/// (ascending by symbol on ties). Returns `None` if all counts are zero.
fn pack_and_sort_active_symbols(
    counts: &[u64; MAX_SYMBOLS],
    sym_bound: usize,
    max_bits: u32,
    keys: &mut [u64; MAX_SYMBOLS],
) -> Option<usize> {
    let max_count = counts[..sym_bound].iter().copied().max().unwrap_or(0);
    if max_count == 0 {
        return None;
    }
    let shift = (64 - max_count.leading_zeros()).saturating_sub(max_bits);

    let mut sigma = 0usize;
    let mut first_inv_f = 0u32;
    let mut diff_mask = 0u32;
    for (sym, &c) in counts[..sym_bound].iter().enumerate() {
        if c > 0 {
            let f = ((c >> shift).max(1)) as u32;
            let inv_f = !f;
            if sigma == 0 {
                first_inv_f = inv_f;
            } else {
                diff_mask |= inv_f ^ first_inv_f;
            }
            keys[sigma] = (u64::from(inv_f) << 8) | (sym as u64);
            sigma += 1;
        }
    }
    radix_sort_packed_u64(&mut keys[..sigma], u64::from(diff_mask));
    Some(sigma)
}

/// Appends unused symbols `< sym_bound` (with `counts[s] == 0`) into `syms[sigma..target_len]`.
/// Returns `false` if fewer than `target_len - sigma` unused symbols exist.
fn append_ghost_symbols(
    counts: &[u64; MAX_SYMBOLS],
    sym_bound: usize,
    sigma: usize,
    target_len: usize,
    syms: &mut [u8; MAX_SYMBOLS],
) -> bool {
    let mut cur = sigma;
    for (s, &c) in counts[..sym_bound].iter().enumerate() {
        if cur >= target_len {
            break;
        }
        if c == 0 {
            syms[cur] = s as u8;
            cur += 1;
        }
    }
    cur >= target_len
}

/// Choose a bounded-size flat skeleton. `code_lens` contains plain Huffman lengths.
fn build_fast_flat_lens(
    counts: &[u64; MAX_SYMBOLS],
    code_lens: &mut [u8; MAX_SYMBOLS],
    max_syms: usize,
    max_depth: u8,
) -> bool {
    let weights = &counts[..max_syms.min(MAX_SYMBOLS)];
    let active = weights.iter().filter(|&&n| n > 0).count();
    if active <= 8 {
        return false;
    }
    let bits = |lens: &[u8; MAX_SYMBOLS]| {
        weights
            .iter()
            .zip(lens)
            .map(|(&n, &l)| u128::from(n) * u128::from(l))
            .sum::<u128>()
    };
    let budget = bits(code_lens) * 10300 / 10000;
    let total: u128 = weights.iter().map(|&n| u128::from(n)).sum();
    let largest = u128::from(weights.iter().copied().max().unwrap_or(0));
    let mut candidate = [0u8; MAX_SYMBOLS];
    if largest * 2 >= total {
        // A dominant leaf occupies half the slots. Search only its remaining half.
        if build_flat_skeleton_lens::<32, 12, true>(counts, &mut candidate, max_syms, max_depth)
            && bits(&candidate) <= budget
        {
            *code_lens = candidate;
            return true;
        }
    } else {
        // Near-full broad alphabets benefit from the extra flexibility before depth 3.
        let broad = active >= 224 && largest * 4 < total;
        if broad
            && build_flat_skeleton_lens::<16, 4, false>(counts, &mut candidate, max_syms, max_depth)
            && bits(&candidate) <= budget
        {
            *code_lens = candidate;
            return true;
        }
        if build_flat_skeleton_lens::<8, 2, false>(counts, &mut candidate, max_syms, max_depth)
            && bits(&candidate) <= budget
        {
            *code_lens = candidate;
            return true;
        }
        if !broad
            && build_flat_skeleton_lens::<16, 4, false>(counts, &mut candidate, max_syms, max_depth)
            && bits(&candidate) <= budget
        {
            *code_lens = candidate;
            return true;
        }
        if build_flat_skeleton_lens::<16, 2, false>(counts, &mut candidate, max_syms, max_depth)
            && bits(&candidate) <= budget
        {
            *code_lens = candidate;
            return true;
        }
    }
    false
}

/// Minimum-cost flat skeleton on 8, 16, or 32 deepest-level slots. Terminals are leaves or
/// power-of-two flat subtrees, with a penalty for internal splits. Uses at most 32 KiB of
/// stack cost rows and no heap allocation. MAJORITY fixes a dominant leaf at depth one.
fn build_flat_skeleton_lens<const SLOTS: usize, const PENALTY: u32, const MAJORITY: bool>(
    counts: &[u64; MAX_SYMBOLS],
    code_lens: &mut [u8; MAX_SYMBOLS],
    max_syms: usize,
    max_depth: u8,
) -> bool {
    debug_assert!(matches!(SLOTS, 8 | 16 | 32));
    // Integer objective: 16 * code length + PENALTY * internal depth.
    let depths = [
        (1u8, SLOTS / 2),
        (2, SLOTS / 4),
        (3, SLOTS / 8),
        (4, SLOTS / 16),
        (5, SLOTS / 32),
    ];
    let depths = &depths[..SLOTS.ilog2() as usize];

    let sym_bound = max_syms.min(MAX_SYMBOLS);
    // Scale each count to 15 bits so total < 2^23 and every weighted transition fits u32.
    let mut keys = [0u64; MAX_SYMBOLS];
    let Some(sigma) = pack_and_sort_active_symbols(counts, sym_bound, 15, &mut keys) else {
        return false;
    };
    if sigma <= 1 {
        return false;
    }
    if sigma <= 2 {
        return build_shallow_flat_lens(counts, code_lens, 2, max_syms, max_depth);
    }

    let mut pf = [0u32; MAX_SYMBOLS + 1];
    for i in 0..sigma {
        let f = !(keys[i] >> 8) as u32;
        pf[i + 1] = pf[i].saturating_add(f);
    }
    let total = pf[sigma];

    // Baseline: single Flat(ceil(log2(sigma))) at internal depth 0 (zero split penalty).
    let d0 = min_depth_for_leaves(sigma);
    let n0 = 1usize << d0;
    let flat0_cost = if n0 <= sym_bound && d0 <= max_depth {
        total.saturating_mul(16 * u32::from(d0))
    } else {
        u32::MAX
    };

    // `dp[s][k]` = min Lagrangian cost to cover `k < sigma` most-frequent symbols using `s`
    // deepest-level slots. Any transition reaching `nk >= sigma` covers all active symbols and directly
    // updates `best_*` (padding the remaining `SLOTS - ns` slots with `rem_slots.count_ones()`
    // zero-weight ghost leaves).
    let mut dp = [[u32::MAX; MAX_SYMBOLS]; SLOTS];
    dp[0][0] = 0;
    let start = if MAJORITY && u64::from(pf[1]) * 2 >= u64::from(total) {
        dp[SLOTS / 2][1] = pf[1] * (16 + PENALTY);
        SLOTS / 2
    } else {
        0
    };

    let mut best_bits = flat0_cost;
    let mut best_end: Option<(usize, usize, u32)> = None; // (ns, nk, packed_choice)

    // Each internal depth consumes its share of the deepest-level slots.
    for s in start..SLOTS {
        // Keep only sparse rows as a list. Dense sweeps handle unreachable
        // states directly, so stop scanning once we have enough for a sweep.
        let mut reachable = [0u8; 16];
        let mut n_reach = 0;
        for (k, &v) in dp[s][..sigma].iter().enumerate() {
            if v != u32::MAX {
                reachable[n_reach] = k as u8;
                n_reach += 1;
                if n_reach == reachable.len() {
                    break;
                }
            }
        }
        if n_reach == 0 {
            continue;
        }
        let dense = n_reach == reachable.len();
        for &(int_d, slot_cost) in depths {
            let ns = s + slot_cost;
            if ns > SLOTS {
                continue;
            }
            let rem_ghosts = (SLOTS - ns).count_ones() as usize;
            let split_pen = PENALTY * u32::from(int_d);
            for &a in &FLAT_POWS {
                // Larger powers only increase code length and leaf count.
                let code_len = int_d + a;
                if code_len > max_depth {
                    break;
                }
                let cnt = 1usize << a;
                let Some(max_k_total) = sym_bound.checked_sub(cnt + rem_ghosts) else {
                    break;
                };
                let unit_cost = 16 * u32::from(code_len) + split_pen;
                let packed_meta = ((s as u32) << 23) | (u32::from(code_len) << 9) | (cnt as u32);
                let limit = (max_k_total + 1).min(sigma);
                let terminal = sigma.saturating_sub(cnt);
                if dense {
                    // Keep regular updates separate from the final, possibly
                    // padded subtree. Only a terminal can use the last slot.
                    let end = terminal.min(limit);
                    if ns < SLOTS && end != 0 {
                        let (source, destination) = dp.split_at_mut(ns);
                        crate::simd::shallow_cost_row(
                            &source[s][..end],
                            &pf[..=sigma],
                            cnt,
                            unit_cost,
                            &mut destination[0][cnt..cnt + end],
                        );
                    }
                    // Reduce the contiguous terminal range before recovering
                    // its first winning predecessor. Equal costs keep the
                    // earlier transition, as in the sparse loop.
                    let mut costs = dp[s][end..limit]
                        .iter()
                        .zip(&pf[end..limit])
                        .map(|(&base, &lo)| base.saturating_add((total - lo) * unit_cost));
                    if let Some(cheapest) = costs.clone().min()
                        && cheapest < best_bits
                    {
                        let k = end
                            + costs
                                .position(|cost| cost == cheapest)
                                .expect("minimum comes from a terminal");
                        best_bits = cheapest;
                        best_end = Some((ns, k + cnt, packed_meta | ((k as u32) << 14)));
                    }
                    continue;
                }
                for &index in &reachable[..n_reach] {
                    let k = usize::from(index);
                    if k >= limit {
                        break;
                    }
                    let nk = k + cnt;
                    let cost = dp[s][k].saturating_add((pf[nk.min(sigma)] - pf[k]) * unit_cost);
                    if nk >= sigma {
                        if cost < best_bits {
                            best_bits = cost;
                            best_end = Some((ns, nk, packed_meta | ((k as u32) << 14)));
                        }
                    } else if ns < SLOTS && cost < dp[ns][nk] {
                        dp[ns][nk] = cost;
                    }
                }
            }
        }
    }

    if best_bits == u32::MAX {
        return false;
    }

    // Collect symbol order: active symbols by descending frequency, then unused ghost symbols.
    let total_leaves = match best_end {
        None => n0,
        Some((ns, nk, _)) => nk + (SLOTS - ns).count_ones() as usize,
    };
    let mut syms = [0u8; MAX_SYMBOLS];
    for i in 0..sigma {
        syms[i] = (keys[i] & 0xFF) as u8;
    }
    if !append_ghost_symbols(counts, sym_bound, sigma, total_leaves, &mut syms) {
        return false;
    }

    code_lens.fill(0);
    let Some((end_slots, end_leaves, end_ch)) = best_end else {
        for &s in &syms[..n0] {
            code_lens[usize::from(s)] = d0;
        }
        return true;
    };

    // Fill any remaining slots (`SLOTS - end_slots`) with binary-decomposed zero-weight ghost leaves
    // (SLOTS / 2 -> depth 1, SLOTS / 4 -> depth 2, and so on).
    let rem_slots = SLOTS - end_slots;
    let mut g_pos = end_leaves;
    for &(depth, bit) in depths {
        if (rem_slots & bit) != 0 {
            code_lens[usize::from(syms[g_pos])] = depth;
            g_pos += 1;
        }
    }

    // Recover predecessors from the retained cost rows. Searching in transition order
    // preserves strict-less-than tie breaking without writing a choice table on every update.
    let mut packed = end_ch;
    let mut k = end_leaves;
    loop {
        let prev_s = (packed >> 23) as usize;
        let prev_k = ((packed >> 14) & 0x1FF) as usize;
        let cl = ((packed >> 9) & 0x1F) as u8;
        for &sym in &syms[prev_k..k] {
            code_lens[usize::from(sym)] = cl;
        }
        if prev_s == 0 {
            break;
        }
        k = prev_k;
        let target = dp[prev_s][prev_k];
        let mut found = None;
        'predecessor: for ps in 0..prev_s {
            for &(int_d, slots) in depths {
                if ps + slots != prev_s {
                    continue;
                }
                let rem_ghosts = (SLOTS - prev_s).count_ones() as usize;
                for &bit in &FLAT_POWS {
                    let cl = int_d + bit;
                    if cl > max_depth {
                        continue;
                    }
                    let cnt = 1usize << bit;
                    let Some(pk) = prev_k.checked_sub(cnt) else {
                        continue;
                    };
                    if pk + cnt + rem_ghosts > sym_bound {
                        continue;
                    }
                    let unit = 16 * u32::from(cl) + PENALTY * u32::from(int_d);
                    let candidate =
                        dp[ps][pk].saturating_add((pf[prev_k] - pf[pk]).saturating_mul(unit));
                    if candidate == target {
                        found = Some(
                            ((ps as u32) << 23)
                                | ((pk as u32) << 14)
                                | (u32::from(cl) << 9)
                                | (cnt as u32),
                        );
                        break 'predecessor;
                    }
                }
            }
        }
        packed = found.expect("reachable shallow DP predecessor");
    }
    true
}

/// Builds Kraft-exact code lengths for a shallow fixed-split flat skeleton (`max_splits in 0..=2`),
/// taking `< 1 us` (zero DP, zero heap allocations).
///
/// - `max_splits == 0` (`Flat`): `Flat(ceil(log2(sigma)))`.
/// - `max_splits == 1` (`ShallowDepth::D1`): best of `D0` and 1-split `I(F(a), F(b))`.
/// - `max_splits == 2` (`ShallowDepth::D2`): best of `D0`, 1-split, 2-split 3-flat `I(F(a), I(F(b), F(c)))`,
///   and 2-level 4-flat `I(I(F(a), F(b)), I(F(c), F(d)))` (every byte still traverses `<= 2`
///   internal splits).
fn build_shallow_flat_lens(
    counts: &[u64; MAX_SYMBOLS],
    code_lens: &mut [u8; MAX_SYMBOLS],
    max_splits: usize,
    max_syms: usize,
    max_depth: u8,
) -> bool {
    let sym_bound = max_syms.min(MAX_SYMBOLS);
    let mut keys = [0u64; MAX_SYMBOLS];
    let Some(sigma) = pack_and_sort_active_symbols(counts, sym_bound, 32, &mut keys) else {
        return false;
    };
    if sigma <= 1 {
        return false;
    }

    let mut pf = [0u64; MAX_SYMBOLS + 1];
    for i in 0..sigma {
        let f = !(keys[i] >> 8) as u32;
        pf[i + 1] = pf[i] + u64::from(f);
    }
    let total = pf[sigma];

    let d0 = min_depth_for_leaves(sigma);
    let n0 = 1usize << d0;
    let mut best_bits = if n0 <= sym_bound && d0 <= max_depth {
        total.saturating_mul(u64::from(d0))
    } else {
        u64::MAX
    };
    let mut best = [(n0, d0), (0, 0), (0, 0), (0, 0)];

    if max_splits >= 1 {
        for &a in &FLAT_POWS {
            let na = 1usize << a;
            if na >= sigma || 1 + a > max_depth {
                continue;
            }
            let b = min_depth_for_leaves(sigma - na);
            let b = if b == 1 { 2 } else { b };
            let nb = 1usize << b;
            if b > 8 || 1 + b > max_depth || na + nb > sym_bound {
                continue;
            }
            let bits = pf[na]
                .saturating_mul(u64::from(1 + a))
                .saturating_add((total - pf[na]).saturating_mul(u64::from(1 + b)));
            if bits < best_bits {
                best_bits = bits;
                best = [(na, 1 + a), (nb, 1 + b), (0, 0), (0, 0)];
            }
        }
    }

    if max_splits >= 2 {
        // 3-flat chain: `I(F(a), I(F(b), F(c)))` -> depths `(1+a, 2+b, 2+c)`.
        for &a in &FLAT_POWS {
            let na = 1usize << a;
            if na >= sigma || 1 + a > max_depth {
                continue;
            }
            for &b in &FLAT_POWS {
                let nb = 1usize << b;
                if na + nb >= sigma || 2 + b > max_depth {
                    continue;
                }
                let c = min_depth_for_leaves(sigma - na - nb);
                let c = if c == 1 { 2 } else { c };
                let nc = 1usize << c;
                if c > 8 || 2 + c > max_depth || na + nb + nc > sym_bound {
                    continue;
                }
                let bits = pf[na]
                    .saturating_mul(u64::from(1 + a))
                    .saturating_add((pf[na + nb] - pf[na]).saturating_mul(u64::from(2 + b)))
                    .saturating_add((total - pf[na + nb]).saturating_mul(u64::from(2 + c)));
                if bits < best_bits {
                    best_bits = bits;
                    best = [(na, 1 + a), (nb, 2 + b), (nc, 2 + c), (0, 0)];
                }
            }
        }
        // 4-flat balanced 2-level tree: `I(I(F(a), F(b)), I(F(c), F(d)))` -> depths
        // `(2+a, 2+b, 2+c, 2+d)` with `a <= b <= c <= d` (still `<= 2` internal splits per byte!).
        for (ai, &a) in FLAT_POWS[..6].iter().enumerate() {
            let na = 1usize << a;
            if na >= sigma || 2 + a > max_depth {
                continue;
            }
            for (bi, &b) in FLAT_POWS[ai..6].iter().enumerate() {
                let nb = 1usize << b;
                if na + nb >= sigma || 2 + b > max_depth {
                    continue;
                }
                for &c in &FLAT_POWS[ai + bi..] {
                    let nc = 1usize << c;
                    let used = na + nb + nc;
                    if used >= sigma || 2 + c > max_depth {
                        continue;
                    }
                    let d = min_depth_for_leaves(sigma - used).max(c);
                    let d = if d == 1 { 2 } else { d };
                    let nd = 1usize << d;
                    if d > 8 || 2 + d > max_depth || used + nd > sym_bound {
                        continue;
                    }
                    let bits = pf[na]
                        .saturating_mul(u64::from(2 + a))
                        .saturating_add((pf[na + nb] - pf[na]).saturating_mul(u64::from(2 + b)))
                        .saturating_add((pf[used] - pf[na + nb]).saturating_mul(u64::from(2 + c)))
                        .saturating_add((total - pf[used]).saturating_mul(u64::from(2 + d)));
                    if bits < best_bits {
                        best_bits = bits;
                        best = [(na, 2 + a), (nb, 2 + b), (nc, 2 + c), (nd, 2 + d)];
                    }
                }
            }
        }
    }

    if best_bits == u64::MAX {
        return false;
    }

    let total_leaves: usize = best.iter().map(|&(n, _)| n).sum();
    let mut syms = [0u8; MAX_SYMBOLS];
    for i in 0..sigma {
        syms[i] = (keys[i] & 0xFF) as u8;
    }
    if !append_ghost_symbols(counts, sym_bound, sigma, total_leaves, &mut syms) {
        return false;
    }

    code_lens.fill(0);
    let mut pos = 0usize;
    for &(cnt, len) in &best {
        for &s in &syms[pos..pos + cnt] {
            code_lens[usize::from(s)] = len;
        }
        pos += cnt;
    }
    true
}

/// Reshapes length-limited (`<= 11`) Huffman `code_lens` to favor larger `2^d` flat subtrees and
/// fewer internal merges, adopting the candidate only if its modeled compressed bits stay within
/// `+1.5%` of baseline AND its modeled decode cost improves by at least `10%`.
///
/// Returns `true` if `code_lens` was updated, or `false` if the baseline was kept.
///
/// Ghost symbols added by grouped DP tiers ([`JointEffort::Coarse`] / [`JointEffort::Auto`]) are
/// strictly chosen from unused symbols `< max_syms`, so bounded-alphabet trees
/// remain valid under [`crate::PivcoTree::from_bytes_bounded`].
pub fn joint_optimize_lengths(
    counts: &[u64; MAX_SYMBOLS],
    code_lens: &mut [u8; MAX_SYMBOLS],
    effort: JointEffort,
    pha_enabled: bool,
    block_size: usize,
    max_syms: usize,
) -> bool {
    joint_optimize_lengths_bounded(
        counts,
        code_lens,
        effort,
        pha_enabled,
        block_size,
        max_syms,
        MAX_TREE_DEPTH,
    )
}

/// [`joint_optimize_lengths`] with an explicit leaf-depth bound `max_depth`.
pub(crate) fn joint_optimize_lengths_bounded(
    counts: &[u64; MAX_SYMBOLS],
    code_lens: &mut [u8; MAX_SYMBOLS],
    effort: JointEffort,
    pha_enabled: bool,
    block_size: usize,
    max_syms: usize,
    max_depth: u8,
) -> bool {
    if effort == JointEffort::Plain {
        return false;
    }
    if effort == JointEffort::Fast {
        return build_fast_flat_lens(counts, code_lens, max_syms, max_depth);
    }
    if let JointEffort::Shallow(depth) = effort {
        return match depth {
            ShallowDepth::D3 => {
                build_flat_skeleton_lens::<8, 6, false>(counts, code_lens, max_syms, max_depth)
            }
            ShallowDepth::D0 | ShallowDepth::D1 | ShallowDepth::D2 => {
                build_shallow_flat_lens(counts, code_lens, depth as usize, max_syms, max_depth)
            }
        };
    }
    let lmax_raw = usize::from(max_depth).min(usize::from(MAX_TREE_DEPTH));
    let sym_bound = max_syms.min(MAX_SYMBOLS);
    let max_count = counts[..sym_bound].iter().copied().max().unwrap_or(0);
    if max_count == 0 {
        return false;
    }
    let shift = (64 - max_count.leading_zeros()).saturating_sub(32);

    let mut keys = [0u64; MAX_SYMBOLS];
    let mut sigma = 0usize;
    let mut min_base_len = u8::MAX;
    let mut max_base_len = 0u8;
    let mut any_zero_len = false;
    let mut total_w_u64 = 0u64;
    let mut base_rbits_u64 = 0u64;
    let mut first_inv_f = 0u32;
    let mut diff_mask = 0u32;
    for sym in 0..sym_bound {
        let c = counts[sym];
        if c > 0 {
            let f = scaled_count(c, shift) as u32;
            let cl = code_lens[sym];
            let inv_f = !f;
            if sigma == 0 {
                first_inv_f = inv_f;
            } else {
                diff_mask |= inv_f ^ first_inv_f;
            }
            keys[sigma] = (u64::from(inv_f) << 8) | (sym as u64);
            sigma += 1;
            let fu = u64::from(f);
            total_w_u64 += fu;
            base_rbits_u64 += fu * u64::from(cl);
            if cl == 0 {
                any_zero_len = true;
            } else {
                min_base_len = min_base_len.min(cl);
                max_base_len = max_base_len.max(cl);
            }
        }
    }
    if sigma <= 3
        || lmax_raw == 0
        || sigma > (1usize << lmax_raw)
        || total_w_u64 == 0
        || any_zero_len
        || max_base_len == 0
        || max_base_len > MAX_TREE_DEPTH
        || (min_base_len == max_base_len
            && min_base_len <= JL_MAX_FLAT as u8
            && sigma == (1usize << min_base_len))
    {
        return false;
    }

    let lmax = lmax_raw.min(sigma - 1);
    let bcap = JL_MAX_FLAT.min(lmax);
    let total_weight = total_w_u64 as f64;
    let base_bits_est = base_rbits_u64 as f64;
    let bs = block_size.max(1) as f64;
    let blocks = FloatCore::ceil(total_weight / bs).max(1.0);

    // O(1) `Flat(8)` shortcut for heuristic tiers (`Auto` / `Coarse`): when a wide byte alphabet
    // (`max_syms == 256`, `sigma > 128`) is within the 1.5% bit budget of uniform 8-bit coding
    // (e.g. near-uniform / JPEG / compressed data), `Flat(8)` beats every wavelet tree on both
    // encode (skips the slot-DP) and decode (raw memcpy). Excluded from `Exact` so `Exact` always
    // evaluates the full slot-DP objective (already-uniform `[8; 256]` bails out above).
    if effort != JointEffort::Exact && sym_bound == MAX_SYMBOLS && lmax >= 8 && sigma > 128 {
        let flat8_bits = 8.0 * total_weight;
        if flat8_bits <= JL_GUARD_BITS * base_bits_est {
            let mut ch_base = [JlChunk::default(); JL_MAX_CHUNKS];
            if let Some((nb, _)) = realized_chunks(code_lens, counts, shift, &mut ch_base)
                && let Some(base_time) =
                    chunk_list_time(&mut ch_base[..nb], pha_enabled, block_size, total_weight)
            {
                let flat8_time = JL_KAPPA_EFF[8] * total_weight + JL_GAMMA * blocks;
                if flat8_time <= JL_GUARD_TIME * base_time {
                    code_lens.fill(8);
                    return true;
                }
            }
        }
    }

    // Sort descending by frequency (ascending by symbol on ties).
    radix_sort_packed_u64(&mut keys[..sigma], u64::from(diff_mask));

    let mut leaves = [0u8; MAX_SYMBOLS];
    let mut p_prefix = [0.0f64; MAX_SYMBOLS + 1];
    let mut acc_u64 = 0u64;
    for i in 0..sigma {
        let k = keys[i];
        leaves[i] = (k & 0xFF) as u8;
        acc_u64 += u64::from(!(k >> 8) as u32);
        p_prefix[i + 1] = acc_u64 as f64;
    }

    let tc0 = JL_LAMBDA * JL_GAMMA * blocks;
    let tc1 = 2.0 * tc0;

    // Resolve grouping granularity `gran = 2^glog`.
    let mut gran = match effort {
        JointEffort::Plain | JointEffort::Fast | JointEffort::Shallow(_) => {
            return false;
        }
        JointEffort::Exact => 1usize,
        JointEffort::Auto => {
            if sigma <= 64 {
                1
            } else if sigma <= 128 {
                2
            } else {
                4
            }
        }
        JointEffort::Coarse => {
            if sigma <= 64 {
                2
            } else if sigma <= 128 {
                4
            } else {
                8
            }
        }
    };

    if gran > 1 && sigma < 8 * gran {
        gran = 1;
    }
    // Ensure enough unused symbols `< sym_bound` exist for ghost padding and depth allows `glog`.
    while gran > 1 {
        let pad = (gran - (sigma % gran)) % gran;
        let glog_cand = gran.trailing_zeros() as usize;
        if sigma + pad <= sym_bound && glog_cand < lmax && glog_cand <= bcap {
            break;
        }
        gran >>= 1;
    }
    let mut glog = gran.trailing_zeros() as usize;
    if glog > 0 {
        let mut dummy = [0usize; JL_MAX_FLAT];
        if dp_take_order(JL_LAMBDA, &JL_KAPPA_EFF[glog..], bcap - glog, &mut dummy).is_none() {
            gran = 1;
            glog = 0;
        }
    }

    let mut sigma_pad = sigma;
    if glog > 0 {
        let pad = (gran - (sigma % gran)) % gran;
        sigma_pad = sigma + pad;
        if !append_ghost_symbols(counts, sym_bound, sigma, sigma_pad, &mut leaves) {
            return false;
        }
        let last_prefix = p_prefix[sigma];
        p_prefix[sigma + 1..=sigma_pad].fill(last_prefix);
    }

    let mut bl = [0u16; MAX_TREE_DEPTH as usize + 1];
    if glog > 0 {
        let sp = sigma_pad / gran;
        let mut pg = [0.0f64; MAX_SYMBOLS / 2 + 2];
        for i in 0..=sp {
            pg[i] = p_prefix[i * gran];
        }
        let mut bl_c = [0u16; MAX_TREE_DEPTH as usize + 1];
        if solve_slot_dp(
            &pg[..=sp],
            sp,
            JL_LAMBDA,
            lmax - glog,
            bcap - glog,
            &JL_KAPPA_EFF[glog..],
            tc1,
            tc1,
            &mut bl_c,
        )
        .is_none()
        {
            return false;
        }
        for l in 1..=(lmax - glog) {
            bl[l + glog] = bl_c[l] << glog;
        }
    } else if solve_slot_dp(
        &p_prefix[..=sigma],
        sigma,
        JL_LAMBDA,
        lmax,
        bcap,
        &JL_KAPPA_EFF,
        tc0,
        tc1,
        &mut bl,
    )
    .is_none()
    {
        return false;
    }

    // Collect chosen chunks in global per-occurrence cost order.
    let mut chunks = [DealChunk::default(); JL_MAX_CHUNKS];
    let mut nchunks = 0usize;
    for l in 1..=lmax {
        for b in 0..=bcap {
            if (bl[l] & (1u16 << b)) == 0 {
                continue;
            }
            if nchunks >= JL_MAX_CHUNKS {
                return false;
            }
            let c = (l as f64) + JL_LAMBDA * (((l - b) as f64) + JL_KAPPA_EFF[b]);
            let mut i = nchunks;
            nchunks += 1;
            while i > 0
                && (chunks[i - 1].cost > c
                    || (chunks[i - 1].cost.to_bits() == c.to_bits()
                        && (chunks[i - 1].len > l as u8
                            || (chunks[i - 1].len == l as u8 && chunks[i - 1].b < b as u8))))
            {
                chunks[i] = chunks[i - 1];
                i -= 1;
            }
            chunks[i] = DealChunk {
                cost: c,
                len: l as u8,
                b: b as u8,
                size: 1usize << b,
            };
        }
    }

    // Deal frequency-sorted symbols to chunks into candidate lengths.
    let mut cand = [0u8; MAX_SYMBOLS];
    let mut cur = 0usize;
    let mut dp_bits = 0.0f64;
    for ch in &chunks[..nchunks] {
        if cur + ch.size > sigma_pad {
            return false;
        }
        dp_bits += (p_prefix[cur + ch.size] - p_prefix[cur]) * f64::from(ch.len);
        for _ in 0..ch.size {
            cand[usize::from(leaves[cur])] = ch.len;
            cur += 1;
        }
    }
    if cur != sigma_pad {
        return false;
    }

    // Adoption guard: price both baseline and candidate on their realized chunk decompositions.
    let mut ch_base = [JlChunk::default(); JL_MAX_CHUNKS];
    let mut ch_cand = [JlChunk::default(); JL_MAX_CHUNKS];
    let Some((nb, base_bits)) = realized_chunks(code_lens, counts, shift, &mut ch_base) else {
        return false;
    };
    let Some((nc, _cand_realized_bits)) = realized_chunks(&cand, counts, shift, &mut ch_cand)
    else {
        return false;
    };

    let Some(base_time) =
        chunk_list_time(&mut ch_base[..nb], pha_enabled, block_size, p_prefix[sigma])
    else {
        return false;
    };
    let Some(dp_time) =
        chunk_list_time(&mut ch_cand[..nc], pha_enabled, block_size, p_prefix[sigma])
    else {
        return false;
    };

    if dp_time <= JL_GUARD_TIME * base_time && dp_bits <= JL_GUARD_BITS * base_bits {
        *code_lens = cand;
        true
    } else {
        false
    }
}

#[cfg(test)]
#[cfg(all(target_arch = "x86_64", feature = "std"))]
mod slot_layout_tests {
    use super::{JL_KAPPA_EFF, JL_LAMBDA, MAX_TREE_DEPTH, solve_slot_dp_with_layout};
    use alloc::vec;
    use alloc::vec::Vec;
    use rand::{Rng, SeedableRng};

    #[test]
    fn triangular_matches_rectangular_cost_and_traceback() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x51_07_7A);
        // Miri detects no AVX-512, so both settings take the same path there, and it runs fewer
        // trials because it interprets every step of the solver.
        let avx512_settings: &[bool] = if cfg!(miri) { &[true] } else { &[false, true] };
        let trials = if cfg!(miri) { 2 } else { 8 };
        for &disable_avx512 in avx512_settings {
            crate::simd::test_only::set_avx512_disabled(disable_avx512);
            let mut solved = 0;
            for sigma in [
                2usize, 3, 7, 8, 15, 16, 31, 32, 63, 64, 65, 79, 80, 81, 127, 128, 129, 255, 256,
            ] {
                for trial in 0..trials {
                    let mut weights: Vec<f64> = (0..sigma)
                        .map(|_| f64::from(rng.random_range(1..10000)))
                        .collect();
                    weights.sort_by(|a, b| b.total_cmp(a));
                    let mut prefix = vec![0.0; sigma + 1];
                    for i in 0..sigma {
                        prefix[i + 1] = prefix[i] + weights[i];
                    }
                    let lmax = (sigma - 1).min(MAX_TREE_DEPTH as usize);
                    let bcap = lmax.min(8);
                    let lam = if trial == 0 {
                        JL_LAMBDA
                    } else {
                        rng.random_range(0.0..0.8)
                    };
                    let tc = rng.random_range(0.0..400.0);
                    let mut rect = [0u16; MAX_TREE_DEPTH as usize + 1];
                    let mut tri = rect;
                    let want = solve_slot_dp_with_layout(
                        &prefix,
                        sigma,
                        lam,
                        lmax,
                        bcap,
                        &JL_KAPPA_EFF,
                        tc,
                        2.0 * tc,
                        &mut rect,
                        false,
                    );
                    let got = solve_slot_dp_with_layout(
                        &prefix,
                        sigma,
                        lam,
                        lmax,
                        bcap,
                        &JL_KAPPA_EFF,
                        tc,
                        2.0 * tc,
                        &mut tri,
                        true,
                    );
                    assert_eq!(
                        got.map(f64::to_bits),
                        want.map(f64::to_bits),
                        "sigma={sigma}"
                    );
                    assert_eq!(tri, rect, "sigma={sigma}");
                    solved += usize::from(want.is_some());
                }
            }
            assert!(
                solved >= 19,
                "the comparison must include successful solves"
            );
            crate::simd::test_only::set_avx512_disabled(false);
        }
    }
}
