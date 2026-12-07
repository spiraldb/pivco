// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Joint Huffman code-length / flat-subtree shape optimization (`JointEffort`).
//!
//! Reshapes length-limited (`<= 11`) Huffman code lengths before flat-aware tree construction to
//! favor larger `2^d` (`d in 2..=8`) vertical-SIMD flat subtrees and fewer internal wavelet-tree
//! merges while keeping compressed size within a tight bit budget.
//!
//! Fully stack-resident (`no_std`, zero heap allocations across all alphabet sizes `1..=256`).

#![expect(clippy::cast_possible_truncation)]

use core::mem::MaybeUninit;

use num_traits::float::FloatCore;

use crate::tree::MAX_SYMBOLS;
use crate::tree::MAX_TREE_DEPTH;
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
    Plain,
    /// Fast stack-only vertical-flat-aware grouped slot-DP (`< 1.5 us`) with carry-exact
    /// head-peeling, virtual ghost folding, and greedy Kraft-preserving coalescing.
    #[default]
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
/// Upper bound on entries in a single depth bucket during bottom-up pairing.
const JL_MAX_BUCKET: usize = 24;

/// Two-point lambda cascade (`lam_hi` tried first; `lam_lo` fallback when `lam_hi` exceeds bit budget).
const JL_LAMBDAS_HI_FIRST: [f64; 2] = [0.26, 0.095];
/// Maximum allowed relative increase in compressed bits (`<= 1.5%`, matching `pivco-huffman`).
const JL_GUARD_BITS: f64 = 1.015;
/// Maximum allowed relative modeled decode time (`>= 4%` speedup required to adopt).
const JL_GUARD_TIME: f64 = 0.96;
/// Tiny bit tie-breaker when comparing valid candidates across `JL_LAMBDAS_HI_FIRST`.
const JL_TIEBREAK_BITS: f64 = 0.02;
/// Fixed per-op per-block dispatch/header overhead in symbol-pass units.
const JL_GAMMA: f64 = 170.0;
/// Relative per-symbol cost of `CstVec` / `VecCst` single-leaf-side merges vs `VecVec` (`1.0`).
const JL_MU_CST: f64 = 0.75;
/// Modeled decode penalty (in `VecVec` pass units) of a 32-lane byte-rANS node bitmap.
const JL_RANS_TAU: f64 = 4.0;
/// Minimum per-block elements for any PHA mode (`BM_PHA_MIN_BYTES * 8 = 16 * 8`).
const JL_PHA_WMIN: f64 = 128.0;
/// Minimum per-block elements for 32-lane static byte-rANS (`BM_RANS_MIN_BYTES * 8 = 144 * 8`).
const JL_RANS_WMIN: f64 = 1152.0;
/// Fixed per-block overhead in bits of a 32-lane byte-rANS bitmap (`(128 + 4) * 8`).
const JL_RANS_HDR_BITS: f64 = 1056.0;

/// Calibrated per-symbol vertical SIMD flat-kernel cost `kappa[b]` relative to one `VecVec` merge
/// pass (`1.0` ~ `6.5 GB/s`):
/// - `b = 0`: lone leaf (`0.0`, merged by parent `CstVec`/`VecCst`)
/// - `b = 1`: `CstCst` sibling leaf pair (`~55 GB/s` -> `0.08`)
/// - `b = 2..=7`: vertical SIMD `Flat(2..=7)` unpack (`~26-48 GB/s` -> `0.12..=0.18`)
/// - `b = 8`: `Flat(8)` direct LUT / identity (`~55+ GB/s` -> `0.03`)
const JL_KAPPA_EFF: [f64; JL_MAX_FLAT + 1] = [0.0, 0.08, 0.12, 0.14, 0.13, 0.16, 0.17, 0.18, 0.03];

/// Exact 32-bit reciprocal multipliers `ceil(2^32 / ((1 << h) - 1))` for `h in 2..=11`
/// (exact for all numerators `<= 256 << 11 = 524,288`).
const H_RECIP: [u64; 12] = [
    0,
    0,
    1_431_655_766,
    613_566_757,
    286_331_154,
    138_547_333,
    68_174_085,
    33_818_641,
    16_843_010,
    8_405_025,
    4_198_405,
    2_098_177,
];

/// 4-lane-padded triangular row offsets so SIMD row sweeps load/store directly without bounce buffers.
const ROW_OFF: [usize; MAX_SYMBOLS + 2] = {
    let mut off = [0usize; MAX_SYMBOLS + 2];
    let mut acc = 0usize;
    let mut t = 0usize;
    while t <= MAX_SYMBOLS {
        off[t] = acc;
        acc += ((t >> 1) + 4) & !3;
        t += 1;
    }
    off[MAX_SYMBOLS + 1] = acc;
    off
};

const ROW_OFF_U32: [u32; MAX_SYMBOLS + 2] = {
    let mut off = [0u32; MAX_SYMBOLS + 2];
    let mut i = 0usize;
    while i < MAX_SYMBOLS + 2 {
        off[i] = ROW_OFF[i] as u32;
        i += 1;
    }
    off
};

const FAST_DP_SIGMA: usize = 32;
const FAST_DP_PLANE: usize = ROW_OFF[FAST_DP_SIGMA + 1]; // 356
const FAST_DPT_STRIDE: usize = (FAST_DP_SIGMA >> 1) + 4; // 20
const MED_DP_SIGMA: usize = 80;
const MED_DP_PLANE: usize = ROW_OFF[MED_DP_SIGMA + 1]; // 1,780
const FULL_DP_PLANE: usize = ROW_OFF[MAX_SYMBOLS + 1]; // 16,896
const FULL_DPT_STRIDE: usize = (MAX_SYMBOLS >> 1) + 4; // 132

/// `no_std`-compatible `log2(x)` for `x > 0.0` (accurate to `< 2e-5`, used only for the guard's
/// binary-entropy `PHA`/rANS commit predictor).
#[inline]
fn fast_log2(x: f64) -> f64 {
    let bits = x.to_bits();
    let exp = (((bits >> 52) & 0x7ff) as i32) - 1023;
    let mant = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    let u = (mant - 1.0) / (mant + 1.0);
    let u2 = u * u;
    let ln_m = 2.0 * u * (1.0 + u2 * (1.0 / 3.0 + u2 * (1.0 / 5.0 + u2 * (1.0 / 7.0))));
    f64::from(exp) + ln_m * core::f64::consts::LOG2_E
}

#[inline]
fn sort_u64_bucket(arr: &mut [u64]) {
    let n = arr.len();
    if n <= 24 {
        for i in 1..n {
            let cur = arr[i];
            let mut j = i;
            while j > 0 && arr[j - 1] > cur {
                arr[j] = arr[j - 1];
                j -= 1;
            }
            arr[j] = cur;
        }
    } else {
        arr.sort_unstable();
    }
}

#[derive(Clone, Copy)]
struct BucketNode {
    time: f32,
    weight: f32,
    pha_saved_bits: f32,
    is_internal: bool,
}

/// Runs the bottom-up flat-aware merge simulation on pre-bucketed `buckets[0..=max_len]`.
#[expect(clippy::too_many_arguments)]
#[inline]
fn finish_bucket_eval(
    buckets: &mut [MaybeUninit<BucketNode>; (MAX_TREE_DEPTH as usize + 1) * JL_MAX_BUCKET],
    bucket_len: &mut [usize; MAX_TREE_DEPTH as usize + 1],
    max_len: usize,
    raw_bits: f64,
    mut recs: usize,
    pha_enabled: bool,
    block_size: usize,
    total_weight: f64,
) -> Option<(f64, f64, f64)> {
    let bs = block_size.max(1) as f64;
    let scale = if total_weight > 0.0 {
        bs / total_weight
    } else {
        0.0
    };

    for d in (1..=max_len).rev() {
        let n_d = bucket_len[d];
        if !n_d.is_multiple_of(2) {
            return None;
        }
        let d_off = d * JL_MAX_BUCKET;
        let p_off = (d - 1) * JL_MAX_BUCKET;
        let mut k = 0usize;
        while k + 1 < n_d {
            // SAFETY: `0..n_d` in `buckets[d]` were initialized by caller or deeper merges.
            let left = unsafe { buckets[d_off + k].assume_init() };
            let right = unsafe { buckets[d_off + k + 1].assume_init() };
            recs += 1;
            let lw = f64::from(left.weight);
            let rw = f64::from(right.weight);
            let w = lw + rw;
            let mut t = if !left.is_internal || !right.is_internal {
                w * JL_MU_CST
            } else {
                w
            };
            let mut saved = f64::from(left.pha_saved_bits) + f64::from(right.pha_saved_bits);
            if pha_enabled && w > 0.0 {
                let wb = w * scale;
                if wb >= JL_PHA_WMIN {
                    let q = lw.min(rw) / w;
                    if q <= 0.0 {
                        saved += w;
                    } else if q <= 1.0 / 64.0 && 16.0 * q * wb + 72.0 < wb {
                        // Sparse minority list (`BM_SPARSE_MAX_RATIO_INV = 64`): fast scatter, no rANS penalty.
                        saved += w * (1.0 - 16.0 * q - 8.0 / wb).max(0.0);
                    } else if wb >= JL_RANS_WMIN && q <= 0.34 {
                        let node_depth = d - 1;
                        let budget = 0.94 - 0.06 * (node_depth as f64);
                        if budget > 0.0 {
                            let h2 = -(q * fast_log2(q) + (1.0 - q) * fast_log2(1.0 - q));
                            let coded_frac = h2 + JL_RANS_HDR_BITS / wb;
                            if coded_frac <= budget {
                                t += JL_RANS_TAU * w;
                                saved += w * (1.0 - coded_frac).max(0.0);
                            }
                        }
                    }
                }
            }
            if bucket_len[d - 1] >= JL_MAX_BUCKET {
                return None;
            }
            buckets[p_off + bucket_len[d - 1]].write(BucketNode {
                time: (t + f64::from(left.time) + f64::from(right.time)) as f32,
                weight: w as f32,
                pha_saved_bits: saved as f32,
                is_internal: true,
            });
            bucket_len[d - 1] += 1;
            k += 2;
        }
    }

    if bucket_len[0] != 1 {
        return None;
    }
    // SAFETY: `bucket_len[0] == 1` guarantees `buckets[0]` was initialized.
    let root = unsafe { buckets[0].assume_init() };
    let blocks = FloatCore::ceil(total_weight / bs).max(1.0);
    let total_time = f64::from(root.time) + JL_GAMMA * (recs as f64) * blocks;
    let eff_bits = (raw_bits - f64::from(root.pha_saved_bits)).max(1.0);
    Some((raw_bits, eff_bits, total_time))
}

/// Evaluates `(raw_bits, eff_bits, time)` directly from level counts `cnt[1..=max_len]` and
/// frequency-sorted `leaves` without constructing a 256-byte `code_lens` array.
#[expect(clippy::too_many_arguments)]
fn eval_level_counts(
    cnt: &[u16; MAX_TREE_DEPTH as usize + 1],
    leaves: &[u8],
    p_u64: &[u64],
    counts: &[u64; MAX_SYMBOLS],
    pha_enabled: bool,
    block_size: usize,
    total_weight: f64,
    buckets: &mut [MaybeUninit<BucketNode>; (MAX_TREE_DEPTH as usize + 1) * JL_MAX_BUCKET],
) -> Option<(f64, f64, f64)> {
    let max_l = usize::from(MAX_TREE_DEPTH);
    let mut max_len = 0usize;
    for l in (1..=max_l).rev() {
        if cnt[l] > 0 {
            max_len = l;
            break;
        }
    }
    if max_len == 0 {
        return None;
    }

    let mut bucket_len = [0usize; MAX_TREE_DEPTH as usize + 1];
    let mut raw_bits = 0.0f64;
    let mut recs = 0usize;
    let mut pos = 0usize;

    for l in 1..=max_len {
        let c = usize::from(cnt[l]);
        if c == 0 {
            continue;
        }
        if c.is_power_of_two() {
            let b = c.trailing_zeros() as usize;
            if b > JL_MAX_FLAT {
                return None;
            }
            let d = l - b;
            let w = (p_u64[pos + c] - p_u64[pos]) as f64;
            raw_bits += w * (l as f64);
            let node = if b == 0 {
                BucketNode {
                    time: 0.0,
                    weight: w as f32,
                    pha_saved_bits: 0.0,
                    is_internal: false,
                }
            } else {
                recs += 1;
                BucketNode {
                    time: (w * JL_KAPPA_EFF[b]) as f32,
                    weight: w as f32,
                    pha_saved_bits: 0.0,
                    is_internal: true,
                }
            };
            if bucket_len[d] >= JL_MAX_BUCKET {
                return None;
            }
            buckets[d * JL_MAX_BUCKET + bucket_len[d]].write(node);
            bucket_len[d] += 1;
        } else {
            let mut mask = [0u64; 4];
            for &sym in &leaves[pos..pos + c] {
                mask[usize::from(sym) >> 6] |= 1u64 << (sym & 63);
            }
            let mut w_idx = 0usize;
            let mut word = mask[0];

            for b in (0..=JL_MAX_FLAT).rev() {
                if (c & (1usize << b)) == 0 {
                    continue;
                }
                let need = 1usize << b;
                let mut w_sum = 0u64;
                for _ in 0..need {
                    while word == 0 {
                        w_idx += 1;
                        word = mask[w_idx];
                    }
                    let tz = word.trailing_zeros() as usize;
                    word &= word - 1;
                    let sym = (w_idx << 6) | tz;
                    w_sum += counts[sym].min(u64::from(u32::MAX));
                }
                let d = l - b;
                let w = w_sum as f64;
                raw_bits += w * (l as f64);
                let node = if b == 0 {
                    BucketNode {
                        time: 0.0,
                        weight: w as f32,
                        pha_saved_bits: 0.0,
                        is_internal: false,
                    }
                } else {
                    recs += 1;
                    BucketNode {
                        time: (w * JL_KAPPA_EFF[b]) as f32,
                        weight: w as f32,
                        pha_saved_bits: 0.0,
                        is_internal: true,
                    }
                };
                if bucket_len[d] >= JL_MAX_BUCKET {
                    return None;
                }
                buckets[d * JL_MAX_BUCKET + bucket_len[d]].write(node);
                bucket_len[d] += 1;
            }
        }
        pos += c;
    }

    finish_bucket_eval(
        buckets,
        &mut bucket_len,
        max_len,
        raw_bits,
        recs,
        pha_enabled,
        block_size,
        total_weight,
    )
}

/// Returns `b in 1..=bcap` sorted by ascending `kap[b] - b` (ties broken by larger `b` first).
fn dp_take_order(kap: &[f64], bcap: usize, border: &mut [usize; JL_MAX_FLAT]) -> Option<usize> {
    let g0 = kap[0];
    let mut g = [0.0f64; JL_MAX_FLAT + 1];
    let mut n = 0usize;
    for b in 1..=bcap {
        let val = kap[b] - (b as f64);
        if val > g0 + 1e-12 {
            return None;
        }
        g[b] = val;
        let mut i = n;
        n += 1;
        while i > 0
            && (g[border[i - 1]] > val
                || (g[border[i - 1]].to_bits() == val.to_bits() && border[i - 1] < b))
        {
            border[i] = border[i - 1];
            i -= 1;
        }
        border[i] = b;
    }
    Some(n)
}

/// Shared precomputed geometry and prefix differences across `JL_LAMBDAS_HI_FIRST`.
struct DpPrecomp<'a> {
    sp: usize,
    l0_real: usize,
    lmax_dp: usize,
    glog: usize,
    bcap: usize,
    s_init: usize,
    kap: &'a [f64],
    border: [usize; JL_MAX_FLAT],
    nb: usize,
    dpt_stride: usize,
    jcap_stride: usize,
    plane: usize,
    s_par: [usize; MAX_TREE_DEPTH as usize + 2],
    carry: [usize; MAX_TREE_DEPTH as usize + 2],
    tlo: [usize; MAX_TREE_DEPTH as usize + 2],
    thi: [usize; MAX_TREE_DEPTH as usize + 2],
}

impl<'a> DpPrecomp<'a> {
    #[expect(clippy::too_many_arguments)]
    fn build(
        p_prefix: &[u64],
        sp: usize,
        d_head: usize,
        rem_d: usize,
        glog: usize,
        lmax: usize,
        bcap: usize,
        kap: &'a [f64],
        dpt: &mut [MaybeUninit<f32>],
        dp0: &mut [MaybeUninit<f32>],
        jcap_tab: &mut [MaybeUninit<i16>],
        dpt_stride: usize,
        jcap_stride: usize,
    ) -> Option<Self> {
        let gran = 1usize << glog;
        if sp == 0 || rem_d == 0 || d_head >= lmax {
            return None;
        }
        if ((rem_d << (lmax - d_head)) >> glog) < sp {
            return None;
        }
        let mut l_first = 1usize;
        while l_first <= lmax - d_head && (rem_d << l_first) < gran {
            l_first += 1;
        }
        if l_first > lmax - d_head {
            return None;
        }
        let l0_real = d_head + l_first;
        let lmax_dp = lmax - l0_real + 1;
        let s_bin0 = rem_d << l_first;
        let s_init = s_bin0 >> glog;
        let mut r_cur = s_bin0 & (gran - 1);

        let mut s_par = [0usize; MAX_TREE_DEPTH as usize + 2];
        let mut carry = [0usize; MAX_TREE_DEPTH as usize + 2];
        let mut r_arr = [0usize; MAX_TREE_DEPTH as usize + 2];
        let mut c_tail = [0usize; MAX_TREE_DEPTH as usize + 2];
        let mut rem_carries = [0usize; MAX_TREE_DEPTH as usize + 2];
        s_par[1] = s_init & 1;
        r_arr[1] = r_cur;
        for l in 1..lmax_dp {
            let c = (2 * r_cur) >> glog;
            r_cur = (2 * r_cur) & (gran - 1);
            carry[l] = c;
            s_par[l + 1] = c;
            r_arr[l + 1] = r_cur;
        }
        if r_arr[lmax_dp] != 0 {
            return None;
        }
        for l in (1..lmax_dp).rev() {
            rem_carries[l] = rem_carries[l + 1] + carry[l];
        }
        if s_init + rem_carries[1] > sp {
            return None;
        }
        for l in 1..=lmax_dp {
            let h = lmax_dp - l;
            c_tail[l] = (r_arr[l] << h) >> glog;
        }

        let mut border = [0usize; JL_MAX_FLAT];
        let nb = dp_take_order(kap, bcap, &mut border)?;

        let w = (sp >> 1) + 1;
        // The SIMD interface borrows the complete parity plane as `[f32]`, including row
        // padding. Initialize every stride, even though active lanes only read columns < w.
        let fill_cols = dpt_stride;

        for p in 0..2 {
            let b0_base = p * (bcap + 1) * dpt_stride;
            dpt[b0_base..b0_base + fill_cols].fill(MaybeUninit::new(0.0));
            for b in 1..=bcap {
                let cnk = 1usize << b;
                let base = (p * (bcap + 1) + b) * dpt_stride;
                let mut j = 0usize;
                while j < w {
                    let k = 2 * j + p;
                    let v = if k + cnk <= sp {
                        (p_prefix[k + cnk] - p_prefix[k]) as f32
                    } else {
                        0.0
                    };
                    dpt[base + j].write(v);
                    j += 1;
                }
                if j < fill_cols {
                    dpt[base + j..base + fill_cols].fill(MaybeUninit::new(0.0));
                }
            }
        }

        dp0[0].write(0.0);
        for k in 1..=sp {
            dp0[k].write((p_prefix[k] - p_prefix[k - 1]) as f32);
        }

        let mut tlo = [0usize; MAX_TREE_DEPTH as usize + 2];
        let mut thi = [0usize; MAX_TREE_DEPTH as usize + 2];

        for l in 1..=lmax_dp {
            let h = lmax_dp - l;
            let max_slots = (rem_d.saturating_mul(1usize << (l_first + l - 1))) >> glog;
            let hi = max_slots.min(sp - rem_carries[l]);
            let lo = if sp > c_tail[l] {
                ((sp - c_tail[l] + (1usize << h) - 1) >> h).max(1)
            } else {
                1
            };
            tlo[l] = lo;
            thi[l] = hi;
            let row_base = l * jcap_stride;
            for t in lo..=hi {
                let p = (t ^ s_par[l]) & 1;
                let k_limit = if h == 0 {
                    t
                } else {
                    let lhs = (t << h) + c_tail[l];
                    if lhs < sp {
                        jcap_tab[row_base + t].write(-1);
                        continue;
                    }
                    let diff = lhs - sp;
                    let q = if h == 1 {
                        diff
                    } else {
                        ((diff as u64 * H_RECIP[h]) >> 32) as usize
                    };
                    q.min(t)
                };
                let val = if k_limit >= p {
                    ((k_limit - p) >> 1) as i16
                } else {
                    -1
                };
                jcap_tab[row_base + t].write(val);
            }
        }

        Some(Self {
            sp,
            l0_real,
            lmax_dp,
            glog,
            bcap,
            s_init,
            kap,
            border,
            nb,
            dpt_stride,
            jcap_stride,
            plane: ROW_OFF[sp + 1],
            s_par,
            carry,
            tlo,
            thi,
        })
    }
}

#[expect(clippy::too_many_arguments)]
fn solve_slot_dp_with_precomp(
    pre: &DpPrecomp<'_>,
    lam: f64,
    tc0: f64,
    tc1: f64,
    dpt: &[MaybeUninit<f32>],
    dp0: &[MaybeUninit<f32>],
    jcap_tab: &[MaybeUninit<i16>],
    cost: &mut [MaybeUninit<f32>],
    arch: &mut [MaybeUninit<u8>],
    out_bl: &mut [u16; MAX_TREE_DEPTH as usize + 1],
) -> Option<f64> {
    let sp = pre.sp;
    let lmax_dp = pre.lmax_dp;
    let bcap = pre.bcap;
    let plane = pre.plane;
    let dpt_stride = pre.dpt_stride;
    let jcap_stride = pre.jcap_stride;
    let border = &pre.border[..pre.nb];
    let kap = pre.kap;

    for t in pre.tlo[1]..=pre.thi[1] {
        cost[ROW_OFF[t]..ROW_OFF[t + 1]].fill(MaybeUninit::new(f32::INFINITY));
    }
    cost[ROW_OFF[pre.s_init]] = MaybeUninit::new(0.0f32);

    for l in 1..=lmax_dp {
        let l_real = pre.l0_real + l - 1;
        let bmax = (l_real - pre.glog).min(bcap);
        let arch_l_off = (l - 1) * plane;
        let s_par_l = pre.s_par[l];
        let jc_l_off = l * jcap_stride;

        let mut a_row = [0.0f32; JL_MAX_FLAT + 1];
        for b in 1..=bmax {
            a_row[b] = ((l_real as f64) + lam * (((l_real - pre.glog - b) as f64) + kap[b])) as f32;
        }

        for t in pre.tlo[l]..=pre.thi[l] {
            // SAFETY: `jcap_tab[jc_l_off + t]` was initialized for all `t in tlo[l]..=thi[l]`.
            let jc_raw = unsafe { jcap_tab[jc_l_off + t].assume_init() };
            if jc_raw < 0 {
                continue;
            }
            let jcap = jc_raw as usize;
            let row_off = ROW_OFF[t];
            let prow_off = arch_l_off + row_off;
            if jcap == 0 {
                arch[prow_off].write(0);
                continue;
            }
            let p = (t ^ s_par_l) & 1;
            let pad_len = (jcap + 4) & !3;
            // SAFETY: `cost[row_off..row_off + pad_len]` was initialized on `0..pad_len`.
            let row = unsafe {
                core::slice::from_raw_parts_mut(
                    cost[row_off..row_off + pad_len].as_mut_ptr().cast::<f32>(),
                    pad_len,
                )
            };
            let prow = &mut arch[prow_off..prow_off + pad_len];
            let dpt_p_off = p * (bcap + 1) * dpt_stride;
            let dpt_p_len = (bcap + 1) * dpt_stride;
            // SAFETY: `DpPrecomp::build` initialized every complete stride of this parity plane.
            let dpt_p = unsafe {
                core::slice::from_raw_parts(dpt[dpt_p_off..].as_ptr().cast::<f32>(), dpt_p_len)
            };

            if crate::simd::dp_sweep_row_simd(
                row, prow, jcap, border, bmax, &a_row, tc1 as f32, dpt_p, dpt_stride,
            ) {
                continue;
            }

            prow[..=jcap].fill(MaybeUninit::new(0));
            // SAFETY: `prow[..=jcap]` was just initialized to `0`.
            let prow_init = unsafe {
                core::slice::from_raw_parts_mut(prow.as_mut_ptr().cast::<u8>(), jcap + 1)
            };

            let tc = tc1 as f32;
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
                let dpb_off = b * dpt_stride;
                let bit = 1u8 << (b - 1);

                for j in (0..=jhi).rev() {
                    let v = row[j];
                    if !v.is_finite() {
                        continue;
                    }
                    let cand = v + a * dpt_p[dpb_off + j] + tc;
                    let dst = j + jstep;
                    if cand < row[dst] {
                        row[dst] = cand;
                        prow_init[dst] = prow_init[j] | bit;
                    }
                }
            }
        }

        if l == lmax_dp {
            break;
        }

        let c_step = pre.carry[l];
        let a0 = ((l_real as f64) + lam * (((l_real - pre.glog) as f64) + kap[0])) as f32;
        let tcz = tc0 as f32;
        let mut add_b0 = [0.0f32; MAX_SYMBOLS + 1];
        for k in 1..=sp {
            // SAFETY: `dp0[1..=sp]` was initialized in `DpPrecomp::build`.
            add_b0[k] = a0 * unsafe { dp0[k].assume_init() } + tcz;
        }
        let jc_next_off = (l + 1) * jcap_stride;
        let tlo_l = pre.tlo[l];
        let thi_l = pre.thi[l];

        for tp in (pre.tlo[l + 1]..=pre.thi[l + 1]).rev() {
            // SAFETY: `jcap_tab` was initialized on `tlo[l + 1]..=thi[l + 1]`.
            let jc2_raw = unsafe { jcap_tab[jc_next_off + tp].assume_init() };
            if jc2_raw < 0 {
                continue;
            }
            let jcap2 = jc2_raw as usize;
            let pp = (tp ^ c_step) & 1;
            let nrow_off = ROW_OFF[tp];
            let pad_len2 = (jcap2 + 4) & !3;
            let s0 = (tp - pp - c_step) >> 1;
            let t0 = s0 + pp;
            if thi_l < t0 {
                cost[nrow_off..nrow_off + pad_len2].fill(MaybeUninit::new(f32::INFINITY));
                continue;
            }
            let jlo = tlo_l.saturating_sub(t0);
            let jhi2 = (thi_l - t0).min(jcap2);
            if jhi2 + 1 < pad_len2 {
                cost[nrow_off + jhi2 + 1..nrow_off + pad_len2]
                    .fill(MaybeUninit::new(f32::INFINITY));
            }
            if jlo > 0 {
                cost[nrow_off..nrow_off + jlo].fill(MaybeUninit::new(f32::INFINITY));
            }
            let base_odd = (s0 ^ s_par_l) & 1;
            if jlo <= jhi2
                && crate::simd::dp_double_row_simd(
                    cost,
                    &ROW_OFF_U32,
                    nrow_off,
                    jlo,
                    jhi2,
                    t0,
                    pp,
                    base_odd,
                    &add_b0,
                )
            {
                continue;
            }
            let sub = 1 - pp;
            let j_start = usize::from(jlo == 0 && pp == 0 && base_odd == 1);
            for jp2 in (jlo.max(j_start)..=jhi2).rev() {
                let odd = (base_odd ^ jp2) & 1;
                let src_j = jp2 - (odd & sub);
                // SAFETY: `t1 = t0 + jp2 in tlo_l..=thi_l` and `src_j <= jcap(l, t1)` by
                // slot-capacity monotonicity.
                let base_v = unsafe { cost[ROW_OFF[t0 + jp2] + src_j].assume_init() };
                let extra = if odd != 0 { add_b0[2 * jp2 + pp] } else { 0.0 };
                cost[nrow_off + jp2] = MaybeUninit::new(base_v + extra);
            }
            if j_start == 1 && jlo == 0 {
                cost[nrow_off] = MaybeUninit::new(f32::INFINITY);
            }
        }
    }

    let p_end = (sp ^ pre.s_par[lmax_dp]) & 1;
    let term_j = (sp - p_end) >> 1;
    // SAFETY: `sp in tlo[lmax_dp]..=thi[lmax_dp]` and `term_j <= jcap_tab[lmax_dp][sp]`.
    let total_j = f64::from(unsafe { cost[ROW_OFF[sp] + term_j].assume_init() });
    if !total_j.is_finite() {
        return None;
    }

    out_bl.fill(0);
    let mut k = sp;
    let mut s = 0usize;
    for l in (1..=lmax_dp).rev() {
        let t = k + s;
        let s_par_l = pre.s_par[l];
        let p = (t ^ s_par_l) & 1;
        let took_b0 = ((s ^ s_par_l) & 1) != 0;
        let arow_off = (l - 1) * plane + ROW_OFF[t];
        // SAFETY: Every state on the optimal path from finite terminal cost was initialized.
        let bl = if took_b0 {
            let raw = unsafe { arch[arow_off + ((k - 1 - p) >> 1)].assume_init() };
            (u16::from(raw) << 1) | 1u16
        } else {
            let raw = unsafe { arch[arow_off + ((k - p) >> 1)].assume_init() };
            u16::from(raw) << 1
        };
        out_bl[pre.l0_real + l - 1] = bl;
        let c_l = usize::from(bl);
        k -= c_l;
        s += c_l;
        if l > 1 {
            s = (s - pre.carry[l - 1]) >> 1;
        }
    }
    debug_assert_eq!(k, 0);
    debug_assert_eq!(s, pre.s_init);
    Some(total_j)
}

/// Runs the lambda cascade on stack-resident `MaybeUninit` triangular buffers sized to `sp`.
/// For wide alphabets (`sp > 26`), runs a single balanced solve (`0.105`) to avoid wasting a full
/// `O(sp^2)` DP pass on `lam_hi` (`0.26`) when it exceeds the bit budget; for narrow alphabets
/// (`sp <= 26`), tries `lam_hi` (`0.26`) first and falls back to `lam_lo` (`0.095`) only if
/// `lam_hi` is rejected.
#[expect(clippy::too_many_arguments)]
fn run_dp_cascade<F: FnMut(&[u16; MAX_TREE_DEPTH as usize + 1]) -> bool>(
    p_prefix: &[u64],
    sp: usize,
    d_head: usize,
    rem_d: usize,
    glog: usize,
    lmax: usize,
    bcap: usize,
    kap: &[f64],
    gamma_blocks: f64,
    same_tc0: bool,
    eval_bl: F,
) {
    if sp <= FAST_DP_SIGMA {
        const JSTRIDE: usize = FAST_DP_SIGMA + 2;
        let mut cost = [MaybeUninit::<f32>::uninit(); FAST_DP_PLANE];
        let mut arch = [MaybeUninit::<u8>::uninit(); (MAX_TREE_DEPTH as usize) * FAST_DP_PLANE];
        let mut dpt = [MaybeUninit::<f32>::uninit(); 2 * (JL_MAX_FLAT + 1) * FAST_DPT_STRIDE];
        let mut dp0 = [MaybeUninit::<f32>::uninit(); FAST_DP_SIGMA + 1];
        let mut jcap_tab = [MaybeUninit::<i16>::uninit(); (MAX_TREE_DEPTH as usize + 2) * JSTRIDE];
        run_dp_cascade_buf(
            p_prefix,
            sp,
            d_head,
            rem_d,
            glog,
            lmax,
            bcap,
            kap,
            gamma_blocks,
            same_tc0,
            &mut dpt,
            &mut dp0,
            &mut jcap_tab,
            FAST_DPT_STRIDE,
            JSTRIDE,
            &mut cost,
            &mut arch,
            eval_bl,
        );
    } else if sp <= MED_DP_SIGMA {
        run_dp_cascade_med(
            p_prefix,
            sp,
            d_head,
            rem_d,
            glog,
            lmax,
            bcap,
            kap,
            gamma_blocks,
            same_tc0,
            eval_bl,
        );
    } else {
        run_dp_cascade_full(
            p_prefix,
            sp,
            d_head,
            rem_d,
            glog,
            lmax,
            bcap,
            kap,
            gamma_blocks,
            same_tc0,
            eval_bl,
        );
    }
}

#[inline(never)]
#[expect(clippy::too_many_arguments, clippy::large_stack_arrays)]
fn run_dp_cascade_med<F: FnMut(&[u16; MAX_TREE_DEPTH as usize + 1]) -> bool>(
    p_prefix: &[u64],
    sp: usize,
    d_head: usize,
    rem_d: usize,
    glog: usize,
    lmax: usize,
    bcap: usize,
    kap: &[f64],
    gamma_blocks: f64,
    same_tc0: bool,
    eval_bl: F,
) {
    const STRIDE: usize = (MED_DP_SIGMA >> 1) + 4;
    const JSTRIDE: usize = MED_DP_SIGMA + 2;
    let mut cost = [MaybeUninit::<f32>::uninit(); MED_DP_PLANE];
    let mut arch = [MaybeUninit::<u8>::uninit(); (MAX_TREE_DEPTH as usize) * MED_DP_PLANE];
    let mut dpt = [MaybeUninit::<f32>::uninit(); 2 * (JL_MAX_FLAT + 1) * STRIDE];
    let mut dp0 = [MaybeUninit::<f32>::uninit(); MED_DP_SIGMA + 1];
    let mut jcap_tab = [MaybeUninit::<i16>::uninit(); (MAX_TREE_DEPTH as usize + 2) * JSTRIDE];
    run_dp_cascade_buf(
        p_prefix,
        sp,
        d_head,
        rem_d,
        glog,
        lmax,
        bcap,
        kap,
        gamma_blocks,
        same_tc0,
        &mut dpt,
        &mut dp0,
        &mut jcap_tab,
        STRIDE,
        JSTRIDE,
        &mut cost,
        &mut arch,
        eval_bl,
    );
}

#[inline(never)]
#[expect(clippy::too_many_arguments, clippy::large_stack_arrays)]
fn run_dp_cascade_full<F: FnMut(&[u16; MAX_TREE_DEPTH as usize + 1]) -> bool>(
    p_prefix: &[u64],
    sp: usize,
    d_head: usize,
    rem_d: usize,
    glog: usize,
    lmax: usize,
    bcap: usize,
    kap: &[f64],
    gamma_blocks: f64,
    same_tc0: bool,
    eval_bl: F,
) {
    const JSTRIDE: usize = MAX_SYMBOLS + 2;
    let mut cost = [MaybeUninit::<f32>::uninit(); FULL_DP_PLANE];
    let mut arch = [MaybeUninit::<u8>::uninit(); (MAX_TREE_DEPTH as usize) * FULL_DP_PLANE];
    let mut dpt = [MaybeUninit::<f32>::uninit(); 2 * (JL_MAX_FLAT + 1) * FULL_DPT_STRIDE];
    let mut dp0 = [MaybeUninit::<f32>::uninit(); MAX_SYMBOLS + 1];
    let mut jcap_tab = [MaybeUninit::<i16>::uninit(); (MAX_TREE_DEPTH as usize + 2) * JSTRIDE];
    run_dp_cascade_buf(
        p_prefix,
        sp,
        d_head,
        rem_d,
        glog,
        lmax,
        bcap,
        kap,
        gamma_blocks,
        same_tc0,
        &mut dpt,
        &mut dp0,
        &mut jcap_tab,
        FULL_DPT_STRIDE,
        JSTRIDE,
        &mut cost,
        &mut arch,
        eval_bl,
    );
}

#[expect(clippy::too_many_arguments)]
fn run_dp_cascade_buf<F: FnMut(&[u16; MAX_TREE_DEPTH as usize + 1]) -> bool>(
    p_prefix: &[u64],
    sp: usize,
    d_head: usize,
    rem_d: usize,
    glog: usize,
    lmax: usize,
    bcap: usize,
    kap: &[f64],
    gamma_blocks: f64,
    same_tc0: bool,
    dpt: &mut [MaybeUninit<f32>],
    dp0: &mut [MaybeUninit<f32>],
    jcap_tab: &mut [MaybeUninit<i16>],
    dpt_stride: usize,
    jcap_stride: usize,
    cost: &mut [MaybeUninit<f32>],
    arch: &mut [MaybeUninit<u8>],
    mut eval_bl: F,
) {
    let Some(pre) = DpPrecomp::build(
        p_prefix,
        sp,
        d_head,
        rem_d,
        glog,
        lmax,
        bcap,
        kap,
        dpt,
        dp0,
        jcap_tab,
        dpt_stride,
        jcap_stride,
    ) else {
        return;
    };
    let mut prev_bl = [0u16; MAX_TREE_DEPTH as usize + 1];
    let mut has_prev = false;
    let single_lam = [0.105];
    let lambdas: &[f64] = if sp > 26 {
        &single_lam
    } else {
        &JL_LAMBDAS_HI_FIRST
    };
    for &lam in lambdas {
        let tc0_raw = lam * gamma_blocks;
        let tc1 = 2.0 * tc0_raw;
        let tc0 = if same_tc0 { tc1 } else { tc0_raw };
        let mut bl = [0u16; MAX_TREE_DEPTH as usize + 1];
        if solve_slot_dp_with_precomp(
            &pre,
            lam,
            tc0,
            tc1,
            dpt,
            dp0,
            jcap_tab,
            &mut cost[..pre.plane],
            &mut arch[..pre.lmax_dp * pre.plane],
            &mut bl,
        )
        .is_some()
        {
            if has_prev && bl == prev_bl {
                continue;
            }
            prev_bl = bl;
            has_prev = true;
            if eval_bl(&bl) {
                return;
            }
        }
    }
}

/// Folds `n_fold` virtual zero-weight tail symbols out of `cnt[1..=lmax]` in-place without
/// changing Kraft completeness (`cnt[l] -= 2*pairs; cnt[l-1] += pairs`).
fn fold_virtual_ghosts(
    cnt: &mut [u16; MAX_TREE_DEPTH as usize + 1],
    lmax: usize,
    mut n_fold: usize,
) -> bool {
    for l in (2..=lmax).rev() {
        if n_fold == 0 {
            break;
        }
        let pairs = (usize::from(cnt[l]) >> 1).min(n_fold);
        if pairs > 0 {
            cnt[l] -= (2 * pairs) as u16;
            cnt[l - 1] += pairs as u16;
            n_fold -= pairs;
        }
    }
    n_fold == 0
}

/// Fast (`O(lmax^2)`) greedy Kraft-and-count-preserving bit-coalescing pass over `cnt[1..=lmax]`.
fn greedy_coalesce_counts(
    cnt: &mut [u16; MAX_TREE_DEPTH as usize + 1],
    lmax: usize,
    p_u64: &[u64],
    cur_bits: &mut f64,
    max_raw_bits: f64,
) {
    let mut pos = [0usize; MAX_TREE_DEPTH as usize + 2];
    for _iter in 0..5 {
        pos[1] = 0;
        let mut multi = false;
        for l in 1..=lmax {
            if cnt[l].count_ones() > 1 {
                multi = true;
            }
            pos[l + 1] = pos[l] + usize::from(cnt[l]);
        }
        if !multi {
            break;
        }

        let mut best_gain = 0i32;
        let mut best_dbits = f64::INFINITY;
        let mut best_move = (0u8, 0usize, 0usize, 0u16, 0u16);

        for a in 1..lmax {
            let ca = cnt[a];
            if ca == 0 {
                continue;
            }
            let q = ca & ca.wrapping_neg();
            if q > 8 {
                continue;
            }
            let q_usz = usize::from(q);
            let w_demote = (p_u64[pos[a + 1]] - p_u64[pos[a + 1] - q_usz]) as f64;
            for b in (a + 2)..=lmax {
                let shift = b - 1 - a;
                let Some(r_usz) = q_usz.checked_shl(shift as u32) else {
                    break;
                };
                if r_usz > usize::from(cnt[b]) {
                    continue;
                }
                let r = r_usz as u16;
                let w_promote = (p_u64[pos[b] + r_usz] - p_u64[pos[b]]) as f64;
                let dbits = w_demote - w_promote;
                if *cur_bits + dbits > max_raw_bits {
                    continue;
                }
                let (old_c, new_c) = if a + 1 == b - 1 {
                    let o = ca.count_ones() + cnt[a + 1].count_ones() + cnt[b].count_ones();
                    let n = (ca - q).count_ones()
                        + (cnt[a + 1] + q + r).count_ones()
                        + (cnt[b] - r).count_ones();
                    (o as i32, n as i32)
                } else {
                    let o = ca.count_ones()
                        + cnt[a + 1].count_ones()
                        + cnt[b - 1].count_ones()
                        + cnt[b].count_ones();
                    let n = (ca - q).count_ones()
                        + (cnt[a + 1] + q).count_ones()
                        + (cnt[b - 1] + r).count_ones()
                        + (cnt[b] - r).count_ones();
                    (o as i32, n as i32)
                };
                let gain = old_c - new_c;
                if gain > best_gain || (gain == best_gain && gain > 0 && dbits < best_dbits) {
                    best_gain = gain;
                    best_dbits = dbits;
                    best_move = (0, a, b, q, r);
                }
            }
        }

        for a in 1..lmax {
            let ca = cnt[a];
            if ca == 0 {
                continue;
            }
            let q = ca & ca.wrapping_neg();
            if q > 8 || cnt[a + 1] < q {
                continue;
            }
            let q_usz = usize::from(q);
            let w_promote = (p_u64[pos[a + 1] + q_usz] - p_u64[pos[a + 1]]) as f64;
            for b in (a + 1)..lmax {
                let shift = b - a;
                let Some(r_usz) = q_usz.checked_shl(shift as u32) else {
                    break;
                };
                let avail_b = if b == a + 1 {
                    usize::from(cnt[b]).saturating_sub(q_usz)
                } else {
                    usize::from(cnt[b])
                };
                if r_usz > avail_b {
                    continue;
                }
                let r = r_usz as u16;
                let w_demote = (p_u64[pos[b + 1]] - p_u64[pos[b + 1] - r_usz]) as f64;
                let dbits = w_demote - w_promote;
                if *cur_bits + dbits > max_raw_bits {
                    continue;
                }
                let (old_c, new_c) = if b == a + 1 {
                    let o = ca.count_ones() + cnt[a + 1].count_ones() + cnt[a + 2].count_ones();
                    let n = (ca + q).count_ones()
                        + (cnt[a + 1] - q - r).count_ones()
                        + (cnt[a + 2] + r).count_ones();
                    (o as i32, n as i32)
                } else {
                    let o = ca.count_ones()
                        + cnt[a + 1].count_ones()
                        + cnt[b].count_ones()
                        + cnt[b + 1].count_ones();
                    let n = (ca + q).count_ones()
                        + (cnt[a + 1] - q).count_ones()
                        + (cnt[b] - r).count_ones()
                        + (cnt[b + 1] + r).count_ones();
                    (o as i32, n as i32)
                };
                let gain = old_c - new_c;
                if gain > best_gain || (gain == best_gain && gain > 0 && dbits < best_dbits) {
                    best_gain = gain;
                    best_dbits = dbits;
                    best_move = (1, a, b, q, r);
                }
            }
        }

        if best_gain <= 0 {
            break;
        }
        let (kind, a, b, q, r) = best_move;
        if kind == 0 {
            cnt[a] -= q;
            cnt[a + 1] += q;
            cnt[b] -= r;
            cnt[b - 1] += r;
        } else {
            cnt[a] += q;
            cnt[a + 1] -= q;
            cnt[b] -= r;
            cnt[b + 1] += r;
        }
        *cur_bits += best_dbits;
    }
}

/// Reshapes length-limited (`<= 11`) Huffman `code_lens` to favor larger `2^d` flat subtrees and
/// fewer internal merges, adopting the candidate only if its compressed bits stay within budget
/// and its modeled decode time improves significantly.
///
/// Returns `true` if `code_lens` was updated, or `false` if the baseline was kept.
///
/// Ghost symbols added by grouped DP tiers ([`JointEffort::Coarse`] / [`JointEffort::Auto`]) are
/// strictly chosen from unused symbols `< max_syms`, so `Pow2-Bin` trees (`max_syms = MAX_SYMS`)
/// remain valid under [`crate::PivcoTree::from_bytes_bounded`].
#[inline]
const fn ceil_log2_u8(n: usize) -> u8 {
    if n <= 1 {
        0
    } else {
        (usize::BITS - (n - 1).leading_zeros()) as u8
    }
}

/// Exact globally optimal flat-aware skeleton with `max_internal_depth <= 3` (`8` internal slots
/// at depth 3). Each terminal is either a single leaf (`a = 0`) or a `Flat(a)` (`a in 2..=7`)
/// placed at internal depth `d in {1, 2, 3}` (consuming `8 >> d` = `4, 2, 1` slots).
///
/// Runs in `~5 us` with zero heap allocations (`dp[9][257]` on stack).
fn build_depth3_flat_lens(
    counts: &[u64; MAX_SYMBOLS],
    code_lens: &mut [u8; MAX_SYMBOLS],
    max_syms: usize,
    max_depth: u8,
) -> bool {
    const SLOTS: usize = 8;
    const FLAT_POWS: [u8; 7] = [0, 2, 3, 4, 5, 6, 7];
    // Lagrangian objective in 1/16-bit units: `16 * code_len + LAMBDA_X16 * int_d`.
    // A `0.375` bits/split penalty (`6 / 16`) avoids pointless depth-3 splits on near-flat binary
    // distributions while preserving depth-3 structure on skewed text/JSON/SQL.
    const LAMBDA_X16: u32 = 6;

    let sym_bound = max_syms.min(MAX_SYMBOLS);
    let max_count = counts[..sym_bound].iter().copied().max().unwrap_or(0);
    if max_count == 0 {
        return false;
    }
    // Scale counts so `total * 256 <= u32::MAX` (16-bit max per symbol -> `<= 256 * 2^16 * 256`
    // fits in `u32` when total <= 2^23), keeping `dp[9][257]` at `9.2 KiB` on the stack.
    let shift = (64 - max_count.leading_zeros()).saturating_sub(15);

    let mut keys = [0u64; MAX_SYMBOLS];
    let mut sigma = 0usize;
    for (sym, &c) in counts[..sym_bound].iter().enumerate() {
        if c > 0 {
            let f = ((c >> shift).max(1)) as u32;
            keys[sigma] = (u64::from(!f) << 8) | (sym as u64);
            sigma += 1;
        }
    }
    if sigma <= 1 {
        return false;
    }
    if sigma <= 2 {
        return build_shallow_flat_lens(counts, code_lens, 2, max_syms, max_depth);
    }
    keys[..sigma].sort_unstable();

    let mut pf = [0u32; MAX_SYMBOLS + 1];
    for i in 0..sigma {
        let f = !(keys[i] >> 8) as u32;
        pf[i + 1] = pf[i].saturating_add(f);
    }
    let total = pf[sigma];

    // Baseline: single Flat(ceil(log2(sigma))) at internal depth 0 (zero split penalty).
    let d0 = ceil_log2_u8(sigma);
    let n0 = 1usize << d0;
    let flat0_cost = if n0 <= sym_bound && d0 <= max_depth {
        total.saturating_mul(16 * u32::from(d0))
    } else {
        u32::MAX
    };

    // `dp[s][k]` = min Lagrangian cost to cover `k < sigma` most-frequent symbols using `s`
    // depth-3 slots. Any transition reaching `nk >= sigma` covers all active symbols and directly
    // updates `best_*` (padding the remaining `SLOTS - ns` slots with `rem_slots.count_ones()`
    // zero-weight ghost leaves).
    let mut dp = [[u32::MAX; MAX_SYMBOLS]; SLOTS];
    let mut choice = [[0u32; MAX_SYMBOLS]; SLOTS];
    dp[0][0] = 0;

    let mut best_bits = flat0_cost;
    let mut best_end: Option<(usize, usize, u32)> = None; // (ns, nk, packed_choice)

    // Try internal depths d = 1 (4 slots), d = 2 (2 slots), d = 3 (1 slot).
    for s in 0..SLOTS {
        let mut reachable = [0u16; MAX_SYMBOLS];
        let mut n_reach = 0usize;
        for (k, &v) in dp[s][..sigma].iter().enumerate() {
            if v != u32::MAX {
                reachable[n_reach] = k as u16;
                n_reach += 1;
            }
        }
        if n_reach == 0 {
            continue;
        }
        for &(int_d, slot_cost) in &[(1u8, 4usize), (2u8, 2usize), (3u8, 1usize)] {
            let ns = s + slot_cost;
            if ns > SLOTS {
                continue;
            }
            let rem_ghosts = (SLOTS - ns).count_ones() as usize;
            let split_pen = LAMBDA_X16 * u32::from(int_d);
            for &a in &FLAT_POWS {
                let code_len = int_d + a;
                if code_len > max_depth {
                    continue;
                }
                let cnt = 1usize << a;
                let Some(max_k_total) = sym_bound.checked_sub(cnt + rem_ghosts) else {
                    continue;
                };
                let unit_cost = 16 * u32::from(code_len) + split_pen;
                let packed_meta = ((s as u32) << 23) | ((u32::from(code_len)) << 9) | (cnt as u32);
                for &k_u16 in &reachable[..n_reach] {
                    let k = usize::from(k_u16);
                    if k > max_k_total {
                        break;
                    }
                    let base = dp[s][k];
                    let nk = k + cnt;
                    let w_lo = pf[k];
                    let w_hi = pf[nk.min(sigma)];
                    let cost = base.saturating_add((w_hi - w_lo).saturating_mul(unit_cost));
                    if nk >= sigma {
                        if cost < best_bits {
                            best_bits = cost;
                            best_end = Some((ns, nk, packed_meta | ((k as u32) << 14)));
                        }
                    } else if ns < SLOTS && cost < dp[ns][nk] {
                        dp[ns][nk] = cost;
                        // Pack `(s: 4b, k: 9b, code_len: 5b, cnt: 9b)` into u32.
                        choice[ns][nk] = packed_meta | ((k as u32) << 14);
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
    let mut cur = sigma;
    for (s, &c) in counts[..sym_bound].iter().enumerate() {
        if cur >= total_leaves {
            break;
        }
        if c == 0 {
            syms[cur] = s as u8;
            cur += 1;
        }
    }
    if cur < total_leaves {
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
    // (4 slots -> depth 1, 2 slots -> depth 2, 1 slot -> depth 3).
    let rem_slots = SLOTS - end_slots;
    let mut g_pos = end_leaves;
    for &(bit, depth) in &[(4usize, 1u8), (2usize, 2u8), (1usize, 3u8)] {
        if (rem_slots & bit) != 0 {
            code_lens[usize::from(syms[g_pos])] = depth;
            g_pos += 1;
        }
    }

    // Backtrack `choice` from `(end_slots, end_leaves)`.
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
        packed = choice[prev_s][prev_k];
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
pub(crate) fn build_shallow_flat_lens(
    counts: &[u64; MAX_SYMBOLS],
    code_lens: &mut [u8; MAX_SYMBOLS],
    max_splits: usize,
    max_syms: usize,
    max_depth: u8,
) -> bool {
    let sym_bound = max_syms.min(MAX_SYMBOLS);
    let max_count = counts[..sym_bound].iter().copied().max().unwrap_or(0);
    if max_count == 0 {
        return false;
    }
    let shift = (64 - max_count.leading_zeros()).saturating_sub(32);

    let mut keys = [0u64; MAX_SYMBOLS];
    let mut sigma = 0usize;
    for (sym, &c) in counts[..sym_bound].iter().enumerate() {
        if c > 0 {
            let f = ((c >> shift).max(1)) as u32;
            keys[sigma] = (u64::from(!f) << 8) | (sym as u64);
            sigma += 1;
        }
    }
    if sigma <= 1 {
        return false;
    }
    keys[..sigma].sort_unstable();

    let mut pf = [0u64; MAX_SYMBOLS + 1];
    for i in 0..sigma {
        let f = !(keys[i] >> 8) as u32;
        pf[i + 1] = pf[i] + u64::from(f);
    }
    let total = pf[sigma];

    let d0 = ceil_log2_u8(sigma);
    let n0 = 1usize << d0;
    let mut best_bits = if n0 <= sym_bound && d0 <= max_depth {
        total.saturating_mul(u64::from(d0))
    } else {
        u64::MAX
    };
    let mut best = [(n0, d0), (0, 0), (0, 0), (0, 0)];

    if max_splits >= 1 {
        for a in 0u8..=7 {
            if a == 1 {
                continue;
            }
            let na = 1usize << a;
            if na >= sigma || 1 + a > max_depth {
                continue;
            }
            let b = ceil_log2_u8(sigma - na);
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
        for a in 0u8..=7 {
            if a == 1 {
                continue;
            }
            let na = 1usize << a;
            if na >= sigma || 1 + a > max_depth {
                continue;
            }
            for b in 0u8..=7 {
                if b == 1 {
                    continue;
                }
                let nb = 1usize << b;
                if na + nb >= sigma || 2 + b > max_depth {
                    continue;
                }
                let c = ceil_log2_u8(sigma - na - nb);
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
        for a in 0u8..=6 {
            if a == 1 {
                continue;
            }
            let na = 1usize << a;
            if na >= sigma || 2 + a > max_depth {
                continue;
            }
            for b in a..=6 {
                if b == 1 {
                    continue;
                }
                let nb = 1usize << b;
                if na + nb >= sigma || 2 + b > max_depth {
                    continue;
                }
                for c in b..=7 {
                    if c == 1 {
                        continue;
                    }
                    let nc = 1usize << c;
                    let used = na + nb + nc;
                    if used >= sigma || 2 + c > max_depth {
                        continue;
                    }
                    let d = ceil_log2_u8(sigma - used).max(c);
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
    let mut cur = sigma;
    for (s, &c) in counts[..sym_bound].iter().enumerate() {
        if cur >= total_leaves {
            break;
        }
        if c == 0 {
            syms[cur] = s as u8;
            cur += 1;
        }
    }
    if cur < total_leaves {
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

#[expect(clippy::too_many_lines)]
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
    if let JointEffort::Shallow(depth) = effort {
        return match depth {
            ShallowDepth::D3 => build_depth3_flat_lens(counts, code_lens, max_syms, max_depth),
            ShallowDepth::D0 | ShallowDepth::D1 | ShallowDepth::D2 => {
                build_shallow_flat_lens(counts, code_lens, depth as usize, max_syms, max_depth)
            }
        };
    }
    let sym_bound = max_syms.min(MAX_SYMBOLS);
    let max_count = counts[..sym_bound].iter().copied().max().unwrap_or(0);
    let shift = (64 - max_count.leading_zeros()).saturating_sub(32);

    // Compact pass 1: extract active `(sym, freq)` in ascending `sym` order + per-length counts/weights.
    let mut act_sym = [MaybeUninit::<u8>::uninit(); MAX_SYMBOLS];
    let mut act_freq = [MaybeUninit::<u32>::uninit(); MAX_SYMBOLS];
    let mut bucket_cnt = [0u16; MAX_TREE_DEPTH as usize + 2];
    let mut bucket_w = [0u64; MAX_TREE_DEPTH as usize + 2];
    let mut sigma = 0usize;
    let mut min_base_len = u8::MAX;
    let mut max_base_len = 0u8;
    let mut total_w_u64 = 0u64;
    let mut base_rbits_u64 = 0u64;

    for sym in 0..sym_bound {
        let c = counts[sym];
        if c > 0 {
            let f = ((c >> shift).max(1)) as u32;
            let cl = code_lens[sym];
            act_sym[sigma].write(sym as u8);
            act_freq[sigma].write(f);
            sigma += 1;
            let b = usize::from(cl).min(usize::from(MAX_TREE_DEPTH) + 1);
            bucket_cnt[b] += 1;
            let fu = u64::from(f);
            bucket_w[b] += fu;
            total_w_u64 += fu;
            base_rbits_u64 += fu * u64::from(cl);
            if cl > 0 {
                if cl < min_base_len {
                    min_base_len = cl;
                }
                if cl > max_base_len {
                    max_base_len = cl;
                }
            }
        }
    }

    if sigma <= 3
        || total_w_u64 == 0
        || max_base_len == 0
        || max_base_len > MAX_TREE_DEPTH
        || (min_base_len == max_base_len && min_base_len <= JL_MAX_FLAT as u8)
        || bucket_cnt[0] != 0
        || bucket_cnt[usize::from(MAX_TREE_DEPTH) + 1] != 0
    {
        return false;
    }
    let total_weight = total_w_u64 as f64;
    let base_raw_bits_est = base_rbits_u64 as f64;

    let lmax = usize::from(max_depth)
        .min(usize::from(MAX_TREE_DEPTH))
        .min(sigma - 1);
    let bcap = JL_MAX_FLAT.min(lmax);
    let max_base_l = usize::from(max_base_len);

    // Pass 2 (`0..sigma`): scatter `keys` into length buckets in canonical ascending-`sym` order.
    let mut bucket_start = [0usize; MAX_TREE_DEPTH as usize + 2];
    let mut bucket_cur = [0usize; MAX_TREE_DEPTH as usize + 2];
    let mut acc_b = 0usize;
    for l in 1..=max_base_l {
        bucket_start[l] = acc_b;
        bucket_cur[l] = acc_b;
        acc_b += usize::from(bucket_cnt[l]);
    }

    let mut keys = [MaybeUninit::<u64>::uninit(); MAX_SYMBOLS];
    for i in 0..sigma {
        // SAFETY: `0..sigma` in `act_sym` and `act_freq` were initialized in pass 1.
        let sym = unsafe { act_sym[i].assume_init() };
        let f = unsafe { act_freq[i].assume_init() };
        let l = usize::from(code_lens[usize::from(sym)]);
        let dst = bucket_cur[l];
        bucket_cur[l] = dst + 1;
        keys[dst].write((u64::from(!f) << 8) | u64::from(sym));
    }

    // SAFETY: `keys[..sigma]` was initialized across the exact `sigma` bucketed slots.
    let keys_init =
        unsafe { core::slice::from_raw_parts_mut(keys.as_mut_ptr().cast::<u64>(), sigma) };

    // Evaluate baseline tree directly from canonical `keys_init` slices (`O(1)` on power-of-2 buckets!).
    let mut eval_buckets =
        [MaybeUninit::<BucketNode>::uninit(); (MAX_TREE_DEPTH as usize + 1) * JL_MAX_BUCKET];
    let (base_raw_bits, base_eff_bits, base_time) = {
        let mut blen = [0usize; MAX_TREE_DEPTH as usize + 1];
        let mut recs = 0usize;
        for l in 1..=max_base_l {
            let c = usize::from(bucket_cnt[l]);
            if c == 0 {
                continue;
            }
            if c.is_power_of_two() {
                let b = c.trailing_zeros() as usize;
                if b > JL_MAX_FLAT {
                    return false;
                }
                let Some(d) = l.checked_sub(b) else {
                    return false;
                };
                let w = bucket_w[l] as f64;
                let node = if b == 0 {
                    BucketNode {
                        time: 0.0,
                        weight: w as f32,
                        pha_saved_bits: 0.0,
                        is_internal: false,
                    }
                } else {
                    recs += 1;
                    BucketNode {
                        time: (w * JL_KAPPA_EFF[b]) as f32,
                        weight: w as f32,
                        pha_saved_bits: 0.0,
                        is_internal: true,
                    }
                };
                if blen[d] >= JL_MAX_BUCKET {
                    return false;
                }
                eval_buckets[d * JL_MAX_BUCKET + blen[d]].write(node);
                blen[d] += 1;
            } else {
                let b_top = usize::BITS as usize - 1 - (c.leading_zeros() as usize);
                if b_top > JL_MAX_FLAT {
                    return false;
                }
                let top_len = 1usize << b_top;
                let mut pos = bucket_start[l] + top_len;
                let mut rest_w = 0u64;
                for b in (0..b_top).rev() {
                    if (c & (1usize << b)) == 0 {
                        continue;
                    }
                    let need = 1usize << b;
                    let mut cw = 0u64;
                    for &k in &keys_init[pos..pos + need] {
                        cw += u64::from(!(k >> 8) as u32);
                    }
                    pos += need;
                    rest_w += cw;
                    let Some(d) = l.checked_sub(b) else {
                        return false;
                    };
                    let w = cw as f64;
                    let node = if b == 0 {
                        BucketNode {
                            time: 0.0,
                            weight: w as f32,
                            pha_saved_bits: 0.0,
                            is_internal: false,
                        }
                    } else {
                        recs += 1;
                        BucketNode {
                            time: (w * JL_KAPPA_EFF[b]) as f32,
                            weight: w as f32,
                            pha_saved_bits: 0.0,
                            is_internal: true,
                        }
                    };
                    if blen[d] >= JL_MAX_BUCKET {
                        return false;
                    }
                    eval_buckets[d * JL_MAX_BUCKET + blen[d]].write(node);
                    blen[d] += 1;
                }
                let Some(d_top) = l.checked_sub(b_top) else {
                    return false;
                };
                let w_top = (bucket_w[l] - rest_w) as f64;
                recs += 1;
                if blen[d_top] >= JL_MAX_BUCKET {
                    return false;
                }
                eval_buckets[d_top * JL_MAX_BUCKET + blen[d_top]].write(BucketNode {
                    time: (w_top * JL_KAPPA_EFF[b_top]) as f32,
                    weight: w_top as f32,
                    pha_saved_bits: 0.0,
                    is_internal: true,
                });
                blen[d_top] += 1;
            }
        }
        let Some(base_eval) = finish_bucket_eval(
            &mut eval_buckets,
            &mut blen,
            max_base_l,
            base_raw_bits_est,
            recs,
            pha_enabled,
            block_size,
            total_weight,
        ) else {
            return false;
        };
        base_eval
    };

    let bs = block_size.max(1) as f64;
    let blocks = FloatCore::ceil(total_weight / bs).max(1.0);
    let gamma_blocks = JL_GAMMA * blocks;

    // With all 256 symbols active, every non-flat root needs an internal merge. Flat(8)
    // has the lowest modeled time, so test its existing guards before sorting or the DP.
    if sym_bound == MAX_SYMBOLS
        && bcap >= 8
        && (sigma == MAX_SYMBOLS || (effort != JointEffort::Exact && sigma > 128))
    {
        let flat_bits = 8.0 * total_weight;
        let flat_time = f64::from((total_weight * JL_KAPPA_EFF[8]) as f32) + gamma_blocks;
        if flat_bits <= JL_GUARD_BITS * base_raw_bits
            && flat_bits <= JL_GUARD_BITS * base_eff_bits
            && flat_time <= JL_GUARD_TIME * base_time
        {
            code_lens.fill(8);
            return true;
        }
    }

    let is_fast = effort == JointEffort::Fast;
    let sort_max_bucket =
        if is_fast && bucket_cnt[0] == 0 && bucket_cnt[usize::from(MAX_TREE_DEPTH) + 1] == 0 {
            7usize
        } else {
            usize::from(MAX_TREE_DEPTH) + 1
        };
    for b in 0..=sort_max_bucket {
        let s = bucket_start[b];
        let e = bucket_cur[b];
        if e - s >= 2 {
            sort_u64_bucket(&mut keys_init[s..e]);
        }
    }
    if sort_max_bucket > 7 {
        let mut monotone = true;
        for i in 1..sigma {
            if (keys_init[i - 1] >> 8) > (keys_init[i] >> 8) {
                monotone = false;
                break;
            }
        }
        if !monotone {
            sort_u64_bucket(keys_init);
        }
    } else {
        let mut cross_ok = true;
        let mut prev_max_nf = 0u64;
        for b in 1..=usize::from(MAX_TREE_DEPTH) {
            let s = bucket_start[b];
            let e = bucket_cur[b];
            if s < e {
                let mut b_min_nf = u64::MAX;
                let mut b_max_nf = 0u64;
                if b <= 7 {
                    b_min_nf = keys_init[s] >> 8;
                    b_max_nf = keys_init[e - 1] >> 8;
                } else {
                    for &k in &keys_init[s..e] {
                        let nf = k >> 8;
                        if nf < b_min_nf {
                            b_min_nf = nf;
                        }
                        if nf > b_max_nf {
                            b_max_nf = nf;
                        }
                    }
                }
                if b_min_nf < prev_max_nf {
                    cross_ok = false;
                    break;
                }
                prev_max_nf = b_max_nf;
            }
        }
        if !cross_ok {
            sort_u64_bucket(keys_init);
        }
    }

    let mut leaves_sym = [MaybeUninit::<u8>::uninit(); MAX_SYMBOLS + 16];
    let mut p_u64 = [MaybeUninit::<u64>::uninit(); MAX_SYMBOLS + 17];
    p_u64[0].write(0);
    let mut acc_u64 = 0u64;
    for (i, &k) in keys_init.iter().enumerate() {
        let f = !(k >> 8) as u32;
        leaves_sym[i].write((k & 0xff) as u8);
        acc_u64 += u64::from(f);
        p_u64[i + 1].write(acc_u64);
    }

    let mut gran = match effort {
        JointEffort::Plain | JointEffort::Shallow(_) => {
            return false;
        }
        JointEffort::Exact => 1usize,
        JointEffort::Fast => {
            if sigma <= 16 {
                1
            } else if sigma <= 44 {
                2
            } else if sigma <= 80 || (sigma <= 98 && bucket_cnt[4] >= 4) {
                4
            } else {
                8
            }
        }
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

    if gran > 1 && sigma < 4 * gran {
        gran = 1;
    }
    while gran > 1 {
        let glog_cand = gran.trailing_zeros() as usize;
        if glog_cand + 1 < lmax && glog_cand <= bcap {
            break;
        }
        gran >>= 1;
    }
    let glog = gran.trailing_zeros() as usize;

    // SAFETY: `leaves_sym[..sigma]` and `p_u64[..=sigma]` are initialized.
    let leaves_base =
        unsafe { core::slice::from_raw_parts(leaves_sym.as_ptr().cast::<u8>(), sigma) };
    let p_base = unsafe { core::slice::from_raw_parts(p_u64.as_ptr().cast::<u64>(), sigma + 1) };

    // Calibrated shallow head peel (`O(1)`): preserve dominant shallow symbols while allowing
    // `Flat(3..=7)` coalescing immediately at `d_head + 1`.
    let slack = (JL_GUARD_BITS - 1.0) * base_raw_bits;
    let skewed_stream = base_raw_bits < 3.4 * total_weight;
    let mut m_peel = 0usize;
    let mut d_head = 0usize;
    let mut rem_d = 1usize;
    if glog > 0 {
        let max_peel_hl = (glog + 1).clamp(3, 5);
        let mut m_cand = 0usize;
        let mut dh = 0usize;
        for (i, &sym) in leaves_base.iter().take(12.min(sigma - 1)).enumerate() {
            let hl = usize::from(code_lens[usize::from(sym)]);
            if hl == 0 || hl > max_peel_hl {
                break;
            }
            let w_i = (p_base[i + 1] - p_base[i]) as f64;
            let keep = match hl {
                1 | 2 => true,
                3 => w_i > 0.080 * total_weight || (skewed_stream && w_i > 0.35 * slack),
                4 => {
                    (glog >= 3 && w_i > 0.058 * total_weight)
                        || (skewed_stream && w_i > 0.45 * slack)
                }
                5 => glog >= 4 && skewed_stream && w_i > 0.40 * slack,
                _ => false,
            };
            if !keep {
                break;
            }
            m_cand = i + 1;
            if hl > dh {
                dh = hl;
            }
        }
        if m_cand > 0 && dh < lmax {
            let mut used = 0usize;
            for &sym in &leaves_base[..m_cand] {
                let hl = usize::from(code_lens[usize::from(sym)]);
                used += 1usize << (dh - hl);
            }
            let cap_d = 1usize << dh;
            if used < cap_d {
                let rd = cap_d - used;
                let rem_real = sigma - m_cand;
                let pad_total = (gran - (rem_real % gran)) % gran;
                let sp_cand = (rem_real + pad_total) / gran;
                if ((rd << (lmax - dh)) >> glog) >= sp_cand
                    && ((rd << (lmax - dh)) & (gran - 1)) == 0
                {
                    m_peel = m_cand;
                    d_head = dh;
                    rem_d = rd;
                }
            }
        }
    }

    let rem_real = sigma - m_peel;
    let pad_total = if glog > 0 {
        (gran - (rem_real % gran)) % gran
    } else {
        0
    };
    let unused_avail = sym_bound.saturating_sub(sigma);
    let pad_real = pad_total.min(unused_avail);
    let pad_virt = pad_total - pad_real;

    let mut sigma_real_pad = sigma;
    if pad_real > 0 {
        let mut added = 0usize;
        for s in 0..sym_bound {
            if added >= pad_real {
                break;
            }
            if counts[s] == 0 {
                leaves_sym[sigma_real_pad].write(s as u8);
                p_u64[sigma_real_pad + 1].write(total_w_u64);
                sigma_real_pad += 1;
                added += 1;
            }
        }
        if added < pad_real {
            return false;
        }
    }
    let sigma_dp_total = sigma_real_pad + pad_virt;
    for i in sigma_real_pad..sigma_dp_total {
        p_u64[i + 1].write(total_w_u64);
    }

    let max_raw_bits = JL_GUARD_BITS * base_raw_bits;
    let max_eff_bits = JL_GUARD_BITS * base_eff_bits;
    let max_time = JL_GUARD_TIME * base_time;

    // SAFETY: `leaves_sym[..sigma_real_pad]` and `p_u64[..=sigma_dp_total]` are initialized.
    let leaves_init =
        unsafe { core::slice::from_raw_parts(leaves_sym.as_ptr().cast::<u8>(), sigma_real_pad) };
    let p_init =
        unsafe { core::slice::from_raw_parts(p_u64.as_ptr().cast::<u64>(), sigma_dp_total + 1) };

    let mut best_cnt = [0u16; MAX_TREE_DEPTH as usize + 1];
    let mut best_score = f64::INFINITY;
    let mut found = false;

    let mut try_counts = |mut cnt: [u16; MAX_TREE_DEPTH as usize + 1], do_coalesce: bool| -> bool {
        if pad_virt > 0 && !fold_virtual_ghosts(&mut cnt, lmax, pad_virt) {
            return false;
        }
        let mut dp_bits_u64 = 0u64;
        let mut cur = 0usize;
        for l in 1..=lmax {
            let c_l = usize::from(cnt[l]);
            if c_l == 0 {
                continue;
            }
            if cur + c_l > sigma_real_pad {
                return false;
            }
            dp_bits_u64 += (p_init[cur + c_l] - p_init[cur]) * (l as u64);
            cur += c_l;
        }
        if cur != sigma_real_pad {
            return false;
        }
        let mut dp_bits = dp_bits_u64 as f64;
        if do_coalesce && dp_bits <= max_raw_bits * 1.005 {
            greedy_coalesce_counts(
                &mut cnt,
                lmax,
                &p_init[..=sigma_real_pad],
                &mut dp_bits,
                max_raw_bits,
            );
        }
        if dp_bits > max_raw_bits {
            return false;
        }

        let Some((cand_raw, cand_eff, cand_time)) = eval_level_counts(
            &cnt,
            leaves_init,
            &p_init[..=sigma_real_pad],
            counts,
            pha_enabled,
            block_size,
            total_weight,
            &mut eval_buckets,
        ) else {
            return false;
        };
        if cand_raw <= max_raw_bits && cand_eff <= max_eff_bits && cand_time <= max_time {
            let score = cand_time + JL_TIEBREAK_BITS * cand_eff;
            if score < best_score {
                best_score = score;
                best_cnt = cnt;
                found = true;
            }
            true
        } else {
            false
        }
    };

    if glog == 0 {
        run_dp_cascade(
            &p_init[..=sigma],
            sigma,
            0,
            1,
            0,
            lmax,
            bcap,
            &JL_KAPPA_EFF,
            gamma_blocks,
            false,
            |bl| try_counts(*bl, false),
        );
    } else {
        let sp = (sigma_dp_total - m_peel) / gran;
        let mut pg = [MaybeUninit::<u64>::uninit(); MAX_SYMBOLS / 2 + 2];
        let base_p = p_init[m_peel];
        for i in 0..=sp {
            pg[i].write(p_init[m_peel + i * gran] - base_p);
        }
        // SAFETY: `pg[..=sp]` was initialized above.
        let grp_prefix = unsafe { core::slice::from_raw_parts(pg.as_ptr().cast::<u64>(), sp + 1) };
        let do_coal = is_fast || m_peel > 0 || pad_virt > 0;
        run_dp_cascade(
            grp_prefix,
            sp,
            d_head,
            rem_d,
            glog,
            lmax,
            bcap - glog,
            &JL_KAPPA_EFF[glog..],
            gamma_blocks,
            true,
            |bl| {
                let mut cnt = [0u16; MAX_TREE_DEPTH as usize + 1];
                for &sym in &leaves_init[..m_peel] {
                    let hl = usize::from(code_lens[usize::from(sym)]);
                    cnt[hl] += 1;
                }
                for l in 1..=lmax {
                    cnt[l] += bl[l] << glog;
                }
                try_counts(cnt, do_coal)
            },
        );
    }

    if found {
        code_lens.fill(0);
        let mut pos = 0usize;
        for l in 1..=lmax {
            let c_l = usize::from(best_cnt[l]);
            for &sym in &leaves_init[pos..pos + c_l] {
                code_lens[usize::from(sym)] = l as u8;
            }
            pos += c_l;
        }
        true
    } else {
        false
    }
}

#[cfg(test)]
mod grouped_flat8_guard_tests {
    use super::*;

    #[test]
    fn grouped_flat8_keeps_budget_and_exact_missing_symbol_guards() {
        let mut counts = [0u64; MAX_SYMBOLS];
        counts[..240].fill(1000);
        counts[0] = 2000;
        let plain = crate::tree::huffman_code_lens(&counts, 11, JointEffort::Plain, false, 32768);
        let baseline_bits: u64 = counts
            .iter()
            .zip(plain)
            .map(|(&n, len)| n * u64::from(len))
            .sum();
        for pha in [false, true] {
            for effort in [JointEffort::Fast, JointEffort::Coarse, JointEffort::Auto] {
                let mut lens = plain;
                assert!(joint_optimize_lengths_bounded(
                    &counts,
                    &mut lens,
                    effort,
                    pha,
                    32768,
                    MAX_SYMBOLS,
                    11
                ));
                assert_eq!(lens, [8; MAX_SYMBOLS]);
                assert!(
                    (8 * counts.iter().sum::<u64>()) as f64 <= JL_GUARD_BITS * baseline_bits as f64
                );
            }
            let mut lens = plain;
            joint_optimize_lengths_bounded(
                &counts,
                &mut lens,
                JointEffort::Exact,
                pha,
                32768,
                MAX_SYMBOLS,
                11,
            );
            assert_eq!(lens[240..], [0; 16]);
            let mut bounded = plain;
            joint_optimize_lengths_bounded(
                &counts,
                &mut bounded,
                JointEffort::Auto,
                pha,
                32768,
                255,
                11,
            );
            assert_eq!(bounded[255], 0);
        }
    }
}
