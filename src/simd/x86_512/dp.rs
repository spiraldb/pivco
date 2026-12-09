// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! AVX-512 slot-DP row sweep and doubling-transition kernels.

use core::arch::x86_64::_CMP_GT_OQ;
use core::arch::x86_64::_CMP_LT_OQ;
use core::arch::x86_64::_mm256_mask_storeu_epi16;
use core::arch::x86_64::_mm256_maskz_loadu_epi16;
use core::arch::x86_64::_mm256_or_si256;
use core::arch::x86_64::_mm256_set1_epi16;
use core::arch::x86_64::_mm512_add_epi32;
use core::arch::x86_64::_mm512_add_ps;
use core::arch::x86_64::_mm512_and_si512;
use core::arch::x86_64::_mm512_cmp_ps_mask;
use core::arch::x86_64::_mm512_cmpeq_epi32_mask;
use core::arch::x86_64::_mm512_cmpneq_epi32_mask;
use core::arch::x86_64::_mm512_mask_blend_ps;
use core::arch::x86_64::_mm512_mask_i32gather_ps;
use core::arch::x86_64::_mm512_mask_storeu_ps;
use core::arch::x86_64::_mm512_mask_sub_epi32;
use core::arch::x86_64::_mm512_maskz_loadu_ps;
use core::arch::x86_64::_mm512_mul_ps;
use core::arch::x86_64::_mm512_mullo_epi32;
use core::arch::x86_64::_mm512_set_epi32;
use core::arch::x86_64::_mm512_set1_epi32;
use core::arch::x86_64::_mm512_set1_ps;
use core::arch::x86_64::_mm512_setzero_ps;
use core::arch::x86_64::_mm512_setzero_si512;
use core::arch::x86_64::_mm512_srli_epi32;
use core::arch::x86_64::_mm512_sub_epi32;
use core::mem::MaybeUninit;

/// `AVX-512` `solve_slot_dp` 0/1 row sweep: for each chunk power `b` in `border` order,
/// `row[j + 2^(b-1)] = min(row[j + 2^(b-1)], row[j] + a_b * dpt[b][j] + tc1)` over
/// `j in 0..=jcap - 2^(b-1)`, recording `prow[j] | 1 << b` wherever the take wins.
///
/// Every candidate reads the row as it was before this `b`'s pass, exactly as the scalar sweep's
/// descending `j` loop does, so 16 `j` at a time from the top down give the same row. The sum is
/// rounded in the scalar order (`(row[j] + a * dpt) + tc1`, no `FMA`), so results are bit-identical.
///
/// # Safety
///
/// Requires `AVX512F` + `AVX512BW` + `AVX512VL`; `row` and `prow` hold at least `jcap + 1`
/// elements and every `dpt_parity[b * dpt_stride..][..=jcap]` with `b` in `border` is in bounds.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(in crate::simd) unsafe fn dp_sweep_row_avx512(
    row: &mut [f32],
    prow: &mut [MaybeUninit<u16>],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    a_coeff: &[f32],
    tc1: f32,
    dpt_parity: &[f32],
    dpt_stride: usize,
) {
    debug_assert!(row.len() > jcap && prow.len() > jcap);
    if jcap < 128 && dpt_stride > jcap && bmax <= 8 {
        // SAFETY: Same initialized bounds as this sweep; the width and stride guards
        // ensure all live lanes fit the register specialization.
        unsafe {
            super::super::x86_dp::sweep_avx512(
                row, prow, jcap, border, bmax, a_coeff, tc1, dpt_parity, dpt_stride,
            );
        }
        return;
    }
    prow[..=jcap].fill(MaybeUninit::new(0));
    let rp = row.as_mut_ptr();
    let pp = prow.as_mut_ptr().cast::<u16>();
    let vtc = _mm512_set1_ps(tc1);
    let vneg_inf = _mm512_set1_ps(f32::NEG_INFINITY);
    for &b in border {
        if b > bmax {
            continue;
        }
        let jstep = 1usize << (b - 1);
        if jcap < jstep {
            continue;
        }
        debug_assert!(dpt_parity.len() > b * dpt_stride + jcap);
        let a = a_coeff[b];
        let va = _mm512_set1_ps(a);
        let vbit = _mm256_set1_epi16((1u16 << b) as i16);
        // SAFETY: `b * dpt_stride + j` stays in `dpt_parity` for every `j <= jcap` (caller).
        let dpb = unsafe { dpt_parity.as_ptr().add(b * dpt_stride) };
        let mut end = jcap - jstep + 1;
        while end > 0 {
            let start = end.saturating_sub(16);
            let m: u16 = ((1u32 << (end - start)) - 1) as u16;
            // SAFETY: lanes in `m` cover `start..end`, so sources stay `<= jcap - jstep` and
            // destinations `<= jcap`, inside `row`, `prow` and the `dpt` row (caller).
            unsafe {
                let src = _mm512_maskz_loadu_ps(m, rp.add(start));
                let dp = _mm512_maskz_loadu_ps(m, dpb.add(start));
                let dst = _mm512_maskz_loadu_ps(m, rp.add(start + jstep));
                let psrc = _mm256_maskz_loadu_epi16(m, pp.add(start).cast());
                let cand = _mm512_add_ps(_mm512_add_ps(src, _mm512_mul_ps(va, dp)), vtc);
                // The scalar sweep skips non-finite sources. `+inf` and NaN candidates already fail
                // the compare; `-inf` needs its own mask.
                let take = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(cand, dst)
                    & _mm512_cmp_ps_mask::<_CMP_GT_OQ>(src, vneg_inf)
                    & m;
                _mm512_mask_storeu_ps(rp.add(start + jstep), take, cand);
                _mm256_mask_storeu_epi16(
                    pp.add(start + jstep).cast(),
                    take,
                    _mm256_or_si256(psrc, vbit),
                );
            }
            end = start;
        }
    }
}

/// `AVX-512` `solve_slot_dp` doubling transition for one destination row: for every
/// `jp2 in jlo..=jhi2`, `cost[nrow_off + jp2]` takes the source `cost[row_off(t1) + src_j]` with
/// `t1 = t0 + jp2`, plus the lone-leaf take `a0 * dp0[k1] + tcz` when `t1` and `k1 = 2 * jp2 + pp`
/// differ in parity (and `+inf` when that take has no leaf, `k1 == 0`).
///
/// When `TRIANGULAR` is `false`, row `t` starts at `t * w`; when `TRIANGULAR` is `true`, row `t`
/// has `t / 2 + 1` columns and starts at `floor((t + 1) / 2) * floor((t + 2) / 2)`.
///
/// Sources lie on other rows, except the lane `t1 == tp` that reads its own destination, which a
/// gather reads before the store. Sums round in the scalar order, so results are bit-identical.
///
/// # Safety
///
/// Requires `AVX512F`; every source index the scalar loop reads is initialized and in `cost`,
/// `nrow_off + jhi2 < cost.len()`, and `2 * jhi2 + pp < dp0.len()`.
#[expect(clippy::too_many_arguments, clippy::many_single_char_names)]
#[target_feature(enable = "avx512f")]
pub(in crate::simd) unsafe fn dp_double_row_avx512<const TRIANGULAR: bool>(
    cost: &mut [MaybeUninit<f32>],
    w: usize,
    nrow_off: usize,
    jlo: usize,
    jhi2: usize,
    t0: usize,
    pp: usize,
    a0: f32,
    tcz: f32,
    dp0: &[f32],
) {
    debug_assert!(nrow_off + jhi2 < cost.len() && 2 * jhi2 + pp < dp0.len());
    let base = cost.as_mut_ptr().cast::<f32>();
    let iota = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    let one = _mm512_set1_epi32(1);
    let vpp = _mm512_set1_epi32(pp as i32);
    let vt0 = _mm512_set1_epi32(t0 as i32);
    let vw = _mm512_set1_epi32(w as i32);
    let va0 = _mm512_set1_ps(a0);
    let vtc = _mm512_set1_ps(tcz);
    let vinf = _mm512_set1_ps(f32::INFINITY);
    let mut j0 = jlo;
    while j0 <= jhi2 {
        let n = (jhi2 + 1 - j0).min(16);
        let valid: u16 = ((1u32 << n) - 1) as u16;
        let j = _mm512_add_epi32(_mm512_set1_epi32(j0 as i32), iota);
        let t1 = _mm512_add_epi32(vt0, j);
        let k1 = _mm512_add_epi32(_mm512_add_epi32(j, j), vpp);
        // Lone-leaf take where `t1` and `k1` (parity `pp`) differ in parity: it reads
        // `src_j = jp2 + pp - 1`, the plain transition `src_j = jp2`.
        let take = _mm512_cmpneq_epi32_mask(_mm512_and_si512(t1, one), vpp) & valid;
        let src = _mm512_mask_sub_epi32(j, take, j, _mm512_sub_epi32(one, vpp));
        let row_off = if TRIANGULAR {
            _mm512_mullo_epi32(
                _mm512_srli_epi32::<1>(_mm512_add_epi32(t1, one)),
                _mm512_srli_epi32::<1>(_mm512_add_epi32(_mm512_add_epi32(t1, one), one)),
            )
        } else {
            _mm512_mullo_epi32(t1, vw)
        };
        let idx = _mm512_add_epi32(row_off, src);
        let no_leaf = _mm512_cmpeq_epi32_mask(k1, _mm512_setzero_si512()) & take;
        // SAFETY: lanes in `valid & !no_leaf` read exactly the elements the scalar loop reads,
        // and lanes in `take` read `dp0[k1]` with `k1 <= 2 * jhi2 + pp` (caller).
        unsafe {
            let g = _mm512_mask_i32gather_ps::<4>(vinf, valid & !no_leaf, idx, base.cast());
            let d =
                _mm512_mask_i32gather_ps::<4>(_mm512_setzero_ps(), take, k1, dp0.as_ptr().cast());
            let with_leaf = _mm512_add_ps(_mm512_add_ps(g, _mm512_mul_ps(va0, d)), vtc);
            let val = _mm512_mask_blend_ps(take, g, with_leaf);
            _mm512_mask_storeu_ps(base.add(nrow_off + j0), valid, val);
        }
        j0 += 16;
    }
}
