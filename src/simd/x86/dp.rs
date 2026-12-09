// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

use core::arch::x86_64::_mm_loadu_si128;
use core::arch::x86_64::_mm_or_si128;

/// 8-wide AVX2 backward 0/1 sweep for one destination row of `solve_slot_dp`.
///
/// Mirrors `dp_sweep_row_avx512` using non-FMA `_mm256_add_ps(src, _mm256_mul_ps(va, dp))` so
/// floating-point rounding is bit-identical to scalar and AVX-512.
///
/// # Safety
///
/// Requires `AVX2`; `row` and `prow` hold at least `jcap + 1` elements and `dpt_parity` holds
/// at least `(bmax + 1) * dpt_stride` floats with `dpt_stride > jcap`.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn dp_sweep_row_avx2(
    row: &mut [f32],
    prow: &mut [core::mem::MaybeUninit<u16>],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    a_coeff: &[f32],
    tc1: f32,
    dpt_parity: &[f32],
    dpt_stride: usize,
) {
    use core::arch::x86_64::_CMP_GT_OQ;
    use core::arch::x86_64::_CMP_LT_OQ;
    use core::arch::x86_64::_mm_blendv_epi8;
    use core::arch::x86_64::_mm_packs_epi32;
    use core::arch::x86_64::_mm_set1_epi16;
    use core::arch::x86_64::_mm_storeu_si128;
    use core::arch::x86_64::_mm256_add_ps;
    use core::arch::x86_64::_mm256_and_ps;
    use core::arch::x86_64::_mm256_blendv_ps;
    use core::arch::x86_64::_mm256_castps_si256;
    use core::arch::x86_64::_mm256_castsi256_si128;
    use core::arch::x86_64::_mm256_cmp_ps;
    use core::arch::x86_64::_mm256_extracti128_si256;
    use core::arch::x86_64::_mm256_loadu_ps;
    use core::arch::x86_64::_mm256_mul_ps;
    use core::arch::x86_64::_mm256_set1_ps;
    use core::arch::x86_64::_mm256_storeu_ps;

    debug_assert!(row.len() > jcap && prow.len() > jcap);
    if jcap < 32 && dpt_stride > jcap && bmax <= 8 {
        // SAFETY: Same initialized bounds as this sweep; the width and stride guards
        // ensure all live lanes fit the register specialization.
        unsafe {
            super::super::x86_dp::sweep_avx2(
                row, prow, jcap, border, bmax, a_coeff, tc1, dpt_parity, dpt_stride,
            );
        }
        return;
    }
    prow[..=jcap].fill(core::mem::MaybeUninit::new(0));
    let rp = row.as_mut_ptr();
    let pp = prow.as_mut_ptr().cast::<u16>();
    let vtc = _mm256_set1_ps(tc1);
    let vneg_inf = _mm256_set1_ps(f32::NEG_INFINITY);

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
        let va = _mm256_set1_ps(a);
        let bit = 1u16 << b;
        let vbit = _mm_set1_epi16(bit as i16);
        // SAFETY: `b * dpt_stride + j` stays in `dpt_parity` for every `j <= jcap` (caller).
        let dpb = unsafe { dpt_parity.as_ptr().add(b * dpt_stride) };
        let mut end = jcap - jstep + 1;
        while end >= 8 {
            let start = end - 8;
            // SAFETY: `start + 8 <= jcap - jstep + 1`, so sources stay `<= jcap - jstep` and
            // destinations `<= jcap`, inside `row`, `prow`, and `dpt_parity`.
            unsafe {
                let src = _mm256_loadu_ps(rp.add(start));
                let dp = _mm256_loadu_ps(dpb.add(start));
                let dst = _mm256_loadu_ps(rp.add(start + jstep));
                let psrc = _mm_loadu_si128(pp.add(start).cast());
                let pdst = _mm_loadu_si128(pp.add(start + jstep).cast());
                let cand = _mm256_add_ps(_mm256_add_ps(src, _mm256_mul_ps(va, dp)), vtc);
                let take = _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_LT_OQ>(cand, dst),
                    _mm256_cmp_ps::<_CMP_GT_OQ>(src, vneg_inf),
                );
                _mm256_storeu_ps(rp.add(start + jstep), _mm256_blendv_ps(dst, cand, take));
                let take_i = _mm256_castps_si256(take);
                let m16 = _mm_packs_epi32(
                    _mm256_castsi256_si128(take_i),
                    _mm256_extracti128_si256::<1>(take_i),
                );
                _mm_storeu_si128(
                    pp.add(start + jstep).cast(),
                    _mm_blendv_epi8(pdst, _mm_or_si128(psrc, vbit), m16),
                );
            }
            end = start;
        }
        while end > 0 {
            end -= 1;
            // SAFETY: `end < jcap - jstep + 1`, so `end` and `end + jstep` are in bounds.
            unsafe {
                let src = *rp.add(end);
                if src.is_finite() {
                    let cand = (src + a * *dpb.add(end)) + tc1;
                    let dst_ptr = rp.add(end + jstep);
                    if cand < *dst_ptr {
                        *dst_ptr = cand;
                        *pp.add(end + jstep) = *pp.add(end) | bit;
                    }
                }
            }
        }
    }
}

/// 8-wide AVX2 `solve_slot_dp` doubling transition for one destination row, mirroring
/// `dp_double_row_avx512` with scalar tail for the final `< 8` elements.
///
/// # Safety
///
/// Requires `AVX2`; every source index the scalar loop reads is initialized and in `cost`,
/// `nrow_off + jhi2 < cost.len()`, and `2 * jhi2 + pp < dp0.len()`.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn dp_double_row_avx2(
    cost: &mut [core::mem::MaybeUninit<f32>],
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
    use core::arch::x86_64::_mm256_add_epi32;
    use core::arch::x86_64::_mm256_add_ps;
    use core::arch::x86_64::_mm256_and_ps;
    use core::arch::x86_64::_mm256_and_si256;
    use core::arch::x86_64::_mm256_andnot_si256;
    use core::arch::x86_64::_mm256_blendv_ps;
    use core::arch::x86_64::_mm256_castsi256_ps;
    use core::arch::x86_64::_mm256_cmpeq_epi32;
    use core::arch::x86_64::_mm256_mask_i32gather_ps;
    use core::arch::x86_64::_mm256_mul_ps;
    use core::arch::x86_64::_mm256_mullo_epi32;
    use core::arch::x86_64::_mm256_set_epi32;
    use core::arch::x86_64::_mm256_set1_epi32;
    use core::arch::x86_64::_mm256_set1_ps;
    use core::arch::x86_64::_mm256_setzero_ps;
    use core::arch::x86_64::_mm256_setzero_si256;
    use core::arch::x86_64::_mm256_storeu_ps;
    use core::arch::x86_64::_mm256_sub_epi32;
    use core::arch::x86_64::_mm256_xor_si256;

    debug_assert!(nrow_off + jhi2 < cost.len() && 2 * jhi2 + pp < dp0.len());
    let base = cost.as_mut_ptr().cast::<f32>();
    let iota = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    let one = _mm256_set1_epi32(1);
    let all_ones = _mm256_set1_epi32(-1);
    let vpp = _mm256_set1_epi32(pp as i32);
    let vt0 = _mm256_set1_epi32(t0 as i32);
    let vw = _mm256_set1_epi32(w as i32);
    let vsub_take = _mm256_sub_epi32(one, vpp);
    let va0 = _mm256_set1_ps(a0);
    let vtc = _mm256_set1_ps(tcz);
    let vinf = _mm256_set1_ps(f32::INFINITY);
    let zeros = _mm256_setzero_si256();
    let mut j0 = jlo;

    while j0 + 8 <= jhi2 + 1 {
        let j = _mm256_add_epi32(_mm256_set1_epi32(j0 as i32), iota);
        let t1 = _mm256_add_epi32(vt0, j);
        let k1 = _mm256_add_epi32(_mm256_add_epi32(j, j), vpp);
        let same_parity = _mm256_cmpeq_epi32(_mm256_and_si256(t1, one), vpp);
        let take_i = _mm256_xor_si256(same_parity, all_ones);
        let take_f = _mm256_castsi256_ps(take_i);
        let src = _mm256_sub_epi32(j, _mm256_and_si256(take_i, vsub_take));
        let idx = _mm256_add_epi32(_mm256_mullo_epi32(t1, vw), src);
        let no_leaf = _mm256_and_si256(_mm256_cmpeq_epi32(k1, zeros), take_i);
        let g_mask = _mm256_castsi256_ps(_mm256_andnot_si256(no_leaf, all_ones));
        let take_leaf = _mm256_and_ps(take_f, g_mask);
        // SAFETY: `g_mask` masks out `no_leaf` lanes; remaining lanes read initialized `cost`
        // entries and `take_leaf` lanes read `dp0[k1]` with `k1 <= 2 * jhi2 + pp` (caller).
        unsafe {
            let g = _mm256_mask_i32gather_ps::<4>(vinf, base.cast(), idx, g_mask);
            let d = _mm256_mask_i32gather_ps::<4>(
                _mm256_setzero_ps(),
                dp0.as_ptr().cast(),
                k1,
                take_leaf,
            );
            let with_leaf = _mm256_add_ps(_mm256_add_ps(g, _mm256_mul_ps(va0, d)), vtc);
            let val = _mm256_blendv_ps(g, with_leaf, take_leaf);
            _mm256_storeu_ps(base.add(nrow_off + j0), val);
        }
        j0 += 8;
    }

    while j0 <= jhi2 {
        let t1 = t0 + j0;
        let k1 = 2 * j0 + pp;
        // SAFETY: `j0 <= jhi2`, so `nrow_off + j0 < cost.len()` and source indices are valid.
        unsafe {
            let val = if (t1 & 1) == pp {
                *base.add(t1 * w + j0)
            } else if k1 == 0 {
                f32::INFINITY
            } else {
                let src_j = j0 + pp - 1;
                (*base.add(t1 * w + src_j) + a0 * dp0[k1]) + tcz
            };
            *base.add(nrow_off + j0) = val;
        }
        j0 += 1;
    }
}

/// Doubling transition over rows with t/2+1 columns. Row t starts at
/// floor((t+1)/2)*floor((t+2)/2); arithmetic/rounding match the rectangular kernel.
///
/// # Safety
/// Target features are available. Every unmasked scalar-equivalent source is initialized;
/// `nrow_off+jhi2` is in cost and `2*jhi2+pp` is in dp0. Rows follow the triangular layout.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn dp_double_row_triangular_avx2(
    cost: &mut [core::mem::MaybeUninit<f32>],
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
    // Splitting parity removes all per-lane gather masks and index vectors. The
    // highest chain runs first: only its top cell can read this destination row.
    for half in 0..2 {
        if jhi2 < jlo + half {
            continue;
        }
        let mut j = jhi2 - half;
        let t1 = t0 + j;
        let take = (t1 & 1) != pp;
        let patch_zero = take && pp == 0 && j & 1 == 0 && jlo == 0;
        let floor = if patch_zero { 2 } else { jlo };
        if patch_zero {
            // SAFETY: nrow_off is in the destination row. k=0 has no leaf predecessor.
            unsafe { *base.add(nrow_off) = f32::INFINITY };
        }
        if j < floor {
            continue;
        }
        let src_j = if take { j + pp - 1 } else { j };
        let mut src = t1.div_ceil(2) * (t1 / 2 + 1) + src_j;
        let mut stride = t1 + 2;
        if take {
            loop {
                // SAFETY: These are the scalar transition's initialized source and
                // in-bounds destination/dp0 entries. Sums preserve scalar rounding.
                unsafe {
                    *base.add(nrow_off + j) = (*base.add(src) + a0 * dp0[2 * j + pp]) + tcz;
                }
                if j < floor + 2 {
                    break;
                }
                j -= 2;
                src -= stride;
                stride -= 2;
            }
        } else {
            loop {
                // SAFETY: The same initialized-state invariant applies to this chain.
                unsafe { *base.add(nrow_off + j) = *base.add(src) };
                if j < floor + 2 {
                    break;
                }
                j -= 2;
                src -= stride;
                stride -= 2;
            }
        }
    }
}
