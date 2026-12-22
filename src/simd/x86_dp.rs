// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Register-resident slot-DP sweeps. Arithmetic and traceback order match the scalar sweep.
use core::arch::x86_64::__m256;
use core::arch::x86_64::__m512;
use core::arch::x86_64::_CMP_GT_OQ;
use core::arch::x86_64::_CMP_LT_OQ;
use core::arch::x86_64::_mm_packus_epi32;
use core::arch::x86_64::_mm_storeu_si128;
use core::arch::x86_64::_mm256_add_epi32;
use core::arch::x86_64::_mm256_add_ps;
use core::arch::x86_64::_mm256_and_ps;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_blendv_epi8;
use core::arch::x86_64::_mm256_blendv_ps;
use core::arch::x86_64::_mm256_castps_si256;
use core::arch::x86_64::_mm256_castsi256_ps;
use core::arch::x86_64::_mm256_castsi256_si128;
use core::arch::x86_64::_mm256_cmp_ps;
use core::arch::x86_64::_mm256_cmpgt_epi32;
use core::arch::x86_64::_mm256_extracti128_si256;
use core::arch::x86_64::_mm256_loadu_ps;
use core::arch::x86_64::_mm256_mask_storeu_epi16;
use core::arch::x86_64::_mm256_maskload_ps;
use core::arch::x86_64::_mm256_maskstore_ps;
use core::arch::x86_64::_mm256_min_ps;
use core::arch::x86_64::_mm256_movemask_ps;
use core::arch::x86_64::_mm256_mul_ps;
use core::arch::x86_64::_mm256_or_si256;
use core::arch::x86_64::_mm256_permutevar8x32_epi32;
use core::arch::x86_64::_mm256_permutevar8x32_ps;
use core::arch::x86_64::_mm256_set1_epi32;
use core::arch::x86_64::_mm256_set1_ps;
use core::arch::x86_64::_mm256_setr_epi32;
use core::arch::x86_64::_mm256_setzero_ps;
use core::arch::x86_64::_mm256_setzero_si256;
use core::arch::x86_64::_mm256_storeu_ps;
use core::arch::x86_64::_mm256_sub_epi32;
use core::arch::x86_64::_mm512_add_ps;
use core::arch::x86_64::_mm512_cmp_ps_mask;
use core::arch::x86_64::_mm512_cvtepi32_epi16;
use core::arch::x86_64::_mm512_mask_mov_epi32;
use core::arch::x86_64::_mm512_mask_mov_ps;
use core::arch::x86_64::_mm512_mask_storeu_ps;
use core::arch::x86_64::_mm512_maskz_loadu_ps;
use core::arch::x86_64::_mm512_mul_ps;
use core::arch::x86_64::_mm512_or_si512;
use core::arch::x86_64::_mm512_permutex2var_epi32;
use core::arch::x86_64::_mm512_permutex2var_ps;
use core::arch::x86_64::_mm512_permutexvar_epi32;
use core::arch::x86_64::_mm512_permutexvar_ps;
use core::arch::x86_64::_mm512_set1_epi32;
use core::arch::x86_64::_mm512_set1_ps;
use core::arch::x86_64::_mm512_setr_epi32;
use core::arch::x86_64::_mm512_setzero_ps;
use core::arch::x86_64::_mm512_setzero_si512;
use core::arch::x86_64::_mm512_sub_epi32;
use core::mem::MaybeUninit;

#[target_feature(enable = "avx2")]
#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn sweep_avx2(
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
    debug_assert!(a_coeff.len() > bmax);
    let rp = row.as_mut_ptr();
    let pp = prow.as_mut_ptr().cast::<u16>();
    let iota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let vtc = _mm256_set1_ps(tc1);
    let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
    // SAFETY: The caller bounds initialized lanes and DP rows; masked accesses touch
    // only those lanes. Each register update uses the pre-pass source values.
    unsafe {
        if jcap < 8 {
            let live = _mm256_cmpgt_epi32(_mm256_set1_epi32((jcap + 1) as i32), iota);
            let mut values = _mm256_maskload_ps(rp, live);
            let mut paths = _mm256_setzero_si256();
            for &b in border {
                if b > bmax {
                    continue;
                }
                let step = 1usize << (b - 1);
                if step > jcap {
                    continue;
                }
                let sources = _mm256_cmpgt_epi32(_mm256_set1_epi32((jcap + 1 - step) as i32), iota);
                let dests = _mm256_and_si256(
                    live,
                    _mm256_cmpgt_epi32(iota, _mm256_set1_epi32(step as i32 - 1)),
                );
                let indices = _mm256_sub_epi32(iota, _mm256_set1_epi32(step as i32));
                let dp = _mm256_maskload_ps(dpt_parity.as_ptr().add(b * dpt_stride), sources);
                let cand = _mm256_add_ps(
                    _mm256_add_ps(values, _mm256_mul_ps(_mm256_set1_ps(a_coeff[b]), dp)),
                    vtc,
                );
                let src = _mm256_permutevar8x32_ps(values, indices);
                let cand = _mm256_permutevar8x32_ps(cand, indices);
                let take = _mm256_and_ps(
                    _mm256_and_ps(
                        _mm256_cmp_ps::<_CMP_LT_OQ>(cand, values),
                        _mm256_cmp_ps::<_CMP_GT_OQ>(src, neg_inf),
                    ),
                    _mm256_castsi256_ps(dests),
                );
                let psrc = _mm256_permutevar8x32_epi32(paths, indices);
                paths = _mm256_blendv_epi8(
                    paths,
                    _mm256_or_si256(psrc, _mm256_set1_epi32(1 << b)),
                    _mm256_castps_si256(take),
                );
                values = _mm256_blendv_ps(values, cand, take);
            }
            _mm256_maskstore_ps(rp, live, values);
            let words = _mm_packus_epi32(
                _mm256_castsi256_si128(paths),
                _mm256_extracti128_si256::<1>(paths),
            );
            let mut packed = [0u16; 8];
            _mm_storeu_si128(packed.as_mut_ptr().cast(), words);
            core::ptr::copy_nonoverlapping(packed.as_ptr(), pp, jcap + 1);
            return;
        }

        if jcap < 16 {
            dp_sweep_registers_avx2::<2>(
                row, prow, jcap, border, bmax, a_coeff, tc1, dpt_parity, dpt_stride,
            );
        } else {
            dp_sweep_registers_avx2::<4>(
                row, prow, jcap, border, bmax, a_coeff, tc1, dpt_parity, dpt_stride,
            );
        }
    }
}

/// Keeps the descending 0/1 row sweep in registers across chunk powers.
///
/// # Safety
/// AVX2, N is 2 or 4, `8 <= jcap < 8 * N`, `stride > jcap`; initialized slice bounds
/// are those of `sweep_avx2`. High groups update before low groups.
#[inline]
#[target_feature(enable = "avx2")]
#[expect(clippy::too_many_arguments)]
unsafe fn dp_sweep_registers_avx2<const N: usize>(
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
    let rp = row.as_mut_ptr();
    let pp = prow.as_mut_ptr().cast::<u16>();
    let iota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let vtc = _mm256_set1_ps(tc1);
    let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
    // SAFETY: Masked accesses cover only live row/path/DP lanes. Literal group indices
    // keep the state in registers; high-to-low updates preserve the descending 0/1 sweep.
    unsafe {
        let mut values: [__m256; N] = core::array::from_fn(|g| {
            let begin = 8 * g;
            if begin > jcap {
                _mm256_setzero_ps()
            } else {
                let live = _mm256_cmpgt_epi32(_mm256_set1_epi32((jcap + 1 - begin) as i32), iota);
                _mm256_maskload_ps(rp.add(begin), live)
            }
        });
        let mut paths = [_mm256_setzero_si256(); N];
        for &b in border {
            if b > bmax {
                continue;
            }
            let step = 1usize << (b - 1);
            if step > jcap {
                continue;
            }
            let ix = _mm256_sub_epi32(iota, _mm256_set1_epi32(step as i32));
            let from_prev = _mm256_cmpgt_epi32(_mm256_set1_epi32(step as i32), iota);
            macro_rules! group {
                ($g:literal,$prev:literal,$p2:literal) => {
                    if N > $g && 8 * $g <= jcap && 8 * $g + 7 >= step {
                        let live =
                            _mm256_cmpgt_epi32(_mm256_set1_epi32((jcap + 1 - 8 * $g) as i32), iota);
                        let mask = _mm256_and_si256(
                            live,
                            _mm256_cmpgt_epi32(
                                _mm256_add_epi32(iota, _mm256_set1_epi32(8 * $g)),
                                _mm256_set1_epi32(step as i32 - 1),
                            ),
                        );
                        let (src, psrc) = if step == 8 {
                            (values[$prev], paths[$prev])
                        } else if step == 16 {
                            (values[$p2], paths[$p2])
                        } else {
                            (
                                _mm256_blendv_ps(
                                    _mm256_permutevar8x32_ps(values[$g], ix),
                                    _mm256_permutevar8x32_ps(values[$prev], ix),
                                    _mm256_castsi256_ps(from_prev),
                                ),
                                _mm256_blendv_epi8(
                                    _mm256_permutevar8x32_epi32(paths[$g], ix),
                                    _mm256_permutevar8x32_epi32(paths[$prev], ix),
                                    from_prev,
                                ),
                            )
                        };
                        // `stride > jcap >= step` bounds the shifted base inside the DP
                        // plane; the mask selects only this b-row's live source columns.
                        let dp = _mm256_maskload_ps(
                            dpt_parity.as_ptr().add(b * dpt_stride + 8 * $g - step),
                            mask,
                        );
                        let cand = _mm256_add_ps(
                            _mm256_add_ps(src, _mm256_mul_ps(_mm256_set1_ps(a_coeff[b]), dp)),
                            vtc,
                        );
                        let take = _mm256_and_ps(
                            _mm256_castsi256_ps(mask),
                            _mm256_and_ps(
                                _mm256_cmp_ps::<_CMP_LT_OQ>(cand, values[$g]),
                                _mm256_cmp_ps::<_CMP_GT_OQ>(src, neg_inf),
                            ),
                        );
                        paths[$g] = _mm256_blendv_epi8(
                            paths[$g],
                            _mm256_or_si256(psrc, _mm256_set1_epi32(1 << b)),
                            _mm256_castps_si256(take),
                        );
                        values[$g] = _mm256_blendv_ps(values[$g], cand, take);
                    }
                };
            }
            group!(3, 2, 1);
            group!(2, 1, 0);
            group!(1, 0, 0);
            group!(0, 0, 0);
        }
        for g in 0..N {
            if 8 * g > jcap {
                break;
            }
            let live = _mm256_cmpgt_epi32(_mm256_set1_epi32((jcap + 1 - 8 * g) as i32), iota);
            _mm256_maskstore_ps(rp.add(8 * g), live, values[g]);
            let words = _mm_packus_epi32(
                _mm256_castsi256_si128(paths[g]),
                _mm256_extracti128_si256::<1>(paths[g]),
            );
            let mut packed = [0u16; 8];
            _mm_storeu_si128(packed.as_mut_ptr().cast(), words);
            let count = (jcap + 1 - 8 * g).min(8);
            core::ptr::copy_nonoverlapping(packed.as_ptr(), pp.add(8 * g), count);
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn sweep_avx512(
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
    debug_assert!(a_coeff.len() > bmax);
    let rp = row.as_mut_ptr();
    let pp = prow.as_mut_ptr().cast::<u16>();
    let vtc = _mm512_set1_ps(tc1);
    let vneg_inf = _mm512_set1_ps(f32::NEG_INFINITY);
    if jcap < 16 {
        let live = ((1u32 << (jcap + 1)) - 1) as u16;
        let iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        // A whole descending 0/1 sweep fits in one register. Every candidate uses the row
        // before this chunk power's pass, so a lane permutation replaces all shifted loads
        // and masked stores without reading a value updated by the same pass.
        unsafe {
            let mut values = _mm512_maskz_loadu_ps(live, rp);
            let mut paths = _mm512_setzero_si512();
            for &b in border {
                if b > bmax {
                    continue;
                }
                let step = 1usize << (b - 1);
                if step > jcap {
                    continue;
                }
                let src_mask = ((1u32 << (jcap + 1 - step)) - 1) as u16;
                let dst_mask = src_mask << step;
                let indices = _mm512_sub_epi32(iota, _mm512_set1_epi32(step as i32));
                let dp = _mm512_maskz_loadu_ps(src_mask, dpt_parity.as_ptr().add(b * dpt_stride));
                let cand = _mm512_add_ps(
                    _mm512_add_ps(values, _mm512_mul_ps(_mm512_set1_ps(a_coeff[b]), dp)),
                    vtc,
                );
                let src = _mm512_permutexvar_ps(indices, values);
                let cand = _mm512_permutexvar_ps(indices, cand);
                let take = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(cand, values)
                    & _mm512_cmp_ps_mask::<_CMP_GT_OQ>(src, vneg_inf)
                    & dst_mask;
                let psrc = _mm512_permutexvar_epi32(indices, paths);
                paths = _mm512_mask_mov_epi32(
                    paths,
                    take,
                    _mm512_or_si512(psrc, _mm512_set1_epi32(1 << b)),
                );
                values = _mm512_mask_mov_ps(values, take, cand);
            }
            _mm512_mask_storeu_ps(rp, live, values);
            _mm256_mask_storeu_epi16(pp.cast(), live, _mm512_cvtepi32_epi16(paths));
        }
        return;
    }

    // SAFETY: Caller guarantees complete initialized row/DP bounds and stride > jcap.
    unsafe {
        if jcap < 32 {
            dp_sweep_registers_avx512::<2>(
                row, prow, jcap, border, bmax, a_coeff, tc1, dpt_parity, dpt_stride,
            );
        } else if jcap < 64 {
            dp_sweep_registers_avx512::<4>(
                row, prow, jcap, border, bmax, a_coeff, tc1, dpt_parity, dpt_stride,
            );
        } else {
            dp_sweep_registers_avx512::<8>(
                row, prow, jcap, border, bmax, a_coeff, tc1, dpt_parity, dpt_stride,
            );
        }
    }
}

/// AVX-512 register sweep; literal group indices keep row/path state in registers.
///
/// # Safety
/// AVX-512 F/BW/VL, N is 2/4/8, `16 <= jcap < 16 * N`, `stride > jcap`;
/// initialized slice bounds are those of `sweep_avx512`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[expect(clippy::too_many_arguments)]
unsafe fn dp_sweep_registers_avx512<const N: usize>(
    row: &mut [f32],
    prow: &mut [MaybeUninit<u16>],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    a_coeff: &[f32],
    tc1: f32,
    dpt: &[f32],
    stride: usize,
) {
    let mut values: [__m512; N] = core::array::from_fn(|g| {
        let begin = 16 * g;
        if begin > jcap {
            _mm512_setzero_ps()
        } else {
            let live = ((1u32 << ((jcap + 1 - begin).min(16))) - 1) as u16;
            // SAFETY: `begin <= jcap` and `live` selects only the initialized row prefix.
            unsafe { _mm512_maskz_loadu_ps(live, row.as_ptr().add(begin)) }
        }
    });
    let mut paths = [_mm512_setzero_si512(); N];
    let iota = _mm512_setr_epi32(
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    );
    let vtc = _mm512_set1_ps(tc1);
    let neg_inf = _mm512_set1_ps(f32::NEG_INFINITY);
    for &b in border {
        if b > bmax {
            continue;
        }
        let step = 1usize << (b - 1);
        if step > jcap {
            continue;
        }
        let ix = _mm512_sub_epi32(iota, _mm512_set1_epi32(step as i32));
        let va = _mm512_set1_ps(a_coeff[b]);
        let vbit = _mm512_set1_epi32(1 << b);
        // Literal group indices let LLVM keep each vector in a register. Runtime array indexing
        // here would force the state back onto the stack. Higher groups update before lower ones.
        macro_rules! group {
            ($g:literal, $prev:literal, $p2:literal, $p4:literal) => {
                if N > $g && 16 * $g <= jcap && 16 * $g + 15 >= step {
                    let begin = 16 * $g;
                    let live = ((1u32 << ((jcap + 1 - begin).min(16))) - 1) as u16;
                    let mask = live
                        & if step > begin {
                            u16::MAX << (step - begin)
                        } else {
                            u16::MAX
                        };
                    let (src, psrc) = if step < 16 {
                        (
                            _mm512_permutex2var_ps(values[$prev], ix, values[$g]),
                            _mm512_permutex2var_epi32(paths[$prev], ix, paths[$g]),
                        )
                    } else if step == 16 {
                        (values[$prev], paths[$prev])
                    } else if step == 32 {
                        (values[$p2], paths[$p2])
                    } else {
                        (values[$p4], paths[$p4])
                    };
                    // SAFETY: `stride > jcap >= step` bounds the shifted base within `dpt`; active lanes
                    // map to this b-row's initialized source columns, and `mask` excludes all other lanes.
                    let dp =
                        unsafe { _mm512_maskz_loadu_ps(mask, dpt.as_ptr().add(b * stride + begin - step)) };
                    let cand = _mm512_add_ps(_mm512_add_ps(src, _mm512_mul_ps(va, dp)), vtc);
                    let take = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(cand, values[$g])
                        & _mm512_cmp_ps_mask::<_CMP_GT_OQ>(src, neg_inf)
                        & mask;
                    paths[$g] = _mm512_mask_mov_epi32(paths[$g], take, _mm512_or_si512(psrc, vbit));
                    values[$g] = _mm512_mask_mov_ps(values[$g], take, cand);
                }
            };
        }
        group!(7, 6, 5, 3);
        group!(6, 5, 4, 2);
        group!(5, 4, 3, 1);
        group!(4, 3, 2, 0);
        group!(3, 2, 1, 0);
        group!(2, 1, 0, 0);
        group!(1, 0, 0, 0);
        group!(0, 0, 0, 0);
    }
    for g in 0..N {
        let begin = 16 * g;
        if begin > jcap {
            break;
        }
        let live = ((1u32 << ((jcap + 1 - begin).min(16))) - 1) as u16;
        // SAFETY: `begin <= jcap`, and the masks write exactly the live row/path prefix.
        unsafe {
            _mm512_mask_storeu_ps(row.as_mut_ptr().add(begin), live, values[g]);
            _mm256_mask_storeu_epi16(
                prow.as_mut_ptr().add(begin).cast(),
                live,
                _mm512_cvtepi32_epi16(paths[g]),
            );
        }
    }
}

/// Fixed model inputs of the packed DP sweep. `arch::PackedDpSweep` holds one only at AVX2.
#[derive(Clone, Copy)]
pub(super) struct PackedDpModel<'a> {
    pub(super) border: &'a [usize],
    pub(super) bmax: usize,
    pub(super) a_row: &'a [f32; 9],
    pub(super) tc1: f32,
    pub(super) dpt: [&'a [f32]; 2],
    pub(super) stride: usize,
}

/// Store one decision bit per item/state instead of propagating a full traceback
/// word at every improvement. Padding each plane at its low end makes every
/// descending eight-lane decision mask a single byte store.
///
/// # Safety
/// AVX2, nonnegative model inputs, initialized row/DP bounds (`row` holds at least
/// `jcap + 1` elements and `dpt[parity]` holds at least `(bmax + 1) * stride` floats
/// with `stride > jcap`), and `marks` holds eight planes of `(jcap + 1).div_ceil(8)` bytes.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn sweep_packed_avx2(
    model: &PackedDpModel<'_>,
    parity: usize,
    row: *mut f32,
    marks: *mut u8,
    jcap: usize,
) {
    let PackedDpModel {
        border,
        bmax,
        a_row,
        tc1,
        dpt,
        stride,
    } = *model;
    let dpt = dpt[parity];
    let width = (jcap + 1).div_ceil(8);
    let pad = width * 8 - (jcap + 1);
    // SAFETY: The safe context entry point checked all eight writable planes.
    unsafe { core::ptr::write_bytes(marks, 0, 8 * width) };
    let rp = row;
    let vtc = _mm256_set1_ps(tc1);
    // SAFETY: Each pass reads initialized source columns and writes higher
    // destination columns <= jcap. Every decision byte belongs to this item.
    unsafe {
        for &b in border {
            if b > bmax {
                continue;
            }
            let step = 1usize << (b - 1);
            if step > jcap {
                continue;
            }
            let coef = a_row[b];
            let va = _mm256_set1_ps(coef);
            let dp = dpt.as_ptr().add(b * stride);
            let bits = marks.add((b - 1) * width);
            let mut end = jcap - step + 1;
            while end >= 8 {
                let start = end - 8;
                let src = _mm256_loadu_ps(rp.add(start));
                let freq = _mm256_loadu_ps(dp.add(start));
                let dst = _mm256_loadu_ps(rp.add(start + step));
                let cand = _mm256_add_ps(_mm256_add_ps(src, _mm256_mul_ps(va, freq)), vtc);
                let take = _mm256_cmp_ps::<_CMP_LT_OQ>(cand, dst);
                // MINPS keeps its second operand on ties or an unordered
                // comparison, exactly matching the strict scalar improvement.
                _mm256_storeu_ps(rp.add(start + step), _mm256_min_ps(cand, dst));
                debug_assert_eq!((pad + start + step) & 7, 0);
                *bits.add((pad + start + step) / 8) = _mm256_movemask_ps(take) as u8;
                end = start;
            }
            if end != 0 {
                // The remaining destinations end immediately below the next
                // aligned vector group, so all of them fit a single decision byte.
                let at = (pad + step) / 8;
                let mut tail = 0u8;
                while end > 0 {
                    end -= 1;
                    let cand = (*rp.add(end) + coef * *dp.add(end)) + tc1;
                    if cand < *rp.add(end + step) {
                        *rp.add(end + step) = cand;
                        tail |= 1 << ((pad + end + step) & 7);
                    }
                }
                *bits.add(at) = tail;
            }
        }
    }
}
