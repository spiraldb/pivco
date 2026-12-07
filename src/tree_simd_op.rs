// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Exact height-limited alphabetic DP: batch independent cells of one anti-diagonal.
//! Every lane tests its first two feasible splits, then advances masked candidate lanes.
//! AVX2 drains the final active lane with scalar loads; AVX-512 keeps the masked loop.
//! The scalar tail and unsigned comparisons preserve the scalar solver's smallest-split ties.

use core::arch::x86_64::{
    _mm_loadl_epi64, _mm_loadu_si128, _mm256_add_epi32, _mm256_and_si256, _mm256_blendv_epi8,
    _mm256_castsi256_ps, _mm256_cmpgt_epi32, _mm256_cvtepu8_epi32, _mm256_i32gather_epi32,
    _mm256_loadu_si256, _mm256_mask_i32gather_epi32, _mm256_max_epi32, _mm256_min_epi32,
    _mm256_min_epu32, _mm256_movemask_ps, _mm256_set1_epi32, _mm256_setzero_si256,
    _mm256_storeu_si256, _mm256_sub_epi32, _mm256_xor_si256, _mm512_add_epi32,
    _mm512_cmp_epu32_mask, _mm512_cmpgt_epi32_mask, _mm512_cvtepu8_epi32, _mm512_i32gather_epi32,
    _mm512_i32scatter_epi32, _mm512_loadu_si512, _mm512_mask_blend_epi32,
    _mm512_mask_i32gather_epi32, _mm512_maskz_mov_epi32, _mm512_max_epi32, _mm512_min_epi32,
    _mm512_min_epu32, _mm512_mullo_epi32, _mm512_set1_epi32, _mm512_setzero_si512,
    _mm512_srli_epi32, _mm512_storeu_si512, _mm512_sub_epi32,
};
use core::mem::MaybeUninit;

/// Fills one height using the preceding height's row-major costs.
///
/// # Safety
/// The required ISA is available; `3 <= n <= 256`, `prefix` has `n+1` entries, and all
/// triangular buffers have `n*(n+1)/2` cells with the given row bases. `child` is the
/// preceding height's power-of-two capacity, and `max_len == min(2*child,n)`.
/// Previous costs for lengths `<= child` and current costs for lengths 1/2 are initialized.
/// Every feasible cost plus its interval weight fits u32. Costs and optima do not alias.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn run_avx2(
    prefix: &[u32],
    n: usize,
    rows: &[usize; 256],
    prev: &[MaybeUninit<u32>],
    curr: &mut [MaybeUninit<u32>],
    opt: &mut [MaybeUninit<u8>],
    child: usize,
    max_len: usize,
) {
    const LANES: usize = 8;
    let mut rows32 = [0i32; 256];
    for i in 0..n {
        rows32[i] = rows[i] as i32;
    }
    let mut diag = [0u8; 256];
    for i in 0..n - 1 {
        opt[rows[i] + i + 1].write(i as u8);
        diag[i] = i as u8;
    }
    let ordinal: [i32; LANES] = core::array::from_fn(|i| i as i32);
    // SAFETY: Full chunks have i+LANES<=n-d, so all diagonal and prefix loads stay
    // in bounds. Clamped lo/hi satisfy i<=split<j and both child lengths<=child;
    // their row-major costs are initialized in prev. Distinct (i,j) cells have distinct
    // output indices. Subsequent masked gathers read only cursor<=hi lanes; inactive
    // indices can leave the band without accessing memory. Right row bases advance by
    // n-cursor-2, the difference between adjacent packed triangular rows. Draining a
    // single lane begins at its first untested cursor and preserves strict unsigned ties.
    unsafe {
        let one = _mm256_set1_epi32(1);
        let vn = _mm256_set1_epi32(n as i32);
        let vchild = _mm256_set1_epi32(child as i32);
        let sign = _mm256_set1_epi32(i32::MIN);
        let ordinal = _mm256_loadu_si256(ordinal.as_ptr().cast());
        for d in 2..max_len {
            let mut i = 0usize;
            while i + LANES <= n - d {
                let vi = _mm256_add_epi32(ordinal, _mm256_set1_epi32(i as i32));
                let vj = _mm256_add_epi32(vi, _mm256_set1_epi32(d as i32));
                let rb = _mm256_loadu_si256(rows32.as_ptr().add(i).cast());
                let oldlo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(diag.as_ptr().add(i).cast()));
                let oldhi = _mm256_cvtepu8_epi32(_mm_loadl_epi64(diag.as_ptr().add(i + 1).cast()));
                let lo =
                    _mm256_max_epi32(oldlo, _mm256_max_epi32(vi, _mm256_sub_epi32(vj, vchild)));
                let hi = _mm256_max_epi32(
                    lo,
                    _mm256_min_epi32(
                        oldhi,
                        _mm256_min_epi32(
                            _mm256_sub_epi32(vj, one),
                            _mm256_sub_epi32(_mm256_add_epi32(vi, vchild), one),
                        ),
                    ),
                );
                let s1 = _mm256_min_epi32(_mm256_add_epi32(lo, one), hi);
                let lr0 =
                    _mm256_i32gather_epi32::<4>(prev.as_ptr().cast(), _mm256_add_epi32(rb, lo));
                let r_lo =
                    _mm256_i32gather_epi32::<4>(rows32.as_ptr().cast(), _mm256_add_epi32(lo, one));
                let rr0 =
                    _mm256_i32gather_epi32::<4>(prev.as_ptr().cast(), _mm256_add_epi32(r_lo, vj));
                let c0 = _mm256_add_epi32(lr0, rr0);
                let lr1 =
                    _mm256_i32gather_epi32::<4>(prev.as_ptr().cast(), _mm256_add_epi32(rb, s1));
                let step = _mm256_and_si256(
                    _mm256_cmpgt_epi32(hi, lo),
                    _mm256_sub_epi32(vn, _mm256_add_epi32(lo, _mm256_set1_epi32(2))),
                );
                let rr1 = _mm256_i32gather_epi32::<4>(
                    prev.as_ptr().cast(),
                    _mm256_add_epi32(_mm256_add_epi32(r_lo, vj), step),
                );
                let c1 = _mm256_add_epi32(lr1, rr1);
                let better =
                    _mm256_cmpgt_epi32(_mm256_xor_si256(c0, sign), _mm256_xor_si256(c1, sign));
                let mut best = _mm256_min_epu32(c0, c1);
                let mut split = _mm256_blendv_epi8(lo, s1, better);
                let end = hi;
                let mut cursor = _mm256_add_epi32(lo, _mm256_set1_epi32(2));
                let delta = _mm256_sub_epi32(vn, _mm256_add_epi32(lo, _mm256_set1_epi32(2)));
                let mut right_idx = _mm256_sub_epi32(
                    _mm256_add_epi32(_mm256_add_epi32(r_lo, vj), _mm256_add_epi32(delta, delta)),
                    one,
                );
                let mut active = _mm256_cmpgt_epi32(end, _mm256_sub_epi32(cursor, one));
                let mut active_bits = _mm256_movemask_ps(_mm256_castsi256_ps(active)) as u32;
                while active_bits != 0 && (active_bits & (active_bits - 1)) != 0 {
                    let l = _mm256_mask_i32gather_epi32::<4>(
                        _mm256_setzero_si256(),
                        prev.as_ptr().cast(),
                        _mm256_add_epi32(rb, cursor),
                        active,
                    );
                    let r = _mm256_mask_i32gather_epi32::<4>(
                        _mm256_setzero_si256(),
                        prev.as_ptr().cast(),
                        right_idx,
                        active,
                    );
                    let cost = _mm256_add_epi32(l, r);
                    let update = _mm256_and_si256(
                        active,
                        _mm256_cmpgt_epi32(
                            _mm256_xor_si256(best, sign),
                            _mm256_xor_si256(cost, sign),
                        ),
                    );
                    best = _mm256_blendv_epi8(best, cost, update);
                    split = _mm256_blendv_epi8(split, cursor, update);
                    right_idx = _mm256_add_epi32(
                        right_idx,
                        _mm256_sub_epi32(vn, _mm256_add_epi32(cursor, _mm256_set1_epi32(2))),
                    );
                    cursor = _mm256_add_epi32(cursor, one);
                    active = _mm256_cmpgt_epi32(end, _mm256_sub_epi32(cursor, one));
                    active_bits = _mm256_movemask_ps(_mm256_castsi256_ps(active)) as u32;
                }
                let mut cost = [0u32; LANES];
                _mm256_storeu_si256(cost.as_mut_ptr().cast(), best);
                let mut splits = [0i32; LANES];
                _mm256_storeu_si256(splits.as_mut_ptr().cast(), split);
                let mut wide = active_bits;
                if wide != 0 {
                    let mut lows = [0i32; LANES];
                    _mm256_storeu_si256(lows.as_mut_ptr().cast(), cursor);
                    let mut highs = [0i32; LANES];
                    _mm256_storeu_si256(highs.as_mut_ptr().cast(), hi);
                    while wide != 0 {
                        let lane = wide.trailing_zeros() as usize;
                        wide &= wide - 1;
                        let start = i + lane;
                        let j = start + d;
                        for k in (lows[lane] as usize)..=highs[lane] as usize {
                            let c = prev.get_unchecked(rows[start] + k).assume_init()
                                + prev.get_unchecked(rows[k + 1] + j).assume_init();
                            if c < cost[lane] {
                                cost[lane] = c;
                                splits[lane] = k as i32;
                            }
                        }
                    }
                }
                let span = _mm256_sub_epi32(
                    _mm256_loadu_si256(prefix.as_ptr().add(i + d + 1).cast()),
                    _mm256_loadu_si256(prefix.as_ptr().add(i).cast()),
                );
                let where_out = _mm256_add_epi32(rb, vj);
                let totals = _mm256_add_epi32(_mm256_loadu_si256(cost.as_ptr().cast()), span);
                let mut totals_arr = [0u32; LANES];
                _mm256_storeu_si256(totals_arr.as_mut_ptr().cast(), totals);
                let mut positions = [0i32; LANES];
                _mm256_storeu_si256(positions.as_mut_ptr().cast(), where_out);
                for lane in 0..LANES {
                    curr.get_unchecked_mut(positions[lane] as usize)
                        .write(totals_arr[lane]);
                }
                for lane in 0..LANES {
                    let at = i + lane;
                    let k = splits[lane] as u8;
                    opt.get_unchecked_mut(rows[at] + at + d).write(k);
                    *diag.get_unchecked_mut(at) = k;
                }
                i += LANES;
            }
            while i < n - d {
                let j = i + d;
                let lo = usize::from(diag[i]).max(i.max(j.saturating_sub(child)));
                let hi = usize::from(diag[i + 1])
                    .min((j - 1).min(i + child - 1))
                    .max(lo);
                let (best, k) = super::min_split_rows(&prev[rows[i]..], prev, rows, j, lo, hi);
                curr[rows[i] + j].write(prefix[j + 1] - prefix[i] + best);
                opt[rows[i] + j].write(k as u8);
                diag[i] = k as u8;
                i += 1;
            }
        }
    }
}

/// Fills one height using the preceding height's row-major costs.
///
/// # Safety
/// The required ISA is available; `3 <= n <= 256`, `prefix` has `n+1` entries, and all
/// triangular buffers have `n*(n+1)/2` cells with the given row bases. `child` is the
/// preceding height's power-of-two capacity, and `max_len == min(2*child,n)`.
/// Previous costs for lengths `<= child` and current costs for lengths 1/2 are initialized.
/// Every feasible cost plus its interval weight fits u32. Costs and optima do not alias.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub(super) unsafe fn run_avx512(
    prefix: &[u32],
    n: usize,
    rows: &[usize; 256],
    prev: &[MaybeUninit<u32>],
    curr: &mut [MaybeUninit<u32>],
    opt: &mut [MaybeUninit<u8>],
    child: usize,
    max_len: usize,
) {
    const LANES: usize = 16;
    let mut rows32 = [0i32; 256];
    for i in 0..n {
        rows32[i] = rows[i] as i32;
    }
    let mut diag = [0u8; 256];
    for i in 0..n - 1 {
        opt[rows[i] + i + 1].write(i as u8);
        diag[i] = i as u8;
    }
    let ordinal: [i32; LANES] = core::array::from_fn(|i| i as i32);
    // SAFETY: Full chunks stay inside the anti-diagonal. Clamped splits refer only
    // to initialized previous-height costs. For x=split+1, the packed row base is
    // x*n-x*(x+1)/2; x<=255, so every signed intermediate fits i32. Scatter indices
    // name distinct, allocated (i,j) u32 cells; byte optima are written separately.
    // The masked loop advances each lane's cursor monotonically through hi and accesses
    // only active lanes. Its right index advances by n-cursor-2; inactive lanes may have
    // out-of-band arithmetic indices but never perform a memory access.
    unsafe {
        let vn = _mm512_set1_epi32(n as i32);
        let one = _mm512_set1_epi32(1);
        let vchild = _mm512_set1_epi32(child as i32);

        let ordinal = _mm512_loadu_si512(ordinal.as_ptr().cast());
        for d in 2..max_len {
            let mut i = 0usize;
            while i + LANES <= n - d {
                let vi = _mm512_add_epi32(ordinal, _mm512_set1_epi32(i as i32));
                let vj = _mm512_add_epi32(vi, _mm512_set1_epi32(d as i32));
                let rb = _mm512_loadu_si512(rows32.as_ptr().add(i).cast());
                let oldlo = _mm512_cvtepu8_epi32(_mm_loadu_si128(diag.as_ptr().add(i).cast()));
                let oldhi = _mm512_cvtepu8_epi32(_mm_loadu_si128(diag.as_ptr().add(i + 1).cast()));
                let lo =
                    _mm512_max_epi32(oldlo, _mm512_max_epi32(vi, _mm512_sub_epi32(vj, vchild)));
                let hi = _mm512_max_epi32(
                    lo,
                    _mm512_min_epi32(
                        oldhi,
                        _mm512_min_epi32(
                            _mm512_sub_epi32(vj, one),
                            _mm512_sub_epi32(_mm512_add_epi32(vi, vchild), one),
                        ),
                    ),
                );
                let s1 = _mm512_min_epi32(_mm512_add_epi32(lo, one), hi);
                let x_lo = _mm512_add_epi32(lo, one);
                let r_lo = _mm512_sub_epi32(
                    _mm512_mullo_epi32(x_lo, vn),
                    _mm512_srli_epi32::<1>(_mm512_mullo_epi32(x_lo, _mm512_add_epi32(x_lo, one))),
                );
                let lr0 =
                    _mm512_i32gather_epi32::<4>(_mm512_add_epi32(rb, lo), prev.as_ptr().cast());
                let rr0 =
                    _mm512_i32gather_epi32::<4>(_mm512_add_epi32(r_lo, vj), prev.as_ptr().cast());
                let c0 = _mm512_add_epi32(lr0, rr0);
                let step = _mm512_maskz_mov_epi32(
                    _mm512_cmpgt_epi32_mask(hi, lo),
                    _mm512_sub_epi32(vn, _mm512_add_epi32(lo, _mm512_set1_epi32(2))),
                );
                let r_s1 = _mm512_add_epi32(r_lo, step);
                let lr1 =
                    _mm512_i32gather_epi32::<4>(_mm512_add_epi32(rb, s1), prev.as_ptr().cast());
                let rr1 =
                    _mm512_i32gather_epi32::<4>(_mm512_add_epi32(r_s1, vj), prev.as_ptr().cast());
                let c1 = _mm512_add_epi32(lr1, rr1);
                let better = _mm512_cmp_epu32_mask::<1>(c1, c0);
                let mut best = _mm512_min_epu32(c0, c1);
                let mut split = _mm512_mask_blend_epi32(better, lo, s1);
                let end = hi;
                let mut cursor = _mm512_add_epi32(lo, _mm512_set1_epi32(2));
                let delta = _mm512_sub_epi32(vn, _mm512_add_epi32(lo, _mm512_set1_epi32(2)));
                let mut right_idx = _mm512_sub_epi32(
                    _mm512_add_epi32(_mm512_add_epi32(r_lo, vj), _mm512_add_epi32(delta, delta)),
                    one,
                );
                let mut active = _mm512_cmpgt_epi32_mask(end, _mm512_sub_epi32(cursor, one));
                while active != 0 {
                    let l = _mm512_mask_i32gather_epi32::<4>(
                        _mm512_setzero_si512(),
                        active,
                        _mm512_add_epi32(rb, cursor),
                        prev.as_ptr().cast(),
                    );
                    let r = _mm512_mask_i32gather_epi32::<4>(
                        _mm512_setzero_si512(),
                        active,
                        right_idx,
                        prev.as_ptr().cast(),
                    );
                    let cost = _mm512_add_epi32(l, r);
                    let update = active & _mm512_cmp_epu32_mask::<1>(cost, best);
                    best = _mm512_mask_blend_epi32(update, best, cost);
                    split = _mm512_mask_blend_epi32(update, split, cursor);
                    right_idx = _mm512_add_epi32(
                        right_idx,
                        _mm512_sub_epi32(vn, _mm512_add_epi32(cursor, _mm512_set1_epi32(2))),
                    );
                    cursor = _mm512_add_epi32(cursor, one);
                    active = _mm512_cmpgt_epi32_mask(end, _mm512_sub_epi32(cursor, one));
                }
                let mut cost = [0u32; LANES];
                _mm512_storeu_si512(cost.as_mut_ptr().cast(), best);
                let mut splits = [0i32; LANES];
                _mm512_storeu_si512(splits.as_mut_ptr().cast(), split);
                let span = _mm512_sub_epi32(
                    _mm512_loadu_si512(prefix.as_ptr().add(i + d + 1).cast()),
                    _mm512_loadu_si512(prefix.as_ptr().add(i).cast()),
                );
                let where_out = _mm512_add_epi32(rb, vj);
                let totals = _mm512_add_epi32(_mm512_loadu_si512(cost.as_ptr().cast()), span);
                _mm512_i32scatter_epi32::<4>(curr.as_mut_ptr().cast(), where_out, totals);
                for lane in 0..LANES {
                    let at = i + lane;
                    let k = splits[lane] as u8;
                    opt.get_unchecked_mut(rows[at] + at + d).write(k);
                    *diag.get_unchecked_mut(at) = k;
                }
                i += LANES;
            }
            while i < n - d {
                let j = i + d;
                let lo = usize::from(diag[i]).max(i.max(j.saturating_sub(child)));
                let hi = usize::from(diag[i + 1])
                    .min((j - 1).min(i + child - 1))
                    .max(lo);
                let (best, k) = super::min_split_rows(&prev[rows[i]..], prev, rows, j, lo, hi);
                curr[rows[i] + j].write(prefix[j + 1] - prefix[i] + best);
                opt[rows[i] + j].write(k as u8);
                diag[i] = k as u8;
                i += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{run_avx2, run_avx512};
    use alloc::vec;
    use alloc::vec::Vec;
    use core::mem::MaybeUninit;

    type Kernel = unsafe fn(
        &[u32],
        usize,
        &[usize; 256],
        &[MaybeUninit<u32>],
        &mut [MaybeUninit<u32>],
        &mut [MaybeUninit<u8>],
        usize,
        usize,
    );

    #[test]
    fn height_bands_match_cubic_reference_and_preserve_guards() {
        const PAD: usize = 16;
        const POISON: u32 = 0xE5A4_C3B2;
        let f = crate::simd::x86::features();
        for (name, enabled, kernel) in [
            ("avx2", f.avx2, run_avx2 as Kernel),
            ("avx512", f.avx512_base, run_avx512 as Kernel),
        ] {
            if !enabled {
                continue;
            }
            for n in [
                31usize, 32, 33, 39, 40, 47, 48, 63, 64, 65, 127, 128, 129, 255, 256,
            ] {
                let mut rows = [0usize; 256];
                let mut cursor = 0;
                for (i, row) in rows[..n].iter_mut().enumerate() {
                    *row = cursor - i;
                    cursor += n - i;
                }
                for pattern in 0..3 {
                    let weights: Vec<u32> = (0..n)
                        .map(|i| match pattern {
                            0 => 1,
                            1 => 1 << i.min(12),
                            _ => {
                                if i == n / 2 {
                                    1_000_000
                                } else {
                                    1
                                }
                            }
                        })
                        .collect();
                    let sum: u64 = weights.iter().map(|&x| u64::from(x)).sum();
                    let scale = if pattern != 0 {
                        (u64::from(u32::MAX) / (sum * 11)) as u32
                    } else {
                        1
                    };
                    let mut prefix = vec![0u32; n + 1];
                    for i in 0..n {
                        prefix[i + 1] = prefix[i] + weights[i] * scale;
                    }
                    let tri = n * (n + 1) / 2;
                    let mut prev = vec![MaybeUninit::new(POISON); tri];
                    for i in 0..n {
                        prev[rows[i] + i].write(0);
                        if i + 1 < n {
                            prev[rows[i] + i + 1].write(prefix[i + 2] - prefix[i]);
                        }
                    }
                    for height in 2..=10 {
                        let child = 1usize << (height - 1);
                        let max_len = (2 * child).min(n);
                        let mut actual = vec![MaybeUninit::new(POISON); tri + 2 * PAD];
                        let mut opt = vec![MaybeUninit::new(0xE7u8); tri + 2 * PAD];
                        let mut expected = vec![POISON; tri + 2 * PAD];
                        let mut expected_opt = vec![0xE7u8; tri + 2 * PAD];
                        for i in 0..n {
                            actual[PAD + rows[i] + i].write(0);
                            expected[PAD + rows[i] + i] = 0;
                            if i + 1 < n {
                                let at = PAD + rows[i] + i + 1;
                                let val = prefix[i + 2] - prefix[i];
                                actual[at].write(val);
                                expected[at] = val;
                                expected_opt[at] = i as u8;
                            }
                        }
                        // Independent exhaustive split search: no Knuth bounds, vector peel,
                        // row-index formula or special handling of ties.
                        for d in 2..max_len {
                            for i in 0..n - d {
                                let j = i + d;
                                let lo = i.max(j.saturating_sub(child));
                                let hi = (j - 1).min(i + child - 1);
                                let mut best = u32::MAX;
                                let mut best_k = lo;
                                for k in lo..=hi {
                                    // SAFETY: this reference fills every feasible band above.
                                    let cost = unsafe {
                                        prev[rows[i] + k].assume_init()
                                            + prev[rows[k + 1] + j].assume_init()
                                    };
                                    if cost < best {
                                        best = cost;
                                        best_k = k;
                                    }
                                }
                                expected[PAD + rows[i] + j] = prefix[j + 1] - prefix[i] + best;
                                expected_opt[PAD + rows[i] + j] = best_k as u8;
                            }
                        }
                        // SAFETY: feature checks, complete triangle allocations, initialized
                        // feasible bands and sum*11<=u32::MAX satisfy the kernel contract.
                        unsafe {
                            kernel(
                                &prefix,
                                n,
                                &rows,
                                &prev,
                                &mut actual[PAD..PAD + tri],
                                &mut opt[PAD..PAD + tri],
                                child,
                                max_len,
                            );
                        }
                        // SAFETY: entire allocations, including guards, were initialized.
                        let actual_values: Vec<_> =
                            actual.iter().map(|x| unsafe { x.assume_init() }).collect();
                        // SAFETY: the same initialization applies to the optimum byte table.
                        let actual_opt: Vec<_> =
                            opt.iter().map(|x| unsafe { x.assume_init() }).collect();
                        assert_eq!(
                            actual_values, expected,
                            "costs/guards {name} n={n} height={height} pattern={pattern}"
                        );
                        assert_eq!(
                            actual_opt, expected_opt,
                            "optima/guards {name} n={n} height={height} pattern={pattern}"
                        );
                        prev.copy_from_slice(&actual[PAD..PAD + tri]);
                    }
                }
            }
        }
    }
}
