// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! AVX-512 wavelet-tree merge kernels (`VPEXPANDB` and mask blends).

use core::arch::x86_64::_mm_cvtsi128_si64;
use core::arch::x86_64::_mm_maskz_loadu_epi8;
use core::arch::x86_64::_mm512_loadu_si512;
use core::arch::x86_64::_mm512_mask_blend_epi8;
use core::arch::x86_64::_mm512_mask_expand_epi8;
use core::arch::x86_64::_mm512_mask_expandloadu_epi8;
use core::arch::x86_64::_mm512_mask_storeu_epi8;
use core::arch::x86_64::_mm512_maskz_expand_epi8;
use core::arch::x86_64::_mm512_maskz_loadu_epi8;
use core::arch::x86_64::_mm512_set1_epi8;
use core::arch::x86_64::_mm512_setzero_si512;
use core::arch::x86_64::_mm512_storeu_si512;

use super::low_mask;

/// Bitmap bits `idx..idx + 64`.
///
/// # Safety
///
/// `idx` is a multiple of 8 and `bm` holds at least `idx / 8 + 8` bytes.
#[inline]
unsafe fn bm_word(bm: *const u8, idx: usize) -> u64 {
    // SAFETY: the caller guarantees the 8 bytes are in bounds.
    unsafe { bm.add(idx >> 3).cast::<u64>().read_unaligned() }.to_le()
}

/// Bitmap bits `idx..idx + rem` (`0 < rem < 64`), reading only the bytes that hold them.
///
/// # Safety
///
/// `idx` is a multiple of 8 and `bm` holds at least `(idx + rem).div_ceil(8)` bytes.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi2")]
unsafe fn bm_tail(bm: *const u8, idx: usize, rem: usize) -> u64 {
    let lm = low_mask(rem.div_ceil(8)) as u16;
    // SAFETY: the masked load reads only the `rem.div_ceil(8)` bytes the caller guarantees.
    let v = unsafe { _mm_maskz_loadu_epi8(lm, bm.add(idx >> 3).cast()) };
    (_mm_cvtsi128_si64(v) as u64) & low_mask(rem)
}

/// Bitmap bits `idx..min(idx + 64, k)` and the mask of valid lanes.
///
/// # Safety
///
/// As [`bm_word`] or [`bm_tail`]; `bm` covers `k` bits.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi2")]
unsafe fn bm_step(bm: *const u8, idx: usize, k: usize) -> (u64, u64) {
    let rem = k - idx;
    if rem >= 64 {
        // SAFETY: `idx + 64 <= k`, so the word is inside the bitmap.
        (unsafe { bm_word(bm, idx) }, u64::MAX)
    } else {
        // SAFETY: as above, for the `rem` bits left.
        (unsafe { bm_tail(bm, idx, rem) }, low_mask(rem))
    }
}

/// Mask-blend `merge_cst_cst`: one blend and one store per 64 symbols.
///
/// # Safety
///
/// `bm` covers `k` bits and `out` is valid for `k` writes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi2")]
pub(in crate::simd) unsafe fn merge_cst_cst_avx512(
    bm: &[u8],
    k: usize,
    left_sym: u8,
    right_sym: u8,
    out: *mut u8,
) {
    let l = _mm512_set1_epi8(left_sym as i8);
    let r = _mm512_set1_epi8(right_sym as i8);
    let bmp = bm.as_ptr();
    let mut idx = 0usize;
    // SAFETY: every step stays inside `bm[..k.div_ceil(8)]` and `out[..k]`.
    unsafe {
        // Peel whole bitmap bytes to align long runs of 64-byte output stores.
        let lead = out.align_offset(64);
        if k >= 1024 && lead != 0 && lead.is_multiple_of(8) {
            let m = bm_word(bmp, 0);
            _mm512_mask_storeu_epi8(out.cast(), low_mask(lead), _mm512_mask_blend_epi8(m, l, r));
            idx = lead;
        }
        while idx + 64 <= k {
            let m = bm_word(bmp, idx);
            _mm512_storeu_si512(out.add(idx).cast(), _mm512_mask_blend_epi8(m, l, r));
            idx += 64;
        }
        if idx < k {
            let (m, valid) = bm_step(bmp, idx, k);
            _mm512_mask_storeu_epi8(out.add(idx).cast(), valid, _mm512_mask_blend_epi8(m, l, r));
        }
    }
}

/// `VPEXPANDB` constant-plus-vector merge (`INVERT = false`: one bits take the vector).
/// Returns the total vector elements selected by `bm[..k]` (`vc`).
///
/// # Safety
///
/// As `merge_cst_side_raw`: `v_base` is valid for `v_len` reads, `out` is valid for `k` writes,
/// and any in-place `v_base` is derived from `out`. Tail loads are clamped to `v_len`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,popcnt,bmi2")]
pub(in crate::simd) unsafe fn merge_cst_side_avx512<const INVERT: bool>(
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    v_base: *const u8,
    v_len: usize,
    out: *mut u8,
) -> usize {
    let cst = _mm512_set1_epi8(cst_sym as i8);
    let bmp = bm.as_ptr();
    let mut vc = 0usize;
    let mut idx = 0usize;
    // SAFETY: full loads run only while `vc + 64 <= v_len`; the tail clamps masked loads to
    // `v_len` so even corrupted bitmaps never read out of bounds.
    unsafe {
        while idx + 64 <= k && vc + 64 <= v_len {
            let raw = bm_word(bmp, idx);
            let m = if INVERT { !raw } else { raw };
            let v = _mm512_loadu_si512(v_base.add(vc).cast());
            _mm512_storeu_si512(out.add(idx).cast(), _mm512_mask_expand_epi8(cst, m, v));
            vc += m.count_ones() as usize;
            idx += 64;
        }
        // The full-width loop stopped on the output bound if the inputs
        // still have a complete vector. Clip the store to the remaining lanes.
        if idx < k && vc + 64 <= v_len {
            let (raw, valid) = bm_step(bmp, idx, k);
            let m = if INVERT { !raw & valid } else { raw };
            let merged = _mm512_mask_expandloadu_epi8(cst, m, v_base.add(vc).cast());
            _mm512_mask_storeu_epi8(out.add(idx).cast(), valid, merged);
            return vc + m.count_ones() as usize;
        }
        while idx < k {
            let (raw, valid) = bm_step(bmp, idx, k);
            let m = if INVERT { !raw & valid } else { raw };
            // A short input can still leave many full words of constant output.
            // These words consume no input, even for an in-place merge.
            if m == 0 && idx + 64 <= k {
                _mm512_storeu_si512(out.add(idx).cast(), cst);
                idx += 64;
                continue;
            }
            let pop = m.count_ones() as usize;
            let avail_v = v_len.saturating_sub(vc).min(pop);
            let ptr_v = v_base.wrapping_add(vc.min(v_len));
            let v = _mm512_maskz_loadu_epi8(low_mask(avail_v), ptr_v.cast());
            _mm512_mask_storeu_epi8(
                out.add(idx).cast(),
                valid,
                _mm512_mask_expand_epi8(cst, m, v),
            );
            vc += pop;
            idx += 64;
        }
    }
    vc
}

/// `VPEXPANDB` two-way merge: zeros take the next `left` symbol, ones the next `right` symbol.
/// Returns the total right elements selected by `bm[..k]` (`rc`).
///
/// # Safety
///
/// As `merge_vec_vec_raw`. Tail loads are clamped to `l_len` and `r_len`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,popcnt,bmi2")]
pub(in crate::simd) unsafe fn merge_vec_vec_avx512(
    bm: &[u8],
    k: usize,
    l_base: *const u8,
    l_len: usize,
    r_base: *const u8,
    r_len: usize,
    out: *mut u8,
) -> usize {
    let bmp = bm.as_ptr();
    let mut rc = 0usize;
    let mut idx = 0usize;
    // SAFETY: as `merge_cst_side_avx512`, for both children.
    unsafe {
        // Align long output runs without scalarizing the bitmap prefix. Each
        // child has a whole readable vector, and both loads precede the store
        // when an input aliases the output's tail. Only prefix bits are consumed.
        let lead = out.align_offset(64);
        if k >= 1024 && lead != 0 && lead.is_multiple_of(8) && l_len >= 64 && r_len >= 64 {
            let m = bm_word(bmp, 0);
            let left = _mm512_mask_expandloadu_epi8(_mm512_setzero_si512(), !m, l_base.cast());
            let merged = _mm512_mask_expandloadu_epi8(left, m, r_base.cast());
            _mm512_mask_storeu_epi8(out.cast(), low_mask(lead), merged);
            rc = (m & low_mask(lead)).count_ones() as usize;
            idx = lead;
        }
        // Bound several batches once. Within a window each child can consume at most
        // the number of outputs, even for malformed bitmaps. All child loads precede
        // the stores so the same kernel also supports an input at the output's tail.
        while idx + 512 <= k {
            let lc = idx - rc;
            let span = (k - idx).min(l_len - lc).min(r_len - rc) & !255;
            if span < 512 {
                break;
            }
            let end = idx + span;
            while idx < end {
                let lc = idx - rc;
                let m0 = bm_word(bmp, idx);
                let m1 = bm_word(bmp, idx + 64);
                let m2 = bm_word(bmp, idx + 128);
                let m3 = bm_word(bmp, idx + 192);
                let p0 = m0.count_ones() as usize;
                let p1 = p0 + m1.count_ones() as usize;
                let p2 = p1 + m2.count_ones() as usize;
                let zero = _mm512_setzero_si512();
                let l0 = _mm512_mask_expandloadu_epi8(zero, !m0, l_base.add(lc).cast());
                let o0 = _mm512_mask_expandloadu_epi8(l0, m0, r_base.add(rc).cast());
                let l1 = _mm512_mask_expandloadu_epi8(zero, !m1, l_base.add(lc + 64 - p0).cast());
                let o1 = _mm512_mask_expandloadu_epi8(l1, m1, r_base.add(rc + p0).cast());
                let l2 = _mm512_mask_expandloadu_epi8(zero, !m2, l_base.add(lc + 128 - p1).cast());
                let o2 = _mm512_mask_expandloadu_epi8(l2, m2, r_base.add(rc + p1).cast());
                let l3 = _mm512_mask_expandloadu_epi8(zero, !m3, l_base.add(lc + 192 - p2).cast());
                let o3 = _mm512_mask_expandloadu_epi8(l3, m3, r_base.add(rc + p2).cast());
                _mm512_storeu_si512(out.add(idx).cast(), o0);
                _mm512_storeu_si512(out.add(idx + 64).cast(), o1);
                _mm512_storeu_si512(out.add(idx + 128).cast(), o2);
                _mm512_storeu_si512(out.add(idx + 192).cast(), o3);
                rc += p2 + m3.count_ones() as usize;
                idx += 256;
            }
        }
        while idx + 64 <= k {
            let lc = idx - rc;
            if lc + 64 > l_len || rc + 64 > r_len {
                break;
            }
            let m = bm_word(bmp, idx);
            let lv = _mm512_loadu_si512(l_base.add(lc).cast());
            let rv = _mm512_loadu_si512(r_base.add(rc).cast());
            let v = _mm512_mask_expand_epi8(_mm512_maskz_expand_epi8(!m, lv), m, rv);
            _mm512_storeu_si512(out.add(idx).cast(), v);
            rc += m.count_ones() as usize;
            idx += 64;
        }
        // The full-width loop stopped on the output bound if the inputs
        // still have a complete vector. Clip the store to the remaining lanes.
        if idx < k && idx - rc + 64 <= l_len && rc + 64 <= r_len {
            let (m, valid) = bm_step(bmp, idx, k);
            let left = _mm512_mask_expandloadu_epi8(
                _mm512_setzero_si512(),
                !m & valid,
                l_base.add(idx - rc).cast(),
            );
            let merged = _mm512_mask_expandloadu_epi8(left, m, r_base.add(rc).cast());
            _mm512_mask_storeu_epi8(out.add(idx).cast(), valid, merged);
            return rc + m.count_ones() as usize;
        }
        while idx < k {
            let lc = idx - rc;
            let (m, valid) = bm_step(bmp, idx, k);
            let ones = m.count_ones() as usize;
            let zeros = valid.count_ones() as usize - ones;
            let avail_l = l_len.saturating_sub(lc).min(zeros);
            let avail_r = r_len.saturating_sub(rc).min(ones);
            let l_ptr = l_base.wrapping_add(lc.min(l_len));
            let r_ptr = r_base.wrapping_add(rc.min(r_len));
            let lv = _mm512_maskz_loadu_epi8(low_mask(avail_l), l_ptr.cast());
            let rv = _mm512_maskz_loadu_epi8(low_mask(avail_r), r_ptr.cast());
            let v = _mm512_mask_expand_epi8(_mm512_maskz_expand_epi8(!m & valid, lv), m, rv);
            _mm512_mask_storeu_epi8(out.add(idx).cast(), valid, v);
            rc += ones;
            idx += 64;
        }
    }
    rc
}
