// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! `x86_64` AVX-512 decode kernels (`F`, `BW`, `VL`, `VBMI`, `VBMI2`, plus `BMI2` and `POPCNT`).
//!
//! Merges move 64 symbols per step with `VPEXPANDB`, reading each bitmap word straight from
//! memory. Flat subtrees unpack 64 codes per step with `VPMULTISHIFTQB`, and rANS
//! node bitmaps decode 16 lanes per step with a gather.

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

#[path = "x86_512_quad.rs"]
mod quad;
pub(super) use quad::part_quad_grouped_avx512;

use core::arch::x86_64::__m128i;

/// # Safety
/// Both ranges hold `n` bytes, `dst <= src`, and AVX-512 F/BW are available.
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn copy_left_avx512(src: *const u8, dst: *mut u8, n: usize) {
    use core::arch::x86_64::{
        _mm512_loadu_si512, _mm512_mask_storeu_epi8, _mm512_maskz_loadu_epi8, _mm512_storeu_si512,
    };
    // Load each group before storing it; masked tails never touch bytes outside either range.
    unsafe {
        let mut i = 0;
        while i + 256 <= n {
            let first = _mm512_loadu_si512(src.add(i).cast());
            let second = _mm512_loadu_si512(src.add(i + 64).cast());
            let third = _mm512_loadu_si512(src.add(i + 128).cast());
            let fourth = _mm512_loadu_si512(src.add(i + 192).cast());
            _mm512_storeu_si512(dst.add(i).cast(), first);
            _mm512_storeu_si512(dst.add(i + 64).cast(), second);
            _mm512_storeu_si512(dst.add(i + 128).cast(), third);
            _mm512_storeu_si512(dst.add(i + 192).cast(), fourth);
            i += 256;
        }
        while i + 64 <= n {
            let v = _mm512_loadu_si512(src.add(i).cast());
            _mm512_storeu_si512(dst.add(i).cast(), v);
            i += 64;
        }
        if i < n {
            let mask = u64::MAX >> (64 - (n - i));
            let v = _mm512_maskz_loadu_epi8(mask, src.add(i).cast());
            _mm512_mask_storeu_epi8(dst.add(i).cast(), mask, v);
        }
    }
}

/// Allows LLVM to vectorize the integer output conversion with baseline AVX-512.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(super) unsafe fn map_into<In: Copy + Into<u64>, Out, F: Fn(u64) -> Out>(
    dst: &mut [core::mem::MaybeUninit<Out>],
    src: &[In],
    map_out: F,
) {
    for (d, &s) in dst.iter_mut().zip(src) {
        d.write(map_out(s.into()));
    }
}
use core::arch::x86_64::__m512i;
use core::arch::x86_64::_CMP_GT_OQ;
use core::arch::x86_64::_CMP_LT_OQ;
use core::arch::x86_64::_bzhi_u32;
use core::arch::x86_64::_bzhi_u64;
use core::arch::x86_64::_mm_and_si128;
use core::arch::x86_64::_mm_cvtsi64_si128;
use core::arch::x86_64::_mm_cvtsi128_si64;
use core::arch::x86_64::_mm_loadu_si64;
use core::arch::x86_64::_mm_loadu_si128;
use core::arch::x86_64::_mm_mask_storeu_epi8;
use core::arch::x86_64::_mm_maskz_loadu_epi8;
use core::arch::x86_64::_mm_or_si128;
use core::arch::x86_64::_mm_set1_epi8;
use core::arch::x86_64::_mm_slli_epi16;
use core::arch::x86_64::_mm_srli_epi16;
use core::arch::x86_64::_mm_storeu_si128;
use core::arch::x86_64::_mm_xor_si128;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_castsi128_si256;
use core::arch::x86_64::_mm256_castsi256_si128;
use core::arch::x86_64::_mm256_extracti128_si256;
use core::arch::x86_64::_mm256_inserti128_si256;
use core::arch::x86_64::_mm256_loadu_si256;
use core::arch::x86_64::_mm256_maskz_loadu_epi8;
use core::arch::x86_64::_mm256_maskz_loadu_epi16;
use core::arch::x86_64::_mm256_maskz_mov_epi8;
use core::arch::x86_64::_mm256_maskz_xor_epi32;
use core::arch::x86_64::_mm256_set1_epi8;
use core::arch::x86_64::_mm256_storeu_si256;
use core::arch::x86_64::_mm512_add_epi8;
use core::arch::x86_64::_mm512_add_epi16;
use core::arch::x86_64::_mm512_add_epi32;
use core::arch::x86_64::_mm512_add_epi64;
use core::arch::x86_64::_mm512_add_ps;
use core::arch::x86_64::_mm512_and_si512;
use core::arch::x86_64::_mm512_broadcast_i32x4;
use core::arch::x86_64::_mm512_castsi256_si512;
use core::arch::x86_64::_mm512_castsi512_si256;
use core::arch::x86_64::_mm512_cmp_ps_mask;
use core::arch::x86_64::_mm512_cmpeq_epi8_mask;
use core::arch::x86_64::_mm512_cmpge_epu8_mask;
use core::arch::x86_64::_mm512_cmpge_epu32_mask;
use core::arch::x86_64::_mm512_cmplt_epu32_mask;
use core::arch::x86_64::_mm512_cmpneq_epi8_mask;
use core::arch::x86_64::_mm512_cvtepi32_epi8;
use core::arch::x86_64::_mm512_cvtepi32_epi16;
use core::arch::x86_64::_mm512_cvtepi64_epi32;
use core::arch::x86_64::_mm512_cvtepu8_epi32;
use core::arch::x86_64::_mm512_cvtepu8_epi64;
use core::arch::x86_64::_mm512_cvtepu16_epi32;
use core::arch::x86_64::_mm512_cvtepu32_epi64;
use core::arch::x86_64::_mm512_extracti64x4_epi64;
use core::arch::x86_64::_mm512_gf2p8affine_epi64_epi8;
use core::arch::x86_64::_mm512_i32gather_epi32;
use core::arch::x86_64::_mm512_i32gather_epi64;
use core::arch::x86_64::_mm512_inserti64x4;
use core::arch::x86_64::_mm512_loadu_si512;
use core::arch::x86_64::_mm512_mask_blend_epi8;
use core::arch::x86_64::_mm512_mask_expand_epi8;
use core::arch::x86_64::_mm512_mask_i32gather_ps;
use core::arch::x86_64::_mm512_mask_mov_epi32;
use core::arch::x86_64::_mm512_mask_mov_ps;
use core::arch::x86_64::_mm512_mask_or_epi32;
use core::arch::x86_64::_mm512_mask_srli_epi32;
use core::arch::x86_64::_mm512_mask_storeu_epi8;
use core::arch::x86_64::_mm512_mask_storeu_ps;
use core::arch::x86_64::_mm512_mask_sub_epi32;
use core::arch::x86_64::_mm512_maskz_compress_epi8;
use core::arch::x86_64::_mm512_maskz_compress_epi32;
use core::arch::x86_64::_mm512_maskz_expand_epi8;
use core::arch::x86_64::_mm512_maskz_expand_epi32;
use core::arch::x86_64::_mm512_maskz_loadu_epi8;
use core::arch::x86_64::_mm512_maskz_loadu_epi32;
use core::arch::x86_64::_mm512_maskz_loadu_ps;
use core::arch::x86_64::_mm512_movepi8_mask;
use core::arch::x86_64::_mm512_mul_ps;
use core::arch::x86_64::_mm512_mullo_epi32;
use core::arch::x86_64::_mm512_mullo_epi64;
use core::arch::x86_64::_mm512_multishift_epi64_epi8;
use core::arch::x86_64::_mm512_or_si512;
use core::arch::x86_64::_mm512_permutex2var_epi8;
use core::arch::x86_64::_mm512_permutexvar_epi8;
use core::arch::x86_64::_mm512_permutexvar_epi16;
use core::arch::x86_64::_mm512_permutexvar_epi32;
use core::arch::x86_64::_mm512_permutexvar_ps;
use core::arch::x86_64::_mm512_popcnt_epi8;
use core::arch::x86_64::_mm512_popcnt_epi64;
use core::arch::x86_64::_mm512_reduce_add_epi64;
use core::arch::x86_64::_mm512_set_epi32;
use core::arch::x86_64::_mm512_set1_epi8;
use core::arch::x86_64::_mm512_set1_epi16;
use core::arch::x86_64::_mm512_set1_epi32;
use core::arch::x86_64::_mm512_set1_epi64;
use core::arch::x86_64::_mm512_set1_ps;
use core::arch::x86_64::_mm512_setr_epi32;
use core::arch::x86_64::_mm512_setzero_ps;
use core::arch::x86_64::_mm512_setzero_si512;
use core::arch::x86_64::_mm512_shuffle_i32x4;
use core::arch::x86_64::_mm512_slli_epi16;
use core::arch::x86_64::_mm512_slli_epi32;
use core::arch::x86_64::_mm512_slli_epi64;
use core::arch::x86_64::_mm512_sllv_epi64;
use core::arch::x86_64::_mm512_srli_epi16;
use core::arch::x86_64::_mm512_srli_epi32;
use core::arch::x86_64::_mm512_srli_epi64;
use core::arch::x86_64::_mm512_srlv_epi16;
use core::arch::x86_64::_mm512_storeu_si512;
use core::arch::x86_64::_mm512_sub_epi8;
use core::arch::x86_64::_mm512_sub_epi32;
use core::arch::x86_64::_mm512_ternarylogic_epi32;
use core::arch::x86_64::_mm512_test_epi8_mask;
use core::arch::x86_64::_mm512_xor_si512;
use core::arch::x86_64::_pdep_u64;
use core::mem::MaybeUninit;

/// Mask of the low `n` bits (`n <= 64`).
#[inline]
#[target_feature(enable = "bmi2")]
pub(crate) fn low_mask(n: usize) -> u64 {
    _bzhi_u64(u64::MAX, n as u32)
}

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
pub(super) unsafe fn merge_cst_cst_avx512(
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
    // Keep bitmap access byte-aligned while aligning bulk stores to a cache line.
    let prefix = (64 - (out as usize & 63)) & 63;
    if k >= 128 && prefix != 0 && prefix.is_multiple_of(8) {
        // SAFETY: k >= 128 supplies the first bitmap word; prefix < 64 bounds the store.
        let m = unsafe { bm_word(bmp, 0) };
        unsafe {
            _mm512_mask_storeu_epi8(
                out.cast(),
                low_mask(prefix),
                _mm512_mask_blend_epi8(m, l, r),
            );
        };
        idx = prefix;
    }

    // SAFETY: every step stays inside `bm[..k.div_ceil(8)]` and `out[..k]`.
    unsafe {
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
///
/// # Safety
///
/// As `merge_cst_side_raw`: `v_base` is valid for `v_len` reads, `v_len` covers every vector
/// symbol the bitmap selects, and an in-place `v_base` sits at or after the write cursor.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,popcnt,bmi2")]
pub(super) unsafe fn merge_cst_side_avx512<const INVERT: bool>(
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
    // SAFETY: full loads run only while `vc + 64 <= v_len`; the tail masks loads to the remaining
    // valid bytes in `v_base[..v_len]` so even a corrupt bitmap never reads out of bounds.
    unsafe {
        while idx + 64 <= k && vc + 64 <= v_len {
            let raw = bm_word(bmp, idx);
            let m = if INVERT { !raw } else { raw };
            let v = _mm512_loadu_si512(v_base.add(vc).cast());
            _mm512_storeu_si512(out.add(idx).cast(), _mm512_mask_expand_epi8(cst, m, v));
            vc += m.count_ones() as usize;
            idx += 64;
        }
        while idx < k {
            let (raw, valid) = bm_step(bmp, idx, k);
            let m = if INVERT { !raw & valid } else { raw };
            let pop = m.count_ones() as usize;
            let avail = v_len.saturating_sub(vc).min(pop);
            let v =
                _mm512_maskz_loadu_epi8(low_mask(avail), v_base.wrapping_add(vc.min(v_len)).cast());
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
///
/// # Safety
///
/// As `merge_vec_vec_raw`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,popcnt,bmi2")]
pub(super) unsafe fn merge_vec_vec_avx512(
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
        // A cursor advances by at most one byte per output. Within this window,
        // even an invalid bitmap cannot read past either physical source capacity.
        // Keep at least four batches per window to amortize its setup. Original
        // bounded loops handle short runs and the final clamped tail.
        while idx + 512 <= k {
            let lc = idx - rc;
            let span = (k - idx).min(l_len - lc).min(r_len - rc) & !127;
            if span < 512 {
                break;
            }
            let end = idx + span;
            while idx < end {
                let lc = idx - rc;
                let mask0 = bm_word(bmp, idx);
                let mask1 = bm_word(bmp, idx + 64);
                let pop0 = mask0.count_ones() as usize;
                let pop1 = mask1.count_ones() as usize;
                let left0 = _mm512_loadu_si512(l_base.add(lc).cast());
                let right0 = _mm512_loadu_si512(r_base.add(rc).cast());
                let left1 = _mm512_loadu_si512(l_base.add(lc + 64 - pop0).cast());
                let right1 = _mm512_loadu_si512(r_base.add(rc + pop0).cast());
                let first =
                    _mm512_mask_expand_epi8(_mm512_maskz_expand_epi8(!mask0, left0), mask0, right0);
                let second =
                    _mm512_mask_expand_epi8(_mm512_maskz_expand_epi8(!mask1, left1), mask1, right1);
                _mm512_storeu_si512(out.add(idx).cast(), first);
                _mm512_storeu_si512(out.add(idx + 64).cast(), second);
                rc += pop0 + pop1;
                idx += 128;
            }
        }
        while idx + 128 <= k {
            let lc = idx - rc;
            if lc + 128 > l_len || rc + 128 > r_len {
                break;
            }
            let mask0 = bm_word(bmp, idx);
            let mask1 = bm_word(bmp, idx + 64);
            let pop0 = mask0.count_ones() as usize;
            let pop1 = mask1.count_ones() as usize;
            let left0 = _mm512_loadu_si512(l_base.add(lc).cast());
            let right0 = _mm512_loadu_si512(r_base.add(rc).cast());
            let left1 = _mm512_loadu_si512(l_base.add(lc + 64 - pop0).cast());
            let right1 = _mm512_loadu_si512(r_base.add(rc + pop0).cast());
            let first =
                _mm512_mask_expand_epi8(_mm512_maskz_expand_epi8(!mask0, left0), mask0, right0);
            let second =
                _mm512_mask_expand_epi8(_mm512_maskz_expand_epi8(!mask1, left1), mask1, right1);
            _mm512_storeu_si512(out.add(idx).cast(), first);
            _mm512_storeu_si512(out.add(idx + 64).cast(), second);
            rc += pop0 + pop1;
            idx += 128;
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
        while idx < k {
            let (m, valid) = bm_step(bmp, idx, k);
            let ones = m.count_ones() as usize;
            let zeros = valid.count_ones() as usize - ones;
            let lc = idx - rc;
            let l_avail = l_len.saturating_sub(lc).min(zeros);
            let r_avail = r_len.saturating_sub(rc).min(ones);
            let lv = _mm512_maskz_loadu_epi8(
                low_mask(l_avail),
                l_base.wrapping_add(lc.min(l_len)).cast(),
            );
            let rv = _mm512_maskz_loadu_epi8(
                low_mask(r_avail),
                r_base.wrapping_add(rc.min(r_len)).cast(),
            );
            let v = _mm512_mask_expand_epi8(_mm512_maskz_expand_epi8(!m & valid, lv), m, rv);
            _mm512_mask_storeu_epi8(out.add(idx).cast(), valid, v);
            rc += ones;
            idx += 64;
        }
    }
    rc
}

/// Loads the 64-byte raw window at `start_byte`, masked to the end of `raw`.
///
/// # Safety
///
/// None beyond the target features: the load never touches bytes outside `raw`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,bmi2")]
pub(crate) unsafe fn raw_window(raw: &[u8], start_byte: usize) -> __m512i {
    if start_byte + 64 <= raw.len() {
        // SAFETY: `start_byte + 64 <= raw.len()`.
        unsafe { _mm512_loadu_si512(raw.as_ptr().add(start_byte).cast()) }
    } else {
        let avail = raw.len().saturating_sub(start_byte);
        let ptr = raw.as_ptr().wrapping_add(start_byte.min(raw.len()));
        // SAFETY: the masked load only touches `raw[start_byte..start_byte + avail]`.
        unsafe { _mm512_maskz_loadu_epi8(low_mask(avail), ptr.cast()) }
    }
}

/// Decodes the 32-lane static byte-rANS stream of a node bitmap, 16 lanes per step, as
/// `decode_static_byte_rans` does: each step gathers the 16 table slots, writes the 16 bytes and
/// refills the lanes that drop below `rans_l` from `words`, in lane order, with one `VPEXPANDD`.
///
/// `table[slot]` packs `byte | bias << 8 | freq << 19`. Returns the number of words read, or
/// `None` when the lanes need more words than `words` holds.
///
/// # Safety
///
/// `out` is valid for `nbytes` writes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi2,popcnt")]
pub(super) unsafe fn decode_byte_rans_avx512(
    states: &mut [u32; 32],
    table: &[u32; 2048],
    words: &[[u8; 2]],
    xor_mask: u8,
    rans_l: u32,
    out: *mut u8,
    nbytes: usize,
) -> Option<usize> {
    // SAFETY: `states` holds 32 lanes.
    let mut lanes = unsafe {
        [
            _mm512_loadu_si512(states.as_ptr().cast()),
            _mm512_loadu_si512(states.as_ptr().add(16).cast()),
        ]
    };
    let slot_mask = _mm512_set1_epi32(2047);
    let low11 = _mm512_set1_epi32(0x7FF);
    let l = _mm512_set1_epi32(rans_l as i32);
    let flip = _mm_set1_epi8(xor_mask as i8);
    let mut word_pos = 0usize;
    let mut base = 0usize;
    while base < nbytes {
        for lane in &mut lanes {
            let state = *lane;
            // SAFETY: slots are below 2048, inside `table`.
            let slot = unsafe {
                _mm512_i32gather_epi32::<4>(
                    _mm512_and_si512(state, slot_mask),
                    table.as_ptr().cast(),
                )
            };
            let bytes = _mm_xor_si128(_mm512_cvtepi32_epi8(slot), flip);
            if base + 16 <= nbytes {
                // SAFETY: `base + 16 <= nbytes`.
                unsafe { _mm_storeu_si128(out.add(base).cast(), bytes) };
            } else if base < nbytes {
                // SAFETY: the masked store writes `out[base..nbytes]`.
                unsafe {
                    _mm_mask_storeu_epi8(
                        out.add(base).cast(),
                        low_mask(nbytes - base) as u16,
                        bytes,
                    );
                }
            }
            let next = _mm512_add_epi32(
                _mm512_mullo_epi32(
                    _mm512_srli_epi32::<19>(slot),
                    _mm512_srli_epi32::<11>(state),
                ),
                _mm512_and_si512(_mm512_srli_epi32::<8>(slot), low11),
            );
            let need = _mm512_cmplt_epu32_mask(next, l);
            // Empty masks need no word load or compact expansion.
            if need == 0 {
                *lane = next;
            } else {
                let count = need.count_ones() as usize;
                let left = words.len() - word_pos;
                if count > left {
                    return None;
                }
                // SAFETY: the masked load reads `words[word_pos..word_pos + min(16, left)]`.
                let fresh = unsafe {
                    _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(
                        low_mask(left.min(16)) as u16,
                        words.as_ptr().add(word_pos).cast(),
                    ))
                };
                *lane = _mm512_mask_or_epi32(
                    next,
                    need,
                    _mm512_slli_epi32::<16>(next),
                    _mm512_maskz_expand_epi32(need, fresh),
                );
                word_pos += count;
            }
            base += 16;
        }
    }
    // SAFETY: `states` holds 32 lanes.
    unsafe {
        _mm512_storeu_si512(states.as_mut_ptr().cast(), lanes[0]);
        _mm512_storeu_si512(states.as_mut_ptr().add(16).cast(), lanes[1]);
    }
    Some(word_pos)
}

/// Per code width `d`: the `VPERMB` index that gives qword `q` bytes `d * q..d * q + 8` of a
/// 64-code chunk, and the `VPMULTISHIFTQB` bit offset `d * (j % 8)` of code `j` in its qword.
const fn flat_tables() -> [([u8; 64], [u8; 64]); 8] {
    let mut tables = [([0u8; 64], [0u8; 64]); 8];
    let mut d = 2;
    while d <= 7 {
        let mut j = 0;
        while j < 64 {
            let src = d * (j / 8) + j % 8;
            tables[d].0[j] = if src < 63 { src as u8 } else { 63 };
            tables[d].1[j] = (d * (j % 8)) as u8;
            j += 1;
        }
        d += 1;
    }
    tables
}

static FLAT_TABLES: [([u8; 64], [u8; 64]); 8] = flat_tables();

/// Repeat the `2^d`-entry alphabet through the 64-byte lookup table. `VPERMB` ignores
/// index bits above bit 5, so the lookup also ignores every bit above the code.
/// # Safety
/// `cp` holds at least 64 bytes and `d` is in `2..=7`; AVX-512 F is available.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn periodic_flat_lut(cp: *const u8, d: u8) -> __m512i {
    // SAFETY: Each load reads at most the 64 caller-provided table bytes.
    unsafe {
        match d {
            2 => _mm512_set1_epi32(core::ptr::read_unaligned(cp.cast())),
            3 => _mm512_set1_epi64(core::ptr::read_unaligned(cp.cast())),
            4 => _mm512_broadcast_i32x4(_mm_loadu_si128(cp.cast())),
            5 => core::arch::x86_64::_mm512_broadcast_i64x4(_mm256_loadu_si256(cp.cast())),
            _ => _mm512_loadu_si512(cp.cast()),
        }
    }
}

/// Unpacks `n` `d`-bit codes (`2 <= d <= 6`, packed LSB first) through `c2s` into `out`, 64 codes
/// per step: `VPERMB` gives each 8-code qword the `d` bytes that hold its codes,
/// `VPMULTISHIFTQB` moves each code to its own byte, and a second `VPERMB` maps codes to symbols.
///
/// # Safety
///
/// `packed` holds at least `(n * d).div_ceil(8)` bytes and `out` is valid for `n` writes. Loads
/// are masked to `packed`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi2")]
pub(super) unsafe fn unpack_flat_avx512(
    d: u8,
    n: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: *mut u8,
) {
    let du = usize::from(d);
    let (spread, shifts) = &FLAT_TABLES[du];
    // SAFETY: the tables hold 64 bytes each.
    let (spread, shifts, lut) = unsafe {
        (
            _mm512_loadu_si512(spread.as_ptr().cast()),
            _mm512_loadu_si512(shifts.as_ptr().cast()),
            _mm512_loadu_si512(c2s.as_ptr().cast()),
        )
    };
    let code_mask = _mm512_set1_epi8(((1u16 << d) - 1) as i8);
    let step = 8 * du;
    let mut i = 0usize;
    let mut byte = 0usize;
    while i < n {
        // SAFETY: AVX-512 is enabled here; the load is masked to `packed`.
        let src = unsafe { raw_window(packed, byte) };
        let codes = _mm512_and_si512(
            _mm512_multishift_epi64_epi8(shifts, _mm512_permutexvar_epi8(spread, src)),
            code_mask,
        );
        let syms = _mm512_permutexvar_epi8(codes, lut);
        if i + 64 <= n {
            // SAFETY: `i + 64 <= n`.
            unsafe { _mm512_storeu_si512(out.add(i).cast(), syms) };
        } else {
            // SAFETY: the masked store writes `out[i..n]`.
            unsafe { _mm512_mask_storeu_epi8(out.add(i).cast(), low_mask(n - i), syms) };
        }
        i += 64;
        byte += step;
    }
}

/// Unpacks `n` 7-bit codes through the 128-entry `c2s` into `out`, 64 codes per step, as
/// [`unpack_flat_avx512`] does but looking codes up with a two-table `VPERMI2B`.
///
/// # Safety
///
/// `packed` holds at least `(n * 7).div_ceil(8)` bytes and `out` is valid for `n` writes. Loads
/// are masked to `packed`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi2")]
pub(super) unsafe fn unpack_flat_d7_avx512(n: usize, packed: &[u8], c2s: &[u8; 256], out: *mut u8) {
    let (spread, shifts) = &FLAT_TABLES[7];
    // SAFETY: the tables hold 64 bytes each and `c2s` 256.
    let (spread, shifts, lut_lo, lut_hi) = unsafe {
        (
            _mm512_loadu_si512(spread.as_ptr().cast()),
            _mm512_loadu_si512(shifts.as_ptr().cast()),
            _mm512_loadu_si512(c2s.as_ptr().cast()),
            _mm512_loadu_si512(c2s.as_ptr().add(64).cast()),
        )
    };
    let code_mask = _mm512_set1_epi8(0x7F);
    let mut i = 0usize;
    let mut byte = 0usize;
    while i < n {
        // SAFETY: AVX-512 is enabled here; the load is masked to `packed`.
        let src = unsafe { raw_window(packed, byte) };
        let codes = _mm512_and_si512(
            _mm512_multishift_epi64_epi8(shifts, _mm512_permutexvar_epi8(spread, src)),
            code_mask,
        );
        let syms = _mm512_permutex2var_epi8(lut_lo, codes, lut_hi);
        if i + 64 <= n {
            // SAFETY: `i + 64 <= n`.
            unsafe { _mm512_storeu_si512(out.add(i).cast(), syms) };
        } else {
            // SAFETY: the masked store writes `out[i..n]`.
            unsafe { _mm512_mask_storeu_epi8(out.add(i).cast(), low_mask(n - i), syms) };
        }
        i += 64;
        byte += 56;
    }
}

/// Packs 7-bit codes (`ranks[i] - base_rank`) 64 at a time into 56 bytes: shifts merge byte
/// pairs into 14-bit, then 28-bit, then 56-bit fields, and `VPERMB` drops each qword's top byte.
/// Returns how many codes it packed, a multiple of 64.
///
/// # Safety
///
/// `out` holds at least `(ranks.len() * 7).div_ceil(8)` bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi2")]
pub(super) unsafe fn pack_flat_d7_avx512(ranks: &[u8], base_rank: u8, out_ptr: *mut u8) -> usize {
    let base = _mm512_set1_epi8(base_rank as i8);
    let low7 = _mm512_set1_epi16(0x7F);
    let low14 = _mm512_set1_epi32(0x3FFF);
    let low28 = _mm512_set1_epi64(0x0FFF_FFFF);
    // SAFETY: the table holds 64 bytes.
    let gather = unsafe { _mm512_loadu_si512(PACK7_GATHER.as_ptr().cast()) };
    let mut i = 0usize;
    while i + 64 <= ranks.len() {
        // SAFETY: `i + 64 <= ranks.len()`, and 64 codes fill `out[i / 8 * 7..][..56]`, which
        // lies inside `out` because it holds `ranks.len() * 7 / 8` bytes.
        unsafe {
            let v = _mm512_sub_epi8(_mm512_loadu_si512(ranks.as_ptr().add(i).cast()), base);
            let t = _mm512_or_si512(
                _mm512_and_si512(v, low7),
                _mm512_slli_epi16::<7>(_mm512_srli_epi16::<8>(v)),
            );
            let t = _mm512_or_si512(
                _mm512_and_si512(t, low14),
                _mm512_slli_epi32::<14>(_mm512_srli_epi32::<16>(t)),
            );
            let t = _mm512_or_si512(
                _mm512_and_si512(t, low28),
                _mm512_slli_epi64::<28>(_mm512_srli_epi64::<32>(t)),
            );
            let packed = _mm512_permutexvar_epi8(gather, t);
            _mm512_mask_storeu_epi8(out_ptr.add(i / 8 * 7).cast(), (1u64 << 56) - 1, packed);
        }
        i += 64;
    }
    i
}

/// `VPERMB` index that keeps the low seven bytes of each qword, packed together.
static PACK7_GATHER: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut j = 0;
    while j < 56 {
        t[j] = ((j / 7) * 8 + j % 7) as u8;
        j += 1;
    }
    t
};

/// Counts the one bits among the first `k` bits of `bm`, 512 bits per `VPOPCNTQ` step; the tail
/// load is masked to the bytes that hold bits below `k`.
///
/// # Safety
///
/// `bm` holds at least `k.div_ceil(8)` bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vpopcntdq,bmi2")]
pub(super) unsafe fn popcount_bits_avx512(bm: &[u8], k: usize) -> usize {
    let full_bytes = k >> 3;
    let ptr = bm.as_ptr();
    let mut acc = _mm512_setzero_si512();
    let mut i = 0usize;
    while i + 64 <= full_bytes {
        // SAFETY: `i + 64 <= full_bytes <= bm.len()`.
        acc = _mm512_add_epi64(
            acc,
            _mm512_popcnt_epi64(unsafe { _mm512_loadu_si512(ptr.add(i).cast()) }),
        );
        i += 64;
    }
    if i < full_bytes {
        // SAFETY: the masked load reads `bm[i..full_bytes]`.
        let tail = unsafe { _mm512_maskz_loadu_epi8(low_mask(full_bytes - i), ptr.add(i).cast()) };
        acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(tail));
    }
    let mut total = _mm512_reduce_add_epi64(acc) as usize;
    let partial = k & 7;
    if partial != 0 {
        total += (bm[full_bytes] & ((1u8 << partial) - 1)).count_ones() as usize;
    }
    total
}

/// AVX-512 encoder partition: 64 ranks per step, compressing each enabled side with `VPCOMPRESSB`
/// into a register and storing whole vectors (`LEFT`/`RIGHT` skip sides whose children are leaves).
/// Returns `k_right`.
///
/// # Safety
/// The CPU must support the AVX-512 set this module targets, `bm_out` must hold
/// `len.div_ceil(8)` bytes, and each enabled output (`LEFT`/`RIGHT`) must hold
/// `len + 64` bytes (`l_dst` may alias `src` for in-place left compaction).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2,popcnt")]
pub(super) unsafe fn partition_ranks_sides_avx512<const LEFT: bool, const RIGHT: bool>(
    src: *const u8,
    len: usize,
    pivot_rank: u8,
    bm_out: &mut [u8],
    l_dst: *mut u8,
    r_dst: *mut u8,
) -> usize {
    // Select the sparse loop only when at least fifteen sampled vectors have an empty
    // emitted side. Mixed inputs reject it after two misses and avoid a per-vector branch.
    if LEFT != RIGHT && len >= 2048 {
        let pivot = _mm512_set1_epi8(pivot_rank as i8);
        let empty = if LEFT { u64::MAX } else { 0 };
        let mut misses = 0;
        for probe in 0..16 {
            let offset = ((len - 64) / 15) * probe;
            // SAFETY: `probe <= 15` implies `offset + 64 <= len`, before any output writes.
            let value = unsafe { _mm512_loadu_si512(src.add(offset).cast()) };
            let mask = _mm512_cmpge_epu8_mask(value, pivot);
            if mask != empty {
                misses += 1;
                if misses > 1 {
                    return unsafe {
                        partition_ranks_sides_avx512_inner::<LEFT, RIGHT, false>(
                            src, len, pivot_rank, bm_out, l_dst, r_dst,
                        )
                    };
                }
            }
        }
        return unsafe {
            partition_ranks_sides_avx512_inner::<LEFT, RIGHT, true>(
                src, len, pivot_rank, bm_out, l_dst, r_dst,
            )
        };
    }
    unsafe {
        partition_ranks_sides_avx512_inner::<LEFT, RIGHT, false>(
            src, len, pivot_rank, bm_out, l_dst, r_dst,
        )
    }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,popcnt,bmi2")]
unsafe fn partition_ranks_sides_avx512_inner<
    const LEFT: bool,
    const RIGHT: bool,
    const SKIP_EMPTY: bool,
>(
    src: *const u8,
    len: usize,
    pivot_rank: u8,
    bm_out: &mut [u8],
    l_dst: *mut u8,
    r_dst: *mut u8,
) -> usize {
    debug_assert!(bm_out.len() >= len.div_ceil(8));
    let vpivot = _mm512_set1_epi8(pivot_rank as i8);
    let bm = bm_out.as_mut_ptr();
    let mut lc = 0usize;
    let mut rc = 0usize;
    let mut idx = 0usize;
    while idx + 64 <= len {
        // SAFETY: `idx + 64 <= len` bounds the load and the 8-byte bitmap store; both outputs
        // have 64 bytes of slack past their counts.
        unsafe {
            let v = _mm512_loadu_si512(src.add(idx).cast());
            let m = _mm512_cmpge_epu8_mask(v, vpivot);
            core::ptr::write_unaligned(bm.add(idx >> 3).cast::<u64>(), m.to_le());
            if SKIP_EMPTY && !LEFT && RIGHT && m == 0 {
                lc += 64;
                idx += 64;
                continue;
            }
            if SKIP_EMPTY && LEFT && !RIGHT && m == u64::MAX {
                rc += 64;
                idx += 64;
                continue;
            }

            if RIGHT {
                _mm512_storeu_si512(r_dst.add(rc).cast(), _mm512_maskz_compress_epi8(m, v));
            }
            if LEFT {
                _mm512_storeu_si512(l_dst.add(lc).cast(), _mm512_maskz_compress_epi8(!m, v));
            }
            let k = m.count_ones() as usize;
            rc += k;
            lc += 64 - k;
        }
        idx += 64;
    }
    if idx < len {
        let rem = len - idx;
        let live = _bzhi_u64(!0, rem as u32);
        // SAFETY: the masked load reads only `rem` bytes; the bitmap write covers the
        // `rem.div_ceil(8)` bytes left; both outputs keep 64 bytes of slack.
        unsafe {
            let v = _mm512_maskz_loadu_epi8(live, src.add(idx).cast());
            let m = _mm512_cmpge_epu8_mask(v, vpivot) & live;
            _mm_mask_storeu_epi8(
                bm.add(idx >> 3).cast(),
                low_mask(rem.div_ceil(8)) as u16,
                _mm_cvtsi64_si128(m as i64),
            );
            if RIGHT {
                _mm512_storeu_si512(r_dst.add(rc).cast(), _mm512_maskz_compress_epi8(m, v));
            }
            if LEFT {
                _mm512_storeu_si512(
                    l_dst.add(lc).cast(),
                    _mm512_maskz_compress_epi8(!m & live, v),
                );
            }
            let k = m.count_ones() as usize;
            rc += k;
            lc += rem - k;
        }
    }
    debug_assert_eq!(lc + rc, len);
    rc
}

/// Maps 64 bytes per step through a 256-entry table with two `VPERMI2B` lookups and a blend on
/// each byte's top bit. When `CHECK_FF` is `true`, returns `true` if any output byte is `0xFF`.
///
/// # Safety
/// The CPU must support the AVX-512 set this module targets, and `dst` must hold `src.len()`
/// bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi2")]
pub(super) unsafe fn map_bytes_lut_avx512<const CHECK_FF: bool>(
    src: &[u8],
    lut: &[u8; 256],
    dst: &mut [u8],
) -> bool {
    let len = src.len();
    debug_assert!(dst.len() >= len);
    // SAFETY: `lut` is 256 bytes, read as four 64-byte vectors.
    let (t0, t1, t2, t3) = unsafe {
        let p = lut.as_ptr();
        (
            _mm512_loadu_si512(p.cast()),
            _mm512_loadu_si512(p.add(64).cast()),
            _mm512_loadu_si512(p.add(128).cast()),
            _mm512_loadu_si512(p.add(192).cast()),
        )
    };
    let ff = _mm512_set1_epi8(-1);
    let mut hit = 0u64;
    let mut idx = 0usize;
    while idx < len {
        let rem = len - idx;
        let live = if rem >= 64 {
            !0u64
        } else {
            _bzhi_u64(!0, rem as u32)
        };
        // SAFETY: the masked load and store touch only the `live` bytes in bounds.
        unsafe {
            let v = _mm512_maskz_loadu_epi8(live, src.as_ptr().add(idx).cast());
            let lo = _mm512_permutex2var_epi8(t0, v, t1);
            let hi = _mm512_permutex2var_epi8(t2, v, t3);
            let r = _mm512_mask_blend_epi8(_mm512_movepi8_mask(v), lo, hi);
            if CHECK_FF {
                hit |= _mm512_cmpeq_epi8_mask(r, ff) & live;
            }
            _mm512_mask_storeu_epi8(dst.as_mut_ptr().add(idx).cast(), live, r);
        }
        idx += 64;
    }
    CHECK_FF && hit != 0
}

/// Full adder over 512 one-bit counters: returns `(carry, sum)` of `x + y + z`.
#[inline]
#[target_feature(enable = "avx512f")]
fn full_add(x: __m512i, y: __m512i, z: __m512i) -> (__m512i, __m512i) {
    let sum = _mm512_ternarylogic_epi32::<0x96>(z, y, x);
    let carry = _mm512_ternarylogic_epi32::<0x8E>(sum, y, x);
    (carry, sum)
}

/// Bit-plane transpose order for [`hist_consume_bin`].
static HIST_TP: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = ((i % 8) * 8 + i / 8) as u8;
        i += 1;
    }
    t
};

/// Counts `n` six-bit morsels in `data` into 64 `u16` counters at `hist16`.
///
/// # Safety
/// `data` must hold `n` rounded up to 64 bytes, and its first `n` bytes must be initialized.
/// This initializes the rounded tail with `0xFF`, which shifts to zero and counts nothing.
/// The 64 destination counters must be initialized and have room for these additions.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,gfni,avx512bitalg")]
unsafe fn hist_consume_bin(data: &mut [MaybeUninit<u8>], n: usize, hist16: &mut [u16]) {
    let tail = n & 63;
    let mut blocks = n.div_ceil(64);
    if tail != 0 {
        data[n..(n - tail) + 64].fill(MaybeUninit::new(0xFF));
    }
    let one = _mm512_set1_epi64(1);
    let tp = unsafe { _mm512_loadu_si512(HIST_TP.as_ptr().cast()) };
    let bitrev = _mm512_set1_epi64(0x8040_2010_0804_0201_u64 as i64);
    let mut h0 = _mm512_setzero_si512();
    let mut h1 = _mm512_setzero_si512();
    let mut w0 = _mm512_setzero_si512();
    let mut w1 = _mm512_setzero_si512();
    let mut w2 = _mm512_setzero_si512();
    let mut p = data.as_ptr().cast::<u8>();
    // SAFETY: The caller initialized the first `n` bytes; the fill above initializes
    // the rounded tail. Every load is within that initialized prefix.
    unsafe {
        while blocks > 0 {
            let m = blocks.min(31);
            blocks -= m;
            let mut w = _mm512_setzero_si512();
            for _ in 0..m {
                let ld = |o: usize| {
                    _mm512_sllv_epi64(one, _mm512_cvtepu8_epi64(_mm_loadu_si64(p.add(o))))
                };
                let (x0, x1, x2, x3) = (ld(0), ld(8), ld(16), ld(24));
                let (x4, x5, x6, x7) = (ld(32), ld(40), ld(48), ld(56));
                p = p.add(64);
                let (x1, x2) = full_add(x0, x1, x2);
                let (x4, x5) = full_add(x3, x4, x5);
                let (x7, nw0) = full_add(x6, x7, w0);
                let (x5, nw0) = full_add(x2, x5, nw0);
                w0 = nw0;
                let (x4, x7) = full_add(x1, x4, x7);
                let (x5, nw1) = full_add(x7, x5, w1);
                w1 = nw1;
                let (w3, nw2) = full_add(x5, x4, w2);
                w2 = nw2;
                let w3 = _mm512_permutexvar_epi8(tp, w3);
                let w3 = _mm512_gf2p8affine_epi64_epi8::<0>(bitrev, w3);
                w = _mm512_add_epi8(w, _mm512_popcnt_epi8(w3));
            }
            h0 = _mm512_add_epi16(h0, _mm512_and_si512(w, _mm512_set1_epi16(0xFF)));
            h1 = _mm512_add_epi16(h1, _mm512_srli_epi16::<8>(w));
        }
        let fold = |v: __m512i| {
            _mm512_popcnt_epi8(_mm512_gf2p8affine_epi64_epi8::<0>(
                bitrev,
                _mm512_permutexvar_epi8(tp, v),
            ))
        };
        let (w0, w1, w2) = (fold(w0), fold(w1), fold(w2));
        let w = _mm512_add_epi8(
            _mm512_add_epi8(w0, _mm512_add_epi8(w1, w1)),
            _mm512_slli_epi64::<2>(w2),
        );
        let h0 = _mm512_add_epi16(
            _mm512_slli_epi16::<3>(h0),
            _mm512_and_si512(w, _mm512_set1_epi16(0xFF)),
        );
        let h1 = _mm512_add_epi16(_mm512_slli_epi16::<3>(h1), _mm512_srli_epi16::<8>(w));
        let hp = hist16.as_mut_ptr();
        _mm512_storeu_si512(
            hp.cast(),
            _mm512_add_epi16(h0, _mm512_loadu_si512(hp.cast())),
        );
        _mm512_storeu_si512(
            hp.add(32).cast(),
            _mm512_add_epi16(h1, _mm512_loadu_si512(hp.add(32).cast())),
        );
    }
}

/// Bytes per top-two-bit bin buffer in [`histogram_avx512`].
const HIST_BIN_BYTES: usize = 16 * 1024;

/// Scratch bytes [`histogram_avx512`] needs: four bin buffers.
pub(super) const HIST_SCRATCH_BYTES: usize = 4 * HIST_BIN_BYTES;

/// Positional (bit-plane) byte histogram, adding into `counts`.
///
/// Port of Harold Aptroot's AVX-512 histogram (MIT License, Copyright (c) 2026 Harold Aptroot,
/// <https://gitlab.com/-/snippets/3745720>), as used by `pivco-huffman`'s
/// `histogram_chunk_avx512`. Bytes are split by their top two bits into four buffers with
/// `VPCOMPRESSB`, the low six bits become one-hot 64-bit lanes, and full-adder trees of
/// `VPTERNLOGD` count them 512 at a time.
///
/// # Safety
/// The CPU must support the AVX-512 set this module targets plus `GFNI` and `AVX512_BITALG`.
/// `scratch` must hold `HIST_SCRATCH_BYTES` bytes. Each initial count plus `bytes.len()`
/// must fit in `u64`; the caller handles saturating accumulation otherwise.
#[target_feature(
    enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,gfni,avx512bitalg,popcnt"
)]
pub(super) unsafe fn histogram_avx512(
    bytes: &[u8],
    counts: &mut [u64; 256],
    scratch: &mut [MaybeUninit<u8>],
) {
    let (blocks, tail) = bytes.as_chunks::<64>();
    // SAFETY: Each iterator item is a complete, readable 64-byte block.
    unsafe { histogram_blocks_avx512(blocks.iter(), counts, scratch) };
    for &b in tail {
        counts[usize::from(b)] += 1;
    }
}

/// Counts the same 192-byte slices as the stratified tree sampler without materializing a
/// contiguous sample. All slices share the histogram's bins and scratch.
///
/// # Safety
/// Every `offset` must satisfy `offset + 192 <= bytes.len()`, and `scratch` must hold
/// `HIST_SCRATCH_BYTES` bytes. Initial counts plus `192 * offsets.len()` must fit in `u64`.
/// The CPU must support the positional histogram feature set.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,avx512bitalg,gfni,popcnt")]
pub(super) unsafe fn histogram_sampled_avx512(
    bytes: &[u8],
    offsets: &[usize],
    counts: &mut [u64; 256],
    scratch: &mut [MaybeUninit<u8>],
) {
    let blocks = offsets
        .iter()
        .flat_map(|&off| bytes[off..off + 192].as_chunks::<64>().0.iter());
    // SAFETY: Every slice comprises three complete, readable blocks.
    unsafe { histogram_blocks_avx512(blocks, counts, scratch) };
}

/// Counts a probe alphabet of at most four symbols directly in equality masks. If any sampled
/// byte is outside the alphabet, returns `false` without changing `counts`.
///
/// # Safety
/// Each `offset + 192 <= bytes.len()` and `1 <= symbols.len() <= 4`; symbols are distinct.
#[target_feature(enable = "avx512f,avx512bw,popcnt")]
pub(super) unsafe fn histogram_sampled_small_avx512(
    bytes: &[u8],
    offsets: &[usize],
    symbols: &[u8],
    counts: &mut [u64; 256],
) -> bool {
    let mut values = [_mm512_setzero_si512(); 4];
    for (v, &s) in values.iter_mut().zip(symbols) {
        *v = _mm512_set1_epi8(s as i8);
    }
    let mut totals = [0u64; 4];
    for &off in offsets {
        for i in (0..192).step_by(64) {
            // SAFETY: The caller guarantees the complete 192-byte sample.
            let v = unsafe { _mm512_loadu_si512(bytes.as_ptr().add(off + i).cast()) };
            let mut seen = 0u64;
            for s in 0..symbols.len() {
                let mask = _mm512_cmpeq_epi8_mask(v, values[s]);
                seen |= mask;
                totals[s] += u64::from(mask.count_ones());
            }
            if seen != u64::MAX {
                return false;
            }
        }
    }
    counts.fill(0);
    for (&s, &n) in symbols.iter().zip(&totals) {
        counts[usize::from(s)] = n;
    }
    true
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,avx512bitalg,gfni,popcnt")]
unsafe fn histogram_blocks_avx512<'a>(
    mut blocks: impl Iterator<Item = &'a [u8; 64]>,
    counts: &mut [u64; 256],
    scratch: &mut [MaybeUninit<u8>],
) {
    debug_assert!(scratch.len() >= 4 * HIST_BIN_BYTES);
    let (bins, _) = scratch.split_at_mut(4 * HIST_BIN_BYTES);
    let (b0, rest) = bins.split_at_mut(HIST_BIN_BYTES);
    let (b1, rest) = rest.split_at_mut(HIST_BIN_BYTES);
    let (b2, b3) = rest.split_at_mut(HIST_BIN_BYTES);
    let bufs = [b0, b1, b2, b3];
    let morsel = _mm512_set1_epi64(0x2010_0102_0408_0000);
    loop {
        let mut hist16 = [0u16; 256];
        let mut cnt = [0usize; 4];
        let mut consumed = false;
        // At most 65,472 bytes per round, so the 16-bit counters cannot overflow.
        for block in blocks.by_ref().take(1023) {
            consumed = true;
            // SAFETY: `block` holds 64 initialized bytes. Before each store the cursor
            // is below HIST_BIN_BYTES - 64, so the complete 64-byte store is in bounds.
            // Every store initializes all 64 bytes, including masked-off padding; after
            // advancing by popcount, the entire prefix through the new cursor is initialized.
            // Draining consumes only this prefix, initializes its rounded tail, and resets
            // the cursor. No load depends on the initial contents of scratch.
            unsafe {
                let data = _mm512_loadu_si512(block.as_ptr().cast());
                let bit7 = _mm512_movepi8_mask(data);
                let bit6 = _mm512_movepi8_mask(_mm512_add_epi8(data, data));
                let masks = [!(bit6 | bit7), bit6 & !bit7, bit7 & !bit6, bit7 & bit6];
                let d = _mm512_gf2p8affine_epi64_epi8::<0>(data, morsel);
                // Keep each bin's cursor in a register instead of indexing four scratch
                // descriptors and spilling the masks on every 64-byte block.
                macro_rules! bin {
                    ($b:literal) => {{
                        _mm512_storeu_si512(
                            bufs[$b].as_mut_ptr().add(cnt[$b]).cast(),
                            _mm512_maskz_compress_epi8(masks[$b], d),
                        );
                        cnt[$b] += masks[$b].count_ones() as usize;
                        if cnt[$b] >= HIST_BIN_BYTES - 64 {
                            hist_consume_bin(bufs[$b], cnt[$b], &mut hist16[64 * $b..]);
                            cnt[$b] = 0;
                        }
                    }};
                }
                bin!(0);
                bin!(1);
                bin!(2);
                bin!(3);
            }
        }
        if !consumed {
            break;
        }
        for b in 0..4 {
            if cnt[b] != 0 {
                // SAFETY: Stores above initialized the entire live prefix. The buffer
                // holds its rounded tail, and the round contains fewer than 65,536 bytes.
                unsafe { hist_consume_bin(bufs[b], cnt[b], &mut hist16[64 * b..]) };
            }
        }
        // `hist16` holds each group of 64 counters as interleaved even and odd halves.
        for g in (0..256).step_by(64) {
            for j in 0..16 {
                let lo = hist16[g + 2 * j];
                let hi = hist16[g + 2 * j + 1];
                let lo2 = hist16[g + 32 + 2 * j];
                let hi2 = hist16[g + 32 + 2 * j + 1];
                counts[g + j] += u64::from(lo);
                counts[g + 16 + j] += u64::from(hi);
                counts[g + 32 + j] += u64::from(lo2);
                counts[g + 48 + j] += u64::from(hi2);
            }
        }
    }
}

/// Counts with a bounded stack frame, separate from scalar and AVX2 callers.
///
/// # Safety
/// The CPU feature and count-overflow requirements are those of [`histogram_avx512`].
#[expect(
    clippy::large_stack_arrays,
    reason = "bounded 64 KiB scratch avoids heap allocation and clearing"
)]
#[inline(never)]
#[target_feature(
    enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,gfni,avx512bitalg,popcnt"
)]
pub(super) unsafe fn histogram_stack_avx512(bytes: &[u8], counts: &mut [u64; 256]) {
    let mut scratch = [MaybeUninit::<u8>::uninit(); HIST_SCRATCH_BYTES];
    // SAFETY: The fixed array supplies the required capacity. The bin writer initializes
    // every live prefix, and hist_consume_bin initializes rounded tails before reading.
    unsafe { histogram_avx512(bytes, counts, &mut scratch) };
}

/// Samples with the same bounded stack scratch as [`histogram_stack_avx512`].
///
/// # Safety
/// The CPU feature, sample bounds and count-overflow requirements are those of
/// [`histogram_sampled_avx512`].
#[expect(
    clippy::large_stack_arrays,
    reason = "bounded 64 KiB scratch avoids heap allocation and clearing"
)]
#[inline(never)]
#[target_feature(
    enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,gfni,avx512bitalg,popcnt"
)]
pub(super) unsafe fn histogram_sampled_stack_avx512(
    bytes: &[u8],
    offsets: &[usize],
    counts: &mut [u64; 256],
) {
    let mut scratch = [MaybeUninit::<u8>::uninit(); HIST_SCRATCH_BYTES];
    // SAFETY: Scratch capacity and initialization follow the same invariant as above;
    // sample bounds, features and count headroom are guaranteed by the caller.
    unsafe { histogram_sampled_avx512(bytes, offsets, counts, &mut scratch) };
}

/// Lane order `15..=0`, to emit renormalization words from the highest lane down.
static REV16: [u32; 16] = [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0];

/// One 16-lane step of the static byte-rANS encoder: renormalizes lanes whose state reaches
/// `x_max`, writing their low words from the highest lane down to `out`, then codes `idx`.
/// Returns the number of words written.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,popcnt")]
unsafe fn rans_step16(
    st: &mut __m512i,
    idx: __m512i,
    t: &super::RansEncTables,
    rev: __m512i,
    out: *mut u16,
) -> usize {
    // SAFETY (gathers): every index is a byte, inside the 256-entry tables.
    let x_max = unsafe { _mm512_i32gather_epi32::<4>(idx, t.x_max.as_ptr().cast()) };
    let emit = _mm512_cmpge_epu32_mask(*st, x_max);
    let rev_st = _mm512_permutexvar_epi32(rev, *st);
    let words = _mm512_cvtepi32_epi16(_mm512_maskz_compress_epi32(emit.reverse_bits(), rev_st));
    // SAFETY: the caller leaves 16 words of room at `out`.
    unsafe { _mm256_storeu_si256(out.cast(), words) };
    let s = _mm512_mask_srli_epi32(*st, emit, *st, 16);
    let (freq, cum, recip_lo, recip_hi) = unsafe {
        (
            _mm512_i32gather_epi32::<4>(idx, t.freq.as_ptr().cast()),
            _mm512_i32gather_epi32::<4>(idx, t.cumfreq.as_ptr().cast()),
            _mm512_i32gather_epi64::<8>(_mm512_castsi512_si256(idx), t.recip.as_ptr().cast()),
            _mm512_i32gather_epi64::<8>(
                _mm512_extracti64x4_epi64::<1>(idx),
                t.recip.as_ptr().cast(),
            ),
        )
    };
    let q_lo = _mm512_srli_epi64::<43>(_mm512_mullo_epi64(
        _mm512_cvtepu32_epi64(_mm512_castsi512_si256(s)),
        recip_lo,
    ));
    let q_hi = _mm512_srli_epi64::<43>(_mm512_mullo_epi64(
        _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(s)),
        recip_hi,
    ));
    let q = _mm512_inserti64x4::<1>(
        _mm512_castsi256_si512(_mm512_cvtepi64_epi32(q_lo)),
        _mm512_cvtepi64_epi32(q_hi),
    );
    let rem = _mm512_sub_epi32(s, _mm512_mullo_epi32(q, freq));
    *st = _mm512_add_epi32(_mm512_add_epi32(_mm512_slli_epi32::<11>(q), cum), rem);
    emit.count_ones() as usize
}

/// 32-lane static byte-rANS encoder, 32 bitmap bytes per step with gathers for the per-byte
/// model. Stripes run last to first and lanes high to low, as in the scalar encoder.
/// Returns the number of words written to `out`.
///
/// # Safety
///
/// `out` must have room for one word per lane per stripe plus 16.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,bmi2,popcnt")]
pub(super) unsafe fn encode_byte_rans_avx512(
    bm: &[u8],
    flip: u8,
    tail_mask: u8,
    t: &super::RansEncTables,
    states: &mut [u32; 32],
    out: *mut u16,
) -> usize {
    let nbytes = bm.len();
    let rev = unsafe { _mm512_loadu_si512(REV16.as_ptr().cast()) };
    let vflip = _mm256_set1_epi8(flip as i8);
    // SAFETY: `states` is 32 `u32`s.
    let (mut lo, mut hi) = unsafe {
        (
            _mm512_loadu_si512(states.as_ptr().cast()),
            _mm512_loadu_si512(states.as_ptr().add(16).cast()),
        )
    };
    let mut written = 0usize;
    let n_stripes = nbytes.div_ceil(32);
    for stripe in (0..n_stripes).rev() {
        let base = stripe * 32;
        let live = (nbytes - base).min(32);
        let mask = _bzhi_u32(!0, live as u32);
        // SAFETY: the masked load reads `bm[base..base + live]`.
        let mut v = unsafe { _mm256_maskz_loadu_epi8(mask, bm.as_ptr().add(base).cast()) };
        v = _mm256_maskz_xor_epi32(0xFF, v, _mm256_maskz_mov_epi8(mask, vflip));
        if base + live == nbytes && tail_mask != 0xFF {
            let mut m = [0xFFu8; 32];
            m[live - 1] = tail_mask;
            // SAFETY: `m` is 32 bytes.
            v = _mm256_and_si256(v, unsafe { _mm256_loadu_si256(m.as_ptr().cast()) });
        }
        let idx_lo = _mm512_cvtepu8_epi32(_mm256_castsi256_si128(v));
        let idx_hi = _mm512_cvtepu8_epi32(_mm256_extracti128_si256::<1>(v));
        // SAFETY: each step writes at most 16 words; the caller sized `out` for that.
        unsafe {
            written += rans_step16(&mut hi, idx_hi, t, rev, out.add(written));
            written += rans_step16(&mut lo, idx_lo, t, rev, out.add(written));
        }
    }
    // SAFETY: `states` is 32 `u32`s.
    unsafe {
        _mm512_storeu_si512(states.as_mut_ptr().cast(), lo);
        _mm512_storeu_si512(states.as_mut_ptr().add(16).cast(), hi);
    }
    written
}

/// `AVX-512` `solve_slot_dp` 0/1 row sweep: for each chunk power `b` in `border` order,
/// `row[j + 2^(b-1)] = min(row[j + 2^(b-1)], row[j] + a_row[b] * dpt[b][j] + tc1)` over
/// `j in 0..=jcap - 2^(b-1)`, recording `prow[j] | (1 << (b - 1))` wherever the take wins.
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
pub(super) unsafe fn dp_sweep_row_avx512(
    row: &mut [f32],
    prow: &mut [MaybeUninit<u8>],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    a_row: &[f32; 9],
    tc1: f32,
    dpt_parity: &[f32],
    dpt_stride: usize,
) {
    debug_assert!(row.len() > jcap && prow.len() > jcap);
    let rp = row.as_mut_ptr();
    let pp = prow.as_mut_ptr().cast::<u8>();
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
                    _mm512_add_ps(values, _mm512_mul_ps(_mm512_set1_ps(a_row[b]), dp)),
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
                    _mm512_or_si512(psrc, _mm512_set1_epi32(1 << (b - 1))),
                );
                values = _mm512_mask_mov_ps(values, take, cand);
            }
            _mm512_mask_storeu_ps(rp, live, values);
            _mm_mask_storeu_epi8(pp.cast(), live, _mm512_cvtepi32_epi8(paths));
        }
        return;
    }
    // Keep medium rows in ZMM registers across chunk powers, avoiding the partial stores
    // and overlapping reloads of the memory sweep. The stride guard bounds shifted DP loads.
    if jcap < 128 && dpt_stride > jcap {
        // SAFETY: Each specialization holds all `jcap + 1` initialized values; the caller
        // bounds row/path/DP slices, and `stride > jcap` makes every shifted DP base valid.
        unsafe {
            if jcap < 32 {
                dp_sweep_registers_avx512::<2>(
                    row, prow, jcap, border, bmax, a_row, tc1, dpt_parity, dpt_stride,
                );
            } else if jcap < 64 {
                dp_sweep_registers_avx512::<4>(
                    row, prow, jcap, border, bmax, a_row, tc1, dpt_parity, dpt_stride,
                );
            } else {
                dp_sweep_registers_avx512::<8>(
                    row, prow, jcap, border, bmax, a_row, tc1, dpt_parity, dpt_stride,
                );
            }
        }
        return;
    }
    prow[..=jcap].fill(MaybeUninit::new(0));
    for &b in border {
        if b > bmax {
            continue;
        }
        let jstep = 1usize << (b - 1);
        if jcap < jstep {
            continue;
        }
        debug_assert!(dpt_parity.len() > b * dpt_stride + jcap);
        let va = _mm512_set1_ps(a_row[b]);
        let vbit = _mm_set1_epi8((1u8 << (b - 1)) as i8);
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
                let psrc = _mm_maskz_loadu_epi8(m, pp.add(start).cast());
                let cand = _mm512_add_ps(_mm512_add_ps(src, _mm512_mul_ps(va, dp)), vtc);
                // The scalar sweep skips non-finite sources. `+inf` and NaN candidates already fail
                // the compare; `-inf` needs its own mask.
                let take = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(cand, dst)
                    & _mm512_cmp_ps_mask::<_CMP_GT_OQ>(src, vneg_inf)
                    & m;
                _mm512_mask_storeu_ps(rp.add(start + jstep), take, cand);
                _mm_mask_storeu_epi8(pp.add(start + jstep).cast(), take, _mm_or_si128(psrc, vbit));
            }
            end = start;
        }
    }
}

/// `AVX-512` `solve_slot_dp` doubling transition for one destination row over triangular
/// `row_off[t]` storage: for every `jp2 in jlo..=jhi2` (in descending chunks to match the scalar
/// `.rev()` loop when `t0 + jp2 == tp`), `cost[nrow_off + jp2] = cost[row_off[t0 + jp2] + src_j] + extra`,
/// with `+inf` at `jp2 == 0` when `pp == 0 && base_odd == 1`.
///
/// # Safety
///
/// Requires `AVX512F`; every source index the scalar loop reads is initialized and in `cost`,
/// `nrow_off + jhi2 < cost.len()`, `t0 + jhi2 < row_off.len()`, and `2 * jhi2 + pp < add_b0.len()`.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn dp_double_row_avx512(
    cost: &mut [MaybeUninit<f32>],
    row_off: &[u32],
    nrow_off: usize,
    jlo: usize,
    jhi2: usize,
    t0: usize,
    pp: usize,
    base_odd: usize,
    add_b0: &[f32],
) {
    debug_assert!(
        nrow_off + jhi2 < cost.len() && t0 + jhi2 < row_off.len() && 2 * jhi2 + pp < add_b0.len()
    );
    let base = cost.as_mut_ptr().cast::<f32>();
    let iota = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    let one = _mm512_set1_epi32(1);
    let vpp = _mm512_set1_epi32(pp as i32);
    let vinf = _mm512_set1_ps(f32::INFINITY);
    let vzero = _mm512_setzero_ps();
    let sub = 1 - pp;
    let j_start = usize::from(jlo == 0 && pp == 0 && base_odd == 1);
    let j_begin = jlo.max(j_start);
    let mut end = jhi2 + 1;
    while end > j_begin {
        let start = end.saturating_sub(16).max(j_begin);
        let n = end - start;
        let valid: u16 = ((1u32 << n) - 1) as u16;
        let j = _mm512_add_epi32(_mm512_set1_epi32(start as i32), iota);
        let odd_mask: u16 = (if ((base_odd ^ start) & 1) != 0 {
            0x5555u16
        } else {
            0xAAAAu16
        }) & valid;
        let src_j = if sub != 0 {
            _mm512_mask_sub_epi32(j, odd_mask, j, one)
        } else {
            j
        };
        let k1 = _mm512_add_epi32(_mm512_add_epi32(j, j), vpp);
        // SAFETY: lanes in `valid` cover `start..end`, so `t0 + start..t0 + end` is inside
        // `row_off`, `idx` reads initialized `cost` slots, and `k1 <= 2 * jhi2 + pp < add_b0.len()`.
        unsafe {
            let ro = _mm512_maskz_loadu_epi32(valid, row_off.as_ptr().add(t0 + start).cast());
            let idx = _mm512_add_epi32(ro, src_j);
            let g = _mm512_mask_i32gather_ps::<4>(vinf, valid, idx, base.cast());
            let extra = _mm512_mask_i32gather_ps::<4>(vzero, odd_mask, k1, add_b0.as_ptr().cast());
            let val = _mm512_add_ps(g, extra);
            _mm512_mask_storeu_ps(base.add(nrow_off + start), valid, val);
        }
        end = start;
    }
    if j_start == 1 && jlo == 0 {
        cost[nrow_off] = MaybeUninit::new(f32::INFINITY);
    }
}

#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn pack_4x128(c0: __m128i, c1: __m128i, c2: __m128i, c3: __m128i) -> __m512i {
    let lo = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(c0), c1);
    let hi = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(c2), c3);
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
}

/// Fused AVX-512 (`VBMI`) decode of 128-value (`16`-lane) vertical flat blocks (`d in 2..=7`),
/// mapping 64 extracted codes per step in a single `VPERMB` (`d <= 6`) or `VPERMI2B` (`d == 7`).
///
/// # Safety
/// The CPU must support the module's AVX-512 set (`F`, `BW`, `VL`, `VBMI`), `n_v` must be a
/// multiple of `128`, `packed.len() >= (n_v * d) >> 3`, and `dst` must be valid for `n_v` byte writes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(super) unsafe fn vert_merge_avx512(
    d: u8,
    n_v: usize,
    packed: &[u8],
    c2s: &[u8; 256],
    dst: *mut u8,
) {
    let bm = packed.as_ptr();
    let cp = c2s.as_ptr();
    let blocks = n_v >> 7;
    let tab = unsafe { _mm512_loadu_si512(cp.cast()) };

    match d {
        2 => {
            let shifts = _mm512_setr_epi32(
                0,
                0,
                0,
                0,
                0x0002_0002,
                0x0002_0002,
                0x0002_0002,
                0x0002_0002,
                0x0004_0004,
                0x0004_0004,
                0x0004_0004,
                0x0004_0004,
                0x0006_0006,
                0x0006_0006,
                0x0006_0006,
                0x0006_0006,
            );
            let m03 = _mm512_set1_epi8(0x03);
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 32) };
                let o = unsafe { dst.add(b << 7) };
                let r0 = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(blk.cast()) });
                let r1 = _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(blk.add(16).cast()) });
                let v0 = _mm512_and_si512(_mm512_srlv_epi16(r0, shifts), m03);
                let v1 = _mm512_and_si512(_mm512_srlv_epi16(r1, shifts), m03);
                unsafe {
                    _mm512_storeu_si512(o.cast(), _mm512_permutexvar_epi8(v0, tab));
                    _mm512_storeu_si512(o.add(64).cast(), _mm512_permutexvar_epi8(v1, tab));
                }
            }
        }
        3 => {
            let m07 = _mm_set1_epi8(0x07);
            let m03 = _mm_set1_epi8(0x03);
            let m04 = _mm_set1_epi8(0x04);
            let m01 = _mm_set1_epi8(0x01);
            let m06 = _mm_set1_epi8(0x06);
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 48) };
                let o = unsafe { dst.add(b << 7) };
                let r0 = unsafe { _mm_loadu_si128(blk.cast()) };
                let r1 = unsafe { _mm_loadu_si128(blk.add(16).cast()) };
                let r2 = unsafe { _mm_loadu_si128(blk.add(32).cast()) };
                let c0 = _mm_and_si128(r0, m07);
                let c1 = _mm_and_si128(_mm_srli_epi16::<3>(r0), m07);
                let c2 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<6>(r0), m03),
                    _mm_and_si128(_mm_slli_epi16::<2>(r1), m04),
                );
                let c3 = _mm_and_si128(_mm_srli_epi16::<1>(r1), m07);
                let c4 = _mm_and_si128(_mm_srli_epi16::<4>(r1), m07);
                let c5 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<7>(r1), m01),
                    _mm_and_si128(_mm_slli_epi16::<1>(r2), m06),
                );
                let c6 = _mm_and_si128(_mm_srli_epi16::<2>(r2), m07);
                let c7 = _mm_and_si128(_mm_srli_epi16::<5>(r2), m07);
                unsafe {
                    _mm512_storeu_si512(
                        o.cast(),
                        _mm512_permutexvar_epi8(pack_4x128(c0, c1, c2, c3), tab),
                    );
                    _mm512_storeu_si512(
                        o.add(64).cast(),
                        _mm512_permutexvar_epi8(pack_4x128(c4, c5, c6, c7), tab),
                    );
                }
            }
        }
        4 => {
            let m0f = _mm512_set1_epi8(0x0F);
            for b in 0..blocks {
                let r = unsafe { _mm512_loadu_si512(bm.add(b * 64).cast()) };
                let o = unsafe { dst.add(b << 7) };
                let slo = _mm512_permutexvar_epi8(_mm512_and_si512(r, m0f), tab);
                let shi =
                    _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_srli_epi16::<4>(r), m0f), tab);
                let t0 = _mm512_shuffle_i32x4::<0x44>(slo, shi);
                let t1 = _mm512_shuffle_i32x4::<0xEE>(slo, shi);
                unsafe {
                    _mm512_storeu_si512(o.cast(), _mm512_shuffle_i32x4::<0xD8>(t0, t0));
                    _mm512_storeu_si512(o.add(64).cast(), _mm512_shuffle_i32x4::<0xD8>(t1, t1));
                }
            }
        }
        5 => {
            let m1f = _mm_set1_epi8(0x1F);
            let m07 = _mm_set1_epi8(0x07);
            let m18 = _mm_set1_epi8(0x18);
            let m01 = _mm_set1_epi8(0x01);
            let m1e = _mm_set1_epi8(0x1E);
            let m0f = _mm_set1_epi8(0x0F);
            let m10 = _mm_set1_epi8(0x10);
            let m03 = _mm_set1_epi8(0x03);
            let m1c = _mm_set1_epi8(0x1C);
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 80) };
                let o = unsafe { dst.add(b << 7) };
                let r0 = unsafe { _mm_loadu_si128(blk.cast()) };
                let r1 = unsafe { _mm_loadu_si128(blk.add(16).cast()) };
                let r2 = unsafe { _mm_loadu_si128(blk.add(32).cast()) };
                let r3 = unsafe { _mm_loadu_si128(blk.add(48).cast()) };
                let r4 = unsafe { _mm_loadu_si128(blk.add(64).cast()) };
                let c0 = _mm_and_si128(r0, m1f);
                let c1 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<5>(r0), m07),
                    _mm_and_si128(_mm_slli_epi16::<3>(r1), m18),
                );
                let c2 = _mm_and_si128(_mm_srli_epi16::<2>(r1), m1f);
                let c3 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<7>(r1), m01),
                    _mm_and_si128(_mm_slli_epi16::<1>(r2), m1e),
                );
                let c4 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<4>(r2), m0f),
                    _mm_and_si128(_mm_slli_epi16::<4>(r3), m10),
                );
                let c5 = _mm_and_si128(_mm_srli_epi16::<1>(r3), m1f);
                let c6 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<6>(r3), m03),
                    _mm_and_si128(_mm_slli_epi16::<2>(r4), m1c),
                );
                let c7 = _mm_and_si128(_mm_srli_epi16::<3>(r4), m1f);
                unsafe {
                    _mm512_storeu_si512(
                        o.cast(),
                        _mm512_permutexvar_epi8(pack_4x128(c0, c1, c2, c3), tab),
                    );
                    _mm512_storeu_si512(
                        o.add(64).cast(),
                        _mm512_permutexvar_epi8(pack_4x128(c4, c5, c6, c7), tab),
                    );
                }
            }
        }
        6 => {
            let m3f = _mm_set1_epi8(0x3F);
            let m03 = _mm_set1_epi8(0x03);
            let m3c = _mm_set1_epi8(0x3C);
            let m0f = _mm_set1_epi8(0x0F);
            let m30 = _mm_set1_epi8(0x30);
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 96) };
                let o = unsafe { dst.add(b << 7) };
                let r0 = unsafe { _mm_loadu_si128(blk.cast()) };
                let r1 = unsafe { _mm_loadu_si128(blk.add(16).cast()) };
                let r2 = unsafe { _mm_loadu_si128(blk.add(32).cast()) };
                let r3 = unsafe { _mm_loadu_si128(blk.add(48).cast()) };
                let r4 = unsafe { _mm_loadu_si128(blk.add(64).cast()) };
                let r5 = unsafe { _mm_loadu_si128(blk.add(80).cast()) };
                let c0 = _mm_and_si128(r0, m3f);
                let c1 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<6>(r0), m03),
                    _mm_and_si128(_mm_slli_epi16::<2>(r1), m3c),
                );
                let c2 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<4>(r1), m0f),
                    _mm_and_si128(_mm_slli_epi16::<4>(r2), m30),
                );
                let c3 = _mm_and_si128(_mm_srli_epi16::<2>(r2), m3f);
                let c4 = _mm_and_si128(r3, m3f);
                let c5 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<6>(r3), m03),
                    _mm_and_si128(_mm_slli_epi16::<2>(r4), m3c),
                );
                let c6 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<4>(r4), m0f),
                    _mm_and_si128(_mm_slli_epi16::<4>(r5), m30),
                );
                let c7 = _mm_and_si128(_mm_srli_epi16::<2>(r5), m3f);
                unsafe {
                    _mm512_storeu_si512(
                        o.cast(),
                        _mm512_permutexvar_epi8(pack_4x128(c0, c1, c2, c3), tab),
                    );
                    _mm512_storeu_si512(
                        o.add(64).cast(),
                        _mm512_permutexvar_epi8(pack_4x128(c4, c5, c6, c7), tab),
                    );
                }
            }
        }
        _ => {
            let thi = unsafe { _mm512_loadu_si512(cp.add(64).cast()) };
            let m7f = _mm_set1_epi8(0x7F);
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 112) };
                let o = unsafe { dst.add(b << 7) };
                let r0 = unsafe { _mm_loadu_si128(blk.cast()) };
                let r1 = unsafe { _mm_loadu_si128(blk.add(16).cast()) };
                let r2 = unsafe { _mm_loadu_si128(blk.add(32).cast()) };
                let r3 = unsafe { _mm_loadu_si128(blk.add(48).cast()) };
                let r4 = unsafe { _mm_loadu_si128(blk.add(64).cast()) };
                let r5 = unsafe { _mm_loadu_si128(blk.add(80).cast()) };
                let r6 = unsafe { _mm_loadu_si128(blk.add(96).cast()) };
                let c0 = _mm_and_si128(r0, m7f);
                let c1 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<7>(r0), _mm_set1_epi8(0x01)),
                    _mm_and_si128(_mm_slli_epi16::<1>(r1), _mm_set1_epi8(0x7E)),
                );
                let c2 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<6>(r1), _mm_set1_epi8(0x03)),
                    _mm_and_si128(_mm_slli_epi16::<2>(r2), _mm_set1_epi8(0x7C)),
                );
                let c3 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<5>(r2), _mm_set1_epi8(0x07)),
                    _mm_and_si128(_mm_slli_epi16::<3>(r3), _mm_set1_epi8(0x78)),
                );
                let c4 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<4>(r3), _mm_set1_epi8(0x0F)),
                    _mm_and_si128(_mm_slli_epi16::<4>(r4), _mm_set1_epi8(0x70)),
                );
                let c5 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<3>(r4), _mm_set1_epi8(0x1F)),
                    _mm_and_si128(_mm_slli_epi16::<5>(r5), _mm_set1_epi8(0x60)),
                );
                let c6 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<2>(r5), _mm_set1_epi8(0x3F)),
                    _mm_and_si128(_mm_slli_epi16::<6>(r6), _mm_set1_epi8(0x40)),
                );
                let c7 = _mm_and_si128(_mm_srli_epi16::<1>(r6), m7f);
                unsafe {
                    _mm512_storeu_si512(
                        o.cast(),
                        _mm512_permutex2var_epi8(tab, pack_4x128(c0, c1, c2, c3), thi),
                    );
                    _mm512_storeu_si512(
                        o.add(64).cast(),
                        _mm512_permutex2var_epi8(tab, pack_4x128(c4, c5, c6, c7), thi),
                    );
                }
            }
        }
    }
}

/// Fused AVX-512 (`VBMI`) decode of 512-value (`64`-lane) vertical flat blocks (`d in 2..=7`),
/// decoding 64 consecutive symbols per step with uniform shifts + `VPERMB` / `VPERMI2B`
/// (`vert512_merge_zmm` in `x86_vertical.h:234-476`).
///
/// # Safety
/// The CPU must support the module's AVX-512 set (`F`, `BW`, `VL`, `VBMI`), `n_v` must be a
/// multiple of `512`, `packed.len() >= (n_v * d) >> 3`, and `dst` must be valid for `n_v` byte writes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(super) unsafe fn vert512_merge_avx512(
    d: u8,
    n_v: usize,
    packed: &[u8],
    c2s: &[u8; 256],
    dst: *mut u8,
) {
    let bm = packed.as_ptr();
    let cp = c2s.as_ptr();
    let blocks = n_v >> 9;
    let tab = unsafe { periodic_flat_lut(cp, d) };

    match d {
        2 => {
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 128) };
                let o = unsafe { dst.add(b << 9) };
                let r0 = unsafe { _mm512_loadu_si512(blk.cast()) };
                let r1 = unsafe { _mm512_loadu_si512(blk.add(64).cast()) };
                unsafe {
                    _mm512_storeu_si512(o.cast(), _mm512_permutexvar_epi8(r0, tab));
                    _mm512_storeu_si512(
                        o.add(64).cast(),
                        _mm512_permutexvar_epi8(_mm512_srli_epi16::<2>(r0), tab),
                    );
                    _mm512_storeu_si512(
                        o.add(128).cast(),
                        _mm512_permutexvar_epi8(_mm512_srli_epi16::<4>(r0), tab),
                    );
                    _mm512_storeu_si512(
                        o.add(192).cast(),
                        _mm512_permutexvar_epi8(_mm512_srli_epi16::<6>(r0), tab),
                    );
                    _mm512_storeu_si512(o.add(256).cast(), _mm512_permutexvar_epi8(r1, tab));
                    _mm512_storeu_si512(
                        o.add(320).cast(),
                        _mm512_permutexvar_epi8(_mm512_srli_epi16::<2>(r1), tab),
                    );
                    _mm512_storeu_si512(
                        o.add(384).cast(),
                        _mm512_permutexvar_epi8(_mm512_srli_epi16::<4>(r1), tab),
                    );
                    _mm512_storeu_si512(
                        o.add(448).cast(),
                        _mm512_permutexvar_epi8(_mm512_srli_epi16::<6>(r1), tab),
                    );
                }
            }
        }
        3 => {
            let m03 = _mm512_set1_epi8(0x03);
            let m04 = _mm512_set1_epi8(0x04);
            let m01 = _mm512_set1_epi8(0x01);
            let m06 = _mm512_set1_epi8(0x06);
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 192) };
                let o = unsafe { dst.add(b << 9) };
                let r0 = unsafe { _mm512_loadu_si512(blk.cast()) };
                let r1 = unsafe { _mm512_loadu_si512(blk.add(64).cast()) };
                let r2 = unsafe { _mm512_loadu_si512(blk.add(128).cast()) };
                let v2 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<6>(r0), m03),
                    _mm512_and_si512(_mm512_slli_epi16::<2>(r1), m04),
                );
                let v5 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<7>(r1), m01),
                    _mm512_and_si512(_mm512_slli_epi16::<1>(r2), m06),
                );
                unsafe {
                    _mm512_storeu_si512(o.cast(), _mm512_permutexvar_epi8(r0, tab));
                    _mm512_storeu_si512(
                        o.add(64).cast(),
                        _mm512_permutexvar_epi8(_mm512_srli_epi16::<3>(r0), tab),
                    );
                    _mm512_storeu_si512(o.add(128).cast(), _mm512_permutexvar_epi8(v2, tab));
                    _mm512_storeu_si512(
                        o.add(192).cast(),
                        _mm512_permutexvar_epi8(_mm512_srli_epi16::<1>(r1), tab),
                    );
                    _mm512_storeu_si512(
                        o.add(256).cast(),
                        _mm512_permutexvar_epi8(_mm512_srli_epi16::<4>(r1), tab),
                    );
                    _mm512_storeu_si512(o.add(320).cast(), _mm512_permutexvar_epi8(v5, tab));
                    _mm512_storeu_si512(
                        o.add(384).cast(),
                        _mm512_permutexvar_epi8(_mm512_srli_epi16::<2>(r2), tab),
                    );
                    _mm512_storeu_si512(
                        o.add(448).cast(),
                        _mm512_permutexvar_epi8(_mm512_srli_epi16::<5>(r2), tab),
                    );
                }
            }
        }
        4 => {
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 256) };
                let o = unsafe { dst.add(b << 9) };
                let r0 = unsafe { _mm512_loadu_si512(blk.cast()) };
                let r1 = unsafe { _mm512_loadu_si512(blk.add(64).cast()) };
                let r2 = unsafe { _mm512_loadu_si512(blk.add(128).cast()) };
                let r3 = unsafe { _mm512_loadu_si512(blk.add(192).cast()) };
                unsafe {
                    _mm512_storeu_si512(o.cast(), _mm512_permutexvar_epi8(r0, tab));
                    _mm512_storeu_si512(
                        o.add(64).cast(),
                        _mm512_permutexvar_epi8(_mm512_srli_epi16::<4>(r0), tab),
                    );
                    _mm512_storeu_si512(o.add(128).cast(), _mm512_permutexvar_epi8(r1, tab));
                    _mm512_storeu_si512(
                        o.add(192).cast(),
                        _mm512_permutexvar_epi8(_mm512_srli_epi16::<4>(r1), tab),
                    );
                    _mm512_storeu_si512(o.add(256).cast(), _mm512_permutexvar_epi8(r2, tab));
                    _mm512_storeu_si512(
                        o.add(320).cast(),
                        _mm512_permutexvar_epi8(_mm512_srli_epi16::<4>(r2), tab),
                    );
                    _mm512_storeu_si512(o.add(384).cast(), _mm512_permutexvar_epi8(r3, tab));
                    _mm512_storeu_si512(
                        o.add(448).cast(),
                        _mm512_permutexvar_epi8(_mm512_srli_epi16::<4>(r3), tab),
                    );
                }
            }
        }
        5 => {
            let m07 = _mm512_set1_epi8(0x07);
            let m18 = _mm512_set1_epi8(0x18);
            let m01 = _mm512_set1_epi8(0x01);
            let m1e = _mm512_set1_epi8(0x1E);
            let m0f = _mm512_set1_epi8(0x0F);
            let m10 = _mm512_set1_epi8(0x10);
            let m03 = _mm512_set1_epi8(0x03);
            let m1c = _mm512_set1_epi8(0x1C);
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 320) };
                let o = unsafe { dst.add(b << 9) };
                let r0 = unsafe { _mm512_loadu_si512(blk.cast()) };
                let r1 = unsafe { _mm512_loadu_si512(blk.add(64).cast()) };
                let r2 = unsafe { _mm512_loadu_si512(blk.add(128).cast()) };
                let r3 = unsafe { _mm512_loadu_si512(blk.add(192).cast()) };
                let r4 = unsafe { _mm512_loadu_si512(blk.add(256).cast()) };
                let v0 = r0;
                let v1 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<5>(r0), m07),
                    _mm512_and_si512(_mm512_slli_epi16::<3>(r1), m18),
                );
                let v2 = _mm512_srli_epi16::<2>(r1);
                let v3 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<7>(r1), m01),
                    _mm512_and_si512(_mm512_slli_epi16::<1>(r2), m1e),
                );
                let v4 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<4>(r2), m0f),
                    _mm512_and_si512(_mm512_slli_epi16::<4>(r3), m10),
                );
                let v5 = _mm512_srli_epi16::<1>(r3);
                let v6 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<6>(r3), m03),
                    _mm512_and_si512(_mm512_slli_epi16::<2>(r4), m1c),
                );
                let v7 = _mm512_srli_epi16::<3>(r4);
                unsafe {
                    _mm512_storeu_si512(o.cast(), _mm512_permutexvar_epi8(v0, tab));
                    _mm512_storeu_si512(o.add(64).cast(), _mm512_permutexvar_epi8(v1, tab));
                    _mm512_storeu_si512(o.add(128).cast(), _mm512_permutexvar_epi8(v2, tab));
                    _mm512_storeu_si512(o.add(192).cast(), _mm512_permutexvar_epi8(v3, tab));
                    _mm512_storeu_si512(o.add(256).cast(), _mm512_permutexvar_epi8(v4, tab));
                    _mm512_storeu_si512(o.add(320).cast(), _mm512_permutexvar_epi8(v5, tab));
                    _mm512_storeu_si512(o.add(384).cast(), _mm512_permutexvar_epi8(v6, tab));
                    _mm512_storeu_si512(o.add(448).cast(), _mm512_permutexvar_epi8(v7, tab));
                }
            }
        }
        6 => {
            let m03 = _mm512_set1_epi8(0x03);
            let m3c = _mm512_set1_epi8(0x3C);
            let m0f = _mm512_set1_epi8(0x0F);
            let m30 = _mm512_set1_epi8(0x30);
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 384) };
                let o = unsafe { dst.add(b << 9) };
                let r0 = unsafe { _mm512_loadu_si512(blk.cast()) };
                let r1 = unsafe { _mm512_loadu_si512(blk.add(64).cast()) };
                let r2 = unsafe { _mm512_loadu_si512(blk.add(128).cast()) };
                let r3 = unsafe { _mm512_loadu_si512(blk.add(192).cast()) };
                let r4 = unsafe { _mm512_loadu_si512(blk.add(256).cast()) };
                let r5 = unsafe { _mm512_loadu_si512(blk.add(320).cast()) };
                let v0 = r0;
                let v1 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<6>(r0), m03),
                    _mm512_and_si512(_mm512_slli_epi16::<2>(r1), m3c),
                );
                let v2 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<4>(r1), m0f),
                    _mm512_and_si512(_mm512_slli_epi16::<4>(r2), m30),
                );
                let v3 = _mm512_srli_epi16::<2>(r2);
                let v4 = r3;
                let v5 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<6>(r3), m03),
                    _mm512_and_si512(_mm512_slli_epi16::<2>(r4), m3c),
                );
                let v6 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<4>(r4), m0f),
                    _mm512_and_si512(_mm512_slli_epi16::<4>(r5), m30),
                );
                let v7 = _mm512_srli_epi16::<2>(r5);
                unsafe {
                    _mm512_storeu_si512(o.cast(), _mm512_permutexvar_epi8(v0, tab));
                    _mm512_storeu_si512(o.add(64).cast(), _mm512_permutexvar_epi8(v1, tab));
                    _mm512_storeu_si512(o.add(128).cast(), _mm512_permutexvar_epi8(v2, tab));
                    _mm512_storeu_si512(o.add(192).cast(), _mm512_permutexvar_epi8(v3, tab));
                    _mm512_storeu_si512(o.add(256).cast(), _mm512_permutexvar_epi8(v4, tab));
                    _mm512_storeu_si512(o.add(320).cast(), _mm512_permutexvar_epi8(v5, tab));
                    _mm512_storeu_si512(o.add(384).cast(), _mm512_permutexvar_epi8(v6, tab));
                    _mm512_storeu_si512(o.add(448).cast(), _mm512_permutexvar_epi8(v7, tab));
                }
            }
        }
        _ => {
            let thi = unsafe { _mm512_loadu_si512(cp.add(64).cast()) };
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 448) };
                let o = unsafe { dst.add(b << 9) };
                let r0 = unsafe { _mm512_loadu_si512(blk.cast()) };
                let r1 = unsafe { _mm512_loadu_si512(blk.add(64).cast()) };
                let r2 = unsafe { _mm512_loadu_si512(blk.add(128).cast()) };
                let r3 = unsafe { _mm512_loadu_si512(blk.add(192).cast()) };
                let r4 = unsafe { _mm512_loadu_si512(blk.add(256).cast()) };
                let r5 = unsafe { _mm512_loadu_si512(blk.add(320).cast()) };
                let r6 = unsafe { _mm512_loadu_si512(blk.add(384).cast()) };
                let v0 = r0;
                let v1 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<7>(r0), _mm512_set1_epi8(0x01)),
                    _mm512_and_si512(_mm512_slli_epi16::<1>(r1), _mm512_set1_epi8(0x7E)),
                );
                let v2 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<6>(r1), _mm512_set1_epi8(0x03)),
                    _mm512_and_si512(_mm512_slli_epi16::<2>(r2), _mm512_set1_epi8(0x7C)),
                );
                let v3 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<5>(r2), _mm512_set1_epi8(0x07)),
                    _mm512_and_si512(_mm512_slli_epi16::<3>(r3), _mm512_set1_epi8(0x78)),
                );
                let c4 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<4>(r3), _mm512_set1_epi8(0x0F)),
                    _mm512_and_si512(_mm512_slli_epi16::<4>(r4), _mm512_set1_epi8(0x70)),
                );
                let v5 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<3>(r4), _mm512_set1_epi8(0x1F)),
                    _mm512_and_si512(_mm512_slli_epi16::<5>(r5), _mm512_set1_epi8(0x60)),
                );
                let v6 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<2>(r5), _mm512_set1_epi8(0x3F)),
                    _mm512_and_si512(_mm512_slli_epi16::<6>(r6), _mm512_set1_epi8(0x40)),
                );
                let v7 = _mm512_srli_epi16::<1>(r6);
                unsafe {
                    _mm512_storeu_si512(o.cast(), _mm512_permutex2var_epi8(tab, v0, thi));
                    _mm512_storeu_si512(o.add(64).cast(), _mm512_permutex2var_epi8(tab, v1, thi));
                    _mm512_storeu_si512(o.add(128).cast(), _mm512_permutex2var_epi8(tab, v2, thi));
                    _mm512_storeu_si512(o.add(192).cast(), _mm512_permutex2var_epi8(tab, v3, thi));
                    _mm512_storeu_si512(o.add(256).cast(), _mm512_permutex2var_epi8(tab, c4, thi));
                    _mm512_storeu_si512(o.add(320).cast(), _mm512_permutex2var_epi8(tab, v5, thi));
                    _mm512_storeu_si512(o.add(384).cast(), _mm512_permutex2var_epi8(tab, v6, thi));
                    _mm512_storeu_si512(o.add(448).cast(), _mm512_permutex2var_epi8(tab, v7, thi));
                }
            }
        }
    }
}

/// Packs `ranks.len()` (`128`-multiple) codes into 16-lane vertical flat blocks under AVX-512
/// without reading or pre-zeroing `out`.
///
/// # Safety
/// The CPU must support the module's AVX-512 set (`F`, `BW`, `VL`, `VBMI`), `ranks.len()` must be
/// a multiple of `128`, every `ranks[i].wrapping_sub(base_rank)` must be `< (1 << d)`, and `out`
/// must be valid for writes of `(ranks.len() * d) >> 3` bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(super) unsafe fn vert_pack_avx512(d: u8, ranks: &[u8], base_rank: u8, out: *mut u8) {
    if d == 4 {
        let basev = _mm512_set1_epi8(base_rank as i8);
        let rp = ranks.as_ptr();
        let blocks = ranks.len() >> 7;
        for b in 0..blocks {
            let r = unsafe { rp.add(b << 7) };
            let blk = unsafe { out.add(b * 64) };
            let r_lo = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.cast()) }, basev);
            let r_hi = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(64).cast()) }, basev);
            let u0 = _mm512_shuffle_i32x4::<0xD8>(r_lo, r_lo);
            let u1 = _mm512_shuffle_i32x4::<0xD8>(r_hi, r_hi);
            let even = _mm512_shuffle_i32x4::<0x44>(u0, u1);
            let odd = _mm512_shuffle_i32x4::<0xEE>(u0, u1);
            unsafe {
                _mm512_storeu_si512(
                    blk.cast(),
                    _mm512_or_si512(even, _mm512_slli_epi16::<4>(odd)),
                );
            }
        }
        return;
    }
    // SAFETY: AVX-512 implies AVX2, and all preconditions match `vert_pack_avx2`.
    unsafe { super::x86::vert_pack_avx2(d, ranks, base_rank, out) };
}

/// Packs `ranks.len()` (`512`-multiple) codes into 64-lane vertical flat blocks in full 512-bit
/// `zmm` columns without reading or pre-zeroing `out` (`vert512_pack_zmm` in
/// `x86_vertical.h:478-693`).
///
/// # Safety
/// The CPU must support the module's AVX-512 set (`F`, `BW`, `VL`, `VBMI`), `ranks.len()` must be
/// a multiple of `512`, every `ranks[i].wrapping_sub(base_rank)` must be `< (1 << d)`, and `out`
/// must be valid for writes of `(ranks.len() * d) >> 3` bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(super) unsafe fn vert512_pack_avx512(d: u8, ranks: &[u8], base_rank: u8, out: *mut u8) {
    let basev = _mm512_set1_epi8(base_rank as i8);
    let rp = ranks.as_ptr();
    let blocks = ranks.len() >> 9;

    match d {
        2 => {
            for b in 0..blocks {
                let blk = unsafe { out.add(b * 128) };
                let r = unsafe { rp.add(b << 9) };
                let v0 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.cast()) }, basev);
                let v1 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(64).cast()) }, basev);
                let v2 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(128).cast()) }, basev);
                let v3 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(192).cast()) }, basev);
                let v4 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(256).cast()) }, basev);
                let v5 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(320).cast()) }, basev);
                let v6 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(384).cast()) }, basev);
                let v7 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(448).cast()) }, basev);
                let c0 = _mm512_or_si512(
                    _mm512_or_si512(v0, _mm512_slli_epi16::<2>(v1)),
                    _mm512_or_si512(_mm512_slli_epi16::<4>(v2), _mm512_slli_epi16::<6>(v3)),
                );
                let c1 = _mm512_or_si512(
                    _mm512_or_si512(v4, _mm512_slli_epi16::<2>(v5)),
                    _mm512_or_si512(_mm512_slli_epi16::<4>(v6), _mm512_slli_epi16::<6>(v7)),
                );
                unsafe {
                    _mm512_storeu_si512(blk.cast(), c0);
                    _mm512_storeu_si512(blk.add(64).cast(), c1);
                }
            }
        }
        3 => {
            let mc0 = _mm512_set1_epi8(0xC0u8 as i8);
            let m3f = _mm512_set1_epi8(0x3F);
            let m80 = _mm512_set1_epi8(0x80u8 as i8);
            let m7f = _mm512_set1_epi8(0x7F);
            for b in 0..blocks {
                let blk = unsafe { out.add(b * 192) };
                let r = unsafe { rp.add(b << 9) };
                let v0 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.cast()) }, basev);
                let v1 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(64).cast()) }, basev);
                let v2 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(128).cast()) }, basev);
                let v3 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(192).cast()) }, basev);
                let v4 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(256).cast()) }, basev);
                let v5 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(320).cast()) }, basev);
                let v6 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(384).cast()) }, basev);
                let v7 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(448).cast()) }, basev);
                let c0 = _mm512_or_si512(
                    _mm512_or_si512(v0, _mm512_slli_epi16::<3>(v1)),
                    _mm512_and_si512(_mm512_slli_epi16::<6>(v2), mc0),
                );
                let c1 = _mm512_or_si512(
                    _mm512_or_si512(
                        _mm512_and_si512(_mm512_srli_epi16::<2>(v2), m3f),
                        _mm512_slli_epi16::<1>(v3),
                    ),
                    _mm512_or_si512(
                        _mm512_slli_epi16::<4>(v4),
                        _mm512_and_si512(_mm512_slli_epi16::<7>(v5), m80),
                    ),
                );
                let c2 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<1>(v5), m7f),
                    _mm512_or_si512(_mm512_slli_epi16::<2>(v6), _mm512_slli_epi16::<5>(v7)),
                );
                unsafe {
                    _mm512_storeu_si512(blk.cast(), c0);
                    _mm512_storeu_si512(blk.add(64).cast(), c1);
                    _mm512_storeu_si512(blk.add(128).cast(), c2);
                }
            }
        }
        4 => {
            for b in 0..blocks {
                let blk = unsafe { out.add(b * 256) };
                let r = unsafe { rp.add(b << 9) };
                let v0 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.cast()) }, basev);
                let v1 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(64).cast()) }, basev);
                let v2 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(128).cast()) }, basev);
                let v3 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(192).cast()) }, basev);
                let v4 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(256).cast()) }, basev);
                let v5 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(320).cast()) }, basev);
                let v6 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(384).cast()) }, basev);
                let v7 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(448).cast()) }, basev);
                unsafe {
                    _mm512_storeu_si512(
                        blk.cast(),
                        _mm512_or_si512(v0, _mm512_slli_epi16::<4>(v1)),
                    );
                    _mm512_storeu_si512(
                        blk.add(64).cast(),
                        _mm512_or_si512(v2, _mm512_slli_epi16::<4>(v3)),
                    );
                    _mm512_storeu_si512(
                        blk.add(128).cast(),
                        _mm512_or_si512(v4, _mm512_slli_epi16::<4>(v5)),
                    );
                    _mm512_storeu_si512(
                        blk.add(192).cast(),
                        _mm512_or_si512(v6, _mm512_slli_epi16::<4>(v7)),
                    );
                }
            }
        }
        5 => {
            let me0 = _mm512_set1_epi8(0xE0u8 as i8);
            let m1f = _mm512_set1_epi8(0x1F);
            let m80 = _mm512_set1_epi8(0x80u8 as i8);
            let m7f = _mm512_set1_epi8(0x7F);
            let mf0 = _mm512_set1_epi8(0xF0u8 as i8);
            let m0f = _mm512_set1_epi8(0x0F);
            let mc0 = _mm512_set1_epi8(0xC0u8 as i8);
            let m3f = _mm512_set1_epi8(0x3F);
            for b in 0..blocks {
                let blk = unsafe { out.add(b * 320) };
                let r = unsafe { rp.add(b << 9) };
                let v0 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.cast()) }, basev);
                let v1 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(64).cast()) }, basev);
                let v2 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(128).cast()) }, basev);
                let v3 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(192).cast()) }, basev);
                let v4 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(256).cast()) }, basev);
                let v5 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(320).cast()) }, basev);
                let v6 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(384).cast()) }, basev);
                let v7 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(448).cast()) }, basev);
                let c0 = _mm512_or_si512(v0, _mm512_and_si512(_mm512_slli_epi16::<5>(v1), me0));
                let c1 = _mm512_or_si512(
                    _mm512_or_si512(
                        _mm512_and_si512(_mm512_srli_epi16::<3>(v1), m1f),
                        _mm512_slli_epi16::<2>(v2),
                    ),
                    _mm512_and_si512(_mm512_slli_epi16::<7>(v3), m80),
                );
                let c2 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<1>(v3), m7f),
                    _mm512_and_si512(_mm512_slli_epi16::<4>(v4), mf0),
                );
                let c3 = _mm512_or_si512(
                    _mm512_or_si512(
                        _mm512_and_si512(_mm512_srli_epi16::<4>(v4), m0f),
                        _mm512_slli_epi16::<1>(v5),
                    ),
                    _mm512_and_si512(_mm512_slli_epi16::<6>(v6), mc0),
                );
                let c4 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<2>(v6), m3f),
                    _mm512_slli_epi16::<3>(v7),
                );
                unsafe {
                    _mm512_storeu_si512(blk.cast(), c0);
                    _mm512_storeu_si512(blk.add(64).cast(), c1);
                    _mm512_storeu_si512(blk.add(128).cast(), c2);
                    _mm512_storeu_si512(blk.add(192).cast(), c3);
                    _mm512_storeu_si512(blk.add(256).cast(), c4);
                }
            }
        }
        6 => {
            let mc0 = _mm512_set1_epi8(0xC0u8 as i8);
            let m3f = _mm512_set1_epi8(0x3F);
            let mf0 = _mm512_set1_epi8(0xF0u8 as i8);
            let m0f = _mm512_set1_epi8(0x0F);
            for b in 0..blocks {
                let blk = unsafe { out.add(b * 384) };
                let r = unsafe { rp.add(b << 9) };
                let v0 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.cast()) }, basev);
                let v1 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(64).cast()) }, basev);
                let v2 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(128).cast()) }, basev);
                let v3 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(192).cast()) }, basev);
                let v4 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(256).cast()) }, basev);
                let v5 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(320).cast()) }, basev);
                let v6 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(384).cast()) }, basev);
                let v7 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(448).cast()) }, basev);
                let c0 = _mm512_or_si512(v0, _mm512_and_si512(_mm512_slli_epi16::<6>(v1), mc0));
                let c1 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<2>(v1), m3f),
                    _mm512_and_si512(_mm512_slli_epi16::<4>(v2), mf0),
                );
                let c2 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<4>(v2), m0f),
                    _mm512_slli_epi16::<2>(v3),
                );
                let c3 = _mm512_or_si512(v4, _mm512_and_si512(_mm512_slli_epi16::<6>(v5), mc0));
                let c4 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<2>(v5), m3f),
                    _mm512_and_si512(_mm512_slli_epi16::<4>(v6), mf0),
                );
                let c5 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<4>(v6), m0f),
                    _mm512_slli_epi16::<2>(v7),
                );
                unsafe {
                    _mm512_storeu_si512(blk.cast(), c0);
                    _mm512_storeu_si512(blk.add(64).cast(), c1);
                    _mm512_storeu_si512(blk.add(128).cast(), c2);
                    _mm512_storeu_si512(blk.add(192).cast(), c3);
                    _mm512_storeu_si512(blk.add(256).cast(), c4);
                    _mm512_storeu_si512(blk.add(320).cast(), c5);
                }
            }
        }
        _ => {
            for b in 0..blocks {
                let blk = unsafe { out.add(b * 448) };
                let r = unsafe { rp.add(b << 9) };
                let v0 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.cast()) }, basev);
                let v1 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(64).cast()) }, basev);
                let v2 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(128).cast()) }, basev);
                let v3 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(192).cast()) }, basev);
                let v4 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(256).cast()) }, basev);
                let v5 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(320).cast()) }, basev);
                let v6 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(384).cast()) }, basev);
                let v7 = _mm512_sub_epi8(unsafe { _mm512_loadu_si512(r.add(448).cast()) }, basev);
                let c0 = _mm512_or_si512(
                    v0,
                    _mm512_and_si512(_mm512_slli_epi16::<7>(v1), _mm512_set1_epi8(0x80u8 as i8)),
                );
                let c1 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<1>(v1), _mm512_set1_epi8(0x7F)),
                    _mm512_and_si512(_mm512_slli_epi16::<6>(v2), _mm512_set1_epi8(0xC0u8 as i8)),
                );
                let c2 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<2>(v2), _mm512_set1_epi8(0x3F)),
                    _mm512_and_si512(_mm512_slli_epi16::<5>(v3), _mm512_set1_epi8(0xE0u8 as i8)),
                );
                let c3 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<3>(v3), _mm512_set1_epi8(0x1F)),
                    _mm512_and_si512(_mm512_slli_epi16::<4>(v4), _mm512_set1_epi8(0xF0u8 as i8)),
                );
                let c4 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<4>(v4), _mm512_set1_epi8(0x0F)),
                    _mm512_and_si512(_mm512_slli_epi16::<3>(v5), _mm512_set1_epi8(0xF8u8 as i8)),
                );
                let c5 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<5>(v5), _mm512_set1_epi8(0x07)),
                    _mm512_and_si512(_mm512_slli_epi16::<2>(v6), _mm512_set1_epi8(0xFCu8 as i8)),
                );
                let c6 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<6>(v6), _mm512_set1_epi8(0x03)),
                    _mm512_slli_epi16::<1>(v7),
                );
                unsafe {
                    _mm512_storeu_si512(blk.cast(), c0);
                    _mm512_storeu_si512(blk.add(64).cast(), c1);
                    _mm512_storeu_si512(blk.add(128).cast(), c2);
                    _mm512_storeu_si512(blk.add(192).cast(), c3);
                    _mm512_storeu_si512(blk.add(256).cast(), c4);
                    _mm512_storeu_si512(blk.add(320).cast(), c5);
                    _mm512_storeu_si512(blk.add(384).cast(), c6);
                }
            }
        }
    }
}

/// Packs `src[i] == target_sym` into LSB-first bitmap `bm_out[..src.len().div_ceil(8)]`, clearing
/// trailing bits past `src.len()`, and returns the number of matching bytes.
///
/// # Safety
/// The CPU must support `AVX512F+BW`, `BMI2`, and `POPCNT`, and `bm_out.len() >= src.len().div_ceil(8)`.
#[target_feature(enable = "avx512f,avx512bw,bmi2,popcnt")]
pub(super) unsafe fn pack_eq_bytes_avx512(src: &[u8], target_sym: u8, bm_out: &mut [u8]) -> usize {
    let len = src.len();
    debug_assert!(bm_out.len() >= len.div_ceil(8));
    let vt = _mm512_set1_epi8(target_sym as i8);
    let sp = src.as_ptr();
    let bp = bm_out.as_mut_ptr();
    let mut idx = 0usize;
    let mut rc = 0usize;
    while idx + 64 <= len {
        // SAFETY: `idx + 64 <= len` bounds both the 64-byte load and the 8-byte bitmap store.
        unsafe {
            let v = _mm512_loadu_si512(sp.add(idx).cast());
            let m = _mm512_cmpeq_epi8_mask(v, vt);
            core::ptr::write_unaligned(bp.add(idx >> 3).cast::<u64>(), m.to_le());
            rc += m.count_ones() as usize;
        }
        idx += 64;
    }
    if idx < len {
        let rem = len - idx;
        let live = _bzhi_u64(!0, rem as u32);
        // SAFETY: Masked load reads only `rem` bytes; copy writes only `rem.div_ceil(8)` bytes.
        unsafe {
            let v = _mm512_maskz_loadu_epi8(live, sp.add(idx).cast());
            let m = _mm512_cmpeq_epi8_mask(v, vt) & live;
            let bytes = m.to_le_bytes();
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), bp.add(idx >> 3), rem.div_ceil(8));
            rc += m.count_ones() as usize;
        }
    }
    rc
}

/// Direct packed predicate result using the baseline AVX-512 byte comparison instructions.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn byte_predicate_mask64_avx512<const LT: bool>(src: &[u8], target: u8) -> u64 {
    use core::arch::x86_64::_mm512_cmplt_epu8_mask;
    // SAFETY: Caller provides 64 readable bytes.
    let v = unsafe { _mm512_loadu_si512(src.as_ptr().cast()) };
    let vt = _mm512_set1_epi8(target as i8);
    if LT {
        _mm512_cmplt_epu8_mask(v, vt)
    } else {
        _mm512_cmpeq_epi8_mask(v, vt)
    }
}

/// Packs complete groups using one byte-compare mask per 64 input bytes.
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn byte_predicate_words_avx512<const LT: bool>(
    src: &[u8],
    target: u8,
    invert: bool,
    out: &mut [core::mem::MaybeUninit<u8>],
) {
    let xor = if invert { !0u64 } else { 0 };
    let mut idx = 0;
    while idx + 64 <= src.len() {
        // SAFETY: Caller guarantees output space for every complete input group.
        unsafe {
            let mask = byte_predicate_mask64_avx512::<LT>(&src[idx..idx + 64], target) ^ xor;
            out.as_mut_ptr()
                .add(idx / 8)
                .cast::<u64>()
                .write_unaligned(mask.to_le());
        }
        idx += 64;
    }
}

/// Bounded AVX-512 LUT map exploiting `max_sym < 64` (single `VPERMB`) or `max_sym < 128`
/// (single `VPERMI2B`). When `CHECK_FF` is `true`, bytes `> max_sym` are forced to `0xFF` and
/// returns `true` iff any output byte is `0xFF`.
///
/// # Safety
/// The CPU must support `AVX512F+BW+VL+VBMI` and `BMI2`, `dst` must hold `src.len()` bytes, and
/// when `CHECK_FF` is `true`, `lut[usize::from(max_sym) + 1..]` must all be `0xFF`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi2")]
pub(super) unsafe fn map_bytes_lut_bounded_avx512<const CHECK_FF: bool>(
    src: &[u8],
    lut: &[u8; 256],
    max_sym: u8,
    dst: &mut [u8],
) -> bool {
    let len = src.len();
    debug_assert!(dst.len() >= len);
    if max_sym >= 128 {
        // SAFETY: Same preconditions as `map_bytes_lut_avx512`.
        return unsafe { map_bytes_lut_avx512::<CHECK_FF>(src, lut, dst) };
    }
    let ff = _mm512_set1_epi8(-1);
    let mut hit = 0u64;
    let mut idx = 0usize;
    if max_sym < 64 {
        // SAFETY: `lut` has 256 bytes.
        let t0 = unsafe { _mm512_loadu_si512(lut.as_ptr().cast()) };
        let c64 = _mm512_set1_epi8(64);
        while idx + 64 <= len {
            // SAFETY: `idx + 64 <= len` for both `src` and `dst`.
            unsafe {
                let v = _mm512_loadu_si512(src.as_ptr().add(idx).cast());
                let mut r = _mm512_permutexvar_epi8(v, t0);
                if CHECK_FF {
                    let oob = _mm512_cmpge_epu8_mask(v, c64);
                    r = _mm512_mask_blend_epi8(oob, r, ff);
                    hit |= _mm512_cmpeq_epi8_mask(r, ff);
                }
                _mm512_storeu_si512(dst.as_mut_ptr().add(idx).cast(), r);
            }
            idx += 64;
        }
        if idx < len {
            let live = _bzhi_u64(!0, (len - idx) as u32);
            // SAFETY: Masked load/store touch only `live` bytes in bounds.
            unsafe {
                let v = _mm512_maskz_loadu_epi8(live, src.as_ptr().add(idx).cast());
                let mut r = _mm512_permutexvar_epi8(v, t0);
                if CHECK_FF {
                    let oob = _mm512_cmpge_epu8_mask(v, c64);
                    r = _mm512_mask_blend_epi8(oob, r, ff);
                    hit |= _mm512_cmpeq_epi8_mask(r, ff) & live;
                }
                _mm512_mask_storeu_epi8(dst.as_mut_ptr().add(idx).cast(), live, r);
            }
        }
    } else {
        // SAFETY: `lut` has 256 bytes.
        let (t0, t1) = unsafe {
            (
                _mm512_loadu_si512(lut.as_ptr().cast()),
                _mm512_loadu_si512(lut.as_ptr().add(64).cast()),
            )
        };
        while idx + 64 <= len {
            // SAFETY: `idx + 64 <= len` for both `src` and `dst`.
            unsafe {
                let v = _mm512_loadu_si512(src.as_ptr().add(idx).cast());
                let mut r = _mm512_permutex2var_epi8(t0, v, t1);
                if CHECK_FF {
                    let oob = _mm512_movepi8_mask(v);
                    r = _mm512_mask_blend_epi8(oob, r, ff);
                    hit |= _mm512_cmpeq_epi8_mask(r, ff);
                }
                _mm512_storeu_si512(dst.as_mut_ptr().add(idx).cast(), r);
            }
            idx += 64;
        }
        if idx < len {
            let live = _bzhi_u64(!0, (len - idx) as u32);
            // SAFETY: Masked load/store touch only `live` bytes in bounds.
            unsafe {
                let v = _mm512_maskz_loadu_epi8(live, src.as_ptr().add(idx).cast());
                let mut r = _mm512_permutex2var_epi8(t0, v, t1);
                if CHECK_FF {
                    let oob = _mm512_movepi8_mask(v);
                    r = _mm512_mask_blend_epi8(oob, r, ff);
                    hit |= _mm512_cmpeq_epi8_mask(r, ff) & live;
                }
                _mm512_mask_storeu_epi8(dst.as_mut_ptr().add(idx).cast(), live, r);
            }
        }
    }
    CHECK_FF && hit != 0
}

/// Counts exact occurrences `[c0, c1, c2, c3]` of `(00, 01, 10, 11)` in the first `k` bits of
/// `(plane0, plane1)`, 512 elements per `VPOPCNTQ` step.
///
/// # Safety
/// `plane0` and `plane1` each hold at least `k.div_ceil(8)` bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vpopcntdq,bmi2")]
pub(super) unsafe fn quad_counts_avx512(plane0: &[u8], plane1: &[u8], k: usize) -> [usize; 4] {
    let full_bytes = k >> 3;
    let p0 = plane0.as_ptr();
    let p1 = plane1.as_ptr();
    let mut a0 = _mm512_setzero_si512();
    let mut a1 = _mm512_setzero_si512();
    let mut a3 = _mm512_setzero_si512();
    let mut i = 0usize;
    while i + 64 <= full_bytes {
        // SAFETY: `i + 64 <= full_bytes <= plane0.len(), plane1.len()`.
        unsafe {
            let v0 = _mm512_loadu_si512(p0.add(i).cast());
            let v1 = _mm512_loadu_si512(p1.add(i).cast());
            a0 = _mm512_add_epi64(a0, _mm512_popcnt_epi64(v0));
            a1 = _mm512_add_epi64(a1, _mm512_popcnt_epi64(v1));
            a3 = _mm512_add_epi64(a3, _mm512_popcnt_epi64(_mm512_and_si512(v0, v1)));
        }
        i += 64;
    }
    if i < full_bytes {
        let lm = low_mask(full_bytes - i);
        // SAFETY: Masked loads read only `plane0[i..full_bytes]` and `plane1[i..full_bytes]`.
        unsafe {
            let v0 = _mm512_maskz_loadu_epi8(lm, p0.add(i).cast());
            let v1 = _mm512_maskz_loadu_epi8(lm, p1.add(i).cast());
            a0 = _mm512_add_epi64(a0, _mm512_popcnt_epi64(v0));
            a1 = _mm512_add_epi64(a1, _mm512_popcnt_epi64(v1));
            a3 = _mm512_add_epi64(a3, _mm512_popcnt_epi64(_mm512_and_si512(v0, v1)));
        }
    }
    let mut s_p0 = _mm512_reduce_add_epi64(a0) as usize;
    let mut s_p1 = _mm512_reduce_add_epi64(a1) as usize;
    let mut s_3 = _mm512_reduce_add_epi64(a3) as usize;
    let partial = k & 7;
    if partial != 0 {
        let mask = (1u8 << partial) - 1;
        let b0 = plane0[full_bytes] & mask;
        let b1 = plane1[full_bytes] & mask;
        s_p0 += b0.count_ones() as usize;
        s_p1 += b1.count_ones() as usize;
        s_3 += (b0 & b1).count_ones() as usize;
    }
    let c3 = s_3;
    let c2 = s_p0 - s_3;
    let c1 = s_p1 - s_3;
    let c0 = k - (s_p0 + s_p1 - s_3);
    [c0, c1, c2, c3]
}

/// `VPEXPANDB` 4-way (`RawQuad`) bottom-up merge: 64 symbols per step, blending any leaf quadrants
/// and expanding active vector streams with `VPEXPANDB`.
///
/// # Safety
/// Same bounds and raw-pointer provenance invariants as `merge_quad_raw`.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,popcnt,bmi2")]
pub(super) unsafe fn merge_quad_avx512(
    plane0: &[u8],
    plane1: &[u8],
    k: usize,
    vec_mask: u8,
    leaf_c2s: [u8; 4],
    streams: [*const u8; 4],
    caps: [usize; 4],
    out_ptr: *mut u8,
) -> [usize; 4] {
    macro_rules! run {
        ($mask:literal) => {{
            // SAFETY: Forward the caller's bounds and this arm's exact vector mask.
            unsafe {
                merge_quad_avx512_inner::<$mask>(
                    plane0, plane1, k, vec_mask, leaf_c2s, streams, caps, out_ptr,
                )
            }
        }};
    }
    if k >= 256 && matches!(vec_mask, 5 | 6 | 9 | 10) {
        // This shape has one active stream and one constant leaf in each parent half.
        return unsafe {
            merge_quad_pair_avx512(
                plane0, plane1, k, vec_mask, leaf_c2s, streams, caps, out_ptr,
            )
        };
    }
    match vec_mask {
        0 => run!(0),
        1 => run!(1),
        2 => run!(2),
        4 => run!(4),
        8 => run!(8),
        _ => run!(255),
    }
}

/// Merge one vector child per parent half with one constant-leaf blend.
/// Only the two active cursors and plane0 total need running population counts.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,popcnt,bmi2")]
#[inline(never)]
unsafe fn merge_quad_pair_avx512(
    plane0: &[u8],
    plane1: &[u8],
    k: usize,
    vec_mask: u8,
    leaf_c2s: [u8; 4],
    streams: [*const u8; 4],
    caps: [usize; 4],
    out_ptr: *mut u8,
) -> [usize; 4] {
    let left = (vec_mask & 3).trailing_zeros() as usize;
    let right = (vec_mask & 0b1100).trailing_zeros() as usize;
    let mut lc = 0usize;
    let mut rc = 0usize;
    let mut ones_a = 0usize;
    let mut idx = 0usize;

    let flip_l = if left & 1 == 0 { u64::MAX } else { 0 };
    let flip_r = if right & 1 == 0 { u64::MAX } else { 0 };
    let left_leaf = _mm512_set1_epi8(leaf_c2s[left ^ 1] as i8);
    let right_leaf = _mm512_set1_epi8(leaf_c2s[right ^ 1] as i8);
    macro_rules! group {
        ($g:literal) => {{
            let a = bm_word(plane0.as_ptr(), idx + 64 * $g);
            let b = bm_word(plane1.as_ptr(), idx + 64 * $g);
            let ml = !a & (b ^ flip_l);
            let mr = a & (b ^ flip_r);
            let vl = _mm512_loadu_si512(streams[left].add(lc).cast());
            let vr = _mm512_loadu_si512(streams[right].add(rc).cast());
            let base = _mm512_mask_blend_epi8(a, left_leaf, right_leaf);
            let result = _mm512_mask_expand_epi8(_mm512_mask_expand_epi8(base, ml, vl), mr, vr);
            lc += ml.count_ones() as usize;
            rc += mr.count_ones() as usize;
            ones_a += a.count_ones() as usize;
            result
        }};
    }
    while idx + 128 <= k && lc + 128 <= caps[left] && rc + 128 <= caps[right] {
        // Bound both complete source-load groups and finish every load before either store.
        unsafe {
            let a = group!(0);
            let b = group!(1);
            _mm512_storeu_si512(out_ptr.add(idx).cast(), a);
            _mm512_storeu_si512(out_ptr.add(idx + 64).cast(), b);
        }
        idx += 128;
    }

    let mut counts = [0usize; 4];
    counts[left] = lc;
    counts[right] = rc;
    counts[left ^ 1] = idx - ones_a - lc;
    counts[right ^ 1] = ones_a - rc;
    if idx < k {
        let mut tail_streams = streams;
        let mut tail_caps = caps;
        for q in [left, right] {
            // The paired guard bounds all consumed source prefixes.
            tail_streams[q] = unsafe { streams[q].add(counts[q]) };
            tail_caps[q] -= counts[q];
        }
        // Continue with the unchanged capacity-clamped generic kernel.
        let tail = unsafe {
            merge_quad_avx512_inner::<255>(
                &plane0[idx / 8..],
                &plane1[idx / 8..],
                k - idx,
                vec_mask,
                leaf_c2s,
                tail_streams,
                tail_caps,
                out_ptr.add(idx),
            )
        };
        for q in 0..4 {
            counts[q] += tail[q];
        }
    }
    counts
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,popcnt,bmi2")]
#[expect(clippy::too_many_arguments)]
unsafe fn merge_quad_avx512_inner<const MASK: u8>(
    plane0: &[u8],
    plane1: &[u8],
    k: usize,
    vec_mask: u8,
    leaf_c2s: [u8; 4],
    streams: [*const u8; 4],
    caps: [usize; 4],
    out_ptr: *mut u8,
) -> [usize; 4] {
    let vec_mask = if MASK == 255 { vec_mask } else { MASK };
    let p0 = plane0.as_ptr();
    let p1 = plane1.as_ptr();
    let vl = [
        _mm512_set1_epi8(leaf_c2s[0] as i8),
        _mm512_set1_epi8(leaf_c2s[1] as i8),
        _mm512_set1_epi8(leaf_c2s[2] as i8),
        _mm512_set1_epi8(leaf_c2s[3] as i8),
    ];
    let v0_active = (vec_mask & 1) != 0;
    let v1_active = (vec_mask & 2) != 0;
    let v2_active = (vec_mask & 4) != 0;
    let v3_active = (vec_mask & 8) != 0;
    let mut counts = [0usize; 4];
    let mut idx = 0usize;

    // SAFETY: The paired loop bounds 128 outputs and source bytes, then the single
    // loop bounds 64. Every paired source load precedes both potentially overlapping
    // stores. Tail loads are masked to the remaining initialized child bytes.
    unsafe {
        if matches!(MASK, 1 | 2 | 4 | 8) {
            let active = MASK.trailing_zeros() as usize;
            // Leaf quadrants need final counts, not running stream cursors.
            let mut ones_a = 0usize;
            let mut ones_b = 0usize;
            macro_rules! group {
                ($g:literal) => {{
                    let a = bm_word(p0, idx + $g * 64);
                    let b = bm_word(p1, idx + $g * 64);
                    let masks = [!a & !b, !a & b, a & !b, a & b];
                    let b0 = if active & 2 == 0 { !a } else { a };
                    let b1 = if active & 1 == 0 { !b } else { b };
                    let base = _mm512_mask_blend_epi8(
                        b1,
                        _mm512_mask_blend_epi8(b0, vl[active ^ 3], vl[active ^ 1]),
                        vl[active ^ 2],
                    );
                    let v = _mm512_loadu_si512(streams[active].add(counts[active]).cast());
                    let result = _mm512_mask_expand_epi8(base, masks[active], v);
                    counts[active] += masks[active].count_ones() as usize;
                    ones_a += a.count_ones() as usize;
                    ones_b += b.count_ones() as usize;
                    result
                }};
            }
            while idx + 128 <= k && counts[active] + 128 <= caps[active] {
                let a = group!(0);
                let b = group!(1);
                _mm512_storeu_si512(out_ptr.add(idx).cast(), a);
                _mm512_storeu_si512(out_ptr.add(idx + 64).cast(), b);
                idx += 128;
            }
            // Recover all quadrant counts before the bounded short/tail loops.
            // The grouped sum also stays nonnegative when both planes contain ones.
            let both = match active {
                0 => counts[active] + ones_a + ones_b - idx,
                1 => ones_b - counts[active],
                2 => ones_a - counts[active],
                _ => counts[active],
            };
            let first = ones_b - both;
            let second = ones_a - both;
            counts = [idx - (first + second + both), first, second, both];
        }
        while idx + 64 <= k {
            if (v0_active && counts[0] + 64 > caps[0])
                || (v1_active && counts[1] + 64 > caps[1])
                || (v2_active && counts[2] + 64 > caps[2])
                || (v3_active && counts[3] + 64 > caps[3])
            {
                break;
            }
            let m0 = bm_word(p0, idx);
            let m1 = bm_word(p1, idx);
            let mq = [!m0 & !m1, !m0 & m1, m0 & !m1, m0 & m1];
            // The one-vector slot is overwritten by expand, so its provisional
            // value is free. Two blends suffice for the other three leaf symbols.
            let mut acc = if matches!(MASK, 1 | 2 | 4 | 8) {
                let q = MASK.trailing_zeros() as usize;
                let b0 = if q & 2 == 0 { !m0 } else { m0 };
                let b1 = if q & 1 == 0 { !m1 } else { m1 };
                _mm512_mask_blend_epi8(
                    b1,
                    _mm512_mask_blend_epi8(b0, vl[q ^ 3], vl[q ^ 1]),
                    vl[q ^ 2],
                )
            } else if vec_mask == 0x0F {
                _mm512_setzero_si512()
            } else {
                let v01 = _mm512_mask_blend_epi8(m1, vl[0], vl[1]);
                let v23 = _mm512_mask_blend_epi8(m1, vl[2], vl[3]);
                _mm512_mask_blend_epi8(m0, v01, v23)
            };
            if v0_active {
                let v = _mm512_loadu_si512(streams[0].add(counts[0]).cast());
                acc = _mm512_mask_expand_epi8(acc, mq[0], v);
            }
            if v1_active {
                let v = _mm512_loadu_si512(streams[1].add(counts[1]).cast());
                acc = _mm512_mask_expand_epi8(acc, mq[1], v);
            }
            if v2_active {
                let v = _mm512_loadu_si512(streams[2].add(counts[2]).cast());
                acc = _mm512_mask_expand_epi8(acc, mq[2], v);
            }
            if v3_active {
                let v = _mm512_loadu_si512(streams[3].add(counts[3]).cast());
                acc = _mm512_mask_expand_epi8(acc, mq[3], v);
            }
            _mm512_storeu_si512(out_ptr.add(idx).cast(), acc);
            counts[0] += mq[0].count_ones() as usize;
            counts[1] += mq[1].count_ones() as usize;
            counts[2] += mq[2].count_ones() as usize;
            counts[3] += mq[3].count_ones() as usize;
            idx += 64;
        }

        while idx < k {
            let (m0, valid) = bm_step(p0, idx, k);
            let (m1, _) = bm_step(p1, idx, k);
            let mq = [
                !m0 & !m1 & valid,
                !m0 & m1 & valid,
                m0 & !m1 & valid,
                m0 & m1 & valid,
            ];
            let mut acc = if matches!(MASK, 1 | 2 | 4 | 8) {
                let q = MASK.trailing_zeros() as usize;
                let b0 = if q & 2 == 0 { !m0 } else { m0 };
                let b1 = if q & 1 == 0 { !m1 } else { m1 };
                _mm512_mask_blend_epi8(
                    b1,
                    _mm512_mask_blend_epi8(b0, vl[q ^ 3], vl[q ^ 1]),
                    vl[q ^ 2],
                )
            } else if vec_mask == 0x0F {
                _mm512_setzero_si512()
            } else {
                let v01 = _mm512_mask_blend_epi8(m1, vl[0], vl[1]);
                let v23 = _mm512_mask_blend_epi8(m1, vl[2], vl[3]);
                _mm512_mask_blend_epi8(m0, v01, v23)
            };
            for q in 0..4 {
                let pop = mq[q].count_ones() as usize;
                if ((vec_mask >> q) & 1) != 0 {
                    let avail = caps[q].saturating_sub(counts[q]).min(pop);
                    let v = _mm512_maskz_loadu_epi8(
                        low_mask(avail),
                        streams[q].wrapping_add(counts[q].min(caps[q])).cast(),
                    );
                    acc = _mm512_mask_expand_epi8(acc, mq[q], v);
                }
                counts[q] += pop;
            }
            _mm512_mask_storeu_epi8(out_ptr.add(idx).cast(), valid, acc);
            idx += 64;
        }
    }
    counts
}

/// 1-pass AVX-512 4-way (`RawQuad`) partition: 64 ranks per step with `VPCOMPRESSB`.
///
/// # Safety
/// The CPU must support the module's AVX-512 set, `plane0_out`/`plane1_out` must hold
/// `ranks.len().div_ceil(8)` bytes, and every active `out_ptrs[q]` must hold
/// `ranks.len() + PARTITION_SLACK` writable bytes.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi2,popcnt")]
pub(super) unsafe fn part_quad_avx512(
    ranks: &[u8],
    piv_l: u8,
    piv_p: u8,
    piv_r: u8,
    plane0_out: &mut [u8],
    plane1_out: &mut [u8],
    emit_mask: u8,
    out_ptrs: [*mut u8; 4],
) -> [usize; 4] {
    let len = ranks.len();
    debug_assert!(plane0_out.len() >= len.div_ceil(8) && plane1_out.len() >= len.div_ceil(8));
    let rp = ranks.as_ptr();
    let p0 = plane0_out.as_mut_ptr();
    let p1 = plane1_out.as_mut_ptr();
    let vpiv_l = _mm512_set1_epi8(piv_l as i8);
    let vpiv_p = _mm512_set1_epi8(piv_p as i8);
    let vpiv_r = _mm512_set1_epi8(piv_r as i8);
    let e0 = (emit_mask & 1) != 0;
    let e1 = (emit_mask & 2) != 0;
    let e2 = (emit_mask & 4) != 0;
    let e3 = (emit_mask & 8) != 0;
    let mut counts = [0usize; 4];
    let mut idx = 0usize;

    while idx + 64 <= len {
        // SAFETY: `idx + 64 <= len` bounds loads and 8-byte plane stores; each active output has
        // 64 bytes of slack past `len`.
        unsafe {
            let v = _mm512_loadu_si512(rp.add(idx).cast());
            let m0 = _mm512_cmpge_epu8_mask(v, vpiv_p);
            let vpiv1 = _mm512_mask_blend_epi8(m0, vpiv_l, vpiv_r);
            let m1 = _mm512_cmpge_epu8_mask(v, vpiv1);
            core::ptr::write_unaligned(p0.add(idx >> 3).cast::<u64>(), m0.to_le());
            core::ptr::write_unaligned(p1.add(idx >> 3).cast::<u64>(), m1.to_le());
            let m00 = !m0 & !m1;
            let m01 = !m0 & m1;
            let m10 = m0 & !m1;
            let m11 = m0 & m1;
            if e0 {
                _mm512_storeu_si512(
                    out_ptrs[0].add(counts[0]).cast(),
                    _mm512_maskz_compress_epi8(m00, v),
                );
            }
            if e1 {
                _mm512_storeu_si512(
                    out_ptrs[1].add(counts[1]).cast(),
                    _mm512_maskz_compress_epi8(m01, v),
                );
            }
            if e2 {
                _mm512_storeu_si512(
                    out_ptrs[2].add(counts[2]).cast(),
                    _mm512_maskz_compress_epi8(m10, v),
                );
            }
            if e3 {
                _mm512_storeu_si512(
                    out_ptrs[3].add(counts[3]).cast(),
                    _mm512_maskz_compress_epi8(m11, v),
                );
            }
            counts[0] += m00.count_ones() as usize;
            counts[1] += m01.count_ones() as usize;
            counts[2] += m10.count_ones() as usize;
            counts[3] += m11.count_ones() as usize;
        }
        idx += 64;
    }

    if idx < len {
        let rem = len - idx;
        let live = _bzhi_u64(!0, rem as u32);
        let tail_bytes = rem.div_ceil(8);
        // SAFETY: Masked load reads `rem` bytes; plane writes cover `tail_bytes`; active outputs
        // keep 64 bytes of slack past `len`.
        unsafe {
            let v = _mm512_maskz_loadu_epi8(live, rp.add(idx).cast());
            let m0 = _mm512_cmpge_epu8_mask(v, vpiv_p) & live;
            let vpiv1 = _mm512_mask_blend_epi8(m0, vpiv_l, vpiv_r);
            let m1 = _mm512_cmpge_epu8_mask(v, vpiv1) & live;
            let byte_mask = low_mask(tail_bytes) as u16;
            _mm_mask_storeu_epi8(
                p0.add(idx >> 3).cast(),
                byte_mask,
                _mm_cvtsi64_si128(m0 as i64),
            );
            _mm_mask_storeu_epi8(
                p1.add(idx >> 3).cast(),
                byte_mask,
                _mm_cvtsi64_si128(m1 as i64),
            );
            let m00 = !m0 & !m1 & live;
            let m01 = !m0 & m1 & live;
            let m10 = m0 & !m1 & live;
            let m11 = m0 & m1 & live;
            if e0 {
                _mm512_storeu_si512(
                    out_ptrs[0].add(counts[0]).cast(),
                    _mm512_maskz_compress_epi8(m00, v),
                );
            }
            if e1 {
                _mm512_storeu_si512(
                    out_ptrs[1].add(counts[1]).cast(),
                    _mm512_maskz_compress_epi8(m01, v),
                );
            }
            if e2 {
                _mm512_storeu_si512(
                    out_ptrs[2].add(counts[2]).cast(),
                    _mm512_maskz_compress_epi8(m10, v),
                );
            }
            if e3 {
                _mm512_storeu_si512(
                    out_ptrs[3].add(counts[3]).cast(),
                    _mm512_maskz_compress_epi8(m11, v),
                );
            }
            counts[0] += m00.count_ones() as usize;
            counts[1] += m01.count_ones() as usize;
            counts[2] += m10.count_ones() as usize;
            counts[3] += m11.count_ones() as usize;
        }
    }
    counts
}

/// Fused 2-level 3-leaf AVX-512 merge using BMI2 `_pdep_u64` + two `VPBLENDMB` per 64 symbols.
///
/// # Safety
/// `bm_p.len() * 8 >= k` and `out_ptr` is valid for `k` byte writes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi2,popcnt")]
pub(super) unsafe fn merge_cst_cstcst_avx512<const INVERT: bool>(
    bm_p: &[u8],
    bm_c: &[u8],
    k: usize,
    cst_sym: u8,
    s1: u8,
    s2: u8,
    out_ptr: *mut u8,
) -> usize {
    let vcst = _mm512_set1_epi8(cst_sym as i8);
    let vs1 = _mm512_set1_epi8(s1 as i8);
    let vs2 = _mm512_set1_epi8(s2 as i8);
    let bp = bm_p.as_ptr();
    let bc = bm_c.as_ptr();
    let c_len = bm_c.len();
    let mut c_bit = 0usize;
    let mut idx = 0usize;

    // A selected child cursor advances by at most one bit per output. Below
    // (c_len-8)*8 every cursor has a complete nine-byte read, including misalignment.
    // Bound a complete output window by that physical capacity, independently of
    // parent bits. Original guarded and clamped loops handle short runs/corruption.
    let full_bit_end = c_len.saturating_sub(8).saturating_mul(8);
    while idx + 256 <= k {
        let span = (k - idx).min(full_bit_end.saturating_sub(c_bit)) & !63;
        if span < 256 {
            break;
        }
        let end = idx + span;
        while idx < end {
            // SAFETY: idx+64<=end<=k bounds the parent load and output store.
            // A cursor advances by at most 64 here. The prebounded output span
            // therefore keeps each group-start cursor below full_bit_end,
            // which guarantees all nine child bytes even when bit-misaligned.
            unsafe {
                let raw = bm_word(bp, idx);
                let m_child = if INVERT { !raw } else { raw };
                let nc = m_child.count_ones() as usize;
                let byte_off = c_bit >> 3;
                let shift = (c_bit & 7) as u32;
                let lo = bc.add(byte_off).cast::<u64>().read_unaligned().to_le();
                let bits_c =
                    ((u128::from(lo) | (u128::from(*bc.add(byte_off + 8)) << 64)) >> shift) as u64;
                let exp_c = _pdep_u64(bits_c, m_child);
                let child_syms = _mm512_mask_blend_epi8(exp_c, vs1, vs2);
                let out = _mm512_mask_blend_epi8(m_child, vcst, child_syms);
                _mm512_storeu_si512(out_ptr.add(idx).cast(), out);
                c_bit += nc;
            }
            idx += 64;
        }
    }

    while idx + 64 <= k && (c_bit >> 3) + 9 <= c_len {
        // SAFETY: `idx + 64 <= k` bounds `bm_word` and the 64-byte store; `(c_bit >> 3) + 9 <= c_len`
        // bounds both the 8-byte unaligned load and the 9th byte read.
        unsafe {
            let raw = bm_word(bp, idx);
            let m_child = if INVERT { !raw } else { raw };
            let nc = m_child.count_ones() as usize;
            let byte_off = c_bit >> 3;
            let shift = (c_bit & 7) as u32;
            let lo = bc.add(byte_off).cast::<u64>().read_unaligned().to_le();
            let bits_c =
                ((u128::from(lo) | (u128::from(*bc.add(byte_off + 8)) << 64)) >> shift) as u64;
            let exp_c = _pdep_u64(bits_c, m_child);
            let child_syms = _mm512_mask_blend_epi8(exp_c, vs1, vs2);
            let out = _mm512_mask_blend_epi8(m_child, vcst, child_syms);
            _mm512_storeu_si512(out_ptr.add(idx).cast(), out);
            c_bit += nc;
        }
        idx += 64;
    }

    // SAFETY: Caller guarantees `bm_p` and `out_ptr` bounds; tail clamps `bm_c` reads.
    unsafe {
        super::merge_cst_cstcst_tail_scalar::<INVERT>(
            bm_p, bm_c, idx, k, c_bit, cst_sym, s1, s2, out_ptr,
        )
    }
}

/// Counts `[w == 0, w == 1, w == 2, w == 3, w == 8]` where `w = (b ^ flip).count_ones()` across
/// `bytes`, 64 bytes per `VPOPCNTB` step.
///
/// # Safety
/// The CPU must support `AVX512F+BW+BITALG`, `BMI2`, and `POPCNT`.
#[target_feature(enable = "avx512f,avx512bw,avx512bitalg,bmi2,popcnt")]
pub(super) unsafe fn count_pop01238_bytes_avx512(bytes: &[u8], flip: u8) -> [usize; 5] {
    let vflip = _mm512_set1_epi8(flip as i8);
    let c0 = _mm512_setzero_si512();
    let c1 = _mm512_set1_epi8(1);
    let c2 = _mm512_set1_epi8(2);
    let c3 = _mm512_set1_epi8(3);
    let c8 = _mm512_set1_epi8(8);
    let mut totals = [0usize; 5];
    let mut idx = 0usize;
    let ptr = bytes.as_ptr();
    while idx + 64 <= bytes.len() {
        // SAFETY: `idx + 64 <= bytes.len()`.
        let v = _mm512_xor_si512(unsafe { _mm512_loadu_si512(ptr.add(idx).cast()) }, vflip);
        let p = _mm512_popcnt_epi8(v);
        totals[0] += _mm512_cmpeq_epi8_mask(p, c0).count_ones() as usize;
        totals[1] += _mm512_cmpeq_epi8_mask(p, c1).count_ones() as usize;
        totals[2] += _mm512_cmpeq_epi8_mask(p, c2).count_ones() as usize;
        totals[3] += _mm512_cmpeq_epi8_mask(p, c3).count_ones() as usize;
        totals[4] += _mm512_cmpeq_epi8_mask(p, c8).count_ones() as usize;
        idx += 64;
    }
    if idx < bytes.len() {
        let live = low_mask(bytes.len() - idx);
        // SAFETY: Masked load reads only `bytes[idx..]`.
        let v = _mm512_xor_si512(
            unsafe { _mm512_maskz_loadu_epi8(live, ptr.add(idx).cast()) },
            vflip,
        );
        let p = _mm512_popcnt_epi8(v);
        totals[0] += (_mm512_cmpeq_epi8_mask(p, c0) & live).count_ones() as usize;
        totals[1] += (_mm512_cmpeq_epi8_mask(p, c1) & live).count_ones() as usize;
        totals[2] += (_mm512_cmpeq_epi8_mask(p, c2) & live).count_ones() as usize;
        totals[3] += (_mm512_cmpeq_epi8_mask(p, c3) & live).count_ones() as usize;
        totals[4] += (_mm512_cmpeq_epi8_mask(p, c8) & live).count_ones() as usize;
    }
    totals
}

/// Returns `true` iff every byte in `bytes` equals `expected`, scanning 64 bytes per step.
///
/// # Safety
/// The CPU must support `AVX512F+BW` and `BMI2`.
#[target_feature(enable = "avx512f,avx512bw,bmi2")]
pub(super) unsafe fn all_bytes_eq_avx512(bytes: &[u8], expected: u8) -> bool {
    let ve = _mm512_set1_epi8(expected as i8);
    let ptr = bytes.as_ptr();
    let mut idx = 0usize;
    while idx + 64 <= bytes.len() {
        // SAFETY: `idx + 64 <= bytes.len()`.
        let v = unsafe { _mm512_loadu_si512(ptr.add(idx).cast()) };
        if _mm512_cmpneq_epi8_mask(v, ve) != 0 {
            return false;
        }
        idx += 64;
    }
    if idx < bytes.len() {
        let live = low_mask(bytes.len() - idx);
        // SAFETY: Masked load reads only `bytes[idx..]`.
        let v = unsafe { _mm512_maskz_loadu_epi8(live, ptr.add(idx).cast()) };
        if (_mm512_cmpneq_epi8_mask(v, ve) & live) != 0 {
            return false;
        }
    }
    true
}

/// Bit-mask table for [`patch_unseen_counts_avx512`]: entry `i` holds `1u8 << (i & 7)`.
static BIT_MASK_64: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = 1u8 << (i & 7);
        i += 1;
    }
    t
};

/// Scans `bytes` 64 bytes per step against the 256-bit `unseen_bm`, updating `counts` for any
/// unseen symbol hit and stopping early once `unseen_hits > max_unseen`.
///
/// # Safety
/// The CPU must support `AVX512F+BW+VBMI`, `BMI2`, and `POPCNT`.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,bmi2,popcnt")]
pub(super) unsafe fn patch_unseen_counts_avx512(
    bytes: &[u8],
    unseen_bm: &[u8; 32],
    counts: &mut [u64; 256],
    max_unseen: usize,
) -> usize {
    // SAFETY: `unseen_bm` is 32 bytes and `BIT_MASK_64` is 64 bytes.
    let (bm_vec, bit_tbl) = unsafe {
        let bm256 = _mm256_loadu_si256(unseen_bm.as_ptr().cast());
        (
            _mm512_castsi256_si512(bm256),
            _mm512_loadu_si512(BIT_MASK_64.as_ptr().cast()),
        )
    };
    let m1f = _mm512_set1_epi8(0x1F);
    let m07 = _mm512_set1_epi8(0x07);
    let ptr = bytes.as_ptr();
    let mut idx = 0usize;
    let mut unseen_hits = 0usize;

    while idx + 64 <= bytes.len() {
        // SAFETY: `idx + 64 <= bytes.len()`.
        let v = unsafe { _mm512_loadu_si512(ptr.add(idx).cast()) };
        let byte_idx = _mm512_and_si512(_mm512_srli_epi16::<3>(v), m1f);
        let bm_byte = _mm512_permutexvar_epi8(byte_idx, bm_vec);
        let bit_val = _mm512_permutexvar_epi8(_mm512_and_si512(v, m07), bit_tbl);
        let mut hit = _mm512_test_epi8_mask(bm_byte, bit_val);
        while hit != 0 {
            let tz = hit.trailing_zeros() as usize;
            counts[usize::from(bytes[idx + tz])] += 1;
            unseen_hits += 1;
            if unseen_hits > max_unseen {
                return unseen_hits;
            }
            hit &= hit - 1;
        }
        idx += 64;
    }

    for &b in &bytes[idx..] {
        if (unseen_bm[usize::from(b) >> 3] >> (b & 7)) & 1 != 0 {
            counts[usize::from(b)] += 1;
            unseen_hits += 1;
            if unseen_hits > max_unseen {
                return unseen_hits;
            }
        }
    }
    unseen_hits
}

/// Word-reversal index `31..=0` for [`reverse_copy_u16_le_avx512`].
static REV32_U16: [u16; 32] = {
    let mut t = [0u16; 32];
    let mut i = 0;
    while i < 32 {
        t[i] = (31 - i) as u16;
        i += 1;
    }
    t
};

/// Reverses `words_rev` (`u16` words) and writes them in little-endian byte order to `dst_bytes`,
/// 32 words (64 bytes) per `VPERMW` step.
///
/// # Safety
/// The CPU must support `AVX512F+BW` and `dst_bytes` must be valid for `words_rev.len() * 2` writes.
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn reverse_copy_u16_le_avx512(words_rev: &[u16], dst_bytes: *mut u8) {
    // SAFETY: `REV32_U16` is 64 bytes.
    let rev = unsafe { _mm512_loadu_si512(REV32_U16.as_ptr().cast()) };
    let mut rem = words_rev.len();
    let mut out = dst_bytes;
    while rem >= 32 {
        rem -= 32;
        // SAFETY: `rem + 32 <= words_rev.len()` and `out` has at least 64 bytes left.
        unsafe {
            let v = _mm512_loadu_si512(words_rev.as_ptr().add(rem).cast());
            _mm512_storeu_si512(out.cast(), _mm512_permutexvar_epi16(rev, v));
            out = out.add(64);
        }
    }
    for &word in words_rev[..rem].iter().rev() {
        let le = word.to_le_bytes();
        // SAFETY: `out` has 2 bytes left per remaining word.
        unsafe {
            *out = le[0];
            *out.add(1) = le[1];
            out = out.add(2);
        }
    }
}

/// # Safety
/// The target features are available and `known.len()` is in `1..=4`.
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn patch_unseen_small_avx512(
    bytes: &[u8],
    known: &[u8],
    counts: &mut [u64; 256],
    max_unseen: usize,
) -> usize {
    macro_rules! run {
        ($n:literal) => {
            unsafe { patch_unseen_small_avx512_inner::<$n>(bytes, known, counts, max_unseen) }
        };
    }
    match known.len() {
        1 => run!(1),
        2 => run!(2),
        3 => run!(3),
        4 => run!(4),
        _ => unreachable!(),
    }
}
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn patch_unseen_small_avx512_inner<const N: usize>(
    bytes: &[u8],
    known: &[u8],
    counts: &mut [u64; 256],
    max_unseen: usize,
) -> usize {
    use core::arch::x86_64::{
        __m512i, _mm512_cmpeq_epi8_mask, _mm512_loadu_si512, _mm512_set1_epi8,
    };
    let values: [__m512i; N] = core::array::from_fn(|i| _mm512_set1_epi8(known[i] as i8));
    let mut idx = 0;
    let mut unseen_hits = 0;
    while idx + 64 <= bytes.len() {
        // SAFETY: The loop reads a complete vector strictly within `bytes`.
        let values_in = unsafe { _mm512_loadu_si512(bytes.as_ptr().add(idx).cast()) };
        let mut seen = 0u64;
        for &value in &values {
            seen |= _mm512_cmpeq_epi8_mask(values_in, value);
        }
        // Preserve the initial alphabet and visit hits in input order, including repeats,
        // so early stopping produces the same counts as the scalar scan.
        let mut hit = !seen;
        while hit != 0 {
            let pos = hit.trailing_zeros() as usize;
            counts[usize::from(bytes[idx + pos])] += 1;
            unseen_hits += 1;
            if unseen_hits > max_unseen {
                return unseen_hits;
            }
            hit &= hit - 1;
        }
        idx += 64;
    }
    for &byte in &bytes[idx..] {
        if !known.contains(&byte) {
            counts[usize::from(byte)] += 1;
            unseen_hits += 1;
            if unseen_hits > max_unseen {
                return unseen_hits;
            }
        }
    }
    unseen_hits
}

/// Register-resident descending 0/1 sweep. Visit groups from high to low so each candidate
/// reads values and path bytes from before this chunk power's pass, including across groups.
///
/// # Safety
/// AVX-512F/BW/VL are available, `N` is 2/4/8, `16 <= jcap < 16 * N`, `stride > jcap`, and
/// the row/path/DP bounds and initialization requirements of `dp_sweep_row_avx512` hold.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn dp_sweep_registers_avx512<const N: usize>(
    row: &mut [f32],
    prow: &mut [MaybeUninit<u8>],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    a_row: &[f32; 9],
    tc1: f32,
    dpt: &[f32],
    stride: usize,
) {
    use core::arch::x86_64::{
        __m512, _mm512_permutex2var_epi32, _mm512_permutex2var_ps, _mm512_setzero_ps,
    };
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
        let va = _mm512_set1_ps(a_row[b]);
        let vbit = _mm512_set1_epi32(1 << (b - 1));
        // Literal group indices let LLVM keep each vector in a register. Runtime array indexing
        // here would force the state back onto the stack. Higher groups update before lower ones.
        macro_rules! group {($g:literal,$prev:literal,$p2:literal,$p4:literal)=>{
   if N>$g && 16*$g<=jcap && 16*$g+15>=step {
    let begin=16*$g;
    let live=((1u32<<((jcap+1-begin).min(16)))-1)as u16;
    let mask=live & if step>begin {u16::MAX<<(step-begin)}else{u16::MAX};
    let (src,psrc)=if step<16 {
     (_mm512_permutex2var_ps(values[$prev],ix,values[$g]),_mm512_permutex2var_epi32(paths[$prev],ix,paths[$g]))
    }else if step==16 {(values[$prev],paths[$prev])}
    else if step==32 {(values[$p2],paths[$p2])}
    else {(values[$p4],paths[$p4])};
    // SAFETY: `stride > jcap >= step` bounds the shifted base within `dpt`; active lanes
    // map to this b-row's initialized source columns, and `mask` excludes all other lanes.
    let dp=unsafe{_mm512_maskz_loadu_ps(mask,dpt.as_ptr().add(b*stride+begin-step))};
    let cand=_mm512_add_ps(_mm512_add_ps(src,_mm512_mul_ps(va,dp)),vtc);
    let take=_mm512_cmp_ps_mask::<_CMP_LT_OQ>(cand,values[$g])&_mm512_cmp_ps_mask::<_CMP_GT_OQ>(src,neg_inf)&mask;
    paths[$g]=_mm512_mask_mov_epi32(paths[$g],take,_mm512_or_si512(psrc,vbit));
    values[$g]=_mm512_mask_mov_ps(values[$g],take,cand);
   }
  };}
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
            _mm_mask_storeu_epi8(
                prow.as_mut_ptr().add(begin).cast(),
                live,
                _mm512_cvtepi32_epi8(paths[g]),
            );
        }
    }
}

#[path = "x86_512_leaf.rs"]
mod leaf;
pub(super) use leaf::partition_leaf_child_avx512;

/// Counts byte-valued booleans exactly, rejecting any byte greater than one.
/// # Safety
/// CPU supports target features. Loads remain strictly inside the input slice.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(super) unsafe fn count_zero_one_bytes_avx512(bytes: &[u8]) -> Option<usize> {
    use core::arch::x86_64::{
        _mm512_add_epi64, _mm512_cmp_epu8_mask, _mm512_loadu_si512, _mm512_sad_epu8,
        _mm512_set1_epi8, _mm512_setzero_si512, _mm512_storeu_si512,
    };
    let zero = _mm512_setzero_si512();
    let mut sum = zero;
    let one = _mm512_set1_epi8(1);
    let mut offset = 0usize;
    while offset + 64 <= bytes.len() {
        // SAFETY: this complete vector is inside bytes.
        let v = unsafe { _mm512_loadu_si512(bytes.as_ptr().add(offset).cast()) };
        if _mm512_cmp_epu8_mask::<6>(v, one) != 0 {
            return None;
        }
        sum = _mm512_add_epi64(sum, _mm512_sad_epu8(v, zero));
        offset += 64;
    }
    let mut lanes = [0u64; 8];
    // SAFETY: lanes holds exactly one complete vector of output bytes.
    unsafe { _mm512_storeu_si512(lanes.as_mut_ptr().cast(), sum) };
    let mut ones = lanes.into_iter().sum::<u64>() as usize;
    for &byte in &bytes[offset..] {
        if byte > 1 {
            return None;
        }
        ones += usize::from(byte);
    }
    Some(ones)
}

/// Verifies a constant input with four bounded vectors per bulk iteration.
/// # Safety
/// CPU supports the target features. All loads remain inside `bytes`.
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn all_equal_avx512(bytes: &[u8], symbol: u8) -> bool {
    use core::arch::x86_64::{
        _mm512_loadu_si512, _mm512_or_si512, _mm512_set1_epi8, _mm512_test_epi64_mask,
        _mm512_xor_si512,
    };
    let value = _mm512_set1_epi8(symbol as i8);
    let mut at = 0usize;
    while at + 256 <= bytes.len() {
        // SAFETY: all four vectors are inside the slice.
        let diff = unsafe {
            let a = _mm512_loadu_si512(bytes.as_ptr().add(at).cast());
            let b = _mm512_loadu_si512(bytes.as_ptr().add(at + 64).cast());
            let c = _mm512_loadu_si512(bytes.as_ptr().add(at + 128).cast());
            let d = _mm512_loadu_si512(bytes.as_ptr().add(at + 192).cast());
            _mm512_or_si512(
                _mm512_or_si512(_mm512_xor_si512(a, value), _mm512_xor_si512(b, value)),
                _mm512_or_si512(_mm512_xor_si512(c, value), _mm512_xor_si512(d, value)),
            )
        };
        if _mm512_test_epi64_mask(diff, diff) != 0 {
            return false;
        }
        at += 256;
    }
    while at + 64 <= bytes.len() {
        // SAFETY: the complete vector is inside the slice.
        let diff = _mm512_xor_si512(
            unsafe { _mm512_loadu_si512(bytes.as_ptr().add(at).cast()) },
            value,
        );
        if _mm512_test_epi64_mask(diff, diff) != 0 {
            return false;
        }
        at += 64;
    }
    bytes[at..].iter().all(|&b| b == symbol)
}

/// # Safety
/// AVX512F is available and the same bounds and shift invariant as the AVX2 kernel hold.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn copy_shift_words_avx512(
    src: &[u8],
    invert: bool,
    shift: u32,
    carry: u64,
    out: &mut [core::mem::MaybeUninit<u8>],
) -> u64 {
    use core::arch::x86_64::{
        _mm_cvtsi128_si64, _mm512_castsi512_si128, _mm512_mask_blend_epi64,
        _mm512_permutexvar_epi64, _mm512_set1_epi64, _mm512_setr_epi64, _mm512_sllv_epi64,
        _mm512_srlv_epi64,
    };
    let sl = _mm512_set1_epi64(i64::from(shift));
    let sr = _mm512_set1_epi64(i64::from(64 - shift));
    let xor = _mm512_set1_epi64(if invert { -1 } else { 0 });
    let index = _mm512_setr_epi64(0, 0, 1, 2, 3, 4, 5, 6);
    let last = _mm512_set1_epi64(7);
    let mut previous = _mm512_set1_epi64(carry as i64);
    let mut at = 0usize;
    while at + 64 <= src.len() {
        // SAFETY: Complete initialized input and writable output vectors fit the loop guard.
        unsafe {
            let word = _mm512_xor_si512(_mm512_loadu_si512(src.as_ptr().add(at).cast()), xor);
            let high = _mm512_srlv_epi64(word, sr);
            let prev = _mm512_mask_blend_epi64(1, _mm512_permutexvar_epi64(index, high), previous);
            let result = _mm512_or_si512(_mm512_sllv_epi64(word, sl), prev);
            _mm512_storeu_si512(out.as_mut_ptr().add(at).cast(), result);
            previous = _mm512_permutexvar_epi64(last, high);
        }
        at += 64;
    }
    let mut carry = _mm_cvtsi128_si64(_mm512_castsi512_si128(previous)) as u64;
    let xor = if invert { u64::MAX } else { 0 };
    while at < src.len() {
        // SAFETY: The remaining input is an exact number of complete words, and output fits.
        unsafe {
            let word = src.as_ptr().add(at).cast::<u64>().read_unaligned().to_le() ^ xor;
            out.as_mut_ptr()
                .add(at)
                .cast::<u64>()
                .write_unaligned((carry | (word << shift)).to_le());
            carry = word >> (64 - shift);
        }
        at += 8;
    }
    carry
}

include!("x86_512_mapped_root.rs");

include!("x86_512_encode_spine.rs");

/// Fixed 128-byte nibble-table expansion and independent vector histogram bins.
/// # Safety
/// AVX-512 F/BW and POPCNT are available; all accesses fit the fixed arrays.
#[target_feature(enable = "avx512f,avx512bw,popcnt")]
pub(super) unsafe fn decode_canonical_nibbles_avx512(
    nibbles: &[u8; 128],
    lens: &mut [u8; 256],
    hist: &mut [usize; 16],
) {
    use core::arch::x86_64::{
        _mm512_permutex2var_epi64, _mm512_setr_epi64, _mm512_unpackhi_epi8, _mm512_unpacklo_epi8,
    };
    let mask = _mm512_set1_epi8(15);
    let first = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    let second = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
    let mut planes = [_mm512_setzero_si512(); 4];
    for i in 0..2 {
        // SAFETY: Two complete 64-byte chunks cover the 128 input bytes.
        let raw = unsafe { _mm512_loadu_si512(nibbles.as_ptr().add(64 * i).cast()) };
        let lo = _mm512_and_si512(raw, mask);
        let hi = _mm512_and_si512(_mm512_srli_epi16::<4>(raw), mask);
        planes[2 * i] = lo;
        planes[2 * i + 1] = hi;
        let a = _mm512_unpacklo_epi8(lo, hi);
        let b = _mm512_unpackhi_epi8(lo, hi);
        // SAFETY: Each half expands to 128 consecutive output bytes.
        unsafe {
            _mm512_storeu_si512(
                lens.as_mut_ptr().add(128 * i).cast(),
                _mm512_permutex2var_epi64(a, first, b),
            );
            _mm512_storeu_si512(
                lens.as_mut_ptr().add(128 * i + 64).cast(),
                _mm512_permutex2var_epi64(a, second, b),
            );
        }
    }
    for (bin, count) in hist[..12].iter_mut().enumerate() {
        let needle = _mm512_set1_epi8(bin as i8);
        *count = planes
            .iter()
            .map(|&v| _mm512_cmpeq_epi8_mask(v, needle).count_ones() as usize)
            .sum();
    }
    hist[12..].fill(0);
    let mut max = _mm512_setzero_si512();
    for &v in &planes {
        max = core::arch::x86_64::_mm512_max_epu8(max, v);
    }
    if core::arch::x86_64::_mm512_cmpgt_epi8_mask(max, _mm512_set1_epi8(11)) != 0 {
        for (off, count) in hist[12..].iter_mut().enumerate() {
            let needle = _mm512_set1_epi8((off + 12) as i8);
            *count = planes
                .iter()
                .map(|&v| _mm512_cmpeq_epi8_mask(v, needle).count_ones() as usize)
                .sum();
        }
    }
}
