// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! `x86_64` AVX-512 decode kernels (`F`, `BW`, `VL`, `VBMI`, `VBMI2`, plus `BMI2` and `POPCNT`).
//!
//! Merges move 64 symbols per step with `VPEXPANDB`, reading each bitmap word straight from
//! memory. The `Pow2-Bin` value kernels replace the `AVX2` gather with one 64-byte window load and
//! a `VPERMB` per step, and mask that load to the raw buffer, so callers need no tail guard.

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use core::arch::x86_64::__m512i;
use core::arch::x86_64::_bzhi_u64;
use core::arch::x86_64::_mm_cvtsi64_si128;
use core::arch::x86_64::_mm_cvtsi128_si64;
use core::arch::x86_64::_mm_extract_epi32;
use core::arch::x86_64::_mm_extract_epi64;
use core::arch::x86_64::_mm_loadu_si128;
use core::arch::x86_64::_mm_maskz_loadu_epi8;
use core::arch::x86_64::_mm512_add_epi8;
use core::arch::x86_64::_mm512_add_epi32;
use core::arch::x86_64::_mm512_add_epi64;
use core::arch::x86_64::_mm512_alignr_epi32;
use core::arch::x86_64::_mm512_alignr_epi64;
use core::arch::x86_64::_mm512_and_si512;
use core::arch::x86_64::_mm512_castsi512_si256;
use core::arch::x86_64::_mm512_cmpgt_epu32_mask;
use core::arch::x86_64::_mm512_cmpgt_epu64_mask;
use core::arch::x86_64::_mm512_cvtepu8_epi32;
use core::arch::x86_64::_mm512_cvtepu8_epi64;
use core::arch::x86_64::_mm512_cvtepu32_epi64;
use core::arch::x86_64::_mm512_extracti32x4_epi32;
use core::arch::x86_64::_mm512_extracti64x4_epi64;
use core::arch::x86_64::_mm512_loadu_si512;
use core::arch::x86_64::_mm512_mask_blend_epi8;
use core::arch::x86_64::_mm512_mask_blend_epi32;
use core::arch::x86_64::_mm512_mask_blend_epi64;
use core::arch::x86_64::_mm512_mask_expand_epi8;
use core::arch::x86_64::_mm512_mask_storeu_epi8;
use core::arch::x86_64::_mm512_maskz_expand_epi8;
use core::arch::x86_64::_mm512_maskz_loadu_epi8;
use core::arch::x86_64::_mm512_maskz_srli_epi32;
use core::arch::x86_64::_mm512_maskz_srli_epi64;
use core::arch::x86_64::_mm512_or_si512;
use core::arch::x86_64::_mm512_permutexvar_epi8;
use core::arch::x86_64::_mm512_set_epi64;
use core::arch::x86_64::_mm512_set1_epi8;
use core::arch::x86_64::_mm512_set1_epi32;
use core::arch::x86_64::_mm512_set1_epi64;
use core::arch::x86_64::_mm512_set4_epi32;
use core::arch::x86_64::_mm512_setzero_si512;
use core::arch::x86_64::_mm512_shuffle_epi8;
use core::arch::x86_64::_mm512_sllv_epi32;
use core::arch::x86_64::_mm512_sllv_epi64;
use core::arch::x86_64::_mm512_srli_epi32;
use core::arch::x86_64::_mm512_srli_epi64;
use core::arch::x86_64::_mm512_srlv_epi32;
use core::arch::x86_64::_mm512_srlv_epi64;
use core::arch::x86_64::_mm512_storeu_si512;
use core::arch::x86_64::_mm512_sub_epi32;
use core::arch::x86_64::_mm512_sub_epi64;
use core::mem::MaybeUninit;

/// Mask of the low `n` bits (`n <= 64`).
#[inline]
#[target_feature(enable = "bmi2")]
fn low_mask(n: usize) -> u64 {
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
) {
    let cst = _mm512_set1_epi8(cst_sym as i8);
    let bmp = bm.as_ptr();
    let mut vc = 0usize;
    let mut idx = 0usize;
    // SAFETY: full loads run only while `vc + 64 <= v_len`; the tail loads exactly the selected
    // symbols. Each step's load precedes its store, and the read cursor never trails the write
    // cursor, so in-place merges read only unconsumed symbols.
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
            let v = _mm512_maskz_loadu_epi8(low_mask(pop), v_base.add(vc).cast());
            _mm512_mask_storeu_epi8(
                out.add(idx).cast(),
                valid,
                _mm512_mask_expand_epi8(cst, m, v),
            );
            vc += pop;
            idx += 64;
        }
    }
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
) {
    let bmp = bm.as_ptr();
    let mut rc = 0usize;
    let mut idx = 0usize;
    // SAFETY: as `merge_cst_side_avx512`, for both children.
    unsafe {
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
            let lv = _mm512_maskz_loadu_epi8(low_mask(zeros), l_base.add(idx - rc).cast());
            let rv = _mm512_maskz_loadu_epi8(low_mask(ones), r_base.add(rc).cast());
            let v = _mm512_mask_expand_epi8(_mm512_maskz_expand_epi8(!m & valid, lv), m, rv);
            _mm512_mask_storeu_epi8(out.add(idx).cast(), valid, v);
            rc += ones;
            idx += 64;
        }
    }
}

/// Loads the 64-byte raw window at `start_byte`, masked to the end of `raw`.
///
/// # Safety
///
/// None beyond the target features: the load never touches bytes outside `raw`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,bmi2")]
unsafe fn raw_window(raw: &[u8], start_byte: usize) -> __m512i {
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

/// Largest raw width the 32-bit-lane kernel handles: a lane reads 4 bytes at a shift of at most
/// 7, so `7 + 25 <= 32`, and 16 fields span at most `7 + 15 * 25 + 32 <= 512` bits.
pub(super) const NARROW_MAX_EBITS: u8 = 25;

/// Rebuilds `Pow2-Bin` values 8 at a time in 64-bit lanes and returns the bit position after the
/// last value written. Processes `syms.len() / 8 * 8` values.
///
/// # Safety
///
/// `out` holds at least `syms.len()` values and every symbol has at most 57 raw bits. Raw loads
/// are masked to `raw`, so fields may end anywhere in it.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi2")]
pub(super) unsafe fn reconstruct_pow2_values_avx512(
    syms: &[u8],
    raw: &[u8],
    mut bit_pos: usize,
    out: &mut [u64],
) -> usize {
    let zero = _mm512_setzero_si512();
    let one = _mm512_set1_epi64(1);
    let two = _mm512_set1_epi64(2);
    let c24 = _mm512_set1_epi64(24);
    let c31 = _mm512_set1_epi64(31);
    let seven = _mm512_set1_epi64(7);
    // Byte `j` of qword lane `l` selects byte `8 * l`: the lane's start byte index.
    let bcast = _mm512_set_epi64(
        0x3838_3838_3838_3838,
        0x3030_3030_3030_3030,
        0x2828_2828_2828_2828,
        0x2020_2020_2020_2020,
        0x1818_1818_1818_1818,
        0x1010_1010_1010_1010,
        0x0808_0808_0808_0808,
        0,
    );
    let ramp = _mm512_set1_epi64(0x0706_0504_0302_0100);
    let mut i = 0usize;
    while i + 8 <= syms.len() {
        // SAFETY: `i + 8 <= syms.len()`.
        let packed = unsafe { syms.as_ptr().add(i).cast::<i64>().read_unaligned() };
        let sym = _mm512_cvtepu8_epi64(_mm_cvtsi64_si128(packed));
        let big = _mm512_cmpgt_epu64_mask(sym, c31);
        // `ebits = (sym - 24) >> 1` for symbols of 32 and up, else 0.
        let ebits = _mm512_maskz_srli_epi64::<1>(big, _mm512_sub_epi64(sym, c24));
        let mut incl = _mm512_add_epi64(ebits, _mm512_alignr_epi64::<7>(ebits, zero));
        incl = _mm512_add_epi64(incl, _mm512_alignr_epi64::<6>(incl, zero));
        incl = _mm512_add_epi64(incl, _mm512_alignr_epi64::<4>(incl, zero));
        let rel = _mm512_add_epi64(
            _mm512_sub_epi64(incl, ebits),
            _mm512_set1_epi64((bit_pos & 7) as i64),
        );
        // SAFETY: AVX-512 is enabled here; the load is masked to `raw`.
        let window = unsafe { raw_window(raw, bit_pos >> 3) };
        let idx = _mm512_add_epi8(
            _mm512_shuffle_epi8(_mm512_srli_epi64::<3>(rel), bcast),
            ramp,
        );
        let words = _mm512_permutexvar_epi8(idx, window);
        let aligned = _mm512_srlv_epi64(words, _mm512_and_si512(rel, seven));
        let tail = _mm512_and_si512(
            aligned,
            _mm512_sub_epi64(_mm512_sllv_epi64(one, ebits), one),
        );
        // `BASE[sym]` is `sym` below 32, else `(2 + (sym & 1)) << ebits`.
        let leading =
            _mm512_mask_blend_epi64(big, sym, _mm512_add_epi64(two, _mm512_and_si512(sym, one)));
        let value = _mm512_or_si512(_mm512_sllv_epi64(leading, ebits), tail);
        // SAFETY: the caller guarantees `out` holds `syms.len()` values.
        unsafe { _mm512_storeu_si512(out.as_mut_ptr().add(i).cast(), value) };
        bit_pos += _mm_extract_epi64::<1>(_mm512_extracti32x4_epi32::<3>(incl)) as usize;
        i += 8;
    }
    bit_pos
}

/// As [`reconstruct_pow2_values_avx512`] with 16 values per step in 32-bit lanes. Processes
/// `syms.len() / 16 * 16` values.
///
/// # Safety
///
/// As [`reconstruct_pow2_values_avx512`], and every symbol has at most [`NARROW_MAX_EBITS`] raw
/// bits.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi2")]
pub(super) unsafe fn reconstruct_pow2_values_avx512_narrow(
    syms: &[u8],
    raw: &[u8],
    mut bit_pos: usize,
    out: &mut [u64],
) -> usize {
    let zero = _mm512_setzero_si512();
    let one = _mm512_set1_epi32(1);
    let two = _mm512_set1_epi32(2);
    let c24 = _mm512_set1_epi32(24);
    let c31 = _mm512_set1_epi32(31);
    let seven = _mm512_set1_epi32(7);
    // Within each 128-bit lane, dword `d` broadcasts its byte `4 * d`.
    let bcast = _mm512_set4_epi32(0x0C0C_0C0C, 0x0808_0808, 0x0404_0404, 0);
    let ramp = _mm512_set1_epi32(0x0302_0100);
    let mut i = 0usize;
    while i + 16 <= syms.len() {
        // SAFETY: `i + 16 <= syms.len()`.
        let packed = unsafe { _mm_loadu_si128(syms.as_ptr().add(i).cast()) };
        let sym = _mm512_cvtepu8_epi32(packed);
        let big = _mm512_cmpgt_epu32_mask(sym, c31);
        let ebits = _mm512_maskz_srli_epi32::<1>(big, _mm512_sub_epi32(sym, c24));
        let mut incl = _mm512_add_epi32(ebits, _mm512_alignr_epi32::<15>(ebits, zero));
        incl = _mm512_add_epi32(incl, _mm512_alignr_epi32::<14>(incl, zero));
        incl = _mm512_add_epi32(incl, _mm512_alignr_epi32::<12>(incl, zero));
        incl = _mm512_add_epi32(incl, _mm512_alignr_epi32::<8>(incl, zero));
        let rel = _mm512_add_epi32(
            _mm512_sub_epi32(incl, ebits),
            _mm512_set1_epi32((bit_pos & 7) as i32),
        );
        // SAFETY: AVX-512 is enabled here; the load is masked to `raw`.
        let window = unsafe { raw_window(raw, bit_pos >> 3) };
        let idx = _mm512_add_epi8(
            _mm512_shuffle_epi8(_mm512_srli_epi32::<3>(rel), bcast),
            ramp,
        );
        let words = _mm512_permutexvar_epi8(idx, window);
        let aligned = _mm512_srlv_epi32(words, _mm512_and_si512(rel, seven));
        let tail = _mm512_and_si512(
            aligned,
            _mm512_sub_epi32(_mm512_sllv_epi32(one, ebits), one),
        );
        let leading =
            _mm512_mask_blend_epi32(big, sym, _mm512_add_epi32(two, _mm512_and_si512(sym, one)));
        let value = _mm512_or_si512(_mm512_sllv_epi32(leading, ebits), tail);
        // SAFETY: the caller guarantees `out` holds `syms.len()` values.
        unsafe {
            let dst = out.as_mut_ptr().add(i);
            _mm512_storeu_si512(
                dst.cast(),
                _mm512_cvtepu32_epi64(_mm512_castsi512_si256(value)),
            );
            _mm512_storeu_si512(
                dst.add(8).cast(),
                _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(value)),
            );
        }
        bit_pos += _mm_extract_epi32::<3>(_mm512_extracti32x4_epi32::<3>(incl)) as u32 as usize;
        i += 16;
    }
    bit_pos
}

/// Writes `map_out(src[i])` to `dst[i]`, compiled with AVX-512 so the widening and narrowing
/// loops vectorize. `dst` and `src` have equal lengths.
///
/// # Safety
///
/// The CPU supports the enabled features.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(super) unsafe fn map_into<In: Copy + Into<u64>, Out, F: Fn(u64) -> Out>(
    dst: &mut [MaybeUninit<Out>],
    src: &[In],
    map_out: F,
) {
    for (d, &s) in dst.iter_mut().zip(src) {
        d.write(map_out(s.into()));
    }
}
