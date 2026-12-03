// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! `x86_64` AVX-512 decode kernels (`F`, `BW`, `VL`, `VBMI`, `VBMI2`, plus `BMI2` and `POPCNT`).
//!
//! Merges move 64 symbols per step with `VPEXPANDB`, reading each bitmap word straight from
//! memory. The `Pow2-Bin` value kernels replace the `AVX2` gather with one 64-byte window load and
//! a `VPERMB` per step, and mask that load to the raw buffer, so callers need no tail guard. For
//! raw fields of up to 15 bits, one pass rebuilds 64 values per step and writes them straight to
//! the caller's output. Flat subtrees unpack 64 codes per step with `VPMULTISHIFTQB`, and rANS
//! node bitmaps decode 16 lanes per step with a gather.

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use core::arch::x86_64::__m512i;
use core::arch::x86_64::_bzhi_u32;
use core::arch::x86_64::_bzhi_u64;
use core::arch::x86_64::_mm_cvtsi64_si128;
use core::arch::x86_64::_mm_cvtsi128_si64;
use core::arch::x86_64::_mm_extract_epi32;
use core::arch::x86_64::_mm_extract_epi64;
use core::arch::x86_64::_mm_loadu_si64;
use core::arch::x86_64::_mm_loadu_si128;
use core::arch::x86_64::_mm_mask_storeu_epi8;
use core::arch::x86_64::_mm_maskz_loadu_epi8;
use core::arch::x86_64::_mm_set1_epi8;
use core::arch::x86_64::_mm_storeu_si128;
use core::arch::x86_64::_mm_xor_si128;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_castsi256_si128;
use core::arch::x86_64::_mm256_extracti128_si256;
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
use core::arch::x86_64::_mm512_alignr_epi32;
use core::arch::x86_64::_mm512_alignr_epi64;
use core::arch::x86_64::_mm512_and_si512;
use core::arch::x86_64::_mm512_bslli_epi128;
use core::arch::x86_64::_mm512_castsi256_si512;
use core::arch::x86_64::_mm512_castsi512_si256;
use core::arch::x86_64::_mm512_cmpeq_epi8_mask;
use core::arch::x86_64::_mm512_cmpge_epu8_mask;
use core::arch::x86_64::_mm512_cmpge_epu32_mask;
use core::arch::x86_64::_mm512_cmpgt_epu32_mask;
use core::arch::x86_64::_mm512_cmpgt_epu64_mask;
use core::arch::x86_64::_mm512_cmplt_epu32_mask;
use core::arch::x86_64::_mm512_cvtepi32_epi8;
use core::arch::x86_64::_mm512_cvtepi32_epi16;
use core::arch::x86_64::_mm512_cvtepi64_epi8;
use core::arch::x86_64::_mm512_cvtepi64_epi32;
use core::arch::x86_64::_mm512_cvtepu8_epi32;
use core::arch::x86_64::_mm512_cvtepu8_epi64;
use core::arch::x86_64::_mm512_cvtepu16_epi32;
use core::arch::x86_64::_mm512_cvtepu32_epi64;
use core::arch::x86_64::_mm512_extracti32x4_epi32;
use core::arch::x86_64::_mm512_extracti64x4_epi64;
use core::arch::x86_64::_mm512_gf2p8affine_epi64_epi8;
use core::arch::x86_64::_mm512_i32gather_epi32;
use core::arch::x86_64::_mm512_i32gather_epi64;
use core::arch::x86_64::_mm512_inserti64x4;
use core::arch::x86_64::_mm512_loadu_si512;
use core::arch::x86_64::_mm512_mask_blend_epi8;
use core::arch::x86_64::_mm512_mask_blend_epi32;
use core::arch::x86_64::_mm512_mask_blend_epi64;
use core::arch::x86_64::_mm512_mask_expand_epi8;
use core::arch::x86_64::_mm512_mask_or_epi32;
use core::arch::x86_64::_mm512_mask_srli_epi32;
use core::arch::x86_64::_mm512_mask_storeu_epi8;
use core::arch::x86_64::_mm512_maskz_compress_epi8;
use core::arch::x86_64::_mm512_maskz_compress_epi32;
use core::arch::x86_64::_mm512_maskz_expand_epi8;
use core::arch::x86_64::_mm512_maskz_expand_epi32;
use core::arch::x86_64::_mm512_maskz_loadu_epi8;
use core::arch::x86_64::_mm512_maskz_permutexvar_epi8;
use core::arch::x86_64::_mm512_maskz_srli_epi32;
use core::arch::x86_64::_mm512_maskz_srli_epi64;
use core::arch::x86_64::_mm512_movepi8_mask;
use core::arch::x86_64::_mm512_mullo_epi32;
use core::arch::x86_64::_mm512_mullo_epi64;
use core::arch::x86_64::_mm512_multishift_epi64_epi8;
use core::arch::x86_64::_mm512_or_si512;
use core::arch::x86_64::_mm512_permutex2var_epi8;
use core::arch::x86_64::_mm512_permutexvar_epi8;
use core::arch::x86_64::_mm512_permutexvar_epi32;
use core::arch::x86_64::_mm512_popcnt_epi8;
use core::arch::x86_64::_mm512_popcnt_epi64;
use core::arch::x86_64::_mm512_reduce_add_epi64;
use core::arch::x86_64::_mm512_sad_epu8;
use core::arch::x86_64::_mm512_set_epi32;
use core::arch::x86_64::_mm512_set_epi64;
use core::arch::x86_64::_mm512_set1_epi8;
use core::arch::x86_64::_mm512_set1_epi16;
use core::arch::x86_64::_mm512_set1_epi32;
use core::arch::x86_64::_mm512_set1_epi64;
use core::arch::x86_64::_mm512_set4_epi32;
use core::arch::x86_64::_mm512_setzero_si512;
use core::arch::x86_64::_mm512_shldv_epi32;
use core::arch::x86_64::_mm512_shuffle_epi8;
use core::arch::x86_64::_mm512_slli_epi16;
use core::arch::x86_64::_mm512_slli_epi32;
use core::arch::x86_64::_mm512_slli_epi64;
use core::arch::x86_64::_mm512_sllv_epi32;
use core::arch::x86_64::_mm512_sllv_epi64;
use core::arch::x86_64::_mm512_srli_epi16;
use core::arch::x86_64::_mm512_srli_epi32;
use core::arch::x86_64::_mm512_srli_epi64;
use core::arch::x86_64::_mm512_srlv_epi32;
use core::arch::x86_64::_mm512_srlv_epi64;
use core::arch::x86_64::_mm512_storeu_si512;
use core::arch::x86_64::_mm512_sub_epi8;
use core::arch::x86_64::_mm512_sub_epi32;
use core::arch::x86_64::_mm512_sub_epi64;
use core::arch::x86_64::_mm512_ternarylogic_epi32;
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

/// Largest raw width [`decode_pow2_values_bytes`] handles: byte prefix sums of 16 widths stay
/// below 256, and a 32-bit lane holds `7 + 15` bits of field plus offset.
pub(super) const BYTE_MAX_EBITS: u8 = 15;

/// `Pow2-Bin` lookups for symbols below 64: raw width `e`, and the leading bits `l` that a value
/// is `(l << e) | raw`.
const fn pow2_luts() -> ([u8; 64], [u8; 64]) {
    let mut e = [0u8; 64];
    let mut l = [0u8; 64];
    let mut s = 0;
    while s < 64 {
        if s >= 32 {
            e[s] = ((s - 24) >> 1) as u8;
            l[s] = (2 + (s & 1)) as u8;
        } else {
            l[s] = s as u8;
        }
        s += 1;
    }
    (e, l)
}

static POW2_LUTS: ([u8; 64], [u8; 64]) = pow2_luts();

/// `VPERMB` zero mask that keeps the low byte of each dword.
const DWORD_LOW_BYTES: u64 = 0x1111_1111_1111_1111;

/// Writes `map_out` of the first `n` (at most 16) 32-bit lanes of `v` to `dst`.
///
/// # Safety
///
/// `dst` is valid for `n` writes.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn emit16<Out, F: Fn(u64) -> Out>(
    v: __m512i,
    dst: *mut MaybeUninit<Out>,
    n: usize,
    map_out: &F,
) {
    if n == 16 {
        let wide = [
            _mm512_cvtepu32_epi64(_mm512_castsi512_si256(v)),
            _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(v)),
        ];
        // SAFETY: `[__m512i; 2]` and `[u64; 16]` have the same size and every bit pattern is valid.
        let lanes: [u64; 16] = unsafe { core::mem::transmute(wide) };
        for (j, &lane) in lanes.iter().enumerate() {
            // SAFETY: the caller guarantees 16 writes.
            unsafe { (*dst.add(j)).write(map_out(lane)) };
        }
    } else {
        // SAFETY: `__m512i` and `[u32; 16]` have the same size and every bit pattern is valid.
        let lanes: [u32; 16] = unsafe { core::mem::transmute(v) };
        for (j, &lane) in lanes[..n].iter().enumerate() {
            // SAFETY: the caller guarantees `n` writes.
            unsafe { (*dst.add(j)).write(map_out(u64::from(lane))) };
        }
    }
}

/// Rebuilds the `Pow2-Bin` values of `syms` into `dst` through `map_out`, 64 symbols per step,
/// and returns the bit position after the last field.
///
/// Raw widths come from a `VPERMB` lookup and their offsets from byte prefix sums within each
/// 16-symbol lane. Each lane then gathers its fields from a 64-byte raw window with one `VPERMB`,
/// and `VPSHLDVD` joins each field to its leading bits.
///
/// # Safety
///
/// `dst.len() == syms.len()`, and every symbol has at most [`BYTE_MAX_EBITS`] raw bits (other
/// symbols give wrong values). Raw loads are masked to `raw`.
// Kept out of line: inlined into a caller's decode loop it runs short of registers and spills.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2")]
pub(super) unsafe fn decode_pow2_values_bytes<Out, F: Fn(u64) -> Out>(
    syms: &[u8],
    raw: &[u8],
    mut bit_pos: usize,
    dst: &mut [MaybeUninit<Out>],
    map_out: F,
) -> usize {
    debug_assert_eq!(syms.len(), dst.len());
    // SAFETY: the tables hold 64 bytes each.
    let (e_lut, l_lut) = unsafe {
        (
            _mm512_loadu_si512(POW2_LUTS.0.as_ptr().cast()),
            _mm512_loadu_si512(POW2_LUTS.1.as_ptr().cast()),
        )
    };
    let c32 = _mm512_set1_epi32(32);
    let seven = _mm512_set1_epi32(7);
    // Within each 128-bit lane, dword `d` broadcasts its byte `4 * d`.
    let bcast = _mm512_set4_epi32(0x0C0C_0C0C, 0x0808_0808, 0x0404_0404, 0);
    let ramp = _mm512_set1_epi32(0x0302_0100);
    // Dword `d` of `spread[g]` takes byte `16 * g + d`; `DWORD_LOW_BYTES` zeroes the other bytes.
    let spread = [
        _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
        _mm512_set_epi32(
            31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16,
        ),
        _mm512_set_epi32(
            47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32,
        ),
        _mm512_set_epi32(
            63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48,
        ),
    ];
    let count = syms.len();
    let out = dst.as_mut_ptr();
    let mut start = 0usize;
    while start < count {
        let valid = (count - start).min(64);
        // SAFETY: the masked load reads `syms[start..start + valid]`.
        let sym_vec =
            unsafe { _mm512_maskz_loadu_epi8(low_mask(valid), syms.as_ptr().add(start).cast()) };
        let ebits = _mm512_permutexvar_epi8(sym_vec, e_lut);
        let lead = _mm512_permutexvar_epi8(sym_vec, l_lut);
        // Inclusive byte prefix sums within each 16-symbol lane; at most `16 * 15` each.
        let mut incl = _mm512_add_epi8(ebits, _mm512_bslli_epi128::<1>(ebits));
        incl = _mm512_add_epi8(incl, _mm512_bslli_epi128::<2>(incl));
        incl = _mm512_add_epi8(incl, _mm512_bslli_epi128::<4>(incl));
        incl = _mm512_add_epi8(incl, _mm512_bslli_epi128::<8>(incl));
        let excl = _mm512_sub_epi8(incl, ebits);
        // Byte `k` of `lane_bits` sums the widths of symbols `8 * k..8 * k + 8` (at most 120).
        // Summing in registers keeps a store-forwarding stall off the `bit_pos` chain.
        let mut lane_bits = _mm_cvtsi128_si64(_mm512_cvtepi64_epi8(_mm512_sad_epu8(
            ebits,
            _mm512_setzero_si512(),
        ))) as u64;
        for (g, &idx_g) in spread.iter().enumerate() {
            if 16 * g >= valid {
                break;
            }
            let rel = _mm512_add_epi32(
                _mm512_maskz_permutexvar_epi8(DWORD_LOW_BYTES, idx_g, excl),
                _mm512_set1_epi32((bit_pos & 7) as i32),
            );
            let e32 = _mm512_maskz_permutexvar_epi8(DWORD_LOW_BYTES, idx_g, ebits);
            let l32 = _mm512_maskz_permutexvar_epi8(DWORD_LOW_BYTES, idx_g, lead);
            // SAFETY: AVX-512 is enabled here; the load is masked to `raw`.
            let window = unsafe { raw_window(raw, bit_pos >> 3) };
            let idx = _mm512_add_epi8(
                _mm512_shuffle_epi8(_mm512_srli_epi32::<3>(rel), bcast),
                ramp,
            );
            let words = _mm512_permutexvar_epi8(idx, window);
            // Move the field to the top of the lane, then shift it in under the leading bits.
            let field = _mm512_sllv_epi32(
                words,
                _mm512_sub_epi32(_mm512_sub_epi32(c32, e32), _mm512_and_si512(rel, seven)),
            );
            let value = _mm512_shldv_epi32(l32, field, e32);
            // SAFETY: `start + 16 * g + min(16, valid - 16 * g) <= count == dst.len()`.
            unsafe {
                emit16(
                    value,
                    out.add(start + 16 * g),
                    (valid - 16 * g).min(16),
                    &map_out,
                );
            }
            bit_pos += ((lane_bits & 0xFF) + ((lane_bits >> 8) & 0xFF)) as usize;
            lane_bits >>= 16;
        }
        start += 64;
    }
    bit_pos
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
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi2,popcnt")]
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
pub(super) unsafe fn pack_flat_d7_avx512(ranks: &[u8], base_rank: u8, out: &mut [u8]) -> usize {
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
            _mm512_mask_storeu_epi8(
                out.as_mut_ptr().add(i / 8 * 7).cast(),
                (1u64 << 56) - 1,
                packed,
            );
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

/// AVX-512 encoder partition: 64 ranks per step, compressing each side with `VPCOMPRESSB` into
/// a register and storing whole vectors. Returns `k_right`.
///
/// # Safety
/// The CPU must support the AVX-512 set this module targets, `bm_out` must hold
/// `ranks.len().div_ceil(8)` bytes, and `left_out` and `right_out` must each hold
/// `ranks.len() + 64` bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2,popcnt")]
pub(super) unsafe fn partition_ranks_avx512(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
) -> usize {
    // SAFETY: the caller's contract is this function's.
    unsafe {
        partition_ranks_sides_avx512::<true, true>(ranks, pivot_rank, bm_out, left_out, right_out)
    }
}

/// [`partition_ranks_avx512`] that writes only the sides a child will read: a leaf child never
/// reads its ranks, so its compress and store are skipped (`LEFT`/`RIGHT` false). The bitmap and
/// return value are the same.
///
/// # Safety
/// As [`partition_ranks_avx512`], for each side that is written.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2,popcnt")]
pub(super) unsafe fn partition_ranks_sides_avx512<const LEFT: bool, const RIGHT: bool>(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
) -> usize {
    let len = ranks.len();
    debug_assert!(bm_out.len() >= len.div_ceil(8));
    debug_assert!(!LEFT || left_out.len() >= len + 64);
    debug_assert!(!RIGHT || right_out.len() >= len + 64);
    let vpivot = _mm512_set1_epi8(pivot_rank as i8);
    let src = ranks.as_ptr();
    let l_dst = left_out.as_mut_ptr();
    let r_dst = right_out.as_mut_ptr();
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
            let bytes = m.to_le_bytes();
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), bm.add(idx >> 3), rem.div_ceil(8));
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
/// each byte's top bit. Returns `true` if any output byte is `0xFF`.
///
/// # Safety
/// The CPU must support the AVX-512 set this module targets, and `dst` must hold `src.len()`
/// bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi2")]
pub(super) unsafe fn map_bytes_lut_avx512(src: &[u8], lut: &[u8; 256], dst: &mut [u8]) -> bool {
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
            hit |= _mm512_cmpeq_epi8_mask(r, ff) & live;
            _mm512_mask_storeu_epi8(dst.as_mut_ptr().add(idx).cast(), live, r);
        }
        idx += 64;
    }
    hit != 0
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
/// `data` must hold `n` rounded up to 64 bytes; this pads the tail with `0xFF`, which shifts to
/// zero and so counts nothing.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,gfni,avx512bitalg")]
unsafe fn hist_consume_bin(data: &mut [u8], n: usize, hist16: &mut [u16]) {
    let tail = n & 63;
    let mut blocks = n.div_ceil(64);
    if tail != 0 {
        data[n..(n - tail) + 64].fill(0xFF);
    }
    let one = _mm512_set1_epi64(1);
    let tp = unsafe { _mm512_loadu_si512(HIST_TP.as_ptr().cast()) };
    let bitrev = _mm512_set1_epi64(0x8040_2010_0804_0201_u64 as i64);
    let mut h0 = _mm512_setzero_si512();
    let mut h1 = _mm512_setzero_si512();
    let mut w0 = _mm512_setzero_si512();
    let mut w1 = _mm512_setzero_si512();
    let mut w2 = _mm512_setzero_si512();
    let mut p = data.as_ptr();
    // SAFETY: `blocks * 64` bytes of `data` are readable.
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
#[target_feature(
    enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,gfni,avx512bitalg,popcnt"
)]
pub(super) unsafe fn histogram_avx512(bytes: &[u8], counts: &mut [u64; 256], scratch: &mut [u8]) {
    debug_assert!(scratch.len() >= 4 * HIST_BIN_BYTES);
    let (bins, _) = scratch.split_at_mut(4 * HIST_BIN_BYTES);
    let (b0, rest) = bins.split_at_mut(HIST_BIN_BYTES);
    let (b1, rest) = rest.split_at_mut(HIST_BIN_BYTES);
    let (b2, b3) = rest.split_at_mut(HIST_BIN_BYTES);
    let bufs = [b0, b1, b2, b3];
    let morsel = _mm512_set1_epi64(0x2010_0102_0408_0000);
    let mut pos = 0usize;
    while bytes.len() - pos >= 64 {
        let mut hist16 = [0u16; 256];
        let round = (bytes.len() - pos).min(65_472) & !63;
        let mut cnt = [0usize; 4];
        let mut i = 0usize;
        while i < round {
            // SAFETY: `pos + i + 64 <= bytes.len()`; each buffer keeps 64 bytes of slack past
            // its count because it is drained at `HIST_BIN_BYTES - 64`.
            unsafe {
                let data = _mm512_loadu_si512(bytes.as_ptr().add(pos + i).cast());
                let bit7 = _mm512_movepi8_mask(data);
                let bit6 = _mm512_movepi8_mask(_mm512_add_epi8(data, data));
                let masks = [!(bit6 | bit7), bit6 & !bit7, bit7 & !bit6, bit7 & bit6];
                let d = _mm512_gf2p8affine_epi64_epi8::<0>(data, morsel);
                for b in 0..4 {
                    _mm512_storeu_si512(
                        bufs[b].as_mut_ptr().add(cnt[b]).cast(),
                        _mm512_maskz_compress_epi8(masks[b], d),
                    );
                    cnt[b] += masks[b].count_ones() as usize;
                    if cnt[b] >= HIST_BIN_BYTES - 64 {
                        hist_consume_bin(bufs[b], cnt[b], &mut hist16[64 * b..]);
                        cnt[b] = 0;
                    }
                }
            }
            i += 64;
        }
        pos += round;
        for b in 0..4 {
            if cnt[b] != 0 {
                // SAFETY: as above.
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
    for &b in &bytes[pos..] {
        counts[usize::from(b)] += 1;
    }
}

/// Lane order `15..=0`, to emit renormalization words from the highest lane down.
static REV16: [u32; 16] = [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0];

/// One 16-lane step of the static byte-rANS encoder: renormalizes lanes whose state reaches
/// `x_max`, writing their low words from the highest lane down to `out`, then codes `idx`.
/// Returns the number of words written.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2,popcnt")]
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
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2,bmi2,popcnt")]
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
