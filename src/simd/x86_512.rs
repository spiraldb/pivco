// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! `x86_64` AVX-512 wavelet-tree kernels (`F`, `BW`, `VL`, `VBMI`, `VBMI2`, plus `BMI2` and
//! `POPCNT`).
//!
//! Merges move 64 symbols per step with `VPEXPANDB`, reading each bitmap word straight from
//! memory. Flat subtrees unpack 64 codes per step with `VPMULTISHIFTQB`, rank partitions compress
//! 64 ranks per step with `VPCOMPRESSB`, histograms accumulate bit-plane counters with `GFNI` and
//! `AVX512_BITALG`, and rANS node bitmaps encode/decode 16 lanes per step with gathers.

use core::arch::x86_64::__m128i;
use core::arch::x86_64::__m512i;
use core::arch::x86_64::_CMP_GT_OQ;
use core::arch::x86_64::_CMP_LT_OQ;
use core::arch::x86_64::_bzhi_u32;
use core::arch::x86_64::_bzhi_u64;
use core::arch::x86_64::_mm_and_si128;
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
use core::arch::x86_64::_mm256_mask_storeu_epi16;
use core::arch::x86_64::_mm256_maskz_loadu_epi8;
use core::arch::x86_64::_mm256_maskz_loadu_epi16;
use core::arch::x86_64::_mm256_maskz_mov_epi8;
use core::arch::x86_64::_mm256_maskz_xor_epi32;
use core::arch::x86_64::_mm256_or_si256;
use core::arch::x86_64::_mm256_set1_epi8;
use core::arch::x86_64::_mm256_set1_epi16;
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
use core::arch::x86_64::_mm512_cmpeq_epi32_mask;
use core::arch::x86_64::_mm512_cmpge_epu8_mask;
use core::arch::x86_64::_mm512_cmpge_epu32_mask;
use core::arch::x86_64::_mm512_cmplt_epu32_mask;
use core::arch::x86_64::_mm512_cmpneq_epi32_mask;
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
use core::arch::x86_64::_mm512_mask_blend_ps;
use core::arch::x86_64::_mm512_mask_expand_epi8;
use core::arch::x86_64::_mm512_mask_i32gather_ps;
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
use core::arch::x86_64::_mm512_xor_si512;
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
/// Returns the total vector elements selected by `bm[..k]` (`vc`).
///
/// # Safety
///
/// As `merge_cst_side_raw`: `v_base` is valid for `v_len` reads, `out` is valid for `k` writes,
/// and any in-place `v_base` is derived from `out`. Tail loads are clamped to `v_len`.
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
        while idx < k {
            let (raw, valid) = bm_step(bmp, idx, k);
            let m = if INVERT { !raw & valid } else { raw };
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

#[inline]
#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn hist_load_one_hot(one: __m512i, p: *const u8, off: usize) -> __m512i {
    let raw = unsafe { _mm_loadu_si64(p.add(off)) };
    _mm512_sllv_epi64(one, _mm512_cvtepu8_epi64(raw))
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,gfni,avx512bitalg")]
fn hist_fold_plane(bitrev: __m512i, tp: __m512i, v: __m512i) -> __m512i {
    _mm512_popcnt_epi8(_mm512_gf2p8affine_epi64_epi8::<0>(
        bitrev,
        _mm512_permutexvar_epi8(tp, v),
    ))
}

/// Counts `n` six-bit morsels in `data` into 64 `u16` counters at `hist16`.
///
/// `data` must have `0..n` initialized and hold `n` rounded up to 64 bytes; this pads the tail
/// with `0xFF`, which shifts to zero and so counts nothing.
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
    // SAFETY: `blocks * 64` bytes of `data` are initialized (`0..n` by caller, `n..blocks*64` above).
    unsafe {
        while blocks > 0 {
            let m = blocks.min(31);
            blocks -= m;
            let mut w = _mm512_setzero_si512();
            for _ in 0..m {
                let x0 = hist_load_one_hot(one, p, 0);
                let x1 = hist_load_one_hot(one, p, 8);
                let x2 = hist_load_one_hot(one, p, 16);
                let x3 = hist_load_one_hot(one, p, 24);
                let x4 = hist_load_one_hot(one, p, 32);
                let x5 = hist_load_one_hot(one, p, 40);
                let x6 = hist_load_one_hot(one, p, 48);
                let x7 = hist_load_one_hot(one, p, 56);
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
        let w0 = hist_fold_plane(bitrev, tp, w0);
        let w1 = hist_fold_plane(bitrev, tp, w1);
        let w2 = hist_fold_plane(bitrev, tp, w2);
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
pub(super) unsafe fn histogram_avx512(
    bytes: &[u8],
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
                counts[g + j] = counts[g + j].saturating_add(u64::from(lo));
                counts[g + 16 + j] = counts[g + 16 + j].saturating_add(u64::from(hi));
                counts[g + 32 + j] = counts[g + 32 + j].saturating_add(u64::from(lo2));
                counts[g + 48 + j] = counts[g + 48 + j].saturating_add(u64::from(hi2));
            }
        }
    }
    for &b in &bytes[pos..] {
        let slot = usize::from(b);
        counts[slot] = counts[slot].saturating_add(1);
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
    // SAFETY: every index is a byte in `0..256`.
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
    // SAFETY: `REV16` holds 16 `u32`s.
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
pub(super) unsafe fn dp_sweep_row_avx512(
    row: &mut [f32],
    prow: &mut [MaybeUninit<u16>],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    level: usize,
    lam: f64,
    kap: &[f64],
    tc1: f32,
    dpt_parity: &[f32],
    dpt_stride: usize,
) {
    debug_assert!(row.len() > jcap && prow.len() > jcap);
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
        let a = ((level as f64) + lam * (((level - b) as f64) + kap[b])) as f32;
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
/// `jp2 in jlo..=jhi2`, `cost[nrow_off + jp2]` takes the source `cost[t1 * w + src_j]` with
/// `t1 = t0 + jp2`, plus the lone-leaf take `a0 * dp0[k1] + tcz` when `t1` and `k1 = 2 * jp2 + pp`
/// differ in parity (and `+inf` when that take has no leaf, `k1 == 0`).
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
pub(super) unsafe fn dp_double_row_avx512(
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
        let idx = _mm512_add_epi32(_mm512_mullo_epi32(t1, vw), src);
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
    let tab = unsafe { _mm512_loadu_si512(cp.cast()) };

    match d {
        2 => {
            let m03 = _mm512_set1_epi8(0x03);
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 128) };
                let o = unsafe { dst.add(b << 9) };
                let r0 = unsafe { _mm512_loadu_si512(blk.cast()) };
                let r1 = unsafe { _mm512_loadu_si512(blk.add(64).cast()) };
                unsafe {
                    _mm512_storeu_si512(
                        o.cast(),
                        _mm512_permutexvar_epi8(_mm512_and_si512(r0, m03), tab),
                    );
                    _mm512_storeu_si512(
                        o.add(64).cast(),
                        _mm512_permutexvar_epi8(
                            _mm512_and_si512(_mm512_srli_epi16::<2>(r0), m03),
                            tab,
                        ),
                    );
                    _mm512_storeu_si512(
                        o.add(128).cast(),
                        _mm512_permutexvar_epi8(
                            _mm512_and_si512(_mm512_srli_epi16::<4>(r0), m03),
                            tab,
                        ),
                    );
                    _mm512_storeu_si512(
                        o.add(192).cast(),
                        _mm512_permutexvar_epi8(
                            _mm512_and_si512(_mm512_srli_epi16::<6>(r0), m03),
                            tab,
                        ),
                    );
                    _mm512_storeu_si512(
                        o.add(256).cast(),
                        _mm512_permutexvar_epi8(_mm512_and_si512(r1, m03), tab),
                    );
                    _mm512_storeu_si512(
                        o.add(320).cast(),
                        _mm512_permutexvar_epi8(
                            _mm512_and_si512(_mm512_srli_epi16::<2>(r1), m03),
                            tab,
                        ),
                    );
                    _mm512_storeu_si512(
                        o.add(384).cast(),
                        _mm512_permutexvar_epi8(
                            _mm512_and_si512(_mm512_srli_epi16::<4>(r1), m03),
                            tab,
                        ),
                    );
                    _mm512_storeu_si512(
                        o.add(448).cast(),
                        _mm512_permutexvar_epi8(
                            _mm512_and_si512(_mm512_srli_epi16::<6>(r1), m03),
                            tab,
                        ),
                    );
                }
            }
        }
        3 => {
            let m07 = _mm512_set1_epi8(0x07);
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
                    _mm512_storeu_si512(
                        o.cast(),
                        _mm512_permutexvar_epi8(_mm512_and_si512(r0, m07), tab),
                    );
                    _mm512_storeu_si512(
                        o.add(64).cast(),
                        _mm512_permutexvar_epi8(
                            _mm512_and_si512(_mm512_srli_epi16::<3>(r0), m07),
                            tab,
                        ),
                    );
                    _mm512_storeu_si512(o.add(128).cast(), _mm512_permutexvar_epi8(v2, tab));
                    _mm512_storeu_si512(
                        o.add(192).cast(),
                        _mm512_permutexvar_epi8(
                            _mm512_and_si512(_mm512_srli_epi16::<1>(r1), m07),
                            tab,
                        ),
                    );
                    _mm512_storeu_si512(
                        o.add(256).cast(),
                        _mm512_permutexvar_epi8(
                            _mm512_and_si512(_mm512_srli_epi16::<4>(r1), m07),
                            tab,
                        ),
                    );
                    _mm512_storeu_si512(o.add(320).cast(), _mm512_permutexvar_epi8(v5, tab));
                    _mm512_storeu_si512(
                        o.add(384).cast(),
                        _mm512_permutexvar_epi8(
                            _mm512_and_si512(_mm512_srli_epi16::<2>(r2), m07),
                            tab,
                        ),
                    );
                    _mm512_storeu_si512(
                        o.add(448).cast(),
                        _mm512_permutexvar_epi8(
                            _mm512_and_si512(_mm512_srli_epi16::<5>(r2), m07),
                            tab,
                        ),
                    );
                }
            }
        }
        4 => {
            let m0f = _mm512_set1_epi8(0x0F);
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 256) };
                let o = unsafe { dst.add(b << 9) };
                let r0 = unsafe { _mm512_loadu_si512(blk.cast()) };
                let r1 = unsafe { _mm512_loadu_si512(blk.add(64).cast()) };
                let r2 = unsafe { _mm512_loadu_si512(blk.add(128).cast()) };
                let r3 = unsafe { _mm512_loadu_si512(blk.add(192).cast()) };
                unsafe {
                    _mm512_storeu_si512(
                        o.cast(),
                        _mm512_permutexvar_epi8(_mm512_and_si512(r0, m0f), tab),
                    );
                    _mm512_storeu_si512(
                        o.add(64).cast(),
                        _mm512_permutexvar_epi8(
                            _mm512_and_si512(_mm512_srli_epi16::<4>(r0), m0f),
                            tab,
                        ),
                    );
                    _mm512_storeu_si512(
                        o.add(128).cast(),
                        _mm512_permutexvar_epi8(_mm512_and_si512(r1, m0f), tab),
                    );
                    _mm512_storeu_si512(
                        o.add(192).cast(),
                        _mm512_permutexvar_epi8(
                            _mm512_and_si512(_mm512_srli_epi16::<4>(r1), m0f),
                            tab,
                        ),
                    );
                    _mm512_storeu_si512(
                        o.add(256).cast(),
                        _mm512_permutexvar_epi8(_mm512_and_si512(r2, m0f), tab),
                    );
                    _mm512_storeu_si512(
                        o.add(320).cast(),
                        _mm512_permutexvar_epi8(
                            _mm512_and_si512(_mm512_srli_epi16::<4>(r2), m0f),
                            tab,
                        ),
                    );
                    _mm512_storeu_si512(
                        o.add(384).cast(),
                        _mm512_permutexvar_epi8(_mm512_and_si512(r3, m0f), tab),
                    );
                    _mm512_storeu_si512(
                        o.add(448).cast(),
                        _mm512_permutexvar_epi8(
                            _mm512_and_si512(_mm512_srli_epi16::<4>(r3), m0f),
                            tab,
                        ),
                    );
                }
            }
        }
        5 => {
            let m1f = _mm512_set1_epi8(0x1F);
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
                let v0 = _mm512_and_si512(r0, m1f);
                let v1 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<5>(r0), m07),
                    _mm512_and_si512(_mm512_slli_epi16::<3>(r1), m18),
                );
                let v2 = _mm512_and_si512(_mm512_srli_epi16::<2>(r1), m1f);
                let v3 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<7>(r1), m01),
                    _mm512_and_si512(_mm512_slli_epi16::<1>(r2), m1e),
                );
                let v4 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<4>(r2), m0f),
                    _mm512_and_si512(_mm512_slli_epi16::<4>(r3), m10),
                );
                let v5 = _mm512_and_si512(_mm512_srli_epi16::<1>(r3), m1f);
                let v6 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<6>(r3), m03),
                    _mm512_and_si512(_mm512_slli_epi16::<2>(r4), m1c),
                );
                let v7 = _mm512_and_si512(_mm512_srli_epi16::<3>(r4), m1f);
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
            let m3f = _mm512_set1_epi8(0x3F);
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
                let v0 = _mm512_and_si512(r0, m3f);
                let v1 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<6>(r0), m03),
                    _mm512_and_si512(_mm512_slli_epi16::<2>(r1), m3c),
                );
                let v2 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<4>(r1), m0f),
                    _mm512_and_si512(_mm512_slli_epi16::<4>(r2), m30),
                );
                let v3 = _mm512_and_si512(_mm512_srli_epi16::<2>(r2), m3f);
                let v4 = _mm512_and_si512(r3, m3f);
                let v5 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<6>(r3), m03),
                    _mm512_and_si512(_mm512_slli_epi16::<2>(r4), m3c),
                );
                let v6 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<4>(r4), m0f),
                    _mm512_and_si512(_mm512_slli_epi16::<4>(r5), m30),
                );
                let v7 = _mm512_and_si512(_mm512_srli_epi16::<2>(r5), m3f);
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
            let m7f = _mm512_set1_epi8(0x7F);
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
                let v0 = _mm512_and_si512(r0, m7f);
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
                let v7 = _mm512_and_si512(_mm512_srli_epi16::<1>(r6), m7f);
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
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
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
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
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
