// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! `x86_64` AVX-512 wavelet-tree kernels (`F`, `BW`, `VL`, `VBMI`, `VBMI2`, plus `BMI2` and
//! `POPCNT`).
//!
//! Merges move 64 symbols per step with `VPEXPANDB`, reading each bitmap word straight from
//! memory. Flat subtrees unpack 64 codes per step with `VPMULTISHIFTQB`, rank partitions compress
//! 64 ranks per step with `VPCOMPRESSB`, histograms accumulate bit-plane counters with `GFNI` and
//! `AVX512_BITALG`, and rANS node bitmaps encode/decode 16 lanes per step with gathers.

use core::arch::x86_64::__m512i;
use core::arch::x86_64::_CMP_GT_OQ;
use core::arch::x86_64::_CMP_LT_OQ;
use core::arch::x86_64::_bzhi_u32;
use core::arch::x86_64::_bzhi_u64;
use core::arch::x86_64::_mm_cvtsi128_si64;
use core::arch::x86_64::_mm_loadu_si64;
use core::arch::x86_64::_mm_mask_storeu_epi8;
use core::arch::x86_64::_mm_maskz_loadu_epi8;
use core::arch::x86_64::_mm_set1_epi8;
use core::arch::x86_64::_mm_storeu_si128;
use core::arch::x86_64::_mm_xor_si128;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_castsi256_si128;
use core::arch::x86_64::_mm256_extracti128_si256;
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
use core::arch::x86_64::_mm512_castsi256_si512;
use core::arch::x86_64::_mm512_castsi512_si256;
use core::arch::x86_64::_mm512_cmp_ps_mask;
use core::arch::x86_64::_mm512_cmpeq_epi8_mask;
use core::arch::x86_64::_mm512_cmpeq_epi32_mask;
use core::arch::x86_64::_mm512_cmpge_epu8_mask;
use core::arch::x86_64::_mm512_cmpge_epu32_mask;
use core::arch::x86_64::_mm512_cmplt_epu32_mask;
use core::arch::x86_64::_mm512_cmpneq_epi8_mask;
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
use core::arch::x86_64::_mm512_madd_epi16;
use core::arch::x86_64::_mm512_maddubs_epi16;
use core::arch::x86_64::_mm512_mask_blend_epi8;
use core::arch::x86_64::_mm512_mask_blend_ps;
use core::arch::x86_64::_mm512_mask_compress_epi8;
use core::arch::x86_64::_mm512_mask_expand_epi8;
use core::arch::x86_64::_mm512_mask_expandloadu_epi8;
use core::arch::x86_64::_mm512_mask_i32gather_ps;
use core::arch::x86_64::_mm512_mask_or_epi32;
use core::arch::x86_64::_mm512_mask_srli_epi32;
use core::arch::x86_64::_mm512_mask_storeu_epi8;
use core::arch::x86_64::_mm512_mask_storeu_ps;
use core::arch::x86_64::_mm512_mask_sub_epi32;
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
use core::arch::x86_64::_mm512_setzero_ps;
use core::arch::x86_64::_mm512_setzero_si512;
use core::arch::x86_64::_mm512_slli_epi16;
use core::arch::x86_64::_mm512_slli_epi32;
use core::arch::x86_64::_mm512_slli_epi64;
use core::arch::x86_64::_mm512_sllv_epi64;
use core::arch::x86_64::_mm512_srli_epi16;
use core::arch::x86_64::_mm512_srli_epi32;
use core::arch::x86_64::_mm512_srli_epi64;
use core::arch::x86_64::_mm512_storeu_si512;
use core::arch::x86_64::_mm512_sub_epi8;
use core::arch::x86_64::_mm512_sub_epi32;
use core::arch::x86_64::_mm512_ternarylogic_epi32;
use core::arch::x86_64::_mm512_ternarylogic_epi64;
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

// Replicate a narrow code alphabet across the 64-byte lookup table. VPERMB
// then discards the unwanted high bits as part of its native index wrapping.
const fn flat_lookup_indices() -> [[u8; 64]; 7] {
    let mut tables = [[0u8; 64]; 7];
    let mut d = 2;
    while d <= 6 {
        let mut j = 0;
        while j < 64 {
            tables[d][j] = (j & ((1 << d) - 1)) as u8;
            j += 1;
        }
        d += 1;
    }
    tables
}

static FLAT_LOOKUP_INDICES: [[u8; 64]; 7] = flat_lookup_indices();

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

/// Finds the first symbol outside an alphabet with distinct low nibbles.
///
/// # Safety
/// CPU supports AVX-512 VBMI, and `table` exactly represents `seen_bits`.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
pub(super) unsafe fn find_first_unseen_nibbles(
    bytes: &[u8],
    seen_bits: &[u8; 32],
    table: &[u8; 16],
) -> Option<usize> {
    use core::arch::x86_64::{_mm_loadu_si128, _mm512_broadcast_i32x4, _mm512_cmpeq_epi8_mask};
    // SAFETY: The lookup is initialized, and every full vector load stays in
    // bytes. A repeated 16-byte table makes VPERMB ignore the high nibble;
    // comparing the complete source byte rejects every non-member.
    unsafe {
        let lut = _mm512_broadcast_i32x4(_mm_loadu_si128(table.as_ptr().cast()));
        let mut idx = 0;
        while idx + 256 <= bytes.len() {
            macro_rules! known {
                ($off:literal) => {{
                    let v = _mm512_loadu_si512(bytes.as_ptr().add(idx + $off).cast());
                    _mm512_cmpeq_epi8_mask(_mm512_permutexvar_epi8(v, lut), v)
                }};
            }
            if known!(0) & known!(64) & known!(128) & known!(192) != u64::MAX {
                return bytes[idx..idx + 256]
                    .iter()
                    .position(|&b| seen_bits[usize::from(b >> 3)] & (1u8 << (b & 7)) == 0)
                    .map(|off| idx + off);
            }
            idx += 256;
        }
        while idx + 64 <= bytes.len() {
            let v = _mm512_loadu_si512(bytes.as_ptr().add(idx).cast());
            let missing = !_mm512_cmpeq_epi8_mask(_mm512_permutexvar_epi8(v, lut), v);
            if missing != 0 {
                return Some(idx + missing.trailing_zeros() as usize);
            }
            idx += 64;
        }
        bytes[idx..]
            .iter()
            .position(|&b| seen_bits[usize::from(b >> 3)] & (1u8 << (b & 7)) == 0)
            .map(|off| idx + off)
    }
}

/// Unpacks two nibbles per source byte with one widening load per 64 symbols.
///
/// # Safety
/// CPU supports the declared features, `packed` covers `ceil(n/2)` bytes and
/// `out` covers `n` writable bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi2")]
pub(super) unsafe fn unpack_flat_d4_avx512(n: usize, packed: &[u8], c2s: &[u8; 64], out: *mut u8) {
    use core::arch::x86_64::{_mm_loadu_si128, _mm512_broadcast_i32x4, _mm512_cvtepu8_epi16};
    // SAFETY: The lookup has 16 initialized symbols. Prefix and bulk loads need
    // exactly 32 packed bytes; tail loads/stores mask out every remaining lane.
    unsafe {
        let lut = _mm512_broadcast_i32x4(_mm_loadu_si128(c2s.as_ptr().cast()));
        macro_rules! decode {
            ($raw:expr) => {{
                let words = _mm512_cvtepu8_epi16($raw);
                // The low nibble remains in each low byte; shifting puts the
                // high nibble in the high byte. The repeated LUT ignores the
                // other bits via VPERMB's six-bit index wrapping.
                let codes = _mm512_or_si512(words, _mm512_slli_epi16::<4>(words));
                _mm512_permutexvar_epi8(codes, lut)
            }};
        }
        let p = packed.as_ptr();
        let mut i = 0;
        let mut byte = 0;
        let lead = out.align_offset(64);
        if n >= 1024 && lead != 0 && lead.is_multiple_of(2) {
            let syms = decode!(_mm256_loadu_si256(p.cast()));
            _mm512_mask_storeu_epi8(out.cast(), low_mask(lead), syms);
            i = lead;
            byte = lead / 2;
        }
        // Four independent groups amortize cursor/loop instructions and keep
        // the widening and lookup pipelines occupied without extra input reads.
        while i + 256 <= n {
            let syms0 = decode!(_mm256_loadu_si256(p.add(byte).cast()));
            let syms1 = decode!(_mm256_loadu_si256(p.add(byte + 32).cast()));
            let syms2 = decode!(_mm256_loadu_si256(p.add(byte + 64).cast()));
            let syms3 = decode!(_mm256_loadu_si256(p.add(byte + 96).cast()));
            _mm512_storeu_si512(out.add(i).cast(), syms0);
            _mm512_storeu_si512(out.add(i + 64).cast(), syms1);
            _mm512_storeu_si512(out.add(i + 128).cast(), syms2);
            _mm512_storeu_si512(out.add(i + 192).cast(), syms3);
            i += 256;
            byte += 128;
        }
        while i + 64 <= n {
            let syms = decode!(_mm256_loadu_si256(p.add(byte).cast()));
            _mm512_storeu_si512(out.add(i).cast(), syms);
            i += 64;
            byte += 32;
        }
        if i < n {
            let raw =
                _mm256_maskz_loadu_epi8(low_mask((n - i).div_ceil(2)) as u32, p.add(byte).cast());
            _mm512_mask_storeu_epi8(out.add(i).cast(), low_mask(n - i), decode!(raw));
        }
    }
}

/// Unpacks six-bit codes using a fixed 48-byte input window per 64 symbols.
///
/// # Safety
/// CPU supports the declared features, `packed` covers `ceil(6*n/8)` bytes and
/// `out` covers `n` writable bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi2")]
pub(super) unsafe fn unpack_flat_d6_avx512(n: usize, packed: &[u8], c2s: &[u8; 64], out: *mut u8) {
    use core::arch::x86_64::_mm512_maskz_loadu_epi64;
    let (spread, shifts) = &FLAT_TABLES[6];
    // SAFETY: Lookup vectors contain 64 bytes. Full groups read exactly six
    // qwords, so no loop-time physical-window check or input overread is needed.
    // Partial groups mask every input byte and output byte to its logical bound.
    unsafe {
        let spread = _mm512_loadu_si512(spread.as_ptr().cast());
        let shifts = _mm512_loadu_si512(shifts.as_ptr().cast());
        let lut = _mm512_loadu_si512(c2s.as_ptr().cast());
        macro_rules! decode {
            ($raw:expr) => {{
                let codes =
                    _mm512_multishift_epi64_epi8(shifts, _mm512_permutexvar_epi8(spread, $raw));
                // VPERMB uses exactly the low six bits of each code.
                _mm512_permutexvar_epi8(codes, lut)
            }};
        }
        let p = packed.as_ptr();
        let mut i = 0;
        let mut byte = 0;
        let lead = out.align_offset(64);
        if n >= 1024 && lead != 0 && lead.is_multiple_of(4) {
            let syms = decode!(_mm512_maskz_loadu_epi64(0x3F, p.cast()));
            _mm512_mask_storeu_epi8(out.cast(), low_mask(lead), syms);
            i = lead;
            byte = lead * 6 / 8;
        }
        while i + 64 <= n {
            let syms = decode!(_mm512_maskz_loadu_epi64(0x3F, p.add(byte).cast()));
            _mm512_storeu_si512(out.add(i).cast(), syms);
            i += 64;
            byte += 48;
        }
        if i < n {
            let raw =
                _mm512_maskz_loadu_epi8(low_mask(((n - i) * 6).div_ceil(8)), p.add(byte).cast());
            _mm512_mask_storeu_epi8(out.add(i).cast(), low_mask(n - i), decode!(raw));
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
    // SAFETY: Each row has 64 initialized indices in the alphabet's range.
    let lookup_indices = unsafe { _mm512_loadu_si512(FLAT_LOOKUP_INDICES[du].as_ptr().cast()) };
    let lut = _mm512_permutexvar_epi8(lookup_indices, lut);
    let step = 8 * du;
    let mut i = 0usize;
    let mut byte = 0usize;
    let lead = out.align_offset(64);
    if n >= 1024 && lead != 0 && lead.is_multiple_of(8) {
        // SAFETY: n >= 1024 covers the first 64 codes; the masked store writes
        // only the prefix. Whole groups of eight codes end on a packed-byte boundary.
        unsafe {
            let src = raw_window(packed, 0);
            let codes = _mm512_multishift_epi64_epi8(shifts, _mm512_permutexvar_epi8(spread, src));
            let syms = _mm512_permutexvar_epi8(codes, lut);
            _mm512_mask_storeu_epi8(out.cast(), low_mask(lead), syms);
        }
        i = lead;
        byte = lead * du / 8;
    }
    while i < n {
        // SAFETY: AVX-512 is enabled here; the load is masked to `packed`.
        let src = unsafe { raw_window(packed, byte) };
        let codes = _mm512_multishift_epi64_epi8(shifts, _mm512_permutexvar_epi8(spread, src));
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
    // VPERMI2B already wraps indices to seven bits over the two source tables.
    let mut i = 0usize;
    let mut byte = 0usize;
    let lead = out.align_offset(64);
    if n >= 1024 && lead != 0 && lead.is_multiple_of(8) {
        // SAFETY: The first 64 codes exist and the masked prefix store is bounded.
        unsafe {
            let src = raw_window(packed, 0);
            let codes = _mm512_multishift_epi64_epi8(shifts, _mm512_permutexvar_epi8(spread, src));
            let syms = _mm512_permutex2var_epi8(lut_lo, codes, lut_hi);
            _mm512_mask_storeu_epi8(out.cast(), low_mask(lead), syms);
        }
        i = lead;
        byte = lead * 7 / 8;
    }
    while i < n {
        // SAFETY: AVX-512 is enabled here; the load is masked to `packed`.
        let src = unsafe { raw_window(packed, byte) };
        let codes = _mm512_multishift_epi64_epi8(shifts, _mm512_permutexvar_epi8(spread, src));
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
/// Packs 64 `D`-bit flat-subtree codes `(ranks[i] - base_rank)` per AVX-512 step into `out_ptr`
/// for any `d` in `2..=8`, returning the number of codes packed (a multiple of 64).
///
/// # Safety
///
/// The CPU must support `AVX512F+BW+VL+VBMI+VBMI2`, and `out_ptr` must hold at least
/// `(ranks.len() * usize::from(d)).div_ceil(8)` bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2")]
pub(super) unsafe fn pack_flat_codes_avx512(
    d: u8,
    ranks: &[u8],
    base_rank: u8,
    out_ptr: *mut u8,
) -> usize {
    match d {
        // SAFETY: `d` selects the matching bit-width kernel; `out_ptr` holds `ceil(len * d / 8)`.
        2 => unsafe { pack_flat_d2_avx512(ranks, base_rank, out_ptr) },
        3 => unsafe { pack_flat_d3_avx512(ranks, base_rank, out_ptr) },
        4 => unsafe { pack_flat_d4_avx512(ranks, base_rank, out_ptr) },
        5 => unsafe { pack_flat_ryg_avx512::<5, 12>(ranks, base_rank, &PACK5_GATHER, out_ptr) },
        6 => unsafe { pack_flat_ryg_avx512::<6, 8>(ranks, base_rank, &PACK6_GATHER, out_ptr) },
        7 => unsafe { pack_flat_ryg_avx512::<7, 4>(ranks, base_rank, &PACK7_GATHER, out_ptr) },
        8 => unsafe { pack_flat_d8_avx512(ranks, base_rank, out_ptr) },
        _ => 0,
    }
}

/// D=2: 4x `VPERMB` gather at stride 4 + shift + OR (64 codes -> 16 bytes per iter).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
unsafe fn pack_flat_d2_avx512(ranks: &[u8], base_rank: u8, out_ptr: *mut u8) -> usize {
    const fn d2_shuf(offset: u8) -> [u8; 64] {
        let mut t = [0u8; 64];
        let mut j = 0;
        while j < 16 {
            t[j] = (j as u8) * 4 + offset;
            j += 1;
        }
        t
    }
    static SHUF0: [u8; 64] = d2_shuf(0);
    static SHUF1: [u8; 64] = d2_shuf(1);
    static SHUF2: [u8; 64] = d2_shuf(2);
    static SHUF3: [u8; 64] = d2_shuf(3);

    let base = _mm512_set1_epi8(base_rank as i8);
    let mask2 = _mm512_set1_epi8(0x03);
    // SAFETY: each static table is 64 bytes.
    let (s0, s1, s2, s3) = unsafe {
        (
            _mm512_loadu_si512(SHUF0.as_ptr().cast()),
            _mm512_loadu_si512(SHUF1.as_ptr().cast()),
            _mm512_loadu_si512(SHUF2.as_ptr().cast()),
            _mm512_loadu_si512(SHUF3.as_ptr().cast()),
        )
    };
    let mut i = 0usize;
    while i + 64 <= ranks.len() {
        // SAFETY: `i + 64 <= ranks.len()`; 16 output bytes lie within `(ranks.len() * 2).div_ceil(8)`.
        unsafe {
            let cb = _mm512_and_si512(
                _mm512_sub_epi8(_mm512_loadu_si512(ranks.as_ptr().add(i).cast()), base),
                mask2,
            );
            let g0 = _mm512_permutexvar_epi8(s0, cb);
            let g1 = _mm512_permutexvar_epi8(s1, cb);
            let g2 = _mm512_permutexvar_epi8(s2, cb);
            let g3 = _mm512_permutexvar_epi8(s3, cb);
            let packed = _mm512_or_si512(
                _mm512_or_si512(g0, _mm512_slli_epi32::<2>(g1)),
                _mm512_or_si512(_mm512_slli_epi32::<4>(g2), _mm512_slli_epi32::<6>(g3)),
            );
            _mm512_mask_storeu_epi8(out_ptr.add(i >> 2).cast(), 0xFFFF, packed);
        }
        i += 64;
    }
    i
}

/// D=3: 4-group `VPMULTISHIFTQB` + `VPERMB` compact (64 codes -> 24 bytes per iter,
/// `avx512_pack.h:129-158`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
unsafe fn pack_flat_d3_avx512(ranks: &[u8], base_rank: u8, out_ptr: *mut u8) -> usize {
    let base = _mm512_set1_epi8(base_rank as i8);
    let ma = _mm512_set1_epi64(0x0000_0007_0000_0007_u64 as i64);
    let mb = _mm512_set1_epi64(0x0000_0700_0000_0700_u64 as i64);
    let mc = _mm512_set1_epi64(0x0007_0000_0007_0000_u64 as i64);
    let md = _mm512_set1_epi64(0x0700_0000_0700_0000_u64 as i64);
    let ca = _mm512_set1_epi64(0x0000_0000_0008_1C00_u64 as i64);
    let cb_ctrl = _mm512_set1_epi64(0x0000_0000_0029_2105_u64 as i64);
    let cc = _mm512_set1_epi64(0x0000_0000_002E_120A_u64 as i64);
    let cd = _mm512_set1_epi64(0x0000_0000_0033_1700_u64 as i64);
    // SAFETY: `PACK3_GATHER` is 64 bytes.
    let gather = unsafe { _mm512_loadu_si512(PACK3_GATHER.as_ptr().cast()) };
    let mut i = 0usize;
    while i + 64 <= ranks.len() {
        // SAFETY: `i + 64 <= ranks.len()`; 24 output bytes lie within `(ranks.len() * 3).div_ceil(8)`.
        unsafe {
            let cb = _mm512_sub_epi8(_mm512_loadu_si512(ranks.as_ptr().add(i).cast()), base);
            let g0 = _mm512_multishift_epi64_epi8(ca, _mm512_and_si512(cb, ma));
            let g1 = _mm512_multishift_epi64_epi8(cb_ctrl, _mm512_and_si512(cb, mb));
            let g2 = _mm512_multishift_epi64_epi8(cc, _mm512_and_si512(cb, mc));
            let g3 = _mm512_multishift_epi64_epi8(cd, _mm512_and_si512(cb, md));
            let packed = _mm512_or_si512(_mm512_or_si512(g0, g1), _mm512_or_si512(g2, g3));
            let compact = _mm512_permutexvar_epi8(gather, packed);
            _mm512_mask_storeu_epi8(out_ptr.add((i * 3) >> 3).cast(), 0x00FF_FFFF, compact);
        }
        i += 64;
    }
    i
}

/// D=4: 2x `VPERMB` gather at stride 2 + shift + OR (64 codes -> 32 bytes per iter).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
unsafe fn pack_flat_d4_avx512(ranks: &[u8], base_rank: u8, out_ptr: *mut u8) -> usize {
    const fn d4_shuf(offset: u8) -> [u8; 64] {
        let mut t = [0u8; 64];
        let mut j = 0;
        while j < 32 {
            t[j] = (j as u8) * 2 + offset;
            j += 1;
        }
        t
    }
    static SHUF0: [u8; 64] = d4_shuf(0);
    static SHUF1: [u8; 64] = d4_shuf(1);

    let base = _mm512_set1_epi8(base_rank as i8);
    let mask4 = _mm512_set1_epi8(0x0F);
    // SAFETY: each static table is 64 bytes.
    let (s0, s1) = unsafe {
        (
            _mm512_loadu_si512(SHUF0.as_ptr().cast()),
            _mm512_loadu_si512(SHUF1.as_ptr().cast()),
        )
    };
    let mut i = 0usize;
    while i + 64 <= ranks.len() {
        // SAFETY: `i + 64 <= ranks.len()`; 32 output bytes lie within `(ranks.len() * 4).div_ceil(8)`.
        unsafe {
            let cb = _mm512_and_si512(
                _mm512_sub_epi8(_mm512_loadu_si512(ranks.as_ptr().add(i).cast()), base),
                mask4,
            );
            let g0 = _mm512_permutexvar_epi8(s0, cb);
            let g1 = _mm512_permutexvar_epi8(s1, cb);
            let packed = _mm512_or_si512(g0, _mm512_slli_epi32::<4>(g1));
            _mm512_mask_storeu_epi8(out_ptr.add(i >> 1).cast(), 0xFFFF_FFFF, packed);
        }
        i += 64;
    }
    i
}

/// D=5/6/7: `ryg` multiply-as-shift (`VPMADDUBSW` + `VPMADDWD` + `VPSRLQ` + `VPTERNLOGQ` +
/// `VPERMB`, 64 codes -> `8 * D` bytes per iter, `avx512_pack.h:213-242`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
unsafe fn pack_flat_ryg_avx512<const D: usize, const SHIFT: u32>(
    ranks: &[u8],
    base_rank: u8,
    gather_tab: &[u8; 64],
    out_ptr: *mut u8,
) -> usize {
    let base = _mm512_set1_epi8(base_rank as i8);
    let mask_d = _mm512_set1_epi8(((1u8 << D) - 1) as i8);
    let c0 = _mm512_set1_epi16((((1u16 << D) << 8) | 1) as i16);
    let c1 = _mm512_set1_epi32((((1u32 << (2 * D)) << 16) | 1) as i32);
    let c3 = _mm512_set1_epi64(((1u64 << (4 * D)) - 1) as i64);
    let store_mask = (1u64 << (8 * D)) - 1;
    // SAFETY: `gather_tab` is 64 bytes.
    let gather = unsafe { _mm512_loadu_si512(gather_tab.as_ptr().cast()) };
    let mut i = 0usize;
    while i + 64 <= ranks.len() {
        // SAFETY: `i + 64 <= ranks.len()`; `8 * D` output bytes lie within `ceil(len * D / 8)`.
        unsafe {
            let cb = _mm512_and_si512(
                _mm512_sub_epi8(_mm512_loadu_si512(ranks.as_ptr().add(i).cast()), base),
                mask_d,
            );
            let x = _mm512_maddubs_epi16(c0, cb);
            let x = _mm512_madd_epi16(x, c1);
            let xs = _mm512_srli_epi64::<SHIFT>(x);
            let x = _mm512_ternarylogic_epi64::<0xE4>(x, xs, c3);
            let compact = _mm512_permutexvar_epi8(gather, x);
            _mm512_mask_storeu_epi8(out_ptr.add((i * D) >> 3).cast(), store_mask, compact);
        }
        i += 64;
    }
    i
}

/// D=8: byte-aligned 64B/iter `VPSUBB` + `VMOVDQU64` (or `memcpy` when `base_rank == 0`).
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn pack_flat_d8_avx512(ranks: &[u8], base_rank: u8, out_ptr: *mut u8) -> usize {
    if base_rank == 0 {
        // SAFETY: `out_ptr` holds `ranks.len()` bytes and does not overlap `ranks`.
        unsafe { core::ptr::copy_nonoverlapping(ranks.as_ptr(), out_ptr, ranks.len()) };
        return ranks.len();
    }
    let base = _mm512_set1_epi8(base_rank as i8);
    let mut i = 0usize;
    while i + 64 <= ranks.len() {
        // SAFETY: `i + 64 <= ranks.len()` for both `ranks` and `out_ptr`.
        unsafe {
            let v = _mm512_sub_epi8(_mm512_loadu_si512(ranks.as_ptr().add(i).cast()), base);
            _mm512_storeu_si512(out_ptr.add(i).cast(), v);
        }
        i += 64;
    }
    i
}

const fn pack_compact_tab(d: usize) -> [u8; 64] {
    let mut t = [0u8; 64];
    let mut j = 0;
    while j < 8 * d {
        t[j] = ((j / d) * 8 + j % d) as u8;
        j += 1;
    }
    t
}

/// `VPERMB` indices that keep the low `D` bytes of each qword, packed together.
static PACK3_GATHER: [u8; 64] = pack_compact_tab(3);
static PACK5_GATHER: [u8; 64] = pack_compact_tab(5);
static PACK6_GATHER: [u8; 64] = pack_compact_tab(6);
static PACK7_GATHER: [u8; 64] = pack_compact_tab(7);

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

/// AVX-512 encoder partition: 64 ranks per step, compressing each kept side (`LEFT`/`RIGHT`) with
/// `VPCOMPRESSB` into a register and storing whole vectors. A leaf child never reads its ranks, so
/// its compress and store are skipped when its flag is `false`. Returns `k_right`.
///
/// # Safety
/// The CPU must support the AVX-512 set this module targets, `bm_out` must hold
/// `ranks.len().div_ceil(8)` bytes, and each written output (`left_out` when `LEFT`, `right_out`
/// when `RIGHT`) must hold `ranks.len() + 64` bytes.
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
                // `mask_compress(v, ...)` instead of `maskz_compress` avoids the Zen 4/5
                // false-dependency stall; lanes past `popcount` are overwritten by the next store.
                _mm512_storeu_si512(r_dst.add(rc).cast(), _mm512_mask_compress_epi8(v, m, v));
            }
            if LEFT {
                _mm512_storeu_si512(l_dst.add(lc).cast(), _mm512_mask_compress_epi8(v, !m, v));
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
                _mm512_storeu_si512(r_dst.add(rc).cast(), _mm512_mask_compress_epi8(v, m, v));
            }
            if LEFT {
                _mm512_storeu_si512(
                    l_dst.add(lc).cast(),
                    _mm512_mask_compress_epi8(v, !m & live, v),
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
/// each byte's top bit. When `CHECK_FF` is `true`, returns `true` iff any output byte is `0xFF`.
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
    while idx + 64 <= len {
        // SAFETY: `idx + 64 <= len` for both `src` and `dst`.
        unsafe {
            let v = _mm512_loadu_si512(src.as_ptr().add(idx).cast());
            let lo = _mm512_permutex2var_epi8(t0, v, t1);
            let hi = _mm512_permutex2var_epi8(t2, v, t3);
            let r = _mm512_mask_blend_epi8(_mm512_movepi8_mask(v), lo, hi);
            if CHECK_FF {
                hit |= _mm512_cmpeq_epi8_mask(r, ff);
            }
            _mm512_storeu_si512(dst.as_mut_ptr().add(idx).cast(), r);
        }
        idx += 64;
    }
    if idx < len {
        let live = _bzhi_u64(!0, (len - idx) as u32);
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
    }
    CHECK_FF && hit != 0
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

/// Returns `true` iff every byte in `bytes` equals `expected`, scanning 64 bytes per AVX-512 step.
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
const HIST_SCRATCH_BYTES: usize = 4 * HIST_BIN_BYTES;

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
unsafe fn histogram_avx512(bytes: &[u8], counts: &mut [u64; 256], scratch: &mut [MaybeUninit<u8>]) {
    let (blocks, tail) = bytes.as_chunks::<64>();
    // SAFETY: Each iterator item is a complete, readable 64-byte block.
    unsafe { histogram_blocks_avx512(blocks.iter(), counts, scratch) };
    for &b in tail {
        counts[usize::from(b)] += 1;
    }
}

#[inline]
#[target_feature(
    enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,avx512bitalg,gfni,popcnt"
)]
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
                            _mm512_mask_compress_epi8(d, masks[$b], d),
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

/// Runs `f` with a `HIST_SCRATCH_BYTES` uninitialized buffer off the caller's stack.
/// On `std` builds, reuses a per-thread heap allocation to avoid per-call allocator overhead
/// without risking stack overflow on small thread stacks.
#[inline]
fn with_hist_scratch(f: impl FnOnce(&mut [MaybeUninit<u8>])) {
    #[cfg(feature = "std")]
    let mut f = Some(f);
    #[cfg(feature = "std")]
    {
        use alloc::boxed::Box;
        use core::cell::RefCell;
        std::thread_local! {
            static SCRATCH: RefCell<Box<[MaybeUninit<u8>]>> = RefCell::new(
                alloc::vec::Vec::with_capacity(HIST_SCRATCH_BYTES).into_boxed_slice(),
            );
        }
        let ran = SCRATCH
            .try_with(|cell| {
                if let Ok(mut buf) = cell.try_borrow_mut() {
                    if buf.len() < HIST_SCRATCH_BYTES {
                        let mut v = alloc::vec::Vec::with_capacity(HIST_SCRATCH_BYTES);
                        // SAFETY: `MaybeUninit<u8>` requires no initialization.
                        unsafe { v.set_len(HIST_SCRATCH_BYTES) };
                        *buf = v.into_boxed_slice();
                    }
                    if let Some(f) = f.take() {
                        f(&mut buf[..HIST_SCRATCH_BYTES]);
                    }
                    true
                } else {
                    false
                }
            })
            .unwrap_or(false);
        if ran {
            return;
        }
    }
    let mut scratch = alloc::vec::Vec::with_capacity(HIST_SCRATCH_BYTES);
    #[cfg(feature = "std")]
    if let Some(f) = f {
        f(&mut scratch.spare_capacity_mut()[..HIST_SCRATCH_BYTES]);
    }
    #[cfg(not(feature = "std"))]
    f(&mut scratch.spare_capacity_mut()[..HIST_SCRATCH_BYTES]);
}

/// Counts using a reusable heap scratch buffer, separate from scalar and AVX2 callers.
///
/// # Safety
/// The CPU feature and count-overflow requirements are those of [`histogram_avx512`].
#[inline(never)]
#[target_feature(
    enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,gfni,avx512bitalg,popcnt"
)]
pub(super) unsafe fn histogram_stack_avx512(bytes: &[u8], counts: &mut [u64; 256]) {
    with_hist_scratch(|scratch| {
        // SAFETY: `with_hist_scratch` supplies `HIST_SCRATCH_BYTES` bytes; the bin writer
        // initializes every live prefix, and `hist_consume_bin` initializes rounded tails.
        unsafe { histogram_avx512(bytes, counts, scratch) };
    });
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
    a_row: &[f32; 9],
    tc1: f32,
    dpt_parity: &[f32],
    dpt_stride: usize,
) {
    debug_assert!(row.len() > jcap && prow.len() > jcap);
    if jcap < 128 && dpt_stride > jcap && bmax <= 8 {
        // SAFETY: Same initialized bounds as this sweep; the width and stride guards
        // ensure all live lanes fit the register specialization.
        unsafe {
            super::x86_dp::sweep_avx512(
                row, prow, jcap, border, bmax, a_row, tc1, dpt_parity, dpt_stride,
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
        let a = a_row[b];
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

#[path = "x86_512_leaf.rs"]
mod leaf;
pub(super) use leaf::partition_leaf_child_avx512;

#[path = "x86_512_encode_spine.rs"]
mod encode_spine;
pub(super) use encode_spine::encode_spine_bits_fast;

/// Moves an overlapping PH body toward the start of its allocation.
///
/// # Safety
/// CPU supports avx512f; both pointers share provenance over an allocation, source covers
/// `len` initialized bytes, destination covers `len` writable bytes, and dst <= src.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn shift_ph_body_left(src: *const u8, dst: *mut u8, len: usize) {
    let mut i = 0;
    // SAFETY: Complete vector batches stay in bounds. All source bytes in first batch
    // are loaded before its overlapping stores; stores cannot reach the next batch.
    unsafe {
        while i + 256 <= len {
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
        while i + 64 <= len {
            let v = _mm512_loadu_si512(src.add(i).cast());
            _mm512_storeu_si512(dst.add(i).cast(), v);
            i += 64;
        }
        core::ptr::copy(src.add(i), dst.add(i), len - i);
    }
}

/// Doubling transition over rows with t/2+1 columns. Row t starts at
/// floor((t+1)/2)*floor((t+2)/2); arithmetic/rounding match the rectangular kernel.
///
/// # Safety
/// Target features are available. Every unmasked scalar-equivalent source is initialized;
/// `nrow_off+jhi2` is in cost and `2*jhi2+pp` is in dp0. Rows follow the triangular layout.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn dp_double_row_triangular_avx512(
    cost: &mut [MaybeUninit<f32>],
    nrow_off: usize,
    jlo: usize,
    jhi2: usize,
    t0: usize,
    pp: usize,
    a0: f32,
    tcz: f32,
    dp0: &[f32],
) {
    use core::arch::x86_64::_mm512_srli_epi32;
    debug_assert!(nrow_off + jhi2 < cost.len() && 2 * jhi2 + pp < dp0.len());
    let base = cost.as_mut_ptr().cast::<f32>();
    let iota = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    let one = _mm512_set1_epi32(1);
    let vpp = _mm512_set1_epi32(pp as i32);
    let vt0 = _mm512_set1_epi32(t0 as i32);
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
        let idx = _mm512_add_epi32(
            _mm512_mullo_epi32(
                _mm512_srli_epi32::<1>(_mm512_add_epi32(t1, one)),
                _mm512_srli_epi32::<1>(_mm512_add_epi32(_mm512_add_epi32(t1, one), one)),
            ),
            src,
        );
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
