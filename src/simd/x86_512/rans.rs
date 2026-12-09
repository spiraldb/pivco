// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! AVX-512 static byte-rANS encode/decode and bitmap-word helper kernels.

use core::arch::x86_64::__m128i;
use core::arch::x86_64::__m512i;
use core::arch::x86_64::_mm_cvtsi32_si128;
use core::arch::x86_64::_mm_mask_storeu_epi8;
use core::arch::x86_64::_mm_set1_epi8;
use core::arch::x86_64::_mm_srli_si128;
use core::arch::x86_64::_mm_storeu_si128;
use core::arch::x86_64::_mm_testz_si128;
use core::arch::x86_64::_mm_xor_si128;
use core::arch::x86_64::_mm256_castsi256_si128;
use core::arch::x86_64::_mm256_cvtepu8_epi32;
use core::arch::x86_64::_mm256_extracti128_si256;
use core::arch::x86_64::_mm256_loadu_si256;
use core::arch::x86_64::_mm256_maskz_loadu_epi16;
use core::arch::x86_64::_mm256_set1_epi8;
use core::arch::x86_64::_mm256_storeu_si256;
use core::arch::x86_64::_mm256_xor_si256;
use core::arch::x86_64::_mm512_add_epi32;
use core::arch::x86_64::_mm512_and_si512;
use core::arch::x86_64::_mm512_castsi512_si256;
use core::arch::x86_64::_mm512_cmpeq_epi8_mask;
use core::arch::x86_64::_mm512_cmpge_epu32_mask;
use core::arch::x86_64::_mm512_cmplt_epu32_mask;
use core::arch::x86_64::_mm512_cvtepi32_epi8;
use core::arch::x86_64::_mm512_cvtepi32_epi16;
use core::arch::x86_64::_mm512_cvtepu16_epi32;
use core::arch::x86_64::_mm512_cvtepu32_epi64;
use core::arch::x86_64::_mm512_extracti64x4_epi64;
use core::arch::x86_64::_mm512_i32gather_epi32;
use core::arch::x86_64::_mm512_i32gather_epi64;
use core::arch::x86_64::_mm512_loadu_si512;
use core::arch::x86_64::_mm512_mask_or_epi32;
use core::arch::x86_64::_mm512_mask_srli_epi32;
use core::arch::x86_64::_mm512_maskz_compress_epi32;
use core::arch::x86_64::_mm512_maskz_expand_epi32;
use core::arch::x86_64::_mm512_maskz_loadu_epi8;
use core::arch::x86_64::_mm512_mul_epu32;
use core::arch::x86_64::_mm512_mullo_epi32;
use core::arch::x86_64::_mm512_permutex2var_epi32;
use core::arch::x86_64::_mm512_permutexvar_epi16;
use core::arch::x86_64::_mm512_permutexvar_epi32;
use core::arch::x86_64::_mm512_popcnt_epi8;
use core::arch::x86_64::_mm512_set1_epi8;
use core::arch::x86_64::_mm512_set1_epi32;
use core::arch::x86_64::_mm512_set1_epi64;
use core::arch::x86_64::_mm512_setzero_si512;
use core::arch::x86_64::_mm512_slli_epi32;
use core::arch::x86_64::_mm512_srl_epi64;
use core::arch::x86_64::_mm512_srli_epi32;
use core::arch::x86_64::_mm512_srli_epi64;
use core::arch::x86_64::_mm512_srlv_epi64;
use core::arch::x86_64::_mm512_storeu_si512;
use core::arch::x86_64::_mm512_sub_epi32;
use core::arch::x86_64::_mm512_xor_si512;

use super::super::RansEncTables;
use super::low_mask;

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
pub(in crate::simd) unsafe fn decode_byte_rans_avx512(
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

/// `vpermt2d` indices selecting the odd `u32` lanes (`meta`) from two 8x`u64` vectors.
static ODD_U32_PERM: [u32; 16] = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31];

/// `vpermt2d` indices selecting the even `u32` lanes (`q`) from two 8x`u64` vectors.
static EVEN_U32_PERM: [u32; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30];

/// Pre-broadcast `sym = 0` constants for the all-zero 16-lane AVX-512 rANS fast path.
#[derive(Copy, Clone)]
struct RansZero16 {
    x_max0: __m512i,
    freq0: __m512i,
    mul32_0: __m512i,
    sh0: __m128i,
}

/// Fast path for a 16-lane AVX-512 static byte-rANS step where all 16 bytes are `0x00`
/// (zero gathers, pre-broadcast `sym = 0` constants, `cumfreq[0] == 0`).
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2,popcnt")]
unsafe fn rans_step16_zero(
    st: &mut __m512i,
    z: RansZero16,
    rev: __m512i,
    even_perm: __m512i,
    out: *mut u16,
) -> usize {
    let state = *st;
    let emit = _mm512_cmpge_epu32_mask(state, z.x_max0);
    let rev_st = _mm512_permutexvar_epi32(rev, state);
    let words = _mm512_cvtepi32_epi16(_mm512_maskz_compress_epi32(emit.reverse_bits(), rev_st));
    // SAFETY: the caller leaves 16 words of room at `out`.
    unsafe { _mm256_storeu_si256(out.cast(), words) };
    let s = _mm512_mask_srli_epi32(state, emit, state, 16);
    let s_lo = _mm512_cvtepu32_epi64(_mm512_castsi512_si256(s));
    let s_hi = _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(s));
    let q_lo = _mm512_srl_epi64(_mm512_mul_epu32(s_lo, z.mul32_0), z.sh0);
    let q_hi = _mm512_srl_epi64(_mm512_mul_epu32(s_hi, z.mul32_0), z.sh0);
    let q = _mm512_permutex2var_epi32(q_lo, even_perm, q_hi);
    let rem = _mm512_sub_epi32(s, _mm512_mullo_epi32(q, z.freq0));
    *st = _mm512_add_epi32(_mm512_slli_epi32::<11>(q), rem);
    emit.count_ones() as usize
}

/// One 16-lane step of the static byte-rANS encoder using two 8-lane `vpgatherdq` loads from the
/// packed 2 KiB `avx2_pack` table: renormalizes lanes whose state reaches `x_max`, writing their
/// low words from the highest lane down to `out`, then codes the 16 bytes in `b16`.
/// Returns the number of words written.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2,popcnt")]
unsafe fn rans_step16(
    st: &mut __m512i,
    b16: __m128i,
    t: &RansEncTables,
    rev: __m512i,
    odd_perm: __m512i,
    even_perm: __m512i,
    out: *mut u16,
) -> usize {
    let idx_lo = _mm256_cvtepu8_epi32(b16);
    let idx_hi = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(b16));
    // SAFETY: every lane of `idx_lo`/`idx_hi` is a byte in `0..256`, inside `avx2_pack`.
    let (pack_lo, pack_hi) = unsafe {
        (
            _mm512_i32gather_epi64::<8>(idx_lo, t.avx2_pack.as_ptr().cast()),
            _mm512_i32gather_epi64::<8>(idx_hi, t.avx2_pack.as_ptr().cast()),
        )
    };
    let meta = _mm512_permutex2var_epi32(pack_lo, odd_perm, pack_hi);
    let freq = _mm512_and_si512(meta, _mm512_set1_epi32(0xFFF));
    let x_max = _mm512_slli_epi32::<20>(freq);
    let state = *st;
    let emit = _mm512_cmpge_epu32_mask(state, x_max);
    let rev_st = _mm512_permutexvar_epi32(rev, state);
    let words = _mm512_cvtepi32_epi16(_mm512_maskz_compress_epi32(emit.reverse_bits(), rev_st));
    // SAFETY: the caller leaves 16 words of room at `out`.
    unsafe { _mm256_storeu_si256(out.cast(), words) };
    let s = _mm512_mask_srli_epi32(state, emit, state, 16);
    let s_lo = _mm512_cvtepu32_epi64(_mm512_castsi512_si256(s));
    let s_hi = _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(s));
    let q_lo = _mm512_srlv_epi64(
        _mm512_mul_epu32(s_lo, pack_lo),
        _mm512_srli_epi64::<55>(pack_lo),
    );
    let q_hi = _mm512_srlv_epi64(
        _mm512_mul_epu32(s_hi, pack_hi),
        _mm512_srli_epi64::<55>(pack_hi),
    );
    let q = _mm512_permutex2var_epi32(q_lo, even_perm, q_hi);
    let cum = _mm512_and_si512(_mm512_srli_epi32::<12>(meta), _mm512_set1_epi32(0x7FF));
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
pub(in crate::simd) unsafe fn encode_byte_rans_avx512(
    bm: &[u8],
    flip: u8,
    tail_mask: u8,
    t: &RansEncTables,
    states: &mut [u32; 32],
    out: *mut u16,
) -> usize {
    let nbytes = bm.len();
    if nbytes == 0 {
        return 0;
    }
    debug_assert_eq!(t.cumfreq[0], 0);
    // SAFETY: `REV16`, `ODD_U32_PERM`, and `EVEN_U32_PERM` hold 16 `u32`s each.
    let (rev, odd_perm, even_perm) = unsafe {
        (
            _mm512_loadu_si512(REV16.as_ptr().cast()),
            _mm512_loadu_si512(ODD_U32_PERM.as_ptr().cast()),
            _mm512_loadu_si512(EVEN_U32_PERM.as_ptr().cast()),
        )
    };
    let pack0 = t.avx2_pack[0];
    let z = RansZero16 {
        x_max0: _mm512_set1_epi32(t.x_max[0] as i32),
        freq0: _mm512_set1_epi32(t.freq[0] as i32),
        mul32_0: _mm512_set1_epi64(i64::from(pack0 as u32)),
        sh0: _mm_cvtsi32_si128((pack0 >> 55) as i32),
    };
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

    // Encode the final (possibly partial or tail-masked) stripe first.
    let last_base = (n_stripes - 1) * 32;
    let live = nbytes - last_base;
    let mut tail = [0u8; 32];
    for (dst, &b) in tail.iter_mut().zip(&bm[last_base..nbytes]) {
        *dst = b ^ flip;
    }
    tail[live - 1] &= tail_mask;
    // SAFETY: `tail` holds 32 bytes.
    let tail_v = unsafe { _mm256_loadu_si256(tail.as_ptr().cast()) };
    let tail_hi = _mm256_extracti128_si256::<1>(tail_v);
    let tail_lo = _mm256_castsi256_si128(tail_v);
    // SAFETY: each step writes at most 16 words; the caller sized `out` for that.
    unsafe {
        if _mm_testz_si128(tail_hi, tail_hi) != 0 {
            written += rans_step16_zero(&mut hi, z, rev, even_perm, out.add(written));
        } else {
            written += rans_step16(
                &mut hi,
                tail_hi,
                t,
                rev,
                odd_perm,
                even_perm,
                out.add(written),
            );
        }
        if _mm_testz_si128(tail_lo, tail_lo) != 0 {
            written += rans_step16_zero(&mut lo, z, rev, even_perm, out.add(written));
        } else {
            written += rans_step16(
                &mut lo,
                tail_lo,
                t,
                rev,
                odd_perm,
                even_perm,
                out.add(written),
            );
        }
    }

    // Encode all preceding full stripes directly from `bm` with zero masking or stack staging.
    let ptr = bm.as_ptr();
    for stripe in (0..n_stripes - 1).rev() {
        let base = stripe * 32;
        // SAFETY: `base + 32 <= (n_stripes - 1) * 32 < nbytes`.
        let v = _mm256_xor_si256(unsafe { _mm256_loadu_si256(ptr.add(base).cast()) }, vflip);
        let hi16 = _mm256_extracti128_si256::<1>(v);
        let lo16 = _mm256_castsi256_si128(v);
        // SAFETY: each step writes at most 16 words; the caller sized `out` for that.
        unsafe {
            if _mm_testz_si128(hi16, hi16) != 0 {
                written += rans_step16_zero(&mut hi, z, rev, even_perm, out.add(written));
            } else {
                written +=
                    rans_step16(&mut hi, hi16, t, rev, odd_perm, even_perm, out.add(written));
            }
            if _mm_testz_si128(lo16, lo16) != 0 {
                written += rans_step16_zero(&mut lo, z, rev, even_perm, out.add(written));
            } else {
                written +=
                    rans_step16(&mut lo, lo16, t, rev, odd_perm, even_perm, out.add(written));
            }
        }
    }
    // SAFETY: `states` is 32 `u32`s.
    unsafe {
        _mm512_storeu_si512(states.as_mut_ptr().cast(), lo);
        _mm512_storeu_si512(states.as_mut_ptr().add(16).cast(), hi);
    }
    written
}

/// Counts `[w == 0, w == 1, w == 2, w == 3, w == 8]` where `w = (b ^ flip).count_ones()` across
/// `bytes`, 64 bytes per `VPOPCNTB` step.
///
/// # Safety
/// The CPU must support `AVX512F+BW+BITALG`, `BMI2`, and `POPCNT`.
#[target_feature(enable = "avx512f,avx512bw,avx512bitalg,bmi2,popcnt")]
pub(in crate::simd) unsafe fn count_pop01238_bytes_avx512(bytes: &[u8], flip: u8) -> [usize; 5] {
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
pub(in crate::simd) unsafe fn reverse_copy_u16_le_avx512(words_rev: &[u16], dst_bytes: *mut u8) {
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
