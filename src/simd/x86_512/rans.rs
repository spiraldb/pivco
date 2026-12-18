// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! AVX-512 static byte-rANS encode/decode and bitmap-word helper kernels.

use core::arch::x86_64::__m512i;
use core::arch::x86_64::_bzhi_u32;
use core::arch::x86_64::_mm_mask_storeu_epi8;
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
use core::arch::x86_64::_mm512_add_epi32;
use core::arch::x86_64::_mm512_and_si512;
use core::arch::x86_64::_mm512_castsi256_si512;
use core::arch::x86_64::_mm512_castsi512_si256;
use core::arch::x86_64::_mm512_cmpeq_epi8_mask;
use core::arch::x86_64::_mm512_cmpge_epu32_mask;
use core::arch::x86_64::_mm512_cmplt_epu32_mask;
use core::arch::x86_64::_mm512_cvtepi32_epi8;
use core::arch::x86_64::_mm512_cvtepi32_epi16;
use core::arch::x86_64::_mm512_cvtepi64_epi32;
use core::arch::x86_64::_mm512_cvtepu8_epi32;
use core::arch::x86_64::_mm512_cvtepu16_epi32;
use core::arch::x86_64::_mm512_cvtepu32_epi64;
use core::arch::x86_64::_mm512_extracti64x4_epi64;
use core::arch::x86_64::_mm512_i32gather_epi32;
use core::arch::x86_64::_mm512_i32gather_epi64;
use core::arch::x86_64::_mm512_inserti64x4;
use core::arch::x86_64::_mm512_loadu_si512;
use core::arch::x86_64::_mm512_mask_or_epi32;
use core::arch::x86_64::_mm512_mask_srli_epi32;
use core::arch::x86_64::_mm512_maskz_compress_epi32;
use core::arch::x86_64::_mm512_maskz_expand_epi32;
use core::arch::x86_64::_mm512_maskz_loadu_epi8;
use core::arch::x86_64::_mm512_mullo_epi32;
use core::arch::x86_64::_mm512_mullo_epi64;
use core::arch::x86_64::_mm512_permutexvar_epi16;
use core::arch::x86_64::_mm512_permutexvar_epi32;
use core::arch::x86_64::_mm512_popcnt_epi8;
use core::arch::x86_64::_mm512_set1_epi8;
use core::arch::x86_64::_mm512_set1_epi32;
use core::arch::x86_64::_mm512_setzero_si512;
use core::arch::x86_64::_mm512_slli_epi32;
use core::arch::x86_64::_mm512_srli_epi32;
use core::arch::x86_64::_mm512_srli_epi64;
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
    let (mut s0, mut s1) = unsafe {
        (
            _mm512_loadu_si512(states.as_ptr().cast()),
            _mm512_loadu_si512(states.as_ptr().add(16).cast()),
        )
    };
    let slot_mask = _mm512_set1_epi32(2047);
    let low11 = _mm512_set1_epi32(0x7FF);
    let l = _mm512_set1_epi32(rans_l as i32);
    let flip = _mm_set1_epi8(xor_mask as i8);
    let t_ptr = table.as_ptr().cast::<i32>();
    let w_ptr = words.as_ptr();
    let w_len = words.len();
    let mut word_pos = 0usize;
    let mut base = 0usize;

    // Fast path: full 32-byte stripes with at least 32 words remaining (at most 16 words per
    // 16-lane half). Issue both 16-lane gathers up front to overlap gather latency.
    while base + 32 <= nbytes && w_len - word_pos >= 32 {
        // SAFETY: masked slots are below 2048, inside `table`.
        let (slot0, slot1) = unsafe {
            (
                _mm512_i32gather_epi32::<4>(_mm512_and_si512(s0, slot_mask), t_ptr),
                _mm512_i32gather_epi32::<4>(_mm512_and_si512(s1, slot_mask), t_ptr),
            )
        };
        let bytes0 = _mm_xor_si128(_mm512_cvtepi32_epi8(slot0), flip);
        let bytes1 = _mm_xor_si128(_mm512_cvtepi32_epi8(slot1), flip);
        // SAFETY: `base + 32 <= nbytes`.
        unsafe {
            _mm_storeu_si128(out.add(base).cast(), bytes0);
            _mm_storeu_si128(out.add(base + 16).cast(), bytes1);
        }
        let next0 = _mm512_add_epi32(
            _mm512_mullo_epi32(_mm512_srli_epi32::<19>(slot0), _mm512_srli_epi32::<11>(s0)),
            _mm512_and_si512(_mm512_srli_epi32::<8>(slot0), low11),
        );
        let next1 = _mm512_add_epi32(
            _mm512_mullo_epi32(_mm512_srli_epi32::<19>(slot1), _mm512_srli_epi32::<11>(s1)),
            _mm512_and_si512(_mm512_srli_epi32::<8>(slot1), low11),
        );
        let need0 = _mm512_cmplt_epu32_mask(next0, l);
        let need1 = _mm512_cmplt_epu32_mask(next1, l);
        let count0 = need0.count_ones() as usize;
        let count1 = need1.count_ones() as usize;
        // SAFETY: `w_len - word_pos >= 32` and `count0 <= 16`, so both 16-word loads are in bounds.
        let (fresh0, fresh1) = unsafe {
            (
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(w_ptr.add(word_pos).cast())),
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(w_ptr.add(word_pos + count0).cast())),
            )
        };
        s0 = _mm512_mask_or_epi32(
            next0,
            need0,
            _mm512_slli_epi32::<16>(next0),
            _mm512_maskz_expand_epi32(need0, fresh0),
        );
        s1 = _mm512_mask_or_epi32(
            next1,
            need1,
            _mm512_slli_epi32::<16>(next1),
            _mm512_maskz_expand_epi32(need1, fresh1),
        );
        word_pos += count0 + count1;
        base += 32;
    }

    let mut lanes = [s0, s1];
    while base < nbytes {
        for lane in &mut lanes {
            let state = *lane;
            // SAFETY: slots are below 2048, inside `table`.
            let slot =
                unsafe { _mm512_i32gather_epi32::<4>(_mm512_and_si512(state, slot_mask), t_ptr) };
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
            let left = w_len - word_pos;
            if count > left {
                return None;
            }
            // SAFETY: the masked load reads `words[word_pos..word_pos + min(16, left)]`.
            let fresh = unsafe {
                _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(
                    low_mask(left.min(16)) as u16,
                    w_ptr.add(word_pos).cast(),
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
    t: &RansEncTables,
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
pub(in crate::simd) unsafe fn encode_byte_rans_avx512(
    bm: &[u8],
    flip: u8,
    tail_mask: u8,
    t: &RansEncTables,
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
