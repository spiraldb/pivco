// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

use core::arch::x86_64::__m128i;
use core::arch::x86_64::__m256i;
use core::arch::x86_64::_mm_and_si128;
use core::arch::x86_64::_mm_cvtepu8_epi32;
use core::arch::x86_64::_mm_cvtsi32_si128;
use core::arch::x86_64::_mm_cvtsi64_si128;
use core::arch::x86_64::_mm_cvtsi128_si64;
use core::arch::x86_64::_mm_loadu_si128;
use core::arch::x86_64::_mm_packus_epi32;
use core::arch::x86_64::_mm_set1_epi8;
use core::arch::x86_64::_mm_set1_epi32;
use core::arch::x86_64::_mm_srli_epi64;
use core::arch::x86_64::_mm_storel_epi64;
use core::arch::x86_64::_mm_storeu_si128;
use core::arch::x86_64::_mm_unpacklo_epi32;
use core::arch::x86_64::_mm_xor_si128;
use core::arch::x86_64::_mm256_add_epi8;
use core::arch::x86_64::_mm256_add_epi32;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_blend_epi32;
use core::arch::x86_64::_mm256_blendv_epi8;
use core::arch::x86_64::_mm256_castsi256_ps;
use core::arch::x86_64::_mm256_castsi256_si128;
use core::arch::x86_64::_mm256_cmpeq_epi8;
use core::arch::x86_64::_mm256_cmpgt_epi32;
use core::arch::x86_64::_mm256_cvtepu16_epi32;
use core::arch::x86_64::_mm256_cvtepu32_epi64;
use core::arch::x86_64::_mm256_extracti128_si256;
use core::arch::x86_64::_mm256_i32gather_epi32;
use core::arch::x86_64::_mm256_i32gather_epi64;
use core::arch::x86_64::_mm256_load_si256;
use core::arch::x86_64::_mm256_loadu_si256;
use core::arch::x86_64::_mm256_movemask_epi8;
use core::arch::x86_64::_mm256_movemask_ps;
use core::arch::x86_64::_mm256_mul_epu32;
use core::arch::x86_64::_mm256_mullo_epi32;
use core::arch::x86_64::_mm256_or_si256;
use core::arch::x86_64::_mm256_permute2x128_si256;
use core::arch::x86_64::_mm256_permute4x64_epi64;
use core::arch::x86_64::_mm256_permutevar8x32_epi32;
use core::arch::x86_64::_mm256_set1_epi8;
use core::arch::x86_64::_mm256_set1_epi32;
use core::arch::x86_64::_mm256_set1_epi64x;
use core::arch::x86_64::_mm256_setr_epi8;
use core::arch::x86_64::_mm256_setzero_si256;
use core::arch::x86_64::_mm256_shuffle_epi8;
use core::arch::x86_64::_mm256_shuffle_epi32;
use core::arch::x86_64::_mm256_slli_epi32;
use core::arch::x86_64::_mm256_srl_epi64;
use core::arch::x86_64::_mm256_srli_epi16;
use core::arch::x86_64::_mm256_srli_epi32;
use core::arch::x86_64::_mm256_srli_epi64;
use core::arch::x86_64::_mm256_srlv_epi64;
use core::arch::x86_64::_mm256_storeu_si256;
use core::arch::x86_64::_mm256_sub_epi32;
use core::arch::x86_64::_mm256_xor_si256;
use core::arch::x86_64::_popcnt64;

use super::super::POPCNT8;
use super::super::RansEncTables;

/// Counts `[w == 0, w == 1, w == 2, w == 3, w == 8]` where `w = (b ^ flip).count_ones()` across
/// `bytes`, 32 bytes per AVX2 `VPSHUFB` nibble-popcount step.
///
/// # Safety
/// The CPU must support `AVX2`.
#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn count_pop01238_bytes_avx2(bytes: &[u8], flip: u8) -> [usize; 5] {
    let vflip = _mm256_set1_epi8(flip as i8);
    let lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let m0f = _mm256_set1_epi8(0x0F);
    let c0 = _mm256_setzero_si256();
    let c1 = _mm256_set1_epi8(1);
    let c2 = _mm256_set1_epi8(2);
    let c3 = _mm256_set1_epi8(3);
    let c8 = _mm256_set1_epi8(8);
    let mut totals = [0usize; 5];
    let mut idx = 0usize;
    let ptr = bytes.as_ptr();
    while idx + 32 <= bytes.len() {
        // SAFETY: `idx + 32 <= bytes.len()`.
        let v = _mm256_xor_si256(unsafe { _mm256_loadu_si256(ptr.add(idx).cast()) }, vflip);
        let lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(v, m0f));
        let hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16::<4>(v), m0f));
        let p = _mm256_add_epi8(lo, hi);
        totals[0] += (_mm256_movemask_epi8(_mm256_cmpeq_epi8(p, c0)) as u32).count_ones() as usize;
        totals[1] += (_mm256_movemask_epi8(_mm256_cmpeq_epi8(p, c1)) as u32).count_ones() as usize;
        totals[2] += (_mm256_movemask_epi8(_mm256_cmpeq_epi8(p, c2)) as u32).count_ones() as usize;
        totals[3] += (_mm256_movemask_epi8(_mm256_cmpeq_epi8(p, c3)) as u32).count_ones() as usize;
        totals[4] += (_mm256_movemask_epi8(_mm256_cmpeq_epi8(p, c8)) as u32).count_ones() as usize;
        idx += 32;
    }
    for &b in &bytes[idx..] {
        match POPCNT8[usize::from(b ^ flip)] {
            0 => totals[0] += 1,
            1 => totals[1] += 1,
            2 => totals[2] += 1,
            3 => totals[3] += 1,
            8 => totals[4] += 1,
            _ => {}
        }
    }
    totals
}

/// Reverses `words_rev` (`u16` words) and writes them in little-endian byte order to `dst_bytes`,
/// 16 words (32 bytes) per AVX2 step.
///
/// # Safety
/// The CPU must support `AVX2` and `dst_bytes` must be valid for `words_rev.len() * 2` writes.
#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn reverse_copy_u16_le_avx2(words_rev: &[u16], dst_bytes: *mut u8) {
    let shuf = _mm256_setr_epi8(
        14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9, 6, 7,
        4, 5, 2, 3, 0, 1,
    );
    let mut rem = words_rev.len();
    let mut out = dst_bytes;
    while rem >= 16 {
        rem -= 16;
        // SAFETY: `rem + 16 <= words_rev.len()` and `out` has at least 32 bytes left.
        unsafe {
            let v = _mm256_loadu_si256(words_rev.as_ptr().add(rem).cast());
            let s = _mm256_shuffle_epi8(v, shuf);
            let r = _mm256_permute2x128_si256::<0x01>(s, s);
            _mm256_storeu_si256(out.cast(), r);
            out = out.add(32);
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

#[repr(align(32))]
struct AlignedPerm8([[i32; 8]; 256]);

const fn build_rans_exp_shuf8() -> AlignedPerm8 {
    let mut tab = [[0i32; 8]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut src = 0i32;
        let mut lane = 0usize;
        while lane < 8 {
            tab[m][lane] = src;
            if ((m >> lane) & 1) != 0 {
                src += 1;
            }
            lane += 1;
        }
        m += 1;
    }
    AlignedPerm8(tab)
}

static RANS_EXP_SHUF8: AlignedPerm8 = build_rans_exp_shuf8();

/// 8-lane AVX2 static byte-rANS decoder (4 groups of 8 lanes = 32 lanes per stripe).
///
/// # Safety
/// `out` is valid for `nbytes` writes.
#[target_feature(enable = "avx2,popcnt")]
pub(in crate::simd) unsafe fn decode_byte_rans_avx2(
    states: &mut [u32; 32],
    table: &[u32; 2048],
    words: &[[u8; 2]],
    xor_mask: u8,
    rans_l: u32,
    out: *mut u8,
    nbytes: usize,
) -> Option<usize> {
    // SAFETY: `states` holds 32 `u32` lanes.
    let mut l0 = unsafe { _mm256_loadu_si256(states.as_ptr().cast()) };
    let mut l1 = unsafe { _mm256_loadu_si256(states.as_ptr().add(8).cast()) };
    let mut l2 = unsafe { _mm256_loadu_si256(states.as_ptr().add(16).cast()) };
    let mut l3 = unsafe { _mm256_loadu_si256(states.as_ptr().add(24).cast()) };
    let slot_mask = _mm256_set1_epi32(2047);
    let low11 = _mm256_set1_epi32(0x7FF);
    let sign_bit = _mm256_set1_epi32(i32::MIN);
    let l_signed = _mm256_set1_epi32((rans_l as i32) ^ i32::MIN);
    let flip = _mm_set1_epi8(xor_mask as i8);
    let byte_shuf = _mm256_setr_epi8(
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 4, 8, 12, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1,
    );
    let t_ptr = table.as_ptr().cast::<i32>();
    let w_ptr = words.as_ptr();
    let w_len = words.len();
    let mut word_pos = 0usize;
    let mut base = 0usize;

    // Fast path: 32 bytes/iter with >= 32 words remaining (at most 8 words per 8-lane step).
    // Keeping `memcpy` out of this loop lets all 4 lane vectors stay in YMM registers.
    while base + 32 <= nbytes && w_len - word_pos >= 32 {
        macro_rules! step_fast {
            ($lane:expr, $off:expr) => {{
                let state = $lane;
                // SAFETY: masked slots are in `0..2048`, inside `table`.
                let slot = unsafe {
                    _mm256_i32gather_epi32::<4>(t_ptr, _mm256_and_si256(state, slot_mask))
                };
                let packed = _mm256_shuffle_epi8(slot, byte_shuf);
                let lo4 = _mm256_castsi256_si128(packed);
                let hi4 = _mm256_extracti128_si256::<1>(packed);
                let bytes8 = _mm_xor_si128(_mm_unpacklo_epi32(lo4, hi4), flip);
                // SAFETY: `base + 32 <= nbytes` and `$off <= 24`.
                unsafe { _mm_storel_epi64(out.add(base + $off).cast(), bytes8) };
                let next = _mm256_add_epi32(
                    _mm256_mullo_epi32(
                        _mm256_srli_epi32::<19>(slot),
                        _mm256_srli_epi32::<11>(state),
                    ),
                    _mm256_and_si256(_mm256_srli_epi32::<8>(slot), low11),
                );
                let need_vec = _mm256_cmpgt_epi32(l_signed, _mm256_xor_si256(next, sign_bit));
                let need = _mm256_movemask_ps(_mm256_castsi256_ps(need_vec)) as usize;
                if need != 0 {
                    // SAFETY: loop guard guarantees at least 8 words remain for each of the 4 steps.
                    let raw16 = unsafe { _mm_loadu_si128(w_ptr.add(word_pos).cast()) };
                    let fresh = _mm256_cvtepu16_epi32(raw16);
                    // SAFETY: `RANS_EXP_SHUF8` is 32-byte aligned and `need < 256`.
                    let perm =
                        unsafe { _mm256_load_si256(RANS_EXP_SHUF8.0[need].as_ptr().cast()) };
                    let expanded = _mm256_permutevar8x32_epi32(fresh, perm);
                    let renorm = _mm256_or_si256(_mm256_slli_epi32::<16>(next), expanded);
                    $lane = _mm256_blendv_epi8(next, renorm, need_vec);
                    word_pos += _popcnt64(need as i64) as usize;
                } else {
                    $lane = next;
                }
            }};
        }
        step_fast!(l0, 0);
        step_fast!(l1, 8);
        step_fast!(l2, 16);
        step_fast!(l3, 24);
        base += 32;
    }

    let mut lanes = [l0, l1, l2, l3];
    while base < nbytes {
        for lane in &mut lanes {
            let state = *lane;
            // SAFETY: masked slots are in `0..2048`, inside `table`.
            let slot =
                unsafe { _mm256_i32gather_epi32::<4>(t_ptr, _mm256_and_si256(state, slot_mask)) };
            let packed = _mm256_shuffle_epi8(slot, byte_shuf);
            let lo4 = _mm256_castsi256_si128(packed);
            let hi4 = _mm256_extracti128_si256::<1>(packed);
            let bytes8 = _mm_xor_si128(_mm_unpacklo_epi32(lo4, hi4), flip);
            if base + 8 <= nbytes {
                // SAFETY: `base + 8 <= nbytes`.
                unsafe { _mm_storel_epi64(out.add(base).cast(), bytes8) };
            } else if base < nbytes {
                let tail = (_mm_cvtsi128_si64(bytes8) as u64).to_le_bytes();
                for (i, &b) in tail[..nbytes - base].iter().enumerate() {
                    // SAFETY: `base + i < nbytes`.
                    unsafe { *out.add(base + i) = b };
                }
            }
            let next = _mm256_add_epi32(
                _mm256_mullo_epi32(
                    _mm256_srli_epi32::<19>(slot),
                    _mm256_srli_epi32::<11>(state),
                ),
                _mm256_and_si256(_mm256_srli_epi32::<8>(slot), low11),
            );
            let need_vec = _mm256_cmpgt_epi32(l_signed, _mm256_xor_si256(next, sign_bit));
            let need = _mm256_movemask_ps(_mm256_castsi256_ps(need_vec)) as usize;
            if need != 0 {
                let count = _popcnt64(need as i64) as usize;
                let left = w_len - word_pos;
                if count > left {
                    return None;
                }
                let raw16 = if left >= 8 {
                    // SAFETY: `left >= 8` guarantees 16 readable bytes at `words[word_pos..]`.
                    unsafe { _mm_loadu_si128(w_ptr.add(word_pos).cast()) }
                } else {
                    let mut tmp = [[0u8; 2]; 8];
                    tmp[..left].copy_from_slice(&words[word_pos..]);
                    // SAFETY: `tmp` holds 16 bytes.
                    unsafe { _mm_loadu_si128(tmp.as_ptr().cast()) }
                };
                let fresh = _mm256_cvtepu16_epi32(raw16);
                // SAFETY: `RANS_EXP_SHUF8` is 32-byte aligned and `need < 256`.
                let perm = unsafe { _mm256_load_si256(RANS_EXP_SHUF8.0[need].as_ptr().cast()) };
                let expanded = _mm256_permutevar8x32_epi32(fresh, perm);
                let renorm = _mm256_or_si256(_mm256_slli_epi32::<16>(next), expanded);
                *lane = _mm256_blendv_epi8(next, renorm, need_vec);
                word_pos += count;
            } else {
                *lane = next;
            }
            base += 8;
        }
    }

    // SAFETY: `states` holds 32 `u32` lanes.
    unsafe {
        _mm256_storeu_si256(states.as_mut_ptr().cast(), lanes[0]);
        _mm256_storeu_si256(states.as_mut_ptr().add(8).cast(), lanes[1]);
        _mm256_storeu_si256(states.as_mut_ptr().add(16).cast(), lanes[2]);
        _mm256_storeu_si256(states.as_mut_ptr().add(24).cast(), lanes[3]);
    }
    Some(word_pos)
}

#[repr(align(32))]
struct RansEncCompRev8([[i32; 8]; 256]);

/// For each 8-bit `emit` mask, lists the set lane indices in descending order (`7..=0`) so
/// `_mm256_permutevar8x32_epi32` compresses emitted `u16` words in exact scalar/AVX-512 order.
static RANS_ENC_COMP_REV8: RansEncCompRev8 = {
    let mut tab = [[0i32; 8]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut out_i = 0usize;
        let mut lane = 8usize;
        while lane > 0 {
            lane -= 1;
            if ((m >> lane) & 1) != 0 {
                tab[m][out_i] = lane as i32;
                out_i += 1;
            }
        }
        m += 1;
    }
    RansEncCompRev8(tab)
};

/// Fast path for an 8-lane AVX2 static byte-rANS step where all 8 bytes are `0x00`
/// (zero gathers, pre-broadcast `sym = 0` constants, `cumfreq[0] == 0`).
#[inline]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn rans_step8_zero_avx2(
    st: &mut __m256i,
    x_max0_signed: __m256i,
    freq0: __m256i,
    mul32_0: __m256i,
    sh0: __m128i,
    out: *mut u16,
) -> usize {
    let sign_bit = _mm256_set1_epi32(i32::MIN);
    let all_ones = _mm256_set1_epi32(-1);
    let state = *st;
    // Unsigned `state >= x_max0` is `!(x_max0 > state)`.
    let gt = _mm256_cmpgt_epi32(x_max0_signed, _mm256_xor_si256(state, sign_bit));
    let emit_vec = _mm256_xor_si256(gt, all_ones);
    let emit = _mm256_movemask_ps(_mm256_castsi256_ps(emit_vec)) as usize;
    let mut s = state;
    let mut count = 0usize;
    if emit != 0 {
        count = _popcnt64(emit as i64) as usize;
        let mask_u16 = _mm_set1_epi32(0xFFFF);
        // SAFETY: `RANS_ENC_COMP_REV8` is 32-byte aligned and `emit < 256`; caller leaves >= 16 words.
        unsafe {
            let perm = _mm256_load_si256(RANS_ENC_COMP_REV8.0[emit].as_ptr().cast());
            let comp = _mm256_permutevar8x32_epi32(state, perm);
            let lo4 = _mm_and_si128(_mm256_castsi256_si128(comp), mask_u16);
            let hi4 = _mm_and_si128(_mm256_extracti128_si256::<1>(comp), mask_u16);
            _mm_storeu_si128(out.cast(), _mm_packus_epi32(lo4, hi4));
        }
        s = _mm256_blendv_epi8(state, _mm256_srli_epi32::<16>(state), emit_vec);
    }
    let s_lo = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(s));
    let s_hi = _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(s));
    let q_lo64 = _mm256_srl_epi64(_mm256_mul_epu32(s_lo, mul32_0), sh0);
    let q_hi64 = _mm256_srl_epi64(_mm256_mul_epu32(s_hi, mul32_0), sh0);
    let q = _mm256_permute4x64_epi64::<0xD8>(_mm256_blend_epi32::<0xCC>(
        _mm256_shuffle_epi32::<0x08>(q_lo64),
        _mm256_shuffle_epi32::<0x80>(q_hi64),
    ));
    let rem = _mm256_sub_epi32(s, _mm256_mullo_epi32(q, freq0));
    *st = _mm256_add_epi32(_mm256_slli_epi32::<11>(q), rem);
    count
}

/// One 8-lane AVX2 step of the static byte-rANS encoder using two 4-lane `vpgatherqq` loads
/// from the 2 KiB packed `avx2_pack` table: renormalizes lanes with `st >= x_max` (emitting low
/// `u16` words from highest lane down to `out`), then codes `idx_lo` / `idx_hi`.
#[inline]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn rans_step8_avx2(
    st: &mut __m256i,
    idx_lo: __m128i,
    idx_hi: __m128i,
    t: &RansEncTables,
    out: *mut u16,
) -> usize {
    let sign_bit = _mm256_set1_epi32(i32::MIN);
    let all_ones = _mm256_set1_epi32(-1);
    let freq_mask = _mm256_set1_epi32(0xFFF);
    let cum_mask = _mm256_set1_epi32(0x7FF);
    // SAFETY: every lane of `idx_lo`/`idx_hi` is a byte in `0..256`.
    let (pack_lo, pack_hi) = unsafe {
        (
            _mm256_i32gather_epi64::<8>(t.avx2_pack.as_ptr().cast(), idx_lo),
            _mm256_i32gather_epi64::<8>(t.avx2_pack.as_ptr().cast(), idx_hi),
        )
    };
    let meta = _mm256_permute4x64_epi64::<0xD8>(_mm256_blend_epi32::<0xCC>(
        _mm256_shuffle_epi32::<0x0D>(pack_lo),
        _mm256_shuffle_epi32::<0xD0>(pack_hi),
    ));
    let freq = _mm256_and_si256(meta, freq_mask);
    let x_max = _mm256_slli_epi32::<20>(freq);
    let state = *st;
    // Unsigned `state >= x_max` is `!(x_max > state)`.
    let gt = _mm256_cmpgt_epi32(
        _mm256_xor_si256(x_max, sign_bit),
        _mm256_xor_si256(state, sign_bit),
    );
    let emit_vec = _mm256_xor_si256(gt, all_ones);
    let emit = _mm256_movemask_ps(_mm256_castsi256_ps(emit_vec)) as usize;
    let mut s = state;
    let mut count = 0usize;
    if emit != 0 {
        count = _popcnt64(emit as i64) as usize;
        let mask_u16 = _mm_set1_epi32(0xFFFF);
        // SAFETY: `RANS_ENC_COMP_REV8` is 32-byte aligned and `emit < 256`; caller leaves >= 16 words.
        unsafe {
            let perm = _mm256_load_si256(RANS_ENC_COMP_REV8.0[emit].as_ptr().cast());
            let comp = _mm256_permutevar8x32_epi32(state, perm);
            let lo4 = _mm_and_si128(_mm256_castsi256_si128(comp), mask_u16);
            let hi4 = _mm_and_si128(_mm256_extracti128_si256::<1>(comp), mask_u16);
            _mm_storeu_si128(out.cast(), _mm_packus_epi32(lo4, hi4));
        }
        s = _mm256_blendv_epi8(state, _mm256_srli_epi32::<16>(state), emit_vec);
    }
    let s_lo = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(s));
    let s_hi = _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(s));
    let q_lo64 = _mm256_srlv_epi64(
        _mm256_mul_epu32(s_lo, pack_lo),
        _mm256_srli_epi64::<55>(pack_lo),
    );
    let q_hi64 = _mm256_srlv_epi64(
        _mm256_mul_epu32(s_hi, pack_hi),
        _mm256_srli_epi64::<55>(pack_hi),
    );
    let q = _mm256_permute4x64_epi64::<0xD8>(_mm256_blend_epi32::<0xCC>(
        _mm256_shuffle_epi32::<0x08>(q_lo64),
        _mm256_shuffle_epi32::<0x80>(q_hi64),
    ));
    let cum = _mm256_and_si256(_mm256_srli_epi32::<12>(meta), cum_mask);
    let rem = _mm256_sub_epi32(s, _mm256_mullo_epi32(q, freq));
    *st = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32::<11>(q), cum), rem);
    count
}

/// 32-lane AVX2 static byte-rANS encoder, matching `encode_byte_rans_avx512` bit-for-bit.
///
/// # Safety
///
/// Requires `AVX2` + `POPCNT`; `out` must have room for `bm.len().div_ceil(32) * 32 + 16` words.
#[target_feature(enable = "avx2,popcnt")]
pub(in crate::simd) unsafe fn encode_byte_rans_avx2(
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
    let pack0 = t.avx2_pack[0];
    let x_max0_signed = _mm256_set1_epi32((t.x_max[0] as i32) ^ i32::MIN);
    let freq0 = _mm256_set1_epi32(t.freq[0] as i32);
    let mul32_0 = _mm256_set1_epi64x(i64::from(pack0 as u32));
    let sh0 = _mm_cvtsi32_si128((pack0 >> 55) as i32);

    // SAFETY: `states` holds 32 `u32` lanes.
    let mut lanes = unsafe {
        [
            _mm256_loadu_si256(states.as_ptr().cast()),
            _mm256_loadu_si256(states.as_ptr().add(8).cast()),
            _mm256_loadu_si256(states.as_ptr().add(16).cast()),
            _mm256_loadu_si256(states.as_ptr().add(24).cast()),
        ]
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
    for g in (0..4).rev() {
        // SAFETY: `tail[g * 8..g * 8 + 8]` is inside the 32-byte array.
        let w64 = unsafe { tail.as_ptr().add(g * 8).cast::<u64>().read_unaligned() };
        if w64 == 0 {
            // SAFETY: caller sized `out` for 32 words per stripe plus 16 overhang.
            written += unsafe {
                rans_step8_zero_avx2(
                    &mut lanes[g],
                    x_max0_signed,
                    freq0,
                    mul32_0,
                    sh0,
                    out.add(written),
                )
            };
        } else {
            let b8 = _mm_cvtsi64_si128(w64 as i64);
            let idx_lo = _mm_cvtepu8_epi32(b8);
            let idx_hi = _mm_cvtepu8_epi32(_mm_srli_epi64::<32>(b8));
            // SAFETY: caller sized `out` for 32 words per stripe plus 16 overhang.
            written +=
                unsafe { rans_step8_avx2(&mut lanes[g], idx_lo, idx_hi, t, out.add(written)) };
        }
    }

    // Encode all preceding full stripes directly from `bm` with zero stack staging.
    let flip64 = u64::from_ne_bytes([flip; 8]);
    let ptr = bm.as_ptr();
    for stripe in (0..n_stripes - 1).rev() {
        let base = stripe * 32;
        for g in (0..4).rev() {
            // SAFETY: `base + g * 8 + 8 <= (n_stripes - 1) * 32 < nbytes`.
            let w64 = unsafe { ptr.add(base + g * 8).cast::<u64>().read_unaligned() } ^ flip64;
            if w64 == 0 {
                // SAFETY: caller sized `out` for 32 words per stripe plus 16 overhang.
                written += unsafe {
                    rans_step8_zero_avx2(
                        &mut lanes[g],
                        x_max0_signed,
                        freq0,
                        mul32_0,
                        sh0,
                        out.add(written),
                    )
                };
            } else {
                let b8 = _mm_cvtsi64_si128(w64 as i64);
                let idx_lo = _mm_cvtepu8_epi32(b8);
                let idx_hi = _mm_cvtepu8_epi32(_mm_srli_epi64::<32>(b8));
                // SAFETY: caller sized `out` for 32 words per stripe plus 16 overhang.
                written +=
                    unsafe { rans_step8_avx2(&mut lanes[g], idx_lo, idx_hi, t, out.add(written)) };
            }
        }
    }

    // SAFETY: `states` holds 32 `u32` lanes.
    unsafe {
        _mm256_storeu_si256(states.as_mut_ptr().cast(), lanes[0]);
        _mm256_storeu_si256(states.as_mut_ptr().add(8).cast(), lanes[1]);
        _mm256_storeu_si256(states.as_mut_ptr().add(16).cast(), lanes[2]);
        _mm256_storeu_si256(states.as_mut_ptr().add(24).cast(), lanes[3]);
    }
    written
}
