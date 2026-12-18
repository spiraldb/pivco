// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

use core::arch::x86_64::_mm_and_si128;
use core::arch::x86_64::_mm_blend_epi16;
use core::arch::x86_64::_mm_blendv_epi8;
use core::arch::x86_64::_mm_cvtsi32_si128;
use core::arch::x86_64::_mm_insert_epi32;
use core::arch::x86_64::_mm_loadl_epi64;
use core::arch::x86_64::_mm_loadu_si128;
use core::arch::x86_64::_mm_mullo_epi16;
use core::arch::x86_64::_mm_mullo_epi32;
use core::arch::x86_64::_mm_or_si128;
use core::arch::x86_64::_mm_packus_epi32;
use core::arch::x86_64::_mm_set1_epi8;
use core::arch::x86_64::_mm_set1_epi32;
use core::arch::x86_64::_mm_setr_epi8;
use core::arch::x86_64::_mm_setr_epi32;
use core::arch::x86_64::_mm_shuffle_epi8;
use core::arch::x86_64::_mm_slli_epi16;
use core::arch::x86_64::_mm_srli_epi16;
use core::arch::x86_64::_mm_srli_epi32;
use core::arch::x86_64::_mm_srlv_epi32;
use core::arch::x86_64::_mm_storel_epi64;
use core::arch::x86_64::_mm_storeu_si128;
use core::arch::x86_64::_mm_unpackhi_epi8;
use core::arch::x86_64::_mm_unpacklo_epi8;
use core::arch::x86_64::_mm_unpacklo_epi64;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_andnot_si256;
use core::arch::x86_64::_mm256_blend_epi16;
use core::arch::x86_64::_mm256_blendv_epi8;
use core::arch::x86_64::_mm256_broadcastsi128_si256;
use core::arch::x86_64::_mm256_castsi128_si256;
use core::arch::x86_64::_mm256_castsi256_si128;
use core::arch::x86_64::_mm256_extracti128_si256;
use core::arch::x86_64::_mm256_inserti128_si256;
use core::arch::x86_64::_mm256_loadu_si256;
use core::arch::x86_64::_mm256_loadu2_m128i;
use core::arch::x86_64::_mm256_madd_epi16;
use core::arch::x86_64::_mm256_maddubs_epi16;
use core::arch::x86_64::_mm256_mullo_epi16;
use core::arch::x86_64::_mm256_mullo_epi32;
use core::arch::x86_64::_mm256_or_si256;
use core::arch::x86_64::_mm256_packus_epi32;
use core::arch::x86_64::_mm256_permute2x128_si256;
use core::arch::x86_64::_mm256_set1_epi8;
use core::arch::x86_64::_mm256_set1_epi16;
use core::arch::x86_64::_mm256_set1_epi32;
use core::arch::x86_64::_mm256_set1_epi64x;
use core::arch::x86_64::_mm256_setr_epi8;
use core::arch::x86_64::_mm256_setr_epi32;
use core::arch::x86_64::_mm256_shuffle_epi8;
use core::arch::x86_64::_mm256_sll_epi16;
use core::arch::x86_64::_mm256_slli_epi16;
use core::arch::x86_64::_mm256_srl_epi16;
use core::arch::x86_64::_mm256_srli_epi16;
use core::arch::x86_64::_mm256_srli_epi32;
use core::arch::x86_64::_mm256_srli_epi64;
use core::arch::x86_64::_mm256_srlv_epi32;
use core::arch::x86_64::_mm256_storeu_si256;
use core::arch::x86_64::_mm256_sub_epi8;
use core::arch::x86_64::_mm256_unpackhi_epi8;
use core::arch::x86_64::_mm256_unpacklo_epi8;

use super::super::unpack_flat_tail_scalar;
use super::lut_avx2;
use super::lut_rows_avx2;

/// 32-wide AVX2 `vpsrlvd` transpose D=2 flat unpack.
#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn unpack_flat_d2_avx2(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    let c2s128 = unsafe { _mm_loadl_epi64(c2s.as_ptr().cast()) };
    let c2s256 = _mm256_broadcastsi128_si256(c2s128);
    let shifts256 = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    let mask3_256 = _mm256_set1_epi8(0x03);
    let transpose256 = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10,
        14, 3, 7, 11, 15,
    );
    let p_ptr = packed.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut idx = 0usize;

    while idx + 32 <= len {
        let lo = unsafe { p_ptr.add(idx >> 2).cast::<i32>().read_unaligned() }.to_le();
        let hi = unsafe { p_ptr.add((idx >> 2) + 4).cast::<i32>().read_unaligned() }.to_le();
        let words = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_set1_epi32(lo)),
            _mm_set1_epi32(hi),
        );
        let shifted = _mm256_srlv_epi32(words, shifts256);
        let codes = _mm256_and_si256(_mm256_shuffle_epi8(shifted, transpose256), mask3_256);
        unsafe {
            _mm256_storeu_si256(out_ptr.add(idx).cast(), _mm256_shuffle_epi8(c2s256, codes));
        }
        idx += 32;
    }
    if idx + 16 <= len {
        let shifts = _mm_setr_epi32(0, 2, 4, 6);
        let mask3 = _mm_set1_epi8(0x03);
        let transpose = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        let word = unsafe { p_ptr.add(idx >> 2).cast::<u32>().read_unaligned() }.to_le() as i32;
        let shifted = _mm_srlv_epi32(_mm_set1_epi32(word), shifts);
        let codes = _mm_and_si128(_mm_shuffle_epi8(shifted, transpose), mask3);
        unsafe { _mm_storeu_si128(out_ptr.add(idx).cast(), _mm_shuffle_epi8(c2s128, codes)) };
        idx += 16;
    }
    unpack_flat_tail_scalar(2, idx, len, packed, c2s, out);
}

#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn unpack_flat_d4_avx2(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    let tab128 = unsafe { _mm_loadu_si128(c2s.as_ptr().cast()) };
    let tab = _mm256_broadcastsi128_si256(tab128);
    let m0f = _mm256_set1_epi8(0x0F);
    let p_ptr = packed.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut idx = 0usize;

    while idx + 64 <= len {
        let vec = unsafe { _mm256_loadu_si256(p_ptr.add(idx >> 1).cast()) };
        let s_lo = _mm256_shuffle_epi8(tab, _mm256_and_si256(vec, m0f));
        let s_hi = _mm256_shuffle_epi8(tab, _mm256_and_si256(_mm256_srli_epi16::<4>(vec), m0f));
        let u_lo = _mm256_unpacklo_epi8(s_lo, s_hi);
        let u_hi = _mm256_unpackhi_epi8(s_lo, s_hi);
        unsafe {
            _mm256_storeu_si256(
                out_ptr.add(idx).cast(),
                _mm256_permute2x128_si256::<0x20>(u_lo, u_hi),
            );
            _mm256_storeu_si256(
                out_ptr.add(idx + 32).cast(),
                _mm256_permute2x128_si256::<0x31>(u_lo, u_hi),
            );
        }
        idx += 64;
    }
    if idx + 32 <= len {
        let m0f128 = _mm256_castsi256_si128(m0f);
        let raw = unsafe { _mm_loadu_si128(p_ptr.add(idx >> 1).cast()) };
        let lo = _mm_and_si128(raw, m0f128);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), m0f128);
        let codes_lo = _mm_unpacklo_epi8(lo, hi);
        let codes_hi = _mm_unpackhi_epi8(lo, hi);
        let codes = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(codes_lo), codes_hi);
        unsafe {
            _mm256_storeu_si256(out_ptr.add(idx).cast(), _mm256_shuffle_epi8(tab, codes));
        }
        idx += 32;
    }
    if idx + 16 <= len {
        let m0f128 = _mm256_castsi256_si128(m0f);
        let raw = unsafe { _mm_loadl_epi64(p_ptr.add(idx >> 1).cast()) };
        let codes = _mm_and_si128(_mm_unpacklo_epi8(raw, _mm_srli_epi16::<4>(raw)), m0f128);
        unsafe {
            _mm_storeu_si128(out_ptr.add(idx).cast(), _mm_shuffle_epi8(tab128, codes));
        }
        idx += 16;
    }
    unpack_flat_tail_scalar(4, idx, len, packed, c2s, out);
}

/// 64-wide AVX2 pair-gather D=3 flat unpack with 32-wide SSE tail (`x86.h:454-492`).
#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn unpack_flat_d3_avx2(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    let c2s8 = unsafe { _mm_loadl_epi64(c2s.as_ptr().cast()) };
    let c2s16 = _mm_unpacklo_epi64(c2s8, c2s8);
    let c2s256 = _mm256_broadcastsi128_si256(c2s16);
    let pair6_shuf128 = _mm_setr_epi8(0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11);
    let pair6_shuf = _mm256_broadcastsi128_si256(pair6_shuf128);
    let mul6 = _mm256_set1_epi32(0x0001_0010);
    let m3f_even = _mm256_set1_epi16(0x003F);
    let m3f_odd = _mm256_set1_epi16(0x3F00);
    let m7 = _mm256_set1_epi8(7);
    let p_ptr = packed.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut idx = 0usize;
    let mut byte_pos = 0usize;

    while idx + 64 <= len && byte_pos + 28 <= packed.len() {
        let vec = unsafe {
            _mm256_loadu2_m128i(p_ptr.add(byte_pos + 12).cast(), p_ptr.add(byte_pos).cast())
        };
        let x = _mm256_mullo_epi16(_mm256_shuffle_epi8(vec, pair6_shuf), mul6);
        let pair6 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<4>(x), m3f_even),
            _mm256_and_si256(_mm256_srli_epi16::<2>(x), m3f_odd),
        );
        let lo3 = _mm256_and_si256(pair6, m7);
        let hi3 = _mm256_and_si256(_mm256_srli_epi16::<3>(pair6), m7);
        let s_lo = _mm256_shuffle_epi8(c2s256, lo3);
        let s_hi = _mm256_shuffle_epi8(c2s256, hi3);
        let u_lo = _mm256_unpacklo_epi8(s_lo, s_hi);
        let u_hi = _mm256_unpackhi_epi8(s_lo, s_hi);
        unsafe {
            _mm256_storeu_si256(
                out_ptr.add(idx).cast(),
                _mm256_permute2x128_si256::<0x20>(u_lo, u_hi),
            );
            _mm256_storeu_si256(
                out_ptr.add(idx + 32).cast(),
                _mm256_permute2x128_si256::<0x31>(u_lo, u_hi),
            );
        }
        idx += 64;
        byte_pos += 24;
    }
    while idx + 32 <= len {
        // 32 3-bit codes occupy exactly 12 bytes (`pair6_shuf128` only indexes bytes `0..12`), so
        // when the exact slice lacks 4 trailing slack bytes, assemble the 12 bytes via 8B + 4B.
        let vec = if byte_pos + 16 <= packed.len() {
            unsafe { _mm_loadu_si128(p_ptr.add(byte_pos).cast()) }
        } else {
            let lo8 = unsafe { _mm_loadl_epi64(p_ptr.add(byte_pos).cast()) };
            let hi4 = unsafe { p_ptr.add(byte_pos + 8).cast::<i32>().read_unaligned() };
            _mm_insert_epi32::<2>(lo8, hi4)
        };
        let x = _mm_mullo_epi16(
            _mm_shuffle_epi8(vec, pair6_shuf128),
            _mm256_castsi256_si128(mul6),
        );
        let pair6 = _mm_or_si128(
            _mm_and_si128(_mm_srli_epi16::<4>(x), _mm256_castsi256_si128(m3f_even)),
            _mm_and_si128(_mm_srli_epi16::<2>(x), _mm256_castsi256_si128(m3f_odd)),
        );
        let m7_128 = _mm256_castsi256_si128(m7);
        let s_lo = _mm_shuffle_epi8(c2s16, _mm_and_si128(pair6, m7_128));
        let s_hi = _mm_shuffle_epi8(c2s16, _mm_and_si128(_mm_srli_epi16::<3>(pair6), m7_128));
        unsafe {
            _mm_storeu_si128(out_ptr.add(idx).cast(), _mm_unpacklo_epi8(s_lo, s_hi));
            _mm_storeu_si128(out_ptr.add(idx + 16).cast(), _mm_unpackhi_epi8(s_lo, s_hi));
        }
        idx += 32;
        byte_pos += 12;
    }
    unpack_flat_tail_scalar(3, idx, len, packed, c2s, out);
}

/// 32-wide AVX2 pair-gather D=5 flat unpack with 16-wide SSE tail (`x86.h:566-591`, `694-714`).
#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn unpack_flat_d5_avx2(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    let tab0_128 = unsafe { _mm_loadu_si128(c2s.as_ptr().cast()) };
    let tab1_128 = unsafe { _mm_loadu_si128(c2s.as_ptr().add(16).cast()) };
    let tab0 = _mm256_broadcastsi128_si256(tab0_128);
    let tab1 = _mm256_broadcastsi128_si256(tab1_128);
    let pair5_shuf128 = _mm_setr_epi8(0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9);
    let pair5_shuf = _mm256_broadcastsi128_si256(pair5_shuf128);
    let mul5 = _mm256_set1_epi64x(0x0001_0004_0010_0040);
    let m1f_even = _mm256_set1_epi16(0x001F);
    let m1f_odd = _mm256_set1_epi16(0x1F00);
    let p_ptr = packed.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut idx = 0usize;
    let mut byte_pos = 0usize;

    while idx + 32 <= len && byte_pos + 26 <= packed.len() {
        let vec = unsafe {
            _mm256_loadu2_m128i(p_ptr.add(byte_pos + 10).cast(), p_ptr.add(byte_pos).cast())
        };
        let x = _mm256_mullo_epi16(_mm256_shuffle_epi8(vec, pair5_shuf), mul5);
        let codes = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<6>(x), m1f_even),
            _mm256_and_si256(_mm256_srli_epi16::<3>(x), m1f_odd),
        );
        let sel4 = _mm256_slli_epi16::<3>(codes);
        let syms = _mm256_blendv_epi8(
            _mm256_shuffle_epi8(tab0, codes),
            _mm256_shuffle_epi8(tab1, codes),
            sel4,
        );
        unsafe { _mm256_storeu_si256(out_ptr.add(idx).cast(), syms) };
        idx += 32;
        byte_pos += 20;
    }
    while idx + 16 <= len && byte_pos + 16 <= packed.len() {
        let vec = unsafe { _mm_loadu_si128(p_ptr.add(byte_pos).cast()) };
        let x = _mm_mullo_epi16(
            _mm_shuffle_epi8(vec, pair5_shuf128),
            _mm256_castsi256_si128(mul5),
        );
        let codes = _mm_or_si128(
            _mm_and_si128(_mm_srli_epi16::<6>(x), _mm256_castsi256_si128(m1f_even)),
            _mm_and_si128(_mm_srli_epi16::<3>(x), _mm256_castsi256_si128(m1f_odd)),
        );
        let sel4 = _mm_slli_epi16::<3>(codes);
        let syms = _mm_blendv_epi8(
            _mm_shuffle_epi8(tab0_128, codes),
            _mm_shuffle_epi8(tab1_128, codes),
            sel4,
        );
        unsafe { _mm_storeu_si128(out_ptr.add(idx).cast(), syms) };
        idx += 16;
        byte_pos += 10;
    }
    unpack_flat_tail_scalar(5, idx, len, packed, c2s, out);
}

/// 32-wide AVX2 pair-gather D=6 flat unpack with 16-wide SSE tail (`x86.h:593-624`, `751-776`).
#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn unpack_flat_d6_avx2(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    let tab0_128 = unsafe { _mm_loadu_si128(c2s.as_ptr().cast()) };
    let tab1_128 = unsafe { _mm_loadu_si128(c2s.as_ptr().add(16).cast()) };
    let tab2_128 = unsafe { _mm_loadu_si128(c2s.as_ptr().add(32).cast()) };
    let tab3_128 = unsafe { _mm_loadu_si128(c2s.as_ptr().add(48).cast()) };
    let tab0 = _mm256_broadcastsi128_si256(tab0_128);
    let tab1 = _mm256_broadcastsi128_si256(tab1_128);
    let tab2 = _mm256_broadcastsi128_si256(tab2_128);
    let tab3 = _mm256_broadcastsi128_si256(tab3_128);
    let pair6_shuf128 = _mm_setr_epi8(0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11);
    let pair6_shuf = _mm256_broadcastsi128_si256(pair6_shuf128);
    let m3f_even = _mm256_set1_epi16(0x003F);
    let m3f_odd = _mm256_set1_epi16(0x3F00);
    let p_ptr = packed.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut idx = 0usize;
    let mut byte_pos = 0usize;

    while idx + 32 <= len && byte_pos + 28 <= packed.len() {
        let vec = unsafe {
            _mm256_loadu2_m128i(p_ptr.add(byte_pos + 12).cast(), p_ptr.add(byte_pos).cast())
        };
        let pairs = _mm256_shuffle_epi8(vec, pair6_shuf);
        // Each odd word starts four bits earlier in the shuffled byte pairs.
        // Normalize right, then place the second six-bit value in the high byte.
        let pairs = _mm256_blend_epi16::<0xAA>(pairs, _mm256_srli_epi16::<4>(pairs));
        let codes = _mm256_or_si256(
            _mm256_and_si256(pairs, m3f_even),
            _mm256_and_si256(_mm256_slli_epi16::<2>(pairs), m3f_odd),
        );
        let r0 = _mm256_shuffle_epi8(tab0, codes);
        let r1 = _mm256_shuffle_epi8(tab1, codes);
        let r2 = _mm256_shuffle_epi8(tab2, codes);
        let r3 = _mm256_shuffle_epi8(tab3, codes);
        let sel4 = _mm256_slli_epi16::<3>(codes);
        let sel5 = _mm256_slli_epi16::<2>(codes);
        let syms = _mm256_blendv_epi8(
            _mm256_blendv_epi8(r0, r1, sel4),
            _mm256_blendv_epi8(r2, r3, sel4),
            sel5,
        );
        unsafe { _mm256_storeu_si256(out_ptr.add(idx).cast(), syms) };
        idx += 32;
        byte_pos += 24;
    }
    while idx + 16 <= len && byte_pos + 16 <= packed.len() {
        let vec = unsafe { _mm_loadu_si128(p_ptr.add(byte_pos).cast()) };
        let pairs = _mm_shuffle_epi8(vec, pair6_shuf128);
        let pairs = _mm_blend_epi16::<0xAA>(pairs, _mm_srli_epi16::<4>(pairs));
        let codes = _mm_or_si128(
            _mm_and_si128(pairs, _mm256_castsi256_si128(m3f_even)),
            _mm_and_si128(_mm_slli_epi16::<2>(pairs), _mm256_castsi256_si128(m3f_odd)),
        );
        let r0 = _mm_shuffle_epi8(tab0_128, codes);
        let r1 = _mm_shuffle_epi8(tab1_128, codes);
        let r2 = _mm_shuffle_epi8(tab2_128, codes);
        let r3 = _mm_shuffle_epi8(tab3_128, codes);
        let sel4 = _mm_slli_epi16::<3>(codes);
        let sel5 = _mm_slli_epi16::<2>(codes);
        let syms = _mm_blendv_epi8(
            _mm_blendv_epi8(r0, r1, sel4),
            _mm_blendv_epi8(r2, r3, sel4),
            sel5,
        );
        unsafe { _mm_storeu_si128(out_ptr.add(idx).cast(), syms) };
        idx += 16;
        byte_pos += 12;
    }
    unpack_flat_tail_scalar(6, idx, len, packed, c2s, out);
}

/// Unpacks `len` 7-bit codes (LSB first) through `c2s`, 32 per AVX2 u32-lane pair-gather step,
/// with a 16-wide SSE pair-gather tail and 8-wide scalar u64 tail (`x86.h:626-676`, `810-894`).
///
/// # Safety
/// The CPU must support AVX2, `out.len() >= len` and `packed` must hold `ceil(7 * len / 8)`
/// bytes.
#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn unpack_flat_d7_avx2(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 256],
    out: &mut [u8],
) {
    debug_assert!(out.len() >= len);
    let rows = lut_rows_avx2::<8>(c2s);
    let g_lo128 = _mm_setr_epi8(0, 1, 2, 3, 1, 2, 3, 4, 3, 4, 5, 6, 5, 6, 7, 8);
    let g_hi128 = _mm_setr_epi8(7, 8, 9, 10, 8, 9, 10, 11, 10, 11, 12, 13, 12, 13, 14, 15);
    let g_lo = _mm256_broadcastsi128_si256(g_lo128);
    let g_hi = _mm256_broadcastsi128_si256(g_hi128);
    let mul7_128 = _mm_setr_epi32(64, 1, 4, 16);
    let mul7 = _mm256_broadcastsi128_si256(mul7_128);
    let m7f_even = _mm256_set1_epi32(0x0000_007F);
    let m7f_odd = _mm256_set1_epi32(0x0000_7F00);
    let p = packed.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut idx = 0usize;
    let mut byte = 0usize;
    // Each step reads 16 bytes from `byte + 14` (bytes `[byte .. byte + 30)`).
    while idx + 32 <= len && byte + 30 <= packed.len() {
        // SAFETY: `byte + 30 <= packed.len()` and `idx + 32 <= len <= out.len()`.
        unsafe {
            let raw = _mm256_loadu2_m128i(p.add(byte + 14).cast(), p.add(byte).cast());
            let xl = _mm256_mullo_epi32(_mm256_shuffle_epi8(raw, g_lo), mul7);
            let xh = _mm256_mullo_epi32(_mm256_shuffle_epi8(raw, g_hi), mul7);
            let cl = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi32::<6>(xl), m7f_even),
                _mm256_and_si256(_mm256_srli_epi32::<5>(xl), m7f_odd),
            );
            let ch = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi32::<6>(xh), m7f_even),
                _mm256_and_si256(_mm256_srli_epi32::<5>(xh), m7f_odd),
            );
            let codes = _mm256_packus_epi32(cl, ch);
            let syms = lut_avx2(&rows, codes);
            _mm256_storeu_si256(out_ptr.add(idx).cast(), syms);
        }
        idx += 32;
        byte += 28;
    }
    if idx + 16 <= len && byte + 16 <= packed.len() {
        // SAFETY: `byte + 16 <= packed.len()` and `idx + 16 <= len <= out.len()`.
        unsafe {
            let raw = _mm_loadu_si128(p.add(byte).cast());
            let xl = _mm_mullo_epi32(_mm_shuffle_epi8(raw, g_lo128), mul7_128);
            let xh = _mm_mullo_epi32(_mm_shuffle_epi8(raw, g_hi128), mul7_128);
            let m_even = _mm256_castsi256_si128(m7f_even);
            let m_odd = _mm256_castsi256_si128(m7f_odd);
            let cl = _mm_or_si128(
                _mm_and_si128(_mm_srli_epi32::<6>(xl), m_even),
                _mm_and_si128(_mm_srli_epi32::<5>(xl), m_odd),
            );
            let ch = _mm_or_si128(
                _mm_and_si128(_mm_srli_epi32::<6>(xh), m_even),
                _mm_and_si128(_mm_srli_epi32::<5>(xh), m_odd),
            );
            let codes = _mm_packus_epi32(cl, ch);
            let r0 = _mm_shuffle_epi8(_mm256_castsi256_si128(rows[0]), codes);
            let r1 = _mm_shuffle_epi8(_mm256_castsi256_si128(rows[1]), codes);
            let r2 = _mm_shuffle_epi8(_mm256_castsi256_si128(rows[2]), codes);
            let r3 = _mm_shuffle_epi8(_mm256_castsi256_si128(rows[3]), codes);
            let r4 = _mm_shuffle_epi8(_mm256_castsi256_si128(rows[4]), codes);
            let r5 = _mm_shuffle_epi8(_mm256_castsi256_si128(rows[5]), codes);
            let r6 = _mm_shuffle_epi8(_mm256_castsi256_si128(rows[6]), codes);
            let r7 = _mm_shuffle_epi8(_mm256_castsi256_si128(rows[7]), codes);
            let s4 = _mm_slli_epi16::<3>(codes);
            let s5 = _mm_slli_epi16::<2>(codes);
            let s6 = _mm_slli_epi16::<1>(codes);
            let a0 = _mm_blendv_epi8(r0, r1, s4);
            let a1 = _mm_blendv_epi8(r2, r3, s4);
            let a2 = _mm_blendv_epi8(r4, r5, s4);
            let a3 = _mm_blendv_epi8(r6, r7, s4);
            let b0 = _mm_blendv_epi8(a0, a1, s5);
            let b1 = _mm_blendv_epi8(a2, a3, s5);
            _mm_storeu_si128(out_ptr.add(idx).cast(), _mm_blendv_epi8(b0, b1, s6));
        }
        idx += 16;
        byte += 14;
    }
    while idx + 8 <= len && byte + 7 <= packed.len() {
        let w = u64::from(packed[byte])
            | (u64::from(packed[byte + 1]) << 8)
            | (u64::from(packed[byte + 2]) << 16)
            | (u64::from(packed[byte + 3]) << 24)
            | (u64::from(packed[byte + 4]) << 32)
            | (u64::from(packed[byte + 5]) << 40)
            | (u64::from(packed[byte + 6]) << 48);
        out[idx] = c2s[(w & 0x7F) as usize];
        out[idx + 1] = c2s[((w >> 7) & 0x7F) as usize];
        out[idx + 2] = c2s[((w >> 14) & 0x7F) as usize];
        out[idx + 3] = c2s[((w >> 21) & 0x7F) as usize];
        out[idx + 4] = c2s[((w >> 28) & 0x7F) as usize];
        out[idx + 5] = c2s[((w >> 35) & 0x7F) as usize];
        out[idx + 6] = c2s[((w >> 42) & 0x7F) as usize];
        out[idx + 7] = c2s[((w >> 49) & 0x7F) as usize];
        idx += 8;
        byte += 7;
    }
    for (i, o) in out[idx..len].iter_mut().enumerate() {
        let bit = (idx + i) * 7;
        let b = bit >> 3;
        let lo = u16::from(packed[b]);
        let hi = packed.get(b + 1).map_or(0, |&x| u16::from(x));
        *o = c2s[usize::from(((lo | (hi << 8)) >> (bit & 7)) & 0x7F)];
    }
}

/// AVX2 `vpmaddubsw` + `vpmaddwd` flat packer (`avx2_pack.h:60-93`).
#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn pack_flat_codes_avx2(
    depth: u8,
    ranks: &[u8],
    base_rank: u8,
    out_ptr: *mut u8,
    total_bytes: usize,
) -> usize {
    let len = ranks.len();
    let r_ptr = ranks.as_ptr();
    let vbase = _mm256_set1_epi8(base_rank as i8);
    let vmask = _mm256_set1_epi8(((1u8 << depth) - 1) as i8);
    let mut idx = 0usize;

    match depth {
        2 | 3 | 5 | 6 | 7 => {
            let d_u32 = u32::from(depth);
            let d_usize = usize::from(depth);
            let c0 = _mm256_set1_epi16(((1i16 << d_u32) << 8) | 1);
            let c1 = _mm256_set1_epi32(((1i32 << (2 * d_u32)) << 16) | 1);
            let c3 = _mm256_set1_epi64x((1i64 << (4 * d_u32)) - 1);
            let compact = match depth {
                2 => _mm256_setr_epi8(
                    0, 1, 8, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 8, 9, -1, -1,
                    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                ),
                3 => _mm256_setr_epi8(
                    0, 1, 2, 8, 9, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 2, 8, 9, 10,
                    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                ),
                5 => _mm256_setr_epi8(
                    0, 1, 2, 3, 4, 8, 9, 10, 11, 12, -1, -1, -1, -1, -1, -1, 0, 1, 2, 3, 4, 8, 9,
                    10, 11, 12, -1, -1, -1, -1, -1, -1,
                ),
                6 => _mm256_setr_epi8(
                    0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, -1, -1, -1, -1, 0, 1, 2, 3, 4, 5, 8, 9,
                    10, 11, 12, 13, -1, -1, -1, -1,
                ),
                _ => _mm256_setr_epi8(
                    0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, -1, -1, 0, 1, 2, 3, 4, 5, 6, 8,
                    9, 10, 11, 12, 13, 14, -1, -1,
                ),
            };
            while idx + 32 <= len && ((idx * d_usize) >> 3) + 2 * d_usize + 16 <= total_bytes {
                let cb = _mm256_and_si256(
                    _mm256_sub_epi8(unsafe { _mm256_loadu_si256(r_ptr.add(idx).cast()) }, vbase),
                    vmask,
                );
                let mut val = _mm256_maddubs_epi16(c0, cb);
                val = _mm256_madd_epi16(val, c1);
                let shifted = match depth {
                    2 => _mm256_srli_epi64::<24>(val),
                    3 => _mm256_srli_epi64::<20>(val),
                    5 => _mm256_srli_epi64::<12>(val),
                    6 => _mm256_srli_epi64::<8>(val),
                    _ => _mm256_srli_epi64::<4>(val),
                };
                val = _mm256_or_si256(_mm256_and_si256(val, c3), _mm256_andnot_si256(c3, shifted));
                let out_y = _mm256_shuffle_epi8(val, compact);
                let outpos = (idx * d_usize) >> 3;
                unsafe {
                    _mm_storeu_si128(out_ptr.add(outpos).cast(), _mm256_castsi256_si128(out_y));
                    _mm_storeu_si128(
                        out_ptr.add(outpos + 2 * d_usize).cast(),
                        _mm256_extracti128_si256::<1>(out_y),
                    );
                }
                idx += 32;
            }
        }
        4 => {
            let c0 = _mm256_set1_epi16((16 << 8) | 1);
            let compact = _mm256_setr_epi8(
                0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1, 0, 2, 4, 6, 8, 10, 12,
                14, -1, -1, -1, -1, -1, -1, -1, -1,
            );
            while idx + 32 <= len {
                let cb = _mm256_and_si256(
                    _mm256_sub_epi8(unsafe { _mm256_loadu_si256(r_ptr.add(idx).cast()) }, vbase),
                    vmask,
                );
                let packed = _mm256_shuffle_epi8(_mm256_maddubs_epi16(c0, cb), compact);
                let outpos = idx >> 1;
                unsafe {
                    _mm_storel_epi64(out_ptr.add(outpos).cast(), _mm256_castsi256_si128(packed));
                    _mm_storel_epi64(
                        out_ptr.add(outpos + 8).cast(),
                        _mm256_extracti128_si256::<1>(packed),
                    );
                }
                idx += 32;
            }
        }
        _ => {}
    }
    idx
}

/// Decode complete tiles directly through K 16-byte lookup rows. Keep the two
/// halves of each interleaved 64-byte row in independent AVX2 vectors.
///
/// # Safety
/// The CPU must support AVX2.
#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn unpack_vertical<const D: usize, const K: usize>(
    packed: &[u8],
    lut: &[u8; 256],
    out: &mut [u8],
) {
    const {
        assert!(D >= 2 && D <= 7 && K == (1usize << D).div_ceil(16));
    }
    let rows = crate::vertical::rows(D);
    let tile = 64 * rows;
    assert!(out.len().is_multiple_of(tile));
    assert_eq!(packed.len(), out.len() / 8 * D);
    let tables = lut_rows_avx2::<K>(lut);
    let mask = _mm256_set1_epi8(((1u16 << D) - 1) as i8);
    for (src, dst) in packed
        .chunks_exact(tile * D / 8)
        .zip(out.chunks_exact_mut(tile))
    {
        for lane in [0, 32] {
            for row in 0..rows {
                let bit = row * D;
                let shift = bit % 8;
                let offset = bit / 8 * 64 + lane;
                // SAFETY: Whole tiles have rows(D)*D/8 input rows. A crossing
                // code always has another input row. Each load and store
                // touches exactly one 32-byte half of the respective row.
                unsafe {
                    let v = _mm256_loadu_si256(src.as_ptr().add(offset).cast());
                    let mut idx = _mm256_srl_epi16(v, _mm_cvtsi32_si128(shift as i32));
                    if shift + D > 8 {
                        let next = _mm256_loadu_si256(src.as_ptr().add(offset + 64).cast());
                        let hi = _mm256_sll_epi16(next, _mm_cvtsi32_si128((8 - shift) as i32));
                        // Word shifts can carry bits between byte lanes. Keep
                        // exactly the low 8 - shift bits from the first row.
                        let keep = _mm256_set1_epi8(((1u16 << (8 - shift)) - 1) as i8);
                        idx = _mm256_or_si256(
                            _mm256_and_si256(idx, keep),
                            _mm256_andnot_si256(keep, hi),
                        );
                    }
                    let values = lut_avx2(&tables, _mm256_and_si256(idx, mask));
                    _mm256_storeu_si256(dst.as_mut_ptr().add(row * 64 + lane).cast(), values);
                }
            }
        }
    }
}
