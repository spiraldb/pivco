// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Merge a packed four-bit left child directly into its parent's output.

use core::arch::x86_64::{
    __m512i, _mm_loadu_si128, _mm512_add_epi8, _mm512_broadcast_i32x4, _mm512_loadu_si512,
    _mm512_mask_expandloadu_epi8, _mm512_maskz_expand_epi8, _mm512_multishift_epi64_epi8,
    _mm512_permutexvar_epi8, _mm512_set1_epi8, _mm512_storeu_si512,
};

use super::flat::FLAT_TABLES;

/// The left stream starts at the next nibble after the previous group, which
/// may be the high nibble of a byte. The same byte permutation works for both.
struct Flat4 {
    lut: __m512i,
    spread: __m512i,
    shifts: [__m512i; 2],
}

impl Flat4 {
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    fn new(symbols: &[u8; 256]) -> Self {
        let (spread, shifts) = &FLAT_TABLES[4];
        // SAFETY: Each table has 64 bytes and the alphabet has at least 16.
        unsafe {
            let shifts = _mm512_loadu_si512(shifts.as_ptr().cast());
            Self {
                lut: _mm512_broadcast_i32x4(_mm_loadu_si128(symbols.as_ptr().cast())),
                spread: _mm512_loadu_si512(spread.as_ptr().cast()),
                shifts: [shifts, _mm512_add_epi8(shifts, _mm512_set1_epi8(4))],
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    unsafe fn load(&self, packed: *const u8, pos: usize) -> __m512i {
        // SAFETY: Caller leaves 64 readable bytes after the packed stream.
        let raw = unsafe { _mm512_loadu_si512(packed.add(pos / 2).cast()) };
        let words = _mm512_permutexvar_epi8(self.spread, raw);
        let codes = _mm512_multishift_epi64_epi8(self.shifts[pos & 1], words);
        _mm512_permutexvar_epi8(codes, self.lut)
    }
}

/// The packed slice includes the rest of the block body for vector load slack.
/// Return the number of right slots. A mismatch leaves the output untouched.
pub(crate) fn merge_flat4(
    lvl: crate::simd::Level,
    bitmap: &[u8],
    packed: &[u8],
    symbols: &[u8; 256],
    right: &[u8],
    out: &mut [u8],
) -> usize {
    use crate::simd::Level;
    match lvl.get() {
        Level::Scalar | Level::Avx2 => unreachable!("merge_flat4 needs AVX-512"),
        Level::Avx512 | Level::Avx512Ice => {}
    }
    assert!(out.len().is_multiple_of(64) && bitmap.len() == out.len() / 8);
    assert!(right.len() <= out.len());
    assert!(packed.len() >= (out.len() - right.len()).div_ceil(2) + 64);
    let count = crate::simd::popcount_bits(lvl, bitmap, out.len());
    if count != right.len() {
        return count;
    }
    // SAFETY: The level check covers all intrinsics. The bitmap consumes
    // exactly right.len() bytes and the remaining positions are packed codes.
    unsafe { merge_flat4_avx512(bitmap, packed, symbols, right, out) }
    count
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,popcnt")]
unsafe fn merge_flat4_avx512(
    bitmap: &[u8],
    packed: &[u8],
    symbols: &[u8; 256],
    right: &[u8],
    out: &mut [u8],
) {
    let left = Flat4::new(symbols);
    let mut consumed = 0;
    for (i, word) in bitmap.as_chunks::<8>().0.iter().enumerate() {
        let mask = u64::from_le_bytes(*word);
        let pos = i * 64;
        // SAFETY: Every set bit consumes one right byte and every clear
        // bit one left code. A word corresponds to 64 writable output bytes.
        unsafe {
            let values = left.load(packed.as_ptr(), pos - consumed);
            let a = _mm512_maskz_expand_epi8(!mask, values);
            let result = _mm512_mask_expandloadu_epi8(a, mask, right.as_ptr().add(consumed).cast());
            _mm512_storeu_si512(out.as_mut_ptr().add(pos).cast(), result);
        }
        consumed += mask.count_ones() as usize;
    }
}
