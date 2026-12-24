// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! AVX2 masked-bitmap expansion and compression.

use core::arch::x86_64::__m128i;
use core::arch::x86_64::_mm_loadl_epi64;
use core::arch::x86_64::_mm_loadu_si128;
use core::arch::x86_64::_mm_shuffle_epi8;
use core::arch::x86_64::_mm_storel_epi64;
use core::arch::x86_64::_mm_storeu_si128;
use core::arch::x86_64::_mm256_blendv_epi8;
use core::arch::x86_64::_mm256_castsi128_si256;
use core::arch::x86_64::_mm256_castsi256_si128;
use core::arch::x86_64::_mm256_inserti128_si256;
use core::arch::x86_64::_mm256_permute4x64_epi64;
use core::arch::x86_64::_mm256_set1_epi8;
use core::arch::x86_64::_mm256_shuffle_epi8;
use core::mem::MaybeUninit;

use crate::simd::EXPAND_OVERREAD;
use crate::simd::tables::COMPRESS_RIGHT_TAB;
use crate::simd::tables::EXPAND_FILL_TAB;
use crate::simd::tables::EXPAND_REPEAT_TAB;

/// Expands two 8-byte groups per step with a `VPSHUFB` in each lane. Unselected bytes take `fill`,
/// or with `REPEAT` the literal before them, which needs `used > 0`.
#[target_feature(enable = "avx2,popcnt")]
pub(in crate::simd) fn expand_pairs_avx2<const REPEAT: bool>(
    mask: &[u8],
    lits: &[u8],
    used: usize,
    fill: u8,
    out: &mut [MaybeUninit<u8>],
) -> (usize, usize) {
    // The repeat table counts from the literal before the group.
    let back = usize::from(REPEAT);
    assert!(used >= back, "a repeat needs a literal before its position");
    let table = if REPEAT {
        &EXPAND_REPEAT_TAB.0
    } else {
        &EXPAND_FILL_TAB.0
    };
    let fill = _mm256_set1_epi8(fill as i8);
    let mut pos = used;
    let mut pairs = 0usize;
    for (&[m0, m1], dst) in mask
        .as_chunks::<2>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<16>().0)
    {
        if pos + EXPAND_OVERREAD > lits.len() {
            break;
        }
        let next = pos + m0.count_ones() as usize;
        // SAFETY: a group reads 16 bytes from at most 8 past `pos`, all below
        // `pos + EXPAND_OVERREAD`, and `pos >= back`. Table rows hold 8 bytes, `dst` 16.
        unsafe {
            let load = |at: usize| _mm_loadu_si128(lits.as_ptr().add(at - back).cast());
            let row = |m: u8| -> __m128i { _mm_loadl_epi64(table[usize::from(m)].as_ptr().cast()) };
            let src = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(load(pos)), load(next));
            let idx = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(row(m0)), row(m1));
            let mut bytes = _mm256_shuffle_epi8(src, idx);
            if !REPEAT {
                // Indices of unselected bytes have their sign bit set.
                bytes = _mm256_blendv_epi8(bytes, fill, idx);
            }
            let bytes = _mm256_permute4x64_epi64::<0b1000>(bytes);
            _mm_storeu_si128(dst.as_mut_ptr().cast(), _mm256_castsi256_si128(bytes));
        }
        pos = next + m1.count_ones() as usize;
        pairs += 1;
    }
    (pairs, pos - used)
}

/// Packs the selected bytes of each 8-byte group with a table lookup.
///
/// # Safety
/// `mask` covers `src`, and `out` holds 8 bytes more than it selects.
#[target_feature(enable = "avx2,popcnt")]
pub(in crate::simd) unsafe fn compress_masked_avx2(
    mask: &[u8],
    src: &[u8],
    out: &mut [u8],
) -> (usize, usize) {
    let mut written = 0usize;
    let groups = src.as_chunks::<8>().0;
    for (&m, group) in mask.iter().zip(groups) {
        // SAFETY: `group` and the table row hold 8 bytes, and by the caller's contract `out` has 8
        // from `written`.
        unsafe {
            let bytes = _mm_loadl_epi64(group.as_ptr().cast());
            let row = COMPRESS_RIGHT_TAB.0[usize::from(m)].as_ptr();
            let packed = _mm_shuffle_epi8(bytes, _mm_loadl_epi64(row.cast()));
            _mm_storel_epi64(out.as_mut_ptr().add(written).cast(), packed);
        }
        written += m.count_ones() as usize;
    }
    (8 * groups.len(), written)
}
