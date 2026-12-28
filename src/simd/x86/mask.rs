// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! AVX2 masked-bitmap expansion and compression.

use core::arch::x86_64::_mm_loadl_epi64;
use core::arch::x86_64::_mm_loadu_si128;
use core::arch::x86_64::_mm_shuffle_epi8;
use core::arch::x86_64::_mm_storel_epi64;
use core::arch::x86_64::_mm256_add_epi8;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_blendv_epi8;
use core::arch::x86_64::_mm256_castsi128_si256;
use core::arch::x86_64::_mm256_cmpeq_epi8;
use core::arch::x86_64::_mm256_inserti128_si256;
use core::arch::x86_64::_mm256_set1_epi8;
use core::arch::x86_64::_mm256_set1_epi64x;
use core::arch::x86_64::_mm256_setr_epi8;
use core::arch::x86_64::_mm256_setr_epi64x;
use core::arch::x86_64::_mm256_shuffle_epi8;
use core::arch::x86_64::_mm256_slli_epi16;
use core::arch::x86_64::_mm256_srli_epi16;
use core::arch::x86_64::_mm256_storeu_si256;
use core::mem::MaybeUninit;

use crate::simd::EXPAND_WORD;
use crate::simd::tables::COMPRESS_RIGHT_TAB;
use crate::simd::tables::byte_counts;

/// Expands 64 bytes per mask word, 16 per lane with one `VPSHUFB`. Unselected bytes take `fill`,
/// or with `REPEAT` the literal before them, which needs `used > 0`.
#[target_feature(enable = "avx2,popcnt")]
pub(in crate::simd) fn expand_words_avx2<const REPEAT: bool>(
    mask: &[[u8; 8]],
    lits: &[u8],
    used: usize,
    fill: u8,
    out: &mut [[MaybeUninit<u8>; EXPAND_WORD]],
) -> (usize, usize) {
    const fn splat(byte: u8) -> i64 {
        i64::from_le_bytes([byte; 8])
    }
    assert!(
        !REPEAT || used > 0,
        "a repeat needs a literal before its position"
    );
    let fill = _mm256_set1_epi8(fill as i8);
    // Byte `i` of a group copies its mask byte. Bits `0..=i` count towards its rank.
    let own_group = [
        _mm256_setr_epi64x(splat(0), splat(1), splat(2), splat(3)),
        _mm256_setr_epi64x(splat(4), splat(5), splat(6), splat(7)),
    ];
    let up_to = _mm256_set1_epi64x(i64::from_le_bytes([1, 3, 7, 15, 31, 63, 127, 255]));
    let own_bit = _mm256_set1_epi64x(i64::from_le_bytes([1, 2, 4, 8, 16, 32, 64, 128]));
    // The second group of a lane also counts the whole first group.
    let first_group = [
        _mm256_setr_epi64x(splat(0xFF), splat(0), splat(0xFF), splat(2)),
        _mm256_setr_epi64x(splat(0xFF), splat(4), splat(0xFF), splat(6)),
    ];
    let nibble = _mm256_set1_epi8(15);
    #[rustfmt::skip]
    let ones = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    );
    let mut pos = used;
    let mut words = 0usize;
    for (groups, dst) in mask.iter().zip(out) {
        if pos + EXPAND_WORD > lits.len() {
            break;
        }
        let word = u64::from_le_bytes(*groups);
        let (counts, before) = byte_counts(word);
        let group_counts = _mm256_set1_epi64x(counts as i64);
        let word = _mm256_set1_epi64x(word as i64);
        for (half, dst) in dst.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let bits = _mm256_shuffle_epi8(word, own_group[half]);
            let ranked = _mm256_and_si256(bits, up_to);
            let low = _mm256_and_si256(ranked, nibble);
            let high = _mm256_and_si256(_mm256_srli_epi16::<4>(ranked), nibble);
            let rank = _mm256_add_epi8(
                _mm256_add_epi8(
                    _mm256_shuffle_epi8(ones, low),
                    _mm256_shuffle_epi8(ones, high),
                ),
                _mm256_shuffle_epi8(group_counts, first_group[half]),
            );
            // The 16 literals from each lane's position, less `back`.
            let load = |back: usize| {
                let at = |g: usize| pos + usize::from(before[g]) - back;
                // SAFETY: at most 8 literals per group come before group `g <= 6`, so 16 bytes
                // from there are below `pos + 64`. `back` is 1 only with `REPEAT`, and `pos > 0`.
                unsafe {
                    let lane = |g: usize| _mm_loadu_si128(lits.as_ptr().add(at(g)).cast());
                    _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(lane(4 * half)),
                        lane(4 * half + 2),
                    )
                }
            };
            let bytes = if REPEAT {
                // Ranks count from the literal before the lane. The last one is 16, past the
                // shuffle, when the lane is all literals: byte 15 of the lane's load.
                let past = _mm256_slli_epi16::<3>(rank);
                _mm256_blendv_epi8(_mm256_shuffle_epi8(load(1), rank), load(0), past)
            } else {
                let index = _mm256_add_epi8(rank, _mm256_set1_epi8(-1));
                let selected = _mm256_cmpeq_epi8(_mm256_and_si256(bits, own_bit), own_bit);
                _mm256_blendv_epi8(fill, _mm256_shuffle_epi8(load(0), index), selected)
            };
            // SAFETY: `dst` holds 32 bytes.
            unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast(), bytes) };
        }
        pos += usize::from(before[7]) + usize::from(counts.to_le_bytes()[7]);
        words += 1;
    }
    (words, pos - used)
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
