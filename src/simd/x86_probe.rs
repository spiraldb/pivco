// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
//! Exact sample-probe alphabet and repeated-word classification.

#![expect(clippy::cast_possible_wrap, clippy::cast_sign_loss)]

/// # Safety
/// CPU supports the target features; every offset covers a complete 192-byte sample.
#[target_feature(enable = "avx2,popcnt")]
pub(super) unsafe fn probe_avx2(
    bytes: &[u8],
    offsets: &[usize],
    allow_wide: bool,
) -> Option<(usize, [u8; 5], usize)> {
    use core::arch::x86_64::{
        __m256i, _mm256_castsi256_pd, _mm256_cmpeq_epi8, _mm256_cmpeq_epi64, _mm256_loadu_si256,
        _mm256_movemask_epi8, _mm256_movemask_pd, _mm256_set1_epi8, _mm256_setzero_si256,
        _mm256_shuffle_epi32,
    };
    let mut known = [0u8; 5];
    let mut vectors: [__m256i; 4] = [_mm256_setzero_si256(); 4];
    let mut n = 0usize;
    let mut equal = 0usize;
    for &offset in offsets {
        for chunk in (0..192).step_by(32) {
            // SAFETY: sample bounds are guaranteed by the caller.
            let input = unsafe { _mm256_loadu_si256(bytes.as_ptr().add(offset + chunk).cast()) };
            equal += (_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(
                input,
                _mm256_shuffle_epi32::<0x4E>(input),
            ))) as u32
                & 5)
            .count_ones() as usize;
            // Four vectors identify every symbol in a narrow probe. The fifth
            // distinct value proves that a scalar full-sample fallback may be needed.
            if n < 5 {
                let mut missing = u64::from(u32::MAX);
                for &value in &vectors[..n] {
                    missing &=
                        !(u64::from(_mm256_movemask_epi8(_mm256_cmpeq_epi8(input, value)) as u32));
                }
                while missing != 0 {
                    let position = missing.trailing_zeros() as usize;
                    let symbol = bytes[offset + chunk + position];
                    known[n] = symbol;
                    n += 1;
                    if n == 5 {
                        if !allow_wide {
                            return None;
                        }
                        break;
                    }
                    let value = _mm256_set1_epi8(symbol as i8);
                    vectors[n - 1] = value;
                    missing &=
                        !(u64::from(_mm256_movemask_epi8(_mm256_cmpeq_epi8(input, value)) as u32));
                }
            }
        }
    }
    known[..n].sort_unstable();
    Some((equal, known, n))
}

/// # Safety
/// CPU supports the target features; every offset covers a complete 192-byte sample.
#[target_feature(enable = "avx512f,avx512bw,popcnt")]
pub(super) unsafe fn probe_avx512(
    bytes: &[u8],
    offsets: &[usize],
    allow_wide: bool,
) -> Option<(usize, [u8; 5], usize)> {
    use core::arch::x86_64::{
        __m512i, _mm512_cmpeq_epi8_mask, _mm512_cmpeq_epi64_mask, _mm512_loadu_si512,
        _mm512_set1_epi8, _mm512_setzero_si512, _mm512_shuffle_epi32,
    };
    let mut known = [0u8; 5];
    let mut vectors: [__m512i; 4] = [_mm512_setzero_si512(); 4];
    let mut n = 0usize;
    let mut equal = 0usize;
    for &offset in offsets {
        for chunk in (0..192).step_by(64) {
            // SAFETY: sample bounds are guaranteed by the caller.
            let input = unsafe { _mm512_loadu_si512(bytes.as_ptr().add(offset + chunk).cast()) };
            equal += (_mm512_cmpeq_epi64_mask(input, _mm512_shuffle_epi32::<0x4E>(input)) & 0x55)
                .count_ones() as usize;
            // Four vectors identify every symbol in a narrow probe. The fifth
            // distinct value proves that a scalar full-sample fallback may be needed.
            if n < 5 {
                let mut missing = u64::MAX;
                for &value in &vectors[..n] {
                    missing &= !(_mm512_cmpeq_epi8_mask(input, value));
                }
                while missing != 0 {
                    let position = missing.trailing_zeros() as usize;
                    let symbol = bytes[offset + chunk + position];
                    known[n] = symbol;
                    n += 1;
                    if n == 5 {
                        if !allow_wide {
                            return None;
                        }
                        break;
                    }
                    let value = _mm512_set1_epi8(symbol as i8);
                    vectors[n - 1] = value;
                    missing &= !(_mm512_cmpeq_epi8_mask(input, value));
                }
            }
        }
    }
    known[..n].sort_unstable();
    Some((equal, known, n))
}
