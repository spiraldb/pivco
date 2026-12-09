// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use core::arch::x86_64::{
    _mm256_add_epi64, _mm256_andnot_si256, _mm256_loadu_si256, _mm256_or_si256, _mm256_sad_epu8,
    _mm256_set1_epi8, _mm256_setzero_si256, _mm256_storeu_si256, _mm256_testz_si256,
};

/// Adds a verified zero/one histogram without indexed per-byte updates.
/// Returns false with counts untouched when any other symbol occurs.
///
/// # Safety
/// AVX2 must be available.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn accumulate_boolean(bytes: &[u8], counts: &mut [u64; 256]) -> bool {
    let one = _mm256_set1_epi8(1);
    let zero = _mm256_setzero_si256();
    let mut total = _mm256_setzero_si256();
    let mut at = 0usize;
    while at + 128 <= bytes.len() {
        // SAFETY: The loop bounds cover four complete source vectors.
        let [first, second, third, fourth] = unsafe {
            let p = bytes.as_ptr().add(at);
            [
                _mm256_loadu_si256(p.cast()),
                _mm256_loadu_si256(p.add(32).cast()),
                _mm256_loadu_si256(p.add(64).cast()),
                _mm256_loadu_si256(p.add(96).cast()),
            ]
        };
        let all = _mm256_or_si256(
            _mm256_or_si256(first, second),
            _mm256_or_si256(third, fourth),
        );
        let invalid = _mm256_andnot_si256(one, all);
        if _mm256_testz_si256(invalid, invalid) == 0 {
            return false;
        }
        let ab = _mm256_add_epi64(_mm256_sad_epu8(first, zero), _mm256_sad_epu8(second, zero));
        let cd = _mm256_add_epi64(_mm256_sad_epu8(third, zero), _mm256_sad_epu8(fourth, zero));
        total = _mm256_add_epi64(total, _mm256_add_epi64(ab, cd));
        at += 128;
    }
    let mut lanes = [0u64; 4];
    // SAFETY: lanes is exactly one writable 32-byte vector.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), total) };
    let mut ones: u64 = lanes.into_iter().sum();
    for &b in &bytes[at..] {
        if b > 1 {
            return false;
        }
        ones += u64::from(b);
    }
    counts[0] = counts[0].saturating_add(bytes.len() as u64 - ones);
    counts[1] = counts[1].saturating_add(ones);
    true
}
