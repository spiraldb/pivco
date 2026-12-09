// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

/// Adds only missing symbols, retaining the positive weights from the sampled histogram.
///
/// # Safety
/// AVX-512 F, BW, and VBMI must be available. `seen` and `active` must describe the
/// nonzero bins in `counts`.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
pub(super) unsafe fn patch_avx512(
    bytes: &[u8],
    counts: &mut [u64; 256],
    seen: &mut [u8; 32],
    mut active: usize,
) {
    use core::arch::x86_64::{
        _mm512_and_si512, _mm512_loadu_si512, _mm512_maskz_loadu_epi8, _mm512_permutexvar_epi8,
        _mm512_set1_epi8, _mm512_set1_epi64, _mm512_srli_epi16, _mm512_test_epi8_mask,
    };

    let mask31 = _mm512_set1_epi8(31);
    let bit_lut = _mm512_set1_epi64(i64::from_le_bytes([1, 2, 4, 8, 16, 32, 64, 128]));
    // SAFETY: Only the first 32 byte lanes are loaded from the 32-byte bitset.
    let mut table = unsafe { _mm512_maskz_loadu_epi8(0xFFFF_FFFF, seen.as_ptr().cast()) };
    let mut at = 0usize;
    while at + 64 <= bytes.len() {
        // SAFETY: The loop bounds cover all 64 source bytes.
        let values = unsafe { _mm512_loadu_si512(bytes.as_ptr().add(at).cast()) };
        let groups = _mm512_and_si512(_mm512_srli_epi16::<3>(values), mask31);
        let member_bits = _mm512_permutexvar_epi8(groups, table);
        // The bit lookup repeats every eight positions, so VPERMB ignores all
        // source bits above the low three without an additional masking step.
        let symbol_bits = _mm512_permutexvar_epi8(values, bit_lut);
        let missing = !_mm512_test_epi8_mask(member_bits, symbol_bits);
        if missing != 0 {
            if patch_mask(&bytes[at..at + 64], missing, counts, seen, &mut active) {
                return;
            }
            // SAFETY: The updated bitset still holds exactly 32 initialized bytes.
            table = unsafe { _mm512_maskz_loadu_epi8(0xFFFF_FFFF, seen.as_ptr().cast()) };
        }
        at += 64;
    }
    for &byte in &bytes[at..] {
        let count = &mut counts[usize::from(byte)];
        if *count == 0 {
            *count = 1;
        }
    }
}

/// AVX2 counterpart: retain four membership results so the common all-seen case
/// only needs one test and the newly seen bytes can be visited directly.
///
/// # Safety
/// AVX2 must be available. `seen` and `active` must describe the nonzero bins in `counts`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn patch_avx2(
    bytes: &[u8],
    counts: &mut [u64; 256],
    seen: &mut [u8; 32],
    mut active: usize,
) {
    use core::arch::x86_64::{
        _mm_loadu_si128, _mm256_and_si256, _mm256_andnot_si256, _mm256_blendv_epi8,
        _mm256_broadcastsi128_si256, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8,
        _mm256_or_si256, _mm256_set1_epi8, _mm256_set1_epi64x, _mm256_setzero_si256,
        _mm256_shuffle_epi8, _mm256_srli_epi16, _mm256_testz_si256,
    };

    let bit_lut = _mm256_set1_epi64x(i64::from_le_bytes([1, 2, 4, 8, 16, 32, 64, 128]));
    let mask7 = _mm256_set1_epi8(7);
    let mask15 = _mm256_set1_epi8(15);
    let zero = _mm256_setzero_si256();
    // SAFETY: Each half of `seen` holds 16 initialized bytes.
    let (mut seen_lo, mut seen_hi) = unsafe {
        (
            _mm256_broadcastsi128_si256(_mm_loadu_si128(seen.as_ptr().cast())),
            _mm256_broadcastsi128_si256(_mm_loadu_si128(seen.as_ptr().add(16).cast())),
        )
    };
    let mut at = 0usize;
    while at + 128 <= bytes.len() {
        macro_rules! unseen {
            ($offset:expr) => {{
                // SAFETY: The loop bounds cover all four complete source vectors.
                let values = unsafe { _mm256_loadu_si256(bytes.as_ptr().add(at + $offset).cast()) };
                let groups = _mm256_and_si256(_mm256_srli_epi16::<3>(values), mask15);
                let members = _mm256_blendv_epi8(
                    _mm256_shuffle_epi8(seen_lo, groups),
                    _mm256_shuffle_epi8(seen_hi, groups),
                    values,
                );
                let bits = _mm256_shuffle_epi8(bit_lut, _mm256_and_si256(values, mask7));
                _mm256_andnot_si256(members, bits)
            }};
        }
        let missing = [unseen!(0), unseen!(32), unseen!(64), unseen!(96)];
        let all = _mm256_or_si256(
            _mm256_or_si256(missing[0], missing[1]),
            _mm256_or_si256(missing[2], missing[3]),
        );
        if _mm256_testz_si256(all, all) == 0 {
            for (group, vector) in missing.into_iter().enumerate() {
                let mask = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(vector, zero)) as u32);
                let start = at + group * 32;
                if patch_mask(
                    &bytes[start..start + 32],
                    u64::from(mask),
                    counts,
                    seen,
                    &mut active,
                ) {
                    return;
                }
            }
            // SAFETY: Reload both initialized halves after adding newly seen symbols.
            (seen_lo, seen_hi) = unsafe {
                (
                    _mm256_broadcastsi128_si256(_mm_loadu_si128(seen.as_ptr().cast())),
                    _mm256_broadcastsi128_si256(_mm_loadu_si128(seen.as_ptr().add(16).cast())),
                )
            };
        }
        at += 128;
    }
    for &byte in &bytes[at..] {
        let count = &mut counts[usize::from(byte)];
        if *count == 0 {
            *count = 1;
        }
    }
}

/// `missing` only contains bit positions inside `bytes`.
#[inline]
fn patch_mask(
    bytes: &[u8],
    mut missing: u64,
    counts: &mut [u64; 256],
    seen: &mut [u8; 32],
    active: &mut usize,
) -> bool {
    while missing != 0 {
        let offset = missing.trailing_zeros() as usize;
        let symbol = usize::from(bytes[offset]);
        if counts[symbol] == 0 {
            counts[symbol] = 1;
            seen[symbol >> 3] |= 1u8 << (symbol & 7);
            *active += 1;
            if *active == 256 {
                return true;
            }
        }
        missing &= missing - 1;
    }
    false
}
