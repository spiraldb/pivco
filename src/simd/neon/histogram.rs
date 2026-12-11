// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use core::arch::aarch64::{vaddq_u8, vaddvq_u8, vceqq_u8, vdupq_n_u8, vld1q_u8, vshrq_n_u8};

/// Count zero-heavy inputs after compacting their nonzero bytes. The probe only selects
/// an algorithm: every input byte contributes to the exact, saturating histogram.
/// Returns false without modifying counts when the probe rejects the input.
///
/// # Safety
/// NEON must be available and `bytes` must contain at least 16 bytes.
#[target_feature(enable = "neon")]
pub(in crate::simd) unsafe fn accumulate_zero_heavy_neon(
    bytes: &[u8],
    counts: &mut [u64; 256],
) -> bool {
    let step = (bytes.len() - 16) / 7;
    let zero = vdupq_n_u8(0);
    let mut hits = zero;
    for i in 0..8 {
        // SAFETY: Each of the eight distributed windows contains 16 readable bytes.
        let v = unsafe { vld1q_u8(bytes.as_ptr().add(i * step)) };
        hits = vaddq_u8(hits, vshrq_n_u8::<7>(vceqq_u8(v, zero)));
    }
    // At most eight hits per lane and 128 in total: neither byte sum can overflow.
    if vaddvq_u8(hits) < 48 {
        return false;
    }
    // SAFETY: NEON is available; the worker checks every byte, including probe misses.
    unsafe { count_nonzero_neon(bytes, counts) };
    true
}

// Keep scratch initialization out of the rejected-probe path.
#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn count_nonzero_neon(bytes: &[u8], counts: &mut [u64; 256]) {
    const CHUNK: usize = 4096;
    let mut filtered = [0u8; CHUNK + 64];
    let mut bitmap = [0u8; CHUNK / 8];
    // Bound every u32 bin even when a misleading probe selects a constant nonzero suffix.
    for sub in bytes.chunks(1usize << 30) {
        let mut stripes = [[0u32; 272]; 4];
        let mut zeros = 0u64;
        for chunk in sub.chunks(CHUNK) {
            // SAFETY: The bitmap covers the complete chunk and the output has 64 bytes
            // of partition slack. With pivot 1, the kept side contains exactly nonzeros.
            let n = unsafe {
                super::partition_one_side_neon::<true>(chunk, 1, &mut bitmap, &mut filtered)
            };
            zeros += (chunk.len() - n) as u64;
            let (words, tail) = filtered[..n].as_chunks::<4>();
            for c in words {
                for lane in 0..4 {
                    stripes[lane][usize::from(c[lane])] += 1;
                }
            }
            for &b in tail {
                stripes[0][usize::from(b)] += 1;
            }
        }
        for (i, count) in counts.iter_mut().enumerate() {
            let sum = stripes.iter().map(|stripe| u64::from(stripe[i])).sum();
            *count = count.saturating_add(sum);
        }
        counts[0] = counts[0].saturating_add(zeros);
    }
}
