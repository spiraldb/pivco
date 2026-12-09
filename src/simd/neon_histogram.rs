// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use core::arch::aarch64::{
    vaddlvq_u16, vaddq_u8, vdupq_n_u16, vld1q_u8, vmaxvq_u8, vorrq_u8, vpadalq_u8,
};

/// Counts a verified zero/one alphabet without dependent indexed counter updates.
/// Returns false with counts untouched if any other symbol occurs.
///
/// # Safety
/// NEON must be available.
#[target_feature(enable = "neon")]
pub(super) unsafe fn accumulate_boolean(bytes: &[u8], counts: &mut [u64; 256]) -> bool {
    let mut ones = 0u64;
    for chunk in bytes.chunks(16 * 1024) {
        let mut sum = vdupq_n_u16(0);
        let (blocks, tail) = chunk.as_chunks::<64>();
        for block in blocks {
            // SAFETY: Each block contains four complete 16-byte vectors.
            let [a, b, c, d] = unsafe {
                let p = block.as_ptr();
                [
                    vld1q_u8(p),
                    vld1q_u8(p.add(16)),
                    vld1q_u8(p.add(32)),
                    vld1q_u8(p.add(48)),
                ]
            };
            if vmaxvq_u8(vorrq_u8(vorrq_u8(a, b), vorrq_u8(c, d))) > 1 {
                return false;
            }
            // Each byte sum is at most four; each widened lane is at most 2048
            // over a 16 KiB chunk, so neither accumulation can overflow.
            sum = vpadalq_u8(sum, vaddq_u8(vaddq_u8(a, b), vaddq_u8(c, d)));
        }
        ones += u64::from(vaddlvq_u16(sum));
        for &b in tail {
            if b > 1 {
                return false;
            }
            ones += u64::from(b);
        }
    }
    counts[0] = counts[0].saturating_add(bytes.len() as u64 - ones);
    counts[1] = counts[1].saturating_add(ones);
    true
}
