// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

/// Counts verified constant suffixes before invoking the positional histogram.
///
/// # Safety
/// The declared CPU features must be available, and every count must have room
/// for `bytes.len()` additions without overflow.
#[inline(never)]
#[target_feature(
    enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,gfni,avx512bitalg,popcnt"
)]
pub(super) unsafe fn histogram_tail_avx512(bytes: &[u8], counts: &mut [u64; 256]) {
    use super::x86_512::histogram_stack_avx512;
    use core::arch::x86_64::{_mm512_cmpeq_epi8_mask, _mm512_loadu_si512, _mm512_set1_epi8};

    let Some(&last) = bytes.last() else {
        return;
    };
    let repeated = _mm512_set1_epi8(last as i8);
    let mut end = bytes.len();
    while end >= 64 {
        // SAFETY: `end - 64..end` is a complete initialized source vector.
        let block = unsafe { _mm512_loadu_si512(bytes.as_ptr().add(end - 64).cast()) };
        if _mm512_cmpeq_epi8_mask(block, repeated) != u64::MAX {
            break;
        }
        end -= 64;
    }
    if end == bytes.len() {
        // SAFETY: The original histogram has the same bounds and CPU requirements.
        unsafe { histogram_stack_avx512(bytes, counts) };
        return;
    }
    // The caller guarantees that no bin can overflow after adding bytes.len().
    counts[usize::from(last)] += (bytes.len() - end) as u64;
    let bytes = &bytes[..end];
    if bytes.len() < 1024 {
        for &b in bytes {
            counts[usize::from(b)] += 1;
        }
        return;
    }
    // SAFETY: The original histogram accepts every remaining prefix.
    unsafe { histogram_stack_avx512(bytes, counts) };
}
