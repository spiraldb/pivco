// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! NEON masked-bitmap expansion and compression.

use core::arch::aarch64::vaddq_u8;
use core::arch::aarch64::vandq_u8;
use core::arch::aarch64::vbslq_u8;
use core::arch::aarch64::vcntq_u8;
use core::arch::aarch64::vcombine_u8;
use core::arch::aarch64::vcreate_u8;
use core::arch::aarch64::vdup_n_u8;
use core::arch::aarch64::vdupq_n_u8;
use core::arch::aarch64::vld1_u8;
use core::arch::aarch64::vld1q_u8;
use core::arch::aarch64::vqtbl1q_u8;
use core::arch::aarch64::vqtbx1q_u8;
use core::arch::aarch64::vst1_u8;
use core::arch::aarch64::vst1q_u8;
use core::arch::aarch64::vsubq_u8;
use core::arch::aarch64::vtbl1_u8;
use core::arch::aarch64::vtstq_u8;
use core::mem::MaybeUninit;

use crate::simd::EXPAND_WORD;
use crate::simd::tables::COMPRESS_RIGHT_TAB;
use crate::simd::tables::byte_counts;

/// Expands 64 bytes per mask word, 16 at a time with one table lookup. Unselected bytes take
/// `fill`, or with `REPEAT` the literal before them, which needs `used > 0`.
#[target_feature(enable = "neon")]
pub(in crate::simd) fn expand_words_neon<const REPEAT: bool>(
    mask: &[[u8; 8]],
    lits: &[u8],
    used: usize,
    fill: u8,
    out: &mut [[MaybeUninit<u8>; EXPAND_WORD]],
) -> (usize, usize) {
    assert!(
        !REPEAT || used > 0,
        "a repeat needs a literal before its position"
    );
    let fill = vdupq_n_u8(fill);
    let pair = |a: u8, b: u8| vcombine_u8(vdup_n_u8(a), vdup_n_u8(b));
    // Byte `i` of a group copies its mask byte. Bits `0..=i` count towards its rank.
    let own_group = [pair(0, 1), pair(2, 3), pair(4, 5), pair(6, 7)];
    let each = |bytes: [u8; 8]| {
        let group = vcreate_u8(u64::from_le_bytes(bytes));
        vcombine_u8(group, group)
    };
    let up_to = each([1, 3, 7, 15, 31, 63, 127, 255]);
    let own_bit = each([1, 2, 4, 8, 16, 32, 64, 128]);
    // The second group of a lane also counts the whole first group.
    let first_group = [pair(0xFF, 0), pair(0xFF, 2), pair(0xFF, 4), pair(0xFF, 6)];
    let mut pos = used;
    let mut words = 0usize;
    for (groups, dst) in mask.iter().zip(out) {
        if pos + EXPAND_WORD > lits.len() {
            break;
        }
        let word = u64::from_le_bytes(*groups);
        let (counts, before) = byte_counts(word);
        let group_counts = vcombine_u8(vcreate_u8(counts), vdup_n_u8(0));
        let word = vcombine_u8(vcreate_u8(word), vdup_n_u8(0));
        for (lane, dst) in dst.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let bits = vqtbl1q_u8(word, own_group[lane]);
            let rank = vaddq_u8(
                vcntq_u8(vandq_u8(bits, up_to)),
                vqtbl1q_u8(group_counts, first_group[lane]),
            );
            let start = pos + usize::from(before[2 * lane]);
            // SAFETY: at most 8 literals per group come before group `2 * lane <= 6`, so 16 bytes
            // from `start` are below `pos + 64`. With `REPEAT`, `pos > 0`. `dst` holds 16 bytes.
            unsafe {
                let next = vld1q_u8(lits.as_ptr().add(start));
                let bytes = if REPEAT {
                    // Ranks count from the literal before the lane. The last one is 16, out of
                    // range, when the lane is all literals: byte 15 of `next`.
                    vqtbx1q_u8(next, vld1q_u8(lits.as_ptr().add(start - 1)), rank)
                } else {
                    let index = vsubq_u8(rank, vdupq_n_u8(1));
                    vbslq_u8(vtstq_u8(bits, own_bit), vqtbl1q_u8(next, index), fill)
                };
                vst1q_u8(dst.as_mut_ptr().cast(), bytes);
            }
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
#[target_feature(enable = "neon")]
pub(in crate::simd) unsafe fn compress_masked_neon(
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
            let bytes = vld1_u8(group.as_ptr());
            let row = vld1_u8(COMPRESS_RIGHT_TAB.0[usize::from(m)].as_ptr());
            vst1_u8(out.as_mut_ptr().add(written), vtbl1_u8(bytes, row));
        }
        written += m.count_ones() as usize;
    }
    (8 * groups.len(), written)
}
