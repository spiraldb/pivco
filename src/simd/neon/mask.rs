// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! NEON masked-bitmap expansion and compression.

use core::arch::aarch64::vcombine_u8;
use core::arch::aarch64::vdup_n_u8;
use core::arch::aarch64::vld1_u8;
use core::arch::aarch64::vld1q_u8;
use core::arch::aarch64::vqtbx1_u8;
use core::arch::aarch64::vst1_u8;
use core::arch::aarch64::vst1q_u8;
use core::arch::aarch64::vtbl1_u8;
use core::mem::MaybeUninit;

use crate::simd::EXPAND_OVERREAD;
use crate::simd::tables::COMPRESS_RIGHT_TAB;
use crate::simd::tables::EXPAND_FILL_TAB;
use crate::simd::tables::EXPAND_REPEAT_TAB;

/// Expands two 8-byte groups per step with a `TBX` each. Unselected bytes take `fill`, or with
/// `REPEAT` the literal before them, which needs `used > 0`.
#[target_feature(enable = "neon")]
pub(in crate::simd) fn expand_pairs_neon<const REPEAT: bool>(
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
    let fill = vdup_n_u8(fill);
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
            // Indices of unselected bytes are out of range, which leaves `fill` in place.
            let group = |at: usize, m: u8| {
                vqtbx1_u8(
                    fill,
                    vld1q_u8(lits.as_ptr().add(at - back)),
                    vld1_u8(table[usize::from(m)].as_ptr()),
                )
            };
            vst1q_u8(
                dst.as_mut_ptr().cast(),
                vcombine_u8(group(pos, m0), group(next, m1)),
            );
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
