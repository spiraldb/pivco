// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use core::arch::x86_64::{
    _mm_load_si128, _mm_or_si128, _mm_shuffle_epi8, _mm_storeu_si128, _mm256_castsi256_si128,
    _mm256_cmpeq_epi8, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_movemask_epi8,
    _mm256_set1_epi8,
};

use super::super::P16REV_TABA;
use super::super::P16REV_TABB0;

/// Partitions original bytes by equality with a leaf; emits only the other child.
/// `LEFT` says the non-leaf child is on the left, so the bitmap's set bits select the leaf.
///
/// # Safety
/// AVX2 and POPCNT must be available. `bm` holds `src.len().div_ceil(8)` bytes and `out`
/// holds `src.len() + 64` writable bytes. Rust's slice borrows keep all three ranges disjoint.
#[target_feature(enable = "avx2,popcnt")]
pub(crate) unsafe fn partition_leaf_child_avx2<const LEFT: bool>(
    src: &[u8],
    leaf: u8,
    bm: &mut [u8],
    out: &mut [u8],
) -> usize {
    let vleaf = _mm256_set1_epi8(leaf as i8);
    let (mut offset, mut child_count) = (0usize, 0usize);
    while offset + 64 <= src.len() {
        // SAFETY: two complete input vectors and eight bitmap bytes fit. The four
        // 16-byte prefix stores are bounded by consumed input plus the existing 64-byte slack.
        unsafe {
            let values0 = _mm256_loadu_si256(src.as_ptr().add(offset).cast());
            let values1 = _mm256_loadu_si256(src.as_ptr().add(offset + 32).cast());
            let same0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(values0, vleaf)) as u32;
            let same1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(values1, vleaf)) as u32;
            let same = u64::from(same0) | (u64::from(same1) << 32);
            let child64 = !same;
            let right_mask = if LEFT { same } else { child64 };
            bm.as_mut_ptr()
                .add(offset / 8)
                .cast::<u64>()
                .write_unaligned(right_mask.to_le());
            for (values, child_mask) in [(values0, !same0), (values1, !same1)] {
                if child_mask != 0 {
                    for half in 0..2 {
                        let half_values = if half == 0 {
                            _mm256_castsi256_si128(values)
                        } else {
                            _mm256_extracti128_si256::<1>(values)
                        };
                        let selected16 = (child_mask >> (16 * half)) as u16;
                        let leaf16 = !selected16;
                        let low_mask = usize::from(leaf16 & 255);
                        let high_mask = usize::from(leaf16 >> 8);
                        let indices = _mm_or_si128(
                            _mm_load_si128(P16REV_TABA.0[low_mask].as_ptr().cast()),
                            core::arch::x86_64::_mm_loadu_si128(
                                P16REV_TABB0.0[high_mask]
                                    .as_ptr()
                                    .add(low_mask.count_ones() as usize)
                                    .cast(),
                            ),
                        );
                        // Zero bits now select the desired child, already in forward order.
                        let packed = _mm_shuffle_epi8(half_values, indices);
                        _mm_storeu_si128(out.as_mut_ptr().add(child_count).cast(), packed);
                        child_count += selected16.count_ones() as usize;
                    }
                }
            }
        }
        offset += 64;
    }
    while offset + 32 <= src.len() {
        // SAFETY: The complete input vector and four bitmap bytes are in bounds. Every
        // selected prefix has at most the number of input bytes consumed; full 16-byte stores
        // remain within out's 64-byte slack. All table indices are eight-bit masks, and the
        // second table's eight-byte offset leaves room for its complete 16-byte load.
        unsafe {
            let values = _mm256_loadu_si256(src.as_ptr().add(offset).cast());
            let same_leaf = _mm256_movemask_epi8(_mm256_cmpeq_epi8(values, vleaf)) as u32;
            let right_mask = if LEFT { same_leaf } else { !same_leaf };
            bm.as_mut_ptr()
                .add(offset / 8)
                .cast::<u32>()
                .write_unaligned(right_mask.to_le());
            let child_mask = if LEFT { !right_mask } else { right_mask };
            if child_mask != 0 {
                for half in 0..2 {
                    let half_values = if half == 0 {
                        _mm256_castsi256_si128(values)
                    } else {
                        _mm256_extracti128_si256::<1>(values)
                    };
                    let selected16 = (child_mask >> (16 * half)) as u16;
                    let leaf16 = !selected16;
                    let low_mask = usize::from(leaf16 & 255);
                    let high_mask = usize::from(leaf16 >> 8);
                    let indices = _mm_or_si128(
                        _mm_load_si128(P16REV_TABA.0[low_mask].as_ptr().cast()),
                        core::arch::x86_64::_mm_loadu_si128(
                            P16REV_TABB0.0[high_mask]
                                .as_ptr()
                                .add(low_mask.count_ones() as usize)
                                .cast(),
                        ),
                    );
                    // Zero bits now select the desired child, already in forward order.
                    let packed = _mm_shuffle_epi8(half_values, indices);
                    _mm_storeu_si128(out.as_mut_ptr().add(child_count).cast(), packed);
                    child_count += selected16.count_ones() as usize;
                }
            }
        }
        offset += 32;
    }
    if offset < src.len() {
        bm[offset / 8..src.len().div_ceil(8)].fill(0);
    }
    while offset < src.len() {
        let rank = src[offset];
        let r = if LEFT { rank == leaf } else { rank != leaf };
        bm[offset / 8] |= u8::from(r) << (offset & 7);
        if r != LEFT {
            out[child_count] = rank;
            child_count += 1;
        }
        offset += 1;
    }
    // Every non-leaf byte contributed to the compacted prefix. Set bits select the
    // leaf when LEFT is true, so the final child length also gives the parent count.
    if LEFT {
        src.len() - child_count
    } else {
        child_count
    }
}
