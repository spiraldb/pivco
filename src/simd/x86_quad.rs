// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! `RawQuad` classification in 32-byte groups, with counts recovered from active stream
//! cursors and one or two bitplane totals. All source/plane bounds and 64-byte output
//! slack are checked by the parent safe wrapper.

use super::{COMPRESS_RIGHT_TAB, POPCNT8, part_quad_avx2};
use core::arch::x86_64::{
    _mm_blendv_epi8, _mm_cmpeq_epi8, _mm_loadl_epi64, _mm_loadu_si128, _mm_min_epu8,
    _mm_movemask_epi8, _mm_set1_epi8, _mm_shuffle_epi8, _mm_srli_si128, _mm_storel_epi64,
    _mm256_blendv_epi8, _mm256_castsi256_si128, _mm256_cmpeq_epi8, _mm256_extracti128_si256,
    _mm256_loadu_si256, _mm256_min_epu8, _mm256_movemask_epi8, _mm256_set1_epi8,
};

#[target_feature(enable = "avx2,popcnt")]
unsafe fn part_quad_mask<const MASK: u8>(
    ranks: &[u8],
    pivot_left: u8,
    pivot_parent: u8,
    pivot_right: u8,
    plane0: &mut [u8],
    plane1: &mut [u8],
    outputs: [*mut u8; 4],
) -> [usize; 4] {
    let len = ranks.len();
    let mut counts = [0usize; 4];
    let mut first = 0usize;
    let mut second = 0usize;
    let mut idx = 0usize;
    let vl = _mm256_set1_epi8(pivot_left as i8);
    let vp = _mm256_set1_epi8(pivot_parent as i8);
    let vr = _mm256_set1_epi8(pivot_right as i8);
    while idx + 32 <= len {
        unsafe {
            let values = _mm256_loadu_si256(ranks.as_ptr().add(idx).cast());
            let c0 = _mm256_cmpeq_epi8(_mm256_min_epu8(values, vp), vp);
            let pv1 = _mm256_blendv_epi8(vl, vr, c0);
            let c1 = _mm256_cmpeq_epi8(_mm256_min_epu8(values, pv1), pv1);
            let m0 = _mm256_movemask_epi8(c0) as u32;
            let m1 = _mm256_movemask_epi8(c1) as u32;
            plane0
                .as_mut_ptr()
                .add(idx / 8)
                .cast::<u32>()
                .write_unaligned(m0.to_le());
            plane1
                .as_mut_ptr()
                .add(idx / 8)
                .cast::<u32>()
                .write_unaligned(m1.to_le());
            first += m0.count_ones() as usize;
            if MASK.is_power_of_two() {
                second += m1.count_ones() as usize;
            }
            for quad in 0..4 {
                if MASK & (1 << quad) == 0 {
                    continue;
                }
                let select0 = if quad & 2 == 0 { !m0 } else { m0 };
                let select1 = if quad & 1 == 0 { !m1 } else { m1 };
                let selected = select0 & select1;

                let lo = _mm256_castsi256_si128(values);
                let hi = _mm256_extracti128_si256::<1>(values);
                for group in 0..4 {
                    let values = if group < 2 { lo } else { hi };
                    let values = if group & 1 == 0 {
                        values
                    } else {
                        _mm_srli_si128::<8>(values)
                    };
                    let mask = ((selected >> (8 * group)) & 255) as usize;
                    let indices = _mm_loadl_epi64(COMPRESS_RIGHT_TAB.0[mask].as_ptr().cast());
                    _mm_storel_epi64(
                        outputs[quad].add(counts[quad]).cast(),
                        _mm_shuffle_epi8(values, indices),
                    );
                    counts[quad] += usize::from(POPCNT8[mask]);
                }
            }
        }
        idx += 32;
    }
    if idx + 16 <= len {
        unsafe {
            let values = _mm_loadu_si128(ranks.as_ptr().add(idx).cast());
            let vp = _mm_set1_epi8(pivot_parent as i8);
            let c0 = _mm_cmpeq_epi8(_mm_min_epu8(values, vp), vp);
            let pivot = _mm_blendv_epi8(
                _mm_set1_epi8(pivot_left as i8),
                _mm_set1_epi8(pivot_right as i8),
                c0,
            );
            let c1 = _mm_cmpeq_epi8(_mm_min_epu8(values, pivot), pivot);
            let m0 = _mm_movemask_epi8(c0) as u16;
            let m1 = _mm_movemask_epi8(c1) as u16;
            plane0
                .as_mut_ptr()
                .add(idx / 8)
                .cast::<u16>()
                .write_unaligned(m0.to_le());
            plane1
                .as_mut_ptr()
                .add(idx / 8)
                .cast::<u16>()
                .write_unaligned(m1.to_le());
            first += m0.count_ones() as usize;
            if MASK.is_power_of_two() {
                second += m1.count_ones() as usize;
            }
            for quad in 0..4 {
                if MASK & (1 << quad) != 0 {
                    let select0 = if quad & 2 == 0 { !m0 } else { m0 };
                    let select1 = if quad & 1 == 0 { !m1 } else { m1 };
                    let selected = select0 & select1;
                    for group in 0..2 {
                        let values = if group == 0 {
                            values
                        } else {
                            _mm_srli_si128::<8>(values)
                        };
                        let mask = ((selected >> (8 * group)) & 255) as usize;
                        let indices = _mm_loadl_epi64(COMPRESS_RIGHT_TAB.0[mask].as_ptr().cast());
                        _mm_storel_epi64(
                            outputs[quad].add(counts[quad]).cast(),
                            _mm_shuffle_epi8(values, indices),
                        );
                        counts[quad] += usize::from(POPCNT8[mask]);
                    }
                }
            }
        }
        idx += 16;
    }
    // Active cursors give one or two independent quadrant totals. Single-stream
    // shapes also need both plane totals; two-stream shapes need only the first plane.
    let both = if MASK == 1 {
        first + second - (idx - counts[0])
    } else if MASK == 2 {
        second - counts[1]
    } else if MASK == 4 {
        first - counts[2]
    } else if MASK == 8 || MASK == 9 || MASK == 10 {
        counts[3]
    } else {
        first - counts[2]
    };
    let exact = if MASK == 5 {
        [counts[0], idx - first - counts[0], counts[2], both]
    } else if MASK == 6 {
        [
            idx - counts[1] - counts[2] - both,
            counts[1],
            counts[2],
            both,
        ]
    } else if MASK == 9 {
        [counts[0], idx - first - counts[0], first - both, both]
    } else if MASK == 10 {
        [
            idx - counts[1] - (first - both) - both,
            counts[1],
            first - both,
            both,
        ]
    } else {
        [
            idx - first - (second - both),
            second - both,
            first - both,
            both,
        ]
    };
    for quad in 0..4 {
        if MASK & (1 << quad) != 0 {
            debug_assert_eq!(counts[quad], exact[quad]);
        }
    }
    counts = exact;
    if idx < len {
        plane0[idx / 8..len.div_ceil(8)].fill(0);
        plane1[idx / 8..len.div_ceil(8)].fill(0);
        while idx < len {
            let value = ranks[idx];
            let select0 = usize::from(value >= pivot_parent);
            let select1 = usize::from(
                value
                    >= if select0 == 0 {
                        pivot_left
                    } else {
                        pivot_right
                    },
            );
            plane0[idx / 8] |= (select0 as u8) << (idx & 7);
            plane1[idx / 8] |= (select1 as u8) << (idx & 7);
            let quad = 2 * select0 + select1;
            let cursor = counts[quad];
            counts[quad] += 1;
            if MASK & (1 << quad) != 0 {
                unsafe {
                    outputs[quad].add(cursor).write(value);
                }
            }
            idx += 1;
        }
    }
    counts
}

#[target_feature(enable = "avx2,popcnt")]
/// # Safety
/// The parent wrapper checks CPU features, exact source and plane bounds, and
/// distinct writable outputs with the existing 64-byte trailing slack.
#[expect(clippy::too_many_arguments)]
pub(crate) unsafe fn part_quad_grouped_avx2(
    ranks: &[u8],
    pivot_left: u8,
    pivot_parent: u8,
    pivot_right: u8,
    plane0: &mut [u8],
    plane1: &mut [u8],
    mask: u8,
    outputs: [*mut u8; 4],
) -> [usize; 4] {
    macro_rules! invoke {
        ($selected:literal) => {
            unsafe {
                part_quad_mask::<$selected>(
                    ranks,
                    pivot_left,
                    pivot_parent,
                    pivot_right,
                    plane0,
                    plane1,
                    outputs,
                )
            }
        };
    }
    match mask {
        1 => invoke!(1),
        2 => invoke!(2),
        4 => invoke!(4),
        8 => invoke!(8),
        5 => invoke!(5),
        6 => invoke!(6),
        9 => invoke!(9),
        10 => invoke!(10),
        _ => unsafe {
            part_quad_avx2(
                ranks,
                pivot_left,
                pivot_parent,
                pivot_right,
                plane0,
                plane1,
                mask,
                outputs,
            )
        },
    }
}
