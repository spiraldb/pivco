// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Native `RawQuad` compaction with minimal marginal counts and select0 bounded masked tail.
//! Caller verifies AVX-512 byte compress, POPCNT, plane bounds and 64-byte output slack.

use super::part_quad_avx512;
use core::arch::x86_64::{
    _bzhi_u64, _mm_cvtsi64_si128, _mm_mask_storeu_epi8, _mm512_cmpge_epu8_mask, _mm512_loadu_si512,
    _mm512_mask_blend_epi8, _mm512_maskz_compress_epi8, _mm512_maskz_loadu_epi8, _mm512_set1_epi8,
    _mm512_storeu_si512,
};

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi2,popcnt")]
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
    let vl = _mm512_set1_epi8(pivot_left as i8);
    let vp = _mm512_set1_epi8(pivot_parent as i8);
    let vr = _mm512_set1_epi8(pivot_right as i8);
    let mut idx = 0;
    let mut counts = [0usize; 4];
    let mut first = 0;
    let mut second = 0;
    while idx + 64 <= len {
        unsafe {
            let values = _mm512_loadu_si512(ranks.as_ptr().add(idx).cast());
            let m0 = _mm512_cmpge_epu8_mask(values, vp);
            let m1 = _mm512_cmpge_epu8_mask(values, _mm512_mask_blend_epi8(m0, vl, vr));
            plane0
                .as_mut_ptr()
                .add(idx / 8)
                .cast::<u64>()
                .write_unaligned(m0.to_le());
            plane1
                .as_mut_ptr()
                .add(idx / 8)
                .cast::<u64>()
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
                    _mm512_storeu_si512(
                        outputs[quad].add(counts[quad]).cast(),
                        _mm512_maskz_compress_epi8(selected, values),
                    );
                    counts[quad] += selected.count_ones() as usize;
                }
            }
        }
        idx += 64;
    }
    if idx < len {
        let rem = len - idx;
        let live = _bzhi_u64(!0, rem as u32);
        let bytes = rem.div_ceil(8);
        let mask = (1u16 << bytes) - 1;
        unsafe {
            let values = _mm512_maskz_loadu_epi8(live, ranks.as_ptr().add(idx).cast());
            let m0 = _mm512_cmpge_epu8_mask(values, vp) & live;
            let m1 = _mm512_cmpge_epu8_mask(values, _mm512_mask_blend_epi8(m0, vl, vr)) & live;
            _mm_mask_storeu_epi8(
                plane0.as_mut_ptr().add(idx / 8).cast(),
                mask,
                _mm_cvtsi64_si128(m0 as i64),
            );
            _mm_mask_storeu_epi8(
                plane1.as_mut_ptr().add(idx / 8).cast(),
                mask,
                _mm_cvtsi64_si128(m1 as i64),
            );
            first += m0.count_ones() as usize;
            if MASK.is_power_of_two() {
                second += m1.count_ones() as usize;
            }
            for quad in 0..4 {
                if MASK & (1 << quad) != 0 {
                    let select0 = if quad & 2 == 0 { !m0 } else { m0 };
                    let select1 = if quad & 1 == 0 { !m1 } else { m1 };
                    let selected = select0 & select1 & live;
                    _mm512_storeu_si512(
                        outputs[quad].add(counts[quad]).cast(),
                        _mm512_maskz_compress_epi8(selected, values),
                    );
                    counts[quad] += selected.count_ones() as usize;
                }
            }
        }
        idx = len;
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

    counts
}
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi2,popcnt")]
/// # Safety
/// The parent wrapper checks CPU features, exact source and plane bounds, and
/// distinct writable outputs with the existing 64-byte trailing slack.
#[expect(clippy::too_many_arguments)]
pub(crate) unsafe fn part_quad_grouped_avx512(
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
            part_quad_avx512(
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
