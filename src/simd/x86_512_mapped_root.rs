// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use core::arch::x86_64::_bzhi_u64;
use core::arch::x86_64::_mm_cvtsi64_si128;
use core::arch::x86_64::_mm_mask_storeu_epi8;
use core::arch::x86_64::_mm512_cmpge_epu8_mask;
use core::arch::x86_64::_mm512_loadu_si512;
use core::arch::x86_64::_mm512_mask_blend_epi8;
use core::arch::x86_64::_mm512_mask_compress_epi8;
use core::arch::x86_64::_mm512_maskz_loadu_epi8;
use core::arch::x86_64::_mm512_movepi8_mask;
use core::arch::x86_64::_mm512_permutex2var_epi8;
use core::arch::x86_64::_mm512_permutexvar_epi8;
use core::arch::x86_64::_mm512_set1_epi8;
use core::arch::x86_64::_mm512_storeu_si512;

/// Maps trusted original bytes and partitions both rank streams in one pass.
/// B is the number of 64-byte lookup rows (1/2/4); leaf sides skip rank writes.
///
/// # Safety
/// The caller checks AVX-512 F/BW/VL/VBMI/VBMI2, BMI2 and POPCNT. Inputs are
/// below B*64; B is 1/2/4. Both distinct outputs hold src.len()+64
/// writable bytes and the bitmap holds ceil(src.len()/8) writable bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2,popcnt")]
pub(crate) unsafe fn mapped_partition<const B: usize, const LEFT: bool, const RIGHT: bool>(
    src: &[u8],
    lut: &[u8; 256],
    pivot: u8,
    bm: &mut [u8],
    left: &mut [u8],
    right: &mut [u8],
) -> usize {
    debug_assert!(B == 1 || B == 2 || B == 4);
    debug_assert!(bm.len() >= src.len().div_ceil(8));
    debug_assert!(left.len() >= src.len() + 64 && right.len() >= src.len() + 64);
    let (t0, t1, t2, t3) = unsafe {
        (
            _mm512_loadu_si512(lut.as_ptr().cast()),
            _mm512_loadu_si512(lut.as_ptr().add(64).cast()),
            _mm512_loadu_si512(lut.as_ptr().add(128).cast()),
            _mm512_loadu_si512(lut.as_ptr().add(192).cast()),
        )
    };
    let vp = _mm512_set1_epi8(pivot as i8);
    let (mut i, mut lc, mut rc) = (0usize, 0usize, 0usize);
    macro_rules! mapped {
        ($v:expr) => {{
            let v = $v;
            if B == 1 {
                _mm512_permutexvar_epi8(v, t0)
            } else if B == 2 {
                _mm512_permutex2var_epi8(t0, v, t1)
            } else {
                _mm512_mask_blend_epi8(
                    _mm512_movepi8_mask(v),
                    _mm512_permutex2var_epi8(t0, v, t1),
                    _mm512_permutex2var_epi8(t2, v, t3),
                )
            }
        }};
    }
    macro_rules! emit {
        ($v:ident,$offset:expr) => {{
            let mask = _mm512_cmpge_epu8_mask($v, vp);
            unsafe {
                bm.as_mut_ptr()
                    .add(i / 8 + $offset / 8)
                    .cast::<u64>()
                    .write_unaligned(mask.to_le());
                if LEFT {
                    _mm512_storeu_si512(
                        left.as_mut_ptr().add(lc).cast(),
                        _mm512_mask_compress_epi8($v, !mask, $v),
                    );
                }
                if RIGHT {
                    _mm512_storeu_si512(
                        right.as_mut_ptr().add(rc).cast(),
                        _mm512_mask_compress_epi8($v, mask, $v),
                    );
                }
            }
            let count = mask.count_ones() as usize;
            lc += 64 - count;
            rc += count;
        }};
    }
    while i + 128 <= src.len() {
        // Both loads stay in this complete batch. Source and outputs are disjoint.
        let v0 = mapped!(unsafe { _mm512_loadu_si512(src.as_ptr().add(i).cast()) });
        let v1 = mapped!(unsafe { _mm512_loadu_si512(src.as_ptr().add(i + 64).cast()) });
        emit!(v0, 0);
        emit!(v1, 64);
        i += 128;
    }
    while i + 64 <= src.len() {
        let v = mapped!(unsafe { _mm512_loadu_si512(src.as_ptr().add(i).cast()) });
        emit!(v, 0);
        i += 64;
    }
    if i < src.len() {
        let rem = src.len() - i;
        let live = _bzhi_u64(!0, rem as u32);
        let v = mapped!(unsafe { _mm512_maskz_loadu_epi8(live, src.as_ptr().add(i).cast()) });
        let mask = _mm512_cmpge_epu8_mask(v, vp) & live;
        unsafe {
            _mm_mask_storeu_epi8(
                bm.as_mut_ptr().add(i / 8).cast(),
                (1u16 << rem.div_ceil(8)) - 1,
                _mm_cvtsi64_si128(mask as i64),
            );
            if LEFT {
                _mm512_storeu_si512(
                    left.as_mut_ptr().add(lc).cast(),
                    _mm512_mask_compress_epi8(v, !mask & live, v),
                );
            }
            if RIGHT {
                _mm512_storeu_si512(
                    right.as_mut_ptr().add(rc).cast(),
                    _mm512_mask_compress_epi8(v, mask, v),
                );
            }
        }
        let count = mask.count_ones() as usize;
        rc += count;
        lc += rem - count;
    }
    debug_assert_eq!(lc + rc, src.len());
    rc
}
