// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

use core::arch::x86_64::__m128i;
use core::arch::x86_64::__m256i;
use core::arch::x86_64::_mm_add_epi64;
use core::arch::x86_64::_mm_cmpeq_epi8;
use core::arch::x86_64::_mm_cvtsi128_si64;
use core::arch::x86_64::_mm_load_si128;
use core::arch::x86_64::_mm_loadl_epi64;
use core::arch::x86_64::_mm_loadu_si128;
use core::arch::x86_64::_mm_min_epu8;
use core::arch::x86_64::_mm_movemask_epi8;
use core::arch::x86_64::_mm_or_si128;
use core::arch::x86_64::_mm_set1_epi8;
use core::arch::x86_64::_mm_setr_epi8;
use core::arch::x86_64::_mm_shuffle_epi8;
use core::arch::x86_64::_mm_srli_si128;
use core::arch::x86_64::_mm_storel_epi64;
use core::arch::x86_64::_mm_storeu_si128;
use core::arch::x86_64::_mm256_add_epi8;
use core::arch::x86_64::_mm256_add_epi64;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_andnot_si256;
use core::arch::x86_64::_mm256_blendv_epi8;
use core::arch::x86_64::_mm256_broadcastsi128_si256;
use core::arch::x86_64::_mm256_castsi256_si128;
use core::arch::x86_64::_mm256_cmpeq_epi8;
use core::arch::x86_64::_mm256_extracti128_si256;
use core::arch::x86_64::_mm256_loadu_si256;
use core::arch::x86_64::_mm256_min_epu8;
use core::arch::x86_64::_mm256_movemask_epi8;
use core::arch::x86_64::_mm256_or_si256;
use core::arch::x86_64::_mm256_sad_epu8;
use core::arch::x86_64::_mm256_set1_epi8;
use core::arch::x86_64::_mm256_setr_epi8;
use core::arch::x86_64::_mm256_setzero_si256;
use core::arch::x86_64::_mm256_shuffle_epi8;
use core::arch::x86_64::_mm256_srli_epi16;
use core::arch::x86_64::_mm256_storeu_si256;
use core::arch::x86_64::_mm256_testz_si256;
use core::arch::x86_64::_popcnt64;
use core::mem::MaybeUninit;

use super::super::COMPRESS_LEFT_TAB;
use super::super::COMPRESS_RIGHT_TAB;
use super::super::P16REV_TABA;
use super::super::P16REV_TABB0;
use super::super::POPCNT8;
use super::lut_avx2;
use super::lut_rows_avx2;

/// 4-way unrolled hardware `POPCNT` for bitmaps below the AVX2 threshold (no `vzeroupper`).
#[target_feature(enable = "popcnt")]
pub(in crate::simd) unsafe fn popcount_bits_popcnt(bm: &[u8], k: usize) -> usize {
    let full_bytes = k >> 3;
    let partial_bits = k & 7;
    let bm_ptr = bm.as_ptr();
    let mut pos = 0usize;
    let mut a0 = 0usize;
    let mut a1 = 0usize;
    let mut a2 = 0usize;
    let mut a3 = 0usize;
    while pos + 32 <= full_bytes {
        // SAFETY: `pos + 32 <= full_bytes <= bm.len()`.
        unsafe {
            a0 += _popcnt64(bm_ptr.add(pos).cast::<i64>().read_unaligned()) as usize;
            a1 += _popcnt64(bm_ptr.add(pos + 8).cast::<i64>().read_unaligned()) as usize;
            a2 += _popcnt64(bm_ptr.add(pos + 16).cast::<i64>().read_unaligned()) as usize;
            a3 += _popcnt64(bm_ptr.add(pos + 24).cast::<i64>().read_unaligned()) as usize;
        }
        pos += 32;
    }
    let mut sum = a0 + a1 + a2 + a3;
    while pos + 8 <= full_bytes {
        // SAFETY: `pos + 8 <= full_bytes <= bm.len()`.
        let word = unsafe { bm_ptr.add(pos).cast::<i64>().read_unaligned() };
        sum += _popcnt64(word) as usize;
        pos += 8;
    }
    while pos < full_bytes {
        sum += usize::from(POPCNT8[usize::from(bm[pos])]);
        pos += 1;
    }
    if partial_bits > 0 {
        let mask = (1u8 << partial_bits) - 1;
        sum += usize::from(POPCNT8[usize::from(bm[full_bytes] & mask)]);
    }
    sum
}

/// 64B/iter AVX2 `VPSHUFB` + `VPSADBW` popcount with `POPCNT` tail.
#[target_feature(enable = "avx2,popcnt")]
pub(in crate::simd) unsafe fn popcount_bits_avx2(bm: &[u8], k: usize) -> usize {
    let full_bytes = k >> 3;
    let partial_bits = k & 7;
    let bm_ptr = bm.as_ptr();
    let lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let low_mask = _mm256_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
    let mut acc = zero;
    let mut pos = 0usize;

    while pos + 64 <= full_bytes {
        let batches = ((full_bytes - pos) >> 6).min(15);
        let mut local = zero;
        for _ in 0..batches {
            let v0 = unsafe { _mm256_loadu_si256(bm_ptr.add(pos).cast()) };
            let v1 = unsafe { _mm256_loadu_si256(bm_ptr.add(pos + 32).cast()) };
            let c0 = _mm256_add_epi8(
                _mm256_shuffle_epi8(lut, _mm256_and_si256(v0, low_mask)),
                _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16::<4>(v0), low_mask)),
            );
            let c1 = _mm256_add_epi8(
                _mm256_shuffle_epi8(lut, _mm256_and_si256(v1, low_mask)),
                _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16::<4>(v1), low_mask)),
            );
            local = _mm256_add_epi8(local, _mm256_add_epi8(c0, c1));
            pos += 64;
        }
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(local, zero));
    }

    let sum128 = _mm_add_epi64(
        _mm256_castsi256_si128(acc),
        _mm256_extracti128_si256::<1>(acc),
    );
    let mut sum = (_mm_cvtsi128_si64(sum128) as usize)
        + (_mm_cvtsi128_si64(_mm_srli_si128::<8>(sum128)) as usize);

    while pos + 8 <= full_bytes {
        let word = unsafe { bm_ptr.add(pos).cast::<u64>().read_unaligned() };
        sum += _popcnt64(word as i64) as usize;
        pos += 8;
    }
    while pos < full_bytes {
        sum += usize::from(POPCNT8[usize::from(bm[pos])]);
        pos += 1;
    }
    if partial_bits > 0 {
        let mask = (1u8 << partial_bits) - 1;
        sum += usize::from(POPCNT8[usize::from(bm[full_bytes] & mask)]);
    }
    sum
}

/// [`pack_64_bytes01_avx2`] over every chunk, xor-ed with `xor`, into the matching little-endian
/// word of `dst`.
#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn pack_bytes01_words_avx2(
    chunks: &[[u8; 64]],
    xor: u64,
    dst: &mut [[MaybeUninit<u8>; 8]],
) {
    for (d, c) in dst.iter_mut().zip(chunks) {
        // SAFETY: The caller verified AVX2, and `c` holds 64 bytes.
        let word = unsafe { pack_64_bytes01_avx2(c) } ^ xor;
        *d = word.to_le_bytes().map(MaybeUninit::new);
    }
}

#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn pack_64_bytes01_avx2(chunk64: &[u8]) -> u64 {
    let one = _mm256_set1_epi8(1);
    let ptr = chunk64.as_ptr();
    let v0 = unsafe { _mm256_loadu_si256(ptr.cast()) };
    let v1 = unsafe { _mm256_loadu_si256(ptr.add(32).cast()) };
    let m0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(v0, one), one)) as u32;
    let m1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(v1, one), one)) as u32;
    u64::from(m0) | (u64::from(m1) << 32)
}

/// Compares 32 ranks against `vpivot256`, writes 4 bitmap bytes to `bm_ptr`, and compresses
/// kept sides into `l_ptr`/`right_ptr` using the `p16rev` shuffle tables.
#[inline]
#[target_feature(enable = "avx2,popcnt")]
#[expect(clippy::too_many_arguments)]
unsafe fn partition_32b_p16rev_avx2<const KEEP_LEFT: bool, const KEEP_RIGHT: bool>(
    vec256: __m256i,
    vpivot256: __m256i,
    rev16: __m128i,
    bm_ptr: *mut u8,
    l_ptr: *mut u8,
    right_ptr: *mut u8,
    lc: &mut usize,
    rc: &mut usize,
) {
    let cmp = _mm256_cmpeq_epi8(_mm256_min_epu8(vec256, vpivot256), vpivot256);
    let m32 = _mm256_movemask_epi8(cmp) as u32;
    unsafe { bm_ptr.cast::<u32>().write_unaligned(m32.to_le()) };
    let pc_all = m32.count_ones() as usize;
    if !KEEP_LEFT && !KEEP_RIGHT {
        *rc += pc_all;
        *lc += 32 - pc_all;
        return;
    }
    let m0 = (m32 & 0xFF) as usize;
    let m1 = ((m32 >> 8) & 0xFF) as usize;
    let m2 = ((m32 >> 16) & 0xFF) as usize;
    let m3 = (m32 >> 24) as usize;
    let pc0 = m0.count_ones() as usize;
    let pc01 = (m32 & 0xFFFF).count_ones() as usize;
    let pc2 = m2.count_ones() as usize;

    let v0 = _mm256_castsi256_si128(vec256);
    let cidx0 = _mm_or_si128(
        unsafe { _mm_load_si128(P16REV_TABA.0[m0].as_ptr().cast()) },
        unsafe { _mm_loadu_si128(P16REV_TABB0.0[m1].as_ptr().add(pc0).cast()) },
    );
    let comb0 = _mm_shuffle_epi8(v0, cidx0);
    if KEEP_LEFT {
        unsafe { _mm_storeu_si128(l_ptr.add(*lc).cast(), comb0) };
    }
    if KEEP_RIGHT {
        unsafe {
            _mm_storeu_si128(right_ptr.add(*rc).cast(), _mm_shuffle_epi8(comb0, rev16));
        }
    }

    let v1 = _mm256_extracti128_si256::<1>(vec256);
    let cidx1 = _mm_or_si128(
        unsafe { _mm_load_si128(P16REV_TABA.0[m2].as_ptr().cast()) },
        unsafe { _mm_loadu_si128(P16REV_TABB0.0[m3].as_ptr().add(pc2).cast()) },
    );
    let comb1 = _mm_shuffle_epi8(v1, cidx1);
    if KEEP_LEFT {
        unsafe { _mm_storeu_si128(l_ptr.add(*lc + (16 - pc01)).cast(), comb1) };
    }
    if KEEP_RIGHT {
        unsafe {
            _mm_storeu_si128(
                right_ptr.add(*rc + pc01).cast(),
                _mm_shuffle_epi8(comb1, rev16),
            );
        }
    }

    *rc += pc_all;
    *lc += 32 - pc_all;
}

/// Maps trusted original symbols and partitions their ranks without a temporary map pass.
///
/// # Safety
/// AVX2 and POPCNT are available, ROWS is 1/2/4/8/16, and each input is below
/// ROWS*16. The bitmap holds ceil(n/8) bytes; each output has n+64 writable
/// bytes and is disjoint from the input and the other output.
#[target_feature(enable = "avx2,popcnt")]
pub(in crate::simd) unsafe fn partition_mapped_avx2<
    const ROWS: usize,
    const KEEP_LEFT: bool,
    const KEEP_RIGHT: bool,
>(
    symbols: &[u8],
    lut: &[u8; 256],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
) -> usize {
    debug_assert!(matches!(ROWS, 1 | 2 | 4 | 8 | 16));
    let rows = lut_rows_avx2::<ROWS>(lut);
    let len = symbols.len();
    let r_ptr = symbols.as_ptr();
    let (mut idx, mut lc, mut rc) = (0usize, 0usize, 0usize);
    let vpivot256 = _mm256_set1_epi8(pivot_rank as i8);
    let rev16 = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    let l_ptr = left_out.as_mut_ptr();
    let right_ptr = right_out.as_mut_ptr();
    while idx + 32 <= len {
        let input = unsafe { _mm256_loadu_si256(r_ptr.add(idx).cast()) };
        let vec256 = lut_avx2(&rows, input);
        unsafe {
            partition_32b_p16rev_avx2::<KEEP_LEFT, KEEP_RIGHT>(
                vec256,
                vpivot256,
                rev16,
                bm_out.as_mut_ptr().add(idx >> 3),
                l_ptr,
                right_ptr,
                &mut lc,
                &mut rc,
            );
        }
        idx += 32;
    }

    if idx < len {
        bm_out[idx >> 3..len.div_ceil(8)].fill(0);
        while idx < len {
            let rank = lut[usize::from(symbols[idx])];
            if rank >= pivot_rank {
                bm_out[idx >> 3] |= 1u8 << (idx & 7);
                if KEEP_RIGHT {
                    right_out[rc] = rank;
                }
                rc += 1;
            } else {
                if KEEP_LEFT {
                    left_out[lc] = rank;
                }
                lc += 1;
            }
            idx += 1;
        }
    }
    debug_assert_eq!(lc + rc, len);
    rc
}

#[target_feature(enable = "avx2,popcnt")]
pub(in crate::simd) unsafe fn partition_ranks_sides_avx2<
    const KEEP_LEFT: bool,
    const KEEP_RIGHT: bool,
>(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
) -> usize {
    let len = ranks.len();
    let vpivot = _mm_set1_epi8(pivot_rank as i8);
    let r_ptr = ranks.as_ptr();
    let mut lc = 0usize;
    let mut rc = 0usize;
    let mut idx = 0usize;

    let can_store16 =
        (!KEEP_LEFT || left_out.len() >= len + 16) && (!KEEP_RIGHT || right_out.len() >= len + 16);
    if can_store16 {
        let vpivot256 = _mm256_set1_epi8(pivot_rank as i8);
        let rev16 = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        let l_ptr = left_out.as_mut_ptr();
        let right_ptr = right_out.as_mut_ptr();
        while idx + 32 <= len {
            let vec256 = unsafe { _mm256_loadu_si256(r_ptr.add(idx).cast()) };
            unsafe {
                partition_32b_p16rev_avx2::<KEEP_LEFT, KEEP_RIGHT>(
                    vec256,
                    vpivot256,
                    rev16,
                    bm_out.as_mut_ptr().add(idx >> 3),
                    l_ptr,
                    right_ptr,
                    &mut lc,
                    &mut rc,
                );
            }
            idx += 32;
        }
    }

    while idx + 16 <= len {
        let vec = unsafe { _mm_loadu_si128(r_ptr.add(idx).cast()) };
        // Unsigned `vec >= vpivot` iff `min_epu8(vec, vpivot) == vpivot`.
        let cmp = _mm_cmpeq_epi8(_mm_min_epu8(vec, vpivot), vpivot);
        let m16 = _mm_movemask_epi8(cmp) as u32;
        let m0 = (m16 & 0xFF) as usize;
        let m1 = ((m16 >> 8) & 0xFF) as usize;
        bm_out[idx >> 3] = m0 as u8;
        bm_out[(idx >> 3) + 1] = m1 as u8;

        let pop0 = usize::from(POPCNT8[m0]);
        if KEEP_LEFT {
            let l_shuf0 = unsafe { _mm_loadl_epi64(COMPRESS_LEFT_TAB.0[m0].as_ptr().cast()) };
            unsafe {
                _mm_storel_epi64(
                    left_out.as_mut_ptr().add(lc).cast(),
                    _mm_shuffle_epi8(vec, l_shuf0),
                );
            }
            lc += 8 - pop0;
        }
        if KEEP_RIGHT {
            let r_shuf0 = unsafe { _mm_loadl_epi64(COMPRESS_RIGHT_TAB.0[m0].as_ptr().cast()) };
            unsafe {
                _mm_storel_epi64(
                    right_out.as_mut_ptr().add(rc).cast(),
                    _mm_shuffle_epi8(vec, r_shuf0),
                );
            }
        }
        rc += pop0;

        let pop1 = usize::from(POPCNT8[m1]);
        if KEEP_LEFT || KEEP_RIGHT {
            let vhi = _mm_srli_si128::<8>(vec);
            if KEEP_LEFT {
                let l_shuf1 = unsafe { _mm_loadl_epi64(COMPRESS_LEFT_TAB.0[m1].as_ptr().cast()) };
                unsafe {
                    _mm_storel_epi64(
                        left_out.as_mut_ptr().add(lc).cast(),
                        _mm_shuffle_epi8(vhi, l_shuf1),
                    );
                }
                lc += 8 - pop1;
            }
            if KEEP_RIGHT {
                let r_shuf1 = unsafe { _mm_loadl_epi64(COMPRESS_RIGHT_TAB.0[m1].as_ptr().cast()) };
                unsafe {
                    _mm_storel_epi64(
                        right_out.as_mut_ptr().add(rc).cast(),
                        _mm_shuffle_epi8(vhi, r_shuf1),
                    );
                }
            }
        }
        rc += pop1;

        idx += 16;
    }

    if idx < len {
        bm_out[idx >> 3..len.div_ceil(8)].fill(0);
        while idx < len {
            let rank = ranks[idx];
            if rank >= pivot_rank {
                bm_out[idx >> 3] |= 1u8 << (idx & 7);
                if KEEP_RIGHT {
                    right_out[rc] = rank;
                }
                rc += 1;
            } else if KEEP_LEFT {
                left_out[lc] = rank;
                lc += 1;
            }
            idx += 1;
        }
    }
    rc
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn map_bytes_lut_k_avx2<const K: usize, const CHECK_FF: bool>(
    src: &[u8],
    lut: &[u8; 256],
    dst: &mut [u8],
) -> bool {
    let len = src.len();
    debug_assert!(dst.len() >= len);
    let rows = lut_rows_avx2::<K>(lut);
    let zero = _mm256_setzero_si256();
    let ff = _mm256_set1_epi8(-1);
    let hi_mask = _mm256_set1_epi8((!((K * 16 - 1) as u8)) as i8);
    let mut hit = _mm256_setzero_si256();
    let mut idx = 0usize;
    while idx + 32 <= len {
        // SAFETY: `idx + 32 <= len` for both `src` and `dst`.
        unsafe {
            let v = _mm256_loadu_si256(src.as_ptr().add(idx).cast());
            let mut r = lut_avx2(&rows, v);
            if CHECK_FF {
                if K < 8 {
                    let in_range = _mm256_cmpeq_epi8(_mm256_and_si256(v, hi_mask), zero);
                    r = _mm256_blendv_epi8(ff, r, in_range);
                } else if K == 8 {
                    r = _mm256_blendv_epi8(r, ff, v);
                }
                hit = _mm256_or_si256(hit, _mm256_cmpeq_epi8(r, ff));
            }
            _mm256_storeu_si256(dst.as_mut_ptr().add(idx).cast(), r);
        }
        idx += 32;
    }
    let mut tail = 0u8;
    for (d, &s) in dst[idx..len].iter_mut().zip(&src[idx..]) {
        let v = lut[usize::from(s)];
        if CHECK_FF {
            tail |= u8::from(v == 0xFF);
        }
        *d = v;
    }
    CHECK_FF && (_mm256_movemask_epi8(hit) != 0 || tail != 0)
}

/// Maps 32 bytes per step through a 256-entry table. Returns `true` if any output byte is
/// `0xFF`.
///
/// # Safety
/// The CPU must support AVX2, and `dst` must hold `src.len()` bytes.
#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn map_bytes_lut_avx2<const CHECK_FF: bool>(
    src: &[u8],
    lut: &[u8; 256],
    dst: &mut [u8],
) -> bool {
    // SAFETY: Caller upholds AVX2 and `dst.len() >= src.len()`.
    unsafe { map_bytes_lut_k_avx2::<16, CHECK_FF>(src, lut, dst) }
}

/// Bounded AVX2 LUT map exploiting `max_sym < 16`, `< 32`, `< 64`, or `< 128`.
/// When `CHECK_FF` is `true`, bytes `> max_sym` map to `0xFF` and returns `true` iff any output
/// byte is `0xFF`.
///
/// # Safety
/// The CPU must support AVX2, `dst` must hold `src.len()` bytes, and when `CHECK_FF` is `true`,
/// `lut[usize::from(max_sym) + 1..]` must all be `0xFF`.
#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn map_bytes_lut_bounded_avx2<const CHECK_FF: bool>(
    src: &[u8],
    lut: &[u8; 256],
    max_sym: u8,
    dst: &mut [u8],
) -> bool {
    // SAFETY: Caller upholds AVX2, `dst.len() >= src.len()`, and `lut` bounds.
    unsafe {
        if max_sym < 16 {
            map_bytes_lut_k_avx2::<1, CHECK_FF>(src, lut, dst)
        } else if max_sym < 32 {
            map_bytes_lut_k_avx2::<2, CHECK_FF>(src, lut, dst)
        } else if max_sym < 64 {
            map_bytes_lut_k_avx2::<4, CHECK_FF>(src, lut, dst)
        } else if max_sym < 128 {
            map_bytes_lut_k_avx2::<8, CHECK_FF>(src, lut, dst)
        } else {
            map_bytes_lut_k_avx2::<16, CHECK_FF>(src, lut, dst)
        }
    }
}

/// Packs `src[i] == target_sym` into LSB-first bitmap `bm_out[..src.len().div_ceil(8)]`, clearing
/// trailing bits past `src.len()`, and returns the number of matching bytes.
///
/// # Safety
/// The CPU must support `AVX2` and `bm_out.len() >= src.len().div_ceil(8)`.
#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn pack_eq_bytes_avx2(
    src: &[u8],
    target_sym: u8,
    bm_out: &mut [u8],
) -> usize {
    let len = src.len();
    let nbytes = len.div_ceil(8);
    debug_assert!(bm_out.len() >= nbytes);
    let vt = _mm256_set1_epi8(target_sym as i8);
    let sp = src.as_ptr();
    let bp = bm_out.as_mut_ptr();
    let mut idx = 0usize;
    let mut rc = 0usize;
    while idx + 128 <= len {
        // SAFETY: The complete batch covers 128 source bytes and 16 bitmap bytes.
        // Load all four vectors before writing the two packed bitmap words.
        unsafe {
            let a = _mm256_loadu_si256(sp.add(idx).cast());
            let b = _mm256_loadu_si256(sp.add(idx + 32).cast());
            let c = _mm256_loadu_si256(sp.add(idx + 64).cast());
            let d = _mm256_loadu_si256(sp.add(idx + 96).cast());
            let ma = _mm256_movemask_epi8(_mm256_cmpeq_epi8(a, vt)) as u32;
            let mb = _mm256_movemask_epi8(_mm256_cmpeq_epi8(b, vt)) as u32;
            let mc = _mm256_movemask_epi8(_mm256_cmpeq_epi8(c, vt)) as u32;
            let md = _mm256_movemask_epi8(_mm256_cmpeq_epi8(d, vt)) as u32;
            let first = u64::from(ma) | (u64::from(mb) << 32);
            let second = u64::from(mc) | (u64::from(md) << 32);
            core::ptr::write_unaligned(bp.add(idx >> 3).cast::<u64>(), first.to_le());
            core::ptr::write_unaligned(bp.add((idx >> 3) + 8).cast::<u64>(), second.to_le());
            rc += first.count_ones() as usize + second.count_ones() as usize;
        }
        idx += 128;
    }
    while idx + 32 <= len {
        // SAFETY: `idx + 32 <= len` bounds both the 32-byte load and the 4-byte bitmap store.
        unsafe {
            let v = _mm256_loadu_si256(sp.add(idx).cast());
            let m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vt)) as u32;
            core::ptr::write_unaligned(bp.add(idx >> 3).cast::<u32>(), m.to_le());
            rc += m.count_ones() as usize;
        }
        idx += 32;
    }
    if idx < len {
        bm_out[idx >> 3..nbytes].fill(0);
        while idx < len {
            if src[idx] == target_sym {
                bm_out[idx >> 3] |= 1u8 << (idx & 7);
                rc += 1;
            }
            idx += 1;
        }
    }
    rc
}

/// Returns `true` iff every byte in `bytes` equals `expected`, scanning 32 bytes per AVX2 step.
///
/// # Safety
/// The CPU must support `AVX2`.
#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn all_bytes_eq_avx2(bytes: &[u8], expected: u8) -> bool {
    let ve = _mm256_set1_epi8(expected as i8);
    let ptr = bytes.as_ptr();
    let mut idx = 0usize;
    while idx + 32 <= bytes.len() {
        // SAFETY: `idx + 32 <= bytes.len()`.
        let v = unsafe { _mm256_loadu_si256(ptr.add(idx).cast()) };
        if _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, ve)) != -1 {
            return false;
        }
        idx += 32;
    }
    bytes[idx..].iter().all(|&b| b == expected)
}

/// A one-shuffle membership table when each low nibble identifies at most one symbol.
#[inline]
pub(in crate::simd) fn unique_nibble_membership(seen_bits: &[u8; 32]) -> Option<[u8; 16]> {
    // An unused slot differs in its low nibble from its own index, so it cannot
    // falsely match any input byte that selects that slot.
    let mut table = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14];
    let mut used = 0u16;
    for (bucket, &bits) in seen_bits.iter().enumerate() {
        let mut bits = bits;
        while bits != 0 {
            let bit = bits.trailing_zeros() as u8;
            let sym = (bucket as u8) * 8 + bit;
            bits &= bits - 1;
            let nibble = usize::from(sym & 15);
            let key = 1u16 << nibble;
            if used & key != 0 {
                return None;
            }
            used |= key;
            table[nibble] = sym;
        }
    }
    Some(table)
}

/// # Safety
/// CPU supports AVX2, and `table` is the exact unique-nibble representation of `seen_bits`.
#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn find_first_unseen_nibbles_avx2(
    bytes: &[u8],
    seen_bits: &[u8; 32],
    table: &[u8; 16],
) -> Option<usize> {
    let mask = _mm256_set1_epi8(15);
    // SAFETY: The lookup contains 16 initialized bytes. Every vector source load
    // below is bounded to bytes; the remaining suffix uses scalar membership.
    unsafe {
        let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(table.as_ptr().cast()));
        let mut idx = 0;
        while idx + 128 <= bytes.len() {
            macro_rules! known {
                ($off:literal) => {{
                    let v = _mm256_loadu_si256(bytes.as_ptr().add(idx + $off).cast());
                    _mm256_cmpeq_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(v, mask)), v)
                }};
            }
            let known = _mm256_and_si256(
                _mm256_and_si256(known!(0), known!(32)),
                _mm256_and_si256(known!(64), known!(96)),
            );
            if _mm256_movemask_epi8(known) != -1 {
                return bytes[idx..idx + 128]
                    .iter()
                    .position(|&b| seen_bits[usize::from(b >> 3)] & (1u8 << (b & 7)) == 0)
                    .map(|off| idx + off);
            }
            idx += 128;
        }
        while idx + 32 <= bytes.len() {
            let v = _mm256_loadu_si256(bytes.as_ptr().add(idx).cast());
            let known = _mm256_cmpeq_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(v, mask)), v);
            let missing = !(_mm256_movemask_epi8(known) as u32);
            if missing != 0 {
                return Some(idx + missing.trailing_zeros() as usize);
            }
            idx += 32;
        }
        bytes[idx..]
            .iter()
            .position(|&b| seen_bits[usize::from(b >> 3)] & (1u8 << (b & 7)) == 0)
            .map(|off| idx + off)
    }
}

/// Returns the index of the first byte `b` in `bytes` whose bit in `seen_bits` is `0`.
#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn find_first_unseen_avx2(
    bytes: &[u8],
    seen_bits: &[u8; 32],
) -> Option<usize> {
    let sp = bytes.as_ptr();
    let len = bytes.len();
    let bit_lut = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 4, 8, 16, 32, 64, -128, 0, 0,
        0, 0, 0, 0, 0, 0,
    );
    let mask7 = _mm256_set1_epi8(7);
    let mask0f = _mm256_set1_epi8(0x0F);
    // SAFETY: `seen_bits` has 32 bytes.
    let (seen_lo, seen_hi) = unsafe {
        (
            _mm256_broadcastsi128_si256(_mm_loadu_si128(seen_bits.as_ptr().cast())),
            _mm256_broadcastsi128_si256(_mm_loadu_si128(seen_bits.as_ptr().add(16).cast())),
        )
    };
    let mut idx = 0usize;
    while idx < len {
        let chunk_end = (idx + 256).min(len);
        let mut acc = _mm256_setzero_si256();
        let mut p = idx;
        while p + 64 <= chunk_end {
            // SAFETY: `p + 64 <= chunk_end <= len`.
            unsafe {
                let v0 = _mm256_loadu_si256(sp.add(p).cast());
                let v1 = _mm256_loadu_si256(sp.add(p + 32).cast());
                let idx0 = _mm256_and_si256(_mm256_srli_epi16(v0, 3), mask0f);
                let idx1 = _mm256_and_si256(_mm256_srli_epi16(v1, 3), mask0f);
                let b0 = _mm256_shuffle_epi8(bit_lut, _mm256_and_si256(v0, mask7));
                let b1 = _mm256_shuffle_epi8(bit_lut, _mm256_and_si256(v1, mask7));
                let m0 = _mm256_blendv_epi8(
                    _mm256_shuffle_epi8(seen_lo, idx0),
                    _mm256_shuffle_epi8(seen_hi, idx0),
                    v0,
                );
                let m1 = _mm256_blendv_epi8(
                    _mm256_shuffle_epi8(seen_lo, idx1),
                    _mm256_shuffle_epi8(seen_hi, idx1),
                    v1,
                );
                let u0 = _mm256_andnot_si256(m0, b0);
                let u1 = _mm256_andnot_si256(m1, b1);
                acc = _mm256_or_si256(acc, _mm256_or_si256(u0, u1));
            }
            p += 64;
        }
        if _mm256_testz_si256(acc, acc) == 0 {
            return bytes[idx..p]
                .iter()
                .position(|&b| seen_bits[usize::from(b >> 3)] & (1u8 << (b & 7)) == 0)
                .map(|off| idx + off);
        }
        if let Some(off) = bytes[p..chunk_end]
            .iter()
            .position(|&b| seen_bits[usize::from(b >> 3)] & (1u8 << (b & 7)) == 0)
        {
            return Some(p + off);
        }
        idx = chunk_end;
    }
    None
}

/// Adds a verified zero/one histogram without indexed per-byte updates.
/// Returns false with counts untouched when any other symbol occurs.
///
/// # Safety
/// AVX2 must be available.
#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn accumulate_boolean(bytes: &[u8], counts: &mut [u64; 256]) -> bool {
    let one = _mm256_set1_epi8(1);
    let zero = _mm256_setzero_si256();
    let mut total = _mm256_setzero_si256();
    let mut at = 0usize;
    while at + 128 <= bytes.len() {
        // SAFETY: The loop bounds cover four complete source vectors.
        let [first, second, third, fourth] = unsafe {
            let p = bytes.as_ptr().add(at);
            [
                _mm256_loadu_si256(p.cast()),
                _mm256_loadu_si256(p.add(32).cast()),
                _mm256_loadu_si256(p.add(64).cast()),
                _mm256_loadu_si256(p.add(96).cast()),
            ]
        };
        let all = _mm256_or_si256(
            _mm256_or_si256(first, second),
            _mm256_or_si256(third, fourth),
        );
        let invalid = _mm256_andnot_si256(one, all);
        if _mm256_testz_si256(invalid, invalid) == 0 {
            return false;
        }
        let ab = _mm256_add_epi64(_mm256_sad_epu8(first, zero), _mm256_sad_epu8(second, zero));
        let cd = _mm256_add_epi64(_mm256_sad_epu8(third, zero), _mm256_sad_epu8(fourth, zero));
        total = _mm256_add_epi64(total, _mm256_add_epi64(ab, cd));
        at += 128;
    }
    let mut lanes = [0u64; 4];
    // SAFETY: lanes is exactly one writable 32-byte vector.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), total) };
    let mut ones: u64 = lanes.into_iter().sum();
    for &b in &bytes[at..] {
        if b > 1 {
            return false;
        }
        ones += u64::from(b);
    }
    counts[0] = counts[0].saturating_add(bytes.len() as u64 - ones);
    counts[1] = counts[1].saturating_add(ones);
    true
}
