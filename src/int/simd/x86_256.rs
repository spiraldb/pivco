// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! `x86_64` AVX2 `Pow2-Bin` value kernels.

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use core::arch::x86_64::_mm_cvtsi32_si128;
use core::arch::x86_64::_mm_cvtsi64_si128;
use core::arch::x86_64::_mm_min_epu8;
use core::arch::x86_64::_mm_set1_epi8;
use core::arch::x86_64::_mm256_add_epi32;
use core::arch::x86_64::_mm256_add_epi64;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_andnot_si256;
use core::arch::x86_64::_mm256_blendv_epi8;
use core::arch::x86_64::_mm256_cmpeq_epi8;
use core::arch::x86_64::_mm256_cmpgt_epi32;
use core::arch::x86_64::_mm256_cmpgt_epi64;
use core::arch::x86_64::_mm256_cvtepu8_epi32;
use core::arch::x86_64::_mm256_cvtepu8_epi64;
use core::arch::x86_64::_mm256_extract_epi32;
use core::arch::x86_64::_mm256_extract_epi64;
use core::arch::x86_64::_mm256_loadu_si256;
use core::arch::x86_64::_mm256_mask_i64gather_epi64;
use core::arch::x86_64::_mm256_max_epu8;
use core::arch::x86_64::_mm256_or_si256;
use core::arch::x86_64::_mm256_permute2x128_si256;
use core::arch::x86_64::_mm256_permute4x64_epi64;
use core::arch::x86_64::_mm256_sad_epu8;
use core::arch::x86_64::_mm256_set_epi32;
use core::arch::x86_64::_mm256_set_epi64x;
use core::arch::x86_64::_mm256_set1_epi8;
use core::arch::x86_64::_mm256_set1_epi32;
use core::arch::x86_64::_mm256_set1_epi64x;
use core::arch::x86_64::_mm256_setr_epi32;
use core::arch::x86_64::_mm256_setr_epi64x;
use core::arch::x86_64::_mm256_setzero_si256;
use core::arch::x86_64::_mm256_shuffle_epi32;
use core::arch::x86_64::_mm256_slli_si256;
use core::arch::x86_64::_mm256_sllv_epi32;
use core::arch::x86_64::_mm256_sllv_epi64;
use core::arch::x86_64::_mm256_srli_epi16;
use core::arch::x86_64::_mm256_srli_epi32;
use core::arch::x86_64::_mm256_srli_epi64;
use core::arch::x86_64::_mm256_srlv_epi32;
use core::arch::x86_64::_mm256_srlv_epi64;
use core::arch::x86_64::_mm256_storeu_si256;
use core::arch::x86_64::_mm256_sub_epi32;
use core::arch::x86_64::_mm256_sub_epi64;
use core::arch::x86_64::_mm256_subs_epu8;
use core::arch::x86_64::_mm256_testz_si256;

use super::read_raw_u64_clamped;
use crate::int::pow2_bin::raw_bits_of;

/// Reconstructs `Pow2-Bin` values `BASE[sym] | raw` for the first `syms.len() / 4 * 4` symbols,
/// four 64-bit lanes at a time, reading raw fields from `raw` starting at bit `bit_pos`. Returns
/// the bit position after the last value written.
///
/// Values are correct for symbols `< MAX_SYMS` with at most `57` raw bits, so that one unaligned
/// 8-byte load covers each field. Other symbols give wrong values: out-of-range shifts yield zero.
///
/// # Safety
///
/// `out` must hold at least `syms.len()` values, and the raw field of every value with raw bits,
/// at the offset that `bit_pos` plus the `raw_bits_of` sum of the symbols before it gives, must
/// start at a bit offset `<= (raw.len() - 8) * 8`. Values without raw bits load nothing.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn reconstruct_pow2_values_avx2(
    syms: &[u8],
    raw: &[u8],
    bit_pos: usize,
    out: &mut [u64],
) -> usize {
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi64x(1);
    let two = _mm256_set1_epi64x(2);
    let seven = _mm256_set1_epi64x(7);
    let c24 = _mm256_set1_epi64x(24);
    let big_bias = _mm256_set1_epi64x(224);
    let high_half = _mm256_setr_epi64x(0, 0, -1, -1);

    let mut carry = _mm256_set1_epi64x(bit_pos as i64);
    let mut i = 0usize;
    while i + 4 <= syms.len() {
        // SAFETY: `i + 4 <= syms.len()`.
        let packed = unsafe { syms.as_ptr().add(i).cast::<i32>().read_unaligned() };
        let sym = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(packed));

        // All-ones where `sym >= 32`: `(sym + 224) >> 8` is `1` exactly then, as `sym < 256`.
        let big = _mm256_sub_epi64(
            zero,
            _mm256_srli_epi64::<8>(_mm256_add_epi64(sym, big_bias)),
        );
        // `ebits = 4 + ((sym - 32) >> 1) = (sym - 24) >> 1` for big symbols, else `0`.
        let ebits = _mm256_and_si256(big, _mm256_srli_epi64::<1>(_mm256_sub_epi64(sym, c24)));

        // Exclusive prefix sum of `ebits` plus the running bit position.
        let pairs = _mm256_add_epi64(ebits, _mm256_slli_si256::<8>(ebits));
        let incl = _mm256_add_epi64(
            pairs,
            _mm256_and_si256(_mm256_permute4x64_epi64::<0x50>(pairs), high_half),
        );
        let offsets = _mm256_add_epi64(carry, _mm256_sub_epi64(incl, ebits));
        carry = _mm256_add_epi64(carry, _mm256_permute4x64_epi64::<0xFF>(incl));

        // SAFETY: the caller guarantees the 8-byte load of every lane with raw bits is inside
        // `raw`; lanes without raw bits are masked off and load nothing. The gather takes an
        // `i64` base pointer, but `vpgatherqq` has no alignment requirement and scale `1` makes
        // each lane a byte offset.
        #[expect(clippy::cast_ptr_alignment)]
        let words = unsafe {
            _mm256_mask_i64gather_epi64::<1>(
                zero,
                raw.as_ptr().cast::<i64>(),
                _mm256_srli_epi64::<3>(offsets),
                _mm256_cmpgt_epi64(ebits, zero),
            )
        };
        let aligned = _mm256_srlv_epi64(words, _mm256_and_si256(offsets, seven));
        let tail = _mm256_and_si256(
            aligned,
            _mm256_sub_epi64(_mm256_sllv_epi64(one, ebits), one),
        );

        // `BASE[sym]` is `sym` below 32, else `(2 + (sym & 1)) << ebits`; small symbols have
        // `ebits == 0`, so shifting the selected leading bits covers both cases.
        let leading = _mm256_or_si256(
            _mm256_and_si256(big, _mm256_add_epi64(two, _mm256_and_si256(sym, one))),
            _mm256_andnot_si256(big, sym),
        );
        let value = _mm256_or_si256(_mm256_sllv_epi64(leading, ebits), tail);

        // SAFETY: the caller guarantees `out` holds `syms.len()` values.
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(i).cast(), value) };
        i += 4;
    }
    _mm256_extract_epi64::<0>(carry) as usize
}

/// Sums `raw_bits_of(sym)` over `syms` (`sym >= 32 ? (sym - 24) >> 1 : 0`), 32 symbols at a time.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn sum_pow2_raw_bits_avx2(syms: &[u8]) -> usize {
    let zero = _mm256_setzero_si256();
    let c24 = _mm256_set1_epi8(24);
    let c32 = _mm256_set1_epi8(32);
    let low7 = _mm256_set1_epi8(0x7F);
    let mut acc = zero;
    let mut i = 0usize;
    while i + 32 <= syms.len() {
        // SAFETY: `i + 32 <= syms.len()`.
        let sym = unsafe { _mm256_loadu_si256(syms.as_ptr().add(i).cast()) };
        let big = _mm256_cmpeq_epi8(_mm256_max_epu8(sym, c32), sym);
        // Bytes have no shift, so shift 16-bit lanes and clear the bit carried in from above.
        let halved = _mm256_and_si256(_mm256_srli_epi16::<1>(_mm256_subs_epu8(sym, c24)), low7);
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_and_si256(big, halved), zero));
        i += 32;
    }
    let lanes = [
        _mm256_extract_epi64::<0>(acc),
        _mm256_extract_epi64::<1>(acc),
        _mm256_extract_epi64::<2>(acc),
        _mm256_extract_epi64::<3>(acc),
    ];
    let mut total = lanes.iter().map(|&lane| lane as usize).sum::<usize>();
    for &sym in &syms[i..] {
        total += usize::from(raw_bits_of(sym));
    }
    total
}

/// Largest symbol with `raw_bits_of(sym) <= super::WIDE_MAX_EBITS` (`(139 - 24) >> 1 == 57`).
const WIDE_MAX_SYM: u8 = 139;

/// One-pass 4-lane AVX2 `Pow2-Bin` decoder (`max_ebits <= 57`), writing directly into `dst`
/// through `map_out` without a prior `sum_pow2_raw_bits` pass or intermediate `[u64]` staging
/// buffer. Uses 32-symbol AVX2 zero-extra-bits fast paths and 4-lane AVX2 value reconstruction
/// with unaligned 64-bit scalar loads (avoiding slow `vpgatherqq`). Returns the bit position after
/// the last field.
///
/// # Safety
///
/// Requires `AVX2`; `dst.len() == syms.len()`. Symbols with more than [`super::WIDE_MAX_EBITS`]
/// raw bits are clamped to [`WIDE_MAX_SYM`] so raw loads never leave `raw`.
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn decode_pow2_values_wide<Out, F: Fn(u64) -> Out>(
    syms: &[u8],
    raw: &[u8],
    mut bit_pos: usize,
    dst: &mut [core::mem::MaybeUninit<Out>],
    map_out: F,
) -> usize {
    debug_assert_eq!(syms.len(), dst.len());
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi64x(1);
    let two = _mm256_set1_epi64x(2);
    let seven = _mm256_set1_epi64x(7);
    let c24 = _mm256_set1_epi64x(24);
    let big_bias = _mm256_set1_epi64x(224);
    let high_half = _mm256_setr_epi64x(0, 0, -1, -1);
    let max_sym = _mm_set1_epi8(WIDE_MAX_SYM as i8);
    let mask_e0 = _mm256_set1_epi8(0xE0u8 as i8);

    let count = syms.len();
    let sym_ptr = syms.as_ptr();
    let raw_ptr = raw.as_ptr();
    let out_ptr = dst.as_mut_ptr();
    let mut carry = _mm256_set1_epi64x(bit_pos as i64);
    let mut i = 0usize;

    // 4 fields of `<= 57` bits span at most `((7 + 3 * 57) >> 3) + 8 = 30 <= 32` bytes.
    if let Some(raw_limit) = raw.len().checked_sub(32) {
        while i + 4 <= count && (bit_pos >> 3) <= raw_limit {
            let mut chunk_end = count & !3;
            if i + 32 <= count {
                // SAFETY: `i + 32 <= count == syms.len()`.
                let sym32 = unsafe { _mm256_loadu_si256(sym_ptr.add(i).cast()) };
                if _mm256_testz_si256(sym32, mask_e0) != 0 {
                    for j in 0..32 {
                        // SAFETY: `i + 32 <= count == dst.len()` and `syms[i + j] < 32`.
                        unsafe {
                            let s = *sym_ptr.add(i + j);
                            (*out_ptr.add(i + j)).write(map_out(u64::from(s)));
                        }
                    }
                    i += 32;
                    continue;
                }
                chunk_end = i + 32;
            }
            while i < chunk_end && (bit_pos >> 3) <= raw_limit {
                // SAFETY: `i + 4 <= count == syms.len()`.
                let packed = unsafe { sym_ptr.add(i).cast::<i32>().read_unaligned() };
                let clamped = _mm_min_epu8(_mm_cvtsi32_si128(packed), max_sym);
                let sym = _mm256_cvtepu8_epi64(clamped);

                // All-ones where `sym >= 32`: `(sym + 224) >> 8` is `1` iff `sym >= 32`.
                let big = _mm256_sub_epi64(
                    zero,
                    _mm256_srli_epi64::<8>(_mm256_add_epi64(sym, big_bias)),
                );
                let ebits =
                    _mm256_and_si256(big, _mm256_srli_epi64::<1>(_mm256_sub_epi64(sym, c24)));

                let pairs = _mm256_add_epi64(ebits, _mm256_slli_si256::<8>(ebits));
                let incl = _mm256_add_epi64(
                    pairs,
                    _mm256_and_si256(_mm256_permute4x64_epi64::<0x50>(pairs), high_half),
                );
                let offsets = _mm256_add_epi64(carry, _mm256_sub_epi64(incl, ebits));
                carry = _mm256_add_epi64(carry, _mm256_permute4x64_epi64::<0xFF>(incl));
                let b0 = bit_pos >> 3;
                bit_pos = _mm256_extract_epi64::<0>(carry) as usize;

                let byte_off = _mm256_srli_epi64::<3>(offsets);
                let b1 = _mm256_extract_epi64::<1>(byte_off) as usize;
                let b2 = _mm256_extract_epi64::<2>(byte_off) as usize;
                let b3 = _mm256_extract_epi64::<3>(byte_off) as usize;
                // SAFETY: clamping `sym <= 139` bounds `ebits <= 57`, so all 4 byte offsets satisfy
                // `(offsets[k] >> 3) + 8 <= (bit_pos_before >> 3) + 30 <= raw.len()`.
                let words = unsafe {
                    let w0 = raw_ptr.add(b0).cast::<i64>().read_unaligned();
                    let w1 = raw_ptr.add(b1).cast::<i64>().read_unaligned();
                    let w2 = raw_ptr.add(b2).cast::<i64>().read_unaligned();
                    let w3 = raw_ptr.add(b3).cast::<i64>().read_unaligned();
                    _mm256_set_epi64x(w3, w2, w1, w0)
                };

                let aligned = _mm256_srlv_epi64(words, _mm256_and_si256(offsets, seven));
                let tail = _mm256_and_si256(
                    aligned,
                    _mm256_sub_epi64(_mm256_sllv_epi64(one, ebits), one),
                );
                let leading =
                    _mm256_blendv_epi8(sym, _mm256_add_epi64(two, _mm256_and_si256(sym, one)), big);
                let value = _mm256_or_si256(_mm256_sllv_epi64(leading, ebits), tail);

                // SAFETY: `__m256i` and `[u64; 4]` have identical layout and `i + 4 <= count == dst.len()`.
                let lanes: [u64; 4] = unsafe { core::mem::transmute(value) };
                unsafe {
                    (*out_ptr.add(i)).write(map_out(lanes[0]));
                    (*out_ptr.add(i + 1)).write(map_out(lanes[1]));
                    (*out_ptr.add(i + 2)).write(map_out(lanes[2]));
                    (*out_ptr.add(i + 3)).write(map_out(lanes[3]));
                }
                i += 4;
            }
        }
    }

    while i < count {
        if i.trailing_zeros() >= 5 && i + 32 <= count {
            // SAFETY: `i + 32 <= count == syms.len()`.
            let sym32 = unsafe { _mm256_loadu_si256(sym_ptr.add(i).cast()) };
            if _mm256_testz_si256(sym32, mask_e0) != 0 {
                for j in 0..32 {
                    // SAFETY: `i + 32 <= count == dst.len()` and `syms[i + j] < 32`.
                    unsafe {
                        let s = *sym_ptr.add(i + j);
                        (*out_ptr.add(i + j)).write(map_out(u64::from(s)));
                    }
                }
                i += 32;
                continue;
            }
        }
        let sym = syms[i].min(WIDE_MAX_SYM);
        let eb = raw_bits_of(sym);
        let val = if eb == 0 {
            u64::from(sym)
        } else {
            let word = read_raw_u64_clamped(raw, bit_pos >> 3);
            let lead = u64::from(2 + (sym & 1));
            let tail = (word >> (bit_pos & 7)) & ((1u64 << eb) - 1);
            (lead << eb) | tail
        };
        bit_pos += usize::from(eb);
        // SAFETY: `i < count == dst.len()`.
        unsafe { (*out_ptr.add(i)).write(map_out(val)) };
        i += 1;
    }
    bit_pos
}

/// Largest symbol handled by [`decode_pow2_values_narrow`] (`ebits = 25`, 8 fields span `<= 26` B).
const NARROW_MAX_SYM: u8 = 75;

/// One-pass AVX2 `Pow2-Bin` decode in 32-bit lanes (8 values per step) for `max_ebits <= 25`,
/// doubling the lane width of [`decode_pow2_values_wide`] while avoiding `vpgatherdd`.
///
/// # Safety
///
/// `dst.len() == syms.len()`. Symbols with more than 25 raw bits are clamped to [`NARROW_MAX_SYM`]
/// so raw loads never leave `raw`.
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn decode_pow2_values_narrow<Out, F: Fn(u64) -> Out>(
    syms: &[u8],
    raw: &[u8],
    mut bit_pos: usize,
    dst: &mut [core::mem::MaybeUninit<Out>],
    map_out: F,
) -> usize {
    debug_assert_eq!(syms.len(), dst.len());
    let one = _mm256_set1_epi32(1);
    let two = _mm256_set1_epi32(2);
    let seven = _mm256_set1_epi32(7);
    let c24 = _mm256_set1_epi32(24);
    let c31 = _mm256_set1_epi32(31);
    let high_half = _mm256_setr_epi32(0, 0, 0, 0, -1, -1, -1, -1);
    let max_sym = _mm_set1_epi8(NARROW_MAX_SYM as i8);
    let mask_e0 = _mm256_set1_epi8(0xE0u8 as i8);

    let count = syms.len();
    let sym_ptr = syms.as_ptr();
    let raw_ptr = raw.as_ptr();
    let out_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    // 8 fields of `<= 25` bits span at most `((7 + 7 * 25) >> 3) + 4 = 26 <= 32` bytes.
    if let Some(raw_limit) = raw.len().checked_sub(32) {
        while i + 8 <= count && (bit_pos >> 3) <= raw_limit {
            let mut chunk_end = count & !7;
            if i + 32 <= count {
                // SAFETY: `i + 32 <= count == syms.len()`.
                let sym32 = unsafe { _mm256_loadu_si256(sym_ptr.add(i).cast()) };
                if _mm256_testz_si256(sym32, mask_e0) != 0 {
                    for j in 0..32 {
                        // SAFETY: `i + 32 <= count == dst.len()` and `syms[i + j] < 32`.
                        unsafe {
                            let s = *sym_ptr.add(i + j);
                            (*out_ptr.add(i + j)).write(map_out(u64::from(s)));
                        }
                    }
                    i += 32;
                    continue;
                }
                chunk_end = i + 32;
            }
            while i < chunk_end && (bit_pos >> 3) <= raw_limit {
                // SAFETY: `i + 8 <= count == syms.len()`.
                let packed = unsafe { sym_ptr.add(i).cast::<i64>().read_unaligned() };
                let clamped = _mm_min_epu8(_mm_cvtsi64_si128(packed), max_sym);
                let sym = _mm256_cvtepu8_epi32(clamped);

                let big = _mm256_cmpgt_epi32(sym, c31);
                let ebits =
                    _mm256_and_si256(big, _mm256_srli_epi32::<1>(_mm256_sub_epi32(sym, c24)));

                let p1 = _mm256_add_epi32(ebits, _mm256_slli_si256::<4>(ebits));
                let p2 = _mm256_add_epi32(p1, _mm256_slli_si256::<8>(p1));
                let lo_sum =
                    _mm256_shuffle_epi32::<0xFF>(_mm256_permute2x128_si256::<0x00>(p2, p2));
                let incl = _mm256_add_epi32(p2, _mm256_and_si256(lo_sum, high_half));

                let rel = _mm256_add_epi32(
                    _mm256_sub_epi32(incl, ebits),
                    _mm256_set1_epi32((bit_pos & 7) as i32),
                );
                let base_byte = bit_pos >> 3;
                bit_pos += _mm256_extract_epi32::<7>(incl) as u32 as usize;

                let byte_off = _mm256_srli_epi32::<3>(rel);
                // SAFETY: `__m256i` and `[u32; 8]` have identical layout.
                let b: [u32; 8] = unsafe { core::mem::transmute(byte_off) };
                // SAFETY: clamping `sym <= 75` bounds `ebits <= 25`, so every `b[k] <= 22` and
                // `base_byte + b[k] + 4 <= raw.len()`.
                let words = unsafe {
                    let w0 = raw_ptr
                        .add(base_byte + b[0] as usize)
                        .cast::<i32>()
                        .read_unaligned();
                    let w1 = raw_ptr
                        .add(base_byte + b[1] as usize)
                        .cast::<i32>()
                        .read_unaligned();
                    let w2 = raw_ptr
                        .add(base_byte + b[2] as usize)
                        .cast::<i32>()
                        .read_unaligned();
                    let w3 = raw_ptr
                        .add(base_byte + b[3] as usize)
                        .cast::<i32>()
                        .read_unaligned();
                    let w4 = raw_ptr
                        .add(base_byte + b[4] as usize)
                        .cast::<i32>()
                        .read_unaligned();
                    let w5 = raw_ptr
                        .add(base_byte + b[5] as usize)
                        .cast::<i32>()
                        .read_unaligned();
                    let w6 = raw_ptr
                        .add(base_byte + b[6] as usize)
                        .cast::<i32>()
                        .read_unaligned();
                    let w7 = raw_ptr
                        .add(base_byte + b[7] as usize)
                        .cast::<i32>()
                        .read_unaligned();
                    _mm256_set_epi32(w7, w6, w5, w4, w3, w2, w1, w0)
                };

                let aligned = _mm256_srlv_epi32(words, _mm256_and_si256(rel, seven));
                let tail = _mm256_and_si256(
                    aligned,
                    _mm256_sub_epi32(_mm256_sllv_epi32(one, ebits), one),
                );
                let leading =
                    _mm256_blendv_epi8(sym, _mm256_add_epi32(two, _mm256_and_si256(sym, one)), big);
                let value = _mm256_or_si256(_mm256_sllv_epi32(leading, ebits), tail);

                // SAFETY: `__m256i` and `[u32; 8]` have identical layout and `i + 8 <= count == dst.len()`.
                let lanes: [u32; 8] = unsafe { core::mem::transmute(value) };
                for (j, &lane) in lanes.iter().enumerate() {
                    // SAFETY: `i + 8 <= count == dst.len()`.
                    unsafe { (*out_ptr.add(i + j)).write(map_out(u64::from(lane))) };
                }
                i += 8;
            }
        }
    }

    while i < count {
        if i.trailing_zeros() >= 5 && i + 32 <= count {
            // SAFETY: `i + 32 <= count == syms.len()`.
            let sym32 = unsafe { _mm256_loadu_si256(sym_ptr.add(i).cast()) };
            if _mm256_testz_si256(sym32, mask_e0) != 0 {
                for j in 0..32 {
                    // SAFETY: `i + 32 <= count == dst.len()` and `syms[i + j] < 32`.
                    unsafe {
                        let s = *sym_ptr.add(i + j);
                        (*out_ptr.add(i + j)).write(map_out(u64::from(s)));
                    }
                }
                i += 32;
                continue;
            }
        }
        let sym = syms[i].min(NARROW_MAX_SYM);
        let eb = raw_bits_of(sym);
        let val = if eb == 0 {
            u64::from(sym)
        } else {
            let word = read_raw_u64_clamped(raw, bit_pos >> 3);
            let lead = u64::from(2 + (sym & 1));
            let tail = (word >> (bit_pos & 7)) & ((1u64 << eb) - 1);
            (lead << eb) | tail
        };
        bit_pos += usize::from(eb);
        // SAFETY: `i < count == dst.len()`.
        unsafe { (*out_ptr.add(i)).write(map_out(val)) };
        i += 1;
    }
    bit_pos
}
