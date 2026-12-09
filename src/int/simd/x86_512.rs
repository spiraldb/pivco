// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! `x86_64` AVX-512 `Pow2-Bin` value kernels. They replace the `AVX2` gather with one 64-byte
//! window load and a `VPERMB` per step, and mask that load to the raw buffer, so callers need no
//! tail guard. For raw fields of up to 15 bits, one pass rebuilds 64 values per step and writes
//! them straight to the caller's output.

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use core::arch::x86_64::__m512i;
use core::arch::x86_64::_mm_cvtsi64_si128;
use core::arch::x86_64::_mm_cvtsi128_si64;
use core::arch::x86_64::_mm_extract_epi32;
use core::arch::x86_64::_mm_extract_epi64;
use core::arch::x86_64::_mm_loadu_si128;
use core::arch::x86_64::_mm_maskz_loadu_epi8;
use core::arch::x86_64::_mm_set1_epi8;
use core::arch::x86_64::_mm_test_epi8_mask;
use core::arch::x86_64::_mm512_add_epi8;
use core::arch::x86_64::_mm512_add_epi32;
use core::arch::x86_64::_mm512_add_epi64;
use core::arch::x86_64::_mm512_alignr_epi32;
use core::arch::x86_64::_mm512_alignr_epi64;
use core::arch::x86_64::_mm512_and_si512;
use core::arch::x86_64::_mm512_bslli_epi128;
use core::arch::x86_64::_mm512_castsi512_si256;
use core::arch::x86_64::_mm512_cmpgt_epu32_mask;
use core::arch::x86_64::_mm512_cmpgt_epu64_mask;
use core::arch::x86_64::_mm512_cvtepi64_epi8;
use core::arch::x86_64::_mm512_cvtepu8_epi32;
use core::arch::x86_64::_mm512_cvtepu8_epi64;
use core::arch::x86_64::_mm512_cvtepu32_epi64;
use core::arch::x86_64::_mm512_extracti32x4_epi32;
use core::arch::x86_64::_mm512_extracti64x4_epi64;
use core::arch::x86_64::_mm512_loadu_si512;
use core::arch::x86_64::_mm512_mask_blend_epi32;
use core::arch::x86_64::_mm512_mask_blend_epi64;
use core::arch::x86_64::_mm512_maskz_loadu_epi8;
use core::arch::x86_64::_mm512_maskz_permutexvar_epi8;
use core::arch::x86_64::_mm512_maskz_srli_epi32;
use core::arch::x86_64::_mm512_maskz_srli_epi64;
use core::arch::x86_64::_mm512_or_si512;
use core::arch::x86_64::_mm512_permutexvar_epi8;
use core::arch::x86_64::_mm512_sad_epu8;
use core::arch::x86_64::_mm512_set_epi32;
use core::arch::x86_64::_mm512_set_epi64;
use core::arch::x86_64::_mm512_set1_epi8;
use core::arch::x86_64::_mm512_set1_epi32;
use core::arch::x86_64::_mm512_set1_epi64;
use core::arch::x86_64::_mm512_set4_epi32;
use core::arch::x86_64::_mm512_setzero_si512;
use core::arch::x86_64::_mm512_shldv_epi32;
use core::arch::x86_64::_mm512_shldv_epi64;
use core::arch::x86_64::_mm512_shuffle_epi8;
use core::arch::x86_64::_mm512_sllv_epi32;
use core::arch::x86_64::_mm512_sllv_epi64;
use core::arch::x86_64::_mm512_srli_epi32;
use core::arch::x86_64::_mm512_srli_epi64;
use core::arch::x86_64::_mm512_srlv_epi32;
use core::arch::x86_64::_mm512_srlv_epi64;
use core::arch::x86_64::_mm512_storeu_si512;
use core::arch::x86_64::_mm512_sub_epi8;
use core::arch::x86_64::_mm512_sub_epi32;
use core::arch::x86_64::_mm512_sub_epi64;
use core::arch::x86_64::_mm512_test_epi8_mask;
use core::mem::MaybeUninit;

use super::POW2_LUTS64;
use crate::simd::x86_512::low_mask;
use crate::simd::x86_512::raw_window;

/// Largest raw width the 32-bit-lane kernel handles: a lane reads 4 bytes at a shift of at most
/// 7, so `7 + 25 <= 32`, and 16 fields span at most `7 + 15 * 25 + 32 <= 512` bits.
pub(super) const NARROW_MAX_EBITS: u8 = 25;

/// Rebuilds `Pow2-Bin` values 8 at a time in 64-bit lanes and returns the bit position after the
/// last value written. Processes `syms.len() / 8 * 8` values.
///
/// # Safety
///
/// `out` holds at least `syms.len()` values and every symbol has at most 57 raw bits. Raw loads
/// are masked to `raw`, so fields may end anywhere in it.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi2")]
pub(super) unsafe fn reconstruct_pow2_values_avx512(
    syms: &[u8],
    raw: &[u8],
    mut bit_pos: usize,
    out: &mut [u64],
) -> usize {
    let zero = _mm512_setzero_si512();
    let one = _mm512_set1_epi64(1);
    let two = _mm512_set1_epi64(2);
    let c24 = _mm512_set1_epi64(24);
    let c31 = _mm512_set1_epi64(31);
    let seven = _mm512_set1_epi64(7);
    // Byte `j` of qword lane `l` selects byte `8 * l`: the lane's start byte index.
    let bcast = _mm512_set_epi64(
        0x3838_3838_3838_3838,
        0x3030_3030_3030_3030,
        0x2828_2828_2828_2828,
        0x2020_2020_2020_2020,
        0x1818_1818_1818_1818,
        0x1010_1010_1010_1010,
        0x0808_0808_0808_0808,
        0,
    );
    let ramp = _mm512_set1_epi64(0x0706_0504_0302_0100);
    let mut i = 0usize;
    while i + 8 <= syms.len() {
        // SAFETY: `i + 8 <= syms.len()`.
        let packed = unsafe { syms.as_ptr().add(i).cast::<i64>().read_unaligned() };
        let sym = _mm512_cvtepu8_epi64(_mm_cvtsi64_si128(packed));
        let big = _mm512_cmpgt_epu64_mask(sym, c31);
        // `ebits = (sym - 24) >> 1` for symbols of 32 and up, else 0.
        let ebits = _mm512_maskz_srli_epi64::<1>(big, _mm512_sub_epi64(sym, c24));
        let mut incl = _mm512_add_epi64(ebits, _mm512_alignr_epi64::<7>(ebits, zero));
        incl = _mm512_add_epi64(incl, _mm512_alignr_epi64::<6>(incl, zero));
        incl = _mm512_add_epi64(incl, _mm512_alignr_epi64::<4>(incl, zero));
        let rel = _mm512_add_epi64(
            _mm512_sub_epi64(incl, ebits),
            _mm512_set1_epi64((bit_pos & 7) as i64),
        );
        // SAFETY: AVX-512 is enabled here; the load is masked to `raw`.
        let window = unsafe { raw_window(raw, bit_pos >> 3) };
        let idx = _mm512_add_epi8(
            _mm512_shuffle_epi8(_mm512_srli_epi64::<3>(rel), bcast),
            ramp,
        );
        let words = _mm512_permutexvar_epi8(idx, window);
        let aligned = _mm512_srlv_epi64(words, _mm512_and_si512(rel, seven));
        let tail = _mm512_and_si512(
            aligned,
            _mm512_sub_epi64(_mm512_sllv_epi64(one, ebits), one),
        );
        // `BASE[sym]` is `sym` below 32, else `(2 + (sym & 1)) << ebits`.
        let leading =
            _mm512_mask_blend_epi64(big, sym, _mm512_add_epi64(two, _mm512_and_si512(sym, one)));
        let value = _mm512_or_si512(_mm512_sllv_epi64(leading, ebits), tail);
        // SAFETY: the caller guarantees `out` holds `syms.len()` values.
        unsafe { _mm512_storeu_si512(out.as_mut_ptr().add(i).cast(), value) };
        bit_pos += _mm_extract_epi64::<1>(_mm512_extracti32x4_epi32::<3>(incl)) as usize;
        i += 8;
    }
    bit_pos
}

/// As [`reconstruct_pow2_values_avx512`] with 16 values per step in 32-bit lanes. Processes
/// `syms.len() / 16 * 16` values.
///
/// # Safety
///
/// As [`reconstruct_pow2_values_avx512`], and every symbol has at most [`NARROW_MAX_EBITS`] raw
/// bits.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi2")]
pub(super) unsafe fn reconstruct_pow2_values_avx512_narrow(
    syms: &[u8],
    raw: &[u8],
    mut bit_pos: usize,
    out: &mut [u64],
) -> usize {
    let zero = _mm512_setzero_si512();
    let one = _mm512_set1_epi32(1);
    let two = _mm512_set1_epi32(2);
    let c24 = _mm512_set1_epi32(24);
    let c31 = _mm512_set1_epi32(31);
    let seven = _mm512_set1_epi32(7);
    // Within each 128-bit lane, dword `d` broadcasts its byte `4 * d`.
    let bcast = _mm512_set4_epi32(0x0C0C_0C0C, 0x0808_0808, 0x0404_0404, 0);
    let ramp = _mm512_set1_epi32(0x0302_0100);
    let mut i = 0usize;
    while i + 16 <= syms.len() {
        // SAFETY: `i + 16 <= syms.len()`.
        let packed = unsafe { _mm_loadu_si128(syms.as_ptr().add(i).cast()) };
        let sym = _mm512_cvtepu8_epi32(packed);
        let big = _mm512_cmpgt_epu32_mask(sym, c31);
        let ebits = _mm512_maskz_srli_epi32::<1>(big, _mm512_sub_epi32(sym, c24));
        let mut incl = _mm512_add_epi32(ebits, _mm512_alignr_epi32::<15>(ebits, zero));
        incl = _mm512_add_epi32(incl, _mm512_alignr_epi32::<14>(incl, zero));
        incl = _mm512_add_epi32(incl, _mm512_alignr_epi32::<12>(incl, zero));
        incl = _mm512_add_epi32(incl, _mm512_alignr_epi32::<8>(incl, zero));
        let rel = _mm512_add_epi32(
            _mm512_sub_epi32(incl, ebits),
            _mm512_set1_epi32((bit_pos & 7) as i32),
        );
        // SAFETY: AVX-512 is enabled here; the load is masked to `raw`.
        let window = unsafe { raw_window(raw, bit_pos >> 3) };
        let idx = _mm512_add_epi8(
            _mm512_shuffle_epi8(_mm512_srli_epi32::<3>(rel), bcast),
            ramp,
        );
        let words = _mm512_permutexvar_epi8(idx, window);
        let aligned = _mm512_srlv_epi32(words, _mm512_and_si512(rel, seven));
        let tail = _mm512_and_si512(
            aligned,
            _mm512_sub_epi32(_mm512_sllv_epi32(one, ebits), one),
        );
        let leading =
            _mm512_mask_blend_epi32(big, sym, _mm512_add_epi32(two, _mm512_and_si512(sym, one)));
        let value = _mm512_or_si512(_mm512_sllv_epi32(leading, ebits), tail);
        // SAFETY: the caller guarantees `out` holds `syms.len()` values.
        unsafe {
            let dst = out.as_mut_ptr().add(i);
            _mm512_storeu_si512(
                dst.cast(),
                _mm512_cvtepu32_epi64(_mm512_castsi512_si256(value)),
            );
            _mm512_storeu_si512(
                dst.add(8).cast(),
                _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(value)),
            );
        }
        bit_pos += _mm_extract_epi32::<3>(_mm512_extracti32x4_epi32::<3>(incl)) as u32 as usize;
        i += 16;
    }
    bit_pos
}

/// `VPERMB` zero mask that keeps the low byte of each dword.
const DWORD_LOW_BYTES: u64 = 0x1111_1111_1111_1111;

/// Writes `map_out` of the first `n` (at most 16) 32-bit lanes of `v` to `dst`.
///
/// # Safety
///
/// `dst` is valid for `n` writes.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn emit16<Out, F: Fn(u64) -> Out>(
    v: __m512i,
    dst: *mut MaybeUninit<Out>,
    n: usize,
    map_out: &F,
) {
    if n == 16 {
        let wide = [
            _mm512_cvtepu32_epi64(_mm512_castsi512_si256(v)),
            _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(v)),
        ];
        // SAFETY: `[__m512i; 2]` and `[u64; 16]` have the same size and every bit pattern is valid.
        let lanes: [u64; 16] = unsafe { core::mem::transmute(wide) };
        for (j, &lane) in lanes.iter().enumerate() {
            // SAFETY: the caller guarantees 16 writes.
            unsafe { (*dst.add(j)).write(map_out(lane)) };
        }
    } else {
        // SAFETY: `__m512i` and `[u32; 16]` have the same size and every bit pattern is valid.
        let lanes: [u32; 16] = unsafe { core::mem::transmute(v) };
        for (j, &lane) in lanes[..n].iter().enumerate() {
            // SAFETY: the caller guarantees `n` writes.
            unsafe { (*dst.add(j)).write(map_out(u64::from(lane))) };
        }
    }
}

/// Rebuilds the `Pow2-Bin` values of `syms` into `dst` through `map_out`, 64 symbols per step,
/// and returns the bit position after the last field.
///
/// Raw widths come from a `VPERMB` lookup and their offsets from byte prefix sums within each
/// 16-symbol lane. Each lane then gathers its fields from a 64-byte raw window with one `VPERMB`,
/// and `VPSHLDVD` joins each field to its leading bits.
///
/// # Safety
///
/// `dst.len() == syms.len()`, and every symbol has at most [`super::BYTE_MAX_EBITS`] raw bits
/// (other symbols give wrong values). Raw loads are masked to `raw`.
// Kept out of line: inlined into a caller's decode loop it runs short of registers and spills.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2")]
pub(super) unsafe fn decode_pow2_values_bytes<Out, F: Fn(u64) -> Out>(
    syms: &[u8],
    raw: &[u8],
    mut bit_pos: usize,
    dst: &mut [MaybeUninit<Out>],
    map_out: F,
) -> usize {
    debug_assert_eq!(syms.len(), dst.len());
    // SAFETY: the tables hold 64 bytes each.
    let (e_lut, l_lut) = unsafe {
        (
            _mm512_loadu_si512(POW2_LUTS64.0.as_ptr().cast()),
            _mm512_loadu_si512(POW2_LUTS64.1.as_ptr().cast()),
        )
    };
    let c32 = _mm512_set1_epi32(32);
    let mask_e0 = _mm512_set1_epi8(0xE0u8 as i8);
    let seven = _mm512_set1_epi32(7);
    // Within each 128-bit lane, dword `d` broadcasts its byte `4 * d`.
    let bcast = _mm512_set4_epi32(0x0C0C_0C0C, 0x0808_0808, 0x0404_0404, 0);
    let ramp = _mm512_set1_epi32(0x0302_0100);
    // Dword `d` of `spread[g]` takes byte `16 * g + d`; `DWORD_LOW_BYTES` zeroes the other bytes.
    let spread = [
        _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
        _mm512_set_epi32(
            31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16,
        ),
        _mm512_set_epi32(
            47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32,
        ),
        _mm512_set_epi32(
            63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48,
        ),
    ];
    let count = syms.len();
    let out = dst.as_mut_ptr();
    let mut start = 0usize;
    while start < count {
        let valid = (count - start).min(64);
        // SAFETY: the masked load reads `syms[start..start + valid]`.
        let sym_vec =
            unsafe { _mm512_maskz_loadu_epi8(low_mask(valid), syms.as_ptr().add(start).cast()) };
        if _mm512_test_epi8_mask(sym_vec, mask_e0) == 0 {
            for j in 0..valid {
                // SAFETY: `start + valid <= count == dst.len()` and `syms[start + j] < 32`.
                unsafe {
                    let s = *syms.as_ptr().add(start + j);
                    (*out.add(start + j)).write(map_out(u64::from(s)));
                }
            }
            start += valid;
            continue;
        }
        let ebits = _mm512_permutexvar_epi8(sym_vec, e_lut);
        let lead = _mm512_permutexvar_epi8(sym_vec, l_lut);
        // Inclusive byte prefix sums within each 16-symbol lane; at most `16 * 15` each.
        let mut incl = _mm512_add_epi8(ebits, _mm512_bslli_epi128::<1>(ebits));
        incl = _mm512_add_epi8(incl, _mm512_bslli_epi128::<2>(incl));
        incl = _mm512_add_epi8(incl, _mm512_bslli_epi128::<4>(incl));
        incl = _mm512_add_epi8(incl, _mm512_bslli_epi128::<8>(incl));
        let excl = _mm512_sub_epi8(incl, ebits);
        // Byte `k` of `lane_bits` sums the widths of symbols `8 * k..8 * k + 8` (at most 120).
        // Summing in registers keeps a store-forwarding stall off the `bit_pos` chain.
        let mut lane_bits = _mm_cvtsi128_si64(_mm512_cvtepi64_epi8(_mm512_sad_epu8(
            ebits,
            _mm512_setzero_si512(),
        ))) as u64;
        for (g, &idx_g) in spread.iter().enumerate() {
            if 16 * g >= valid {
                break;
            }
            let rel = _mm512_add_epi32(
                _mm512_maskz_permutexvar_epi8(DWORD_LOW_BYTES, idx_g, excl),
                _mm512_set1_epi32((bit_pos & 7) as i32),
            );
            let e32 = _mm512_maskz_permutexvar_epi8(DWORD_LOW_BYTES, idx_g, ebits);
            let l32 = _mm512_maskz_permutexvar_epi8(DWORD_LOW_BYTES, idx_g, lead);
            // SAFETY: AVX-512 is enabled here; the load is masked to `raw`.
            let window = unsafe { raw_window(raw, bit_pos >> 3) };
            let idx = _mm512_add_epi8(
                _mm512_shuffle_epi8(_mm512_srli_epi32::<3>(rel), bcast),
                ramp,
            );
            let words = _mm512_permutexvar_epi8(idx, window);
            // Move the field to the top of the lane, then shift it in under the leading bits.
            let field = _mm512_sllv_epi32(
                words,
                _mm512_sub_epi32(_mm512_sub_epi32(c32, e32), _mm512_and_si512(rel, seven)),
            );
            let value = _mm512_shldv_epi32(l32, field, e32);
            // SAFETY: `start + 16 * g + min(16, valid - 16 * g) <= count == dst.len()`.
            unsafe {
                emit16(
                    value,
                    out.add(start + 16 * g),
                    (valid - 16 * g).min(16),
                    &map_out,
                );
            }
            bit_pos += ((lane_bits & 0xFF) + ((lane_bits >> 8) & 0xFF)) as usize;
            lane_bits >>= 16;
        }
        start += 64;
    }
    bit_pos
}

/// Writes `map_out` of the first `n` (at most 8) 64-bit lanes of `v` to `dst`.
///
/// # Safety
///
/// `dst` is valid for `n` writes.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn emit8<Out, F: Fn(u64) -> Out>(
    v: __m512i,
    dst: *mut MaybeUninit<Out>,
    n: usize,
    map_out: &F,
) {
    // SAFETY: `__m512i` and `[u64; 8]` have the same size and every bit pattern is valid.
    let lanes: [u64; 8] = unsafe { core::mem::transmute(v) };
    for (j, &lane) in lanes[..n].iter().enumerate() {
        // SAFETY: the caller guarantees `n` writes.
        unsafe { (*dst.add(j)).write(map_out(lane)) };
    }
}

/// One-pass AVX-512 `Pow2-Bin` decode in 32-bit lanes (16 symbols per step) for `max_ebits <= 25`,
/// writing directly through `map_out` into `dst` with no intermediate `u64` buffer and no separate
/// `sum_pow2_raw_bits` pass.
///
/// # Safety
///
/// `dst.len() == syms.len()`, and every symbol has at most [`NARROW_MAX_EBITS`] raw bits (other
/// symbols give wrong values). Raw loads are masked to `raw`.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2")]
pub(super) unsafe fn decode_pow2_values_narrow<Out, F: Fn(u64) -> Out>(
    syms: &[u8],
    raw: &[u8],
    mut bit_pos: usize,
    dst: &mut [MaybeUninit<Out>],
    map_out: F,
) -> usize {
    debug_assert_eq!(syms.len(), dst.len());
    let zero = _mm512_setzero_si512();
    let one = _mm512_set1_epi32(1);
    let two = _mm512_set1_epi32(2);
    let c24 = _mm512_set1_epi32(24);
    let c31 = _mm512_set1_epi32(31);
    let c32 = _mm512_set1_epi32(32);
    let seven = _mm512_set1_epi32(7);
    let mask_e0 = _mm_set1_epi8(0xE0u8 as i8);
    // Within each 128-bit lane, dword `d` broadcasts its byte `4 * d`.
    let bcast = _mm512_set4_epi32(0x0C0C_0C0C, 0x0808_0808, 0x0404_0404, 0);
    let ramp = _mm512_set1_epi32(0x0302_0100);
    let count = syms.len();
    let out = dst.as_mut_ptr();
    let mut start = 0usize;
    while start < count {
        let valid = (count - start).min(16);
        // SAFETY: the masked load reads `syms[start..start + valid]` and zeroes lanes `valid..16`.
        let packed = unsafe {
            _mm_maskz_loadu_epi8(low_mask(valid) as u16, syms.as_ptr().add(start).cast())
        };
        if _mm_test_epi8_mask(packed, mask_e0) == 0 {
            for j in 0..valid {
                // SAFETY: `start + valid <= count == dst.len()` and `syms[start + j] < 32`.
                unsafe {
                    let s = *syms.as_ptr().add(start + j);
                    (*out.add(start + j)).write(map_out(u64::from(s)));
                }
            }
            start += valid;
            continue;
        }
        let sym = _mm512_cvtepu8_epi32(packed);
        let big = _mm512_cmpgt_epu32_mask(sym, c31);
        let e32 = _mm512_maskz_srli_epi32::<1>(big, _mm512_sub_epi32(sym, c24));
        let mut incl = _mm512_add_epi32(e32, _mm512_alignr_epi32::<15>(e32, zero));
        incl = _mm512_add_epi32(incl, _mm512_alignr_epi32::<14>(incl, zero));
        incl = _mm512_add_epi32(incl, _mm512_alignr_epi32::<12>(incl, zero));
        incl = _mm512_add_epi32(incl, _mm512_alignr_epi32::<8>(incl, zero));
        let rel = _mm512_add_epi32(
            _mm512_sub_epi32(incl, e32),
            _mm512_set1_epi32((bit_pos & 7) as i32),
        );
        // SAFETY: AVX-512 is enabled here; the load is masked to `raw`.
        let window = unsafe { raw_window(raw, bit_pos >> 3) };
        let idx = _mm512_add_epi8(
            _mm512_shuffle_epi8(_mm512_srli_epi32::<3>(rel), bcast),
            ramp,
        );
        let words = _mm512_permutexvar_epi8(idx, window);
        let field = _mm512_sllv_epi32(
            words,
            _mm512_sub_epi32(_mm512_sub_epi32(c32, e32), _mm512_and_si512(rel, seven)),
        );
        let l32 =
            _mm512_mask_blend_epi32(big, sym, _mm512_add_epi32(two, _mm512_and_si512(sym, one)));
        let value = _mm512_shldv_epi32(l32, field, e32);
        // SAFETY: `start + valid <= count == dst.len()`.
        unsafe { emit16(value, out.add(start), valid, &map_out) };
        bit_pos += _mm_extract_epi32::<3>(_mm512_extracti32x4_epi32::<3>(incl)) as u32 as usize;
        start += 16;
    }
    bit_pos
}

/// One-pass AVX-512 `Pow2-Bin` decode in 64-bit lanes (8 symbols per step) for `max_ebits <= 57`,
/// writing directly through `map_out` into `dst` with no intermediate `u64` buffer and no separate
/// `sum_pow2_raw_bits` pass.
///
/// # Safety
///
/// `dst.len() == syms.len()`, and every symbol has at most [`super::WIDE_MAX_EBITS`] raw bits
/// (other symbols give wrong values). Raw loads are masked to `raw`.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2")]
pub(super) unsafe fn decode_pow2_values_wide<Out, F: Fn(u64) -> Out>(
    syms: &[u8],
    raw: &[u8],
    mut bit_pos: usize,
    dst: &mut [MaybeUninit<Out>],
    map_out: F,
) -> usize {
    debug_assert_eq!(syms.len(), dst.len());
    let zero = _mm512_setzero_si512();
    let one = _mm512_set1_epi64(1);
    let two = _mm512_set1_epi64(2);
    let c24 = _mm512_set1_epi64(24);
    let c31 = _mm512_set1_epi64(31);
    let c64 = _mm512_set1_epi64(64);
    let seven = _mm512_set1_epi64(7);
    let mask_e0 = _mm_set1_epi8(0xE0u8 as i8);
    // Byte `j` of qword lane `l` selects byte `8 * l`: the lane's start byte index.
    let bcast = _mm512_set_epi64(
        0x3838_3838_3838_3838,
        0x3030_3030_3030_3030,
        0x2828_2828_2828_2828,
        0x2020_2020_2020_2020,
        0x1818_1818_1818_1818,
        0x1010_1010_1010_1010,
        0x0808_0808_0808_0808,
        0,
    );
    let ramp = _mm512_set1_epi64(0x0706_0504_0302_0100);
    let count = syms.len();
    let out = dst.as_mut_ptr();
    let mut start = 0usize;
    while start < count {
        let valid = (count - start).min(8);
        // SAFETY: the masked load reads `syms[start..start + valid]` and zeroes lanes `valid..8`.
        let packed = unsafe {
            _mm_maskz_loadu_epi8(low_mask(valid) as u16, syms.as_ptr().add(start).cast())
        };
        if _mm_test_epi8_mask(packed, mask_e0) == 0 {
            for j in 0..valid {
                // SAFETY: `start + valid <= count == dst.len()` and `syms[start + j] < 32`.
                unsafe {
                    let s = *syms.as_ptr().add(start + j);
                    (*out.add(start + j)).write(map_out(u64::from(s)));
                }
            }
            start += valid;
            continue;
        }
        let sym = _mm512_cvtepu8_epi64(packed);
        let big = _mm512_cmpgt_epu64_mask(sym, c31);
        let e64 = _mm512_maskz_srli_epi64::<1>(big, _mm512_sub_epi64(sym, c24));
        let mut incl = _mm512_add_epi64(e64, _mm512_alignr_epi64::<7>(e64, zero));
        incl = _mm512_add_epi64(incl, _mm512_alignr_epi64::<6>(incl, zero));
        incl = _mm512_add_epi64(incl, _mm512_alignr_epi64::<4>(incl, zero));
        let rel = _mm512_add_epi64(
            _mm512_sub_epi64(incl, e64),
            _mm512_set1_epi64((bit_pos & 7) as i64),
        );
        // SAFETY: AVX-512 is enabled here; the load is masked to `raw`.
        let window = unsafe { raw_window(raw, bit_pos >> 3) };
        let idx = _mm512_add_epi8(
            _mm512_shuffle_epi8(_mm512_srli_epi64::<3>(rel), bcast),
            ramp,
        );
        let words = _mm512_permutexvar_epi8(idx, window);
        let field = _mm512_sllv_epi64(
            words,
            _mm512_sub_epi64(_mm512_sub_epi64(c64, e64), _mm512_and_si512(rel, seven)),
        );
        let l64 =
            _mm512_mask_blend_epi64(big, sym, _mm512_add_epi64(two, _mm512_and_si512(sym, one)));
        let value = _mm512_shldv_epi64(l64, field, e64);
        // SAFETY: `start + valid <= count == dst.len()`.
        unsafe { emit8(value, out.add(start), valid, &map_out) };
        bit_pos += _mm_extract_epi64::<1>(_mm512_extracti32x4_epi32::<3>(incl)) as usize;
        start += 8;
    }
    bit_pos
}
