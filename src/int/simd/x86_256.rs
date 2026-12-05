// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! `x86_64` AVX2 `Pow2-Bin` value kernels.

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use core::arch::x86_64::__m256i;
use core::arch::x86_64::_mm_cvtsi32_si128;
use core::arch::x86_64::_mm_extract_epi32;
use core::arch::x86_64::_mm_loadl_epi64;
use core::arch::x86_64::_mm_loadu_si128;
use core::arch::x86_64::_mm_min_epu8;
use core::arch::x86_64::_mm_set1_epi8;
use core::arch::x86_64::_mm256_add_epi8;
use core::arch::x86_64::_mm256_add_epi32;
use core::arch::x86_64::_mm256_add_epi64;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_andnot_si256;
use core::arch::x86_64::_mm256_broadcastsi128_si256;
use core::arch::x86_64::_mm256_cmpeq_epi8;
use core::arch::x86_64::_mm256_cmpgt_epi32;
use core::arch::x86_64::_mm256_cmpgt_epi64;
use core::arch::x86_64::_mm256_cvtepu8_epi32;
use core::arch::x86_64::_mm256_cvtepu8_epi64;
use core::arch::x86_64::_mm256_extract_epi64;
use core::arch::x86_64::_mm256_extracti128_si256;
use core::arch::x86_64::_mm256_loadu_si256;
use core::arch::x86_64::_mm256_mask_i64gather_epi64;
use core::arch::x86_64::_mm256_max_epu8;
use core::arch::x86_64::_mm256_or_si256;
use core::arch::x86_64::_mm256_permute2x128_si256;
use core::arch::x86_64::_mm256_permute4x64_epi64;
use core::arch::x86_64::_mm256_sad_epu8;
use core::arch::x86_64::_mm256_set1_epi8;
use core::arch::x86_64::_mm256_set1_epi32;
use core::arch::x86_64::_mm256_set1_epi64x;
use core::arch::x86_64::_mm256_setr_epi8;
use core::arch::x86_64::_mm256_setr_epi64x;
use core::arch::x86_64::_mm256_setzero_si256;
use core::arch::x86_64::_mm256_shuffle_epi8;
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
use core::mem::MaybeUninit;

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

/// Largest raw width [`decode_pow2_values_wide`] handles: `(bit_pos & 7) + 57 <= 64` fits inside
/// one 8-byte `u64` gather lane, and 4 lanes span at most `((7 + 3 * 57) >> 3) + 8 = 30 <= 32`
/// bytes.
pub(super) const WIDE_MAX_EBITS: u8 = 57;

/// Largest symbol with `raw_bits_of(sym) <= WIDE_MAX_EBITS` (`(139 - 24) >> 1 == 57`).
const WIDE_MAX_SYM: u8 = 139;

/// One-pass 4-lane AVX2 `Pow2-Bin` decoder (`max_ebits <= 57`), writing directly into `dst`
/// through `map_out` without a prior `sum_pow2_raw_bits` pass or intermediate `[u64]` staging
/// buffer. Returns the bit position after the last field.
///
/// # Safety
///
/// Requires `AVX2`; `dst.len() == syms.len()`. Symbols with more than [`WIDE_MAX_EBITS`] raw bits
/// are clamped to [`WIDE_MAX_SYM`] so raw loads never leave `raw`.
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

    let count = syms.len();
    let out_ptr = dst.as_mut_ptr();
    let mut carry = _mm256_set1_epi64x(bit_pos as i64);
    let mut i = 0usize;

    while i + 4 <= count && (bit_pos >> 3) + 32 <= raw.len() {
        // SAFETY: `i + 4 <= count == syms.len()`.
        let packed = unsafe { syms.as_ptr().add(i).cast::<i32>().read_unaligned() };
        let clamped = _mm_min_epu8(_mm_cvtsi32_si128(packed), max_sym);
        let sym = _mm256_cvtepu8_epi64(clamped);

        let big = _mm256_sub_epi64(
            zero,
            _mm256_srli_epi64::<8>(_mm256_add_epi64(sym, big_bias)),
        );
        let ebits = _mm256_and_si256(big, _mm256_srli_epi64::<1>(_mm256_sub_epi64(sym, c24)));

        let pairs = _mm256_add_epi64(ebits, _mm256_slli_si256::<8>(ebits));
        let incl = _mm256_add_epi64(
            pairs,
            _mm256_and_si256(_mm256_permute4x64_epi64::<0x50>(pairs), high_half),
        );
        let offsets = _mm256_add_epi64(carry, _mm256_sub_epi64(incl, ebits));
        carry = _mm256_add_epi64(carry, _mm256_permute4x64_epi64::<0xFF>(incl));
        bit_pos = _mm256_extract_epi64::<0>(carry) as usize;

        // SAFETY: clamping `sym <= 139` bounds `ebits <= 57`, so all 4 byte offsets satisfy
        // `(offsets[k] >> 3) + 8 <= (bit_pos_before >> 3) + 30 <= raw.len()`.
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
        let leading = _mm256_or_si256(
            _mm256_and_si256(big, _mm256_add_epi64(two, _mm256_and_si256(sym, one))),
            _mm256_andnot_si256(big, sym),
        );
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

    while i < count {
        let sym = syms[i].min(WIDE_MAX_SYM);
        let eb = raw_bits_of(sym);
        let val = if eb == 0 {
            u64::from(sym)
        } else {
            let byte_idx = bit_pos >> 3;
            let word = if byte_idx + 8 <= raw.len() {
                // SAFETY: `byte_idx + 8 <= raw.len()`.
                unsafe { raw.as_ptr().add(byte_idx).cast::<u64>().read_unaligned() }.to_le()
            } else if byte_idx < raw.len() {
                let mut buf = [0u8; 8];
                let avail = raw.len() - byte_idx;
                buf[..avail].copy_from_slice(&raw[byte_idx..]);
                u64::from_le_bytes(buf)
            } else {
                0
            };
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

/// Largest raw width [`decode_pow2_values_bytes`] handles: 8 fields of at most 15 bits plus a
/// 7-bit initial offset stay within `7 + 8 * 15 = 127 < 128` bits (one 16-byte raw window).
pub(super) const BYTE_MAX_EBITS: u8 = 15;

/// Writes `map_out` of the first `n` (at most 8) 32-bit lanes of `v` to `dst`.
///
/// # Safety
///
/// `dst` is valid for `n` writes.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn emit8<Out, F: Fn(u64) -> Out>(
    v: __m256i,
    dst: *mut MaybeUninit<Out>,
    n: usize,
    map_out: &F,
) {
    // SAFETY: `__m256i` and `[u32; 8]` have the same size and every bit pattern is valid.
    let lanes: [u32; 8] = unsafe { core::mem::transmute(v) };
    if n == 8 {
        for (j, &lane) in lanes.iter().enumerate() {
            // SAFETY: the caller guarantees 8 writes.
            unsafe { (*dst.add(j)).write(map_out(u64::from(lane))) };
        }
    } else {
        for (j, &lane) in lanes[..n].iter().enumerate() {
            // SAFETY: the caller guarantees `n` writes.
            unsafe { (*dst.add(j)).write(map_out(u64::from(lane))) };
        }
    }
}

/// Rebuilds the `Pow2-Bin` values of `syms` into `dst` through `map_out`, 8 symbols per step,
/// using a single 16-byte raw window and `VPSHUFB` extraction (zero gathers). Returns the bit
/// position after the last field.
///
/// # Safety
///
/// Requires `AVX2`; `dst.len() == syms.len()`, and every symbol has at most [`BYTE_MAX_EBITS`] raw
/// bits (other symbols give wrong values, but remain memory-safe). Raw loads never leave `raw`.
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn decode_pow2_values_bytes<Out, F: Fn(u64) -> Out>(
    syms: &[u8],
    raw: &[u8],
    mut bit_pos: usize,
    dst: &mut [MaybeUninit<Out>],
    map_out: F,
) -> usize {
    debug_assert_eq!(syms.len(), dst.len());
    let one = _mm256_set1_epi32(1);
    let two = _mm256_set1_epi32(2);
    let c24 = _mm256_set1_epi32(24);
    let c31 = _mm256_set1_epi32(31);
    let seven = _mm256_set1_epi32(7);
    let bcast = _mm256_setr_epi8(
        0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12, 0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12,
        12, 12, 12,
    );
    let ramp = _mm256_set1_epi32(0x0302_0100);

    let count = syms.len();
    let out = dst.as_mut_ptr();
    let mut start = 0usize;
    while start < count {
        let valid = (count - start).min(8);
        let packed8 = if valid == 8 {
            // SAFETY: `start + 8 <= count == syms.len()`.
            unsafe { _mm_loadl_epi64(syms.as_ptr().add(start).cast()) }
        } else {
            let mut tmp = [0u8; 8];
            tmp[..valid].copy_from_slice(&syms[start..start + valid]);
            // SAFETY: `tmp` holds 8 bytes.
            unsafe { _mm_loadl_epi64(tmp.as_ptr().cast()) }
        };
        let sym = _mm256_cvtepu8_epi32(packed8);
        let big = _mm256_cmpgt_epi32(sym, c31);
        let ebits = _mm256_and_si256(big, _mm256_srli_epi32::<1>(_mm256_sub_epi32(sym, c24)));
        let leading = _mm256_or_si256(
            _mm256_and_si256(big, _mm256_add_epi32(two, _mm256_and_si256(sym, one))),
            _mm256_andnot_si256(big, sym),
        );

        // 8-lane inclusive prefix sum of `ebits`.
        let s1 = _mm256_add_epi32(ebits, _mm256_slli_si256::<4>(ebits));
        let s2 = _mm256_add_epi32(s1, _mm256_slli_si256::<8>(s1));
        let lo3 = _mm256_shuffle_epi32::<0xFF>(s2);
        let carry_hi = _mm256_permute2x128_si256::<0x08>(lo3, lo3);
        let incl = _mm256_add_epi32(s2, carry_hi);

        let rel = _mm256_add_epi32(
            _mm256_sub_epi32(incl, ebits),
            _mm256_set1_epi32((bit_pos & 7) as i32),
        );

        let byte_pos = bit_pos >> 3;
        let w16 = if byte_pos + 16 <= raw.len() {
            // SAFETY: `byte_pos + 16 <= raw.len()`.
            unsafe { _mm_loadu_si128(raw.as_ptr().add(byte_pos).cast()) }
        } else {
            let mut buf = [0u8; 16];
            let avail = raw.len().saturating_sub(byte_pos);
            if avail > 0 {
                buf[..avail].copy_from_slice(&raw[byte_pos..raw.len()]);
            }
            // SAFETY: `buf` holds 16 bytes.
            unsafe { _mm_loadu_si128(buf.as_ptr().cast()) }
        };
        let window = _mm256_broadcastsi128_si256(w16);
        let idx = _mm256_add_epi8(
            _mm256_shuffle_epi8(_mm256_srli_epi32::<3>(rel), bcast),
            ramp,
        );
        let words = _mm256_shuffle_epi8(window, idx);
        let aligned = _mm256_srlv_epi32(words, _mm256_and_si256(rel, seven));
        let tail = _mm256_and_si256(
            aligned,
            _mm256_sub_epi32(_mm256_sllv_epi32(one, ebits), one),
        );
        let value = _mm256_or_si256(_mm256_sllv_epi32(leading, ebits), tail);

        // SAFETY: `start + valid <= count == dst.len()`.
        unsafe { emit8(value, out.add(start), valid, &map_out) };
        let total_bits =
            _mm_extract_epi32::<3>(_mm256_extracti128_si256::<1>(incl)) as u32 as usize;
        bit_pos += total_bits;
        start += 8;
    }
    bit_pos
}
