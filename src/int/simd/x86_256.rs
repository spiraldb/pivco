// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! `x86_64` AVX2 `Pow2-Bin` value kernels.

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use core::arch::x86_64::_mm_cvtsi32_si128;
use core::arch::x86_64::_mm256_add_epi64;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_andnot_si256;
use core::arch::x86_64::_mm256_cmpeq_epi8;
use core::arch::x86_64::_mm256_cmpgt_epi64;
use core::arch::x86_64::_mm256_cvtepu8_epi64;
use core::arch::x86_64::_mm256_extract_epi64;
use core::arch::x86_64::_mm256_loadu_si256;
use core::arch::x86_64::_mm256_mask_i64gather_epi64;
use core::arch::x86_64::_mm256_max_epu8;
use core::arch::x86_64::_mm256_or_si256;
use core::arch::x86_64::_mm256_permute4x64_epi64;
use core::arch::x86_64::_mm256_sad_epu8;
use core::arch::x86_64::_mm256_set1_epi8;
use core::arch::x86_64::_mm256_set1_epi64x;
use core::arch::x86_64::_mm256_setr_epi64x;
use core::arch::x86_64::_mm256_setzero_si256;
use core::arch::x86_64::_mm256_slli_si256;
use core::arch::x86_64::_mm256_sllv_epi64;
use core::arch::x86_64::_mm256_srli_epi16;
use core::arch::x86_64::_mm256_srli_epi64;
use core::arch::x86_64::_mm256_srlv_epi64;
use core::arch::x86_64::_mm256_storeu_si256;
use core::arch::x86_64::_mm256_sub_epi64;
use core::arch::x86_64::_mm256_subs_epu8;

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
