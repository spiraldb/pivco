// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! SIMD dispatch for the `Pow2-Bin` value rebuild: `BASE[sym] | raw` from decoded symbols and the
//! verbatim `raw_bits` stream.

use core::mem::MaybeUninit;

#[cfg(target_arch = "x86_64")]
use crate::simd::x86;

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
mod neon;
#[cfg(target_arch = "x86_64")]
mod x86_256;
#[cfg(target_arch = "x86_64")]
mod x86_512;

/// Returns whether the SIMD values kernel masks its raw loads to the buffer, so callers need not
/// keep fields away from its end.
#[inline]
pub(crate) fn pow2_values_kernel_is_bounded() -> bool {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    {
        return x86::features().avx512;
    }
    #[allow(unreachable_code)]
    false
}

/// Returns whether [`reconstruct_pow2_values_prefix`] has a SIMD kernel on this CPU.
#[inline]
pub(crate) fn has_pow2_values_kernel() -> bool {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    {
        return x86::features().avx2;
    }
    #[allow(unreachable_code)]
    false
}

/// Reconstructs `Pow2-Bin` values for a prefix of `syms` with SIMD, returning `(done, bit_pos)`:
/// the number of values written to `out` and the bit position after them. The caller finishes
/// `syms[done..]` from `bit_pos` with the scalar reader.
///
/// Values are correct for symbols `< MAX_SYMS` with at most `57` raw bits; other symbols give
/// wrong values but stay memory safe.
///
/// # Safety
///
/// `out` must hold at least `syms.len()` values, and no symbol has more than `max_ebits` raw
/// bits. Unless [`pow2_values_kernel_is_bounded`] holds, every symbol that has raw bits must have
/// its raw field, at the offset that `bit_pos` plus the `raw_bits_of` sum of the symbols before it
/// gives, start at a bit offset `<= (raw.len() - 8) * 8`; symbols without raw bits load nothing.
#[inline]
pub(crate) unsafe fn reconstruct_pow2_values_prefix(
    max_ebits: u8,
    syms: &[u8],
    raw: &[u8],
    bit_pos: usize,
    out: &mut [u64],
) -> (usize, usize) {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        if max_ebits <= neon::WIDE_MAX_EBITS {
            let next = neon::reconstruct_pow2_values_neon(max_ebits, syms, raw, bit_pos, out);
            return (syms.len() / 16 * 16, next);
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 && max_ebits <= x86_512::NARROW_MAX_EBITS {
            // SAFETY: AVX-512 support was checked at runtime; the caller upholds the rest.
            let next =
                unsafe { x86_512::reconstruct_pow2_values_avx512_narrow(syms, raw, bit_pos, out) };
            return (syms.len() / 16 * 16, next);
        }
        if feats.avx512 {
            // SAFETY: AVX-512 support was checked at runtime; the caller upholds the rest.
            let next = unsafe { x86_512::reconstruct_pow2_values_avx512(syms, raw, bit_pos, out) };
            return (syms.len() / 8 * 8, next);
        }
        if feats.avx2 {
            // SAFETY: AVX2 support was checked at runtime; the caller upholds the rest.
            let next = unsafe { x86_256::reconstruct_pow2_values_avx2(syms, raw, bit_pos, out) };
            return (syms.len() / 4 * 4, next);
        }
    }
    let _ = (max_ebits, syms, raw, out);
    (0, bit_pos)
}

/// Rebuilds the `Pow2-Bin` values of all of `syms` into `dst` through `map_out` in one pass,
/// when this CPU has a kernel for raw fields of up to `max_ebits` bits. Returns the bit position
/// after the last field, or `None` without writing anything when there is no such kernel.
///
/// Values are correct when no symbol has more than `max_ebits` raw bits; otherwise they are wrong
/// but memory safe. Raw loads never leave `raw`.
#[inline]
pub(crate) fn decode_pow2_values_into<Out, F: Fn(u64) -> Out>(
    max_ebits: u8,
    syms: &[u8],
    raw: &[u8],
    bit_pos: usize,
    dst: &mut [MaybeUninit<Out>],
    map_out: F,
) -> Option<usize> {
    assert_eq!(syms.len(), dst.len());
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        {
            if max_ebits <= neon::BYTE_MAX_EBITS {
                // SAFETY: `cfg` guarantees little-endian NEON and `dst` matches `syms`.
                return Some(unsafe {
                    neon::decode_pow2_values_bytes(syms, raw, bit_pos, dst, map_out)
                });
            }
            if max_ebits <= neon::U32_MAX_EBITS {
                // SAFETY: `cfg` guarantees little-endian NEON and `dst` matches `syms`.
                return Some(unsafe {
                    neon::decode_pow2_values_u32(syms, raw, bit_pos, dst, map_out)
                });
            }
            if max_ebits <= neon::WIDE_MAX_EBITS {
                return Some(neon::decode_pow2_values_wide(
                    syms, raw, bit_pos, dst, map_out,
                ));
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 && max_ebits <= x86_512::BYTE_MAX_EBITS {
            // SAFETY: AVX-512 support was checked at runtime and `dst` matches `syms`.
            return Some(unsafe {
                x86_512::decode_pow2_values_bytes(syms, raw, bit_pos, dst, map_out)
            });
        }
        if feats.avx2 && max_ebits <= x86_256::BYTE_MAX_EBITS {
            // SAFETY: AVX2 support was checked at runtime and `dst` matches `syms`.
            return Some(unsafe {
                x86_256::decode_pow2_values_bytes(syms, raw, bit_pos, dst, map_out)
            });
        }
        if feats.avx2 && !feats.avx512 && max_ebits <= x86_256::WIDE_MAX_EBITS {
            // SAFETY: AVX2 support was checked at runtime and `dst` matches `syms`.
            return Some(unsafe {
                x86_256::decode_pow2_values_wide(syms, raw, bit_pos, dst, map_out)
            });
        }
    }
    let _ = (max_ebits, syms, raw, bit_pos, dst, map_out);
    None
}

/// Sums the `Pow2-Bin` raw bit counts of `syms`, as [`super::pow2_bin::sum_raw_bits`] does.
#[inline]
pub(crate) fn sum_pow2_raw_bits(syms: &[u8]) -> usize {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        if syms.len() >= 16 {
            // SAFETY: `cfg` guarantees little-endian NEON.
            return unsafe { neon::sum_pow2_raw_bits_neon(syms) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if syms.len() >= 64 && x86::features().avx2 {
            // SAFETY: AVX2 support was checked at runtime.
            return unsafe { x86_256::sum_pow2_raw_bits_avx2(syms) };
        }
    }
    super::pow2_bin::sum_raw_bits(syms)
}
