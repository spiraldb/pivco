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

/// Largest raw width handled by the 16-symbol byte-prefix-sum kernels (`max_ebits <= 15`):
/// 16 widths sum to at most `240` (`< 256`), and `(bit_pos & 7) + 15 <= 22` fits in a `u32` lane.
#[cfg(any(
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )
))]
const BYTE_MAX_EBITS: u8 = 15;

/// Largest raw width handled by the 64-bit-lane wide kernels (`max_ebits <= 57`):
/// `(bit_pos & 7) + 57 <= 64` fits inside one 8-byte `u64` load.
#[cfg(any(
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )
))]
const WIDE_MAX_EBITS: u8 = 57;

/// `Pow2-Bin` lookups for symbols below 64: raw width `e`, and the leading bits `l` such that a
/// value is `(l << e) | raw`.
#[cfg(any(
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )
))]
const fn pow2_luts64() -> ([u8; 64], [u8; 64]) {
    let mut e = [0u8; 64];
    let mut l = [0u8; 64];
    let mut s = 0usize;
    while s < 64 {
        if s >= 32 {
            e[s] = ((s - 24) >> 1) as u8;
            l[s] = (2 + (s & 1)) as u8;
        } else {
            l[s] = s as u8;
        }
        s += 1;
    }
    (e, l)
}

#[cfg(any(
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )
))]
static POW2_LUTS64: ([u8; 64], [u8; 64]) = pow2_luts64();

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct WideEntry {
    pub(super) base: u64,
    pub(super) mask: u64,
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
const fn pow2_wide_tables() -> ([u8; 256], [WideEntry; 256]) {
    let mut eb = [0u8; 256];
    let mut entries = [WideEntry { base: 0, mask: 0 }; 256];
    let mut s = 0usize;
    while s < 32 {
        entries[s].base = s as u64;
        s += 1;
    }
    while s < 256 {
        let raw_e = ((s - 24) >> 1) as u8;
        let clamped = if raw_e > WIDE_MAX_EBITS {
            WIDE_MAX_EBITS
        } else {
            raw_e
        };
        eb[s] = clamped;
        entries[s].mask = (1u64 << clamped) - 1;
        if s < super::pow2_bin::MAX_SYMS {
            entries[s].base = ((2 + (s & 1)) as u64) << clamped;
        }
        s += 1;
    }
    (eb, entries)
}

/// 256-entry `Pow2-Bin` wide decode tables (`eb` clamped to [`WIDE_MAX_EBITS`], plus paired
/// 16-byte aligned `(base, mask)` entries).
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
pub(super) static POW2_WIDE256: ([u8; 256], [WideEntry; 256]) = pow2_wide_tables();

/// Reads a little-endian `u64` from `raw[byte_idx..]`, zero-padding any bytes past `raw.len()`.
#[cfg(any(
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )
))]
#[inline]
fn read_raw_u64_clamped(raw: &[u8], byte_idx: usize) -> u64 {
    if byte_idx + 8 <= raw.len() {
        // SAFETY: `byte_idx + 8 <= raw.len()`.
        unsafe { raw.as_ptr().add(byte_idx).cast::<u64>().read_unaligned() }.to_le()
    } else if byte_idx < raw.len() {
        let mut buf = [0u8; 8];
        let avail = raw.len() - byte_idx;
        buf[..avail].copy_from_slice(&raw[byte_idx..]);
        u64::from_le_bytes(buf)
    } else {
        0
    }
}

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
        if max_ebits <= WIDE_MAX_EBITS {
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
        if max_ebits <= BYTE_MAX_EBITS {
            // SAFETY: `cfg` guarantees little-endian NEON and `dst` matches `syms`.
            return Some(unsafe {
                neon::decode_pow2_values_bytes(syms, raw, bit_pos, dst, map_out)
            });
        }
        if max_ebits <= WIDE_MAX_EBITS {
            return Some(neon::decode_pow2_values_wide(
                syms, raw, bit_pos, dst, map_out,
            ));
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            if max_ebits <= BYTE_MAX_EBITS {
                // SAFETY: AVX-512 support was checked at runtime and `dst` matches `syms`.
                return Some(unsafe {
                    x86_512::decode_pow2_values_bytes(syms, raw, bit_pos, dst, map_out)
                });
            }
            if max_ebits <= x86_512::NARROW_MAX_EBITS {
                // SAFETY: AVX-512 support was checked at runtime and `dst` matches `syms`.
                return Some(unsafe {
                    x86_512::decode_pow2_values_narrow(syms, raw, bit_pos, dst, map_out)
                });
            }
            if max_ebits <= WIDE_MAX_EBITS {
                // SAFETY: AVX-512 support was checked at runtime and `dst` matches `syms`.
                return Some(unsafe {
                    x86_512::decode_pow2_values_wide(syms, raw, bit_pos, dst, map_out)
                });
            }
        }
        if feats.avx2 {
            if max_ebits <= x86_512::NARROW_MAX_EBITS {
                // SAFETY: AVX2 support was checked at runtime and `dst` matches `syms`.
                return Some(unsafe {
                    x86_256::decode_pow2_values_narrow(syms, raw, bit_pos, dst, map_out)
                });
            }
            if max_ebits <= WIDE_MAX_EBITS {
                // SAFETY: AVX2 support was checked at runtime and `dst` matches `syms`.
                return Some(unsafe {
                    x86_256::decode_pow2_values_wide(syms, raw, bit_pos, dst, map_out)
                });
            }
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
