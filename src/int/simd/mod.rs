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
        if !feats.avx512 && max_ebits <= WIDE_MAX_EBITS {
            return Some(decode_pow2_values_wide(syms, raw, bit_pos, dst, map_out));
        }
    }
    let _ = (max_ebits, syms, raw, bit_pos, dst, map_out);
    None
}

/// Largest raw width [`decode_pow2_values_wide`] handles: `(bit_pos & 7) + 57 <= 64` fits inside
/// one unaligned 8-byte `u64` load.
#[cfg(target_arch = "x86_64")]
pub(super) const WIDE_MAX_EBITS: u8 = 57;

#[cfg(target_arch = "x86_64")]
#[expect(clippy::cast_possible_truncation)]
const fn pow2_wide_tables() -> ([u8; 256], [u64; 256], [u64; 256]) {
    let mut eb = [0u8; 256];
    let mut base = [0u64; 256];
    let mut mask = [0u64; 256];
    let mut s = 0usize;
    while s < 32 {
        base[s] = s as u64;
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
        mask[s] = (1u64 << clamped) - 1;
        if s < super::pow2_bin::MAX_SYMS {
            base[s] = ((2 + (s & 1)) as u64) << clamped;
        }
        s += 1;
    }
    (eb, base, mask)
}

#[cfg(target_arch = "x86_64")]
static POW2_WIDE256: ([u8; 256], [u64; 256], [u64; 256]) = pow2_wide_tables();

#[cfg(target_arch = "x86_64")]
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

/// Rebuilds `Pow2-Bin` values (`max_ebits <= 57`) 8 symbols per step with zero per-element bounds
/// checks using 256-entry `(ebits, base, mask)` tables and unaligned 64-bit loads.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
pub(super) fn decode_pow2_values_wide<Out, F: Fn(u64) -> Out>(
    syms: &[u8],
    raw: &[u8],
    mut bit_pos: usize,
    dst: &mut [MaybeUninit<Out>],
    map_out: F,
) -> usize {
    debug_assert_eq!(syms.len(), dst.len());
    let (eb256, base256, mask256) = &POW2_WIDE256;
    let count = syms.len();
    let sym_ptr = syms.as_ptr();
    let raw_ptr = raw.as_ptr();
    let out_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    // 8 fields of `<= 57` bits span at most `((7 + 7 * 57) >> 3) + 8 = 58 <= 64` bytes.
    while i + 8 <= count && (bit_pos >> 3) + 64 <= raw.len() {
        // SAFETY: `i + 8 <= count == dst.len()` and `(bit_pos >> 3) + 64 <= raw.len()`.
        unsafe {
            let s0 = usize::from(*sym_ptr.add(i));
            let s1 = usize::from(*sym_ptr.add(i + 1));
            let s2 = usize::from(*sym_ptr.add(i + 2));
            let s3 = usize::from(*sym_ptr.add(i + 3));
            let s4 = usize::from(*sym_ptr.add(i + 4));
            let s5 = usize::from(*sym_ptr.add(i + 5));
            let s6 = usize::from(*sym_ptr.add(i + 6));
            let s7 = usize::from(*sym_ptr.add(i + 7));

            let p0 = bit_pos;
            let p1 = p0 + usize::from(eb256[s0]);
            let p2 = p1 + usize::from(eb256[s1]);
            let p3 = p2 + usize::from(eb256[s2]);
            let p4 = p3 + usize::from(eb256[s3]);
            let p5 = p4 + usize::from(eb256[s4]);
            let p6 = p5 + usize::from(eb256[s5]);
            let p7 = p6 + usize::from(eb256[s6]);
            bit_pos = p7 + usize::from(eb256[s7]);

            let w0 = raw_ptr.add(p0 >> 3).cast::<u64>().read_unaligned().to_le();
            let w1 = raw_ptr.add(p1 >> 3).cast::<u64>().read_unaligned().to_le();
            let w2 = raw_ptr.add(p2 >> 3).cast::<u64>().read_unaligned().to_le();
            let w3 = raw_ptr.add(p3 >> 3).cast::<u64>().read_unaligned().to_le();
            let w4 = raw_ptr.add(p4 >> 3).cast::<u64>().read_unaligned().to_le();
            let w5 = raw_ptr.add(p5 >> 3).cast::<u64>().read_unaligned().to_le();
            let w6 = raw_ptr.add(p6 >> 3).cast::<u64>().read_unaligned().to_le();
            let w7 = raw_ptr.add(p7 >> 3).cast::<u64>().read_unaligned().to_le();

            (*out_ptr.add(i)).write(map_out(base256[s0] | ((w0 >> (p0 & 7)) & mask256[s0])));
            (*out_ptr.add(i + 1)).write(map_out(base256[s1] | ((w1 >> (p1 & 7)) & mask256[s1])));
            (*out_ptr.add(i + 2)).write(map_out(base256[s2] | ((w2 >> (p2 & 7)) & mask256[s2])));
            (*out_ptr.add(i + 3)).write(map_out(base256[s3] | ((w3 >> (p3 & 7)) & mask256[s3])));
            (*out_ptr.add(i + 4)).write(map_out(base256[s4] | ((w4 >> (p4 & 7)) & mask256[s4])));
            (*out_ptr.add(i + 5)).write(map_out(base256[s5] | ((w5 >> (p5 & 7)) & mask256[s5])));
            (*out_ptr.add(i + 6)).write(map_out(base256[s6] | ((w6 >> (p6 & 7)) & mask256[s6])));
            (*out_ptr.add(i + 7)).write(map_out(base256[s7] | ((w7 >> (p7 & 7)) & mask256[s7])));
        }
        i += 8;
    }

    while i < count {
        let s = usize::from(syms[i]);
        let eb = eb256[s];
        let word = if eb == 0 {
            0
        } else {
            read_raw_u64_clamped(raw, bit_pos >> 3)
        };
        let val = base256[s] | ((word >> (bit_pos & 7)) & mask256[s]);
        bit_pos += usize::from(eb);
        // SAFETY: `i < count == dst.len()`.
        unsafe { (*out_ptr.add(i)).write(map_out(val)) };
        i += 1;
    }
    bit_pos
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
