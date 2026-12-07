// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! `Pow2-Bin + Raw-Bits` outer value bijection (`150` bounded symbols + trailing raw bits).
//!
//! Maps every `u64` value bijectively to `(sym, ebits, raw)`:
//! - `0..32` -> `sym = u`, `ebits = 0`, `raw = 0`
//! - `>= 32` -> `k = floor(log2(u))`, `ebits = k - 1`, two MSBs select even/odd symbol in
//!   `32..150`, and the low `ebits` bits form the verbatim `raw` tail.

#![expect(clippy::cast_possible_truncation)]

/// Maximum `Pow2-Bin` alphabet size (`0..=149`).
pub const MAX_SYMS: usize = 150;

/// Base unsigned value for each symbol `0..150` in the `Pow2-Bin + Raw-Bits` bijection.
pub(crate) static BASE_TABLE: [u64; MAX_SYMS] = build_base_table();

/// Number of verbatim trailing raw bits (`0` or `4..=62`) for each symbol `0..150`.
pub static EBITS_TABLE: [u8; MAX_SYMS] = build_ebits_table();

const fn build_base_table() -> [u64; MAX_SYMS] {
    let mut table = [0u64; MAX_SYMS];
    let mut sym = 0usize;
    while sym < 32 {
        table[sym] = sym as u64;
        sym += 1;
    }
    while sym < MAX_SYMS {
        let rel = (sym - 32) as u8;
        let k = 5 + (rel >> 1);
        let ebits = k - 1;
        let msb2 = 2 + (rel & 1);
        table[sym] = (msb2 as u64) << ebits;
        sym += 1;
    }
    table
}

const fn build_ebits_table() -> [u8; MAX_SYMS] {
    let mut table = [0u8; MAX_SYMS];
    let mut sym = 32usize;
    while sym < MAX_SYMS {
        let rel = (sym - 32) as u8;
        let k = 5 + (rel >> 1);
        table[sym] = k - 1;
        sym += 1;
    }
    table
}

/// Raw bit count of `sym`, equal to `EBITS_TABLE[sym]` for `sym < MAX_SYMS`, computed without a
/// table lookup so that loops over symbols vectorize. The AVX2 value kernel uses the same formula,
/// which keeps its bit offsets in step with the scalar sums that bound them.
#[inline]
#[must_use]
pub(crate) const fn raw_bits_of(sym: u8) -> u8 {
    if sym >= 32 { (sym - 24) >> 1 } else { 0 }
}

/// Sums [`raw_bits_of`] over `syms`, which hold at most one block of symbols.
#[inline]
#[must_use]
pub(crate) fn sum_raw_bits(syms: &[u8]) -> usize {
    // A block holds at most `2^13` symbols of at most `115` bits, so `u32` cannot overflow.
    debug_assert!(syms.len() <= 1 << 16);
    syms.iter().map(|&s| u32::from(raw_bits_of(s))).sum::<u32>() as usize
}

/// Decomposes `u` into `(sym, ebits, raw)` under the `Pow2-Bin + Raw-Bits` bijection.
#[inline]
#[must_use]
pub const fn encode_pow2_bin(u: u64) -> (u8, u8, u64) {
    let ebits_hi = 62 - (u | 32).leading_zeros() as u8;
    let sym_hi = ((u >> ebits_hi) as u8) + (ebits_hi << 1) + 22;
    let small = u < 32;
    let sym = if small { u as u8 } else { sym_hi };
    let ebits = if small { 0 } else { ebits_hi };
    let raw = u & ((1u64 << ebits) - 1);
    (sym, ebits, raw)
}

/// Returns `(sym as usize, ebits)` for `u` without masking `raw`, used by fast histogram estimators.
#[inline]
#[must_use]
pub const fn pow2_sym_and_ebits(u: u64) -> (usize, u8) {
    let ebits_hi = 62 - (u | 32).leading_zeros() as u8;
    let sym_hi = ((u >> ebits_hi) as usize) + ((ebits_hi as usize) << 1) + 22;
    let small = u < 32;
    let sym = if small { u as usize } else { sym_hi };
    let ebits = if small { 0 } else { ebits_hi };
    (sym, ebits)
}

/// Returns the largest `u64` value representable by `Pow2-Bin` symbol `sym` (`0..150`).
#[inline]
#[must_use]
pub const fn sym_max_value(sym: u8) -> u64 {
    let idx = sym as usize;
    let eb = EBITS_TABLE[idx];
    let mask = if eb == 0 { 0 } else { (1u64 << eb) - 1 };
    BASE_TABLE[idx] | mask
}

/// Returns the maximum non-negative integer value representable by an integer of `bit_width` bits
/// (`8`, `16`, `32`, or `64`) and signedness `is_signed`, or `None` for unsupported widths.
#[inline]
#[must_use]
pub const fn max_nonneg_u64(bit_width: u8, is_signed: bool) -> Option<u64> {
    match (bit_width, is_signed) {
        (8, false) => Some(u8::MAX as u64),
        (16, false) => Some(u16::MAX as u64),
        (32, false) => Some(u32::MAX as u64),
        (64, false) => Some(u64::MAX),
        (8, true) => Some(i8::MAX as u64),
        (16, true) => Some(i16::MAX as u64),
        (32, true) => Some(i32::MAX as u64),
        (64, true) => Some(i64::MAX as u64),
        _ => None,
    }
}
