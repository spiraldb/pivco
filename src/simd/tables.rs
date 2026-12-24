// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Lookup tables and byte-rANS helpers shared by the `x86_64` and NEON kernels.

use super::AlignedU8Table8;

#[repr(align(16))]
pub(in crate::simd) struct AlignedU8Table16(pub(in crate::simd) [[u8; 16]; 256]);

#[repr(align(32))]
pub(in crate::simd) struct AlignedU8Table32(pub(in crate::simd) [[u8; 32]; 256]);

/// Low-half `p16rev` partition shuffle table (`0..8` packed from both ends of a 16-byte lane).
pub(in crate::simd) static P16REV_TABA: AlignedU8Table16 = build_p16rev_taba();

/// High-half `p16rev` partition shuffle table (`8..16` packed around the middle of a 32-byte row).
pub(in crate::simd) static P16REV_TABB0: AlignedU8Table32 = build_p16rev_tabb0();

/// Compresses the indices `0..8` where `(mask >> j) & 1 == 0` (left partition).
pub(in crate::simd) static COMPRESS_LEFT_TAB: AlignedU8Table8 = build_compress_tab(false);

/// Compresses the indices `0..8` where `(mask >> j) & 1 == 1` (right partition).
pub(in crate::simd) static COMPRESS_RIGHT_TAB: AlignedU8Table8 = build_compress_tab(true);

/// Shuffle of an 8-byte group from the next 8 literals: the rank of each set bit of the mask, or
/// `0xFF` where the bit is clear.
pub(in crate::simd) static EXPAND_FILL_TAB: AlignedU8Table8 = build_expand_tab(false);

/// As [`EXPAND_FILL_TAB`], from the literal before the group and the next 8: a clear bit takes the
/// last literal at or before it.
pub(in crate::simd) static EXPAND_REPEAT_TAB: AlignedU8Table8 = build_expand_tab(true);

const fn build_expand_tab(repeat: bool) -> AlignedU8Table8 {
    let mut tab = [[0u8; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut rank = 0u8;
        let mut k = 0usize;
        while k < 8 {
            let set = (mask >> k) & 1 != 0;
            rank += set as u8;
            tab[mask][k] = if repeat {
                rank
            } else if set {
                rank - 1
            } else {
                0xFF
            };
            k += 1;
        }
        mask += 1;
    }
    AlignedU8Table8(tab)
}

const fn build_p16rev_taba() -> AlignedU8Table16 {
    let mut tab = [[0u8; 16]; 256];
    let mut m0 = 0usize;
    while m0 < 256 {
        let mut lp = 0usize;
        let mut rp = 15usize;
        let mut k = 0usize;
        while k < 8 {
            if ((m0 >> k) & 1) != 0 {
                tab[m0][rp] = k as u8;
                rp = rp.wrapping_sub(1);
            } else {
                tab[m0][lp] = k as u8;
                lp += 1;
            }
            k += 1;
        }
        m0 += 1;
    }
    AlignedU8Table16(tab)
}

const fn build_p16rev_tabb0() -> AlignedU8Table32 {
    let mut tab = [[0u8; 32]; 256];
    let mut m1 = 0usize;
    while m1 < 256 {
        let mut lp = 8usize;
        let mut rp = 15usize;
        let mut k = 0usize;
        while k < 8 {
            if ((m1 >> k) & 1) != 0 {
                tab[m1][rp] = (8 + k) as u8;
                rp = rp.wrapping_sub(1);
            } else {
                tab[m1][lp] = (8 + k) as u8;
                lp += 1;
            }
            k += 1;
        }
        m1 += 1;
    }
    AlignedU8Table32(tab)
}

const fn build_compress_tab(want_one: bool) -> AlignedU8Table8 {
    let mut tab = [[0u8; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut out_idx = 0usize;
        let mut bit = 0usize;
        while bit < 8 {
            let is_one = ((mask >> bit) & 1) != 0;
            if is_one == want_one {
                tab[mask][out_idx] = bit as u8;
                out_idx += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    AlignedU8Table8(tab)
}

/// 32-bit reciprocal `(mul32, shift)` with `s / freq == (s * mul32) >> shift` for every byte-rANS
/// state `s < x_max`.
pub(in crate::simd) fn recip32(freq: u32) -> (u32, u32) {
    if freq.is_power_of_two() {
        (1u32 << 31, 31 + freq.trailing_zeros())
    } else {
        let l = 32 - (freq - 1).leading_zeros();
        ((((1u64 << (31 + l)) / u64::from(freq)) + 1) as u32, 31 + l)
    }
}

/// Reserves room for one word per lane per stripe plus a 16-word store overhang, runs `encode`
/// on it and keeps the words it reports written.
///
/// # Safety
/// `encode` writes only inside that room and initializes the words it reports.
#[inline]
pub(in crate::simd) unsafe fn run_rans_encode(
    bm_len: usize,
    emitted_rev: &mut alloc::vec::Vec<u16>,
    encode: impl FnOnce(*mut u16) -> usize,
) -> bool {
    let n_stripes = bm_len.div_ceil(32);
    emitted_rev.reserve(n_stripes * 32 + 16);
    let base = emitted_rev.len();
    // SAFETY: `emitted_rev` has room for `n_stripes * 32 + 16` words after `base`, and `encode`
    // initializes `written` words.
    unsafe {
        let written = encode(emitted_rev.as_mut_ptr().add(base));
        emitted_rev.set_len(base + written);
    }
    true
}

/// The words a byte-rANS decode kernel read, or an error when it ran out of them.
pub(in crate::simd) fn rans_words_read(read: Option<usize>) -> crate::error::Result<usize> {
    read.ok_or_else(|| {
        crate::error::pivco_err!("Truncated PIVCO byte-rANS renormalization word stream")
    })
}

#[cfg(test)]
mod tests {
    /// `recip32` matches exact integer division `s / freq` across all 16 static Bernoulli tables
    /// at every boundary state `s < x_max`.
    #[test]
    fn recip32_divides_exactly() {
        use crate::bitmap_rans::BM_RANS_L;
        use crate::bitmap_rans::static_enc_model;

        for table_idx in 0..16usize {
            let (x_max, freq, _) = static_enc_model(table_idx);
            for (sym, (&x_max, &freq)) in x_max.iter().zip(&freq).enumerate() {
                let (mul32, rshift) = super::recip32(freq);
                for s in [
                    0u32,
                    1,
                    freq.saturating_sub(1),
                    freq,
                    freq + 1,
                    BM_RANS_L,
                    x_max - freq,
                    x_max - 1,
                ] {
                    if s < x_max {
                        let got = ((u64::from(s) * u64::from(mul32)) >> rshift) as u32;
                        assert_eq!(
                            got,
                            s / freq,
                            "table={table_idx} sym={sym} freq={freq} s={s}"
                        );
                    }
                }
            }
        }
    }
}
