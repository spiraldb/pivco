// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Lookup tables shared by the `x86_64` and NEON kernels.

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
