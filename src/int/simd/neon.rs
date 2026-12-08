// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! `aarch64` NEON `Pow2-Bin` value reconstruction and raw-bit summation kernels.
//!
//! Replaces scalar bit-by-bit extraction on ARM64 with bounded window loads and in-register `TBL`
//! byte gathers:
//! - [`decode_pow2_values_bytes`]: 16 values per step in 32-bit lanes (`max_ebits <= 15`), using
//!   `vqtbl4q_u8` symbol LUTs, byte-lane prefix sums, 16-wide `u8` offset math, and a 32-byte
//!   `vqtbl2q_u8` window gather (48-byte `vqtbl3q_u8` fallback for `step_bits > 224`).
//! - [`decode_pow2_values_wide`] / [`reconstruct_pow2_values_neon`]: 8-wide branchless 64-bit
//!   unaligned extraction (`max_ebits <= 57`) using a parallel prefix sum and paired `(base, mask)`
//!   table loads.
//! - [`sum_pow2_raw_bits_neon`]: 64 symbols per step via `vcgeq_u8 + vshrq_n_u8 + vpadalq_u8`.

#![expect(clippy::cast_possible_truncation)]

use core::arch::aarch64::uint8x16x2_t;
use core::arch::aarch64::uint8x16x3_t;
use core::arch::aarch64::uint8x16x4_t;
use core::arch::aarch64::vaddlvq_u16;
use core::arch::aarch64::vaddq_u8;
use core::arch::aarch64::vandq_u8;
use core::arch::aarch64::vandq_u32;
use core::arch::aarch64::vcgeq_u8;
use core::arch::aarch64::vdupq_n_u8;
use core::arch::aarch64::vdupq_n_u16;
use core::arch::aarch64::vdupq_n_u32;
use core::arch::aarch64::vextq_u8;
use core::arch::aarch64::vgetq_lane_u8;
use core::arch::aarch64::vld1q_u8;
use core::arch::aarch64::vmaxvq_u8;
use core::arch::aarch64::vnegq_s32;
use core::arch::aarch64::vorrq_u32;
use core::arch::aarch64::vpadalq_u8;
use core::arch::aarch64::vqtbl1q_u8;
use core::arch::aarch64::vqtbl2q_u8;
use core::arch::aarch64::vqtbl3q_u8;
use core::arch::aarch64::vqtbl4q_u8;
use core::arch::aarch64::vreinterpretq_s32_u32;
use core::arch::aarch64::vreinterpretq_u8_u32;
use core::arch::aarch64::vreinterpretq_u32_u8;
use core::arch::aarch64::vshlq_u32;
use core::arch::aarch64::vshrq_n_u8;
use core::arch::aarch64::vst1q_u32;
use core::arch::aarch64::vsubq_u8;
use core::arch::aarch64::vsubq_u32;
use core::mem::MaybeUninit;

use super::BYTE_MAX_EBITS;
use super::POW2_LUTS64;
use super::WIDE_MAX_EBITS;
use super::read_raw_u64_clamped;
use crate::int::pow2_bin::raw_bits_of;

static SPREAD_U8_TO_U32: [[u8; 16]; 4] = [
    [
        0, 0xFF, 0xFF, 0xFF, 1, 0xFF, 0xFF, 0xFF, 2, 0xFF, 0xFF, 0xFF, 3, 0xFF, 0xFF, 0xFF,
    ],
    [
        4, 0xFF, 0xFF, 0xFF, 5, 0xFF, 0xFF, 0xFF, 6, 0xFF, 0xFF, 0xFF, 7, 0xFF, 0xFF, 0xFF,
    ],
    [
        8, 0xFF, 0xFF, 0xFF, 9, 0xFF, 0xFF, 0xFF, 10, 0xFF, 0xFF, 0xFF, 11, 0xFF, 0xFF, 0xFF,
    ],
    [
        12, 0xFF, 0xFF, 0xFF, 13, 0xFF, 0xFF, 0xFF, 14, 0xFF, 0xFF, 0xFF, 15, 0xFF, 0xFF, 0xFF,
    ],
];

static BCAST_BYTE_GROUPS: [[u8; 16]; 4] = [
    [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
    [4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7],
    [8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11],
    [
        12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15,
    ],
];

#[target_feature(enable = "neon")]
#[inline]
unsafe fn load_raw_window32(raw: &[u8], byte_pos: usize) -> uint8x16x2_t {
    if byte_pos + 32 <= raw.len() {
        let p = unsafe { raw.as_ptr().add(byte_pos) };
        unsafe { uint8x16x2_t(vld1q_u8(p), vld1q_u8(p.add(16))) }
    } else {
        let mut buf = [0u8; 32];
        if byte_pos < raw.len() {
            let avail = (raw.len() - byte_pos).min(32);
            buf[..avail].copy_from_slice(&raw[byte_pos..byte_pos + avail]);
        }
        let p = buf.as_ptr();
        unsafe { uint8x16x2_t(vld1q_u8(p), vld1q_u8(p.add(16))) }
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn load_raw_window48(raw: &[u8], byte_pos: usize) -> uint8x16x3_t {
    if byte_pos + 48 <= raw.len() {
        let p = unsafe { raw.as_ptr().add(byte_pos) };
        unsafe { uint8x16x3_t(vld1q_u8(p), vld1q_u8(p.add(16)), vld1q_u8(p.add(32))) }
    } else {
        let mut buf = [0u8; 48];
        if byte_pos < raw.len() {
            let avail = (raw.len() - byte_pos).min(48);
            buf[..avail].copy_from_slice(&raw[byte_pos..byte_pos + avail]);
        }
        let p = buf.as_ptr();
        unsafe { uint8x16x3_t(vld1q_u8(p), vld1q_u8(p.add(16)), vld1q_u8(p.add(32))) }
    }
}

/// Rebuilds `Pow2-Bin` values (`max_ebits <= 15`) 16 symbols per step in 32-bit lanes and writes
/// them through `map_out` into `dst`. Raw loads are clamped to `raw`.
#[inline(never)]
#[target_feature(enable = "neon")]
pub(super) unsafe fn decode_pow2_values_bytes<Out, F: Fn(u64) -> Out>(
    syms: &[u8],
    raw: &[u8],
    mut bit_pos: usize,
    dst: &mut [MaybeUninit<Out>],
    map_out: F,
) -> usize {
    debug_assert_eq!(syms.len(), dst.len());
    let ep = POW2_LUTS64.0.as_ptr();
    let lp = POW2_LUTS64.1.as_ptr();
    // SAFETY: Each LUT holds 64 bytes (`4 * 16`), and the spread/broadcast tables hold 16 bytes.
    let (e_lut, l_lut, sp0, sp1, sp2, sp3, bg0, bg1, bg2, bg3) = unsafe {
        (
            uint8x16x4_t(
                vld1q_u8(ep),
                vld1q_u8(ep.add(16)),
                vld1q_u8(ep.add(32)),
                vld1q_u8(ep.add(48)),
            ),
            uint8x16x4_t(
                vld1q_u8(lp),
                vld1q_u8(lp.add(16)),
                vld1q_u8(lp.add(32)),
                vld1q_u8(lp.add(48)),
            ),
            vld1q_u8(SPREAD_U8_TO_U32[0].as_ptr()),
            vld1q_u8(SPREAD_U8_TO_U32[1].as_ptr()),
            vld1q_u8(SPREAD_U8_TO_U32[2].as_ptr()),
            vld1q_u8(SPREAD_U8_TO_U32[3].as_ptr()),
            vld1q_u8(BCAST_BYTE_GROUPS[0].as_ptr()),
            vld1q_u8(BCAST_BYTE_GROUPS[1].as_ptr()),
            vld1q_u8(BCAST_BYTE_GROUPS[2].as_ptr()),
            vld1q_u8(BCAST_BYTE_GROUPS[3].as_ptr()),
        )
    };
    let spreads = [sp0, sp1, sp2, sp3];
    let bcast_groups = [bg0, bg1, bg2, bg3];
    let zero8 = vdupq_n_u8(0);
    let seven8 = vdupq_n_u8(7);
    let one32 = vdupq_n_u32(1);
    let ramp = vreinterpretq_u8_u32(vdupq_n_u32(0x0302_0100));

    let count = syms.len();
    let out = dst.as_mut_ptr();
    let mut start = 0usize;

    while start + 16 <= count {
        // SAFETY: `start + 16 <= count`.
        let sym_vec = unsafe { vld1q_u8(syms.as_ptr().add(start)) };
        if vmaxvq_u8(sym_vec) < 32 {
            for j in 0..16 {
                // SAFETY: `start + 16 <= count == dst.len()` and `syms[start + j] < 32`.
                unsafe {
                    let s = *syms.as_ptr().add(start + j);
                    (*out.add(start + j)).write(map_out(u64::from(s)));
                }
            }
            start += 16;
            continue;
        }
        let ebits = vqtbl4q_u8(e_lut, sym_vec);
        let lead = vqtbl4q_u8(l_lut, sym_vec);
        let mut incl = vaddq_u8(ebits, vextq_u8::<15>(zero8, ebits));
        incl = vaddq_u8(incl, vextq_u8::<14>(zero8, incl));
        incl = vaddq_u8(incl, vextq_u8::<12>(zero8, incl));
        incl = vaddq_u8(incl, vextq_u8::<8>(zero8, incl));
        let excl = vsubq_u8(incl, ebits);

        let step_bits = usize::from(vgetq_lane_u8::<15>(incl));
        let cur_pos = bit_pos;
        bit_pos = cur_pos + step_bits;

        // `excl[i] <= 225`, so `rel8 <= 232 <= 255` never overflows `u8`.
        let rel8 = vaddq_u8(excl, vdupq_n_u8((cur_pos & 7) as u8));
        let byte8 = vshrq_n_u8::<3>(rel8);
        let boff8 = vandq_u8(rel8, seven8);
        let mut vals = [0u32; 16];

        // When `step_bits <= 224`, `rel8[15] <= 231` -> `byte8[15] <= 28`, so every 4-byte word
        // fits inside a 32-byte `vqtbl2q_u8` window.
        if step_bits <= 224 {
            // SAFETY: NEON is enabled; `load_raw_window32` bounds its reads to `raw`.
            let win = unsafe { load_raw_window32(raw, cur_pos >> 3) };
            for g in 0..4 {
                let sp = spreads[g];
                let e32 = vreinterpretq_u32_u8(vqtbl1q_u8(ebits, sp));
                let l32 = vreinterpretq_u32_u8(vqtbl1q_u8(lead, sp));
                let boff32 = vreinterpretq_u32_u8(vqtbl1q_u8(boff8, sp));
                let idx = vaddq_u8(vqtbl1q_u8(byte8, bcast_groups[g]), ramp);
                let words = vreinterpretq_u32_u8(vqtbl2q_u8(win, idx));
                let rshift = vnegq_s32(vreinterpretq_s32_u32(boff32));
                let eshift = vreinterpretq_s32_u32(e32);
                let aligned = vshlq_u32(words, rshift);
                let mask = vsubq_u32(vshlq_u32(one32, eshift), one32);
                let value = vorrq_u32(vshlq_u32(l32, eshift), vandq_u32(aligned, mask));
                // SAFETY: `vals` holds 16 `u32` elements.
                unsafe { vst1q_u32(vals.as_mut_ptr().add(4 * g), value) };
            }
        } else {
            // SAFETY: NEON is enabled; `load_raw_window48` bounds its reads to `raw`.
            let win = unsafe { load_raw_window48(raw, cur_pos >> 3) };
            for g in 0..4 {
                let sp = spreads[g];
                let e32 = vreinterpretq_u32_u8(vqtbl1q_u8(ebits, sp));
                let l32 = vreinterpretq_u32_u8(vqtbl1q_u8(lead, sp));
                let boff32 = vreinterpretq_u32_u8(vqtbl1q_u8(boff8, sp));
                let idx = vaddq_u8(vqtbl1q_u8(byte8, bcast_groups[g]), ramp);
                let words = vreinterpretq_u32_u8(vqtbl3q_u8(win, idx));
                let rshift = vnegq_s32(vreinterpretq_s32_u32(boff32));
                let eshift = vreinterpretq_s32_u32(e32);
                let aligned = vshlq_u32(words, rshift);
                let mask = vsubq_u32(vshlq_u32(one32, eshift), one32);
                let value = vorrq_u32(vshlq_u32(l32, eshift), vandq_u32(aligned, mask));
                // SAFETY: `vals` holds 16 `u32` elements.
                unsafe { vst1q_u32(vals.as_mut_ptr().add(4 * g), value) };
            }
        }

        for (j, &val) in vals.iter().enumerate() {
            // SAFETY: `start + 16 <= count == dst.len()`.
            unsafe { (*out.add(start + j)).write(map_out(u64::from(val))) };
        }
        start += 16;
    }

    if start < count {
        let valid = count - start;
        let mut pad = [0u8; 16];
        pad[..valid].copy_from_slice(&syms[start..count]);
        // SAFETY: `pad` is 16 bytes.
        let sym_vec = unsafe { vld1q_u8(pad.as_ptr()) };
        let ebits = vqtbl4q_u8(e_lut, sym_vec);
        let lead = vqtbl4q_u8(l_lut, sym_vec);
        let mut incl = vaddq_u8(ebits, vextq_u8::<15>(zero8, ebits));
        incl = vaddq_u8(incl, vextq_u8::<14>(zero8, incl));
        incl = vaddq_u8(incl, vextq_u8::<12>(zero8, incl));
        incl = vaddq_u8(incl, vextq_u8::<8>(zero8, incl));
        let excl = vsubq_u8(incl, ebits);

        // SAFETY: NEON is enabled; `load_raw_window48` bounds its reads to `raw`.
        let win = unsafe { load_raw_window48(raw, bit_pos >> 3) };
        let rel8 = vaddq_u8(excl, vdupq_n_u8((bit_pos & 7) as u8));
        let byte8 = vshrq_n_u8::<3>(rel8);
        let boff8 = vandq_u8(rel8, seven8);
        let mut vals = [0u32; 16];

        for g in 0..4 {
            if 4 * g >= valid {
                break;
            }
            let sp = spreads[g];
            let e32 = vreinterpretq_u32_u8(vqtbl1q_u8(ebits, sp));
            let l32 = vreinterpretq_u32_u8(vqtbl1q_u8(lead, sp));
            let boff32 = vreinterpretq_u32_u8(vqtbl1q_u8(boff8, sp));
            let idx = vaddq_u8(vqtbl1q_u8(byte8, bcast_groups[g]), ramp);
            let words = vreinterpretq_u32_u8(vqtbl3q_u8(win, idx));
            let rshift = vnegq_s32(vreinterpretq_s32_u32(boff32));
            let eshift = vreinterpretq_s32_u32(e32);
            let aligned = vshlq_u32(words, rshift);
            let mask = vsubq_u32(vshlq_u32(one32, eshift), one32);
            let value = vorrq_u32(vshlq_u32(l32, eshift), vandq_u32(aligned, mask));
            // SAFETY: `vals` holds 16 `u32` elements.
            unsafe { vst1q_u32(vals.as_mut_ptr().add(4 * g), value) };
        }

        for (j, &val) in vals[..valid].iter().enumerate() {
            // SAFETY: `start + valid == count == dst.len()`.
            unsafe { (*out.add(start + j)).write(map_out(u64::from(val))) };
        }
        bit_pos += usize::from(vgetq_lane_u8::<15>(incl));
    }
    bit_pos
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct WideEntry {
    base: u64,
    mask: u64,
}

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
        if s < crate::int::pow2_bin::MAX_SYMS {
            entries[s].base = ((2 + (s & 1)) as u64) << clamped;
        }
        s += 1;
    }
    (eb, entries)
}

static POW2_WIDE256: ([u8; 256], [WideEntry; 256]) = pow2_wide_tables();

/// Rebuilds `Pow2-Bin` values (`max_ebits <= 57`) 8 symbols per step with zero per-element bounds
/// checks using a parallel prefix sum, paired `(base, mask)` table loads, and unaligned 64-bit
/// raw reads.
#[inline(never)]
pub(super) fn decode_pow2_values_wide<Out, F: Fn(u64) -> Out>(
    syms: &[u8],
    raw: &[u8],
    mut bit_pos: usize,
    dst: &mut [MaybeUninit<Out>],
    map_out: F,
) -> usize {
    debug_assert_eq!(syms.len(), dst.len());
    let (eb256, entries) = &POW2_WIDE256;
    let count = syms.len();
    let sym_ptr = syms.as_ptr();
    let raw_ptr = raw.as_ptr();
    let out_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    // 8 fields of `<= 57` bits span at most `((7 + 7 * 57) >> 3) + 8 = 58 <= 64` bytes.
    while i + 8 <= count && (bit_pos >> 3) + 64 <= raw.len() {
        // SAFETY: `i + 8 <= count == dst.len()` and `(bit_pos >> 3) + 64 <= raw.len()`.
        unsafe {
            let sw = sym_ptr.add(i).cast::<u64>().read_unaligned().to_le();
            if (sw & 0xE0E0_E0E0_E0E0_E0E0) == 0 {
                (*out_ptr.add(i)).write(map_out(sw & 0xFF));
                (*out_ptr.add(i + 1)).write(map_out((sw >> 8) & 0xFF));
                (*out_ptr.add(i + 2)).write(map_out((sw >> 16) & 0xFF));
                (*out_ptr.add(i + 3)).write(map_out((sw >> 24) & 0xFF));
                (*out_ptr.add(i + 4)).write(map_out((sw >> 32) & 0xFF));
                (*out_ptr.add(i + 5)).write(map_out((sw >> 40) & 0xFF));
                (*out_ptr.add(i + 6)).write(map_out((sw >> 48) & 0xFF));
                (*out_ptr.add(i + 7)).write(map_out(sw >> 56));
                i += 8;
                continue;
            }

            let s0 = (sw & 0xFF) as usize;
            let s1 = ((sw >> 8) & 0xFF) as usize;
            let s2 = ((sw >> 16) & 0xFF) as usize;
            let s3 = ((sw >> 24) & 0xFF) as usize;
            let s4 = ((sw >> 32) & 0xFF) as usize;
            let s5 = ((sw >> 40) & 0xFF) as usize;
            let s6 = ((sw >> 48) & 0xFF) as usize;
            let s7 = (sw >> 56) as usize;

            let e0 = usize::from(*eb256.get_unchecked(s0));
            let e1 = usize::from(*eb256.get_unchecked(s1));
            let e2 = usize::from(*eb256.get_unchecked(s2));
            let e3 = usize::from(*eb256.get_unchecked(s3));
            let e4 = usize::from(*eb256.get_unchecked(s4));
            let e5 = usize::from(*eb256.get_unchecked(s5));
            let e6 = usize::from(*eb256.get_unchecked(s6));
            let e7 = usize::from(*eb256.get_unchecked(s7));

            // Parallel prefix sum: loop-carried latency on `bit_pos` is 1 add per 8 elements.
            let e01 = e0 + e1;
            let e23 = e2 + e3;
            let e45 = e4 + e5;
            let e67 = e6 + e7;
            let e03 = e01 + e23;
            let e47 = e45 + e67;
            let e07 = e03 + e47;

            let p0 = bit_pos;
            let p1 = p0 + e0;
            let p2 = p0 + e01;
            let p3 = p2 + e2;
            let p4 = p0 + e03;
            let p5 = p4 + e4;
            let p6 = p4 + e45;
            let p7 = p6 + e6;
            bit_pos = p0 + e07;

            let w0 = raw_ptr.add(p0 >> 3).cast::<u64>().read_unaligned().to_le();
            let w1 = raw_ptr.add(p1 >> 3).cast::<u64>().read_unaligned().to_le();
            let w2 = raw_ptr.add(p2 >> 3).cast::<u64>().read_unaligned().to_le();
            let w3 = raw_ptr.add(p3 >> 3).cast::<u64>().read_unaligned().to_le();
            let w4 = raw_ptr.add(p4 >> 3).cast::<u64>().read_unaligned().to_le();
            let w5 = raw_ptr.add(p5 >> 3).cast::<u64>().read_unaligned().to_le();
            let w6 = raw_ptr.add(p6 >> 3).cast::<u64>().read_unaligned().to_le();
            let w7 = raw_ptr.add(p7 >> 3).cast::<u64>().read_unaligned().to_le();

            let t0 = *entries.get_unchecked(s0);
            let t1 = *entries.get_unchecked(s1);
            let t2 = *entries.get_unchecked(s2);
            let t3 = *entries.get_unchecked(s3);
            let t4 = *entries.get_unchecked(s4);
            let t5 = *entries.get_unchecked(s5);
            let t6 = *entries.get_unchecked(s6);
            let t7 = *entries.get_unchecked(s7);

            (*out_ptr.add(i)).write(map_out(t0.base | ((w0 >> (p0 & 7)) & t0.mask)));
            (*out_ptr.add(i + 1)).write(map_out(t1.base | ((w1 >> (p1 & 7)) & t1.mask)));
            (*out_ptr.add(i + 2)).write(map_out(t2.base | ((w2 >> (p2 & 7)) & t2.mask)));
            (*out_ptr.add(i + 3)).write(map_out(t3.base | ((w3 >> (p3 & 7)) & t3.mask)));
            (*out_ptr.add(i + 4)).write(map_out(t4.base | ((w4 >> (p4 & 7)) & t4.mask)));
            (*out_ptr.add(i + 5)).write(map_out(t5.base | ((w5 >> (p5 & 7)) & t5.mask)));
            (*out_ptr.add(i + 6)).write(map_out(t6.base | ((w6 >> (p6 & 7)) & t6.mask)));
            (*out_ptr.add(i + 7)).write(map_out(t7.base | ((w7 >> (p7 & 7)) & t7.mask)));
        }
        i += 8;
    }

    while i < count {
        if i + 8 <= count {
            // SAFETY: `i + 8 <= count == syms.len()`.
            let sw = unsafe { sym_ptr.add(i).cast::<u64>().read_unaligned().to_le() };
            if (sw & 0xE0E0_E0E0_E0E0_E0E0) == 0 {
                // SAFETY: `i + 8 <= count == dst.len()`.
                unsafe {
                    (*out_ptr.add(i)).write(map_out(sw & 0xFF));
                    (*out_ptr.add(i + 1)).write(map_out((sw >> 8) & 0xFF));
                    (*out_ptr.add(i + 2)).write(map_out((sw >> 16) & 0xFF));
                    (*out_ptr.add(i + 3)).write(map_out((sw >> 24) & 0xFF));
                    (*out_ptr.add(i + 4)).write(map_out((sw >> 32) & 0xFF));
                    (*out_ptr.add(i + 5)).write(map_out((sw >> 40) & 0xFF));
                    (*out_ptr.add(i + 6)).write(map_out((sw >> 48) & 0xFF));
                    (*out_ptr.add(i + 7)).write(map_out(sw >> 56));
                }
                i += 8;
                continue;
            }
        }
        let s = usize::from(syms[i]);
        let eb = eb256[s];
        let word = if eb == 0 {
            0
        } else {
            read_raw_u64_clamped(raw, bit_pos >> 3)
        };
        let entry = entries[s];
        let val = entry.base | ((word >> (bit_pos & 7)) & entry.mask);
        bit_pos += usize::from(eb);
        // SAFETY: `i < count == dst.len()`.
        unsafe { (*out_ptr.add(i)).write(map_out(val)) };
        i += 1;
    }
    bit_pos
}

/// Rebuilds `syms.len() / 16 * 16` `Pow2-Bin` values into `out`, returning the bit position after
/// the last value written. Raw loads are clamped to `raw`.
pub(super) fn reconstruct_pow2_values_neon(
    max_ebits: u8,
    syms: &[u8],
    raw: &[u8],
    bit_pos: usize,
    out: &mut [u64],
) -> usize {
    let done = syms.len() / 16 * 16;
    // SAFETY: `MaybeUninit<u64>` has the exact layout of `u64`, and each decode kernel only writes
    // initialized `u64` values into `dst`.
    let dst = unsafe {
        core::slice::from_raw_parts_mut(out[..done].as_mut_ptr().cast::<MaybeUninit<u64>>(), done)
    };
    if max_ebits <= BYTE_MAX_EBITS {
        // SAFETY: `cfg` guarantees little-endian NEON.
        return unsafe { decode_pow2_values_bytes(&syms[..done], raw, bit_pos, dst, |u| u) };
    }
    decode_pow2_values_wide(&syms[..done], raw, bit_pos, dst, |u| u)
}

/// Sums `raw_bits_of(sym)` (`sym >= 32 ? (sym - 24) >> 1 : 0`) over `syms`, 64 bytes per step.
#[target_feature(enable = "neon")]
pub(super) unsafe fn sum_pow2_raw_bits_neon(syms: &[u8]) -> usize {
    let c24 = vdupq_n_u8(24);
    let c32 = vdupq_n_u8(32);
    let mut total = 0usize;

    // Each 2048-byte chunk accumulates at most `256 * 115 = 29,440 < u16::MAX` per `u16` lane.
    for chunk in syms.chunks(2048) {
        let mut acc16 = vdupq_n_u16(0);
        let p = chunk.as_ptr();
        let mut i = 0usize;
        while i + 64 <= chunk.len() {
            // SAFETY: `i + 64 <= chunk.len()`.
            unsafe {
                let v0 = vld1q_u8(p.add(i));
                let v1 = vld1q_u8(p.add(i + 16));
                let v2 = vld1q_u8(p.add(i + 32));
                let v3 = vld1q_u8(p.add(i + 48));
                let e0 = vandq_u8(vcgeq_u8(v0, c32), vshrq_n_u8::<1>(vsubq_u8(v0, c24)));
                let e1 = vandq_u8(vcgeq_u8(v1, c32), vshrq_n_u8::<1>(vsubq_u8(v1, c24)));
                let e2 = vandq_u8(vcgeq_u8(v2, c32), vshrq_n_u8::<1>(vsubq_u8(v2, c24)));
                let e3 = vandq_u8(vcgeq_u8(v3, c32), vshrq_n_u8::<1>(vsubq_u8(v3, c24)));
                acc16 = vpadalq_u8(acc16, e0);
                acc16 = vpadalq_u8(acc16, e1);
                acc16 = vpadalq_u8(acc16, e2);
                acc16 = vpadalq_u8(acc16, e3);
            }
            i += 64;
        }
        while i + 16 <= chunk.len() {
            // SAFETY: `i + 16 <= chunk.len()`.
            unsafe {
                let v0 = vld1q_u8(p.add(i));
                let e0 = vandq_u8(vcgeq_u8(v0, c32), vshrq_n_u8::<1>(vsubq_u8(v0, c24)));
                acc16 = vpadalq_u8(acc16, e0);
            }
            i += 16;
        }
        total += vaddlvq_u16(acc16) as usize;
        for &sym in &chunk[i..] {
            total += usize::from(raw_bits_of(sym));
        }
    }
    total
}
