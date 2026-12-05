// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! `aarch64` NEON `Pow2-Bin` value reconstruction and raw-bit summation kernels.
//!
//! Replaces scalar bit-by-bit extraction on ARM64 with bounded window loads and in-register `TBL`
//! byte gathers:
//! - [`decode_pow2_values_bytes`]: 16 values per step in 32-bit lanes (`max_ebits <= 15`), using
//!   `vqtbl4q_u8` symbol LUTs, byte-lane prefix sums, and one `vqtbl3q_u8` 48-byte window gather.
//! - [`decode_pow2_values_u32`]: 16 values per step in 32-bit lanes (`max_ebits <= 30`, covering
//!   all `u32` inputs), using `u16` prefix sums and two `vqtbl2q_u8` 32-byte window gathers.
//! - [`decode_pow2_values_wide`] / [`reconstruct_pow2_values_neon`]: 8-wide branchless 64-bit
//!   unaligned extraction (`max_ebits <= 57`) using 256-entry `(ebits, base, mask)` tables.
//! - [`sum_pow2_raw_bits_neon`]: 64 symbols per step via `vcgeq_u8 + vshrq_n_u8 + vpadalq_u8`.

#![expect(clippy::cast_possible_truncation)]

use core::arch::aarch64::uint8x16_t;
use core::arch::aarch64::uint8x16x2_t;
use core::arch::aarch64::uint8x16x3_t;
use core::arch::aarch64::uint8x16x4_t;
use core::arch::aarch64::uint16x8_t;
use core::arch::aarch64::vaddlvq_u16;
use core::arch::aarch64::vaddq_u8;
use core::arch::aarch64::vaddq_u16;
use core::arch::aarch64::vaddq_u32;
use core::arch::aarch64::vandq_u8;
use core::arch::aarch64::vandq_u16;
use core::arch::aarch64::vandq_u32;
use core::arch::aarch64::vbslq_u8;
use core::arch::aarch64::vcgeq_u8;
use core::arch::aarch64::vdupq_n_s32;
use core::arch::aarch64::vdupq_n_u8;
use core::arch::aarch64::vdupq_n_u16;
use core::arch::aarch64::vdupq_n_u32;
use core::arch::aarch64::vextq_u8;
use core::arch::aarch64::vextq_u16;
use core::arch::aarch64::vget_low_u8;
use core::arch::aarch64::vgetq_lane_u8;
use core::arch::aarch64::vgetq_lane_u16;
use core::arch::aarch64::vld1q_u8;
use core::arch::aarch64::vminq_u8;
use core::arch::aarch64::vmovl_high_u8;
use core::arch::aarch64::vmovl_u8;
use core::arch::aarch64::vnegq_s32;
use core::arch::aarch64::vorrq_u32;
use core::arch::aarch64::vpadalq_u8;
use core::arch::aarch64::vqtbl1q_u8;
use core::arch::aarch64::vqtbl2q_u8;
use core::arch::aarch64::vqtbl3q_u8;
use core::arch::aarch64::vqtbl4q_u8;
use core::arch::aarch64::vreinterpretq_s32_u8;
use core::arch::aarch64::vreinterpretq_s32_u32;
use core::arch::aarch64::vreinterpretq_u8_u16;
use core::arch::aarch64::vreinterpretq_u8_u32;
use core::arch::aarch64::vreinterpretq_u32_u8;
use core::arch::aarch64::vshlq_u32;
use core::arch::aarch64::vshrq_n_u8;
use core::arch::aarch64::vshrq_n_u16;
use core::arch::aarch64::vshrq_n_u32;
use core::arch::aarch64::vst1q_u32;
use core::arch::aarch64::vsubq_s32;
use core::arch::aarch64::vsubq_u8;
use core::arch::aarch64::vsubq_u16;
use core::arch::aarch64::vsubq_u32;
use core::arch::aarch64::vuzp1q_u8;
use core::mem::MaybeUninit;

use crate::int::pow2_bin::raw_bits_of;

/// Largest raw width [`decode_pow2_values_bytes`] handles: 16 byte widths sum to at most `240`
/// (`< 256`), and `(bit_pos & 7) + 15 <= 22` bits fits inside one 4-byte `u32` gather lane.
pub(super) const BYTE_MAX_EBITS: u8 = 15;

/// Largest raw width [`decode_pow2_values_u32`] handles: all values fit in `u32` (`ebits <= 30`),
/// `(bit_pos & 7) + 30 <= 37` bits spans 5 bytes (`w_lo` + `b4`), and 8 lanes span at most
/// `((7 + 7 * 30) >> 3) + 5 = 32` bytes (`uint8x16x2_t`).
pub(super) const U32_MAX_EBITS: u8 = 30;

/// Largest raw width [`super::decode_pow2_values_wide`] and [`reconstruct_pow2_values_neon`]
/// handle: `(bit_pos & 7) + 57 <= 64` bits fits inside one 8-byte `u64` load.
pub(super) const WIDE_MAX_EBITS: u8 = super::WIDE_MAX_EBITS;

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

static POW2_LUTS64: ([u8; 64], [u8; 64]) = pow2_luts64();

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

static BCAST_DWORD_LOW: [u8; 16] = [0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12];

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
    let (e_lut, l_lut, sp0, sp1, sp2, sp3, bcast) = unsafe {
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
            vld1q_u8(BCAST_DWORD_LOW.as_ptr()),
        )
    };
    let spreads = [sp0, sp1, sp2, sp3];
    let zero8 = vdupq_n_u8(0);
    let one32 = vdupq_n_u32(1);
    let seven32 = vdupq_n_u32(7);
    let ramp = vreinterpretq_u8_u32(vdupq_n_u32(0x0302_0100));

    let count = syms.len();
    let out = dst.as_mut_ptr();
    let mut start = 0usize;

    while start + 16 <= count {
        // SAFETY: `start + 16 <= count`.
        let sym_vec = unsafe { vld1q_u8(syms.as_ptr().add(start)) };
        let ebits = vqtbl4q_u8(e_lut, sym_vec);
        let lead = vqtbl4q_u8(l_lut, sym_vec);
        let mut incl = vaddq_u8(ebits, vextq_u8::<15>(zero8, ebits));
        incl = vaddq_u8(incl, vextq_u8::<14>(zero8, incl));
        incl = vaddq_u8(incl, vextq_u8::<12>(zero8, incl));
        incl = vaddq_u8(incl, vextq_u8::<8>(zero8, incl));
        let excl = vsubq_u8(incl, ebits);

        let cur_pos = bit_pos;
        bit_pos += usize::from(vgetq_lane_u8::<15>(incl));

        // SAFETY: NEON is enabled; `load_raw_window48` bounds its reads to `raw`.
        let win = unsafe { load_raw_window48(raw, cur_pos >> 3) };
        let bit_rem = vdupq_n_u32((cur_pos & 7) as u32);
        let mut vals = [0u32; 16];

        for (g, &sp) in spreads.iter().enumerate() {
            let rel = vaddq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(excl, sp)), bit_rem);
            let e32 = vreinterpretq_u32_u8(vqtbl1q_u8(ebits, sp));
            let l32 = vreinterpretq_u32_u8(vqtbl1q_u8(lead, sp));
            let idx = vaddq_u8(
                vqtbl1q_u8(vreinterpretq_u8_u32(vshrq_n_u32::<3>(rel)), bcast),
                ramp,
            );
            let words = vreinterpretq_u32_u8(vqtbl3q_u8(win, idx));
            let rshift = vnegq_s32(vreinterpretq_s32_u32(vandq_u32(rel, seven32)));
            let eshift = vreinterpretq_s32_u32(e32);
            let aligned = vshlq_u32(words, rshift);
            let mask = vsubq_u32(vshlq_u32(one32, eshift), one32);
            let value = vorrq_u32(vshlq_u32(l32, eshift), vandq_u32(aligned, mask));
            // SAFETY: `vals` holds 16 `u32` elements.
            unsafe { vst1q_u32(vals.as_mut_ptr().add(4 * g), value) };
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
        let bit_rem = vdupq_n_u32((bit_pos & 7) as u32);
        let mut vals = [0u32; 16];

        for (g, &sp) in spreads.iter().enumerate() {
            if 4 * g >= valid {
                break;
            }
            let rel = vaddq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(excl, sp)), bit_rem);
            let e32 = vreinterpretq_u32_u8(vqtbl1q_u8(ebits, sp));
            let l32 = vreinterpretq_u32_u8(vqtbl1q_u8(lead, sp));
            let idx = vaddq_u8(
                vqtbl1q_u8(vreinterpretq_u8_u32(vshrq_n_u32::<3>(rel)), bcast),
                ramp,
            );
            let words = vreinterpretq_u32_u8(vqtbl3q_u8(win, idx));
            let rshift = vnegq_s32(vreinterpretq_s32_u32(vandq_u32(rel, seven32)));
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

#[target_feature(enable = "neon")]
#[inline]
unsafe fn prefix_sum8_u16(e16: uint16x8_t, zero16: uint16x8_t) -> (uint16x8_t, uint16x8_t) {
    let mut incl = vaddq_u16(e16, vextq_u16::<7>(zero16, e16));
    incl = vaddq_u16(incl, vextq_u16::<6>(zero16, incl));
    incl = vaddq_u16(incl, vextq_u16::<4>(zero16, incl));
    (incl, vsubq_u16(incl, e16))
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn step16_u32_neon(
    sym_vec: uint8x16_t,
    raw: &[u8],
    bit_pos: &mut usize,
    sp0: uint8x16_t,
    sp1: uint8x16_t,
    bcast: uint8x16_t,
    vals: &mut [u32; 16],
) {
    let zero16 = vdupq_n_u16(0);
    let seven16 = vdupq_n_u16(7);
    let four8 = vdupq_n_u8(4);
    let one32 = vdupq_n_u32(1);
    let c32_s32 = vdupq_n_s32(32);
    let ramp32 = vreinterpretq_u8_u32(vdupq_n_u32(0x0302_0100));

    let big = vcgeq_u8(sym_vec, vdupq_n_u8(32));
    let raw_ebits = vandq_u8(big, vshrq_n_u8::<1>(vsubq_u8(sym_vec, vdupq_n_u8(24))));
    let mut ebits8 = vminq_u8(raw_ebits, vdupq_n_u8(U32_MAX_EBITS));
    let mut lead8 = vbslq_u8(
        big,
        vaddq_u8(vdupq_n_u8(2), vandq_u8(sym_vec, vdupq_n_u8(1))),
        sym_vec,
    );

    // SAFETY: NEON is enabled by `target_feature`.
    let (incl0, excl0) = unsafe { prefix_sum8_u16(vmovl_u8(vget_low_u8(ebits8)), zero16) };
    let (incl1, excl1) = unsafe { prefix_sum8_u16(vmovl_high_u8(ebits8), zero16) };

    let pos0 = *bit_pos;
    let pos1 = pos0 + usize::from(vgetq_lane_u16::<7>(incl0));
    *bit_pos = pos1 + usize::from(vgetq_lane_u16::<7>(incl1));

    let rel0 = vaddq_u16(excl0, vdupq_n_u16((pos0 & 7) as u16));
    let rel1 = vaddq_u16(excl1, vdupq_n_u16((pos1 & 7) as u16));
    let mut byte8 = vuzp1q_u8(
        vreinterpretq_u8_u16(vshrq_n_u16::<3>(rel0)),
        vreinterpretq_u8_u16(vshrq_n_u16::<3>(rel1)),
    );
    let mut bit_off8 = vuzp1q_u8(
        vreinterpretq_u8_u16(vandq_u16(rel0, seven16)),
        vreinterpretq_u8_u16(vandq_u16(rel1, seven16)),
    );

    let spreads = [sp0, sp1];
    for (half, byte_base) in [pos0 >> 3, pos1 >> 3].into_iter().enumerate() {
        // SAFETY: `load_raw_window32` clamps reads to `raw`.
        let win = unsafe { load_raw_window32(raw, byte_base) };
        let byte_plus4 = vaddq_u8(byte8, four8);
        for (g, &sp) in spreads.iter().enumerate() {
            let b0 = vqtbl1q_u8(byte8, sp);
            let idx_lo = vaddq_u8(vqtbl1q_u8(b0, bcast), ramp32);
            let idx_b4 = vqtbl1q_u8(byte_plus4, sp);
            let w_lo = vreinterpretq_u32_u8(vqtbl2q_u8(win, idx_lo));
            let b4 = vreinterpretq_u32_u8(vqtbl2q_u8(win, idx_b4));
            let bit_off32 = vreinterpretq_s32_u8(vqtbl1q_u8(bit_off8, sp));
            let aligned = vorrq_u32(
                vshlq_u32(w_lo, vnegq_s32(bit_off32)),
                vshlq_u32(b4, vsubq_s32(c32_s32, bit_off32)),
            );
            let eshift = vreinterpretq_s32_u8(vqtbl1q_u8(ebits8, sp));
            let l32 = vreinterpretq_u32_u8(vqtbl1q_u8(lead8, sp));
            let mask = vsubq_u32(vshlq_u32(one32, eshift), one32);
            let val = vorrq_u32(vshlq_u32(l32, eshift), vandq_u32(aligned, mask));
            // SAFETY: `vals` holds 16 `u32` elements (`8 * half + 4 * g + 4 <= 16`).
            unsafe { vst1q_u32(vals.as_mut_ptr().add(8 * half + 4 * g), val) };
        }
        if half == 0 {
            byte8 = vextq_u8::<8>(byte8, byte8);
            bit_off8 = vextq_u8::<8>(bit_off8, bit_off8);
            ebits8 = vextq_u8::<8>(ebits8, ebits8);
            lead8 = vextq_u8::<8>(lead8, lead8);
        }
    }
}

/// Rebuilds `Pow2-Bin` values (`max_ebits <= 30`, covering all `u32` inputs) 16 symbols per step
/// in 32-bit lanes using two 32-byte `vqtbl2q_u8` window gathers, writing through `map_out`.
#[inline(never)]
#[target_feature(enable = "neon")]
pub(super) unsafe fn decode_pow2_values_u32<Out, F: Fn(u64) -> Out>(
    syms: &[u8],
    raw: &[u8],
    mut bit_pos: usize,
    dst: &mut [MaybeUninit<Out>],
    map_out: F,
) -> usize {
    debug_assert_eq!(syms.len(), dst.len());
    // SAFETY: Each table holds 16 bytes.
    let (sp0, sp1, bcast) = unsafe {
        (
            vld1q_u8(SPREAD_U8_TO_U32[0].as_ptr()),
            vld1q_u8(SPREAD_U8_TO_U32[1].as_ptr()),
            vld1q_u8(BCAST_DWORD_LOW.as_ptr()),
        )
    };
    let count = syms.len();
    let out_ptr = dst.as_mut_ptr();
    let mut start = 0usize;
    let mut vals = [0u32; 16];

    while start + 16 <= count {
        // SAFETY: `start + 16 <= count`.
        let sym_vec = unsafe { vld1q_u8(syms.as_ptr().add(start)) };
        unsafe { step16_u32_neon(sym_vec, raw, &mut bit_pos, sp0, sp1, bcast, &mut vals) };
        for (j, &v) in vals.iter().enumerate() {
            // SAFETY: `start + 16 <= count == dst.len()`.
            unsafe { (*out_ptr.add(start + j)).write(map_out(u64::from(v))) };
        }
        start += 16;
    }

    if start < count {
        let valid = count - start;
        let mut pad = [0u8; 16];
        pad[..valid].copy_from_slice(&syms[start..count]);
        // SAFETY: `pad` holds 16 bytes; unused lanes are zero (`ebits == 0`).
        let sym_vec = unsafe { vld1q_u8(pad.as_ptr()) };
        unsafe { step16_u32_neon(sym_vec, raw, &mut bit_pos, sp0, sp1, bcast, &mut vals) };
        for (j, &v) in vals[..valid].iter().enumerate() {
            // SAFETY: `start + valid == count == dst.len()`.
            unsafe { (*out_ptr.add(start + j)).write(map_out(u64::from(v))) };
        }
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
    if max_ebits <= U32_MAX_EBITS {
        // SAFETY: `cfg` guarantees little-endian NEON.
        return unsafe { decode_pow2_values_u32(&syms[..done], raw, bit_pos, dst, |u| u) };
    }
    super::decode_pow2_values_wide(&syms[..done], raw, bit_pos, dst, |u| u)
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
