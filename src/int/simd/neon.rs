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
use core::arch::aarch64::uint16x8_t;
use core::arch::aarch64::vaddlvq_u16;
use core::arch::aarch64::vaddq_u8;
use core::arch::aarch64::vaddq_u16;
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
use core::arch::aarch64::vget_low_s8;
use core::arch::aarch64::vget_low_s16;
use core::arch::aarch64::vget_low_u8;
use core::arch::aarch64::vget_low_u16;
use core::arch::aarch64::vgetq_lane_u8;
use core::arch::aarch64::vgetq_lane_u16;
use core::arch::aarch64::vld1q_u8;
use core::arch::aarch64::vmaxvq_u8;
use core::arch::aarch64::vminq_u8;
use core::arch::aarch64::vmovl_high_s8;
use core::arch::aarch64::vmovl_high_s16;
use core::arch::aarch64::vmovl_high_u8;
use core::arch::aarch64::vmovl_high_u16;
use core::arch::aarch64::vmovl_s8;
use core::arch::aarch64::vmovl_s16;
use core::arch::aarch64::vmovl_u8;
use core::arch::aarch64::vmovl_u16;
use core::arch::aarch64::vnegq_s32;
use core::arch::aarch64::vorrq_u32;
use core::arch::aarch64::vpadalq_u8;
use core::arch::aarch64::vqtbl1q_u8;
use core::arch::aarch64::vqtbl2q_u8;
use core::arch::aarch64::vqtbl3q_u8;
use core::arch::aarch64::vreinterpretq_s8_u8;
use core::arch::aarch64::vreinterpretq_s32_u8;
use core::arch::aarch64::vreinterpretq_s32_u32;
use core::arch::aarch64::vreinterpretq_u8_u16;
use core::arch::aarch64::vreinterpretq_u8_u32;
use core::arch::aarch64::vreinterpretq_u32_u8;
use core::arch::aarch64::vshlq_u32;
use core::arch::aarch64::vshrq_n_u8;
use core::arch::aarch64::vshrq_n_u16;
use core::arch::aarch64::vst1q_u32;
use core::arch::aarch64::vsubq_s32;
use core::arch::aarch64::vsubq_u8;
use core::arch::aarch64::vsubq_u16;
use core::arch::aarch64::vsubq_u32;
use core::arch::aarch64::vuzp1q_u8;
use core::mem::MaybeUninit;

use super::BYTE_MAX_EBITS;
use super::WIDE_MAX_EBITS;
use super::read_raw_u64_clamped;
use crate::int::pow2_bin::raw_bits_of;

/// Largest raw width [`decode_pow2_values_u32`] handles: all values fit in `u32` (`ebits <= 30`),
/// `(bit_pos & 7) + 30 <= 37` bits spans 5 bytes (`w_lo` + `b4`), and 8 lanes span at most
/// `((7 + 7 * 30) >> 3) + 5 = 32` bytes (`uint8x16x2_t`).
pub(super) const U32_MAX_EBITS: u8 = 30;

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

#[target_feature(enable = "neon")]
#[inline]
unsafe fn rebuild4_u32(
    words: core::arch::aarch64::uint32x4_t,
    lsh32: core::arch::aarch64::int32x4_t,
    rsh32: core::arch::aarch64::int32x4_t,
    e32: core::arch::aarch64::int32x4_t,
    l32: core::arch::aarch64::uint32x4_t,
) -> core::arch::aarch64::uint32x4_t {
    // Extract `[boff .. boff + e)` via left-then-right `USHL`:
    // `lsh = 32 - (boff + e) in [10, 32]`, `rsh = e - 32 in [-32, -17]`.
    // On AArch64, `USHL` with shift `-32` yields 0, so `e == 0` produces `raw = 0` without masking.
    let raw = vshlq_u32(vshlq_u32(words, lsh32), rsh32);
    vorrq_u32(vshlq_u32(l32, e32), raw)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn step16_bytes_neon(
    sym_vec: uint8x16_t,
    raw: &[u8],
    bit_pos: &mut usize,
    bcast_groups: &[uint8x16_t; 4],
    vals: &mut [u32; 16],
) {
    let zero8 = vdupq_n_u8(0);
    let one8 = vdupq_n_u8(1);
    let two8 = vdupq_n_u8(2);
    let seven8 = vdupq_n_u8(7);
    let c15 = vdupq_n_u8(BYTE_MAX_EBITS);
    let c24 = vdupq_n_u8(24);
    let c32 = vdupq_n_u8(32);
    let ramp = vreinterpretq_u8_u32(vdupq_n_u32(0x0302_0100));

    let big = vcgeq_u8(sym_vec, c32);
    let raw_ebits = vandq_u8(big, vshrq_n_u8::<1>(vsubq_u8(sym_vec, c24)));
    let ebits = vminq_u8(raw_ebits, c15);
    let lead = vbslq_u8(big, vaddq_u8(two8, vandq_u8(sym_vec, one8)), sym_vec);

    let mut incl = vaddq_u8(ebits, vextq_u8::<15>(zero8, ebits));
    incl = vaddq_u8(incl, vextq_u8::<14>(zero8, incl));
    incl = vaddq_u8(incl, vextq_u8::<12>(zero8, incl));
    incl = vaddq_u8(incl, vextq_u8::<8>(zero8, incl));
    let excl = vsubq_u8(incl, ebits);

    let step_bits = usize::from(vgetq_lane_u8::<15>(incl));
    let cur_pos = *bit_pos;
    *bit_pos = cur_pos + step_bits;

    // `excl[i] <= 15 * 15 = 225`, so `rel8 <= 232 <= 255` never overflows `u8`.
    let rel8 = vaddq_u8(excl, vdupq_n_u8((cur_pos & 7) as u8));
    let byte8 = vshrq_n_u8::<3>(rel8);
    let boff8 = vandq_u8(rel8, seven8);
    let lsh8 = vreinterpretq_s8_u8(vsubq_u8(c32, vaddq_u8(boff8, ebits)));
    let rsh8 = vreinterpretq_s8_u8(vsubq_u8(ebits, c32));

    let e16_lo = vmovl_u8(vget_low_u8(ebits));
    let e16_hi = vmovl_high_u8(ebits);
    let l16_lo = vmovl_u8(vget_low_u8(lead));
    let l16_hi = vmovl_high_u8(lead);
    let lsh16_lo = vmovl_s8(vget_low_s8(lsh8));
    let lsh16_hi = vmovl_high_s8(lsh8);
    let rsh16_lo = vmovl_s8(vget_low_s8(rsh8));
    let rsh16_hi = vmovl_high_s8(rsh8);

    let e_groups = [
        vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(e16_lo))),
        vreinterpretq_s32_u32(vmovl_high_u16(e16_lo)),
        vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(e16_hi))),
        vreinterpretq_s32_u32(vmovl_high_u16(e16_hi)),
    ];
    let l_groups = [
        vmovl_u16(vget_low_u16(l16_lo)),
        vmovl_high_u16(l16_lo),
        vmovl_u16(vget_low_u16(l16_hi)),
        vmovl_high_u16(l16_hi),
    ];
    let lsh_groups = [
        vmovl_s16(vget_low_s16(lsh16_lo)),
        vmovl_high_s16(lsh16_lo),
        vmovl_s16(vget_low_s16(lsh16_hi)),
        vmovl_high_s16(lsh16_hi),
    ];
    let rsh_groups = [
        vmovl_s16(vget_low_s16(rsh16_lo)),
        vmovl_high_s16(rsh16_lo),
        vmovl_s16(vget_low_s16(rsh16_hi)),
        vmovl_high_s16(rsh16_hi),
    ];

    // When `step_bits <= 224`, `rel8[15] <= 231` -> `byte8[15] <= 28`, so every 4-byte word
    // `[byte8[i]..byte8[i] + 4]` fits inside a 32-byte `vqtbl2q_u8` window.
    if step_bits <= 224 {
        // SAFETY: NEON is enabled; `load_raw_window32` bounds its reads to `raw`.
        let win = unsafe { load_raw_window32(raw, cur_pos >> 3) };
        for g in 0..4 {
            let idx = vaddq_u8(vqtbl1q_u8(byte8, bcast_groups[g]), ramp);
            let words = vreinterpretq_u32_u8(vqtbl2q_u8(win, idx));
            // SAFETY: NEON is enabled.
            let value = unsafe {
                rebuild4_u32(
                    words,
                    lsh_groups[g],
                    rsh_groups[g],
                    e_groups[g],
                    l_groups[g],
                )
            };
            // SAFETY: `vals` holds 16 `u32` elements.
            unsafe { vst1q_u32(vals.as_mut_ptr().add(4 * g), value) };
        }
    } else {
        // SAFETY: NEON is enabled; `load_raw_window48` bounds its reads to `raw`.
        let win = unsafe { load_raw_window48(raw, cur_pos >> 3) };
        for g in 0..4 {
            let idx = vaddq_u8(vqtbl1q_u8(byte8, bcast_groups[g]), ramp);
            let words = vreinterpretq_u32_u8(vqtbl3q_u8(win, idx));
            // SAFETY: NEON is enabled.
            let value = unsafe {
                rebuild4_u32(
                    words,
                    lsh_groups[g],
                    rsh_groups[g],
                    e_groups[g],
                    l_groups[g],
                )
            };
            // SAFETY: `vals` holds 16 `u32` elements.
            unsafe { vst1q_u32(vals.as_mut_ptr().add(4 * g), value) };
        }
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
    // SAFETY: Each broadcast table holds 16 bytes.
    let bcast_groups = unsafe {
        [
            vld1q_u8(BCAST_BYTE_GROUPS[0].as_ptr()),
            vld1q_u8(BCAST_BYTE_GROUPS[1].as_ptr()),
            vld1q_u8(BCAST_BYTE_GROUPS[2].as_ptr()),
            vld1q_u8(BCAST_BYTE_GROUPS[3].as_ptr()),
        ]
    };

    let count = syms.len();
    let out = dst.as_mut_ptr();
    let mut start = 0usize;
    let mut vals = [0u32; 16];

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
        // SAFETY: NEON is enabled; `step16_bytes_neon` clamps raw loads to `raw`.
        unsafe { step16_bytes_neon(sym_vec, raw, &mut bit_pos, &bcast_groups, &mut vals) };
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
        // SAFETY: `pad` is 16 bytes; unused lanes are zero (`ebits == 0`).
        let sym_vec = unsafe { vld1q_u8(pad.as_ptr()) };
        if vmaxvq_u8(sym_vec) < 32 {
            for (j, &s) in pad[..valid].iter().enumerate() {
                // SAFETY: `start + valid == count == dst.len()`.
                unsafe { (*out.add(start + j)).write(map_out(u64::from(s))) };
            }
        } else {
            // SAFETY: NEON is enabled; `step16_bytes_neon` clamps raw loads to `raw`.
            unsafe { step16_bytes_neon(sym_vec, raw, &mut bit_pos, &bcast_groups, &mut vals) };
            for (j, &val) in vals[..valid].iter().enumerate() {
                // SAFETY: `start + valid == count == dst.len()`.
                unsafe { (*out.add(start + j)).write(map_out(u64::from(val))) };
            }
        }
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
        if vmaxvq_u8(sym_vec) < 32 {
            for j in 0..16 {
                // SAFETY: `start + 16 <= count == dst.len()` and `syms[start + j] < 32`.
                unsafe {
                    let s = *syms.as_ptr().add(start + j);
                    (*out_ptr.add(start + j)).write(map_out(u64::from(s)));
                }
            }
            start += 16;
            continue;
        }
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
        if s < crate::int::pow2_bin::MAX_SYMS {
            base[s] = ((2 + (s & 1)) as u64) << clamped;
        }
        s += 1;
    }
    (eb, base, mask)
}

static POW2_WIDE256: ([u8; 256], [u64; 256], [u64; 256]) = pow2_wide_tables();

/// Rebuilds `Pow2-Bin` values (`max_ebits <= 57`) 8 symbols per step with zero per-element bounds
/// checks using 256-entry `(ebits, base, mask)` tables and unaligned 64-bit loads.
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
