// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! NEON flat-tree pack, unpack, and fused root encode kernels.

use core::arch::aarch64::uint8x8_t;
use core::arch::aarch64::uint8x16_t;
use core::arch::aarch64::uint8x16x2_t;
use core::arch::aarch64::uint8x16x4_t;
use core::arch::aarch64::vandq_u8;
use core::arch::aarch64::vandq_u16;
use core::arch::aarch64::vceqq_u8;
use core::arch::aarch64::vcombine_u8;
use core::arch::aarch64::vdupq_n_s8;
use core::arch::aarch64::vdupq_n_u8;
use core::arch::aarch64::vdupq_n_u16;
use core::arch::aarch64::vdupq_n_u32;
use core::arch::aarch64::vdupq_n_u64;
use core::arch::aarch64::vget_low_u8;
use core::arch::aarch64::vgetq_lane_u32;
use core::arch::aarch64::vld1_u8;
use core::arch::aarch64::vld1q_s8;
use core::arch::aarch64::vld1q_s16;
use core::arch::aarch64::vld1q_s32;
use core::arch::aarch64::vld1q_u8;
use core::arch::aarch64::vld1q_u8_x2;
use core::arch::aarch64::vld1q_u8_x4;
use core::arch::aarch64::vmaxvq_u8;
use core::arch::aarch64::vmovn_u16;
use core::arch::aarch64::vorrq_u8;
use core::arch::aarch64::vpaddq_u8;
use core::arch::aarch64::vqtbl1q_u8;
use core::arch::aarch64::vqtbl2_u8;
use core::arch::aarch64::vqtbl2q_u8;
use core::arch::aarch64::vqtbl4_u8;
use core::arch::aarch64::vqtbl4q_u8;
use core::arch::aarch64::vqtbx4q_u8;
use core::arch::aarch64::vreinterpretq_u8_u16;
use core::arch::aarch64::vreinterpretq_u8_u32;
use core::arch::aarch64::vreinterpretq_u8_u64;
use core::arch::aarch64::vreinterpretq_u16_u8;
use core::arch::aarch64::vreinterpretq_u32_u8;
use core::arch::aarch64::vreinterpretq_u32_u16;
use core::arch::aarch64::vreinterpretq_u64_u32;
use core::arch::aarch64::vsetq_lane_u8;
use core::arch::aarch64::vsetq_lane_u32;
use core::arch::aarch64::vsetq_lane_u64;
use core::arch::aarch64::vshlq_u8;
use core::arch::aarch64::vshlq_u16;
use core::arch::aarch64::vshlq_u32;
use core::arch::aarch64::vshrq_n_u8;
use core::arch::aarch64::vshrq_n_u64;
use core::arch::aarch64::vsliq_n_u8;
use core::arch::aarch64::vst1_u8;
use core::arch::aarch64::vst1q_u8;
use core::arch::aarch64::vst2q_u8;
use core::arch::aarch64::vst4q_u8;
use core::arch::aarch64::vsubq_u8;
use core::arch::aarch64::vtbl1_u8;
use core::arch::aarch64::vuzp1q_u8;
use core::arch::aarch64::vzip1q_u8;
use core::arch::aarch64::vzip2q_u8;

use super::load_lut64_neon;
use super::lut256_lookup_16;

use super::super::unpack_flat_tail_scalar;

#[target_feature(enable = "neon")]
#[inline]
unsafe fn flat_d2_unpack_16(bm_ptr: *const u8) -> uint8x16_t {
    static DUP_TAB: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
    static SHIFT_TAB: [i8; 16] = [0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6];
    let packed = unsafe { bm_ptr.cast::<u32>().read_unaligned() }.to_le();
    let bm_lo = vreinterpretq_u8_u32(vsetq_lane_u32::<0>(packed, vdupq_n_u32(0)));
    let dup = vqtbl1q_u8(bm_lo, unsafe { vld1q_u8(DUP_TAB.as_ptr()) });
    vandq_u8(
        vshlq_u8(dup, unsafe { vld1q_s8(SHIFT_TAB.as_ptr()) }),
        vdupq_n_u8(0x03),
    )
}

#[target_feature(enable = "neon")]
pub(in crate::simd) unsafe fn unpack_flat_d2_neon(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    static TH_IDX: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
    let mut idx = 0usize;
    let p_ptr = packed.as_ptr();
    let out_ptr = out.as_mut_ptr();

    if len >= 64 {
        let word = u32::from_le_bytes([c2s[0], c2s[1], c2s[2], c2s[3]]);
        let tab_lo = vreinterpretq_u8_u32(vdupq_n_u32(word));
        let tab_hi = vqtbl1q_u8(tab_lo, unsafe { vld1q_u8(TH_IDX.as_ptr()) });
        let m0f = vdupq_n_u8(0x0F);
        while idx + 64 <= len {
            let vec = unsafe { vld1q_u8(p_ptr.add(idx >> 2)) };
            let lo = vandq_u8(vec, m0f);
            let hi = vshrq_n_u8::<4>(vec);
            let quad = uint8x16x4_t(
                vqtbl1q_u8(tab_lo, lo),
                vqtbl1q_u8(tab_hi, lo),
                vqtbl1q_u8(tab_lo, hi),
                vqtbl1q_u8(tab_hi, hi),
            );
            unsafe { vst4q_u8(out_ptr.add(idx), quad) };
            idx += 64;
        }
    }
    let c2s_vec = unsafe { vld1q_u8(c2s.as_ptr()) };
    while idx + 16 <= len {
        let codes = unsafe { flat_d2_unpack_16(p_ptr.add(idx >> 2)) };
        unsafe { vst1q_u8(out_ptr.add(idx), vqtbl1q_u8(c2s_vec, codes)) };
        idx += 16;
    }
    unpack_flat_tail_scalar(2, idx, len, packed, c2s, out);
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn flat_d3_unpack_safe(bm_ptr: *const u8) -> uint8x8_t {
    static SHUF_TAB: [u8; 16] = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 2, 1, 2, 1, 2];
    static SHIFT_TAB: [i16; 8] = [0, -3, -6, -9, -12, -7, -10, -13];
    let mut bm_lo = vdupq_n_u8(0);
    bm_lo = vsetq_lane_u8::<0>(unsafe { *bm_ptr }, bm_lo);
    bm_lo = vsetq_lane_u8::<1>(unsafe { *bm_ptr.add(1) }, bm_lo);
    bm_lo = vsetq_lane_u8::<2>(unsafe { *bm_ptr.add(2) }, bm_lo);
    let shuffled = vqtbl1q_u8(bm_lo, unsafe { vld1q_u8(SHUF_TAB.as_ptr()) });
    let shifted = vshlq_u16(vreinterpretq_u16_u8(shuffled), unsafe {
        vld1q_s16(SHIFT_TAB.as_ptr())
    });
    vmovn_u16(vandq_u16(shifted, vdupq_n_u16(0x07)))
}

#[target_feature(enable = "neon")]
pub(in crate::simd) unsafe fn unpack_flat_d3_neon(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    let c2s8 = unsafe { vld1_u8(c2s.as_ptr()) };
    let c2s16 = vcombine_u8(c2s8, c2s8);
    let m7 = vdupq_n_u8(7);
    let p_ptr = packed.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut idx = 0usize;
    let mut byte_pos = 0usize;

    if len >= 48 {
        static PAIR6_SHUF: [u8; 16] = [0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11];
        static HSHIFT6: [i16; 8] = [2, -2, 2, -2, 2, -2, 2, -2];
        static BSHR6: [i8; 16] = [-2, 0, -2, 0, -2, 0, -2, 0, -2, 0, -2, 0, -2, 0, -2, 0];
        let c2s32 = uint8x16x2_t(c2s16, c2s16);
        let shuf = unsafe { vld1q_u8(PAIR6_SHUF.as_ptr()) };
        let hshift = unsafe { vld1q_s16(HSHIFT6.as_ptr()) };
        let bshr = unsafe { vld1q_s8(BSHR6.as_ptr()) };
        while idx + 32 <= len && byte_pos + 16 <= packed.len() {
            let raw = unsafe { vld1q_u8(p_ptr.add(byte_pos)) };
            let words = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, shuf)), hshift);
            let pair6 = vshlq_u8(vreinterpretq_u8_u16(words), bshr);
            let pair_out = uint8x16x2_t(
                vqtbl1q_u8(c2s16, vandq_u8(pair6, m7)),
                vqtbl2q_u8(c2s32, vshrq_n_u8::<3>(pair6)),
            );
            unsafe { vst2q_u8(out_ptr.add(idx), pair_out) };
            idx += 32;
            byte_pos += 12;
        }
    }
    if idx + 16 <= len && byte_pos + 16 <= packed.len() {
        static PAIR_SHUF: [u8; 16] = [0, 1, 0, 1, 1, 2, 2, 3, 3, 4, 3, 4, 4, 5, 5, 6];
        static HSHIFT: [i16; 8] = [5, -1, 1, 3, 5, -1, 1, 3];
        static BSHR: [i8; 16] = [-5, 0, -5, 0, -5, 0, -5, 0, -5, 0, -5, 0, -5, 0, -5, 0];
        let raw = unsafe { vld1q_u8(p_ptr.add(byte_pos)) };
        let words = vshlq_u16(
            vreinterpretq_u16_u8(vqtbl1q_u8(raw, unsafe { vld1q_u8(PAIR_SHUF.as_ptr()) })),
            unsafe { vld1q_s16(HSHIFT.as_ptr()) },
        );
        let shifted = vshlq_u8(vreinterpretq_u8_u16(words), unsafe {
            vld1q_s8(BSHR.as_ptr())
        });
        unsafe { vst1q_u8(out_ptr.add(idx), vqtbl1q_u8(c2s16, vandq_u8(shifted, m7))) };
        idx += 16;
    }
    while idx + 8 <= len {
        let codes = unsafe { flat_d3_unpack_safe(p_ptr.add((idx * 3) >> 3)) };
        unsafe { vst1_u8(out_ptr.add(idx), vtbl1_u8(c2s8, codes)) };
        idx += 8;
    }
    unpack_flat_tail_scalar(3, idx, len, packed, c2s, out);
}

#[target_feature(enable = "neon")]
pub(in crate::simd) unsafe fn unpack_flat_d4_neon(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    static DUP_TAB: [u8; 16] = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7];
    static SHIFT_TAB: [i8; 16] = [0, -4, 0, -4, 0, -4, 0, -4, 0, -4, 0, -4, 0, -4, 0, -4];
    let tab = unsafe { vld1q_u8(c2s.as_ptr()) };
    let m0f = vdupq_n_u8(0x0F);
    let p_ptr = packed.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut idx = 0usize;

    while idx + 64 <= len {
        let v0 = unsafe { vld1q_u8(p_ptr.add(idx >> 1)) };
        let v1 = unsafe { vld1q_u8(p_ptr.add((idx >> 1) + 16)) };
        let lo0 = vqtbl1q_u8(tab, vandq_u8(v0, m0f));
        let hi0 = vqtbl1q_u8(tab, vshrq_n_u8::<4>(v0));
        let lo1 = vqtbl1q_u8(tab, vandq_u8(v1, m0f));
        let hi1 = vqtbl1q_u8(tab, vshrq_n_u8::<4>(v1));
        unsafe {
            vst1q_u8(out_ptr.add(idx), vzip1q_u8(lo0, hi0));
            vst1q_u8(out_ptr.add(idx + 16), vzip2q_u8(lo0, hi0));
            vst1q_u8(out_ptr.add(idx + 32), vzip1q_u8(lo1, hi1));
            vst1q_u8(out_ptr.add(idx + 48), vzip2q_u8(lo1, hi1));
        }
        idx += 64;
    }
    while idx + 32 <= len {
        let vec = unsafe { vld1q_u8(p_ptr.add(idx >> 1)) };
        let lo = vqtbl1q_u8(tab, vandq_u8(vec, m0f));
        let hi = vqtbl1q_u8(tab, vshrq_n_u8::<4>(vec));
        unsafe {
            vst1q_u8(out_ptr.add(idx), vzip1q_u8(lo, hi));
            vst1q_u8(out_ptr.add(idx + 16), vzip2q_u8(lo, hi));
        }
        idx += 32;
    }
    while idx + 16 <= len {
        let raw = unsafe { p_ptr.add(idx >> 1).cast::<u64>().read_unaligned() }.to_le();
        let bm_lo = vreinterpretq_u8_u64(vsetq_lane_u64::<0>(raw, vdupq_n_u64(0)));
        let dup = vqtbl1q_u8(bm_lo, unsafe { vld1q_u8(DUP_TAB.as_ptr()) });
        let codes = vandq_u8(vshlq_u8(dup, unsafe { vld1q_s8(SHIFT_TAB.as_ptr()) }), m0f);
        unsafe { vst1q_u8(out_ptr.add(idx), vqtbl1q_u8(tab, codes)) };
        idx += 16;
    }
    unpack_flat_tail_scalar(4, idx, len, packed, c2s, out);
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn flat_d5_unpack_safe(bm_ptr: *const u8) -> uint8x8_t {
    static SHUF_TAB: [u8; 16] = [0, 1, 0, 1, 0, 1, 1, 2, 2, 3, 2, 3, 3, 4, 3, 4];
    static SHIFT_TAB: [i16; 8] = [0, -5, -10, -7, -4, -9, -6, -11];
    let mut bm_lo = vdupq_n_u8(0);
    bm_lo = vsetq_lane_u8::<0>(unsafe { *bm_ptr }, bm_lo);
    bm_lo = vsetq_lane_u8::<1>(unsafe { *bm_ptr.add(1) }, bm_lo);
    bm_lo = vsetq_lane_u8::<2>(unsafe { *bm_ptr.add(2) }, bm_lo);
    bm_lo = vsetq_lane_u8::<3>(unsafe { *bm_ptr.add(3) }, bm_lo);
    bm_lo = vsetq_lane_u8::<4>(unsafe { *bm_ptr.add(4) }, bm_lo);
    let shuffled = vqtbl1q_u8(bm_lo, unsafe { vld1q_u8(SHUF_TAB.as_ptr()) });
    let shifted = vshlq_u16(vreinterpretq_u16_u8(shuffled), unsafe {
        vld1q_s16(SHIFT_TAB.as_ptr())
    });
    vmovn_u16(vandq_u16(shifted, vdupq_n_u16(0x1F)))
}

#[target_feature(enable = "neon")]
pub(in crate::simd) unsafe fn unpack_flat_d5_neon(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    let c2s_vec = uint8x16x2_t(unsafe { vld1q_u8(c2s.as_ptr()) }, unsafe {
        vld1q_u8(c2s.as_ptr().add(16))
    });
    let p_ptr = packed.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut idx = 0usize;
    let mut byte_pos = 0usize;

    if len >= 16 && packed.len() >= 16 {
        static PAIR_SHUF: [u8; 16] = [0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9];
        static HSHIFT: [i16; 8] = [3, 1, -1, -3, 3, 1, -1, -3];
        static BSHR: [i8; 16] = [-3, 0, -3, 0, -3, 0, -3, 0, -3, 0, -3, 0, -3, 0, -3, 0];
        let shuf = unsafe { vld1q_u8(PAIR_SHUF.as_ptr()) };
        let hshift = unsafe { vld1q_s16(HSHIFT.as_ptr()) };
        let bshr = unsafe { vld1q_s8(BSHR.as_ptr()) };
        let m31 = vdupq_n_u8(0x1F);
        while idx + 32 <= len && byte_pos + 26 <= packed.len() {
            let r0 = unsafe { vld1q_u8(p_ptr.add(byte_pos)) };
            let r1 = unsafe { vld1q_u8(p_ptr.add(byte_pos + 10)) };
            let w0 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(r0, shuf)), hshift);
            let w1 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(r1, shuf)), hshift);
            let c0 = vandq_u8(vshlq_u8(vreinterpretq_u8_u16(w0), bshr), m31);
            let c1 = vandq_u8(vshlq_u8(vreinterpretq_u8_u16(w1), bshr), m31);
            unsafe {
                vst1q_u8(out_ptr.add(idx), vqtbl2q_u8(c2s_vec, c0));
                vst1q_u8(out_ptr.add(idx + 16), vqtbl2q_u8(c2s_vec, c1));
            }
            idx += 32;
            byte_pos += 20;
        }
        while idx + 16 <= len && byte_pos + 16 <= packed.len() {
            let raw = unsafe { vld1q_u8(p_ptr.add(byte_pos)) };
            let words = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, shuf)), hshift);
            let codes = vandq_u8(vshlq_u8(vreinterpretq_u8_u16(words), bshr), m31);
            unsafe { vst1q_u8(out_ptr.add(idx), vqtbl2q_u8(c2s_vec, codes)) };
            idx += 16;
            byte_pos += 10;
        }
    }
    while idx + 8 <= len {
        let codes = unsafe { flat_d5_unpack_safe(p_ptr.add((idx * 5) >> 3)) };
        unsafe { vst1_u8(out_ptr.add(idx), vqtbl2_u8(c2s_vec, codes)) };
        idx += 8;
    }
    unpack_flat_tail_scalar(5, idx, len, packed, c2s, out);
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn flat_d6_unpack_safe(bm_ptr: *const u8) -> uint8x8_t {
    static SHUF_TAB: [u8; 16] = [0, 1, 0, 1, 1, 2, 1, 2, 3, 4, 3, 4, 4, 5, 4, 5];
    static SHIFT_TAB: [i16; 8] = [0, -6, -4, -10, 0, -6, -4, -10];
    let mut bm_lo = vdupq_n_u8(0);
    bm_lo = vsetq_lane_u8::<0>(unsafe { *bm_ptr }, bm_lo);
    bm_lo = vsetq_lane_u8::<1>(unsafe { *bm_ptr.add(1) }, bm_lo);
    bm_lo = vsetq_lane_u8::<2>(unsafe { *bm_ptr.add(2) }, bm_lo);
    bm_lo = vsetq_lane_u8::<3>(unsafe { *bm_ptr.add(3) }, bm_lo);
    bm_lo = vsetq_lane_u8::<4>(unsafe { *bm_ptr.add(4) }, bm_lo);
    bm_lo = vsetq_lane_u8::<5>(unsafe { *bm_ptr.add(5) }, bm_lo);
    let shuffled = vqtbl1q_u8(bm_lo, unsafe { vld1q_u8(SHUF_TAB.as_ptr()) });
    let shifted = vshlq_u16(vreinterpretq_u16_u8(shuffled), unsafe {
        vld1q_s16(SHIFT_TAB.as_ptr())
    });
    vmovn_u16(vandq_u16(shifted, vdupq_n_u16(0x3F)))
}

#[target_feature(enable = "neon")]
pub(in crate::simd) unsafe fn unpack_flat_d6_neon(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    let c2s_vec = unsafe { load_lut64_neon(c2s.as_ptr()) };
    let p_ptr = packed.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut idx = 0usize;
    let mut byte_pos = 0usize;

    if len >= 16 && packed.len() >= 16 {
        static PAIR_SHUF: [u8; 16] = [0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11];
        static HSHIFT: [i16; 8] = [2, -2, 2, -2, 2, -2, 2, -2];
        static BSHR: [i8; 16] = [-2, 0, -2, 0, -2, 0, -2, 0, -2, 0, -2, 0, -2, 0, -2, 0];
        let shuf = unsafe { vld1q_u8(PAIR_SHUF.as_ptr()) };
        let hshift = unsafe { vld1q_s16(HSHIFT.as_ptr()) };
        let bshr = unsafe { vld1q_s8(BSHR.as_ptr()) };
        let m63 = vdupq_n_u8(0x3F);
        while idx + 32 <= len && byte_pos + 28 <= packed.len() {
            let r0 = unsafe { vld1q_u8(p_ptr.add(byte_pos)) };
            let r1 = unsafe { vld1q_u8(p_ptr.add(byte_pos + 12)) };
            let w0 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(r0, shuf)), hshift);
            let w1 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(r1, shuf)), hshift);
            let c0 = vandq_u8(vshlq_u8(vreinterpretq_u8_u16(w0), bshr), m63);
            let c1 = vandq_u8(vshlq_u8(vreinterpretq_u8_u16(w1), bshr), m63);
            unsafe {
                vst1q_u8(out_ptr.add(idx), vqtbl4q_u8(c2s_vec, c0));
                vst1q_u8(out_ptr.add(idx + 16), vqtbl4q_u8(c2s_vec, c1));
            }
            idx += 32;
            byte_pos += 24;
        }
        while idx + 16 <= len && byte_pos + 16 <= packed.len() {
            let raw = unsafe { vld1q_u8(p_ptr.add(byte_pos)) };
            let words = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, shuf)), hshift);
            let codes = vandq_u8(vshlq_u8(vreinterpretq_u8_u16(words), bshr), m63);
            unsafe { vst1q_u8(out_ptr.add(idx), vqtbl4q_u8(c2s_vec, codes)) };
            idx += 16;
            byte_pos += 12;
        }
    }
    while idx + 8 <= len {
        let codes = unsafe { flat_d6_unpack_safe(p_ptr.add((idx * 6) >> 3)) };
        unsafe { vst1_u8(out_ptr.add(idx), vqtbl4_u8(c2s_vec, codes)) };
        idx += 8;
    }
    unpack_flat_tail_scalar(6, idx, len, packed, c2s, out);
}

/// 16-wide `ryg` NEON D=7 flat unpack (`neon.h:616-676`).
#[target_feature(enable = "neon")]
pub(in crate::simd) unsafe fn unpack_flat_d7_neon(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 256],
    out: &mut [u8],
) {
    static GATHER_LO: [u8; 16] = [0, 1, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7];
    static GATHER_HI: [u8; 16] = [7, 8, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14];
    static SHIFT_D7: [i16; 8] = [0, -7, -6, -5, -4, -3, -2, -1];

    let lo = unsafe { load_lut64_neon(c2s.as_ptr()) };
    let hi = unsafe { load_lut64_neon(c2s.as_ptr().add(64)) };
    let sub64 = vdupq_n_u8(64);
    let m7f = vdupq_n_u8(0x7F);
    let g_lo = unsafe { vld1q_u8(GATHER_LO.as_ptr()) };
    let g_hi = unsafe { vld1q_u8(GATHER_HI.as_ptr()) };
    let sh = unsafe { vld1q_s16(SHIFT_D7.as_ptr()) };

    let p_ptr = packed.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut idx = 0usize;
    let mut byte_pos = 0usize;
    while idx + 32 <= len && byte_pos + 30 <= packed.len() {
        let win0 = unsafe { vld1q_u8(p_ptr.add(byte_pos)) };
        let win1 = unsafe { vld1q_u8(p_ptr.add(byte_pos + 14)) };
        let vl0 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(win0, g_lo)), sh);
        let vh0 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(win0, g_hi)), sh);
        let vl1 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(win1, g_lo)), sh);
        let vh1 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(win1, g_hi)), sh);
        let c0 = vandq_u8(
            vuzp1q_u8(vreinterpretq_u8_u16(vl0), vreinterpretq_u8_u16(vh0)),
            m7f,
        );
        let c1 = vandq_u8(
            vuzp1q_u8(vreinterpretq_u8_u16(vl1), vreinterpretq_u8_u16(vh1)),
            m7f,
        );
        let s0 = vorrq_u8(vqtbl4q_u8(lo, c0), vqtbl4q_u8(hi, vsubq_u8(c0, sub64)));
        let s1 = vorrq_u8(vqtbl4q_u8(lo, c1), vqtbl4q_u8(hi, vsubq_u8(c1, sub64)));
        unsafe {
            vst1q_u8(out_ptr.add(idx), s0);
            vst1q_u8(out_ptr.add(idx + 16), s1);
        }
        idx += 32;
        byte_pos += 28;
    }
    while idx + 16 <= len && byte_pos + 16 <= packed.len() {
        let win = unsafe { vld1q_u8(p_ptr.add(byte_pos)) };
        let vl = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(win, g_lo)), sh);
        let vh = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(win, g_hi)), sh);
        let codes = vandq_u8(
            vuzp1q_u8(vreinterpretq_u8_u16(vl), vreinterpretq_u8_u16(vh)),
            m7f,
        );
        let syms = vorrq_u8(
            vqtbl4q_u8(lo, codes),
            vqtbl4q_u8(hi, vsubq_u8(codes, sub64)),
        );
        unsafe { vst1q_u8(out_ptr.add(idx), syms) };
        idx += 16;
        byte_pos += 14;
    }
    while idx < len {
        let bit = idx * 7;
        let b = bit >> 3;
        let lo_b = u16::from(packed[b]);
        let hi_b = packed.get(b + 1).copied().map_or(0, u16::from);
        let code = ((lo_b | (hi_b << 8)) >> (bit & 7)) & 0x7F;
        out[idx] = c2s[usize::from(code)];
        idx += 1;
    }
}

static COMPACT_D5: [u8; 16] = [
    1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
];

static COMPACT_D6: [u8; 16] = [
    1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 0xFF, 0xFF, 0xFF, 0xFF,
];

static COMPACT_D7: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 0xFF, 0xFF];

#[target_feature(enable = "neon")]
#[inline]
unsafe fn pack_flat_d567_neon<const D: usize, const SHR64: bool>(
    ranks: &[u8],
    base_rank: u8,
    out_ptr: *mut u8,
    total_bytes: usize,
    compact_tab: &[u8; 16],
) -> usize {
    let sh1: [i8; 16] = const {
        let s = (8 - D) as i8;
        [s, 0, s, 0, s, 0, s, 0, s, 0, s, 0, s, 0, s, 0]
    };
    let sh2: [i16; 8] = const {
        let s = (8 - D) as i16;
        [s, -s, s, -s, s, -s, s, -s]
    };
    let sh3: [i32; 4] = const {
        let s = (2 * (8 - D)) as i32;
        [s, -s, s, -s]
    };
    let s1 = unsafe { vld1q_s8(sh1.as_ptr()) };
    let s2 = unsafe { vld1q_s16(sh2.as_ptr()) };
    let s3 = unsafe { vld1q_s32(sh3.as_ptr()) };
    let compact = unsafe { vld1q_u8(compact_tab.as_ptr()) };
    let vbase = vdupq_n_u8(base_rank);
    let vmask = vdupq_n_u8(((1u16 << D) - 1) as u8);
    let len = ranks.len();
    let r_ptr = ranks.as_ptr();
    let bytes16 = 2 * D;
    let mut idx = 0usize;

    while idx + 32 <= len && ((idx * D) >> 3) + bytes16 + 16 <= total_bytes {
        let c0 = vandq_u8(vsubq_u8(unsafe { vld1q_u8(r_ptr.add(idx)) }, vbase), vmask);
        let c1 = vandq_u8(
            vsubq_u8(unsafe { vld1q_u8(r_ptr.add(idx + 16)) }, vbase),
            vmask,
        );
        let a16 = vreinterpretq_u16_u8(vshlq_u8(c0, s1));
        let b16 = vreinterpretq_u16_u8(vshlq_u8(c1, s1));
        let a32 = vreinterpretq_u32_u16(vshlq_u16(a16, s2));
        let b32 = vreinterpretq_u32_u16(vshlq_u16(b16, s2));
        let mut a64 = vreinterpretq_u64_u32(vshlq_u32(a32, s3));
        let mut b64 = vreinterpretq_u64_u32(vshlq_u32(b32, s3));
        if SHR64 {
            a64 = vshrq_n_u64::<4>(a64);
            b64 = vshrq_n_u64::<4>(b64);
        }
        let dst_off = (idx * D) >> 3;
        unsafe {
            vst1q_u8(
                out_ptr.add(dst_off),
                vqtbl1q_u8(vreinterpretq_u8_u64(a64), compact),
            );
            vst1q_u8(
                out_ptr.add(dst_off + bytes16),
                vqtbl1q_u8(vreinterpretq_u8_u64(b64), compact),
            );
        }
        idx += 32;
    }
    while idx + 16 <= len && ((idx * D) >> 3) + 16 <= total_bytes {
        let cb = vandq_u8(vsubq_u8(unsafe { vld1q_u8(r_ptr.add(idx)) }, vbase), vmask);
        let w16 = vreinterpretq_u16_u8(vshlq_u8(cb, s1));
        let w32 = vreinterpretq_u32_u16(vshlq_u16(w16, s2));
        let mut w64 = vreinterpretq_u64_u32(vshlq_u32(w32, s3));
        if SHR64 {
            w64 = vshrq_n_u64::<4>(w64);
        }
        unsafe {
            vst1q_u8(
                out_ptr.add((idx * D) >> 3),
                vqtbl1q_u8(vreinterpretq_u8_u64(w64), compact),
            );
        }
        idx += 16;
    }
    idx
}

/// NEON SIMD flat packers for `D in 2..=7` (`neon.h:1189-1291` + `neon_pack.h`).
///
/// # Safety
/// `out_ptr` must be valid for `total_bytes` byte writes.
#[target_feature(enable = "neon")]
pub(in crate::simd) unsafe fn pack_flat_codes_neon(
    depth: u8,
    ranks: &[u8],
    base_rank: u8,
    out_ptr: *mut u8,
    total_bytes: usize,
) -> usize {
    let len = ranks.len();
    let r_ptr = ranks.as_ptr();
    let mut idx = 0usize;

    match depth {
        2 => {
            static SHIFTS_D2: [i8; 16] = [0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6];
            let sh = unsafe { vld1q_s8(SHIFTS_D2.as_ptr()) };
            let b85 = vdupq_n_u8(85u8.wrapping_mul(base_rank));
            while idx + 64 <= len {
                let b0 = vshlq_u8(unsafe { vld1q_u8(r_ptr.add(idx)) }, sh);
                let b1 = vshlq_u8(unsafe { vld1q_u8(r_ptr.add(idx + 16)) }, sh);
                let b2 = vshlq_u8(unsafe { vld1q_u8(r_ptr.add(idx + 32)) }, sh);
                let b3 = vshlq_u8(unsafe { vld1q_u8(r_ptr.add(idx + 48)) }, sh);
                let folded = vpaddq_u8(vpaddq_u8(b0, b1), vpaddq_u8(b2, b3));
                unsafe { vst1q_u8(out_ptr.add(idx >> 2), vsubq_u8(folded, b85)) };
                idx += 64;
            }
            while idx + 16 <= len {
                let b0 = vshlq_u8(unsafe { vld1q_u8(r_ptr.add(idx)) }, sh);
                let s1 = vpaddq_u8(b0, b0);
                let s2 = vsubq_u8(vpaddq_u8(s1, s1), b85);
                let packed4 = vgetq_lane_u32::<0>(vreinterpretq_u32_u8(s2));
                unsafe {
                    out_ptr
                        .add(idx >> 2)
                        .cast::<u32>()
                        .write_unaligned(packed4.to_le());
                };
                idx += 16;
            }
        }
        3 => {
            static SHIFTS_P: [i8; 16] = [0, 3, 0, 3, 0, 3, 0, 3, 0, 3, 0, 3, 0, 3, 0, 3];
            static SHIFTS_1: [i8; 16] = [2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0];
            static SHIFTS_2: [i16; 8] = [2, -2, 2, -2, 2, -2, 2, -2];
            static SHIFTS_4: [i32; 4] = [4, -4, 4, -4];
            let shp = unsafe { vld1q_s8(SHIFTS_P.as_ptr()) };
            let b9 = vdupq_n_u8(9u8.wrapping_mul(base_rank));
            let s1 = unsafe { vld1q_s8(SHIFTS_1.as_ptr()) };
            let s2 = unsafe { vld1q_s16(SHIFTS_2.as_ptr()) };
            let s3 = unsafe { vld1q_s32(SHIFTS_4.as_ptr()) };
            let compact = unsafe { vld1q_u8(COMPACT_D6.as_ptr()) };
            while idx + 32 <= len && ((idx * 3) >> 3) + 16 <= total_bytes {
                let b0 = vshlq_u8(unsafe { vld1q_u8(r_ptr.add(idx)) }, shp);
                let b1 = vshlq_u8(unsafe { vld1q_u8(r_ptr.add(idx + 16)) }, shp);
                let pair = vsubq_u8(vpaddq_u8(b0, b1), b9);
                let w16 = vreinterpretq_u16_u8(vshlq_u8(pair, s1));
                let w32 = vreinterpretq_u32_u16(vshlq_u16(w16, s2));
                let w64 = vreinterpretq_u64_u32(vshlq_u32(w32, s3));
                unsafe {
                    vst1q_u8(
                        out_ptr.add((idx * 3) >> 3),
                        vqtbl1q_u8(vreinterpretq_u8_u64(w64), compact),
                    );
                }
                idx += 32;
            }
        }
        4 => {
            static SHIFTS_D4: [i8; 16] = [0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4];
            let sh = unsafe { vld1q_s8(SHIFTS_D4.as_ptr()) };
            let b17 = vdupq_n_u8(17u8.wrapping_mul(base_rank));
            while idx + 32 <= len {
                let b0 = vshlq_u8(unsafe { vld1q_u8(r_ptr.add(idx)) }, sh);
                let b1 = vshlq_u8(unsafe { vld1q_u8(r_ptr.add(idx + 16)) }, sh);
                unsafe { vst1q_u8(out_ptr.add(idx >> 1), vsubq_u8(vpaddq_u8(b0, b1), b17)) };
                idx += 32;
            }
            while idx + 16 <= len {
                let b0 = vshlq_u8(unsafe { vld1q_u8(r_ptr.add(idx)) }, sh);
                let folded = vsubq_u8(vpaddq_u8(b0, b0), b17);
                unsafe { vst1_u8(out_ptr.add(idx >> 1), vget_low_u8(folded)) };
                idx += 16;
            }
        }
        5 => {
            return unsafe {
                pack_flat_d567_neon::<5, true>(ranks, base_rank, out_ptr, total_bytes, &COMPACT_D5)
            };
        }
        6 => {
            return unsafe {
                pack_flat_d567_neon::<6, false>(ranks, base_rank, out_ptr, total_bytes, &COMPACT_D6)
            };
        }
        7 => {
            return unsafe {
                pack_flat_d567_neon::<7, true>(ranks, base_rank, out_ptr, total_bytes, &COMPACT_D7)
            };
        }
        _ => {}
    }
    idx
}

/// Fused NEON 256-entry LUT lookup + flat bit-packing (`depth in 2..=7, base_rank == 0`) directly
/// from `symbols` into `out_ptr` (`cap_bytes` capacity), skipping `ranks_root` entirely.
///
/// # Safety
/// The CPU must support NEON and `out_ptr` must be valid for `cap_bytes` byte writes.
#[target_feature(enable = "neon")]
pub(in crate::simd) unsafe fn encode_flat_root_neon<const CHECK_FF: bool>(
    depth: u8,
    symbols: &[u8],
    lut: &[u8; 256],
    out_ptr: *mut u8,
    cap_bytes: usize,
) -> core::result::Result<usize, ()> {
    let len = symbols.len();
    let lp = lut.as_ptr();
    // SAFETY: `lut` holds 256 bytes (`4 * 64`).
    let (t0, t1, t2, t3) = unsafe {
        (
            load_lut64_neon(lp),
            load_lut64_neon(lp.add(64)),
            load_lut64_neon(lp.add(128)),
            load_lut64_neon(lp.add(192)),
        )
    };
    let s64 = vdupq_n_u8(64);
    let s128 = vdupq_n_u8(128);
    let s192 = vdupq_n_u8(192);
    let vff = vdupq_n_u8(0xFF);
    let mut err = vdupq_n_u8(0);
    let sp = symbols.as_ptr();
    let mut idx = 0usize;

    macro_rules! lookup16 {
        ($off:expr) => {
            lut256_lookup_16(vld1q_u8(sp.add($off)), t0, t1, t2, t3, s64, s128, s192)
        };
    }

    macro_rules! encode_d567 {
        ($d:literal, $shr64:expr, $compact:expr) => {{
            const S: i8 = 8 - $d;
            const S16: i16 = 8 - $d;
            const S32: i32 = 2 * (8 - $d);
            const BYTES16: usize = 2 * $d;
            static SH1: [i8; 16] = [S, 0, S, 0, S, 0, S, 0, S, 0, S, 0, S, 0, S, 0];
            static SH2: [i16; 8] = [S16, -S16, S16, -S16, S16, -S16, S16, -S16];
            static SH3: [i32; 4] = [S32, -S32, S32, -S32];
            let s1 = unsafe { vld1q_s8(SH1.as_ptr()) };
            let s2 = unsafe { vld1q_s16(SH2.as_ptr()) };
            let s3 = unsafe { vld1q_s32(SH3.as_ptr()) };
            let compact = unsafe { vld1q_u8($compact.as_ptr()) };
            let vmask = vdupq_n_u8(((1u16 << $d) - 1) as u8);
            while idx + 32 <= len && ((idx * $d) >> 3) + BYTES16 + 16 <= cap_bytes {
                unsafe {
                    let m0 = lookup16!(idx);
                    let m1 = lookup16!(idx + 16);
                    if CHECK_FF {
                        err = vorrq_u8(err, vorrq_u8(vceqq_u8(m0, vff), vceqq_u8(m1, vff)));
                    }
                    let c0 = if CHECK_FF { vandq_u8(m0, vmask) } else { m0 };
                    let c1 = if CHECK_FF { vandq_u8(m1, vmask) } else { m1 };
                    let a16 = vreinterpretq_u16_u8(vshlq_u8(c0, s1));
                    let b16 = vreinterpretq_u16_u8(vshlq_u8(c1, s1));
                    let a32 = vreinterpretq_u32_u16(vshlq_u16(a16, s2));
                    let b32 = vreinterpretq_u32_u16(vshlq_u16(b16, s2));
                    let mut a64 = vreinterpretq_u64_u32(vshlq_u32(a32, s3));
                    let mut b64 = vreinterpretq_u64_u32(vshlq_u32(b32, s3));
                    if $shr64 {
                        a64 = vshrq_n_u64::<4>(a64);
                        b64 = vshrq_n_u64::<4>(b64);
                    }
                    let dst_off = (idx * $d) >> 3;
                    vst1q_u8(
                        out_ptr.add(dst_off),
                        vqtbl1q_u8(vreinterpretq_u8_u64(a64), compact),
                    );
                    vst1q_u8(
                        out_ptr.add(dst_off + BYTES16),
                        vqtbl1q_u8(vreinterpretq_u8_u64(b64), compact),
                    );
                }
                idx += 32;
            }
        }};
    }

    match depth {
        2 => {
            static SH: [i8; 16] = [0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6];
            let sh = unsafe { vld1q_s8(SH.as_ptr()) };
            while idx + 64 <= len {
                unsafe {
                    let m0 = lookup16!(idx);
                    let m1 = lookup16!(idx + 16);
                    let m2 = lookup16!(idx + 32);
                    let m3 = lookup16!(idx + 48);
                    if CHECK_FF {
                        let e01 = vorrq_u8(vceqq_u8(m0, vff), vceqq_u8(m1, vff));
                        let e23 = vorrq_u8(vceqq_u8(m2, vff), vceqq_u8(m3, vff));
                        err = vorrq_u8(err, vorrq_u8(e01, e23));
                    }
                    let folded = vpaddq_u8(
                        vpaddq_u8(vshlq_u8(m0, sh), vshlq_u8(m1, sh)),
                        vpaddq_u8(vshlq_u8(m2, sh), vshlq_u8(m3, sh)),
                    );
                    vst1q_u8(out_ptr.add(idx >> 2), folded);
                }
                idx += 64;
            }
        }
        3 => {
            static SHP: [i8; 16] = [0, 3, 0, 3, 0, 3, 0, 3, 0, 3, 0, 3, 0, 3, 0, 3];
            static S1: [i8; 16] = [2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0];
            static S2: [i16; 8] = [2, -2, 2, -2, 2, -2, 2, -2];
            static S3: [i32; 4] = [4, -4, 4, -4];
            let shp = unsafe { vld1q_s8(SHP.as_ptr()) };
            let s1 = unsafe { vld1q_s8(S1.as_ptr()) };
            let s2 = unsafe { vld1q_s16(S2.as_ptr()) };
            let s3 = unsafe { vld1q_s32(S3.as_ptr()) };
            let compact = unsafe { vld1q_u8(COMPACT_D6.as_ptr()) };
            while idx + 32 <= len && ((idx * 3) >> 3) + 16 <= cap_bytes {
                unsafe {
                    let m0 = lookup16!(idx);
                    let m1 = lookup16!(idx + 16);
                    if CHECK_FF {
                        err = vorrq_u8(err, vorrq_u8(vceqq_u8(m0, vff), vceqq_u8(m1, vff)));
                    }
                    let pair = vpaddq_u8(vshlq_u8(m0, shp), vshlq_u8(m1, shp));
                    let w16 = vreinterpretq_u16_u8(vshlq_u8(pair, s1));
                    let w32 = vreinterpretq_u32_u16(vshlq_u16(w16, s2));
                    let w64 = vreinterpretq_u64_u32(vshlq_u32(w32, s3));
                    vst1q_u8(
                        out_ptr.add((idx * 3) >> 3),
                        vqtbl1q_u8(vreinterpretq_u8_u64(w64), compact),
                    );
                }
                idx += 32;
            }
        }
        4 => {
            static SH: [i8; 16] = [0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4];
            let sh = unsafe { vld1q_s8(SH.as_ptr()) };
            while idx + 64 <= len {
                unsafe {
                    let m0 = lookup16!(idx);
                    let m1 = lookup16!(idx + 16);
                    let m2 = lookup16!(idx + 32);
                    let m3 = lookup16!(idx + 48);
                    if CHECK_FF {
                        let e01 = vorrq_u8(vceqq_u8(m0, vff), vceqq_u8(m1, vff));
                        let e23 = vorrq_u8(vceqq_u8(m2, vff), vceqq_u8(m3, vff));
                        err = vorrq_u8(err, vorrq_u8(e01, e23));
                    }
                    vst1q_u8(
                        out_ptr.add(idx >> 1),
                        vpaddq_u8(vshlq_u8(m0, sh), vshlq_u8(m1, sh)),
                    );
                    vst1q_u8(
                        out_ptr.add((idx >> 1) + 16),
                        vpaddq_u8(vshlq_u8(m2, sh), vshlq_u8(m3, sh)),
                    );
                }
                idx += 64;
            }
            while idx + 32 <= len {
                unsafe {
                    let m0 = lookup16!(idx);
                    let m1 = lookup16!(idx + 16);
                    if CHECK_FF {
                        err = vorrq_u8(err, vorrq_u8(vceqq_u8(m0, vff), vceqq_u8(m1, vff)));
                    }
                    vst1q_u8(
                        out_ptr.add(idx >> 1),
                        vpaddq_u8(vshlq_u8(m0, sh), vshlq_u8(m1, sh)),
                    );
                }
                idx += 32;
            }
        }
        5 => encode_d567!(5, true, COMPACT_D5),
        6 => encode_d567!(6, false, COMPACT_D6),
        7 => encode_d567!(7, true, COMPACT_D7),
        _ => {}
    }

    if CHECK_FF && vmaxvq_u8(err) != 0 {
        return Err(());
    }
    Ok(idx)
}

/// Each row of a vertical tile holds 64 consecutive codes at one bit offset.
/// Decode 16 lanes at a time, keeping the codes in registers until the table lookup.
pub(in crate::simd) fn unpack_vertical<const D: usize>(
    packed: &[u8],
    lut: &[u8; 256],
    out: &mut [u8],
) {
    const { assert!(D >= 2 && D <= 7) };
    let rows = crate::vertical::rows(D);
    let tile = 64 * rows;
    assert!(out.len().is_multiple_of(tile));
    assert_eq!(packed.len(), out.len() / 8 * D);
    // SAFETY: NEON is enabled for this module. All table loads lie within
    // the first 128 bytes of lut. Unused tables fold away at each depth.
    unsafe {
        let mask = vdupq_n_u8((1 << D) - 1);
        // The middle byte of a Flat3 tile holds codes 3 and 4 in bits
        // 1..=3 and 4..=6. Index by nibble and let the tables ignore
        // the extra low and high bit, respectively.
        let small = if D == 3 {
            let eight = vld1_u8(lut.as_ptr());
            vcombine_u8(eight, eight)
        } else {
            vld1q_u8(lut.as_ptr())
        };
        let doubled = vzip1q_u8(small, small);
        let pair = vld1q_u8_x2(lut.as_ptr());
        let low = vld1q_u8_x4(lut.as_ptr());
        let high = vld1q_u8_x4(lut.as_ptr().add(64));
        for (src, dst) in packed
            .chunks_exact(tile / 8 * D)
            .zip(out.chunks_exact_mut(tile))
        {
            let mut unpack_group = |row: usize, lane: usize| {
                let bit = row * D;
                let offset = bit / 8 * 64 + lane;
                let shift = (bit % 8) as i8;
                // A crossing code always has another 64-byte row in this
                // tile. Each load and store stays within its lane group.
                let first = vld1q_u8(src.as_ptr().add(offset));
                let mut codes = vshlq_u8(first, vdupq_n_s8(-shift));
                if bit % 8 + D > 8 {
                    let next = vld1q_u8(src.as_ptr().add(offset + 64));
                    // Flat5 straddles four byte boundaries per tile. Insert
                    // the high bits above the 1..=4 bits retained from first.
                    codes = match (D, 8 - shift) {
                        (5, 1) => vsliq_n_u8::<1>(codes, next),
                        (5, 2) => vsliq_n_u8::<2>(codes, next),
                        (5, 3) => vsliq_n_u8::<3>(codes, next),
                        (5, 4) => vsliq_n_u8::<4>(codes, next),
                        _ => vorrq_u8(codes, vshlq_u8(next, vdupq_n_s8(8 - shift))),
                    };
                }
                let idx = vandq_u8(codes, mask);
                let symbols = match D {
                    3 if row == 3 => vqtbl1q_u8(doubled, vandq_u8(first, vdupq_n_u8(15))),
                    3 if row == 4 => vqtbl1q_u8(small, codes),
                    2..=4 => vqtbl1q_u8(small, idx),
                    5 => vqtbl2q_u8(pair, idx),
                    6 => vqtbl4q_u8(low, idx),
                    _ => vqtbx4q_u8(vqtbl4q_u8(low, idx), high, vsubq_u8(idx, vdupq_n_u8(64))),
                };
                vst1q_u8(dst.as_mut_ptr().add(row * 64 + lane), symbols);
            };
            if D == 3 || D == 5 {
                // Finish each 64-byte output row before moving to the next.
                // This keeps the three- and five-bit unpackers fast on unaligned destinations.
                for row in 0..rows {
                    for lane in [0, 16, 32, 48] {
                        unpack_group(row, lane);
                    }
                }
            } else {
                for lane in [0, 16, 32, 48] {
                    for row in 0..rows {
                        unpack_group(row, lane);
                    }
                }
            }
        }
    }
}
