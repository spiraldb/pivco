// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! `aarch64` NEON SIMD decode and encode kernels for `pivco`.

mod dp;
mod encode;
mod flat;
mod merge;
mod rans;
mod spine;

use core::arch::aarch64::uint8x16_t;
use core::arch::aarch64::uint8x16x4_t;
use core::arch::aarch64::vld1q_u8;
use core::arch::aarch64::vorrq_u8;
use core::arch::aarch64::vqtbl4q_u8;
use core::arch::aarch64::vsubq_u8;

use super::tables::AlignedU8Table16;
use super::tables::AlignedU8Table32;

pub(super) use dp::dp_double_row_neon;
pub(super) use dp::dp_sweep_row_neon;
pub(super) use dp::dp_sweep_row_neon_general;
pub(super) use encode::accumulate_boolean;
pub(super) use encode::all_bytes_eq_neon;
pub(super) use encode::build_bitmap_ge_neon;
pub(super) use encode::find_first_unseen_neon;
pub(super) use encode::map_bytes_lut_bounded_neon;
pub(super) use encode::map_bytes_lut_neon;
pub(super) use encode::pack_64_bytes01_neon;
pub(super) use encode::pack_eq_bytes_neon;
pub(super) use encode::partition_one_side_neon;
pub(super) use encode::partition_ranks_neon;
pub(super) use encode::popcount_bits_neon;
pub(super) use encode::rank_before_neon;
pub(super) use flat::encode_flat_root_neon;
pub(super) use flat::pack_flat_codes_neon;
pub(super) use flat::unpack_flat_d2_neon;
pub(super) use flat::unpack_flat_d3_neon;
pub(super) use flat::unpack_flat_d4_neon;
pub(super) use flat::unpack_flat_d5_neon;
pub(super) use flat::unpack_flat_d6_neon;
pub(super) use flat::unpack_flat_d7_neon;
pub(super) use flat::unpack_vertical;
pub(super) use merge::merge_cst_cst_neon;
pub(super) use merge::merge_cst_side_neon;
pub(super) use merge::merge_vec_vec_neon;
pub(super) use rans::count_pop01238_bytes_neon;
#[cfg(target_endian = "little")]
pub(super) use rans::decode_byte_rans_neon;
#[cfg(target_endian = "little")]
pub(super) use rans::encode_byte_rans_neon;
#[cfg(target_endian = "little")]
pub(super) use rans::reverse_copy_u16_le_neon;
pub(super) use spine::encode_spine_available;
pub(super) use spine::encode_spine_bits_sve2;

static P16_COMPACT_A: AlignedU8Table16 = build_p16_compact_a();

static P16_COMPACT_B0: AlignedU8Table32 = build_p16_compact_b0();

const fn build_p16_compact_a() -> AlignedU8Table16 {
    let mut tab = [[0xFFu8; 16]; 256];
    let mut m0 = 0usize;
    while m0 < 256 {
        let mut p = 0usize;
        let mut k = 0usize;
        while k < 8 {
            if ((m0 >> k) & 1) != 0 {
                tab[m0][p] = k as u8;
                p += 1;
            }
            k += 1;
        }
        m0 += 1;
    }
    AlignedU8Table16(tab)
}

const fn build_p16_compact_b0() -> AlignedU8Table32 {
    let mut tab = [[0xFFu8; 32]; 256];
    let mut m1 = 0usize;
    while m1 < 256 {
        let mut p = 8usize;
        let mut k = 0usize;
        while k < 8 {
            if ((m1 >> k) & 1) != 0 {
                tab[m1][p] = (8 + k) as u8;
                p += 1;
            }
            k += 1;
        }
        m1 += 1;
    }
    AlignedU8Table32(tab)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn load_lut64_neon(ptr: *const u8) -> uint8x16x4_t {
    // SAFETY: Caller guarantees `ptr` is valid for 64 readable bytes.
    unsafe {
        uint8x16x4_t(
            vld1q_u8(ptr),
            vld1q_u8(ptr.add(16)),
            vld1q_u8(ptr.add(32)),
            vld1q_u8(ptr.add(48)),
        )
    }
}

const _: () = assert!(cfg!(target_endian = "little"));

static BIT_WEIGHTS_16: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn lut256_lookup_16(
    v: uint8x16_t,
    t0: uint8x16x4_t,
    t1: uint8x16x4_t,
    t2: uint8x16x4_t,
    t3: uint8x16x4_t,
    s64: uint8x16_t,
    s128: uint8x16_t,
    s192: uint8x16_t,
) -> uint8x16_t {
    // Unsigned wrap property: `v - base` (`base in {0, 64, 128, 192}`) lands in `0..64` iff
    // `base <= v < base + 64`, and wraps into `64..=255` otherwise, where `vqtbl4q_u8` yields `0`.
    let r0 = vqtbl4q_u8(t0, v);
    let r1 = vqtbl4q_u8(t1, vsubq_u8(v, s64));
    let r2 = vqtbl4q_u8(t2, vsubq_u8(v, s128));
    let r3 = vqtbl4q_u8(t3, vsubq_u8(v, s192));
    vorrq_u8(vorrq_u8(r0, r1), vorrq_u8(r2, r3))
}
