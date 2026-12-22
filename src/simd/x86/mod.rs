// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! `x86_64` runtime-dispatched AVX2 + POPCNT SIMD kernels and CPUID feature detection.

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

mod dp;
mod encode;
mod flat;
mod merge;
mod rans;

use core::arch::x86_64::__m256i;
use core::arch::x86_64::_mm_loadu_si128;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_blendv_epi8;
use core::arch::x86_64::_mm256_broadcastsi128_si256;
use core::arch::x86_64::_mm256_set1_epi8;
use core::arch::x86_64::_mm256_shuffle_epi8;
use core::arch::x86_64::_mm256_slli_epi16;

pub(super) use dp::dp_double_row_avx2;
pub(super) use dp::dp_double_row_triangular_avx2;
pub(super) use dp::dp_sweep_row_avx2;
pub(super) use encode::accumulate_boolean;
pub(super) use encode::accumulate_dominant;
pub(super) use encode::all_bytes_eq_avx2;
pub(super) use encode::find_first_unseen_avx2;
pub(super) use encode::map_bytes_lut_avx2;
pub(super) use encode::map_bytes_lut_bounded_avx2;
pub(super) use encode::pack_bytes01_words_avx2;
pub(super) use encode::pack_eq_bytes_avx2;
pub(super) use encode::partition_mapped_avx2;
pub(super) use encode::partition_ranks_sides_avx2;
pub(super) use encode::popcount_bits_avx2;
pub(super) use encode::popcount_bits_popcnt;
pub(super) use flat::pack_flat_codes_avx2;
pub(super) use flat::unpack_flat_d2_avx2;
pub(super) use flat::unpack_flat_d3_avx2;
pub(super) use flat::unpack_flat_d4_avx2;
pub(super) use flat::unpack_flat_d5_avx2;
pub(super) use flat::unpack_flat_d6_avx2;
pub(super) use flat::unpack_flat_d7_avx2;
pub(super) use flat::unpack_vertical;
pub(super) use merge::merge_cst_cst_avx2;
pub(super) use merge::merge_cst_side_avx2;
pub(super) use merge::merge_cst_side_sparse_avx2;
pub(super) use merge::merge_vec_vec_avx2;
pub(super) use rans::count_pop01238_bytes_avx2;
pub(super) use rans::decode_byte_rans_avx2;
pub(super) use rans::encode_byte_rans_avx2;
pub(super) use rans::reverse_copy_u16_le_avx2;

/// Broadcasts the 16-byte rows of a `K * 16`-entry table to both 128-bit lanes, for
/// [`lut_avx2`].
#[inline]
#[target_feature(enable = "avx2")]
fn lut_rows_avx2<const K: usize>(table: &[u8]) -> [__m256i; K] {
    core::array::from_fn(|k| {
        let row: &[u8; 16] = table[16 * k..16 * k + 16]
            .try_into()
            .unwrap_or_else(|_| unreachable!("a 16-byte row"));
        // SAFETY: `row` is 16 readable bytes.
        _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(row.as_ptr().cast()) })
    })
}

/// Looks up every byte of `idx` in a `K * 16`-entry table (`K` in `{1, 2, 4, 8, 16}`): a
/// `VPSHUFB` per 16-entry row on the low four bits, then a tree of `VPBLENDVB` on bits 4 and up.
/// Bytes of `idx` must be below `K * 16` unless the caller overwrites out-of-range lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn lut_avx2<const K: usize>(rows: &[__m256i; K], idx: __m256i) -> __m256i {
    debug_assert!(matches!(K, 1 | 2 | 4 | 8 | 16));
    // When `K < 16`, in-range bytes of `idx` are `< 128` (MSB clear) so `VPSHUFB` already masks
    // to the low 4 bits; only `K == 16` needs `AND 0x0F` to clear bit 7.
    let lo = if K < 16 {
        idx
    } else {
        _mm256_and_si256(idx, _mm256_set1_epi8(0x0F))
    };
    let mut v: [__m256i; K] = core::array::from_fn(|k| _mm256_shuffle_epi8(rows[k], lo));
    // `VPBLENDVB` selects on each byte's top bit, so shift bit `b` of each byte up to bit 7.
    // A 16-bit shift is fine: the bits that cross from the low byte land below bit 7.
    let mut width = K;
    let mut shift = 3;
    while width > 1 {
        let sel = match shift {
            3 => _mm256_slli_epi16::<3>(idx),
            2 => _mm256_slli_epi16::<2>(idx),
            1 => _mm256_slli_epi16::<1>(idx),
            _ => idx,
        };
        for i in 0..width / 2 {
            v[i] = _mm256_blendv_epi8(v[2 * i], v[2 * i + 1], sel);
        }
        width /= 2;
        shift -= 1;
    }
    v[0]
}
