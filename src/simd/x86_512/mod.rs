// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! `x86_64` AVX-512 wavelet-tree kernels (`F`, `BW`, `DQ`, `VL`, `VBMI`, `VBMI2`, plus `BMI2`
//! and `POPCNT`).
//!
//! Merges move 64 symbols per step with `VPEXPANDB`, reading each bitmap word straight from
//! memory. Flat subtrees unpack 64 codes per step with `VPMULTISHIFTQB`, rank partitions compress
//! 64 ranks per step with `VPCOMPRESSB`, histograms accumulate bit-plane counters with `GFNI` and
//! `AVX512_BITALG`, and rANS node bitmaps encode/decode 16 lanes per step with gathers.

mod dp;
mod encode;
mod flat;
pub(crate) mod fused;
mod mask;
mod merge;
mod rans;

use core::arch::x86_64::_bzhi_u64;

pub(super) use dp::{dp_double_row_avx512, dp_sweep_row_avx512};
pub(super) use encode::{
    all_bytes_eq_avx512, histogram_tail_ice, map_bytes_lut_avx512, map_bytes_lut_bounded_avx512,
    mapped_partition, pack_eq_bytes_avx512, partition_ranks_sides_avx512, popcount_bits_ice,
};
pub(super) use flat::{
    pack_flat_codes_avx512, unpack_flat_avx512, unpack_flat_d4_avx512, unpack_vertical,
};
pub(super) use mask::{compress_masked_avx512, expand_filled_avx512, expand_repeated_ice};
pub(super) use merge::{merge_cst_cst_avx512, merge_cst_side_avx512, merge_vec_vec_avx512};
pub(super) use rans::{
    count_pop01238_bytes_ice, decode_byte_rans_avx512, encode_byte_rans_avx512,
    reverse_copy_u16_le_avx512,
};

/// Mask of the low `n` bits (`n <= 64`).
#[inline]
#[target_feature(enable = "bmi2")]
pub(crate) fn low_mask(n: usize) -> u64 {
    _bzhi_u64(u64::MAX, n as u32)
}
