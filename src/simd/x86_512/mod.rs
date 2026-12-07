// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! `x86_64` AVX-512 wavelet-tree kernels (`F`, `BW`, `VL`, `VBMI`, `VBMI2`, plus `BMI2` and
//! `POPCNT`).
//!
//! Merges move 64 symbols per step with `VPEXPANDB`, reading each bitmap word straight from
//! memory. Flat subtrees unpack 64 codes per step with `VPMULTISHIFTQB`, rank partitions compress
//! 64 ranks per step with `VPCOMPRESSB`, histograms accumulate bit-plane counters with `GFNI` and
//! `AVX512_BITALG`, and rANS node bitmaps encode/decode 16 lanes per step with gathers.

mod dp;
mod encode;
mod encode_spine;
mod flat;
mod leaf;
mod merge;
mod rans;

use core::arch::x86_64::__m512i;
use core::arch::x86_64::_bzhi_u64;
use core::arch::x86_64::_mm512_loadu_si512;
use core::arch::x86_64::_mm512_maskz_loadu_epi8;
use core::arch::x86_64::_mm512_storeu_si512;
use core::mem::MaybeUninit;

pub(super) use dp::{dp_double_row_avx512, dp_sweep_row_avx512};
pub(super) use encode::{
    all_bytes_eq_avx512, histogram_tail_avx512, map_bytes_lut_avx512, map_bytes_lut_bounded_avx512,
    mapped_partition, pack_eq_bytes_avx512, partition_ranks_sides_avx512, popcount_bits_avx512,
};
pub(super) use encode_spine::encode_spine_bits_fast;
pub(super) use flat::{
    pack_flat_codes_avx512, unpack_flat_avx512, unpack_flat_d4_avx512, unpack_flat_d6_avx512,
    unpack_flat_d7_avx512,
};
pub(super) use leaf::partition_leaf_child_avx512;
pub(super) use merge::{merge_cst_cst_avx512, merge_cst_side_avx512, merge_vec_vec_avx512};
pub(super) use rans::{
    count_pop01238_bytes_avx512, decode_byte_rans_avx512, encode_byte_rans_avx512,
    reverse_copy_u16_le_avx512,
};

/// Mask of the low `n` bits (`n <= 64`).
#[inline]
#[target_feature(enable = "bmi2")]
pub(crate) fn low_mask(n: usize) -> u64 {
    _bzhi_u64(u64::MAX, n as u32)
}

/// Loads the 64-byte raw window at `start_byte`, masked to the end of `raw`.
///
/// # Safety
///
/// None beyond the target features: the load never touches bytes outside `raw`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,bmi2")]
pub(crate) unsafe fn raw_window(raw: &[u8], start_byte: usize) -> __m512i {
    if start_byte + 64 <= raw.len() {
        // SAFETY: `start_byte + 64 <= raw.len()`.
        unsafe { _mm512_loadu_si512(raw.as_ptr().add(start_byte).cast()) }
    } else {
        let avail = raw.len().saturating_sub(start_byte);
        let ptr = raw.as_ptr().wrapping_add(start_byte.min(raw.len()));
        // SAFETY: the masked load only touches `raw[start_byte..start_byte + avail]`.
        unsafe { _mm512_maskz_loadu_epi8(low_mask(avail), ptr.cast()) }
    }
}

/// Writes `map_out(src[i])` to `dst[i]`, compiled with AVX-512 so the widening and narrowing
/// loops vectorize. `dst` and `src` have equal lengths.
///
/// # Safety
///
/// The CPU supports the enabled features.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(super) unsafe fn map_into<In: Copy + Into<u64>, Out, F: Fn(u64) -> Out>(
    dst: &mut [MaybeUninit<Out>],
    src: &[In],
    map_out: F,
) {
    for (d, &s) in dst.iter_mut().zip(src) {
        d.write(map_out(s.into()));
    }
}

/// Moves an overlapping PH body toward the start of its allocation.
///
/// # Safety
/// CPU supports avx512f; both pointers share provenance over an allocation, source covers
/// `len` initialized bytes, destination covers `len` writable bytes, and dst <= src.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn shift_ph_body_left(src: *const u8, dst: *mut u8, len: usize) {
    let mut i = 0;
    // SAFETY: Complete vector batches stay in bounds. All source bytes in first batch
    // are loaded before its overlapping stores; stores cannot reach the next batch.
    unsafe {
        while i + 256 <= len {
            let first = _mm512_loadu_si512(src.add(i).cast());
            let second = _mm512_loadu_si512(src.add(i + 64).cast());
            let third = _mm512_loadu_si512(src.add(i + 128).cast());
            let fourth = _mm512_loadu_si512(src.add(i + 192).cast());
            _mm512_storeu_si512(dst.add(i).cast(), first);
            _mm512_storeu_si512(dst.add(i + 64).cast(), second);
            _mm512_storeu_si512(dst.add(i + 128).cast(), third);
            _mm512_storeu_si512(dst.add(i + 192).cast(), fourth);
            i += 256;
        }
        while i + 64 <= len {
            let v = _mm512_loadu_si512(src.add(i).cast());
            _mm512_storeu_si512(dst.add(i).cast(), v);
            i += 64;
        }
        core::ptr::copy(src.add(i), dst.add(i), len - i);
    }
}
