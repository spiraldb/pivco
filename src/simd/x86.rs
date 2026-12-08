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

use core::arch::x86_64::__m128i;
use core::arch::x86_64::__m256i;
use core::arch::x86_64::_mm_add_epi8;
use core::arch::x86_64::_mm_add_epi64;
use core::arch::x86_64::_mm_and_si128;
use core::arch::x86_64::_mm_blend_epi16;
use core::arch::x86_64::_mm_blendv_epi8;
use core::arch::x86_64::_mm_cmpeq_epi8;
use core::arch::x86_64::_mm_cvtepu8_epi32;
use core::arch::x86_64::_mm_cvtsi32_si128;
use core::arch::x86_64::_mm_cvtsi64_si128;
use core::arch::x86_64::_mm_cvtsi128_si64;
use core::arch::x86_64::_mm_insert_epi32;
use core::arch::x86_64::_mm_load_si128;
use core::arch::x86_64::_mm_loadl_epi64;
use core::arch::x86_64::_mm_loadu_si128;
use core::arch::x86_64::_mm_min_epu8;
use core::arch::x86_64::_mm_movemask_epi8;
use core::arch::x86_64::_mm_mullo_epi16;
use core::arch::x86_64::_mm_mullo_epi32;
use core::arch::x86_64::_mm_or_si128;
use core::arch::x86_64::_mm_packus_epi32;
use core::arch::x86_64::_mm_set1_epi8;
use core::arch::x86_64::_mm_set1_epi32;
use core::arch::x86_64::_mm_setr_epi8;
use core::arch::x86_64::_mm_setr_epi32;
use core::arch::x86_64::_mm_shuffle_epi8;
use core::arch::x86_64::_mm_slli_epi16;
use core::arch::x86_64::_mm_slli_si128;
use core::arch::x86_64::_mm_srli_epi16;
use core::arch::x86_64::_mm_srli_epi32;
use core::arch::x86_64::_mm_srli_epi64;
use core::arch::x86_64::_mm_srli_si128;
use core::arch::x86_64::_mm_srlv_epi32;
use core::arch::x86_64::_mm_storel_epi64;
use core::arch::x86_64::_mm_storeu_si128;
use core::arch::x86_64::_mm_unpackhi_epi8;
use core::arch::x86_64::_mm_unpacklo_epi8;
use core::arch::x86_64::_mm_unpacklo_epi32;
use core::arch::x86_64::_mm_unpacklo_epi64;
use core::arch::x86_64::_mm_xor_si128;
use core::arch::x86_64::_mm256_add_epi8;
use core::arch::x86_64::_mm256_add_epi32;
use core::arch::x86_64::_mm256_add_epi64;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_andnot_si256;
use core::arch::x86_64::_mm256_blend_epi16;
use core::arch::x86_64::_mm256_blend_epi32;
use core::arch::x86_64::_mm256_blendv_epi8;
use core::arch::x86_64::_mm256_broadcastq_epi64;
use core::arch::x86_64::_mm256_broadcastsi128_si256;
use core::arch::x86_64::_mm256_castsi128_si256;
use core::arch::x86_64::_mm256_castsi256_ps;
use core::arch::x86_64::_mm256_castsi256_si128;
use core::arch::x86_64::_mm256_cmpeq_epi8;
use core::arch::x86_64::_mm256_cmpgt_epi32;
use core::arch::x86_64::_mm256_cvtepu16_epi32;
use core::arch::x86_64::_mm256_cvtepu32_epi64;
use core::arch::x86_64::_mm256_extracti128_si256;
use core::arch::x86_64::_mm256_i32gather_epi32;
use core::arch::x86_64::_mm256_i32gather_epi64;
use core::arch::x86_64::_mm256_inserti128_si256;
use core::arch::x86_64::_mm256_load_si256;
use core::arch::x86_64::_mm256_loadu_si256;
use core::arch::x86_64::_mm256_loadu2_m128i;
use core::arch::x86_64::_mm256_madd_epi16;
use core::arch::x86_64::_mm256_maddubs_epi16;
use core::arch::x86_64::_mm256_min_epu8;
use core::arch::x86_64::_mm256_movemask_epi8;
use core::arch::x86_64::_mm256_movemask_ps;
use core::arch::x86_64::_mm256_mul_epu32;
use core::arch::x86_64::_mm256_mullo_epi16;
use core::arch::x86_64::_mm256_mullo_epi32;
use core::arch::x86_64::_mm256_or_si256;
use core::arch::x86_64::_mm256_packus_epi32;
use core::arch::x86_64::_mm256_permute2x128_si256;
use core::arch::x86_64::_mm256_permute4x64_epi64;
use core::arch::x86_64::_mm256_permutevar8x32_epi32;
use core::arch::x86_64::_mm256_sad_epu8;
use core::arch::x86_64::_mm256_set1_epi8;
use core::arch::x86_64::_mm256_set1_epi16;
use core::arch::x86_64::_mm256_set1_epi32;
use core::arch::x86_64::_mm256_set1_epi64x;
use core::arch::x86_64::_mm256_setr_epi8;
use core::arch::x86_64::_mm256_setr_epi32;
use core::arch::x86_64::_mm256_setzero_si256;
use core::arch::x86_64::_mm256_shuffle_epi8;
use core::arch::x86_64::_mm256_shuffle_epi32;
use core::arch::x86_64::_mm256_slli_epi16;
use core::arch::x86_64::_mm256_slli_epi32;
use core::arch::x86_64::_mm256_srl_epi64;
use core::arch::x86_64::_mm256_srli_epi16;
use core::arch::x86_64::_mm256_srli_epi32;
use core::arch::x86_64::_mm256_srli_epi64;
use core::arch::x86_64::_mm256_srlv_epi32;
use core::arch::x86_64::_mm256_srlv_epi64;
use core::arch::x86_64::_mm256_storeu_si256;
use core::arch::x86_64::_mm256_sub_epi8;
use core::arch::x86_64::_mm256_sub_epi32;
use core::arch::x86_64::_mm256_testz_si256;
use core::arch::x86_64::_mm256_unpackhi_epi8;
use core::arch::x86_64::_mm256_unpacklo_epi8;
use core::arch::x86_64::_mm256_xor_si256;
use core::arch::x86_64::_popcnt64;
use core::mem::MaybeUninit;
#[cfg(feature = "std")]
use std::sync::LazyLock;

use super::COMPRESS_LEFT_TAB;
use super::COMPRESS_RIGHT_TAB;
use super::P16REV_TABA;
use super::P16REV_TABB0;
use super::POPCNT8;
use super::X86_MERGE_SHUF0;
use super::X86_MERGE_SHUF1;
use super::merge_cst_side_tail_raw;
use super::merge_vec_vec_tail_raw;
use super::unpack_flat_tail_scalar;

#[derive(Clone, Copy)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "one flag per runtime-detected feature set"
)]
pub(crate) struct X86Features {
    pub(crate) popcnt: bool,
    pub(crate) avx2: bool,
    /// `BMI2` on CPUs with single-cycle `PDEP`/`PEXT` (Intel and AMD Zen 3+).
    pub(crate) fast_pdep: bool,
    /// `AVX-512` `F`, `BW`, `DQ`, `VL`, `VBMI` and `VBMI2`, plus `BMI2` and `POPCNT`: everything
    /// the kernels in `x86_512` use.
    pub(crate) avx512: bool,
    /// `avx512` plus `AVX512_VPOPCNTDQ`.
    pub(crate) avx512_vpopcnt: bool,
    /// `avx512` plus `GFNI` and `AVX512_BITALG`, for the positional histogram.
    pub(crate) avx512_hist: bool,
}

#[cfg(feature = "std")]
static X86_FEATURES: LazyLock<X86Features> = LazyLock::new(|| {
    let popcnt = std::arch::is_x86_feature_detected!("popcnt");
    let avx2 = std::arch::is_x86_feature_detected!("avx2");
    let fast_pdep = std::arch::is_x86_feature_detected!("bmi2") && fast_pdep_cpu();
    let avx512 = std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("avx512vbmi")
        && std::arch::is_x86_feature_detected!("avx512vbmi2")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("bmi2")
        && popcnt;
    X86Features {
        popcnt,
        avx2,
        fast_pdep,
        avx512,
        avx512_vpopcnt: avx512 && std::arch::is_x86_feature_detected!("avx512vpopcntdq"),
        avx512_hist: avx512
            && std::arch::is_x86_feature_detected!("gfni")
            && std::arch::is_x86_feature_detected!("avx512bitalg"),
    }
});

#[cfg(all(test, feature = "std"))]
std::thread_local! {
    /// Lets tests run the `AVX2` kernels on a machine that also has `AVX-512`.
    pub(super) static DISABLE_AVX512: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    /// Lets tests fall back past `AVX2` to scalar paths.
    pub(super) static DISABLE_AVX2: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

#[inline]
pub(crate) fn features() -> X86Features {
    #[cfg(feature = "std")]
    {
        #[cfg(test)]
        {
            let mut feats = *X86_FEATURES;
            if DISABLE_AVX512.with(core::cell::Cell::get) {
                feats.avx512 = false;
                feats.avx512_vpopcnt = false;
                feats.avx512_hist = false;
            }
            if DISABLE_AVX2.with(core::cell::Cell::get) {
                feats.avx2 = false;
            }
            feats
        }
        #[cfg(not(test))]
        *X86_FEATURES
    }
    #[cfg(not(feature = "std"))]
    {
        cpuid_features()
    }
}

/// 4-way unrolled hardware `POPCNT` for bitmaps below the AVX2 threshold (no `vzeroupper`).
#[target_feature(enable = "popcnt")]
pub(super) unsafe fn popcount_bits_popcnt(bm: &[u8], k: usize) -> usize {
    let full_bytes = k >> 3;
    let partial_bits = k & 7;
    let bm_ptr = bm.as_ptr();
    let mut pos = 0usize;
    let mut a0 = 0usize;
    let mut a1 = 0usize;
    let mut a2 = 0usize;
    let mut a3 = 0usize;
    while pos + 32 <= full_bytes {
        // SAFETY: `pos + 32 <= full_bytes <= bm.len()`.
        unsafe {
            a0 += _popcnt64(bm_ptr.add(pos).cast::<i64>().read_unaligned()) as usize;
            a1 += _popcnt64(bm_ptr.add(pos + 8).cast::<i64>().read_unaligned()) as usize;
            a2 += _popcnt64(bm_ptr.add(pos + 16).cast::<i64>().read_unaligned()) as usize;
            a3 += _popcnt64(bm_ptr.add(pos + 24).cast::<i64>().read_unaligned()) as usize;
        }
        pos += 32;
    }
    let mut sum = a0 + a1 + a2 + a3;
    while pos + 8 <= full_bytes {
        // SAFETY: `pos + 8 <= full_bytes <= bm.len()`.
        let word = unsafe { bm_ptr.add(pos).cast::<i64>().read_unaligned() };
        sum += _popcnt64(word) as usize;
        pos += 8;
    }
    while pos < full_bytes {
        sum += usize::from(POPCNT8[usize::from(bm[pos])]);
        pos += 1;
    }
    if partial_bits > 0 {
        let mask = (1u8 << partial_bits) - 1;
        sum += usize::from(POPCNT8[usize::from(bm[full_bytes] & mask)]);
    }
    sum
}

/// 64B/iter AVX2 `VPSHUFB` + `VPSADBW` popcount with `POPCNT` tail.
#[target_feature(enable = "avx2,popcnt")]
pub(super) unsafe fn popcount_bits_avx2(bm: &[u8], k: usize) -> usize {
    let full_bytes = k >> 3;
    let partial_bits = k & 7;
    let bm_ptr = bm.as_ptr();
    let lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let low_mask = _mm256_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
    let mut acc = zero;
    let mut pos = 0usize;

    while pos + 64 <= full_bytes {
        let batches = ((full_bytes - pos) >> 6).min(15);
        let mut local = zero;
        for _ in 0..batches {
            let v0 = unsafe { _mm256_loadu_si256(bm_ptr.add(pos).cast()) };
            let v1 = unsafe { _mm256_loadu_si256(bm_ptr.add(pos + 32).cast()) };
            let c0 = _mm256_add_epi8(
                _mm256_shuffle_epi8(lut, _mm256_and_si256(v0, low_mask)),
                _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16::<4>(v0), low_mask)),
            );
            let c1 = _mm256_add_epi8(
                _mm256_shuffle_epi8(lut, _mm256_and_si256(v1, low_mask)),
                _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16::<4>(v1), low_mask)),
            );
            local = _mm256_add_epi8(local, _mm256_add_epi8(c0, c1));
            pos += 64;
        }
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(local, zero));
    }

    let sum128 = _mm_add_epi64(
        _mm256_castsi256_si128(acc),
        _mm256_extracti128_si256::<1>(acc),
    );
    let mut sum = (_mm_cvtsi128_si64(sum128) as usize)
        + (_mm_cvtsi128_si64(_mm_srli_si128::<8>(sum128)) as usize);

    while pos + 8 <= full_bytes {
        let word = unsafe { bm_ptr.add(pos).cast::<u64>().read_unaligned() };
        sum += _popcnt64(word as i64) as usize;
        pos += 8;
    }
    while pos < full_bytes {
        sum += usize::from(POPCNT8[usize::from(bm[pos])]);
        pos += 1;
    }
    if partial_bits > 0 {
        let mask = (1u8 << partial_bits) - 1;
        sum += usize::from(POPCNT8[usize::from(bm[full_bytes] & mask)]);
    }
    sum
}

/// 16B PSHUFB-complement + OR residue merge (`x86.h:200-217`).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn merge_vv_step16(dest: *mut u8, l_ptr: *const u8, r_ptr: *const u8, lo: usize, hi: usize) {
    let ones = _mm_set1_epi8(-1);
    let shuf0 = unsafe { _mm_load_si128(X86_MERGE_SHUF0.0[lo].as_ptr().cast()) };
    let shuf1 =
        _mm_slli_si128::<8>(unsafe { _mm_loadl_epi64(X86_MERGE_SHUF1.0[hi].as_ptr().cast()) });
    let merged = _mm_add_epi8(shuf0, shuf1);
    let vr = unsafe { _mm_loadu_si128(r_ptr.cast()) };
    let vl = unsafe { _mm_loadu_si128(l_ptr.cast()) };
    let rr = _mm_shuffle_epi8(vr, merged);
    let rl = _mm_shuffle_epi8(vl, _mm_xor_si128(merged, ones));
    unsafe { _mm_storeu_si128(dest.cast(), _mm_or_si128(rr, rl)) };
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_halves_256(s0: *const u8, s1: *const u8) -> __m256i {
    let lo = unsafe { _mm_loadu_si128(s0.cast()) };
    let hi = unsafe { _mm_loadu_si128(s1.cast()) };
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn build_shuf32_avx2(m0: usize, m1: usize, m2: usize, m3: usize) -> __m256i {
    let zeros = _mm256_setzero_si256();
    let shuf02 = unsafe {
        load_halves_256(
            X86_MERGE_SHUF0.0[m0].as_ptr(),
            X86_MERGE_SHUF0.0[m2].as_ptr(),
        )
    };
    let mut shuf1 =
        _mm256_broadcastq_epi64(unsafe { _mm_loadl_epi64(X86_MERGE_SHUF1.0[m1].as_ptr().cast()) });
    let mut shuf3 =
        _mm256_broadcastq_epi64(unsafe { _mm_loadl_epi64(X86_MERGE_SHUF1.0[m3].as_ptr().cast()) });
    // Keep `vpbroadcastq ymm` + `vpblendd(0xF0)` on p015 instead of letting LLVM fold them into
    // `vpbroadcastq xmm` + a cross-lane `vinserti128` on port 5 (llvm#203132).
    unsafe {
        core::arch::asm!(
            "/* {0} {1} */",
            inout(ymm_reg) shuf1,
            inout(ymm_reg) shuf3,
            options(pure, nomem, preserves_flags, nostack),
        );
    }
    let shuf_hi = _mm256_blend_epi32::<0xF0>(shuf1, shuf3);
    let shuf_hi_masked = _mm256_blend_epi32::<0xCC>(zeros, shuf_hi);
    _mm256_add_epi8(shuf02, shuf_hi_masked)
}

/// AVX2 PSHUFB-complement + OR merge, pipelined in up to eight 32-byte groups.
#[target_feature(enable = "avx2,popcnt")]
pub(super) unsafe fn merge_vec_vec_avx2(
    bm: &[u8],
    k: usize,
    l_base: *const u8,
    l_len: usize,
    r_base: *const u8,
    r_len: usize,
    out_ptr: *mut u8,
) -> usize {
    let ones = _mm256_set1_epi8(-1);
    let mut lc = 0usize;
    let mut rc = 0usize;
    let mut idx = 0usize;
    let bm_ptr = bm.as_ptr();

    // Prepare independent 32-output groups before storing the whole block. This overlaps
    // shuffle-table loads with preceding groups and preserves in-place merging.
    // Each group consumes at most 32 source bytes, and its two 16-byte loads end at
    // most 32 bytes past that group's cursor. The block guards bound even corrupt masks.
    macro_rules! group32 {
        ($g:literal) => {{
            let raw = bm_ptr
                .add(idx / 8 + 4 * $g)
                .cast::<u32>()
                .read_unaligned()
                .to_le();
            let mask = raw;
            let low = (mask & 0xffff).count_ones() as usize;
            let pop = mask.count_ones() as usize;
            let shuf = build_shuf32_avx2(
                (mask & 255) as usize,
                ((mask >> 8) & 255) as usize,
                ((mask >> 16) & 255) as usize,
                (mask >> 24) as usize,
            );
            let l = load_halves_256(l_base.add(lc), l_base.add(lc + 16 - low));
            let r = load_halves_256(r_base.add(rc), r_base.add(rc + low));
            let result = _mm256_or_si256(
                _mm256_shuffle_epi8(r, shuf),
                _mm256_shuffle_epi8(l, _mm256_xor_si256(shuf, ones)),
            );
            lc += 32 - pop;
            rc += pop;
            result
        }};
    }
    while idx + 256 <= k && lc + 256 <= l_len && rc + 256 <= r_len {
        // SAFETY: The guard covers the bitmap, output, and worst-case source reads.
        // All source loads finish before any possibly overlapping output store.
        unsafe {
            let out0 = group32!(0);
            let out1 = group32!(1);
            let out2 = group32!(2);
            let out3 = group32!(3);
            let out4 = group32!(4);
            let out5 = group32!(5);
            let out6 = group32!(6);
            let out7 = group32!(7);
            _mm256_storeu_si256(out_ptr.add(idx).cast(), out0);
            _mm256_storeu_si256(out_ptr.add(idx + 32).cast(), out1);
            _mm256_storeu_si256(out_ptr.add(idx + 64).cast(), out2);
            _mm256_storeu_si256(out_ptr.add(idx + 96).cast(), out3);
            _mm256_storeu_si256(out_ptr.add(idx + 128).cast(), out4);
            _mm256_storeu_si256(out_ptr.add(idx + 160).cast(), out5);
            _mm256_storeu_si256(out_ptr.add(idx + 192).cast(), out6);
            _mm256_storeu_si256(out_ptr.add(idx + 224).cast(), out7);
        }
        idx += 256;
    }
    while idx + 32 <= k {
        let mask = unsafe { bm_ptr.add(idx >> 3).cast::<u32>().read_unaligned() }.to_le();
        let lo_pop = _popcnt64(i64::from(mask & 0xFFFF)) as usize;
        if lc + (16 - lo_pop) + 16 > l_len || rc + lo_pop + 16 > r_len {
            break;
        }
        let m0 = (mask & 0xFF) as usize;
        let m1 = ((mask >> 8) & 0xFF) as usize;
        let m2 = ((mask >> 16) & 0xFF) as usize;
        let m3 = ((mask >> 24) & 0xFF) as usize;
        let vshuf = unsafe { build_shuf32_avx2(m0, m1, m2, m3) };
        let vr = unsafe { load_halves_256(r_base.add(rc), r_base.add(rc + lo_pop)) };
        let vl = unsafe { load_halves_256(l_base.add(lc), l_base.add(lc + 16 - lo_pop)) };
        let rr = _mm256_shuffle_epi8(vr, vshuf);
        let rl = _mm256_shuffle_epi8(vl, _mm256_xor_si256(vshuf, ones));
        unsafe { _mm256_storeu_si256(out_ptr.add(idx).cast(), _mm256_or_si256(rl, rr)) };
        let pop = _popcnt64(i64::from(mask)) as usize;
        rc += pop;
        lc += 32 - pop;
        idx += 32;
    }
    while idx + 16 <= k && lc + 16 <= l_len && rc + 16 <= r_len {
        let m16 = unsafe { bm_ptr.add(idx >> 3).cast::<u16>().read_unaligned() }.to_le() as usize;
        unsafe {
            merge_vv_step16(
                out_ptr.add(idx),
                l_base.add(lc),
                r_base.add(rc),
                m16 & 0xFF,
                m16 >> 8,
            );
        }
        let pop = _popcnt64(m16 as i64) as usize;
        rc += pop;
        lc += 16 - pop;
        idx += 16;
    }
    unsafe { merge_vec_vec_tail_raw(bm, idx, k, l_base, lc, l_len, r_base, rc, r_len, out_ptr) }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn merge_cv_step16<const ZERO: bool>(
    dest: *mut u8,
    vcst: __m128i,
    v_ptr: *const u8,
    lo: usize,
    hi: usize,
) {
    let shuf0 = unsafe { _mm_load_si128(X86_MERGE_SHUF0.0[lo].as_ptr().cast()) };
    let shuf1 =
        _mm_slli_si128::<8>(unsafe { _mm_loadl_epi64(X86_MERGE_SHUF1.0[hi].as_ptr().cast()) });
    let merged = _mm_add_epi8(shuf0, shuf1);
    let vv = unsafe { _mm_loadu_si128(v_ptr.cast()) };
    let normalized = if ZERO { vv } else { _mm_xor_si128(vv, vcst) };
    let rv = _mm_shuffle_epi8(normalized, merged);
    let values = if ZERO { rv } else { _mm_xor_si128(rv, vcst) };
    unsafe { _mm_storeu_si128(dest.cast(), values) };
}

#[target_feature(enable = "avx2,popcnt")]
#[inline]
unsafe fn merge_cv_step32<const INVERT: bool, const ZERO: bool>(
    bm_ptr: *const u8,
    idx: usize,
    vcst256: __m256i,
    v_base: *const u8,
    out_ptr: *mut u8,
    vc: &mut usize,
) {
    let raw_mask = unsafe { bm_ptr.add(idx >> 3).cast::<u32>().read_unaligned() }.to_le();
    let mask = if INVERT { !raw_mask } else { raw_mask };
    let vshuf = unsafe {
        build_shuf32_avx2(
            (mask & 0xFF) as usize,
            ((mask >> 8) & 0xFF) as usize,
            ((mask >> 16) & 0xFF) as usize,
            ((mask >> 24) & 0xFF) as usize,
        )
    };
    let lo_pop = _popcnt64(i64::from(mask & 0xFFFF)) as usize;
    let vv = unsafe { load_halves_256(v_base.add(*vc), v_base.add(*vc + lo_pop)) };
    let normalized = if ZERO {
        vv
    } else {
        _mm256_xor_si256(vv, vcst256)
    };
    let rv = _mm256_shuffle_epi8(normalized, vshuf);
    // PSHUFB clears constant lanes. XOR restores the constant there and cancels
    // the normalization in vector lanes, avoiding the variable blend.
    let out_v = if ZERO {
        rv
    } else {
        _mm256_xor_si256(rv, vcst256)
    };
    unsafe { _mm256_storeu_si256(out_ptr.add(idx).cast(), out_v) };
    *vc += _popcnt64(i64::from(mask)) as usize;
}

/// Sparse constant-plus-vector merge. A zero bitmap word needs only constant stores,
/// with no shuffle-table or vector-source loads. The caller supplies the same bounded
/// source capacity as the dense kernel, including for malformed bitmaps.
#[target_feature(enable = "avx2,popcnt")]
pub(super) unsafe fn merge_cst_side_sparse_avx2<const INVERT: bool>(
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    v_base: *const u8,
    v_len: usize,
    out_ptr: *mut u8,
) -> usize {
    let cst = _mm256_set1_epi8(cst_sym as i8);
    let mut idx = 0;
    let mut vc = 0;
    while idx + 64 <= k && vc + 64 <= v_len {
        // SAFETY: The guard covers the bitmap word, both output stores and
        // the worst-case source reads of the two 32-byte merges.
        unsafe {
            let raw = bm.as_ptr().add(idx / 8).cast::<u64>().read_unaligned();
            let mask = if INVERT { !raw } else { raw };
            if mask == 0 {
                _mm256_storeu_si256(out_ptr.add(idx).cast(), cst);
                _mm256_storeu_si256(out_ptr.add(idx + 32).cast(), cst);
            } else {
                merge_cv_step32::<INVERT, false>(bm.as_ptr(), idx, cst, v_base, out_ptr, &mut vc);
                merge_cv_step32::<INVERT, false>(
                    bm.as_ptr(),
                    idx + 32,
                    cst,
                    v_base,
                    out_ptr,
                    &mut vc,
                );
            }
        }
        idx += 64;
    }
    // SAFETY: idx is a multiple of 64, vc <= v_len, and the remaining ranges
    // satisfy the dense kernel's bounds and in-place aliasing invariants.
    vc + unsafe {
        merge_cst_side_avx2::<INVERT>(
            &bm[idx / 8..],
            k - idx,
            cst_sym,
            v_base.add(vc),
            v_len - vc,
            out_ptr.add(idx),
        )
    }
}

/// Unified AVX2 constant-plus-vector merge (`INVERT = false` => `cst_vec`, `true` => `vec_cst`).
#[target_feature(enable = "avx2,popcnt")]
pub(super) unsafe fn merge_cst_side_avx2<const INVERT: bool>(
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    v_base: *const u8,
    v_len: usize,
    out_ptr: *mut u8,
) -> usize {
    // PSHUFB already clears the constant lanes when the leaf symbol is zero.
    // Specializing once per node removes the blend from every vector group.
    if cst_sym == 0 {
        unsafe { merge_cst_side_dense_avx2::<INVERT, true>(bm, k, 0, v_base, v_len, out_ptr) }
    } else {
        unsafe {
            merge_cst_side_dense_avx2::<INVERT, false>(bm, k, cst_sym, v_base, v_len, out_ptr)
        }
    }
}

#[target_feature(enable = "avx2,popcnt")]
unsafe fn merge_cst_side_dense_avx2<const INVERT: bool, const ZERO: bool>(
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    v_base: *const u8,
    v_len: usize,
    out_ptr: *mut u8,
) -> usize {
    let vcst256 = _mm256_set1_epi8(cst_sym as i8);
    let vcst128 = _mm_set1_epi8(cst_sym as i8);
    let mut vc = 0usize;
    let mut idx = 0usize;
    let bm_ptr = bm.as_ptr();

    while idx + 128 <= k && vc + 128 <= v_len {
        unsafe {
            merge_cv_step32::<INVERT, ZERO>(bm_ptr, idx, vcst256, v_base, out_ptr, &mut vc);
            merge_cv_step32::<INVERT, ZERO>(bm_ptr, idx + 32, vcst256, v_base, out_ptr, &mut vc);
            merge_cv_step32::<INVERT, ZERO>(bm_ptr, idx + 64, vcst256, v_base, out_ptr, &mut vc);
            merge_cv_step32::<INVERT, ZERO>(bm_ptr, idx + 96, vcst256, v_base, out_ptr, &mut vc);
        }
        idx += 128;
    }
    while idx + 32 <= k {
        let raw_mask = unsafe { bm_ptr.add(idx >> 3).cast::<u32>().read_unaligned() }.to_le();
        let mask = if INVERT { !raw_mask } else { raw_mask };
        let lo_pop = _popcnt64(i64::from(mask & 0xFFFF)) as usize;
        if vc + lo_pop + 16 > v_len {
            break;
        }
        let vshuf = unsafe {
            build_shuf32_avx2(
                (mask & 0xFF) as usize,
                ((mask >> 8) & 0xFF) as usize,
                ((mask >> 16) & 0xFF) as usize,
                ((mask >> 24) & 0xFF) as usize,
            )
        };
        let vv = unsafe { load_halves_256(v_base.add(vc), v_base.add(vc + lo_pop)) };
        let normalized = if ZERO {
            vv
        } else {
            _mm256_xor_si256(vv, vcst256)
        };
        let rv = _mm256_shuffle_epi8(normalized, vshuf);
        let out_v = if ZERO {
            rv
        } else {
            _mm256_xor_si256(rv, vcst256)
        };
        unsafe { _mm256_storeu_si256(out_ptr.add(idx).cast(), out_v) };
        vc += _popcnt64(i64::from(mask)) as usize;
        idx += 32;
    }
    while idx + 16 <= k && vc + 16 <= v_len {
        let raw_m16 = unsafe { bm_ptr.add(idx >> 3).cast::<u16>().read_unaligned() }.to_le();
        let m16 = usize::from(if INVERT { !raw_m16 } else { raw_m16 });
        unsafe {
            merge_cv_step16::<ZERO>(
                out_ptr.add(idx),
                vcst128,
                v_base.add(vc),
                m16 & 0xFF,
                m16 >> 8,
            );
        }
        vc += _popcnt64(m16 as i64) as usize;
        idx += 16;
    }
    unsafe { merge_cst_side_tail_raw::<INVERT>(bm, idx, k, cst_sym, v_base, vc, v_len, out_ptr) }
}

/// Table-free AVX2 32B/iter `merge_cst_cst` with 16B SSE tail (`x86.h:321-345`).
#[target_feature(enable = "avx2")]
pub(super) unsafe fn merge_cst_cst_avx2(
    bm: &[u8],
    k: usize,
    left_sym: u8,
    right_sym: u8,
    out: &mut [u8],
) {
    let vleft = _mm256_set1_epi8(left_sym as i8);
    let vright = _mm256_set1_epi8(right_sym as i8);
    let shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bit_mask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128,
    );
    let bm_ptr = bm.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut pos = 0usize;

    // A caller's byte slice may start half a vector into a cache line. Peel whole
    // bitmap bytes so the long run's stores no longer cross cache-line boundaries.
    // Other byte alignments keep the existing unaligned path.
    let lead = out_ptr.align_offset(32);
    if k >= 1024 && lead != 0 && lead.is_multiple_of(8) {
        // SAFETY: k >= 128 guarantees this first word and every prefix store fit.
        let word = unsafe { bm_ptr.cast::<i32>().read_unaligned() };
        let bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(word), shuf);
        let eq = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, bit_mask), bit_mask);
        let values = _mm256_blendv_epi8(vleft, vright, eq);
        if lead >= 16 {
            // SAFETY: The first 16 output bytes are in the peeled prefix.
            unsafe { _mm_storeu_si128(out_ptr.cast(), _mm256_castsi256_si128(values)) };
            pos = 16;
        }
        if lead & 8 != 0 {
            let tail = if pos == 16 {
                _mm256_extracti128_si256::<1>(values)
            } else {
                _mm256_castsi256_si128(values)
            };
            // SAFETY: The eight bytes at pos are still in the peeled prefix.
            unsafe { _mm_storel_epi64(out_ptr.add(pos).cast(), tail) };
            pos += 8;
        }
    }

    while pos + 64 <= k {
        let m0 = unsafe { bm_ptr.add(pos >> 3).cast::<u32>().read_unaligned() }.to_le() as i32;
        let m1 =
            unsafe { bm_ptr.add((pos >> 3) + 4).cast::<u32>().read_unaligned() }.to_le() as i32;
        let b0 = _mm256_shuffle_epi8(_mm256_set1_epi32(m0), shuf);
        let b1 = _mm256_shuffle_epi8(_mm256_set1_epi32(m1), shuf);
        let eq0 = _mm256_cmpeq_epi8(_mm256_and_si256(b0, bit_mask), bit_mask);
        let eq1 = _mm256_cmpeq_epi8(_mm256_and_si256(b1, bit_mask), bit_mask);
        unsafe {
            _mm256_storeu_si256(
                out_ptr.add(pos).cast(),
                _mm256_blendv_epi8(vleft, vright, eq0),
            );
            _mm256_storeu_si256(
                out_ptr.add(pos + 32).cast(),
                _mm256_blendv_epi8(vleft, vright, eq1),
            );
        }
        pos += 64;
    }
    if pos + 32 <= k {
        let m32 = unsafe { bm_ptr.add(pos >> 3).cast::<u32>().read_unaligned() }.to_le() as i32;
        let bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(m32), shuf);
        let eq = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, bit_mask), bit_mask);
        unsafe {
            _mm256_storeu_si256(
                out_ptr.add(pos).cast(),
                _mm256_blendv_epi8(vleft, vright, eq),
            );
        }
        pos += 32;
    }
    if pos + 16 <= k {
        let m16 = i32::from(unsafe { bm_ptr.add(pos >> 3).cast::<u16>().read_unaligned() }.to_le());
        let bytes = _mm_shuffle_epi8(_mm_cvtsi32_si128(m16), _mm256_castsi256_si128(shuf));
        let bm128 = _mm256_castsi256_si128(bit_mask);
        let eq = _mm_cmpeq_epi8(_mm_and_si128(bytes, bm128), bm128);
        let out128 = _mm_blendv_epi8(
            _mm256_castsi256_si128(vleft),
            _mm256_castsi256_si128(vright),
            eq,
        );
        unsafe { _mm_storeu_si128(out_ptr.add(pos).cast(), out128) };
        pos += 16;
    }
    while pos < k {
        let mb = (bm[pos >> 3] >> (pos & 7)) & 1;
        out[pos] = if mb != 0 { right_sym } else { left_sym };
        pos += 1;
    }
}

/// 32-wide AVX2 `vpsrlvd` transpose D=2 flat unpack.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn unpack_flat_d2_avx2(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    let c2s128 = unsafe { _mm_loadl_epi64(c2s.as_ptr().cast()) };
    let c2s256 = _mm256_broadcastsi128_si256(c2s128);
    let shifts256 = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    let mask3_256 = _mm256_set1_epi8(0x03);
    let transpose256 = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10,
        14, 3, 7, 11, 15,
    );
    let p_ptr = packed.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut idx = 0usize;

    while idx + 32 <= len {
        let lo = unsafe { p_ptr.add(idx >> 2).cast::<i32>().read_unaligned() }.to_le();
        let hi = unsafe { p_ptr.add((idx >> 2) + 4).cast::<i32>().read_unaligned() }.to_le();
        let words = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_set1_epi32(lo)),
            _mm_set1_epi32(hi),
        );
        let shifted = _mm256_srlv_epi32(words, shifts256);
        let codes = _mm256_and_si256(_mm256_shuffle_epi8(shifted, transpose256), mask3_256);
        unsafe {
            _mm256_storeu_si256(out_ptr.add(idx).cast(), _mm256_shuffle_epi8(c2s256, codes));
        }
        idx += 32;
    }
    if idx + 16 <= len {
        let shifts = _mm_setr_epi32(0, 2, 4, 6);
        let mask3 = _mm_set1_epi8(0x03);
        let transpose = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        let word = unsafe { p_ptr.add(idx >> 2).cast::<u32>().read_unaligned() }.to_le() as i32;
        let shifted = _mm_srlv_epi32(_mm_set1_epi32(word), shifts);
        let codes = _mm_and_si128(_mm_shuffle_epi8(shifted, transpose), mask3);
        unsafe { _mm_storeu_si128(out_ptr.add(idx).cast(), _mm_shuffle_epi8(c2s128, codes)) };
        idx += 16;
    }
    unpack_flat_tail_scalar(2, idx, len, packed, c2s, out);
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn unpack_flat_d4_avx2(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    let tab128 = unsafe { _mm_loadu_si128(c2s.as_ptr().cast()) };
    let tab = _mm256_broadcastsi128_si256(tab128);
    let m0f = _mm256_set1_epi8(0x0F);
    let p_ptr = packed.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut idx = 0usize;

    while idx + 64 <= len {
        let vec = unsafe { _mm256_loadu_si256(p_ptr.add(idx >> 1).cast()) };
        let s_lo = _mm256_shuffle_epi8(tab, _mm256_and_si256(vec, m0f));
        let s_hi = _mm256_shuffle_epi8(tab, _mm256_and_si256(_mm256_srli_epi16::<4>(vec), m0f));
        let u_lo = _mm256_unpacklo_epi8(s_lo, s_hi);
        let u_hi = _mm256_unpackhi_epi8(s_lo, s_hi);
        unsafe {
            _mm256_storeu_si256(
                out_ptr.add(idx).cast(),
                _mm256_permute2x128_si256::<0x20>(u_lo, u_hi),
            );
            _mm256_storeu_si256(
                out_ptr.add(idx + 32).cast(),
                _mm256_permute2x128_si256::<0x31>(u_lo, u_hi),
            );
        }
        idx += 64;
    }
    if idx + 32 <= len {
        let m0f128 = _mm256_castsi256_si128(m0f);
        let raw = unsafe { _mm_loadu_si128(p_ptr.add(idx >> 1).cast()) };
        let lo = _mm_and_si128(raw, m0f128);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), m0f128);
        let codes_lo = _mm_unpacklo_epi8(lo, hi);
        let codes_hi = _mm_unpackhi_epi8(lo, hi);
        let codes = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(codes_lo), codes_hi);
        unsafe {
            _mm256_storeu_si256(out_ptr.add(idx).cast(), _mm256_shuffle_epi8(tab, codes));
        }
        idx += 32;
    }
    if idx + 16 <= len {
        let m0f128 = _mm256_castsi256_si128(m0f);
        let raw = unsafe { _mm_loadl_epi64(p_ptr.add(idx >> 1).cast()) };
        let codes = _mm_and_si128(_mm_unpacklo_epi8(raw, _mm_srli_epi16::<4>(raw)), m0f128);
        unsafe {
            _mm_storeu_si128(out_ptr.add(idx).cast(), _mm_shuffle_epi8(tab128, codes));
        }
        idx += 16;
    }
    unpack_flat_tail_scalar(4, idx, len, packed, c2s, out);
}

/// 64-wide AVX2 pair-gather D=3 flat unpack with 32-wide SSE tail (`x86.h:454-492`).
#[target_feature(enable = "avx2")]
pub(super) unsafe fn unpack_flat_d3_avx2(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    let c2s8 = unsafe { _mm_loadl_epi64(c2s.as_ptr().cast()) };
    let c2s16 = _mm_unpacklo_epi64(c2s8, c2s8);
    let c2s256 = _mm256_broadcastsi128_si256(c2s16);
    let pair6_shuf128 = _mm_setr_epi8(0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11);
    let pair6_shuf = _mm256_broadcastsi128_si256(pair6_shuf128);
    let mul6 = _mm256_set1_epi32(0x0001_0010);
    let m3f_even = _mm256_set1_epi16(0x003F);
    let m3f_odd = _mm256_set1_epi16(0x3F00);
    let m7 = _mm256_set1_epi8(7);
    let p_ptr = packed.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut idx = 0usize;
    let mut byte_pos = 0usize;

    while idx + 64 <= len && byte_pos + 28 <= packed.len() {
        let vec = unsafe {
            _mm256_loadu2_m128i(p_ptr.add(byte_pos + 12).cast(), p_ptr.add(byte_pos).cast())
        };
        let x = _mm256_mullo_epi16(_mm256_shuffle_epi8(vec, pair6_shuf), mul6);
        let pair6 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<4>(x), m3f_even),
            _mm256_and_si256(_mm256_srli_epi16::<2>(x), m3f_odd),
        );
        let lo3 = _mm256_and_si256(pair6, m7);
        let hi3 = _mm256_and_si256(_mm256_srli_epi16::<3>(pair6), m7);
        let s_lo = _mm256_shuffle_epi8(c2s256, lo3);
        let s_hi = _mm256_shuffle_epi8(c2s256, hi3);
        let u_lo = _mm256_unpacklo_epi8(s_lo, s_hi);
        let u_hi = _mm256_unpackhi_epi8(s_lo, s_hi);
        unsafe {
            _mm256_storeu_si256(
                out_ptr.add(idx).cast(),
                _mm256_permute2x128_si256::<0x20>(u_lo, u_hi),
            );
            _mm256_storeu_si256(
                out_ptr.add(idx + 32).cast(),
                _mm256_permute2x128_si256::<0x31>(u_lo, u_hi),
            );
        }
        idx += 64;
        byte_pos += 24;
    }
    while idx + 32 <= len {
        // 32 3-bit codes occupy exactly 12 bytes (`pair6_shuf128` only indexes bytes `0..12`), so
        // when the exact slice lacks 4 trailing slack bytes, assemble the 12 bytes via 8B + 4B.
        let vec = if byte_pos + 16 <= packed.len() {
            unsafe { _mm_loadu_si128(p_ptr.add(byte_pos).cast()) }
        } else {
            let lo8 = unsafe { _mm_loadl_epi64(p_ptr.add(byte_pos).cast()) };
            let hi4 = unsafe { p_ptr.add(byte_pos + 8).cast::<i32>().read_unaligned() };
            _mm_insert_epi32::<2>(lo8, hi4)
        };
        let x = _mm_mullo_epi16(
            _mm_shuffle_epi8(vec, pair6_shuf128),
            _mm256_castsi256_si128(mul6),
        );
        let pair6 = _mm_or_si128(
            _mm_and_si128(_mm_srli_epi16::<4>(x), _mm256_castsi256_si128(m3f_even)),
            _mm_and_si128(_mm_srli_epi16::<2>(x), _mm256_castsi256_si128(m3f_odd)),
        );
        let m7_128 = _mm256_castsi256_si128(m7);
        let s_lo = _mm_shuffle_epi8(c2s16, _mm_and_si128(pair6, m7_128));
        let s_hi = _mm_shuffle_epi8(c2s16, _mm_and_si128(_mm_srli_epi16::<3>(pair6), m7_128));
        unsafe {
            _mm_storeu_si128(out_ptr.add(idx).cast(), _mm_unpacklo_epi8(s_lo, s_hi));
            _mm_storeu_si128(out_ptr.add(idx + 16).cast(), _mm_unpackhi_epi8(s_lo, s_hi));
        }
        idx += 32;
        byte_pos += 12;
    }
    unpack_flat_tail_scalar(3, idx, len, packed, c2s, out);
}

/// 32-wide AVX2 pair-gather D=5 flat unpack with 16-wide SSE tail (`x86.h:566-591`, `694-714`).
#[target_feature(enable = "avx2")]
pub(super) unsafe fn unpack_flat_d5_avx2(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    let tab0_128 = unsafe { _mm_loadu_si128(c2s.as_ptr().cast()) };
    let tab1_128 = unsafe { _mm_loadu_si128(c2s.as_ptr().add(16).cast()) };
    let tab0 = _mm256_broadcastsi128_si256(tab0_128);
    let tab1 = _mm256_broadcastsi128_si256(tab1_128);
    let pair5_shuf128 = _mm_setr_epi8(0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9);
    let pair5_shuf = _mm256_broadcastsi128_si256(pair5_shuf128);
    let mul5 = _mm256_set1_epi64x(0x0001_0004_0010_0040);
    let m1f_even = _mm256_set1_epi16(0x001F);
    let m1f_odd = _mm256_set1_epi16(0x1F00);
    let p_ptr = packed.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut idx = 0usize;
    let mut byte_pos = 0usize;

    while idx + 32 <= len && byte_pos + 26 <= packed.len() {
        let vec = unsafe {
            _mm256_loadu2_m128i(p_ptr.add(byte_pos + 10).cast(), p_ptr.add(byte_pos).cast())
        };
        let x = _mm256_mullo_epi16(_mm256_shuffle_epi8(vec, pair5_shuf), mul5);
        let codes = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<6>(x), m1f_even),
            _mm256_and_si256(_mm256_srli_epi16::<3>(x), m1f_odd),
        );
        let sel4 = _mm256_slli_epi16::<3>(codes);
        let syms = _mm256_blendv_epi8(
            _mm256_shuffle_epi8(tab0, codes),
            _mm256_shuffle_epi8(tab1, codes),
            sel4,
        );
        unsafe { _mm256_storeu_si256(out_ptr.add(idx).cast(), syms) };
        idx += 32;
        byte_pos += 20;
    }
    while idx + 16 <= len && byte_pos + 16 <= packed.len() {
        let vec = unsafe { _mm_loadu_si128(p_ptr.add(byte_pos).cast()) };
        let x = _mm_mullo_epi16(
            _mm_shuffle_epi8(vec, pair5_shuf128),
            _mm256_castsi256_si128(mul5),
        );
        let codes = _mm_or_si128(
            _mm_and_si128(_mm_srli_epi16::<6>(x), _mm256_castsi256_si128(m1f_even)),
            _mm_and_si128(_mm_srli_epi16::<3>(x), _mm256_castsi256_si128(m1f_odd)),
        );
        let sel4 = _mm_slli_epi16::<3>(codes);
        let syms = _mm_blendv_epi8(
            _mm_shuffle_epi8(tab0_128, codes),
            _mm_shuffle_epi8(tab1_128, codes),
            sel4,
        );
        unsafe { _mm_storeu_si128(out_ptr.add(idx).cast(), syms) };
        idx += 16;
        byte_pos += 10;
    }
    unpack_flat_tail_scalar(5, idx, len, packed, c2s, out);
}

/// 32-wide AVX2 pair-gather D=6 flat unpack with 16-wide SSE tail (`x86.h:593-624`, `751-776`).
#[target_feature(enable = "avx2")]
pub(super) unsafe fn unpack_flat_d6_avx2(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    let tab0_128 = unsafe { _mm_loadu_si128(c2s.as_ptr().cast()) };
    let tab1_128 = unsafe { _mm_loadu_si128(c2s.as_ptr().add(16).cast()) };
    let tab2_128 = unsafe { _mm_loadu_si128(c2s.as_ptr().add(32).cast()) };
    let tab3_128 = unsafe { _mm_loadu_si128(c2s.as_ptr().add(48).cast()) };
    let tab0 = _mm256_broadcastsi128_si256(tab0_128);
    let tab1 = _mm256_broadcastsi128_si256(tab1_128);
    let tab2 = _mm256_broadcastsi128_si256(tab2_128);
    let tab3 = _mm256_broadcastsi128_si256(tab3_128);
    let pair6_shuf128 = _mm_setr_epi8(0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11);
    let pair6_shuf = _mm256_broadcastsi128_si256(pair6_shuf128);
    let m3f_even = _mm256_set1_epi16(0x003F);
    let m3f_odd = _mm256_set1_epi16(0x3F00);
    let p_ptr = packed.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut idx = 0usize;
    let mut byte_pos = 0usize;

    while idx + 32 <= len && byte_pos + 28 <= packed.len() {
        let vec = unsafe {
            _mm256_loadu2_m128i(p_ptr.add(byte_pos + 12).cast(), p_ptr.add(byte_pos).cast())
        };
        let pairs = _mm256_shuffle_epi8(vec, pair6_shuf);
        // Each odd word starts four bits earlier in the shuffled byte pairs.
        // Normalize right, then place the second six-bit value in the high byte.
        let pairs = _mm256_blend_epi16::<0xAA>(pairs, _mm256_srli_epi16::<4>(pairs));
        let codes = _mm256_or_si256(
            _mm256_and_si256(pairs, m3f_even),
            _mm256_and_si256(_mm256_slli_epi16::<2>(pairs), m3f_odd),
        );
        let r0 = _mm256_shuffle_epi8(tab0, codes);
        let r1 = _mm256_shuffle_epi8(tab1, codes);
        let r2 = _mm256_shuffle_epi8(tab2, codes);
        let r3 = _mm256_shuffle_epi8(tab3, codes);
        let sel4 = _mm256_slli_epi16::<3>(codes);
        let sel5 = _mm256_slli_epi16::<2>(codes);
        let syms = _mm256_blendv_epi8(
            _mm256_blendv_epi8(r0, r1, sel4),
            _mm256_blendv_epi8(r2, r3, sel4),
            sel5,
        );
        unsafe { _mm256_storeu_si256(out_ptr.add(idx).cast(), syms) };
        idx += 32;
        byte_pos += 24;
    }
    while idx + 16 <= len && byte_pos + 16 <= packed.len() {
        let vec = unsafe { _mm_loadu_si128(p_ptr.add(byte_pos).cast()) };
        let pairs = _mm_shuffle_epi8(vec, pair6_shuf128);
        let pairs = _mm_blend_epi16::<0xAA>(pairs, _mm_srli_epi16::<4>(pairs));
        let codes = _mm_or_si128(
            _mm_and_si128(pairs, _mm256_castsi256_si128(m3f_even)),
            _mm_and_si128(_mm_slli_epi16::<2>(pairs), _mm256_castsi256_si128(m3f_odd)),
        );
        let r0 = _mm_shuffle_epi8(tab0_128, codes);
        let r1 = _mm_shuffle_epi8(tab1_128, codes);
        let r2 = _mm_shuffle_epi8(tab2_128, codes);
        let r3 = _mm_shuffle_epi8(tab3_128, codes);
        let sel4 = _mm_slli_epi16::<3>(codes);
        let sel5 = _mm_slli_epi16::<2>(codes);
        let syms = _mm_blendv_epi8(
            _mm_blendv_epi8(r0, r1, sel4),
            _mm_blendv_epi8(r2, r3, sel4),
            sel5,
        );
        unsafe { _mm_storeu_si128(out_ptr.add(idx).cast(), syms) };
        idx += 16;
        byte_pos += 12;
    }
    unpack_flat_tail_scalar(6, idx, len, packed, c2s, out);
}

/// [`pack_64_bytes01_avx2`] over every chunk, xor-ed with `xor`, into the matching little-endian
/// word of `dst`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn pack_bytes01_words_avx2(
    chunks: &[[u8; 64]],
    xor: u64,
    dst: &mut [[MaybeUninit<u8>; 8]],
) {
    for (d, c) in dst.iter_mut().zip(chunks) {
        // SAFETY: The caller verified AVX2, and `c` holds 64 bytes.
        let word = unsafe { pack_64_bytes01_avx2(c) } ^ xor;
        *d = word.to_le_bytes().map(MaybeUninit::new);
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn pack_64_bytes01_avx2(chunk64: &[u8]) -> u64 {
    let one = _mm256_set1_epi8(1);
    let ptr = chunk64.as_ptr();
    let v0 = unsafe { _mm256_loadu_si256(ptr.cast()) };
    let v1 = unsafe { _mm256_loadu_si256(ptr.add(32).cast()) };
    let m0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(v0, one), one)) as u32;
    let m1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(v1, one), one)) as u32;
    u64::from(m0) | (u64::from(m1) << 32)
}

/// Maps trusted original symbols and partitions their ranks without a temporary map pass.
///
/// # Safety
/// AVX2 and POPCNT are available, ROWS is 1/2/4/8/16, and each input is below
/// ROWS*16. The bitmap holds ceil(n/8) bytes; each output has n+64 writable
/// bytes and is disjoint from the input and the other output.
#[target_feature(enable = "avx2,popcnt")]
pub(super) unsafe fn partition_mapped_avx2<
    const ROWS: usize,
    const KEEP_LEFT: bool,
    const KEEP_RIGHT: bool,
>(
    symbols: &[u8],
    lut: &[u8; 256],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
) -> usize {
    debug_assert!(matches!(ROWS, 1 | 2 | 4 | 8 | 16));
    let rows = lut_rows_avx2::<ROWS>(lut);
    let len = symbols.len();
    let r_ptr = symbols.as_ptr();
    let (mut idx, mut lc, mut rc) = (0usize, 0usize, 0usize);
    let vpivot256 = _mm256_set1_epi8(pivot_rank as i8);
    let rev16 = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    let l_ptr = left_out.as_mut_ptr();
    let right_ptr = right_out.as_mut_ptr();
    while idx + 32 <= len {
        let input = unsafe { _mm256_loadu_si256(r_ptr.add(idx).cast()) };
        let vec256 = if ROWS == 1 {
            _mm256_shuffle_epi8(rows[0], input)
        } else if ROWS == 2 {
            unsafe { map256_d5(input, rows[0], rows[1]) }
        } else if ROWS == 4 {
            unsafe { map256_d6(input, &[rows[0], rows[1], rows[2], rows[3]]) }
        } else {
            lut_avx2(&rows, input)
        };
        let cmp = _mm256_cmpeq_epi8(_mm256_min_epu8(vec256, vpivot256), vpivot256);
        let m32 = _mm256_movemask_epi8(cmp) as u32;
        unsafe {
            bm_out
                .as_mut_ptr()
                .add(idx >> 3)
                .cast::<u32>()
                .write_unaligned(m32.to_le());
        }
        if !KEEP_LEFT && !KEEP_RIGHT {
            let pop = m32.count_ones() as usize;
            rc += pop;
            lc += 32 - pop;
            idx += 32;
            continue;
        }
        let m0 = (m32 & 0xFF) as usize;
        let m1 = ((m32 >> 8) & 0xFF) as usize;
        let m2 = ((m32 >> 16) & 0xFF) as usize;
        let m3 = (m32 >> 24) as usize;
        let pc0 = m0.count_ones() as usize;
        let pc01 = (m32 & 0xFFFF).count_ones() as usize;
        let pc2 = m2.count_ones() as usize;
        let pc_all = m32.count_ones() as usize;

        let v0 = _mm256_castsi256_si128(vec256);
        let cidx0 = _mm_or_si128(
            unsafe { _mm_load_si128(P16REV_TABA.0[m0].as_ptr().cast()) },
            unsafe { _mm_loadu_si128(P16REV_TABB0.0[m1].as_ptr().add(pc0).cast()) },
        );
        let comb0 = _mm_shuffle_epi8(v0, cidx0);
        if KEEP_LEFT {
            unsafe { _mm_storeu_si128(l_ptr.add(lc).cast(), comb0) };
        }
        if KEEP_RIGHT {
            unsafe {
                _mm_storeu_si128(right_ptr.add(rc).cast(), _mm_shuffle_epi8(comb0, rev16));
            }
        }

        let v1 = _mm256_extracti128_si256::<1>(vec256);
        let cidx1 = _mm_or_si128(
            unsafe { _mm_load_si128(P16REV_TABA.0[m2].as_ptr().cast()) },
            unsafe { _mm_loadu_si128(P16REV_TABB0.0[m3].as_ptr().add(pc2).cast()) },
        );
        let comb1 = _mm_shuffle_epi8(v1, cidx1);
        if KEEP_LEFT {
            unsafe { _mm_storeu_si128(l_ptr.add(lc + (16 - pc01)).cast(), comb1) };
        }
        if KEEP_RIGHT {
            unsafe {
                _mm_storeu_si128(
                    right_ptr.add(rc + pc01).cast(),
                    _mm_shuffle_epi8(comb1, rev16),
                );
            }
        }

        rc += pc_all;
        lc += 32 - pc_all;
        idx += 32;
    }

    if idx < len {
        bm_out[idx >> 3..len.div_ceil(8)].fill(0);
        while idx < len {
            let rank = lut[usize::from(symbols[idx])];
            if rank >= pivot_rank {
                bm_out[idx >> 3] |= 1u8 << (idx & 7);
                if KEEP_RIGHT {
                    right_out[rc] = rank;
                }
                rc += 1;
            } else {
                if KEEP_LEFT {
                    left_out[lc] = rank;
                }
                lc += 1;
            }
            idx += 1;
        }
    }
    debug_assert_eq!(lc + rc, len);
    rc
}

#[target_feature(enable = "avx2,popcnt")]
pub(super) unsafe fn partition_ranks_sides_avx2<const KEEP_LEFT: bool, const KEEP_RIGHT: bool>(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
) -> usize {
    let len = ranks.len();
    let vpivot = _mm_set1_epi8(pivot_rank as i8);
    let r_ptr = ranks.as_ptr();
    let mut lc = 0usize;
    let mut rc = 0usize;
    let mut idx = 0usize;

    let can_store16 =
        (!KEEP_LEFT || left_out.len() >= len + 16) && (!KEEP_RIGHT || right_out.len() >= len + 16);
    if can_store16 {
        let vpivot256 = _mm256_set1_epi8(pivot_rank as i8);
        let rev16 = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        let l_ptr = left_out.as_mut_ptr();
        let right_ptr = right_out.as_mut_ptr();
        while idx + 32 <= len {
            let vec256 = unsafe { _mm256_loadu_si256(r_ptr.add(idx).cast()) };
            let cmp = _mm256_cmpeq_epi8(_mm256_min_epu8(vec256, vpivot256), vpivot256);
            let m32 = _mm256_movemask_epi8(cmp) as u32;
            unsafe {
                bm_out
                    .as_mut_ptr()
                    .add(idx >> 3)
                    .cast::<u32>()
                    .write_unaligned(m32.to_le());
            }
            if !KEEP_LEFT && !KEEP_RIGHT {
                rc += m32.count_ones() as usize;
                idx += 32;
                continue;
            }
            let m0 = (m32 & 0xFF) as usize;
            let m1 = ((m32 >> 8) & 0xFF) as usize;
            let m2 = ((m32 >> 16) & 0xFF) as usize;
            let m3 = (m32 >> 24) as usize;
            let pc0 = m0.count_ones() as usize;
            let pc01 = (m32 & 0xFFFF).count_ones() as usize;
            let pc2 = m2.count_ones() as usize;
            let pc_all = m32.count_ones() as usize;

            let v0 = _mm256_castsi256_si128(vec256);
            let cidx0 = _mm_or_si128(
                unsafe { _mm_load_si128(P16REV_TABA.0[m0].as_ptr().cast()) },
                unsafe { _mm_loadu_si128(P16REV_TABB0.0[m1].as_ptr().add(pc0).cast()) },
            );
            let comb0 = _mm_shuffle_epi8(v0, cidx0);
            if KEEP_LEFT {
                unsafe { _mm_storeu_si128(l_ptr.add(lc).cast(), comb0) };
            }
            if KEEP_RIGHT {
                unsafe {
                    _mm_storeu_si128(right_ptr.add(rc).cast(), _mm_shuffle_epi8(comb0, rev16));
                }
            }

            let v1 = _mm256_extracti128_si256::<1>(vec256);
            let cidx1 = _mm_or_si128(
                unsafe { _mm_load_si128(P16REV_TABA.0[m2].as_ptr().cast()) },
                unsafe { _mm_loadu_si128(P16REV_TABB0.0[m3].as_ptr().add(pc2).cast()) },
            );
            let comb1 = _mm_shuffle_epi8(v1, cidx1);
            if KEEP_LEFT {
                unsafe { _mm_storeu_si128(l_ptr.add(lc + (16 - pc01)).cast(), comb1) };
            }
            if KEEP_RIGHT {
                unsafe {
                    _mm_storeu_si128(
                        right_ptr.add(rc + pc01).cast(),
                        _mm_shuffle_epi8(comb1, rev16),
                    );
                }
            }

            rc += pc_all;
            lc += 32 - pc_all;
            idx += 32;
        }
    }

    while idx + 16 <= len {
        let vec = unsafe { _mm_loadu_si128(r_ptr.add(idx).cast()) };
        // Unsigned `vec >= vpivot` iff `min_epu8(vec, vpivot) == vpivot`.
        let cmp = _mm_cmpeq_epi8(_mm_min_epu8(vec, vpivot), vpivot);
        let m16 = _mm_movemask_epi8(cmp) as u32;
        let m0 = (m16 & 0xFF) as usize;
        let m1 = ((m16 >> 8) & 0xFF) as usize;
        bm_out[idx >> 3] = m0 as u8;
        bm_out[(idx >> 3) + 1] = m1 as u8;

        let pop0 = usize::from(POPCNT8[m0]);
        if KEEP_LEFT {
            let l_shuf0 = unsafe { _mm_loadl_epi64(COMPRESS_LEFT_TAB.0[m0].as_ptr().cast()) };
            unsafe {
                _mm_storel_epi64(
                    left_out.as_mut_ptr().add(lc).cast(),
                    _mm_shuffle_epi8(vec, l_shuf0),
                );
            }
            lc += 8 - pop0;
        }
        if KEEP_RIGHT {
            let r_shuf0 = unsafe { _mm_loadl_epi64(COMPRESS_RIGHT_TAB.0[m0].as_ptr().cast()) };
            unsafe {
                _mm_storel_epi64(
                    right_out.as_mut_ptr().add(rc).cast(),
                    _mm_shuffle_epi8(vec, r_shuf0),
                );
            }
        }
        rc += pop0;

        let pop1 = usize::from(POPCNT8[m1]);
        if KEEP_LEFT || KEEP_RIGHT {
            let vhi = _mm_srli_si128::<8>(vec);
            if KEEP_LEFT {
                let l_shuf1 = unsafe { _mm_loadl_epi64(COMPRESS_LEFT_TAB.0[m1].as_ptr().cast()) };
                unsafe {
                    _mm_storel_epi64(
                        left_out.as_mut_ptr().add(lc).cast(),
                        _mm_shuffle_epi8(vhi, l_shuf1),
                    );
                }
                lc += 8 - pop1;
            }
            if KEEP_RIGHT {
                let r_shuf1 = unsafe { _mm_loadl_epi64(COMPRESS_RIGHT_TAB.0[m1].as_ptr().cast()) };
                unsafe {
                    _mm_storel_epi64(
                        right_out.as_mut_ptr().add(rc).cast(),
                        _mm_shuffle_epi8(vhi, r_shuf1),
                    );
                }
            }
        }
        rc += pop1;

        idx += 16;
    }

    if idx < len {
        bm_out[idx >> 3..len.div_ceil(8)].fill(0);
        while idx < len {
            let rank = ranks[idx];
            if rank >= pivot_rank {
                bm_out[idx >> 3] |= 1u8 << (idx & 7);
                if KEEP_RIGHT {
                    right_out[rc] = rank;
                }
                rc += 1;
            } else if KEEP_LEFT {
                left_out[lc] = rank;
                lc += 1;
            }
            idx += 1;
        }
    }
    rc
}

/// AVX2 `vpmaddubsw` + `vpmaddwd` flat packer (`avx2_pack.h:60-93`).
///
/// # Safety
/// AVX2 is available, all rank differences are in `0..(1 << depth)`, and
/// `out_ptr` has `total_bytes` writable bytes. `ZERO_BASE` requires `base_rank == 0`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn pack_flat_codes_avx2<const ZERO_BASE: bool>(
    depth: u8,
    ranks: &[u8],
    base_rank: u8,
    out_ptr: *mut u8,
    total_bytes: usize,
) -> usize {
    let len = ranks.len();
    let r_ptr = ranks.as_ptr();
    let vbase = _mm256_set1_epi8(base_rank as i8);
    debug_assert!(!ZERO_BASE || base_rank == 0);
    let mut idx = 0usize;

    match depth {
        2 | 3 | 5 | 6 | 7 => {
            let d_u32 = u32::from(depth);
            let d_usize = usize::from(depth);
            let c0 = _mm256_set1_epi16(((1i16 << d_u32) << 8) | 1);
            let c1 = _mm256_set1_epi32(((1i32 << (2 * d_u32)) << 16) | 1);
            let c3 = _mm256_set1_epi64x((1i64 << (4 * d_u32)) - 1);
            let compact = match depth {
                2 => _mm256_setr_epi8(
                    0, 1, 8, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 8, 9, -1, -1,
                    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                ),
                3 => _mm256_setr_epi8(
                    0, 1, 2, 8, 9, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 2, 8, 9, 10,
                    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                ),
                5 => _mm256_setr_epi8(
                    0, 1, 2, 3, 4, 8, 9, 10, 11, 12, -1, -1, -1, -1, -1, -1, 0, 1, 2, 3, 4, 8, 9,
                    10, 11, 12, -1, -1, -1, -1, -1, -1,
                ),
                6 => _mm256_setr_epi8(
                    0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, -1, -1, -1, -1, 0, 1, 2, 3, 4, 5, 8, 9,
                    10, 11, 12, 13, -1, -1, -1, -1,
                ),
                _ => _mm256_setr_epi8(
                    0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, -1, -1, 0, 1, 2, 3, 4, 5, 6, 8,
                    9, 10, 11, 12, 13, 14, -1, -1,
                ),
            };
            while idx + 32 <= len && ((idx * d_usize) >> 3) + 2 * d_usize + 16 <= total_bytes {
                // The caller guarantees normalized ranks fit the code width;
                // no mask is needed, and zero-base nodes need no subtraction.
                let ranks = unsafe { _mm256_loadu_si256(r_ptr.add(idx).cast()) };
                let cb = if ZERO_BASE {
                    ranks
                } else {
                    _mm256_sub_epi8(ranks, vbase)
                };
                let mut val = _mm256_maddubs_epi16(c0, cb);
                val = _mm256_madd_epi16(val, c1);
                let shifted = match depth {
                    2 => _mm256_srli_epi64::<24>(val),
                    3 => _mm256_srli_epi64::<20>(val),
                    5 => _mm256_srli_epi64::<12>(val),
                    6 => _mm256_srli_epi64::<8>(val),
                    _ => _mm256_srli_epi64::<4>(val),
                };
                val = _mm256_or_si256(_mm256_and_si256(val, c3), _mm256_andnot_si256(c3, shifted));
                let out_y = _mm256_shuffle_epi8(val, compact);
                let outpos = (idx * d_usize) >> 3;
                unsafe {
                    _mm_storeu_si128(out_ptr.add(outpos).cast(), _mm256_castsi256_si128(out_y));
                    _mm_storeu_si128(
                        out_ptr.add(outpos + 2 * d_usize).cast(),
                        _mm256_extracti128_si256::<1>(out_y),
                    );
                }
                idx += 32;
            }
        }
        4 => {
            let c0 = _mm256_set1_epi16((16 << 8) | 1);
            let compact = _mm256_setr_epi8(
                0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1, 0, 2, 4, 6, 8, 10, 12,
                14, -1, -1, -1, -1, -1, -1, -1, -1,
            );
            while idx + 32 <= len {
                // The caller guarantees normalized ranks fit the code width;
                // no mask is needed, and zero-base nodes need no subtraction.
                let ranks = unsafe { _mm256_loadu_si256(r_ptr.add(idx).cast()) };
                let cb = if ZERO_BASE {
                    ranks
                } else {
                    _mm256_sub_epi8(ranks, vbase)
                };
                let packed = _mm256_shuffle_epi8(_mm256_maddubs_epi16(c0, cb), compact);
                let outpos = idx >> 1;
                unsafe {
                    _mm_storel_epi64(out_ptr.add(outpos).cast(), _mm256_castsi256_si128(packed));
                    _mm_storel_epi64(
                        out_ptr.add(outpos + 8).cast(),
                        _mm256_extracti128_si256::<1>(packed),
                    );
                }
                idx += 32;
            }
        }
        _ => {}
    }
    idx
}

/// Detects the kernels' feature sets with `CPUID` and `XGETBV`, for `no_std` builds where
/// `is_x86_feature_detected!` is unavailable. The result is cached after the first call.
#[cfg(not(feature = "std"))]
#[inline]
fn cpuid_features() -> X86Features {
    use core::sync::atomic::AtomicUsize;
    use core::sync::atomic::Ordering;

    static BITS: AtomicUsize = AtomicUsize::new(0);
    let mut bits = BITS.load(Ordering::Relaxed);
    if bits == 0 {
        bits = detect_bits() | 1;
        BITS.store(bits, Ordering::Relaxed);
    }
    let has = |b: usize| bits & b != 0;
    X86Features {
        popcnt: has(POPCNT),
        avx2: has(AVX2),
        fast_pdep: has(FAST_PDEP),
        avx512: has(AVX512),
        avx512_vpopcnt: has(AVX512) && has(VPOPCNT),
        avx512_hist: has(AVX512) && has(HIST),
    }
}

#[cfg(not(feature = "std"))]
const POPCNT: usize = 1 << 1;
#[cfg(not(feature = "std"))]
const AVX2: usize = 1 << 2;
#[cfg(not(feature = "std"))]
const AVX512: usize = 1 << 3;
#[cfg(not(feature = "std"))]
const VPOPCNT: usize = 1 << 4;
#[cfg(not(feature = "std"))]
const HIST: usize = 1 << 5;
#[cfg(not(feature = "std"))]
const FAST_PDEP: usize = 1 << 6;

/// Reads `CPUID` leaves 1 and 7 and, when the OS enables `XSAVE`, the register state it saves
/// (`XCR0`): a vector extension is usable only if the OS saves its registers.
#[cfg(not(feature = "std"))]
#[cold]
#[inline(never)]
fn detect_bits() -> usize {
    use core::arch::x86_64::__cpuid_count;
    use core::arch::x86_64::CpuidResult;

    // `__cpuid_count` is safe from Rust 1.94 on, but unsafe at the crate's MSRV.
    #[allow(unused_unsafe, reason = "`__cpuid_count` is unsafe before Rust 1.94")]
    // SAFETY: every x86_64 CPU implements `CPUID`.
    let cpuid = |leaf: u32, sub_leaf: u32| unsafe { __cpuid_count(leaf, sub_leaf) };
    let bit = |reg: u32, n: u32| reg >> n & 1 != 0;
    let root = cpuid(0, 0);
    let max_leaf = root.eax;
    let leaf1 = cpuid(1, 0);
    let leaf7 = if max_leaf >= 7 {
        cpuid(7, 0)
    } else {
        CpuidResult {
            eax: 0,
            ebx: 0,
            ecx: 0,
            edx: 0,
        }
    };
    let xcr0 = if bit(leaf1.ecx, 27) {
        // SAFETY: CPUID.1:ECX.OSXSAVE[bit 27] says the OS enabled `XGETBV`.
        unsafe { xgetbv0() }
    } else {
        0
    };
    let os_avx = xcr0 & 0b110 == 0b110;
    let os_avx512 = os_avx && xcr0 & 0b1110_0000 == 0b1110_0000;

    let popcnt = bit(leaf1.ecx, 23);
    let avx2 = os_avx && bit(leaf1.ecx, 28) && bit(leaf7.ebx, 5);
    let bmi2 = bit(leaf7.ebx, 8);
    let avx512 = os_avx512
        && avx2
        && popcnt
        && bmi2
        && bit(leaf7.ebx, 16) // avx512f
        && bit(leaf7.ebx, 17) // avx512dq
        && bit(leaf7.ebx, 30) // avx512bw
        && bit(leaf7.ebx, 31) // avx512vl
        && bit(leaf7.ecx, 1) // avx512vbmi
        && bit(leaf7.ecx, 6); // avx512vbmi2
    let mut bits = 0;
    if popcnt {
        bits |= POPCNT;
    }
    if avx2 {
        bits |= AVX2;
    }
    if bmi2 && pdep_cpu_policy([root.ebx, root.edx, root.ecx], leaf1.eax) {
        bits |= FAST_PDEP;
    }
    if avx512 {
        bits |= AVX512;
    }
    if bit(leaf7.ecx, 14) {
        bits |= VPOPCNT;
    }
    if bit(leaf7.ecx, 8) && bit(leaf7.ecx, 12) {
        bits |= HIST; // gfni and avx512bitalg
    }
    bits
}

/// # Safety
/// The OS must have enabled `XGETBV` (`CPUID.1:ECX.OSXSAVE`).
#[cfg(not(feature = "std"))]
#[target_feature(enable = "xsave")]
unsafe fn xgetbv0() -> u64 {
    // SAFETY: the caller checked OSXSAVE.
    unsafe { core::arch::x86_64::_xgetbv(0) }
}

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

/// Looks up every byte of `idx` in a `K * 16`-entry table (`K` is 8 or 16): a `VPSHUFB` per
/// 16-entry row on the low four bits, then a tree of `VPBLENDVB` on bits 4 and up. Bytes of
/// `idx` must be below `K * 16`.
#[inline]
#[target_feature(enable = "avx2")]
fn lut_avx2<const K: usize>(rows: &[__m256i; K], idx: __m256i) -> __m256i {
    debug_assert!(K == 8 || K == 16);
    // When `K == 8`, every byte of `idx` is `< 128` (MSB clear) so `VPSHUFB` already masks to the
    // low 4 bits; only `K == 16` needs `AND 0x0F` to clear bit 7.
    let lo = if K == 8 {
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

/// Maps 32 bytes per step through a 256-entry table. Returns `true` if any output byte is
/// `0xFF`.
///
/// # Safety
/// The CPU must support AVX2, and `dst` must hold `src.len()` bytes.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn map_bytes_lut_avx2<const CHECK_FF: bool>(
    src: &[u8],
    lut: &[u8; 256],
    dst: &mut [u8],
) -> bool {
    let len = src.len();
    debug_assert!(dst.len() >= len);
    let rows = lut_rows_avx2::<16>(lut);
    let ff = _mm256_set1_epi8(-1);
    let mut hit = _mm256_setzero_si256();
    let mut idx = 0usize;
    while idx + 32 <= len {
        // SAFETY: `idx + 32 <= len` for both `src` and `dst`.
        unsafe {
            let v = _mm256_loadu_si256(src.as_ptr().add(idx).cast());
            let r = lut_avx2(&rows, v);
            if CHECK_FF {
                hit = _mm256_or_si256(hit, _mm256_cmpeq_epi8(r, ff));
            }
            _mm256_storeu_si256(dst.as_mut_ptr().add(idx).cast(), r);
        }
        idx += 32;
    }
    let mut tail = 0u8;
    for (d, &s) in dst[idx..len].iter_mut().zip(&src[idx..]) {
        let v = lut[usize::from(s)];
        if CHECK_FF {
            tail |= u8::from(v == 0xFF);
        }
        *d = v;
    }
    CHECK_FF && (_mm256_movemask_epi8(hit) != 0 || tail != 0)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn map256_d5(v: __m256i, t0: __m256i, t1: __m256i) -> __m256i {
    _mm256_blendv_epi8(
        _mm256_shuffle_epi8(t0, v),
        _mm256_shuffle_epi8(t1, v),
        _mm256_slli_epi16::<3>(v),
    )
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn map256_d6(v: __m256i, t: &[__m256i; 4]) -> __m256i {
    let s3 = _mm256_slli_epi16::<3>(v);
    let lo = _mm256_blendv_epi8(
        _mm256_shuffle_epi8(t[0], v),
        _mm256_shuffle_epi8(t[1], v),
        s3,
    );
    let hi = _mm256_blendv_epi8(
        _mm256_shuffle_epi8(t[2], v),
        _mm256_shuffle_epi8(t[3], v),
        s3,
    );
    _mm256_blendv_epi8(lo, hi, _mm256_slli_epi16::<2>(v))
}

/// Bounded AVX2 LUT map exploiting `max_sym < 16`, `< 32`, `< 64`, or `< 128`.
/// When `CHECK_FF` is `true`, bytes `> max_sym` map to `0xFF` and returns `true` iff any output
/// byte is `0xFF`.
///
/// # Safety
/// The CPU must support AVX2, `dst` must hold `src.len()` bytes, and when `CHECK_FF` is `true`,
/// `lut[usize::from(max_sym) + 1..]` must all be `0xFF`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn map_bytes_lut_bounded_avx2<const CHECK_FF: bool>(
    src: &[u8],
    lut: &[u8; 256],
    max_sym: u8,
    dst: &mut [u8],
) -> bool {
    let len = src.len();
    debug_assert!(dst.len() >= len);
    if max_sym >= 128 {
        // SAFETY: Same preconditions as `map_bytes_lut_avx2`.
        return unsafe { map_bytes_lut_avx2::<CHECK_FF>(src, lut, dst) };
    }
    let zero = _mm256_setzero_si256();
    let ff = _mm256_set1_epi8(-1);
    let mut hit = _mm256_setzero_si256();
    let mut idx = 0usize;
    if max_sym < 16 {
        // SAFETY: `lut` has 256 bytes.
        let t0 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lut.as_ptr().cast()) });
        let hi_mask = _mm256_set1_epi8(0xF0u8 as i8);
        while idx + 32 <= len {
            // SAFETY: `idx + 32 <= len`.
            unsafe {
                let v = _mm256_loadu_si256(src.as_ptr().add(idx).cast());
                let mut r = _mm256_shuffle_epi8(t0, v);
                if CHECK_FF {
                    let in_range = _mm256_cmpeq_epi8(_mm256_and_si256(v, hi_mask), zero);
                    r = _mm256_blendv_epi8(ff, r, in_range);
                    hit = _mm256_or_si256(hit, _mm256_cmpeq_epi8(r, ff));
                }
                _mm256_storeu_si256(dst.as_mut_ptr().add(idx).cast(), r);
            }
            idx += 32;
        }
    } else if max_sym < 32 {
        // SAFETY: `lut` has 256 bytes.
        let t0 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lut.as_ptr().cast()) });
        let t1 =
            _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lut.as_ptr().add(16).cast()) });
        let hi_mask = _mm256_set1_epi8(0xE0u8 as i8);
        while idx + 32 <= len {
            // SAFETY: `idx + 32 <= len`.
            unsafe {
                let v = _mm256_loadu_si256(src.as_ptr().add(idx).cast());
                let mut r = map256_d5(v, t0, t1);
                if CHECK_FF {
                    let in_range = _mm256_cmpeq_epi8(_mm256_and_si256(v, hi_mask), zero);
                    r = _mm256_blendv_epi8(ff, r, in_range);
                    hit = _mm256_or_si256(hit, _mm256_cmpeq_epi8(r, ff));
                }
                _mm256_storeu_si256(dst.as_mut_ptr().add(idx).cast(), r);
            }
            idx += 32;
        }
    } else if max_sym < 64 {
        // SAFETY: `lut` has 256 bytes.
        let t = [
            _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lut.as_ptr().cast()) }),
            _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lut.as_ptr().add(16).cast()) }),
            _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lut.as_ptr().add(32).cast()) }),
            _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lut.as_ptr().add(48).cast()) }),
        ];
        let hi_mask = _mm256_set1_epi8(0xC0u8 as i8);
        while idx + 32 <= len {
            // SAFETY: `idx + 32 <= len`.
            unsafe {
                let v = _mm256_loadu_si256(src.as_ptr().add(idx).cast());
                let mut r = map256_d6(v, &t);
                if CHECK_FF {
                    let in_range = _mm256_cmpeq_epi8(_mm256_and_si256(v, hi_mask), zero);
                    r = _mm256_blendv_epi8(ff, r, in_range);
                    hit = _mm256_or_si256(hit, _mm256_cmpeq_epi8(r, ff));
                }
                _mm256_storeu_si256(dst.as_mut_ptr().add(idx).cast(), r);
            }
            idx += 32;
        }
    } else {
        let rows = lut_rows_avx2::<8>(lut);
        while idx + 32 <= len {
            // SAFETY: `idx + 32 <= len`.
            unsafe {
                let v = _mm256_loadu_si256(src.as_ptr().add(idx).cast());
                let mut r = lut_avx2(&rows, v);
                if CHECK_FF {
                    r = _mm256_blendv_epi8(r, ff, v);
                    hit = _mm256_or_si256(hit, _mm256_cmpeq_epi8(r, ff));
                }
                _mm256_storeu_si256(dst.as_mut_ptr().add(idx).cast(), r);
            }
            idx += 32;
        }
    }
    let mut tail = 0u8;
    for (d, &s) in dst[idx..len].iter_mut().zip(&src[idx..]) {
        let v = lut[usize::from(s)];
        if CHECK_FF {
            tail |= u8::from(v == 0xFF);
        }
        *d = v;
    }
    CHECK_FF && (_mm256_movemask_epi8(hit) != 0 || tail != 0)
}

/// Packs `src[i] == target_sym` into LSB-first bitmap `bm_out[..src.len().div_ceil(8)]`, clearing
/// trailing bits past `src.len()`, and returns the number of matching bytes.
///
/// # Safety
/// The CPU must support `AVX2` and `bm_out.len() >= src.len().div_ceil(8)`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn pack_eq_bytes_avx2(src: &[u8], target_sym: u8, bm_out: &mut [u8]) -> usize {
    let len = src.len();
    let nbytes = len.div_ceil(8);
    debug_assert!(bm_out.len() >= nbytes);
    let vt = _mm256_set1_epi8(target_sym as i8);
    let sp = src.as_ptr();
    let bp = bm_out.as_mut_ptr();
    let mut idx = 0usize;
    let mut rc = 0usize;
    while idx + 128 <= len {
        // SAFETY: The complete batch covers 128 source bytes and 16 bitmap bytes.
        // Load all four vectors before writing the two packed bitmap words.
        unsafe {
            let a = _mm256_loadu_si256(sp.add(idx).cast());
            let b = _mm256_loadu_si256(sp.add(idx + 32).cast());
            let c = _mm256_loadu_si256(sp.add(idx + 64).cast());
            let d = _mm256_loadu_si256(sp.add(idx + 96).cast());
            let ma = _mm256_movemask_epi8(_mm256_cmpeq_epi8(a, vt)) as u32;
            let mb = _mm256_movemask_epi8(_mm256_cmpeq_epi8(b, vt)) as u32;
            let mc = _mm256_movemask_epi8(_mm256_cmpeq_epi8(c, vt)) as u32;
            let md = _mm256_movemask_epi8(_mm256_cmpeq_epi8(d, vt)) as u32;
            let first = u64::from(ma) | (u64::from(mb) << 32);
            let second = u64::from(mc) | (u64::from(md) << 32);
            core::ptr::write_unaligned(bp.add(idx >> 3).cast::<u64>(), first.to_le());
            core::ptr::write_unaligned(bp.add((idx >> 3) + 8).cast::<u64>(), second.to_le());
            rc += first.count_ones() as usize + second.count_ones() as usize;
        }
        idx += 128;
    }
    while idx + 32 <= len {
        // SAFETY: `idx + 32 <= len` bounds both the 32-byte load and the 4-byte bitmap store.
        unsafe {
            let v = _mm256_loadu_si256(sp.add(idx).cast());
            let m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vt)) as u32;
            core::ptr::write_unaligned(bp.add(idx >> 3).cast::<u32>(), m.to_le());
            rc += m.count_ones() as usize;
        }
        idx += 32;
    }
    if idx < len {
        bm_out[idx >> 3..nbytes].fill(0);
        while idx < len {
            if src[idx] == target_sym {
                bm_out[idx >> 3] |= 1u8 << (idx & 7);
                rc += 1;
            }
            idx += 1;
        }
    }
    rc
}

/// Returns `true` iff every byte in `bytes` equals `expected`, scanning 32 bytes per AVX2 step.
///
/// # Safety
/// The CPU must support `AVX2`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn all_bytes_eq_avx2(bytes: &[u8], expected: u8) -> bool {
    let ve = _mm256_set1_epi8(expected as i8);
    let ptr = bytes.as_ptr();
    let mut idx = 0usize;
    while idx + 32 <= bytes.len() {
        // SAFETY: `idx + 32 <= bytes.len()`.
        let v = unsafe { _mm256_loadu_si256(ptr.add(idx).cast()) };
        if _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, ve)) != -1 {
            return false;
        }
        idx += 32;
    }
    bytes[idx..].iter().all(|&b| b == expected)
}

/// A one-shuffle membership table when each low nibble identifies at most one symbol.
#[inline]
pub(super) fn unique_nibble_membership(seen_bits: &[u8; 32]) -> Option<[u8; 16]> {
    // An unused slot differs in its low nibble from its own index, so it cannot
    // falsely match any input byte that selects that slot.
    let mut table = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14];
    let mut used = 0u16;
    for (bucket, &bits) in seen_bits.iter().enumerate() {
        let mut bits = bits;
        while bits != 0 {
            let bit = bits.trailing_zeros() as u8;
            let sym = (bucket as u8) * 8 + bit;
            bits &= bits - 1;
            let nibble = usize::from(sym & 15);
            let key = 1u16 << nibble;
            if used & key != 0 {
                return None;
            }
            used |= key;
            table[nibble] = sym;
        }
    }
    Some(table)
}

/// # Safety
/// CPU supports AVX2, and `table` is the exact unique-nibble representation of `seen_bits`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn find_first_unseen_nibbles_avx2(
    bytes: &[u8],
    seen_bits: &[u8; 32],
    table: &[u8; 16],
) -> Option<usize> {
    let mask = _mm256_set1_epi8(15);
    // SAFETY: The lookup contains 16 initialized bytes. Every vector source load
    // below is bounded to bytes; the remaining suffix uses scalar membership.
    unsafe {
        let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(table.as_ptr().cast()));
        let mut idx = 0;
        while idx + 128 <= bytes.len() {
            macro_rules! known {
                ($off:literal) => {{
                    let v = _mm256_loadu_si256(bytes.as_ptr().add(idx + $off).cast());
                    _mm256_cmpeq_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(v, mask)), v)
                }};
            }
            let known = _mm256_and_si256(
                _mm256_and_si256(known!(0), known!(32)),
                _mm256_and_si256(known!(64), known!(96)),
            );
            if _mm256_movemask_epi8(known) != -1 {
                return bytes[idx..idx + 128]
                    .iter()
                    .position(|&b| seen_bits[usize::from(b >> 3)] & (1u8 << (b & 7)) == 0)
                    .map(|off| idx + off);
            }
            idx += 128;
        }
        while idx + 32 <= bytes.len() {
            let v = _mm256_loadu_si256(bytes.as_ptr().add(idx).cast());
            let known = _mm256_cmpeq_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(v, mask)), v);
            let missing = !(_mm256_movemask_epi8(known) as u32);
            if missing != 0 {
                return Some(idx + missing.trailing_zeros() as usize);
            }
            idx += 32;
        }
        bytes[idx..]
            .iter()
            .position(|&b| seen_bits[usize::from(b >> 3)] & (1u8 << (b & 7)) == 0)
            .map(|off| idx + off)
    }
}

/// Returns the index of the first byte `b` in `bytes` whose bit in `seen_bits` is `0`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn find_first_unseen_avx2(bytes: &[u8], seen_bits: &[u8; 32]) -> Option<usize> {
    let sp = bytes.as_ptr();
    let len = bytes.len();
    let bit_lut = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 4, 8, 16, 32, 64, -128, 0, 0,
        0, 0, 0, 0, 0, 0,
    );
    let mask7 = _mm256_set1_epi8(7);
    let mask0f = _mm256_set1_epi8(0x0F);
    // SAFETY: `seen_bits` has 32 bytes.
    let (seen_lo, seen_hi) = unsafe {
        (
            _mm256_broadcastsi128_si256(_mm_loadu_si128(seen_bits.as_ptr().cast())),
            _mm256_broadcastsi128_si256(_mm_loadu_si128(seen_bits.as_ptr().add(16).cast())),
        )
    };
    let mut idx = 0usize;
    while idx < len {
        let chunk_end = (idx + 256).min(len);
        let mut acc = _mm256_setzero_si256();
        let mut p = idx;
        while p + 64 <= chunk_end {
            // SAFETY: `p + 64 <= chunk_end <= len`.
            unsafe {
                let v0 = _mm256_loadu_si256(sp.add(p).cast());
                let v1 = _mm256_loadu_si256(sp.add(p + 32).cast());
                let idx0 = _mm256_and_si256(_mm256_srli_epi16(v0, 3), mask0f);
                let idx1 = _mm256_and_si256(_mm256_srli_epi16(v1, 3), mask0f);
                let b0 = _mm256_shuffle_epi8(bit_lut, _mm256_and_si256(v0, mask7));
                let b1 = _mm256_shuffle_epi8(bit_lut, _mm256_and_si256(v1, mask7));
                let m0 = _mm256_blendv_epi8(
                    _mm256_shuffle_epi8(seen_lo, idx0),
                    _mm256_shuffle_epi8(seen_hi, idx0),
                    v0,
                );
                let m1 = _mm256_blendv_epi8(
                    _mm256_shuffle_epi8(seen_lo, idx1),
                    _mm256_shuffle_epi8(seen_hi, idx1),
                    v1,
                );
                let u0 = _mm256_andnot_si256(m0, b0);
                let u1 = _mm256_andnot_si256(m1, b1);
                acc = _mm256_or_si256(acc, _mm256_or_si256(u0, u1));
            }
            p += 64;
        }
        if _mm256_testz_si256(acc, acc) == 0 {
            return bytes[idx..p]
                .iter()
                .position(|&b| seen_bits[usize::from(b >> 3)] & (1u8 << (b & 7)) == 0)
                .map(|off| idx + off);
        }
        if let Some(off) = bytes[p..chunk_end]
            .iter()
            .position(|&b| seen_bits[usize::from(b >> 3)] & (1u8 << (b & 7)) == 0)
        {
            return Some(p + off);
        }
        idx = chunk_end;
    }
    None
}

/// Unpacks `len` 7-bit codes (LSB first) through `c2s`, 32 per AVX2 u32-lane pair-gather step,
/// with a 16-wide SSE pair-gather tail and 8-wide scalar u64 tail (`x86.h:626-676`, `810-894`).
///
/// # Safety
/// The CPU must support AVX2, `out.len() >= len` and `packed` must hold `ceil(7 * len / 8)`
/// bytes.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn unpack_flat_d7_avx2(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 256],
    out: &mut [u8],
) {
    debug_assert!(out.len() >= len);
    let rows = lut_rows_avx2::<8>(c2s);
    let g_lo128 = _mm_setr_epi8(0, 1, 2, 3, 1, 2, 3, 4, 3, 4, 5, 6, 5, 6, 7, 8);
    let g_hi128 = _mm_setr_epi8(7, 8, 9, 10, 8, 9, 10, 11, 10, 11, 12, 13, 12, 13, 14, 15);
    let g_lo = _mm256_broadcastsi128_si256(g_lo128);
    let g_hi = _mm256_broadcastsi128_si256(g_hi128);
    let mul7_128 = _mm_setr_epi32(64, 1, 4, 16);
    let mul7 = _mm256_broadcastsi128_si256(mul7_128);
    let m7f_even = _mm256_set1_epi32(0x0000_007F);
    let m7f_odd = _mm256_set1_epi32(0x0000_7F00);
    let p = packed.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut idx = 0usize;
    let mut byte = 0usize;
    // Each step reads 16 bytes from `byte + 14` (bytes `[byte .. byte + 30)`).
    while idx + 32 <= len && byte + 30 <= packed.len() {
        // SAFETY: `byte + 30 <= packed.len()` and `idx + 32 <= len <= out.len()`.
        unsafe {
            let raw = _mm256_loadu2_m128i(p.add(byte + 14).cast(), p.add(byte).cast());
            let xl = _mm256_mullo_epi32(_mm256_shuffle_epi8(raw, g_lo), mul7);
            let xh = _mm256_mullo_epi32(_mm256_shuffle_epi8(raw, g_hi), mul7);
            let cl = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi32::<6>(xl), m7f_even),
                _mm256_and_si256(_mm256_srli_epi32::<5>(xl), m7f_odd),
            );
            let ch = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi32::<6>(xh), m7f_even),
                _mm256_and_si256(_mm256_srli_epi32::<5>(xh), m7f_odd),
            );
            let codes = _mm256_packus_epi32(cl, ch);
            let syms = lut_avx2(&rows, codes);
            _mm256_storeu_si256(out_ptr.add(idx).cast(), syms);
        }
        idx += 32;
        byte += 28;
    }
    if idx + 16 <= len && byte + 16 <= packed.len() {
        // SAFETY: `byte + 16 <= packed.len()` and `idx + 16 <= len <= out.len()`.
        unsafe {
            let raw = _mm_loadu_si128(p.add(byte).cast());
            let xl = _mm_mullo_epi32(_mm_shuffle_epi8(raw, g_lo128), mul7_128);
            let xh = _mm_mullo_epi32(_mm_shuffle_epi8(raw, g_hi128), mul7_128);
            let m_even = _mm256_castsi256_si128(m7f_even);
            let m_odd = _mm256_castsi256_si128(m7f_odd);
            let cl = _mm_or_si128(
                _mm_and_si128(_mm_srli_epi32::<6>(xl), m_even),
                _mm_and_si128(_mm_srli_epi32::<5>(xl), m_odd),
            );
            let ch = _mm_or_si128(
                _mm_and_si128(_mm_srli_epi32::<6>(xh), m_even),
                _mm_and_si128(_mm_srli_epi32::<5>(xh), m_odd),
            );
            let codes = _mm_packus_epi32(cl, ch);
            let r0 = _mm_shuffle_epi8(_mm256_castsi256_si128(rows[0]), codes);
            let r1 = _mm_shuffle_epi8(_mm256_castsi256_si128(rows[1]), codes);
            let r2 = _mm_shuffle_epi8(_mm256_castsi256_si128(rows[2]), codes);
            let r3 = _mm_shuffle_epi8(_mm256_castsi256_si128(rows[3]), codes);
            let r4 = _mm_shuffle_epi8(_mm256_castsi256_si128(rows[4]), codes);
            let r5 = _mm_shuffle_epi8(_mm256_castsi256_si128(rows[5]), codes);
            let r6 = _mm_shuffle_epi8(_mm256_castsi256_si128(rows[6]), codes);
            let r7 = _mm_shuffle_epi8(_mm256_castsi256_si128(rows[7]), codes);
            let s4 = _mm_slli_epi16::<3>(codes);
            let s5 = _mm_slli_epi16::<2>(codes);
            let s6 = _mm_slli_epi16::<1>(codes);
            let a0 = _mm_blendv_epi8(r0, r1, s4);
            let a1 = _mm_blendv_epi8(r2, r3, s4);
            let a2 = _mm_blendv_epi8(r4, r5, s4);
            let a3 = _mm_blendv_epi8(r6, r7, s4);
            let b0 = _mm_blendv_epi8(a0, a1, s5);
            let b1 = _mm_blendv_epi8(a2, a3, s5);
            _mm_storeu_si128(out_ptr.add(idx).cast(), _mm_blendv_epi8(b0, b1, s6));
        }
        idx += 16;
        byte += 14;
    }
    while idx + 8 <= len && byte + 7 <= packed.len() {
        let w = u64::from(packed[byte])
            | (u64::from(packed[byte + 1]) << 8)
            | (u64::from(packed[byte + 2]) << 16)
            | (u64::from(packed[byte + 3]) << 24)
            | (u64::from(packed[byte + 4]) << 32)
            | (u64::from(packed[byte + 5]) << 40)
            | (u64::from(packed[byte + 6]) << 48);
        out[idx] = c2s[(w & 0x7F) as usize];
        out[idx + 1] = c2s[((w >> 7) & 0x7F) as usize];
        out[idx + 2] = c2s[((w >> 14) & 0x7F) as usize];
        out[idx + 3] = c2s[((w >> 21) & 0x7F) as usize];
        out[idx + 4] = c2s[((w >> 28) & 0x7F) as usize];
        out[idx + 5] = c2s[((w >> 35) & 0x7F) as usize];
        out[idx + 6] = c2s[((w >> 42) & 0x7F) as usize];
        out[idx + 7] = c2s[((w >> 49) & 0x7F) as usize];
        idx += 8;
        byte += 7;
    }
    for (i, o) in out[idx..len].iter_mut().enumerate() {
        let bit = (idx + i) * 7;
        let b = bit >> 3;
        let lo = u16::from(packed[b]);
        let hi = packed.get(b + 1).map_or(0, |&x| u16::from(x));
        *o = c2s[usize::from(((lo | (hi << 8)) >> (bit & 7)) & 0x7F)];
    }
}

/// Writes `map_out(src[i])` to `dst[i]`, compiled with `AVX2` so the widening and narrowing
/// loops vectorize. `dst` and `src` have equal lengths.
///
/// # Safety
///
/// The CPU supports `AVX2`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn map_into<In: Copy + Into<u64>, Out, F: Fn(u64) -> Out>(
    dst: &mut [core::mem::MaybeUninit<Out>],
    src: &[In],
    map_out: F,
) {
    for (d, &s) in dst.iter_mut().zip(src) {
        d.write(map_out(s.into()));
    }
}

/// Counts `[w == 0, w == 1, w == 2, w == 3, w == 8]` where `w = (b ^ flip).count_ones()` across
/// `bytes`, 32 bytes per AVX2 `VPSHUFB` nibble-popcount step.
///
/// # Safety
/// The CPU must support `AVX2`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn count_pop01238_bytes_avx2(bytes: &[u8], flip: u8) -> [usize; 5] {
    let vflip = _mm256_set1_epi8(flip as i8);
    let lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let m0f = _mm256_set1_epi8(0x0F);
    let c0 = _mm256_setzero_si256();
    let c1 = _mm256_set1_epi8(1);
    let c2 = _mm256_set1_epi8(2);
    let c3 = _mm256_set1_epi8(3);
    let c8 = _mm256_set1_epi8(8);
    let mut totals = [0usize; 5];
    let mut idx = 0usize;
    let ptr = bytes.as_ptr();
    while idx + 32 <= bytes.len() {
        // SAFETY: `idx + 32 <= bytes.len()`.
        let v = _mm256_xor_si256(unsafe { _mm256_loadu_si256(ptr.add(idx).cast()) }, vflip);
        let lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(v, m0f));
        let hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16::<4>(v), m0f));
        let p = _mm256_add_epi8(lo, hi);
        totals[0] += (_mm256_movemask_epi8(_mm256_cmpeq_epi8(p, c0)) as u32).count_ones() as usize;
        totals[1] += (_mm256_movemask_epi8(_mm256_cmpeq_epi8(p, c1)) as u32).count_ones() as usize;
        totals[2] += (_mm256_movemask_epi8(_mm256_cmpeq_epi8(p, c2)) as u32).count_ones() as usize;
        totals[3] += (_mm256_movemask_epi8(_mm256_cmpeq_epi8(p, c3)) as u32).count_ones() as usize;
        totals[4] += (_mm256_movemask_epi8(_mm256_cmpeq_epi8(p, c8)) as u32).count_ones() as usize;
        idx += 32;
    }
    for &b in &bytes[idx..] {
        match POPCNT8[usize::from(b ^ flip)] {
            0 => totals[0] += 1,
            1 => totals[1] += 1,
            2 => totals[2] += 1,
            3 => totals[3] += 1,
            8 => totals[4] += 1,
            _ => {}
        }
    }
    totals
}

/// Reverses `words_rev` (`u16` words) and writes them in little-endian byte order to `dst_bytes`,
/// 16 words (32 bytes) per AVX2 step.
///
/// # Safety
/// The CPU must support `AVX2` and `dst_bytes` must be valid for `words_rev.len() * 2` writes.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn reverse_copy_u16_le_avx2(words_rev: &[u16], dst_bytes: *mut u8) {
    let shuf = _mm256_setr_epi8(
        14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9, 6, 7,
        4, 5, 2, 3, 0, 1,
    );
    let mut rem = words_rev.len();
    let mut out = dst_bytes;
    while rem >= 16 {
        rem -= 16;
        // SAFETY: `rem + 16 <= words_rev.len()` and `out` has at least 32 bytes left.
        unsafe {
            let v = _mm256_loadu_si256(words_rev.as_ptr().add(rem).cast());
            let s = _mm256_shuffle_epi8(v, shuf);
            let r = _mm256_permute2x128_si256::<0x01>(s, s);
            _mm256_storeu_si256(out.cast(), r);
            out = out.add(32);
        }
    }
    for &word in words_rev[..rem].iter().rev() {
        let le = word.to_le_bytes();
        // SAFETY: `out` has 2 bytes left per remaining word.
        unsafe {
            *out = le[0];
            *out.add(1) = le[1];
            out = out.add(2);
        }
    }
}

#[repr(align(32))]
struct AlignedPerm8([[i32; 8]; 256]);

const fn build_rans_exp_shuf8() -> AlignedPerm8 {
    let mut tab = [[0i32; 8]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut src = 0i32;
        let mut lane = 0usize;
        while lane < 8 {
            tab[m][lane] = src;
            if ((m >> lane) & 1) != 0 {
                src += 1;
            }
            lane += 1;
        }
        m += 1;
    }
    AlignedPerm8(tab)
}

static RANS_EXP_SHUF8: AlignedPerm8 = build_rans_exp_shuf8();

/// 8-lane AVX2 static byte-rANS decoder (4 groups of 8 lanes = 32 lanes per stripe).
///
/// # Safety
/// `out` is valid for `nbytes` writes.
#[target_feature(enable = "avx2,popcnt")]
pub(super) unsafe fn decode_byte_rans_avx2(
    states: &mut [u32; 32],
    table: &[u32; 2048],
    words: &[[u8; 2]],
    xor_mask: u8,
    rans_l: u32,
    out: *mut u8,
    nbytes: usize,
) -> Option<usize> {
    // SAFETY: `states` holds 32 `u32` lanes.
    let mut l0 = unsafe { _mm256_loadu_si256(states.as_ptr().cast()) };
    let mut l1 = unsafe { _mm256_loadu_si256(states.as_ptr().add(8).cast()) };
    let mut l2 = unsafe { _mm256_loadu_si256(states.as_ptr().add(16).cast()) };
    let mut l3 = unsafe { _mm256_loadu_si256(states.as_ptr().add(24).cast()) };
    let slot_mask = _mm256_set1_epi32(2047);
    let low11 = _mm256_set1_epi32(0x7FF);
    let sign_bit = _mm256_set1_epi32(i32::MIN);
    let l_signed = _mm256_set1_epi32((rans_l as i32) ^ i32::MIN);
    let flip = _mm_set1_epi8(xor_mask as i8);
    let byte_shuf = _mm256_setr_epi8(
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 4, 8, 12, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1,
    );
    let t_ptr = table.as_ptr().cast::<i32>();
    let w_ptr = words.as_ptr();
    let w_len = words.len();
    let mut word_pos = 0usize;
    let mut base = 0usize;

    // Fast path: 32 bytes/iter with >= 32 words remaining (at most 8 words per 8-lane step).
    // Keeping `memcpy` out of this loop lets all 4 lane vectors stay in YMM registers.
    while base + 32 <= nbytes && w_len - word_pos >= 32 {
        macro_rules! step_fast {
            ($lane:expr, $off:expr) => {{
                let state = $lane;
                // SAFETY: masked slots are in `0..2048`, inside `table`.
                let slot = unsafe {
                    _mm256_i32gather_epi32::<4>(t_ptr, _mm256_and_si256(state, slot_mask))
                };
                let packed = _mm256_shuffle_epi8(slot, byte_shuf);
                let lo4 = _mm256_castsi256_si128(packed);
                let hi4 = _mm256_extracti128_si256::<1>(packed);
                let bytes8 = _mm_xor_si128(_mm_unpacklo_epi32(lo4, hi4), flip);
                // SAFETY: `base + 32 <= nbytes` and `$off <= 24`.
                unsafe { _mm_storel_epi64(out.add(base + $off).cast(), bytes8) };
                let next = _mm256_add_epi32(
                    _mm256_mullo_epi32(
                        _mm256_srli_epi32::<19>(slot),
                        _mm256_srli_epi32::<11>(state),
                    ),
                    _mm256_and_si256(_mm256_srli_epi32::<8>(slot), low11),
                );
                let need_vec = _mm256_cmpgt_epi32(l_signed, _mm256_xor_si256(next, sign_bit));
                let need = _mm256_movemask_ps(_mm256_castsi256_ps(need_vec)) as usize;
                if need != 0 {
                    // SAFETY: loop guard guarantees at least 8 words remain for each of the 4 steps.
                    let raw16 = unsafe { _mm_loadu_si128(w_ptr.add(word_pos).cast()) };
                    let fresh = _mm256_cvtepu16_epi32(raw16);
                    // SAFETY: `RANS_EXP_SHUF8` is 32-byte aligned and `need < 256`.
                    let perm =
                        unsafe { _mm256_load_si256(RANS_EXP_SHUF8.0[need].as_ptr().cast()) };
                    let expanded = _mm256_permutevar8x32_epi32(fresh, perm);
                    let renorm = _mm256_or_si256(_mm256_slli_epi32::<16>(next), expanded);
                    $lane = _mm256_blendv_epi8(next, renorm, need_vec);
                    word_pos += _popcnt64(need as i64) as usize;
                } else {
                    $lane = next;
                }
            }};
        }
        step_fast!(l0, 0);
        step_fast!(l1, 8);
        step_fast!(l2, 16);
        step_fast!(l3, 24);
        base += 32;
    }

    let mut lanes = [l0, l1, l2, l3];
    while base < nbytes {
        for lane in &mut lanes {
            let state = *lane;
            // SAFETY: masked slots are in `0..2048`, inside `table`.
            let slot =
                unsafe { _mm256_i32gather_epi32::<4>(t_ptr, _mm256_and_si256(state, slot_mask)) };
            let packed = _mm256_shuffle_epi8(slot, byte_shuf);
            let lo4 = _mm256_castsi256_si128(packed);
            let hi4 = _mm256_extracti128_si256::<1>(packed);
            let bytes8 = _mm_xor_si128(_mm_unpacklo_epi32(lo4, hi4), flip);
            if base + 8 <= nbytes {
                // SAFETY: `base + 8 <= nbytes`.
                unsafe { _mm_storel_epi64(out.add(base).cast(), bytes8) };
            } else if base < nbytes {
                let tail = (_mm_cvtsi128_si64(bytes8) as u64).to_le_bytes();
                for (i, &b) in tail[..nbytes - base].iter().enumerate() {
                    // SAFETY: `base + i < nbytes`.
                    unsafe { *out.add(base + i) = b };
                }
            }
            let next = _mm256_add_epi32(
                _mm256_mullo_epi32(
                    _mm256_srli_epi32::<19>(slot),
                    _mm256_srli_epi32::<11>(state),
                ),
                _mm256_and_si256(_mm256_srli_epi32::<8>(slot), low11),
            );
            let need_vec = _mm256_cmpgt_epi32(l_signed, _mm256_xor_si256(next, sign_bit));
            let need = _mm256_movemask_ps(_mm256_castsi256_ps(need_vec)) as usize;
            if need != 0 {
                let count = _popcnt64(need as i64) as usize;
                let left = w_len - word_pos;
                if count > left {
                    return None;
                }
                let raw16 = if left >= 8 {
                    // SAFETY: `left >= 8` guarantees 16 readable bytes at `words[word_pos..]`.
                    unsafe { _mm_loadu_si128(w_ptr.add(word_pos).cast()) }
                } else {
                    let mut tmp = [[0u8; 2]; 8];
                    tmp[..left].copy_from_slice(&words[word_pos..]);
                    // SAFETY: `tmp` holds 16 bytes.
                    unsafe { _mm_loadu_si128(tmp.as_ptr().cast()) }
                };
                let fresh = _mm256_cvtepu16_epi32(raw16);
                // SAFETY: `RANS_EXP_SHUF8` is 32-byte aligned and `need < 256`.
                let perm = unsafe { _mm256_load_si256(RANS_EXP_SHUF8.0[need].as_ptr().cast()) };
                let expanded = _mm256_permutevar8x32_epi32(fresh, perm);
                let renorm = _mm256_or_si256(_mm256_slli_epi32::<16>(next), expanded);
                *lane = _mm256_blendv_epi8(next, renorm, need_vec);
                word_pos += count;
            } else {
                *lane = next;
            }
            base += 8;
        }
    }

    // SAFETY: `states` holds 32 `u32` lanes.
    unsafe {
        _mm256_storeu_si256(states.as_mut_ptr().cast(), lanes[0]);
        _mm256_storeu_si256(states.as_mut_ptr().add(8).cast(), lanes[1]);
        _mm256_storeu_si256(states.as_mut_ptr().add(16).cast(), lanes[2]);
        _mm256_storeu_si256(states.as_mut_ptr().add(24).cast(), lanes[3]);
    }
    Some(word_pos)
}

/// 8-wide AVX2 backward 0/1 sweep for one destination row of `solve_slot_dp`.
///
/// Mirrors `dp_sweep_row_avx512` using non-FMA `_mm256_add_ps(src, _mm256_mul_ps(va, dp))` so
/// floating-point rounding is bit-identical to scalar and AVX-512.
///
/// # Safety
///
/// Requires `AVX2`; `row` and `prow` hold at least `jcap + 1` elements and `dpt_parity` holds
/// at least `(bmax + 1) * dpt_stride` floats with `dpt_stride > jcap`.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dp_sweep_row_avx2<const NONNEGATIVE: bool>(
    row: &mut [f32],
    prow: &mut [core::mem::MaybeUninit<u16>],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    a_row: &[f32; 9],
    tc1: f32,
    dpt_parity: &[f32],
    dpt_stride: usize,
) {
    use core::arch::x86_64::_CMP_GT_OQ;
    use core::arch::x86_64::_CMP_LT_OQ;
    use core::arch::x86_64::_mm_blendv_epi8;
    use core::arch::x86_64::_mm_packs_epi32;
    use core::arch::x86_64::_mm_set1_epi16;
    use core::arch::x86_64::_mm_storeu_si128;
    use core::arch::x86_64::_mm256_add_ps;
    use core::arch::x86_64::_mm256_and_ps;
    use core::arch::x86_64::_mm256_blendv_ps;
    use core::arch::x86_64::_mm256_castps_si256;
    use core::arch::x86_64::_mm256_castsi256_si128;
    use core::arch::x86_64::_mm256_cmp_ps;
    use core::arch::x86_64::_mm256_extracti128_si256;
    use core::arch::x86_64::_mm256_loadu_ps;
    use core::arch::x86_64::_mm256_mul_ps;
    use core::arch::x86_64::_mm256_set1_ps;
    use core::arch::x86_64::_mm256_storeu_ps;

    debug_assert!(row.len() > jcap && prow.len() > jcap);
    if jcap < 32 && dpt_stride > jcap && bmax <= 8 {
        // SAFETY: Same initialized bounds as this sweep; the width and stride guards
        // ensure all live lanes fit the register specialization.
        unsafe {
            super::x86_dp::sweep_avx2(
                row, prow, jcap, border, bmax, a_row, tc1, dpt_parity, dpt_stride,
            );
        }
        return;
    }
    prow[..=jcap].fill(core::mem::MaybeUninit::new(0));
    let rp = row.as_mut_ptr();
    let pp = prow.as_mut_ptr().cast::<u16>();
    let vtc = _mm256_set1_ps(tc1);
    let vneg_inf = _mm256_set1_ps(f32::NEG_INFINITY);

    for &b in border {
        if b > bmax {
            continue;
        }
        let jstep = 1usize << (b - 1);
        if jcap < jstep {
            continue;
        }
        debug_assert!(dpt_parity.len() > b * dpt_stride + jcap);
        let a = a_row[b];
        let va = _mm256_set1_ps(a);
        let bit = 1u16 << b;
        let vbit = _mm_set1_epi16(bit as i16);
        // SAFETY: `b * dpt_stride + j` stays in `dpt_parity` for every `j <= jcap` (caller).
        let dpb = unsafe { dpt_parity.as_ptr().add(b * dpt_stride) };
        let mut end = jcap - jstep + 1;
        while end >= 8 {
            let start = end - 8;
            // SAFETY: `start + 8 <= jcap - jstep + 1`, so sources stay `<= jcap - jstep` and
            // destinations `<= jcap`, inside `row`, `prow`, and `dpt_parity`.
            unsafe {
                let src = _mm256_loadu_ps(rp.add(start));
                let dp = _mm256_loadu_ps(dpb.add(start));
                let dst = _mm256_loadu_ps(rp.add(start + jstep));
                let psrc = _mm_loadu_si128(pp.add(start).cast());
                let pdst = _mm_loadu_si128(pp.add(start + jstep).cast());
                let cand = _mm256_add_ps(_mm256_add_ps(src, _mm256_mul_ps(va, dp)), vtc);
                let better = _mm256_cmp_ps::<_CMP_LT_OQ>(cand, dst);
                let take = if NONNEGATIVE {
                    better
                } else {
                    _mm256_and_ps(better, _mm256_cmp_ps::<_CMP_GT_OQ>(src, vneg_inf))
                };
                _mm256_storeu_ps(rp.add(start + jstep), _mm256_blendv_ps(dst, cand, take));
                let take_i = _mm256_castps_si256(take);
                let m16 = _mm_packs_epi32(
                    _mm256_castsi256_si128(take_i),
                    _mm256_extracti128_si256::<1>(take_i),
                );
                _mm_storeu_si128(
                    pp.add(start + jstep).cast(),
                    _mm_blendv_epi8(pdst, _mm_or_si128(psrc, vbit), m16),
                );
            }
            end = start;
        }
        while end > 0 {
            end -= 1;
            // SAFETY: `end < jcap - jstep + 1`, so `end` and `end + jstep` are in bounds.
            unsafe {
                let src = *rp.add(end);
                if NONNEGATIVE || src.is_finite() {
                    let cand = (src + a * *dpb.add(end)) + tc1;
                    let dst_ptr = rp.add(end + jstep);
                    if cand < *dst_ptr {
                        *dst_ptr = cand;
                        *pp.add(end + jstep) = *pp.add(end) | bit;
                    }
                }
            }
        }
    }
}

/// 8-wide AVX2 `solve_slot_dp` doubling transition for one destination row, mirroring
/// `dp_double_row_avx512` with scalar tail for the final `< 8` elements.
///
/// # Safety
///
/// Requires `AVX2`; every source index the scalar loop reads is initialized and in `cost`,
/// `nrow_off + jhi2 < cost.len()`, and `2 * jhi2 + pp < dp0.len()`.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dp_double_row_avx2(
    cost: &mut [core::mem::MaybeUninit<f32>],
    w: usize,
    nrow_off: usize,
    jlo: usize,
    jhi2: usize,
    t0: usize,
    pp: usize,
    a0: f32,
    tcz: f32,
    dp0: &[f32],
) {
    use core::arch::x86_64::_mm256_add_epi32;
    use core::arch::x86_64::_mm256_add_ps;
    use core::arch::x86_64::_mm256_and_ps;
    use core::arch::x86_64::_mm256_and_si256;
    use core::arch::x86_64::_mm256_andnot_si256;
    use core::arch::x86_64::_mm256_blendv_ps;
    use core::arch::x86_64::_mm256_castsi256_ps;
    use core::arch::x86_64::_mm256_cmpeq_epi32;
    use core::arch::x86_64::_mm256_mask_i32gather_ps;
    use core::arch::x86_64::_mm256_mul_ps;
    use core::arch::x86_64::_mm256_mullo_epi32;
    use core::arch::x86_64::_mm256_set_epi32;
    use core::arch::x86_64::_mm256_set1_epi32;
    use core::arch::x86_64::_mm256_set1_ps;
    use core::arch::x86_64::_mm256_setzero_ps;
    use core::arch::x86_64::_mm256_setzero_si256;
    use core::arch::x86_64::_mm256_storeu_ps;
    use core::arch::x86_64::_mm256_sub_epi32;
    use core::arch::x86_64::_mm256_xor_si256;

    debug_assert!(nrow_off + jhi2 < cost.len() && 2 * jhi2 + pp < dp0.len());
    let base = cost.as_mut_ptr().cast::<f32>();
    let iota = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    let one = _mm256_set1_epi32(1);
    let all_ones = _mm256_set1_epi32(-1);
    let vpp = _mm256_set1_epi32(pp as i32);
    let vt0 = _mm256_set1_epi32(t0 as i32);
    let vw = _mm256_set1_epi32(w as i32);
    let vsub_take = _mm256_sub_epi32(one, vpp);
    let va0 = _mm256_set1_ps(a0);
    let vtc = _mm256_set1_ps(tcz);
    let vinf = _mm256_set1_ps(f32::INFINITY);
    let zeros = _mm256_setzero_si256();
    let mut j0 = jlo;

    while j0 + 8 <= jhi2 + 1 {
        let j = _mm256_add_epi32(_mm256_set1_epi32(j0 as i32), iota);
        let t1 = _mm256_add_epi32(vt0, j);
        let k1 = _mm256_add_epi32(_mm256_add_epi32(j, j), vpp);
        let same_parity = _mm256_cmpeq_epi32(_mm256_and_si256(t1, one), vpp);
        let take_i = _mm256_xor_si256(same_parity, all_ones);
        let take_f = _mm256_castsi256_ps(take_i);
        let src = _mm256_sub_epi32(j, _mm256_and_si256(take_i, vsub_take));
        let idx = _mm256_add_epi32(_mm256_mullo_epi32(t1, vw), src);
        let no_leaf = _mm256_and_si256(_mm256_cmpeq_epi32(k1, zeros), take_i);
        let g_mask = _mm256_castsi256_ps(_mm256_andnot_si256(no_leaf, all_ones));
        let take_leaf = _mm256_and_ps(take_f, g_mask);
        // SAFETY: `g_mask` masks out `no_leaf` lanes; remaining lanes read initialized `cost`
        // entries and `take_leaf` lanes read `dp0[k1]` with `k1 <= 2 * jhi2 + pp` (caller).
        unsafe {
            let g = _mm256_mask_i32gather_ps::<4>(vinf, base.cast(), idx, g_mask);
            let d = _mm256_mask_i32gather_ps::<4>(
                _mm256_setzero_ps(),
                dp0.as_ptr().cast(),
                k1,
                take_leaf,
            );
            let with_leaf = _mm256_add_ps(_mm256_add_ps(g, _mm256_mul_ps(va0, d)), vtc);
            let val = _mm256_blendv_ps(g, with_leaf, take_leaf);
            _mm256_storeu_ps(base.add(nrow_off + j0), val);
        }
        j0 += 8;
    }

    while j0 <= jhi2 {
        let t1 = t0 + j0;
        let k1 = 2 * j0 + pp;
        // SAFETY: `j0 <= jhi2`, so `nrow_off + j0 < cost.len()` and source indices are valid.
        unsafe {
            let val = if (t1 & 1) == pp {
                *base.add(t1 * w + j0)
            } else if k1 == 0 {
                f32::INFINITY
            } else {
                let src_j = j0 + pp - 1;
                (*base.add(t1 * w + src_j) + a0 * dp0[k1]) + tcz
            };
            *base.add(nrow_off + j0) = val;
        }
        j0 += 1;
    }
}

#[repr(align(32))]
struct RansEncCompRev8([[i32; 8]; 256]);

/// For each 8-bit `emit` mask, lists the set lane indices in descending order (`7..=0`) so
/// `_mm256_permutevar8x32_epi32` compresses emitted `u16` words in exact scalar/AVX-512 order.
static RANS_ENC_COMP_REV8: RansEncCompRev8 = {
    let mut tab = [[0i32; 8]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut out_i = 0usize;
        let mut lane = 8usize;
        while lane > 0 {
            lane -= 1;
            if ((m >> lane) & 1) != 0 {
                tab[m][out_i] = lane as i32;
                out_i += 1;
            }
        }
        m += 1;
    }
    RansEncCompRev8(tab)
};

/// Fast path for an 8-lane AVX2 static byte-rANS step where all 8 bytes are `0x00`
/// (zero gathers, pre-broadcast `sym = 0` constants, `cumfreq[0] == 0`).
#[inline]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn rans_step8_zero_avx2(
    st: &mut __m256i,
    x_max0_signed: __m256i,
    freq0: __m256i,
    mul32_0: __m256i,
    sh0: __m128i,
    out: *mut u16,
) -> usize {
    let sign_bit = _mm256_set1_epi32(i32::MIN);
    let all_ones = _mm256_set1_epi32(-1);
    let state = *st;
    // Unsigned `state >= x_max0` is `!(x_max0 > state)`.
    let gt = _mm256_cmpgt_epi32(x_max0_signed, _mm256_xor_si256(state, sign_bit));
    let emit_vec = _mm256_xor_si256(gt, all_ones);
    let emit = _mm256_movemask_ps(_mm256_castsi256_ps(emit_vec)) as usize;
    let mut s = state;
    let mut count = 0usize;
    if emit != 0 {
        count = _popcnt64(emit as i64) as usize;
        let mask_u16 = _mm_set1_epi32(0xFFFF);
        // SAFETY: `RANS_ENC_COMP_REV8` is 32-byte aligned and `emit < 256`; caller leaves >= 16 words.
        unsafe {
            let perm = _mm256_load_si256(RANS_ENC_COMP_REV8.0[emit].as_ptr().cast());
            let comp = _mm256_permutevar8x32_epi32(state, perm);
            let lo4 = _mm_and_si128(_mm256_castsi256_si128(comp), mask_u16);
            let hi4 = _mm_and_si128(_mm256_extracti128_si256::<1>(comp), mask_u16);
            _mm_storeu_si128(out.cast(), _mm_packus_epi32(lo4, hi4));
        }
        s = _mm256_blendv_epi8(state, _mm256_srli_epi32::<16>(state), emit_vec);
    }
    let s_lo = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(s));
    let s_hi = _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(s));
    let q_lo64 = _mm256_srl_epi64(_mm256_mul_epu32(s_lo, mul32_0), sh0);
    let q_hi64 = _mm256_srl_epi64(_mm256_mul_epu32(s_hi, mul32_0), sh0);
    let q = _mm256_permute4x64_epi64::<0xD8>(_mm256_blend_epi32::<0xCC>(
        _mm256_shuffle_epi32::<0x08>(q_lo64),
        _mm256_shuffle_epi32::<0x80>(q_hi64),
    ));
    let rem = _mm256_sub_epi32(s, _mm256_mullo_epi32(q, freq0));
    *st = _mm256_add_epi32(_mm256_slli_epi32::<11>(q), rem);
    count
}

/// One 8-lane AVX2 step of the static byte-rANS encoder using two 4-lane `vpgatherqq` loads
/// from the 2 KiB packed `avx2_pack` table: renormalizes lanes with `st >= x_max` (emitting low
/// `u16` words from highest lane down to `out`), then codes `idx_lo` / `idx_hi`.
#[inline]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn rans_step8_avx2(
    st: &mut __m256i,
    idx_lo: __m128i,
    idx_hi: __m128i,
    t: &super::RansEncTables,
    out: *mut u16,
) -> usize {
    let sign_bit = _mm256_set1_epi32(i32::MIN);
    let all_ones = _mm256_set1_epi32(-1);
    let freq_mask = _mm256_set1_epi32(0xFFF);
    let cum_mask = _mm256_set1_epi32(0x7FF);
    // SAFETY: every lane of `idx_lo`/`idx_hi` is a byte in `0..256`.
    let (pack_lo, pack_hi) = unsafe {
        (
            _mm256_i32gather_epi64::<8>(t.avx2_pack.as_ptr().cast(), idx_lo),
            _mm256_i32gather_epi64::<8>(t.avx2_pack.as_ptr().cast(), idx_hi),
        )
    };
    let meta = _mm256_permute4x64_epi64::<0xD8>(_mm256_blend_epi32::<0xCC>(
        _mm256_shuffle_epi32::<0x0D>(pack_lo),
        _mm256_shuffle_epi32::<0xD0>(pack_hi),
    ));
    let freq = _mm256_and_si256(meta, freq_mask);
    let x_max = _mm256_slli_epi32::<20>(freq);
    let state = *st;
    // Unsigned `state >= x_max` is `!(x_max > state)`.
    let gt = _mm256_cmpgt_epi32(
        _mm256_xor_si256(x_max, sign_bit),
        _mm256_xor_si256(state, sign_bit),
    );
    let emit_vec = _mm256_xor_si256(gt, all_ones);
    let emit = _mm256_movemask_ps(_mm256_castsi256_ps(emit_vec)) as usize;
    let mut s = state;
    let mut count = 0usize;
    if emit != 0 {
        count = _popcnt64(emit as i64) as usize;
        let mask_u16 = _mm_set1_epi32(0xFFFF);
        // SAFETY: `RANS_ENC_COMP_REV8` is 32-byte aligned and `emit < 256`; caller leaves >= 16 words.
        unsafe {
            let perm = _mm256_load_si256(RANS_ENC_COMP_REV8.0[emit].as_ptr().cast());
            let comp = _mm256_permutevar8x32_epi32(state, perm);
            let lo4 = _mm_and_si128(_mm256_castsi256_si128(comp), mask_u16);
            let hi4 = _mm_and_si128(_mm256_extracti128_si256::<1>(comp), mask_u16);
            _mm_storeu_si128(out.cast(), _mm_packus_epi32(lo4, hi4));
        }
        s = _mm256_blendv_epi8(state, _mm256_srli_epi32::<16>(state), emit_vec);
    }
    let s_lo = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(s));
    let s_hi = _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(s));
    let q_lo64 = _mm256_srlv_epi64(
        _mm256_mul_epu32(s_lo, pack_lo),
        _mm256_srli_epi64::<55>(pack_lo),
    );
    let q_hi64 = _mm256_srlv_epi64(
        _mm256_mul_epu32(s_hi, pack_hi),
        _mm256_srli_epi64::<55>(pack_hi),
    );
    let q = _mm256_permute4x64_epi64::<0xD8>(_mm256_blend_epi32::<0xCC>(
        _mm256_shuffle_epi32::<0x08>(q_lo64),
        _mm256_shuffle_epi32::<0x80>(q_hi64),
    ));
    let cum = _mm256_and_si256(_mm256_srli_epi32::<12>(meta), cum_mask);
    let rem = _mm256_sub_epi32(s, _mm256_mullo_epi32(q, freq));
    *st = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32::<11>(q), cum), rem);
    count
}

/// 32-lane AVX2 static byte-rANS encoder, matching `encode_byte_rans_avx512` bit-for-bit.
///
/// # Safety
///
/// Requires `AVX2` + `POPCNT`; `out` must have room for `bm.len().div_ceil(32) * 32 + 16` words.
#[target_feature(enable = "avx2,popcnt")]
pub(super) unsafe fn encode_byte_rans_avx2(
    bm: &[u8],
    flip: u8,
    tail_mask: u8,
    t: &super::RansEncTables,
    states: &mut [u32; 32],
    out: *mut u16,
) -> usize {
    let nbytes = bm.len();
    if nbytes == 0 {
        return 0;
    }
    debug_assert_eq!(t.cumfreq[0], 0);
    let pack0 = t.avx2_pack[0];
    let x_max0_signed = _mm256_set1_epi32((t.x_max[0] as i32) ^ i32::MIN);
    let freq0 = _mm256_set1_epi32(t.freq[0] as i32);
    let mul32_0 = _mm256_set1_epi64x(i64::from(pack0 as u32));
    let sh0 = _mm_cvtsi32_si128((pack0 >> 55) as i32);

    // SAFETY: `states` holds 32 `u32` lanes.
    let mut lanes = unsafe {
        [
            _mm256_loadu_si256(states.as_ptr().cast()),
            _mm256_loadu_si256(states.as_ptr().add(8).cast()),
            _mm256_loadu_si256(states.as_ptr().add(16).cast()),
            _mm256_loadu_si256(states.as_ptr().add(24).cast()),
        ]
    };
    let mut written = 0usize;
    let n_stripes = nbytes.div_ceil(32);

    // Encode the final (possibly partial or tail-masked) stripe first.
    let last_base = (n_stripes - 1) * 32;
    let live = nbytes - last_base;
    let mut tail = [0u8; 32];
    for (dst, &b) in tail.iter_mut().zip(&bm[last_base..nbytes]) {
        *dst = b ^ flip;
    }
    tail[live - 1] &= tail_mask;
    for g in (0..4).rev() {
        // SAFETY: `tail[g * 8..g * 8 + 8]` is inside the 32-byte array.
        let w64 = unsafe { tail.as_ptr().add(g * 8).cast::<u64>().read_unaligned() };
        if w64 == 0 {
            // SAFETY: caller sized `out` for 32 words per stripe plus 16 overhang.
            written += unsafe {
                rans_step8_zero_avx2(
                    &mut lanes[g],
                    x_max0_signed,
                    freq0,
                    mul32_0,
                    sh0,
                    out.add(written),
                )
            };
        } else {
            let b8 = _mm_cvtsi64_si128(w64 as i64);
            let idx_lo = _mm_cvtepu8_epi32(b8);
            let idx_hi = _mm_cvtepu8_epi32(_mm_srli_epi64::<32>(b8));
            // SAFETY: caller sized `out` for 32 words per stripe plus 16 overhang.
            written +=
                unsafe { rans_step8_avx2(&mut lanes[g], idx_lo, idx_hi, t, out.add(written)) };
        }
    }

    // Encode all preceding full stripes directly from `bm` with zero stack staging.
    let flip64 = u64::from_ne_bytes([flip; 8]);
    let ptr = bm.as_ptr();
    for stripe in (0..n_stripes - 1).rev() {
        let base = stripe * 32;
        for g in (0..4).rev() {
            // SAFETY: `base + g * 8 + 8 <= (n_stripes - 1) * 32 < nbytes`.
            let w64 = unsafe { ptr.add(base + g * 8).cast::<u64>().read_unaligned() } ^ flip64;
            if w64 == 0 {
                // SAFETY: caller sized `out` for 32 words per stripe plus 16 overhang.
                written += unsafe {
                    rans_step8_zero_avx2(
                        &mut lanes[g],
                        x_max0_signed,
                        freq0,
                        mul32_0,
                        sh0,
                        out.add(written),
                    )
                };
            } else {
                let b8 = _mm_cvtsi64_si128(w64 as i64);
                let idx_lo = _mm_cvtepu8_epi32(b8);
                let idx_hi = _mm_cvtepu8_epi32(_mm_srli_epi64::<32>(b8));
                // SAFETY: caller sized `out` for 32 words per stripe plus 16 overhang.
                written +=
                    unsafe { rans_step8_avx2(&mut lanes[g], idx_lo, idx_hi, t, out.add(written)) };
            }
        }
    }

    // SAFETY: `states` holds 32 `u32` lanes.
    unsafe {
        _mm256_storeu_si256(states.as_mut_ptr().cast(), lanes[0]);
        _mm256_storeu_si256(states.as_mut_ptr().add(8).cast(), lanes[1]);
        _mm256_storeu_si256(states.as_mut_ptr().add(16).cast(), lanes[2]);
        _mm256_storeu_si256(states.as_mut_ptr().add(24).cast(), lanes[3]);
    }
    written
}

fn pdep_cpu_policy(vendor: [u32; 3], signature: u32) -> bool {
    const INTEL: [u32; 3] = [0x756e_6547, 0x4965_6e69, 0x6c65_746e];
    const AMD: [u32; 3] = [0x6874_7541, 0x6974_6e65, 0x444d_4163];
    if vendor == INTEL {
        return true;
    }
    let base = (signature >> 8) & 15;
    let family = base
        + if base == 15 {
            (signature >> 20) & 255
        } else {
            0
        };
    vendor == AMD && family >= 0x19
}

#[cfg(feature = "std")]
fn fast_pdep_cpu() -> bool {
    use core::arch::x86_64::__cpuid_count;

    #[allow(unused_unsafe, reason = "`__cpuid_count` is unsafe before Rust 1.94")]
    // SAFETY: Every x86_64 CPU provides these CPUID leaves.
    let (root, leaf1) = unsafe { (__cpuid_count(0, 0), __cpuid_count(1, 0)) };
    pdep_cpu_policy([root.ebx, root.edx, root.ecx], leaf1.eax)
}

#[cfg(test)]
#[test]
fn pdep_cpu_policy_keeps_older_amd_and_unknown_vendors_on_shuffles() {
    let intel = [0x756e_6547, 0x4965_6e69, 0x6c65_746e];
    let amd = [0x6874_7541, 0x6974_6e65, 0x444d_4163];
    assert!(pdep_cpu_policy(intel, 6 << 8));
    for family in [0x15u32, 0x17, 0x18, 0x19, 0x1a] {
        let signature = 0xf00 | ((family - 0xf) << 20);
        assert_eq!(pdep_cpu_policy(amd, signature), family >= 0x19);
    }
    assert!(!pdep_cpu_policy([0, 0, 0], 0x00a0_0f00));
}

#[path = "x86_leaf.rs"]
mod leaf;
pub(super) use leaf::partition_leaf_child_avx2;

#[path = "x86_encode_spine.rs"]
mod encode_spine;
pub(super) use encode_spine::encode_spine_bits_fast;

/// Moves an overlapping PH body toward the start of its allocation.
///
/// # Safety
/// CPU supports avx2; both pointers share provenance over an allocation, source covers
/// `len` initialized bytes, destination covers `len` writable bytes, and dst <= src.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn shift_ph_body_left(src: *const u8, dst: *mut u8, len: usize) {
    let mut i = 0;
    // SAFETY: Complete vector batches stay in bounds. All source bytes in first batch
    // are loaded before its overlapping stores; stores cannot reach the next batch.
    unsafe {
        while i + 128 <= len {
            let first = _mm256_loadu_si256(src.add(i).cast());
            let second = _mm256_loadu_si256(src.add(i + 32).cast());
            let third = _mm256_loadu_si256(src.add(i + 64).cast());
            let fourth = _mm256_loadu_si256(src.add(i + 96).cast());
            _mm256_storeu_si256(dst.add(i).cast(), first);
            _mm256_storeu_si256(dst.add(i + 32).cast(), second);
            _mm256_storeu_si256(dst.add(i + 64).cast(), third);
            _mm256_storeu_si256(dst.add(i + 96).cast(), fourth);
            i += 128;
        }
        while i + 32 <= len {
            let v = _mm256_loadu_si256(src.add(i).cast());
            _mm256_storeu_si256(dst.add(i).cast(), v);
            i += 32;
        }
        core::ptr::copy(src.add(i), dst.add(i), len - i);
    }
}

/// Doubling transition over rows with t/2+1 columns. Row t starts at
/// floor((t+1)/2)*floor((t+2)/2); arithmetic/rounding match the rectangular kernel.
///
/// # Safety
/// Target features are available. Every unmasked scalar-equivalent source is initialized;
/// `nrow_off+jhi2` is in cost and `2*jhi2+pp` is in dp0. Rows follow the triangular layout.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dp_double_row_triangular_avx2(
    cost: &mut [core::mem::MaybeUninit<f32>],
    nrow_off: usize,
    jlo: usize,
    jhi2: usize,
    t0: usize,
    pp: usize,
    a0: f32,
    tcz: f32,
    dp0: &[f32],
) {
    debug_assert!(nrow_off + jhi2 < cost.len() && 2 * jhi2 + pp < dp0.len());
    let base = cost.as_mut_ptr().cast::<f32>();
    // Splitting parity removes all per-lane gather masks and index vectors. The
    // highest chain runs first: only its top cell can read this destination row.
    for half in 0..2 {
        if jhi2 < jlo + half {
            continue;
        }
        let mut j = jhi2 - half;
        let t1 = t0 + j;
        let take = (t1 & 1) != pp;
        let patch_zero = take && pp == 0 && j & 1 == 0 && jlo == 0;
        let floor = if patch_zero { 2 } else { jlo };
        if patch_zero {
            // SAFETY: nrow_off is in the destination row. k=0 has no leaf predecessor.
            unsafe { *base.add(nrow_off) = f32::INFINITY };
        }
        if j < floor {
            continue;
        }
        let src_j = if take { j + pp - 1 } else { j };
        let mut src = t1.div_ceil(2) * (t1 / 2 + 1) + src_j;
        let mut stride = t1 + 2;
        if take {
            loop {
                // SAFETY: These are the scalar transition's initialized source and
                // in-bounds destination/dp0 entries. Sums preserve scalar rounding.
                unsafe {
                    *base.add(nrow_off + j) = (*base.add(src) + a0 * dp0[2 * j + pp]) + tcz;
                }
                if j < floor + 2 {
                    break;
                }
                j -= 2;
                src -= stride;
                stride -= 2;
            }
        } else {
            loop {
                // SAFETY: The same initialized-state invariant applies to this chain.
                unsafe { *base.add(nrow_off + j) = *base.add(src) };
                if j < floor + 2 {
                    break;
                }
                j -= 2;
                src -= stride;
                stride -= 2;
            }
        }
    }
}
