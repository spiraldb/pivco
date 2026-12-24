// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

use core::arch::x86_64::__m128i;
use core::arch::x86_64::__m256i;
use core::arch::x86_64::_mm_add_epi8;
use core::arch::x86_64::_mm_and_si128;
use core::arch::x86_64::_mm_blendv_epi8;
use core::arch::x86_64::_mm_cmpeq_epi8;
use core::arch::x86_64::_mm_cvtsi32_si128;
use core::arch::x86_64::_mm_load_si128;
use core::arch::x86_64::_mm_loadl_epi64;
use core::arch::x86_64::_mm_loadu_si128;
use core::arch::x86_64::_mm_or_si128;
use core::arch::x86_64::_mm_set1_epi8;
use core::arch::x86_64::_mm_shuffle_epi8;
use core::arch::x86_64::_mm_slli_si128;
use core::arch::x86_64::_mm_storel_epi64;
use core::arch::x86_64::_mm_storeu_si128;
use core::arch::x86_64::_mm_xor_si128;
use core::arch::x86_64::_mm256_add_epi8;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_blend_epi32;
use core::arch::x86_64::_mm256_blendv_epi8;
use core::arch::x86_64::_mm256_broadcastq_epi64;
use core::arch::x86_64::_mm256_castsi128_si256;
use core::arch::x86_64::_mm256_castsi256_si128;
use core::arch::x86_64::_mm256_cmpeq_epi8;
use core::arch::x86_64::_mm256_extracti128_si256;
use core::arch::x86_64::_mm256_inserti128_si256;
use core::arch::x86_64::_mm256_or_si256;
use core::arch::x86_64::_mm256_set1_epi8;
use core::arch::x86_64::_mm256_set1_epi32;
use core::arch::x86_64::_mm256_setr_epi8;
use core::arch::x86_64::_mm256_setzero_si256;
use core::arch::x86_64::_mm256_shuffle_epi8;
use core::arch::x86_64::_mm256_storeu_si256;
use core::arch::x86_64::_mm256_xor_si256;
use core::arch::x86_64::_popcnt64;

use super::super::AlignedU8Table8;
use super::super::merge_cst_side_tail_raw;
use super::super::merge_vec_vec_tail_raw;
use super::super::tables::AlignedU8Table16;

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
    let shuf1 =
        _mm256_broadcastq_epi64(unsafe { _mm_loadl_epi64(X86_MERGE_SHUF1.0[m1].as_ptr().cast()) });
    let shuf3 =
        _mm256_broadcastq_epi64(unsafe { _mm_loadl_epi64(X86_MERGE_SHUF1.0[m3].as_ptr().cast()) });
    // Keep `vpbroadcastq ymm` + `vpblendd(0xF0)` on p015 instead of letting LLVM fold them into
    // `vpbroadcastq xmm` + a cross-lane `vinserti128` on port 5 (llvm#203132). Miri has no inline
    // assembly, and this one emits no instructions.
    #[cfg(not(miri))]
    let (shuf1, shuf3) = {
        let (mut shuf1, mut shuf3) = (shuf1, shuf3);
        unsafe {
            core::arch::asm!(
                "/* {0} {1} */",
                inout(ymm_reg) shuf1,
                inout(ymm_reg) shuf3,
                options(pure, nomem, preserves_flags, nostack),
            );
        }
        (shuf1, shuf3)
    };
    let shuf_hi = _mm256_blend_epi32::<0xF0>(shuf1, shuf3);
    let shuf_hi_masked = _mm256_blend_epi32::<0xCC>(zeros, shuf_hi);
    _mm256_add_epi8(shuf02, shuf_hi_masked)
}

/// AVX2 PSHUFB-complement + OR merge, pipelined in up to eight 32-byte groups.
#[target_feature(enable = "avx2,popcnt")]
pub(in crate::simd) unsafe fn merge_vec_vec_avx2(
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
            let mask = bm_ptr
                .add(idx / 8 + 4 * $g)
                .cast::<u32>()
                .read_unaligned()
                .to_le();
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
pub(in crate::simd) unsafe fn merge_cst_side_sparse_avx2<const INVERT: bool>(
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
pub(in crate::simd) unsafe fn merge_cst_side_avx2<const INVERT: bool>(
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
    // Fewer than 16 vector bytes remain, but a sparse bitmap can still
    // describe thousands of outputs. Visit only the set bits in each word.
    while idx + 64 <= k {
        // SAFETY: idx is byte-aligned and the next 64 bitmap bits are in bounds.
        let raw = unsafe { bm_ptr.add(idx >> 3).cast::<u64>().read_unaligned() };
        let mut mask = if INVERT { !raw } else { raw };
        if mask == 0 {
            // SAFETY: This word has 64 outputs and consumes no vector input.
            unsafe { out_ptr.add(idx).write_bytes(cst_sym, 64) };
            idx += 64;
            continue;
        }
        let mut values = [cst_sym; 64];
        while mask != 0 {
            values[mask.trailing_zeros() as usize] = if vc < v_len {
                // SAFETY: vc is within the readable part of the vector.
                unsafe { *v_base.add(vc) }
            } else {
                0
            };
            vc += 1;
            mask &= mask - 1;
        }
        // SAFETY: 64 output positions remain. Read all their inputs before
        // storing the result because the vector can overlap the output.
        unsafe { out_ptr.add(idx).cast::<[u8; 64]>().write(values) };
        idx += 64;
    }
    unsafe { merge_cst_side_tail_raw::<INVERT>(bm, idx, k, cst_sym, v_base, vc, v_len, out_ptr) }
}

/// Table-free AVX2 32B/iter `merge_cst_cst` with 16B SSE tail (`x86.h:321-345`).
#[target_feature(enable = "avx2")]
pub(in crate::simd) unsafe fn merge_cst_cst_avx2(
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
        // SAFETY: k >= 1024 guarantees this first word and every prefix store fit.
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

/// Low-byte shuffle table for `x86_64` AVX2 PSHUFB-complement + OR merge (`x86.h:120`):
/// bytes `0..8` hold `r_idx` (for bit=1) or `255 - l_idx` (for bit=0, MSB=1 zeroes in `pshufb`);
/// bytes `8..16` replicate `popcnt(m_lo)`.
static X86_MERGE_SHUF0: AlignedU8Table16 = build_x86_merge_shuf0();

/// High-byte shuffle table for `x86_64` AVX2 PSHUFB-complement + OR merge (`x86.h:121`):
/// bytes `0..8` hold `r_idx` (for bit=1) or `247 - l_idx` (for bit=0); adding `popcnt(m_lo)` yields
/// `pop + r_idx` for bit=1 and `255 - ((8 - pop) + l_idx)` for bit=0 so `^ 0xFF` indexes `L16`.
static X86_MERGE_SHUF1: AlignedU8Table8 = build_x86_merge_shuf1();

const fn build_x86_merge_shuf0() -> AlignedU8Table16 {
    let mut tab = [[0u8; 16]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut rset = 0u8;
        let mut rclr = 0u8;
        let mut bit = 0usize;
        while bit < 8 {
            if ((mask >> bit) & 1) != 0 {
                tab[mask][bit] = rset;
                rset += 1;
            } else {
                tab[mask][bit] = 255u8 - rclr;
                rclr += 1;
            }
            bit += 1;
        }
        let mut hi = 8usize;
        while hi < 16 {
            tab[mask][hi] = rset;
            hi += 1;
        }
        mask += 1;
    }
    AlignedU8Table16(tab)
}

const fn build_x86_merge_shuf1() -> AlignedU8Table8 {
    let mut tab = [[0u8; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut rset = 0u8;
        let mut rclr = 0u8;
        let mut bit = 0usize;
        while bit < 8 {
            if ((mask >> bit) & 1) != 0 {
                tab[mask][bit] = rset;
                rset += 1;
            } else {
                tab[mask][bit] = 247u8 - rclr;
                rclr += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    AlignedU8Table8(tab)
}
