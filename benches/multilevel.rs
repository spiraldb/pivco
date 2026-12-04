// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Isolated synthetic benchmark comparing unfused (1-level-at-a-time) vs fused (2-level)
//! decompression kernels on the top tree shapes observed in real data:
//!
//! 1. `I(L(a), I(L(b), L(c)))` — 3-leaf skewed spine (`hits.CounterID.u8`, 48 subtrees in corpus)
//! 2. `I(L(a), I(L(b), Vec))` — 2-level leaf spine + child (`hits.AdvEngineID.u8`, `hits.OS.u8`,
//!    `silesia.nci`)
//! 3. `I(Flat(4), Vec)` — Flat(4) + child root (`ref.cat-wiki.html`, `ref.json_api.json`,
//!    `ref.log_apache.log`, `ref.chinese_text.txt` in `pha-auto`)

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::unwrap_used,
    clippy::wildcard_imports,
    dead_code
)]

use divan::Bencher;
use pivco::ByteOptions;
use pivco::EncodedBytes;
use rand::Rng as _;
use rand::SeedableRng as _;
use rand::rngs::StdRng;

const BLOCK_N: usize = 32_768;

fn main() {
    divan::main();
}

// ---------------------------------------------------------------------------
// Bitstream helpers
// ---------------------------------------------------------------------------

#[inline]
fn pack_bits(bits: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; bits.len().div_ceil(8) + 16];
    for (i, &b) in bits.iter().enumerate() {
        if b != 0 {
            out[i >> 3] |= 1u8 << (i & 7);
        }
    }
    out
}

#[inline]
fn pack_nibbles(codes: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; codes.len().div_ceil(2) + 64];
    for (i, &c) in codes.iter().enumerate() {
        if (i & 1) == 0 {
            out[i >> 1] |= c & 0x0F;
        } else {
            out[i >> 1] |= (c & 0x0F) << 4;
        }
    }
    out
}

#[inline]
fn read_unaligned_u64(ptr: *const u8, byte_off: usize) -> u64 {
    // SAFETY: caller ensures `ptr` has at least `byte_off + 8` readable bytes.
    unsafe { ptr.add(byte_off).cast::<u64>().read_unaligned() }.to_le()
}

/// Reads up to 64 bits starting at bit offset `bit_pos` from `bm` (requires >= 16 bytes of slack).
#[inline]
fn read_bits_u64(bm: *const u8, bit_pos: usize) -> u64 {
    let byte_off = bit_pos >> 3;
    let shift = (bit_pos & 7) as u32;
    let lo = read_unaligned_u64(bm, byte_off);
    if shift == 0 {
        lo
    } else {
        // SAFETY: caller provides >= 16 bytes of slack at end of `bm`.
        let hi = u64::from(unsafe { *bm.add(byte_off + 8) });
        (lo >> shift) | (hi << (64 - shift))
    }
}

// ---------------------------------------------------------------------------
// Scalar reference / fallback kernels
// ---------------------------------------------------------------------------

fn fused_3leaf_scalar(bm0: &[u8], bm1: &[u8], n: usize, a: u8, b: u8, c: u8, out: &mut [u8]) {
    let mut j = 0usize;
    for (i, dst) in out[..n].iter_mut().enumerate() {
        if ((bm0[i >> 3] >> (i & 7)) & 1) == 0 {
            *dst = a;
        } else {
            let bit1 = (bm1[j >> 3] >> (j & 7)) & 1;
            j += 1;
            *dst = if bit1 == 0 { b } else { c };
        }
    }
}

fn fused_leaf_leaf_vec_scalar(
    bm0: &[u8],
    bm1: &[u8],
    n: usize,
    a: u8,
    b: u8,
    vec: &[u8],
    out: &mut [u8],
) {
    let mut j = 0usize;
    let mut vc = 0usize;
    for (i, dst) in out[..n].iter_mut().enumerate() {
        if ((bm0[i >> 3] >> (i & 7)) & 1) == 0 {
            *dst = a;
        } else {
            let bit1 = (bm1[j >> 3] >> (j & 7)) & 1;
            j += 1;
            if bit1 == 0 {
                *dst = b;
            } else {
                *dst = vec[vc];
                vc += 1;
            }
        }
    }
}

fn fused_flat4_vec_scalar(
    bm: &[u8],
    n: usize,
    packed: &[u8],
    c2s: &[u8; 16],
    vec: &[u8],
    out: &mut [u8],
) {
    let mut fc = 0usize;
    let mut vc = 0usize;
    for (i, dst) in out[..n].iter_mut().enumerate() {
        if ((bm[i >> 3] >> (i & 7)) & 1) == 0 {
            let byte = packed[fc >> 1];
            let code = if (fc & 1) == 0 {
                byte & 0x0F
            } else {
                byte >> 4
            };
            fc += 1;
            *dst = c2s[usize::from(code)];
        } else {
            *dst = vec[vc];
            vc += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// x86_64 AVX-512 (VBMI + VBMI2 + BMI2) fused 2-level kernels
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod x86_fused {
    use core::arch::x86_64::*;

    use super::read_bits_u64;
    use super::read_unaligned_u64;

    /// Fused `I(L(a), I(L(b), L(c)))` in 1 pass, 64 bytes/iter using `PDEP` + 2x `VPBLENDMB`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi2,popcnt")]
    pub unsafe fn fused_3leaf_avx512(
        bm0: &[u8],
        bm1: &[u8],
        n: usize,
        a: u8,
        b: u8,
        c: u8,
        out: &mut [u8],
    ) {
        let va = _mm512_set1_epi8(a as i8);
        let vb = _mm512_set1_epi8(b as i8);
        let vc = _mm512_set1_epi8(c as i8);
        let p0 = bm0.as_ptr();
        let p1 = bm1.as_ptr();
        let dst = out.as_mut_ptr();
        let mut bit1 = 0usize;
        let mut idx = 0usize;
        while idx + 64 <= n {
            let m0 = read_unaligned_u64(p0, idx >> 3);
            let k1 = m0.count_ones() as usize;
            let b1 = read_bits_u64(p1, bit1);
            let m1 = _pdep_u64(b1, m0);
            bit1 += k1;
            let v_ab = _mm512_mask_blend_epi8(m0, va, vb);
            let v_abc = _mm512_mask_blend_epi8(m1, v_ab, vc);
            // SAFETY: `idx + 64 <= n <= out.len()`.
            unsafe { _mm512_storeu_si512(dst.add(idx).cast(), v_abc) };
            idx += 64;
        }
        if idx < n {
            super::fused_3leaf_scalar(
                &bm0[idx >> 3..],
                &bm1[bit1 >> 3..],
                n - idx,
                a,
                b,
                c,
                &mut out[idx..],
            );
        }
    }

    /// Fused `I(L(a), I(L(b), Vec))` in 1 pass, 64 bytes/iter using `PDEP` + `VPBLENDMB` + `VPEXPANDB`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi2,popcnt")]
    pub unsafe fn fused_leaf_leaf_vec_avx512(
        bm0: &[u8],
        bm1: &[u8],
        n: usize,
        a: u8,
        b: u8,
        vec: &[u8],
        out: &mut [u8],
    ) {
        let va = _mm512_set1_epi8(a as i8);
        let vb = _mm512_set1_epi8(b as i8);
        let p0 = bm0.as_ptr();
        let p1 = bm1.as_ptr();
        let vp = vec.as_ptr();
        let dst = out.as_mut_ptr();
        let mut bit1 = 0usize;
        let mut vc = 0usize;
        let mut idx = 0usize;
        while idx + 64 <= n {
            let m0 = read_unaligned_u64(p0, idx >> 3);
            let k1 = m0.count_ones() as usize;
            let b1 = read_bits_u64(p1, bit1);
            let m1 = _pdep_u64(b1, m0);
            bit1 += k1;
            let v_ab = _mm512_mask_blend_epi8(m0, va, vb);
            // SAFETY: `vec` has >= 64 bytes of slack; `idx + 64 <= n`.
            let v = unsafe { _mm512_loadu_si512(vp.add(vc).cast()) };
            let out_v = _mm512_mask_expand_epi8(v_ab, m1, v);
            // SAFETY: `idx + 64 <= n <= out.len()`.
            unsafe { _mm512_storeu_si512(dst.add(idx).cast(), out_v) };
            vc += m1.count_ones() as usize;
            idx += 64;
        }
    }

    /// Fused `I(Flat(4), Vec)` in 1 pass, 64 bytes/iter: unpacks `popcnt(!m0)` nibbles in registers,
    /// LUTs via `VPSHUFB`, and expands both `Flat(4)` and `Vec` directly into `out`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2,popcnt")]
    pub unsafe fn fused_flat4_vec_avx512(
        bm: &[u8],
        n: usize,
        packed: &[u8],
        c2s: &[u8; 16],
        vec: &[u8],
        out: &mut [u8],
    ) {
        // SAFETY: `c2s` is 16 bytes.
        let lut128 = unsafe { _mm_loadu_si128(c2s.as_ptr().cast()) };
        let lut = _mm512_broadcast_i32x4(lut128);
        let mask0f = _mm512_set1_epi8(0x0F);
        const DUP_IDX: [u8; 64] = [
            0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
            13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 21, 21, 22, 22, 23, 23, 24,
            24, 25, 25, 26, 26, 27, 27, 28, 28, 29, 29, 30, 30, 31, 31,
        ];
        const DUP_IDX_ODD: [u8; 64] = [
            0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
            13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 21, 21, 22, 22, 23, 23, 24,
            24, 25, 25, 26, 26, 27, 27, 28, 28, 29, 29, 30, 30, 31, 31, 32,
        ];
        // SAFETY: `DUP_IDX` and `DUP_IDX_ODD` are 64-byte arrays.
        let dup_idx = unsafe { _mm512_loadu_si512(DUP_IDX.as_ptr().cast()) };
        // SAFETY: `DUP_IDX_ODD` is a 64-byte array.
        let dup_idx_odd = unsafe { _mm512_loadu_si512(DUP_IDX_ODD.as_ptr().cast()) };
        let odd_mask: u64 = 0xAAAA_AAAA_AAAA_AAAA;
        let even_mask: u64 = 0x5555_5555_5555_5555;

        let bp = bm.as_ptr();
        let pp = packed.as_ptr();
        let vp = vec.as_ptr();
        let dst = out.as_mut_ptr();
        let mut fc = 0usize;
        let mut vc = 0usize;
        let mut idx = 0usize;

        while idx + 64 <= n {
            let m = read_unaligned_u64(bp, idx >> 3);
            let n_vec = m.count_ones() as usize;
            let n_flat = 64 - n_vec;

            // Load 64 bytes (only first 33 needed) and unpack 64 nibbles starting at nibble `fc`.
            // SAFETY: `packed` has >= 64 bytes of slack.
            let raw = unsafe { _mm512_loadu_si512(pp.add(fc >> 1).cast()) };
            let (dup, hi_mask) = if (fc & 1) == 0 {
                (_mm512_permutexvar_epi8(dup_idx, raw), odd_mask)
            } else {
                (_mm512_permutexvar_epi8(dup_idx_odd, raw), even_mask)
            };
            let shifted = _mm512_srli_epi16::<4>(dup);
            let nibbles = _mm512_and_si512(_mm512_mask_blend_epi8(hi_mask, dup, shifted), mask0f);
            let flat_syms = _mm512_shuffle_epi8(lut, nibbles);

            // SAFETY: `vec` has >= 64 bytes of slack.
            let vec_syms = unsafe { _mm512_loadu_si512(vp.add(vc).cast()) };
            let expanded_flat = _mm512_maskz_expand_epi8(!m, flat_syms);
            let merged = _mm512_mask_expand_epi8(expanded_flat, m, vec_syms);
            // SAFETY: `idx + 64 <= n <= out.len()`.
            unsafe { _mm512_storeu_si512(dst.add(idx).cast(), merged) };

            fc += n_flat;
            vc += n_vec;
            idx += 64;
        }
    }

    /// Unfused AVX-512 baseline: `merge_cst_cst` (pass 1) + `merge_cst_vec` (pass 2) via `tmp`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi2,popcnt")]
    pub unsafe fn unfused_3leaf_avx512(
        bm0: &[u8],
        bm1: &[u8],
        n: usize,
        n_right: usize,
        a: u8,
        b: u8,
        c: u8,
        tmp: &mut [u8],
        out: &mut [u8],
    ) {
        // Pass 1: merge_cst_cst(bm1, n_right, b, c) -> tmp
        let vb = _mm512_set1_epi8(b as i8);
        let vc = _mm512_set1_epi8(c as i8);
        let p1 = bm1.as_ptr();
        let tp = tmp.as_mut_ptr();
        let mut i = 0usize;
        while i < n_right {
            let m = read_unaligned_u64(p1, i >> 3);
            // SAFETY: `tmp` has >= 64 bytes slack.
            unsafe { _mm512_storeu_si512(tp.add(i).cast(), _mm512_mask_blend_epi8(m, vb, vc)) };
            i += 64;
        }
        // Pass 2: merge_cst_vec(bm0, n, a, tmp) -> out
        let va = _mm512_set1_epi8(a as i8);
        let p0 = bm0.as_ptr();
        let dst = out.as_mut_ptr();
        let mut rc = 0usize;
        let mut idx = 0usize;
        while idx + 64 <= n {
            let m = read_unaligned_u64(p0, idx >> 3);
            // SAFETY: `tmp` has >= 64 bytes slack.
            let v = unsafe { _mm512_loadu_si512(tp.add(rc).cast()) };
            // SAFETY: `idx + 64 <= n`.
            unsafe { _mm512_storeu_si512(dst.add(idx).cast(), _mm512_mask_expand_epi8(va, m, v)) };
            rc += m.count_ones() as usize;
            idx += 64;
        }
    }

    /// Unfused AVX-512 baseline: `merge_cst_vec` (pass 1) + `merge_cst_vec` (pass 2) via `tmp`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi2,popcnt")]
    pub unsafe fn unfused_leaf_leaf_vec_avx512(
        bm0: &[u8],
        bm1: &[u8],
        n: usize,
        n_right: usize,
        a: u8,
        b: u8,
        vec: &[u8],
        tmp: &mut [u8],
        out: &mut [u8],
    ) {
        let vb = _mm512_set1_epi8(b as i8);
        let p1 = bm1.as_ptr();
        let vp = vec.as_ptr();
        let tp = tmp.as_mut_ptr();
        let mut vc = 0usize;
        let mut i = 0usize;
        while i < n_right {
            let m = read_unaligned_u64(p1, i >> 3);
            // SAFETY: `vec` and `tmp` have >= 64 bytes slack.
            let v = unsafe { _mm512_loadu_si512(vp.add(vc).cast()) };
            // SAFETY: `tmp` has >= 64 bytes slack.
            unsafe { _mm512_storeu_si512(tp.add(i).cast(), _mm512_mask_expand_epi8(vb, m, v)) };
            vc += m.count_ones() as usize;
            i += 64;
        }
        let va = _mm512_set1_epi8(a as i8);
        let p0 = bm0.as_ptr();
        let dst = out.as_mut_ptr();
        let mut rc = 0usize;
        let mut idx = 0usize;
        while idx + 64 <= n {
            let m = read_unaligned_u64(p0, idx >> 3);
            // SAFETY: `tmp` has >= 64 bytes slack.
            let v = unsafe { _mm512_loadu_si512(tp.add(rc).cast()) };
            // SAFETY: `idx + 64 <= n`.
            unsafe { _mm512_storeu_si512(dst.add(idx).cast(), _mm512_mask_expand_epi8(va, m, v)) };
            rc += m.count_ones() as usize;
            idx += 64;
        }
    }

    /// Unfused AVX-512 baseline: `unpack_flat_d4` (pass 1) + `merge_vec_vec` (pass 2) via `tmp`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2,popcnt")]
    pub unsafe fn unfused_flat4_vec_avx512(
        bm: &[u8],
        n: usize,
        n_flat: usize,
        packed: &[u8],
        c2s: &[u8; 16],
        vec: &[u8],
        tmp: &mut [u8],
        out: &mut [u8],
    ) {
        // SAFETY: `c2s` is 16 bytes.
        let lut128 = unsafe { _mm_loadu_si128(c2s.as_ptr().cast()) };
        let lut = _mm512_broadcast_i32x4(lut128);
        let mask0f = _mm512_set1_epi8(0x0F);
        const DUP_IDX: [u8; 64] = [
            0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
            13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 21, 21, 22, 22, 23, 23, 24,
            24, 25, 25, 26, 26, 27, 27, 28, 28, 29, 29, 30, 30, 31, 31,
        ];
        // SAFETY: `DUP_IDX` is a 64-byte array.
        let dup_idx = unsafe { _mm512_loadu_si512(DUP_IDX.as_ptr().cast()) };
        let odd_mask: u64 = 0xAAAA_AAAA_AAAA_AAAA;

        let pp = packed.as_ptr();
        let tp = tmp.as_mut_ptr();
        let mut i = 0usize;
        while i < n_flat {
            // SAFETY: `packed` has >= 64 bytes slack.
            let raw = unsafe { _mm512_loadu_si512(pp.add(i >> 1).cast()) };
            let dup = _mm512_permutexvar_epi8(dup_idx, raw);
            let shifted = _mm512_srli_epi16::<4>(dup);
            let nibbles = _mm512_and_si512(_mm512_mask_blend_epi8(odd_mask, dup, shifted), mask0f);
            // SAFETY: `tmp` has >= 64 bytes slack.
            unsafe { _mm512_storeu_si512(tp.add(i).cast(), _mm512_shuffle_epi8(lut, nibbles)) };
            i += 64;
        }
        // Pass 2: merge_vec_vec(bm, tmp, vec) -> out
        let bp = bm.as_ptr();
        let vp = vec.as_ptr();
        let dst = out.as_mut_ptr();
        let mut fc = 0usize;
        let mut vc = 0usize;
        let mut idx = 0usize;
        while idx + 64 <= n {
            let m = read_unaligned_u64(bp, idx >> 3);
            let n_v = m.count_ones() as usize;
            let n_f = 64 - n_v;
            // SAFETY: `tmp` and `vec` have >= 64 bytes slack.
            let fl = unsafe { _mm512_loadu_si512(tp.add(fc).cast()) };
            let vr = unsafe { _mm512_loadu_si512(vp.add(vc).cast()) };
            let merged = _mm512_mask_expand_epi8(_mm512_maskz_expand_epi8(!m, fl), m, vr);
            // SAFETY: `idx + 64 <= n`.
            unsafe { _mm512_storeu_si512(dst.add(idx).cast(), merged) };
            fc += n_f;
            vc += n_v;
            idx += 64;
        }
    }
}

// ---------------------------------------------------------------------------
// Dispatch wrappers
// ---------------------------------------------------------------------------

fn run_fused_3leaf(bm0: &[u8], bm1: &[u8], n: usize, a: u8, b: u8, c: u8, out: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("bmi2") {
        // SAFETY: runtime CPUID verified AVX-512BW + BMI2; buffers have slack.
        unsafe { x86_fused::fused_3leaf_avx512(bm0, bm1, n, a, b, c, out) };
        return;
    }
    fused_3leaf_scalar(bm0, bm1, n, a, b, c, out);
}

fn run_unfused_3leaf(
    bm0: &[u8],
    bm1: &[u8],
    n: usize,
    n_right: usize,
    a: u8,
    b: u8,
    c: u8,
    tmp: &mut [u8],
    out: &mut [u8],
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512vbmi2") && is_x86_feature_detected!("bmi2") {
        // SAFETY: runtime CPUID verified AVX-512VBMI2 + BMI2; buffers have slack.
        unsafe { x86_fused::unfused_3leaf_avx512(bm0, bm1, n, n_right, a, b, c, tmp, out) };
        return;
    }
    for i in 0..n_right {
        tmp[i] = if ((bm1[i >> 3] >> (i & 7)) & 1) == 0 {
            b
        } else {
            c
        };
    }
    let mut rc = 0usize;
    for (i, dst) in out[..n].iter_mut().enumerate() {
        if ((bm0[i >> 3] >> (i & 7)) & 1) == 0 {
            *dst = a;
        } else {
            *dst = tmp[rc];
            rc += 1;
        }
    }
}

fn run_fused_llv(bm0: &[u8], bm1: &[u8], n: usize, a: u8, b: u8, vec: &[u8], out: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512vbmi2") && is_x86_feature_detected!("bmi2") {
        // SAFETY: runtime CPUID verified AVX-512VBMI2 + BMI2; buffers have slack.
        unsafe { x86_fused::fused_leaf_leaf_vec_avx512(bm0, bm1, n, a, b, vec, out) };
        return;
    }
    fused_leaf_leaf_vec_scalar(bm0, bm1, n, a, b, vec, out);
}

fn run_unfused_llv(
    bm0: &[u8],
    bm1: &[u8],
    n: usize,
    n_right: usize,
    a: u8,
    b: u8,
    vec: &[u8],
    tmp: &mut [u8],
    out: &mut [u8],
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512vbmi2") && is_x86_feature_detected!("bmi2") {
        // SAFETY: runtime CPUID verified AVX-512VBMI2 + BMI2; buffers have slack.
        unsafe {
            x86_fused::unfused_leaf_leaf_vec_avx512(bm0, bm1, n, n_right, a, b, vec, tmp, out)
        };
        return;
    }
    let mut vc = 0usize;
    for i in 0..n_right {
        if ((bm1[i >> 3] >> (i & 7)) & 1) == 0 {
            tmp[i] = b;
        } else {
            tmp[i] = vec[vc];
            vc += 1;
        }
    }
    let mut rc = 0usize;
    for (i, dst) in out[..n].iter_mut().enumerate() {
        if ((bm0[i >> 3] >> (i & 7)) & 1) == 0 {
            *dst = a;
        } else {
            *dst = tmp[rc];
            rc += 1;
        }
    }
}

fn run_fused_flat4_vec(
    bm: &[u8],
    n: usize,
    packed: &[u8],
    c2s: &[u8; 16],
    vec: &[u8],
    out: &mut [u8],
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512vbmi")
        && is_x86_feature_detected!("avx512vbmi2")
        && is_x86_feature_detected!("bmi2")
    {
        // SAFETY: runtime CPUID verified AVX-512VBMI+VBMI2+BMI2; buffers have slack.
        unsafe { x86_fused::fused_flat4_vec_avx512(bm, n, packed, c2s, vec, out) };
        return;
    }
    fused_flat4_vec_scalar(bm, n, packed, c2s, vec, out);
}

fn run_unfused_flat4_vec(
    bm: &[u8],
    n: usize,
    n_flat: usize,
    packed: &[u8],
    c2s: &[u8; 16],
    vec: &[u8],
    tmp: &mut [u8],
    out: &mut [u8],
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512vbmi")
        && is_x86_feature_detected!("avx512vbmi2")
        && is_x86_feature_detected!("bmi2")
    {
        // SAFETY: runtime CPUID verified AVX-512VBMI+VBMI2+BMI2; buffers have slack.
        unsafe { x86_fused::unfused_flat4_vec_avx512(bm, n, n_flat, packed, c2s, vec, tmp, out) };
        return;
    }
    for i in 0..n_flat {
        let byte = packed[i >> 1];
        let code = if (i & 1) == 0 { byte & 0x0F } else { byte >> 4 };
        tmp[i] = c2s[usize::from(code)];
    }
    let mut fc = 0usize;
    let mut vc = 0usize;
    for (i, dst) in out[..n].iter_mut().enumerate() {
        if ((bm[i >> 3] >> (i & 7)) & 1) == 0 {
            *dst = tmp[fc];
            fc += 1;
        } else {
            *dst = vec[vc];
            vc += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Divan benchmarks (isolated kernel comparison + end-to-end pivco decode)
// ---------------------------------------------------------------------------

#[divan::bench(args = [50u8, 20u8])]
fn multilevel_3leaf_unfused(bencher: Bencher<'_, '_>, p_right_pct: u8) {
    let mut rng = StdRng::seed_from_u64(0x1111 + u64::from(p_right_pct));
    let b0: Vec<u8> = (0..BLOCK_N)
        .map(|_| u8::from(rng.random_range(0..100u8) < p_right_pct))
        .collect();
    let n_right = b0.iter().filter(|&&x| x != 0).count();
    let b1: Vec<u8> = (0..n_right).map(|_| rng.random_range(0..2u8)).collect();
    let bm0 = pack_bits(&b0);
    let bm1 = pack_bits(&b1);
    let mut tmp = vec![0u8; BLOCK_N + 64];
    let mut out = vec![0u8; BLOCK_N + 64];

    // Verify correctness once before timing.
    let mut expected = vec![0u8; BLOCK_N];
    fused_3leaf_scalar(&bm0, &bm1, BLOCK_N, 10, 20, 30, &mut expected);
    run_unfused_3leaf(&bm0, &bm1, BLOCK_N, n_right, 10, 20, 30, &mut tmp, &mut out);
    assert_eq!(&out[..BLOCK_N], &expected[..]);

    bencher
        .counter(divan::counter::BytesCount::new(BLOCK_N))
        .bench_local(|| {
            run_unfused_3leaf(&bm0, &bm1, BLOCK_N, n_right, 10, 20, 30, &mut tmp, &mut out);
            divan::black_box(out[0])
        });
}

#[divan::bench(args = [50u8, 20u8])]
fn multilevel_3leaf_fused(bencher: Bencher<'_, '_>, p_right_pct: u8) {
    let mut rng = StdRng::seed_from_u64(0x1111 + u64::from(p_right_pct));
    let b0: Vec<u8> = (0..BLOCK_N)
        .map(|_| u8::from(rng.random_range(0..100u8) < p_right_pct))
        .collect();
    let n_right = b0.iter().filter(|&&x| x != 0).count();
    let b1: Vec<u8> = (0..n_right).map(|_| rng.random_range(0..2u8)).collect();
    let bm0 = pack_bits(&b0);
    let bm1 = pack_bits(&b1);
    let mut out = vec![0u8; BLOCK_N + 64];

    let mut expected = vec![0u8; BLOCK_N];
    fused_3leaf_scalar(&bm0, &bm1, BLOCK_N, 10, 20, 30, &mut expected);
    run_fused_3leaf(&bm0, &bm1, BLOCK_N, 10, 20, 30, &mut out);
    assert_eq!(&out[..BLOCK_N], &expected[..]);

    bencher
        .counter(divan::counter::BytesCount::new(BLOCK_N))
        .bench_local(|| {
            run_fused_3leaf(&bm0, &bm1, BLOCK_N, 10, 20, 30, &mut out);
            divan::black_box(out[0])
        });
}

#[divan::bench(args = [50u8, 20u8])]
fn multilevel_3leaf_e2e_pivco(bencher: Bencher<'_, '_>, p_right_pct: u8) {
    let mut rng = StdRng::seed_from_u64(0x1111 + u64::from(p_right_pct));
    let data: Vec<u8> = (0..BLOCK_N)
        .map(|_| {
            if rng.random_range(0..100u8) >= p_right_pct {
                10
            } else if rng.random_range(0..2u8) == 0 {
                20
            } else {
                30
            }
        })
        .collect();
    let enc = EncodedBytes::encode(&data, ByteOptions::ph()).unwrap();
    let mut out = vec![0u8; BLOCK_N];
    bencher
        .counter(divan::counter::BytesCount::new(BLOCK_N))
        .bench_local(|| {
            enc.decode_into(&mut out).unwrap();
            divan::black_box(out[0])
        });
}

#[divan::bench]
fn multilevel_leaf_leaf_vec_unfused(bencher: Bencher<'_, '_>) {
    let mut rng = StdRng::seed_from_u64(0x2222);
    let b0: Vec<u8> = (0..BLOCK_N).map(|_| rng.random_range(0..2u8)).collect();
    let n_right = b0.iter().filter(|&&x| x != 0).count();
    let b1: Vec<u8> = (0..n_right).map(|_| rng.random_range(0..2u8)).collect();
    let n_vec = b1.iter().filter(|&&x| x != 0).count();
    let bm0 = pack_bits(&b0);
    let bm1 = pack_bits(&b1);
    let mut vec_in: Vec<u8> = (0..n_vec).map(|_| rng.random::<u8>()).collect();
    vec_in.resize(n_vec + 64, 0);
    let mut tmp = vec![0u8; BLOCK_N + 64];
    let mut out = vec![0u8; BLOCK_N + 64];

    let mut expected = vec![0u8; BLOCK_N];
    fused_leaf_leaf_vec_scalar(&bm0, &bm1, BLOCK_N, 10, 20, &vec_in, &mut expected);
    run_unfused_llv(
        &bm0, &bm1, BLOCK_N, n_right, 10, 20, &vec_in, &mut tmp, &mut out,
    );
    assert_eq!(&out[..BLOCK_N], &expected[..]);

    bencher
        .counter(divan::counter::BytesCount::new(BLOCK_N))
        .bench_local(|| {
            run_unfused_llv(
                &bm0, &bm1, BLOCK_N, n_right, 10, 20, &vec_in, &mut tmp, &mut out,
            );
            divan::black_box(out[0])
        });
}

#[divan::bench]
fn multilevel_leaf_leaf_vec_fused(bencher: Bencher<'_, '_>) {
    let mut rng = StdRng::seed_from_u64(0x2222);
    let b0: Vec<u8> = (0..BLOCK_N).map(|_| rng.random_range(0..2u8)).collect();
    let n_right = b0.iter().filter(|&&x| x != 0).count();
    let b1: Vec<u8> = (0..n_right).map(|_| rng.random_range(0..2u8)).collect();
    let n_vec = b1.iter().filter(|&&x| x != 0).count();
    let bm0 = pack_bits(&b0);
    let bm1 = pack_bits(&b1);
    let mut vec_in: Vec<u8> = (0..n_vec).map(|_| rng.random::<u8>()).collect();
    vec_in.resize(n_vec + 64, 0);
    let mut out = vec![0u8; BLOCK_N + 64];

    let mut expected = vec![0u8; BLOCK_N];
    fused_leaf_leaf_vec_scalar(&bm0, &bm1, BLOCK_N, 10, 20, &vec_in, &mut expected);
    run_fused_llv(&bm0, &bm1, BLOCK_N, 10, 20, &vec_in, &mut out);
    assert_eq!(&out[..BLOCK_N], &expected[..]);

    bencher
        .counter(divan::counter::BytesCount::new(BLOCK_N))
        .bench_local(|| {
            run_fused_llv(&bm0, &bm1, BLOCK_N, 10, 20, &vec_in, &mut out);
            divan::black_box(out[0])
        });
}

#[divan::bench]
fn multilevel_flat4_vec_unfused(bencher: Bencher<'_, '_>) {
    let mut rng = StdRng::seed_from_u64(0x3333);
    let bm_bits: Vec<u8> = (0..BLOCK_N).map(|_| rng.random_range(0..2u8)).collect();
    let n_vec = bm_bits.iter().filter(|&&x| x != 0).count();
    let n_flat = BLOCK_N - n_vec;
    let bm = pack_bits(&bm_bits);
    let codes: Vec<u8> = (0..n_flat).map(|_| rng.random_range(0..16u8)).collect();
    let packed = pack_nibbles(&codes);
    let c2s: [u8; 16] = core::array::from_fn(|i| b'a' + (i as u8));
    let mut vec_in: Vec<u8> = (0..n_vec).map(|_| rng.random::<u8>()).collect();
    vec_in.resize(n_vec + 64, 0);
    let mut tmp = vec![0u8; BLOCK_N + 64];
    let mut out = vec![0u8; BLOCK_N + 64];

    let mut expected = vec![0u8; BLOCK_N];
    fused_flat4_vec_scalar(&bm, BLOCK_N, &packed, &c2s, &vec_in, &mut expected);
    run_unfused_flat4_vec(
        &bm, BLOCK_N, n_flat, &packed, &c2s, &vec_in, &mut tmp, &mut out,
    );
    assert_eq!(&out[..BLOCK_N], &expected[..]);

    bencher
        .counter(divan::counter::BytesCount::new(BLOCK_N))
        .bench_local(|| {
            run_unfused_flat4_vec(
                &bm, BLOCK_N, n_flat, &packed, &c2s, &vec_in, &mut tmp, &mut out,
            );
            divan::black_box(out[0])
        });
}

#[divan::bench]
fn multilevel_flat4_vec_fused(bencher: Bencher<'_, '_>) {
    let mut rng = StdRng::seed_from_u64(0x3333);
    let bm_bits: Vec<u8> = (0..BLOCK_N).map(|_| rng.random_range(0..2u8)).collect();
    let n_vec = bm_bits.iter().filter(|&&x| x != 0).count();
    let n_flat = BLOCK_N - n_vec;
    let bm = pack_bits(&bm_bits);
    let codes: Vec<u8> = (0..n_flat).map(|_| rng.random_range(0..16u8)).collect();
    let packed = pack_nibbles(&codes);
    let c2s: [u8; 16] = core::array::from_fn(|i| b'a' + (i as u8));
    let mut vec_in: Vec<u8> = (0..n_vec).map(|_| rng.random::<u8>()).collect();
    vec_in.resize(n_vec + 64, 0);
    let mut out = vec![0u8; BLOCK_N + 64];

    let mut expected = vec![0u8; BLOCK_N];
    fused_flat4_vec_scalar(&bm, BLOCK_N, &packed, &c2s, &vec_in, &mut expected);
    run_fused_flat4_vec(&bm, BLOCK_N, &packed, &c2s, &vec_in, &mut out);
    assert_eq!(&out[..BLOCK_N], &expected[..]);

    bencher
        .counter(divan::counter::BytesCount::new(BLOCK_N))
        .bench_local(|| {
            run_fused_flat4_vec(&bm, BLOCK_N, &packed, &c2s, &vec_in, &mut out);
            divan::black_box(out[0])
        });
}
