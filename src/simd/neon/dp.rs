// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! NEON dynamic programming sweep and doubling kernels.

use core::arch::aarch64::float32x4_t;
use core::arch::aarch64::uint16x4_t;
use core::arch::aarch64::vaddq_f32;
use core::arch::aarch64::vaddvq_u32;
use core::arch::aarch64::vandq_u32;
use core::arch::aarch64::vbsl_u16;
use core::arch::aarch64::vbslq_f32;
#[cfg(not(target_endian = "little"))]
use core::arch::aarch64::vbslq_u16;
use core::arch::aarch64::vcgtq_f32;
use core::arch::aarch64::vcltq_f32;
#[cfg(not(target_endian = "little"))]
use core::arch::aarch64::vcombine_u16;
use core::arch::aarch64::vdup_n_u16;
use core::arch::aarch64::vdupq_n_f32;
use core::arch::aarch64::vdupq_n_u16;
use core::arch::aarch64::vext_u16;
use core::arch::aarch64::vextq_f32;
use core::arch::aarch64::vfmaq_f32;
use core::arch::aarch64::vld1_u16;
use core::arch::aarch64::vld1q_f32;
#[cfg(not(target_endian = "little"))]
use core::arch::aarch64::vld1q_u16;
use core::arch::aarch64::vld1q_u32;
use core::arch::aarch64::vmovn_u32;
use core::arch::aarch64::vmulq_f32;
use core::arch::aarch64::vorr_u16;
#[cfg(not(target_endian = "little"))]
use core::arch::aarch64::vorrq_u16;
use core::arch::aarch64::vorrq_u32;
use core::arch::aarch64::vst1_u16;
use core::arch::aarch64::vst1q_f32;
#[cfg(not(target_endian = "little"))]
use core::arch::aarch64::vst1q_u16;

#[target_feature(enable = "neon")]
#[inline]
unsafe fn dp_take4(r: &mut float32x4_t, pk: &mut uint16x4_t, cand: float32x4_t, kq: uint16x4_t) {
    let m = vcltq_f32(cand, *r);
    *r = vbslq_f32(m, cand, *r);
    *pk = vbsl_u16(vmovn_u32(m), kq, *pk);
}

/// Register-resident NEON 0/1 row knapsack sweep for `solve_slot_dp` when `jcap < 36`
/// (`ng = 5..=9` groups of 4 lanes).
///
/// # Safety
/// The CPU must support NEON, `jcap < 36`, `row.len() >= 4 * ng`, `prow.len() >= 4 * ng`, and for
/// each `b <= bmax` in `border`, `dpt_parity` must contain `(b + 1) * dpt_stride` floats with
/// `dpt_stride >= 36`.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
pub(in crate::simd) unsafe fn dp_sweep_row_neon(
    row: &mut [f32],
    prow: &mut [core::mem::MaybeUninit<u16>],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    a_coeff: &[f32],
    tc1: f32,
    dpt_parity: &[f32],
    dpt_stride: usize,
) {
    let ng = ((jcap >> 2) + 1).max(5);
    debug_assert!(jcap < 36 && dpt_stride >= 36 && row.len() >= 4 * ng && prow.len() >= 4 * ng);
    let r_ptr = row.as_mut_ptr();
    let p_ptr = prow.as_mut_ptr().cast::<u16>();

    if jcap < 20 {
        let vinf = vdupq_n_f32(f32::INFINITY);
        let z16 = vdup_n_u16(0);
        let vtc = vdupq_n_f32(tc1);
        // SAFETY: Caller padded and initialized `row[..20]` (`+inf` past `jcap`).
        let (mut r0, mut r1, mut r2, mut r3, mut r4) = unsafe {
            (
                vld1q_f32(r_ptr),
                vld1q_f32(r_ptr.add(4)),
                vld1q_f32(r_ptr.add(8)),
                vld1q_f32(r_ptr.add(12)),
                vld1q_f32(r_ptr.add(16)),
            )
        };
        let (mut p0, mut p1, mut p2, mut p3, mut p4) = (z16, z16, z16, z16, z16);

        for &b in border {
            if b > bmax {
                continue;
            }
            let jstep = 1usize << (b - 1);
            if jcap < jstep {
                continue;
            }
            let a = a_coeff[b];
            let va = vdupq_n_f32(a);
            let vbit = vdup_n_u16(1u16 << b);
            let dpb = unsafe { dpt_parity.as_ptr().add(b * dpt_stride) };
            // SAFETY: `dpt_stride >= 36 >= 20`.
            let (c0, c1, c2, c3, c4) = unsafe {
                (
                    vaddq_f32(vfmaq_f32(r0, vld1q_f32(dpb), va), vtc),
                    vaddq_f32(vfmaq_f32(r1, vld1q_f32(dpb.add(4)), va), vtc),
                    vaddq_f32(vfmaq_f32(r2, vld1q_f32(dpb.add(8)), va), vtc),
                    vaddq_f32(vfmaq_f32(r3, vld1q_f32(dpb.add(12)), va), vtc),
                    vaddq_f32(vfmaq_f32(r4, vld1q_f32(dpb.add(16)), va), vtc),
                )
            };
            let (q0, q1, q2, q3, q4) = (
                vorr_u16(p0, vbit),
                vorr_u16(p1, vbit),
                vorr_u16(p2, vbit),
                vorr_u16(p3, vbit),
                vorr_u16(p4, vbit),
            );
            // SAFETY: `dp_take4` requires NEON, enabled on this function.
            macro_rules! ext_take5 {
                ($lane:literal) => {{
                    dp_take4(
                        &mut r4,
                        &mut p4,
                        vextq_f32::<$lane>(c3, c4),
                        vext_u16::<$lane>(q3, q4),
                    );
                    dp_take4(
                        &mut r3,
                        &mut p3,
                        vextq_f32::<$lane>(c2, c3),
                        vext_u16::<$lane>(q2, q3),
                    );
                    dp_take4(
                        &mut r2,
                        &mut p2,
                        vextq_f32::<$lane>(c1, c2),
                        vext_u16::<$lane>(q1, q2),
                    );
                    dp_take4(
                        &mut r1,
                        &mut p1,
                        vextq_f32::<$lane>(c0, c1),
                        vext_u16::<$lane>(q0, q1),
                    );
                    dp_take4(
                        &mut r0,
                        &mut p0,
                        vextq_f32::<$lane>(vinf, c0),
                        vext_u16::<$lane>(z16, q0),
                    );
                }};
            }
            unsafe {
                match jstep {
                    1 => ext_take5!(3),
                    2 => ext_take5!(2),
                    4 => {
                        dp_take4(&mut r4, &mut p4, c3, q3);
                        dp_take4(&mut r3, &mut p3, c2, q2);
                        dp_take4(&mut r2, &mut p2, c1, q1);
                        dp_take4(&mut r1, &mut p1, c0, q0);
                    }
                    8 => {
                        dp_take4(&mut r4, &mut p4, c2, q2);
                        dp_take4(&mut r3, &mut p3, c1, q1);
                        dp_take4(&mut r2, &mut p2, c0, q0);
                    }
                    _ => {
                        dp_take4(&mut r4, &mut p4, c0, q0);
                    }
                }
            }
        }
        // SAFETY: `row` and `prow` hold at least 20 elements.
        unsafe {
            vst1q_f32(r_ptr, r0);
            vst1q_f32(r_ptr.add(4), r1);
            vst1q_f32(r_ptr.add(8), r2);
            vst1q_f32(r_ptr.add(12), r3);
            vst1q_f32(r_ptr.add(16), r4);
            vst1_u16(p_ptr, p0);
            vst1_u16(p_ptr.add(4), p1);
            vst1_u16(p_ptr.add(8), p2);
            vst1_u16(p_ptr.add(12), p3);
            vst1_u16(p_ptr.add(16), p4);
        }
        return;
    }

    // SAFETY: `row.len() >= 4 * ng`, `prow.len() >= 4 * ng`, `dpt_stride >= 36 >= 4 * ng`.
    unsafe {
        match ng {
            6 => dp_sweep_reg_neon::<6>(
                r_ptr, p_ptr, jcap, border, bmax, a_coeff, tc1, dpt_parity, dpt_stride,
            ),
            7 => dp_sweep_reg_neon::<7>(
                r_ptr, p_ptr, jcap, border, bmax, a_coeff, tc1, dpt_parity, dpt_stride,
            ),
            8 => dp_sweep_reg_neon::<8>(
                r_ptr, p_ptr, jcap, border, bmax, a_coeff, tc1, dpt_parity, dpt_stride,
            ),
            _ => dp_sweep_reg_neon::<9>(
                r_ptr, p_ptr, jcap, border, bmax, a_coeff, tc1, dpt_parity, dpt_stride,
            ),
        }
    }
}

/// Register-resident NEON DP row sweep for compile-time `NG` (`6..=9`, `4*NG` lanes).
/// Computes candidates on the fly in descending group order so `r[NG]` and `pk[NG]` stay in
/// NEON registers with zero stack spills.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn dp_sweep_reg_neon<const NG: usize>(
    r_ptr: *mut f32,
    p_ptr: *mut u16,
    jcap: usize,
    border: &[usize],
    bmax: usize,
    a_coeff: &[f32],
    tc1: f32,
    dpt_parity: &[f32],
    dpt_stride: usize,
) {
    let vinf = vdupq_n_f32(f32::INFINITY);
    let z16 = vdup_n_u16(0);
    let vtc = vdupq_n_f32(tc1);

    let mut r = [vinf; NG];
    let mut pk = [z16; NG];
    for g in 0..NG {
        // SAFETY: caller guarantees `r_ptr` holds `4 * NG` floats.
        r[g] = unsafe { vld1q_f32(r_ptr.add(4 * g)) };
    }

    for &b in border {
        if b > bmax {
            continue;
        }
        let jstep = 1usize << (b - 1);
        if jcap < jstep {
            continue;
        }
        let a = a_coeff[b];
        let va = vdupq_n_f32(a);
        let vbit = vdup_n_u16(1u16 << b);
        // SAFETY: `dpt_parity` holds `(bmax + 1) * dpt_stride` floats and `dpt_stride >= 4 * NG`.
        let dpb = unsafe { dpt_parity.as_ptr().add(b * dpt_stride) };

        macro_rules! ext_sweep {
            ($lane:literal) => {{
                let mut chi = vaddq_f32(
                    vfmaq_f32(r[NG - 1], vld1q_f32(dpb.add(4 * (NG - 1))), va),
                    vtc,
                );
                let mut khi = vorr_u16(pk[NG - 1], vbit);
                for g in (1..NG).rev() {
                    let clo = vaddq_f32(
                        vfmaq_f32(r[g - 1], vld1q_f32(dpb.add(4 * (g - 1))), va),
                        vtc,
                    );
                    let klo = vorr_u16(pk[g - 1], vbit);
                    dp_take4(
                        &mut r[g],
                        &mut pk[g],
                        vextq_f32::<$lane>(clo, chi),
                        vext_u16::<$lane>(klo, khi),
                    );
                    chi = clo;
                    khi = klo;
                }
                dp_take4(
                    &mut r[0],
                    &mut pk[0],
                    vextq_f32::<$lane>(vinf, chi),
                    vext_u16::<$lane>(z16, khi),
                );
            }};
        }
        macro_rules! shift_sweep {
            ($step:literal) => {{
                for g in ($step..NG).rev() {
                    let c = vaddq_f32(
                        vfmaq_f32(r[g - $step], vld1q_f32(dpb.add(4 * (g - $step))), va),
                        vtc,
                    );
                    let kq = vorr_u16(pk[g - $step], vbit);
                    dp_take4(&mut r[g], &mut pk[g], c, kq);
                }
            }};
        }

        // SAFETY: `neon` is enabled and `4 * g < 4 * NG <= dpt_stride`.
        unsafe {
            match jstep {
                1 => ext_sweep!(3),
                2 => ext_sweep!(2),
                4 => shift_sweep!(1),
                8 => shift_sweep!(2),
                16 => shift_sweep!(4),
                _ => shift_sweep!(8),
            }
        }
    }

    for g in 0..NG {
        // SAFETY: caller guarantees `r_ptr` and `p_ptr` hold `4 * NG` elements.
        unsafe {
            vst1q_f32(r_ptr.add(4 * g), r[g]);
            vst1_u16(p_ptr.add(4 * g), pk[g]);
        }
    }
}

/// General 8-wide unrolled NEON backward 0/1 sweep for `solve_slot_dp` rows of any `jcap` (used
/// when `jcap >= 36`, where the register-resident `dp_sweep_row_neon` fast path does not apply).
///
/// Uses non-FMA `vaddq_f32(src, vmulq_f32(va, dp))` so floating-point rounding matches scalar
/// and AVX-512 bit-for-bit.
///
/// # Safety
///
/// The CPU must support NEON, `row.len() > jcap`, `prow.len() > jcap`, and for each `b <= bmax`
/// in `border`, `dpt_parity` must contain `(b + 1) * dpt_stride` floats with `dpt_stride > jcap`.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
pub(in crate::simd) unsafe fn dp_sweep_row_neon_general(
    row: &mut [f32],
    prow: &mut [core::mem::MaybeUninit<u16>],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    a_coeff: &[f32],
    tc1: f32,
    dpt_parity: &[f32],
    dpt_stride: usize,
) {
    debug_assert!(row.len() > jcap && prow.len() > jcap);
    prow[..=jcap].fill(core::mem::MaybeUninit::new(0));
    let rp = row.as_mut_ptr();
    let pp = prow.as_mut_ptr().cast::<u16>();
    let vtc = vdupq_n_f32(tc1);
    let vneg_inf = vdupq_n_f32(f32::NEG_INFINITY);

    for &b in border {
        if b > bmax {
            continue;
        }
        let jstep = 1usize << (b - 1);
        if jcap < jstep {
            continue;
        }
        debug_assert!(dpt_parity.len() > b * dpt_stride + jcap);
        let a = a_coeff[b];
        let va = vdupq_n_f32(a);
        let bit = 1u16 << b;
        let vbit = vdup_n_u16(bit);
        let vbit_q = vdupq_n_u16(bit);
        // SAFETY: `b * dpt_stride + j` stays in `dpt_parity` for every `j <= jcap` (caller).
        let dpb = unsafe { dpt_parity.as_ptr().add(b * dpt_stride) };
        let mut end = jcap - jstep + 1;
        while end >= 8 {
            let start = end - 8;
            // SAFETY: `start + 8 <= jcap - jstep + 1`, so `start..start+8` and
            // `start+jstep..start+jstep+8` stay inside `row`, `prow`, and `dpt_parity`.
            // Both `lo` and `hi` sources and destinations are loaded before either store,
            // preserving exact 0/1 knapsack semantics for all `jstep >= 1`.
            // Keep the mask arithmetic in NEON as well as the stores. LLVM otherwise
            // expands the narrowed mask into extra compares and boolean conversions.
            // Separate FMUL/FADD instructions retain the scalar oracle's rounding; loading
            // both halves before either store preserves overlapping 0/1 DP updates.
            #[cfg(target_endian = "little")]
            unsafe {
                core::arch::asm!(
                    "ldp q0, q1, [{src}]",
                    "ldp q2, q3, [{dp}]",
                    "ldp q4, q5, [{dst}]",
                    "ldr q6, [{psrc}]",
                    "ldr q7, [{pdst}]",
                    "fmul v2.4s, v2.4s, {a:v}.4s",
                    "fmul v3.4s, v3.4s, {a:v}.4s",
                    "fcmgt v16.4s, v0.4s, {neg:v}.4s",
                    "fcmgt v17.4s, v1.4s, {neg:v}.4s",
                    "fadd v2.4s, v0.4s, v2.4s",
                    "fadd v3.4s, v1.4s, v3.4s",
                    "orr v6.16b, v6.16b, {bit:v}.16b",
                    "fadd v2.4s, v2.4s, {tc:v}.4s",
                    "fadd v3.4s, v3.4s, {tc:v}.4s",
                    "fcmgt v18.4s, v4.4s, v2.4s",
                    "fcmgt v19.4s, v5.4s, v3.4s",
                    "and v16.16b, v16.16b, v18.16b",
                    "and v17.16b, v17.16b, v19.16b",
                    "bif v2.16b, v4.16b, v16.16b",
                    "bif v3.16b, v5.16b, v17.16b",
                    "uzp1 v16.8h, v16.8h, v17.8h",
                    "bsl v16.16b, v6.16b, v7.16b",
                    "stp q2, q3, [{dst}]",
                    "str q16, [{pdst}]",
                    src = in(reg) rp.add(start),
                    dp = in(reg) dpb.add(start),
                    dst = in(reg) rp.add(start + jstep),
                    psrc = in(reg) pp.add(start),
                    pdst = in(reg) pp.add(start + jstep),
                    a = in(vreg) va, tc = in(vreg) vtc,
                    neg = in(vreg) vneg_inf, bit = in(vreg) vbit_q,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                    out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    options(nostack, preserves_flags),
                );
            }
            #[cfg(target_endian = "big")]
            unsafe {
                let s_lo = vld1q_f32(rp.add(start));
                let s_hi = vld1q_f32(rp.add(start + 4));
                let dp_lo = vld1q_f32(dpb.add(start));
                let dp_hi = vld1q_f32(dpb.add(start + 4));
                let dst_lo = vld1q_f32(rp.add(start + jstep));
                let dst_hi = vld1q_f32(rp.add(start + 4 + jstep));
                let psrc = vld1q_u16(pp.add(start));
                let pdst = vld1q_u16(pp.add(start + jstep));
                let c_lo = vaddq_f32(vaddq_f32(s_lo, vmulq_f32(va, dp_lo)), vtc);
                let c_hi = vaddq_f32(vaddq_f32(s_hi, vmulq_f32(va, dp_hi)), vtc);
                let m_lo = vandq_u32(vcltq_f32(c_lo, dst_lo), vcgtq_f32(s_lo, vneg_inf));
                let m_hi = vandq_u32(vcltq_f32(c_hi, dst_hi), vcgtq_f32(s_hi, vneg_inf));
                let r_lo = vbslq_f32(m_lo, c_lo, dst_lo);
                let r_hi = vbslq_f32(m_hi, c_hi, dst_hi);
                let m16 = vcombine_u16(vmovn_u32(m_lo), vmovn_u32(m_hi));
                let provenance = vbslq_u16(m16, vorrq_u16(psrc, vbit_q), pdst);
                vst1q_f32(rp.add(start + jstep), r_lo);
                vst1q_f32(rp.add(start + 4 + jstep), r_hi);
                vst1q_u16(pp.add(start + jstep), provenance);
            }
            end = start;
        }
        if end >= 4 {
            let start = end - 4;
            // SAFETY: `start + 4 <= jcap - jstep + 1`, so `start..start+4` and
            // `start+jstep..start+jstep+4` stay inside `row`, `prow`, and `dpt_parity`.
            unsafe {
                let src = vld1q_f32(rp.add(start));
                let dp = vld1q_f32(dpb.add(start));
                let dst = vld1q_f32(rp.add(start + jstep));
                let psrc = vld1_u16(pp.add(start));
                let pdst = vld1_u16(pp.add(start + jstep));
                let cand = vaddq_f32(vaddq_f32(src, vmulq_f32(va, dp)), vtc);
                let take = vandq_u32(vcltq_f32(cand, dst), vcgtq_f32(src, vneg_inf));
                let result = vbslq_f32(take, cand, dst);
                let m16 = vmovn_u32(take);
                let provenance = vbsl_u16(m16, vorr_u16(psrc, vbit), pdst);
                #[cfg(target_endian = "little")]
                core::arch::asm!(
                    "str {result:q}, [{row}]",
                    "str {provenance:d}, [{prow}]",
                    result = in(vreg) result,
                    provenance = in(vreg) provenance,
                    row = in(reg) rp.add(start + jstep),
                    prow = in(reg) pp.add(start + jstep),
                    options(nostack, preserves_flags),
                );
                #[cfg(target_endian = "big")]
                {
                    vst1q_f32(rp.add(start + jstep), result);
                    vst1_u16(pp.add(start + jstep), provenance);
                }
            }
            end = start;
        }
        // At most three candidates remain after the eight- and four-wide updates.
        for j in (0..3).rev() {
            if j >= end {
                continue;
            }
            // SAFETY: `j < jcap - jstep + 1`, so `j` and `j + jstep` are in bounds.
            unsafe {
                let src = *rp.add(j);
                if src.is_finite() {
                    let cand = (src + a * *dpb.add(j)) + tc1;
                    let dst_ptr = rp.add(j + jstep);
                    if cand < *dst_ptr {
                        *dst_ptr = cand;
                        *pp.add(j + jstep) = *pp.add(j) | bit;
                    }
                }
            }
        }
    }
}

/// 4-unrolled `aarch64` `solve_slot_dp` doubling transition for one destination row.
///
/// # Safety
///
/// Requires NEON; every source index the scalar loop reads is initialized and in `cost`,
/// `pp <= 1`, `jhi2 < w`, `nrow_off + jhi2 < cost.len()`, `(t0 + jhi2) * w + jhi2 < cost.len()`,
/// and `2 * jhi2 + pp < dp0.len()`.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
pub(in crate::simd) unsafe fn dp_double_row_neon(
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
    debug_assert!(
        pp <= 1
            && jhi2 < w
            && nrow_off + jhi2 < cost.len()
            && (t0 + jhi2) * w + jhi2 < cost.len()
            && 2 * jhi2 + pp < dp0.len()
    );
    let base = cost.as_mut_ptr().cast::<f32>();
    let dp = dp0.as_ptr();
    let sub = 1 - pp;
    let base_odd = (t0 ^ pp) & 1;
    let j_start = usize::from(jlo == 0 && pp == 0 && base_odd == 1);
    let j_begin = jlo.max(j_start);
    let mut end = jhi2 + 1;
    let step = w + 1;

    if end >= j_begin + 4 {
        let odd0 = ((base_odd ^ (end - 4)) & 1) != 0;
        if odd0 {
            while end >= j_begin + 4 {
                let start = end - 4;
                // SAFETY: `j_begin <= start` and `start + 3 <= jhi2`, so all source and
                // destination indices are in bounds; when `odd0` and `sub == 1`, `start >= 1`.
                unsafe {
                    let s0 = base.add((t0 + start) * w + start);
                    let g0 = *s0.sub(sub);
                    let g1 = *s0.add(step);
                    let g2 = *s0.add(2 * step - sub);
                    let g3 = *s0.add(3 * step);
                    let d0 = *dp.add(2 * start + pp);
                    let d2 = *dp.add(2 * start + pp + 4);
                    let dst = base.add(nrow_off + start);
                    *dst = (g0 + a0 * d0) + tcz;
                    *dst.add(1) = g1;
                    *dst.add(2) = (g2 + a0 * d2) + tcz;
                    *dst.add(3) = g3;
                }
                end = start;
            }
        } else {
            while end >= j_begin + 4 {
                let start = end - 4;
                // SAFETY: `j_begin <= start` and `start + 3 <= jhi2`, so all source and
                // destination indices are in bounds; `step >= 2 >= sub`.
                unsafe {
                    let s0 = base.add((t0 + start) * w + start);
                    let g0 = *s0;
                    let g1 = *s0.add(step - sub);
                    let g2 = *s0.add(2 * step);
                    let g3 = *s0.add(3 * step - sub);
                    let d1 = *dp.add(2 * start + pp + 2);
                    let d3 = *dp.add(2 * start + pp + 6);
                    let dst = base.add(nrow_off + start);
                    *dst = g0;
                    *dst.add(1) = (g1 + a0 * d1) + tcz;
                    *dst.add(2) = g2;
                    *dst.add(3) = (g3 + a0 * d3) + tcz;
                }
                end = start;
            }
        }
    }

    while end > j_begin {
        end -= 1;
        let odd = ((base_odd ^ end) & 1) != 0;
        let src_j = if odd { end - sub } else { end };
        // SAFETY: `j_begin <= end <= jhi2`, so all indices are in bounds.
        unsafe {
            let g = *base.add((t0 + end) * w + src_j);
            *base.add(nrow_off + end) = if odd {
                (g + a0 * *dp.add(2 * end + pp)) + tcz
            } else {
                g
            };
        }
    }
    if j_start == 1 {
        cost[nrow_off] = core::mem::MaybeUninit::new(f32::INFINITY);
    }
}

/// Bit-packed NEON slot-DP sweep: stores one decision bit per `(b, j)` instead of writing a full
/// `u16` traceback word at every improvement. Processes 8 floats (`2 × float32x4_t`) per step so
/// each descending 8-lane decision mask packs into a single byte matching `dp_trace_packed`.
///
/// # Safety
///
/// Requires `aarch64` NEON, nonnegative model inputs, `row` initialized for at least `jcap + 1`
/// floats, `model.dpt[parity]` holding at least `(model.bmax + 1) * model.stride` floats with
/// `model.stride > jcap`, and `marks` writable for `8 * (jcap + 1).div_ceil(8)` bytes.
#[target_feature(enable = "neon")]
pub(in crate::simd) unsafe fn sweep_packed_neon(
    model: &crate::simd::PackedDpSweep<'_>,
    parity: usize,
    row: *mut f32,
    marks: *mut u8,
    jcap: usize,
) {
    const BITS_LO: [u32; 4] = [1, 2, 4, 8];
    const BITS_HI: [u32; 4] = [16, 32, 64, 128];
    let crate::simd::PackedDpSweep {
        border,
        bmax,
        a_row,
        tc1,
        dpt,
        stride,
    } = *model;
    let dpt = dpt[parity];
    let width = (jcap + 1).div_ceil(8);
    let pad = width * 8 - (jcap + 1);
    // SAFETY: Caller verified `marks` holds `8 * width` writable bytes.
    unsafe { core::ptr::write_bytes(marks, 0, 8 * width) };
    let vtc = vdupq_n_f32(tc1);
    // SAFETY: Each constant table holds 4 `u32` lanes.
    let (bits_lo, bits_hi) = unsafe { (vld1q_u32(BITS_LO.as_ptr()), vld1q_u32(BITS_HI.as_ptr())) };

    // SAFETY: Each pass reads initialized source columns and writes higher destination columns
    // `<= jcap`. Every decision byte belongs exclusively to this `b` plane.
    unsafe {
        for &b in border {
            if b > bmax {
                continue;
            }
            let step = 1usize << (b - 1);
            if step > jcap {
                continue;
            }
            let coef = a_row[b];
            let va = vdupq_n_f32(coef);
            let dp = dpt.as_ptr().add(b * stride);
            let bits = marks.add((b - 1) * width);
            let mut end = jcap - step + 1;
            while end >= 8 {
                let start = end - 8;
                let src0 = vld1q_f32(row.add(start));
                let src1 = vld1q_f32(row.add(start + 4));
                let freq0 = vld1q_f32(dp.add(start));
                let freq1 = vld1q_f32(dp.add(start + 4));
                let dst0 = vld1q_f32(row.add(start + step));
                let dst1 = vld1q_f32(row.add(start + step + 4));
                let cand0 = vaddq_f32(vaddq_f32(src0, vmulq_f32(va, freq0)), vtc);
                let cand1 = vaddq_f32(vaddq_f32(src1, vmulq_f32(va, freq1)), vtc);
                let take0 = vcltq_f32(cand0, dst0);
                let take1 = vcltq_f32(cand1, dst1);
                vst1q_f32(row.add(start + step), vbslq_f32(take0, cand0, dst0));
                vst1q_f32(row.add(start + step + 4), vbslq_f32(take1, cand1, dst1));
                let m0 = vandq_u32(take0, bits_lo);
                let m1 = vandq_u32(take1, bits_hi);
                debug_assert_eq!((pad + start + step) & 7, 0);
                *bits.add((pad + start + step) / 8) = vaddvq_u32(vorrq_u32(m0, m1)) as u8;
                end = start;
            }
            if end != 0 {
                let at = (pad + step) / 8;
                let mut tail = 0u8;
                while end > 0 {
                    end -= 1;
                    let cand = (*row.add(end) + coef * *dp.add(end)) + tc1;
                    if cand < *row.add(end + step) {
                        *row.add(end + step) = cand;
                        tail |= 1 << ((pad + end + step) & 7);
                    }
                }
                *bits.add(at) = tail;
            }
        }
    }
}

/// Parity-split triangular slot-DP doubling transition for `aarch64` NEON.
///
/// # Safety
///
/// Every source cell read by the scalar transition for `j in jlo..=jhi2` must be initialized in
/// `cost`, `nrow_off + jhi2 < cost.len()`, and `2 * jhi2 + pp < dp0.len()`.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
pub(in crate::simd) unsafe fn dp_double_row_triangular_neon(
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
    for half in 0..2 {
        if jhi2 < jlo + half {
            continue;
        }
        let mut j = jhi2 - half;
        let t1 = t0 + j;
        let take = (t1 & 1) != pp;
        let patch_zero = take && pp == 0 && (j & 1) == 0 && jlo == 0;
        let floor = if patch_zero { 2 } else { jlo };
        if patch_zero {
            // SAFETY: `nrow_off` is in the destination row; `k = 0` has no leaf predecessor.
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
                // SAFETY: Initialized source and in-bounds destination/`dp0` entries.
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
                // SAFETY: Initialized source and in-bounds destination entries.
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
