// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! `aarch64` NEON SIMD decode and encode kernels for `pivco`.

use core::arch::aarch64::float32x4_t;
use core::arch::aarch64::int64x2_t;
use core::arch::aarch64::uint8x8_t;
use core::arch::aarch64::uint8x16_t;
use core::arch::aarch64::uint8x16x2_t;
use core::arch::aarch64::uint8x16x4_t;
use core::arch::aarch64::uint16x4_t;
use core::arch::aarch64::uint32x2_t;
use core::arch::aarch64::uint32x4_t;
use core::arch::aarch64::vabdq_s8;
use core::arch::aarch64::vaddlvq_u16;
use core::arch::aarch64::vaddq_f32;
use core::arch::aarch64::vaddq_u8;
use core::arch::aarch64::vaddq_u16;
use core::arch::aarch64::vaddq_u32;
use core::arch::aarch64::vaddv_u8;
use core::arch::aarch64::vaddw_u8;
use core::arch::aarch64::vand_u8;
use core::arch::aarch64::vandq_u8;
use core::arch::aarch64::vandq_u16;
use core::arch::aarch64::vandq_u32;
use core::arch::aarch64::vbsl_u16;
use core::arch::aarch64::vbslq_f32;
use core::arch::aarch64::vbslq_u32;
use core::arch::aarch64::vceqq_u8;
use core::arch::aarch64::vcgeq_u8;
use core::arch::aarch64::vcgeq_u32;
use core::arch::aarch64::vcltq_f32;
use core::arch::aarch64::vcltq_u32;
use core::arch::aarch64::vcnt_u8;
use core::arch::aarch64::vcntq_u8;
use core::arch::aarch64::vcombine_u8;
use core::arch::aarch64::vcombine_u16;
use core::arch::aarch64::vcombine_u32;
use core::arch::aarch64::vdup_n_u8;
use core::arch::aarch64::vdup_n_u16;
use core::arch::aarch64::vdup_n_u32;
use core::arch::aarch64::vdupq_n_f32;
use core::arch::aarch64::vdupq_n_s64;
use core::arch::aarch64::vdupq_n_u8;
use core::arch::aarch64::vdupq_n_u16;
use core::arch::aarch64::vdupq_n_u32;
use core::arch::aarch64::vdupq_n_u64;
use core::arch::aarch64::veor_u8;
use core::arch::aarch64::veorq_u8;
use core::arch::aarch64::vext_u16;
use core::arch::aarch64::vextq_f32;
use core::arch::aarch64::vfmaq_f32;
use core::arch::aarch64::vget_high_u8;
use core::arch::aarch64::vget_high_u16;
use core::arch::aarch64::vget_high_u32;
use core::arch::aarch64::vget_lane_u64;
use core::arch::aarch64::vget_low_s8;
use core::arch::aarch64::vget_low_u8;
use core::arch::aarch64::vget_low_u16;
use core::arch::aarch64::vget_low_u32;
use core::arch::aarch64::vgetq_lane_u32;
use core::arch::aarch64::vgetq_lane_u64;
use core::arch::aarch64::vld1_u8;
use core::arch::aarch64::vld1q_f32;
use core::arch::aarch64::vld1q_s8;
use core::arch::aarch64::vld1q_s16;
use core::arch::aarch64::vld1q_s32;
use core::arch::aarch64::vld1q_u8;
use core::arch::aarch64::vld1q_u32;
use core::arch::aarch64::vmaxvq_u8;
use core::arch::aarch64::vminvq_u8;
use core::arch::aarch64::vmlaq_u32;
use core::arch::aarch64::vmlsq_u32;
use core::arch::aarch64::vmovl_u16;
use core::arch::aarch64::vmovn_u16;
use core::arch::aarch64::vmovn_u32;
use core::arch::aarch64::vmovn_u64;
use core::arch::aarch64::vmull_u32;
use core::arch::aarch64::vmvn_u8;
use core::arch::aarch64::vorr_u16;
use core::arch::aarch64::vorrq_u8;
use core::arch::aarch64::vorrq_u32;
use core::arch::aarch64::vpaddlq_u8;
use core::arch::aarch64::vpaddq_u8;
use core::arch::aarch64::vqtbl1q_u8;
use core::arch::aarch64::vqtbl2_u8;
use core::arch::aarch64::vqtbl2q_u8;
use core::arch::aarch64::vqtbl4_u8;
use core::arch::aarch64::vqtbl4q_u8;
use core::arch::aarch64::vqtbx4q_u8;
use core::arch::aarch64::vreinterpret_u64_u8;
use core::arch::aarch64::vreinterpretq_u8_s8;
use core::arch::aarch64::vreinterpretq_u8_u16;
use core::arch::aarch64::vreinterpretq_u8_u32;
use core::arch::aarch64::vreinterpretq_u8_u64;
use core::arch::aarch64::vreinterpretq_u16_u8;
use core::arch::aarch64::vreinterpretq_u16_u32;
use core::arch::aarch64::vreinterpretq_u32_u8;
use core::arch::aarch64::vreinterpretq_u32_u16;
use core::arch::aarch64::vreinterpretq_u64_u32;
use core::arch::aarch64::vsetq_lane_s64;
use core::arch::aarch64::vsetq_lane_u8;
use core::arch::aarch64::vsetq_lane_u16;
use core::arch::aarch64::vsetq_lane_u32;
use core::arch::aarch64::vsetq_lane_u64;
use core::arch::aarch64::vshl_u8;
use core::arch::aarch64::vshlq_n_u32;
use core::arch::aarch64::vshlq_u8;
use core::arch::aarch64::vshlq_u16;
use core::arch::aarch64::vshlq_u32;
use core::arch::aarch64::vshlq_u64;
use core::arch::aarch64::vshrq_n_u8;
use core::arch::aarch64::vshrq_n_u32;
use core::arch::aarch64::vshrq_n_u64;
use core::arch::aarch64::vst1_u8;
use core::arch::aarch64::vst1_u16;
use core::arch::aarch64::vst1q_f32;
use core::arch::aarch64::vst1q_u8;
use core::arch::aarch64::vst1q_u32;
use core::arch::aarch64::vst2q_u8;
use core::arch::aarch64::vst4q_u8;
use core::arch::aarch64::vsubq_u8;
use core::arch::aarch64::vtbl1_u8;
use core::arch::aarch64::vtstq_u8;
use core::arch::aarch64::vuzp1q_u8;
use core::arch::aarch64::vuzp1q_u16;
use core::arch::aarch64::vuzp2q_u8;
use core::arch::aarch64::vuzp2q_u16;
use core::arch::aarch64::vzip1q_u8;
use core::arch::aarch64::vzip2q_u8;

use super::COMPRESS_LEFT_TAB;
use super::COMPRESS_RIGHT_TAB;
use super::G_MERGE_SHUF0;
use super::G_MERGE_SHUF1;
use super::POPCNT8;
use super::merge_cst_side_tail_raw;
use super::merge_vec_vec_tail_raw;
use super::unpack_flat_tail_scalar;

#[repr(align(16))]
struct AlignedTab16([[u8; 16]; 256]);

#[repr(align(32))]
struct AlignedTab32([[u8; 32]; 256]);

static P16REV_TABA: AlignedTab16 = build_p16rev_taba();
static P16REV_TABB0: AlignedTab32 = build_p16rev_tabb0();
static P16_COMPACT_A: AlignedTab16 = build_p16_compact_a();
static P16_COMPACT_B0: AlignedTab32 = build_p16_compact_b0();

const fn build_p16rev_taba() -> AlignedTab16 {
    let mut tab = [[0u8; 16]; 256];
    let mut m0 = 0usize;
    while m0 < 256 {
        let mut lp = 0usize;
        let mut rp = 15usize;
        let mut k = 0usize;
        while k < 8 {
            if ((m0 >> k) & 1) != 0 {
                tab[m0][rp] = k as u8;
                rp = rp.wrapping_sub(1);
            } else {
                tab[m0][lp] = k as u8;
                lp += 1;
            }
            k += 1;
        }
        m0 += 1;
    }
    AlignedTab16(tab)
}

const fn build_p16rev_tabb0() -> AlignedTab32 {
    let mut tab = [[0u8; 32]; 256];
    let mut m1 = 0usize;
    while m1 < 256 {
        let mut lp = 8usize;
        let mut rp = 15usize;
        let mut k = 0usize;
        while k < 8 {
            if ((m1 >> k) & 1) != 0 {
                tab[m1][rp] = (8 + k) as u8;
                rp = rp.wrapping_sub(1);
            } else {
                tab[m1][lp] = (8 + k) as u8;
                lp += 1;
            }
            k += 1;
        }
        m1 += 1;
    }
    AlignedTab32(tab)
}

const fn build_p16_compact_a() -> AlignedTab16 {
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
    AlignedTab16(tab)
}

const fn build_p16_compact_b0() -> AlignedTab32 {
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
    AlignedTab32(tab)
}

/// 64B/iter NEON popcount (`pivco-huffman/src/prims/neon.h:53-89`).
///
/// Accumulates into 8 `u16` lanes (safe up to `8 * 65,535 = 524,280` bits, guarded by the caller)
/// and horizontally widens into `u32` via `vaddlvq_u16`.
#[target_feature(enable = "neon")]
pub(super) unsafe fn popcount_bits_neon(bm: &[u8], k: usize) -> usize {
    let full_bytes = k >> 3;
    let partial_bits = k & 7;
    let bm_ptr = bm.as_ptr();
    let mut acc_vec = vdupq_n_u16(0);
    let mut pos = 0usize;

    while pos + 64 <= full_bytes {
        let v0 = unsafe { vld1q_u8(bm_ptr.add(pos)) };
        let v1 = unsafe { vld1q_u8(bm_ptr.add(pos + 16)) };
        let v2 = unsafe { vld1q_u8(bm_ptr.add(pos + 32)) };
        let v3 = unsafe { vld1q_u8(bm_ptr.add(pos + 48)) };
        let s01 = vaddq_u8(vcntq_u8(v0), vcntq_u8(v1));
        let s23 = vaddq_u8(vcntq_u8(v2), vcntq_u8(v3));
        acc_vec = vaddq_u16(acc_vec, vpaddlq_u8(vaddq_u8(s01, s23)));
        pos += 64;
    }
    while pos + 16 <= full_bytes {
        let v0 = unsafe { vld1q_u8(bm_ptr.add(pos)) };
        acc_vec = vaddq_u16(acc_vec, vpaddlq_u8(vcntq_u8(v0)));
        pos += 16;
    }
    let mut sum = vaddlvq_u16(acc_vec) as usize;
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

#[target_feature(enable = "neon")]
#[inline]
unsafe fn merge_neon_16b(dest: *mut u8, l_ptr: *const u8, r_ptr: *const u8, mask16: usize) {
    let shuf0 = unsafe { vld1q_s8(G_MERGE_SHUF0.0[mask16 & 0xFF].as_ptr()) };
    let shuf1 = unsafe { vld1q_s8(G_MERGE_SHUF1.0[(mask16 >> 8) & 0xFF].as_ptr()) };
    let shuf = vreinterpretq_u8_s8(vabdq_s8(shuf0, shuf1));
    let src = uint8x16x2_t(unsafe { vld1q_u8(r_ptr) }, unsafe { vld1q_u8(l_ptr) });
    unsafe { vst1q_u8(dest, vqtbl2q_u8(src, shuf)) };
}

#[target_feature(enable = "neon")]
#[inline]
#[expect(clippy::too_many_arguments)]
unsafe fn merge_vec_vec_neon_64b(
    out_ptr: *mut u8,
    l_base: *const u8,
    r_base: *const u8,
    idx: usize,
    lc: usize,
    rc: usize,
    mask: u64,
    pfx: u64,
) {
    let p0 = ((pfx >> 8) & 0xFF) as usize;
    let p1 = ((pfx >> 24) & 0xFF) as usize;
    let p2 = ((pfx >> 40) & 0xFF) as usize;
    unsafe {
        merge_neon_16b(
            out_ptr.add(idx),
            l_base.add(lc),
            r_base.add(rc),
            mask as usize,
        );
        merge_neon_16b(
            out_ptr.add(idx + 16),
            l_base.add(lc + 16 - p0),
            r_base.add(rc + p0),
            (mask >> 16) as usize,
        );
        merge_neon_16b(
            out_ptr.add(idx + 32),
            l_base.add(lc + 32 - p1),
            r_base.add(rc + p1),
            (mask >> 32) as usize,
        );
        merge_neon_16b(
            out_ptr.add(idx + 48),
            l_base.add(lc + 48 - p2),
            r_base.add(rc + p2),
            (mask >> 48) as usize,
        );
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn merge_neon_8b_lo(dest: *mut u8, l_ptr: *const u8, r_ptr: *const u8, m8: usize) {
    let shuf0 = unsafe { vld1q_s8(G_MERGE_SHUF0.0[m8 & 0xFF].as_ptr()) };
    let shuf1 = unsafe { vld1q_s8(G_MERGE_SHUF1.0[0].as_ptr()) };
    let shuf = vreinterpretq_u8_s8(vabdq_s8(shuf0, shuf1));
    let zero8 = vdup_n_u8(0);
    let src = uint8x16x2_t(
        vcombine_u8(unsafe { vld1_u8(r_ptr) }, zero8),
        vcombine_u8(unsafe { vld1_u8(l_ptr) }, zero8),
    );
    unsafe { vst1_u8(dest, vget_low_u8(vqtbl2q_u8(src, shuf))) };
}

/// Loads 8 bitmap bytes directly into SIMD to compute `vcnt_u8` without a GPR->SIMD `fmov`, while
/// loading `mask` via GPR `ldr` so LLVM never inserts `fmov d, x` on the critical path.
#[target_feature(enable = "neon")]
#[inline]
unsafe fn load_mask_and_pfx<const INVERT: bool>(bm_ptr: *const u8) -> (u64, u64) {
    let raw_mask = unsafe { bm_ptr.cast::<u64>().read_unaligned() }.to_le();
    let mask = if INVERT { !raw_mask } else { raw_mask };
    let mut bv: uint8x8_t;
    // SAFETY: `bm_ptr` points to at least 8 readable bytes.
    unsafe {
        core::arch::asm!(
            "ldr {v:d}, [{p}]",
            p = in(reg) bm_ptr,
            v = out(vreg) bv,
            options(readonly, nostack, preserves_flags),
        );
    }
    let pop_v = vcnt_u8(if INVERT { vmvn_u8(bv) } else { bv });
    let pfx = vget_lane_u64::<0>(vreinterpret_u64_u8(pop_v)).wrapping_mul(0x0101_0101_0101_0101);
    (mask, pfx)
}

/// 1-iter software-pipelined 64B/iter NEON `SABD` two-table merge (`neon.h:156-225`).
/// Returns the total right elements consumed (`rc`).
#[target_feature(enable = "neon")]
pub(super) unsafe fn merge_vec_vec_neon(
    bm: &[u8],
    k: usize,
    l_base: *const u8,
    l_len: usize,
    r_base: *const u8,
    r_len: usize,
    out_ptr: *mut u8,
) -> usize {
    let mut lc = 0usize;
    let mut rc = 0usize;
    let mut idx = 0usize;
    let bm_ptr = bm.as_ptr();

    if idx + 64 <= k {
        let (mut mask, mut pfx) = unsafe { load_mask_and_pfx::<false>(bm_ptr) };

        if l_len >= k + 16 && r_len >= k + 16 {
            // Unchecked fast path: `lc <= idx <= k` and `rc <= idx <= k`, so `+ 16` stays inside
            // `l_len` and `r_len` for every 64-byte iteration without any loop-carried branch.
            while idx + 128 <= k {
                let next_bm = unsafe { bm_ptr.add((idx + 64) >> 3) };
                let (next_mask, next_pfx) = unsafe { load_mask_and_pfx::<false>(next_bm) };
                unsafe { merge_vec_vec_neon_64b(out_ptr, l_base, r_base, idx, lc, rc, mask, pfx) };
                let p3 = (pfx >> 56) as usize;
                rc += p3;
                lc += 64 - p3;
                idx += 64;
                mask = next_mask;
                pfx = next_pfx;
            }
            unsafe { merge_vec_vec_neon_64b(out_ptr, l_base, r_base, idx, lc, rc, mask, pfx) };
            let p3 = (pfx >> 56) as usize;
            rc += p3;
            lc += 64 - p3;
            idx += 64;
        } else {
            while idx + 128 <= k {
                let p3 = (pfx >> 56) as usize;
                if lc + (64 - p3) + 16 > l_len || rc + p3 + 16 > r_len {
                    break;
                }
                let next_bm = unsafe { bm_ptr.add((idx + 64) >> 3) };
                let (next_mask, next_pfx) = unsafe { load_mask_and_pfx::<false>(next_bm) };
                unsafe { merge_vec_vec_neon_64b(out_ptr, l_base, r_base, idx, lc, rc, mask, pfx) };
                rc += p3;
                lc += 64 - p3;
                idx += 64;
                mask = next_mask;
                pfx = next_pfx;
            }
            let p3 = (pfx >> 56) as usize;
            if idx + 64 <= k && lc + (64 - p3) + 16 <= l_len && rc + p3 + 16 <= r_len {
                unsafe { merge_vec_vec_neon_64b(out_ptr, l_base, r_base, idx, lc, rc, mask, pfx) };
                rc += p3;
                lc += 64 - p3;
                idx += 64;
            }
        }
    }

    while idx + 16 <= k && lc + 16 <= l_len && rc + 16 <= r_len {
        let m16 = unsafe { bm_ptr.add(idx >> 3).cast::<u16>().read_unaligned() }.to_le() as usize;
        unsafe { merge_neon_16b(out_ptr.add(idx), l_base.add(lc), r_base.add(rc), m16) };
        let pop = usize::from(POPCNT8[m16 & 0xFF]) + usize::from(POPCNT8[m16 >> 8]);
        rc += pop;
        lc += 16 - pop;
        idx += 16;
    }
    if idx + 8 <= k && lc + 8 <= l_len && rc + 8 <= r_len {
        let m8 = usize::from(bm[idx >> 3]);
        unsafe { merge_neon_8b_lo(out_ptr.add(idx), l_base.add(lc), r_base.add(rc), m8) };
        let pop = usize::from(POPCNT8[m8]);
        rc += pop;
        lc += 8 - pop;
        idx += 8;
    }
    unsafe { merge_vec_vec_tail_raw(bm, idx, k, l_base, lc, l_len, r_base, rc, r_len, out_ptr) }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn merge_cst_16b(dst: *mut u8, v_ptr: *const u8, cst_vec: uint8x16_t, mask16: usize) {
    let s0 = unsafe { vld1q_s8(G_MERGE_SHUF0.0[mask16 & 0xFF].as_ptr()) };
    let s1 = unsafe { vld1q_s8(G_MERGE_SHUF1.0[(mask16 >> 8) & 0xFF].as_ptr()) };
    let sh = vreinterpretq_u8_s8(vabdq_s8(s0, s1));
    let src = uint8x16x2_t(unsafe { vld1q_u8(v_ptr) }, cst_vec);
    unsafe { vst1q_u8(dst, vqtbl2q_u8(src, sh)) };
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn merge_cst_neon_64b(
    out_ptr: *mut u8,
    v_base: *const u8,
    cst_vec: uint8x16_t,
    idx: usize,
    vc: usize,
    mask: u64,
    pfx: u64,
) {
    let p0 = ((pfx >> 8) & 0xFF) as usize;
    let p1 = ((pfx >> 24) & 0xFF) as usize;
    let p2 = ((pfx >> 40) & 0xFF) as usize;
    unsafe {
        merge_cst_16b(out_ptr.add(idx), v_base.add(vc), cst_vec, mask as usize);
        merge_cst_16b(
            out_ptr.add(idx + 16),
            v_base.add(vc + p0),
            cst_vec,
            (mask >> 16) as usize,
        );
        merge_cst_16b(
            out_ptr.add(idx + 32),
            v_base.add(vc + p1),
            cst_vec,
            (mask >> 32) as usize,
        );
        merge_cst_16b(
            out_ptr.add(idx + 48),
            v_base.add(vc + p2),
            cst_vec,
            (mask >> 48) as usize,
        );
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn merge_cst_8b_lo(dst: *mut u8, v_ptr: *const u8, cst_vec: uint8x16_t, m8: usize) {
    let s0 = unsafe { vld1q_s8(G_MERGE_SHUF0.0[m8 & 0xFF].as_ptr()) };
    let s1 = unsafe { vld1q_s8(G_MERGE_SHUF1.0[0].as_ptr()) };
    let sh = vreinterpretq_u8_s8(vabdq_s8(s0, s1));
    let src = uint8x16x2_t(
        vcombine_u8(unsafe { vld1_u8(v_ptr) }, vdup_n_u8(0)),
        cst_vec,
    );
    unsafe { vst1_u8(dst, vget_low_u8(vqtbl2q_u8(src, sh))) };
}

/// 1-iter software-pipelined NEON constant-plus-vector merge. Returns `vc` (vector elements consumed).
#[target_feature(enable = "neon")]
pub(super) unsafe fn merge_cst_side_neon<const INVERT: bool>(
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    v_base: *const u8,
    v_len: usize,
    out_ptr: *mut u8,
) -> usize {
    let cst_vec = vdupq_n_u8(cst_sym);
    let mut vc = 0usize;
    let mut idx = 0usize;
    let bm_ptr = bm.as_ptr();

    if idx + 64 <= k {
        let (mut mask, mut pfx) = unsafe { load_mask_and_pfx::<INVERT>(bm_ptr) };

        if v_len >= k + 16 {
            while idx + 128 <= k {
                let next_bm = unsafe { bm_ptr.add((idx + 64) >> 3) };
                let (next_mask, next_pfx) = unsafe { load_mask_and_pfx::<INVERT>(next_bm) };
                unsafe { merge_cst_neon_64b(out_ptr, v_base, cst_vec, idx, vc, mask, pfx) };
                vc += (pfx >> 56) as usize;
                idx += 64;
                mask = next_mask;
                pfx = next_pfx;
            }
            unsafe { merge_cst_neon_64b(out_ptr, v_base, cst_vec, idx, vc, mask, pfx) };
            vc += (pfx >> 56) as usize;
            idx += 64;
        } else {
            while idx + 128 <= k {
                let p3 = (pfx >> 56) as usize;
                if vc + p3 + 16 > v_len {
                    break;
                }
                let next_bm = unsafe { bm_ptr.add((idx + 64) >> 3) };
                let (next_mask, next_pfx) = unsafe { load_mask_and_pfx::<INVERT>(next_bm) };
                unsafe { merge_cst_neon_64b(out_ptr, v_base, cst_vec, idx, vc, mask, pfx) };
                vc += p3;
                idx += 64;
                mask = next_mask;
                pfx = next_pfx;
            }
            let p3 = (pfx >> 56) as usize;
            if idx + 64 <= k && vc + p3 + 16 <= v_len {
                unsafe { merge_cst_neon_64b(out_ptr, v_base, cst_vec, idx, vc, mask, pfx) };
                vc += p3;
                idx += 64;
            }
        }
    }

    while idx + 16 <= k && vc + 16 <= v_len {
        let raw_m16 = unsafe { bm_ptr.add(idx >> 3).cast::<u16>().read_unaligned() }.to_le();
        let m16 = usize::from(if INVERT { !raw_m16 } else { raw_m16 });
        unsafe { merge_cst_16b(out_ptr.add(idx), v_base.add(vc), cst_vec, m16) };
        vc += usize::from(POPCNT8[m16 & 0xFF]) + usize::from(POPCNT8[m16 >> 8]);
        idx += 16;
    }
    if idx + 8 <= k && vc + 8 <= v_len {
        let raw_m8 = bm[idx >> 3];
        let m8 = usize::from(if INVERT { !raw_m8 } else { raw_m8 });
        unsafe { merge_cst_8b_lo(out_ptr.add(idx), v_base.add(vc), cst_vec, m8) };
        vc += usize::from(POPCNT8[m8]);
        idx += 8;
    }
    unsafe { merge_cst_side_tail_raw::<INVERT>(bm, idx, k, cst_sym, v_base, vc, v_len, out_ptr) }
}

/// Table-free D=1 `vqtbl1q` bit-spread `merge_cst_cst_neon` (`neon.h:297-334`).
#[target_feature(enable = "neon")]
pub(super) unsafe fn merge_cst_cst_neon(
    bm: &[u8],
    k: usize,
    left_sym: u8,
    right_sym: u8,
    out: &mut [u8],
) {
    static DUP_TAB: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    static SHIFT_TAB: [i8; 16] = [0, -1, -2, -3, -4, -5, -6, -7, 0, -1, -2, -3, -4, -5, -6, -7];

    let lr_word = u16::from(left_sym) | (u16::from(right_sym) << 8);
    let c2s_vec = vreinterpretq_u8_u16(vdupq_n_u16(lr_word));
    let dup_vec = unsafe { vld1q_u8(DUP_TAB.as_ptr()) };
    let shift_vec = unsafe { vld1q_s8(SHIFT_TAB.as_ptr()) };
    let one_vec = vdupq_n_u8(1);
    let bm_ptr = bm.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut pos = 0usize;

    // 64B/iter unrolled D=1 decode: 1 u64 load -> 4x 16B stores.
    while pos + 64 <= k {
        let w = unsafe { bm_ptr.add(pos >> 3).cast::<u64>().read_unaligned() }.to_le();
        let b0 = vreinterpretq_u8_u16(vsetq_lane_u16::<0>(w as u16, vdupq_n_u16(0)));
        let b1 = vreinterpretq_u8_u16(vsetq_lane_u16::<0>((w >> 16) as u16, vdupq_n_u16(0)));
        let b2 = vreinterpretq_u8_u16(vsetq_lane_u16::<0>((w >> 32) as u16, vdupq_n_u16(0)));
        let b3 = vreinterpretq_u8_u16(vsetq_lane_u16::<0>((w >> 48) as u16, vdupq_n_u16(0)));
        let i0 = vandq_u8(vshlq_u8(vqtbl1q_u8(b0, dup_vec), shift_vec), one_vec);
        let i1 = vandq_u8(vshlq_u8(vqtbl1q_u8(b1, dup_vec), shift_vec), one_vec);
        let i2 = vandq_u8(vshlq_u8(vqtbl1q_u8(b2, dup_vec), shift_vec), one_vec);
        let i3 = vandq_u8(vshlq_u8(vqtbl1q_u8(b3, dup_vec), shift_vec), one_vec);
        unsafe {
            vst1q_u8(out_ptr.add(pos), vqtbl1q_u8(c2s_vec, i0));
            vst1q_u8(out_ptr.add(pos + 16), vqtbl1q_u8(c2s_vec, i1));
            vst1q_u8(out_ptr.add(pos + 32), vqtbl1q_u8(c2s_vec, i2));
            vst1q_u8(out_ptr.add(pos + 48), vqtbl1q_u8(c2s_vec, i3));
        }
        pos += 64;
    }
    while pos + 16 <= k {
        let bm_word = unsafe { bm_ptr.add(pos >> 3).cast::<u16>().read_unaligned() }.to_le();
        let bm_lo = vreinterpretq_u8_u16(vsetq_lane_u16::<0>(bm_word, vdupq_n_u16(0)));
        let dup = vqtbl1q_u8(bm_lo, dup_vec);
        let idx = vandq_u8(vshlq_u8(dup, shift_vec), one_vec);
        unsafe { vst1q_u8(out_ptr.add(pos), vqtbl1q_u8(c2s_vec, idx)) };
        pos += 16;
    }
    if pos + 8 <= k {
        let bm_vec = vdup_n_u8(bm[pos >> 3]);
        let dup = vtbl1_u8(bm_vec, vget_low_u8(dup_vec));
        let idx = vand_u8(vshl_u8(dup, vget_low_s8(shift_vec)), vget_low_u8(one_vec));
        unsafe { vst1_u8(out_ptr.add(pos), vtbl1_u8(vget_low_u8(c2s_vec), idx)) };
        pos += 8;
    }
    while pos < k {
        let mb = (bm[pos >> 3] >> (pos & 7)) & 1;
        out[pos] = if mb != 0 { right_sym } else { left_sym };
        pos += 1;
    }
}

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
pub(super) unsafe fn unpack_flat_d2_neon(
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
pub(super) unsafe fn unpack_flat_d3_neon(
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
pub(super) unsafe fn unpack_flat_d4_neon(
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
pub(super) unsafe fn unpack_flat_d5_neon(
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
pub(super) unsafe fn unpack_flat_d6_neon(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    let c2s_vec = uint8x16x4_t(
        unsafe { vld1q_u8(c2s.as_ptr()) },
        unsafe { vld1q_u8(c2s.as_ptr().add(16)) },
        unsafe { vld1q_u8(c2s.as_ptr().add(32)) },
        unsafe { vld1q_u8(c2s.as_ptr().add(48)) },
    );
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
pub(super) unsafe fn unpack_flat_d7_neon(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 256],
    out: &mut [u8],
) {
    static GATHER_LO: [u8; 16] = [0, 1, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7];
    static GATHER_HI: [u8; 16] = [7, 8, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14];
    static SHIFT_D7: [i16; 8] = [0, -7, -6, -5, -4, -3, -2, -1];

    let lo = uint8x16x4_t(
        unsafe { vld1q_u8(c2s.as_ptr()) },
        unsafe { vld1q_u8(c2s.as_ptr().add(16)) },
        unsafe { vld1q_u8(c2s.as_ptr().add(32)) },
        unsafe { vld1q_u8(c2s.as_ptr().add(48)) },
    );
    let hi = uint8x16x4_t(
        unsafe { vld1q_u8(c2s.as_ptr().add(64)) },
        unsafe { vld1q_u8(c2s.as_ptr().add(80)) },
        unsafe { vld1q_u8(c2s.as_ptr().add(96)) },
        unsafe { vld1q_u8(c2s.as_ptr().add(112)) },
    );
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

const _: () = assert!(cfg!(target_endian = "little"));

static BIT_WEIGHTS_16: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

/// Packs 64 `0/1` bytes into one `u64` bitmask using 4x16B pairwise reduction.
#[target_feature(enable = "neon")]
pub(super) unsafe fn pack_64_bytes01_neon(chunk64: &[u8]) -> u64 {
    let ptr = chunk64.as_ptr();
    let vone = vdupq_n_u8(1);
    let vweights = unsafe { vld1q_u8(BIT_WEIGHTS_16.as_ptr()) };
    let v0 = unsafe { vld1q_u8(ptr) };
    let v1 = unsafe { vld1q_u8(ptr.add(16)) };
    let v2 = unsafe { vld1q_u8(ptr.add(32)) };
    let v3 = unsafe { vld1q_u8(ptr.add(48)) };
    let w0 = vandq_u8(vtstq_u8(v0, vone), vweights);
    let w1 = vandq_u8(vtstq_u8(v1, vone), vweights);
    let w2 = vandq_u8(vtstq_u8(v2, vone), vweights);
    let w3 = vandq_u8(vtstq_u8(v3, vone), vweights);
    let t0 = vpaddq_u8(w0, w1);
    let t1 = vpaddq_u8(w2, w3);
    let u0 = vpaddq_u8(t0, t1);
    let packed = vget_low_u8(vpaddq_u8(u0, u0));
    vget_lane_u64::<0>(vreinterpret_u64_u8(packed))
}

/// 256-entry byte LUT gather (`dst[i] = lut[src[i]]`) using 16 NEON registers (`4x vqtbl4q/vqtbx4q`),
/// unrolled 32B/iter to saturate Apple Silicon's 4 SIMD pipes, returning `true` if any output
/// lane equals `0xFF`.
#[target_feature(enable = "neon")]
pub(super) unsafe fn map_bytes_lut_neon(src: &[u8], lut: &[u8; 256], dst: &mut [u8]) -> bool {
    let len = src.len();
    let s_ptr = src.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let l_ptr = lut.as_ptr();

    let t0 = uint8x16x4_t(
        unsafe { vld1q_u8(l_ptr) },
        unsafe { vld1q_u8(l_ptr.add(16)) },
        unsafe { vld1q_u8(l_ptr.add(32)) },
        unsafe { vld1q_u8(l_ptr.add(48)) },
    );
    let t1 = uint8x16x4_t(
        unsafe { vld1q_u8(l_ptr.add(64)) },
        unsafe { vld1q_u8(l_ptr.add(80)) },
        unsafe { vld1q_u8(l_ptr.add(96)) },
        unsafe { vld1q_u8(l_ptr.add(112)) },
    );
    let t2 = uint8x16x4_t(
        unsafe { vld1q_u8(l_ptr.add(128)) },
        unsafe { vld1q_u8(l_ptr.add(144)) },
        unsafe { vld1q_u8(l_ptr.add(160)) },
        unsafe { vld1q_u8(l_ptr.add(176)) },
    );
    let t3 = uint8x16x4_t(
        unsafe { vld1q_u8(l_ptr.add(192)) },
        unsafe { vld1q_u8(l_ptr.add(208)) },
        unsafe { vld1q_u8(l_ptr.add(224)) },
        unsafe { vld1q_u8(l_ptr.add(240)) },
    );
    let s64 = vdupq_n_u8(64);
    let s128 = vdupq_n_u8(128);
    let s192 = vdupq_n_u8(192);
    let vff = vdupq_n_u8(0xFF);
    let mut miss_acc = vdupq_n_u8(0);

    let mut idx = 0usize;
    while idx + 32 <= len {
        let c0 = unsafe { vld1q_u8(s_ptr.add(idx)) };
        let c1 = unsafe { vld1q_u8(s_ptr.add(idx + 16)) };
        let mut r0 = vqtbl4q_u8(t0, c0);
        let mut r1 = vqtbl4q_u8(t0, c1);
        r0 = vqtbx4q_u8(r0, t1, vsubq_u8(c0, s64));
        r1 = vqtbx4q_u8(r1, t1, vsubq_u8(c1, s64));
        r0 = vqtbx4q_u8(r0, t2, vsubq_u8(c0, s128));
        r1 = vqtbx4q_u8(r1, t2, vsubq_u8(c1, s128));
        r0 = vqtbx4q_u8(r0, t3, vsubq_u8(c0, s192));
        r1 = vqtbx4q_u8(r1, t3, vsubq_u8(c1, s192));
        miss_acc = vorrq_u8(miss_acc, vorrq_u8(vceqq_u8(r0, vff), vceqq_u8(r1, vff)));
        unsafe {
            vst1q_u8(d_ptr.add(idx), r0);
            vst1q_u8(d_ptr.add(idx + 16), r1);
        }
        idx += 32;
    }
    if idx + 16 <= len {
        let c0 = unsafe { vld1q_u8(s_ptr.add(idx)) };
        let mut r0 = vqtbl4q_u8(t0, c0);
        r0 = vqtbx4q_u8(r0, t1, vsubq_u8(c0, s64));
        r0 = vqtbx4q_u8(r0, t2, vsubq_u8(c0, s128));
        r0 = vqtbx4q_u8(r0, t3, vsubq_u8(c0, s192));
        miss_acc = vorrq_u8(miss_acc, vceqq_u8(r0, vff));
        unsafe { vst1q_u8(d_ptr.add(idx), r0) };
        idx += 16;
    }
    let mut hit = vmaxvq_u8(miss_acc) != 0;
    while idx < len {
        let v = lut[usize::from(src[idx])];
        hit |= v == 0xFF;
        dst[idx] = v;
        idx += 1;
    }
    hit
}

/// NEON SIMD flat packers for `D in 2..=7` (`neon.h:1189-1291` + `neon_pack.h`).
///
/// # Safety
/// `out_ptr` must be valid for `total_bytes` byte writes.
#[target_feature(enable = "neon")]
pub(super) unsafe fn pack_flat_codes_neon(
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
            static COMPACT_D6: [u8; 16] = [
                1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 0xFF, 0xFF, 0xFF, 0xFF,
            ];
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
            static SH1: [i8; 16] = [3, 0, 3, 0, 3, 0, 3, 0, 3, 0, 3, 0, 3, 0, 3, 0];
            static SH2: [i16; 8] = [3, -3, 3, -3, 3, -3, 3, -3];
            static SH3: [i32; 4] = [6, -6, 6, -6];
            static COMPACT: [u8; 16] = [
                1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
            ];
            let s1 = unsafe { vld1q_s8(SH1.as_ptr()) };
            let s2 = unsafe { vld1q_s16(SH2.as_ptr()) };
            let s3 = unsafe { vld1q_s32(SH3.as_ptr()) };
            let compact = unsafe { vld1q_u8(COMPACT.as_ptr()) };
            let vbase = vdupq_n_u8(base_rank);
            let vmask = vdupq_n_u8(0x1F);
            while idx + 32 <= len && ((idx * 5) >> 3) + 26 <= total_bytes {
                let c0 = vandq_u8(vsubq_u8(unsafe { vld1q_u8(r_ptr.add(idx)) }, vbase), vmask);
                let c1 = vandq_u8(
                    vsubq_u8(unsafe { vld1q_u8(r_ptr.add(idx + 16)) }, vbase),
                    vmask,
                );
                let a16 = vreinterpretq_u16_u8(vshlq_u8(c0, s1));
                let b16 = vreinterpretq_u16_u8(vshlq_u8(c1, s1));
                let a32 = vreinterpretq_u32_u16(vshlq_u16(a16, s2));
                let b32 = vreinterpretq_u32_u16(vshlq_u16(b16, s2));
                let a64 = vshrq_n_u64::<4>(vreinterpretq_u64_u32(vshlq_u32(a32, s3)));
                let b64 = vshrq_n_u64::<4>(vreinterpretq_u64_u32(vshlq_u32(b32, s3)));
                let dst_off = (idx * 5) >> 3;
                unsafe {
                    vst1q_u8(
                        out_ptr.add(dst_off),
                        vqtbl1q_u8(vreinterpretq_u8_u64(a64), compact),
                    );
                    vst1q_u8(
                        out_ptr.add(dst_off + 10),
                        vqtbl1q_u8(vreinterpretq_u8_u64(b64), compact),
                    );
                }
                idx += 32;
            }
            while idx + 16 <= len && ((idx * 5) >> 3) + 16 <= total_bytes {
                let cb = vandq_u8(vsubq_u8(unsafe { vld1q_u8(r_ptr.add(idx)) }, vbase), vmask);
                let w16 = vreinterpretq_u16_u8(vshlq_u8(cb, s1));
                let w32 = vreinterpretq_u32_u16(vshlq_u16(w16, s2));
                let w64 = vshrq_n_u64::<4>(vreinterpretq_u64_u32(vshlq_u32(w32, s3)));
                unsafe {
                    vst1q_u8(
                        out_ptr.add((idx * 5) >> 3),
                        vqtbl1q_u8(vreinterpretq_u8_u64(w64), compact),
                    );
                }
                idx += 16;
            }
        }
        6 => {
            static SH1: [i8; 16] = [2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0];
            static SH2: [i16; 8] = [2, -2, 2, -2, 2, -2, 2, -2];
            static SH3: [i32; 4] = [4, -4, 4, -4];
            static COMPACT: [u8; 16] = [
                1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 0xFF, 0xFF, 0xFF, 0xFF,
            ];
            let s1 = unsafe { vld1q_s8(SH1.as_ptr()) };
            let s2 = unsafe { vld1q_s16(SH2.as_ptr()) };
            let s3 = unsafe { vld1q_s32(SH3.as_ptr()) };
            let compact = unsafe { vld1q_u8(COMPACT.as_ptr()) };
            let vbase = vdupq_n_u8(base_rank);
            let vmask = vdupq_n_u8(0x3F);
            while idx + 32 <= len && ((idx * 6) >> 3) + 28 <= total_bytes {
                let c0 = vandq_u8(vsubq_u8(unsafe { vld1q_u8(r_ptr.add(idx)) }, vbase), vmask);
                let c1 = vandq_u8(
                    vsubq_u8(unsafe { vld1q_u8(r_ptr.add(idx + 16)) }, vbase),
                    vmask,
                );
                let a16 = vreinterpretq_u16_u8(vshlq_u8(c0, s1));
                let b16 = vreinterpretq_u16_u8(vshlq_u8(c1, s1));
                let a32 = vreinterpretq_u32_u16(vshlq_u16(a16, s2));
                let b32 = vreinterpretq_u32_u16(vshlq_u16(b16, s2));
                let a64 = vreinterpretq_u64_u32(vshlq_u32(a32, s3));
                let b64 = vreinterpretq_u64_u32(vshlq_u32(b32, s3));
                let dst_off = (idx * 6) >> 3;
                unsafe {
                    vst1q_u8(
                        out_ptr.add(dst_off),
                        vqtbl1q_u8(vreinterpretq_u8_u64(a64), compact),
                    );
                    vst1q_u8(
                        out_ptr.add(dst_off + 12),
                        vqtbl1q_u8(vreinterpretq_u8_u64(b64), compact),
                    );
                }
                idx += 32;
            }
            while idx + 16 <= len && ((idx * 6) >> 3) + 16 <= total_bytes {
                let cb = vandq_u8(vsubq_u8(unsafe { vld1q_u8(r_ptr.add(idx)) }, vbase), vmask);
                let w16 = vreinterpretq_u16_u8(vshlq_u8(cb, s1));
                let w32 = vreinterpretq_u32_u16(vshlq_u16(w16, s2));
                let w64 = vreinterpretq_u64_u32(vshlq_u32(w32, s3));
                unsafe {
                    vst1q_u8(
                        out_ptr.add((idx * 6) >> 3),
                        vqtbl1q_u8(vreinterpretq_u8_u64(w64), compact),
                    );
                }
                idx += 16;
            }
        }
        7 => {
            static SH1: [i8; 16] = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0];
            static SH2: [i16; 8] = [1, -1, 1, -1, 1, -1, 1, -1];
            static SH3: [i32; 4] = [2, -2, 2, -2];
            static COMPACT: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 0xFF, 0xFF];
            let s1 = unsafe { vld1q_s8(SH1.as_ptr()) };
            let s2 = unsafe { vld1q_s16(SH2.as_ptr()) };
            let s3 = unsafe { vld1q_s32(SH3.as_ptr()) };
            let compact = unsafe { vld1q_u8(COMPACT.as_ptr()) };
            let vbase = vdupq_n_u8(base_rank);
            let vmask = vdupq_n_u8(0x7F);
            while idx + 32 <= len && ((idx * 7) >> 3) + 30 <= total_bytes {
                let c0 = vandq_u8(vsubq_u8(unsafe { vld1q_u8(r_ptr.add(idx)) }, vbase), vmask);
                let c1 = vandq_u8(
                    vsubq_u8(unsafe { vld1q_u8(r_ptr.add(idx + 16)) }, vbase),
                    vmask,
                );
                let a16 = vreinterpretq_u16_u8(vshlq_u8(c0, s1));
                let b16 = vreinterpretq_u16_u8(vshlq_u8(c1, s1));
                let a32 = vreinterpretq_u32_u16(vshlq_u16(a16, s2));
                let b32 = vreinterpretq_u32_u16(vshlq_u16(b16, s2));
                let a64 = vshrq_n_u64::<4>(vreinterpretq_u64_u32(vshlq_u32(a32, s3)));
                let b64 = vshrq_n_u64::<4>(vreinterpretq_u64_u32(vshlq_u32(b32, s3)));
                let dst_off = (idx * 7) >> 3;
                unsafe {
                    vst1q_u8(
                        out_ptr.add(dst_off),
                        vqtbl1q_u8(vreinterpretq_u8_u64(a64), compact),
                    );
                    vst1q_u8(
                        out_ptr.add(dst_off + 14),
                        vqtbl1q_u8(vreinterpretq_u8_u64(b64), compact),
                    );
                }
                idx += 32;
            }
            while idx + 16 <= len && ((idx * 7) >> 3) + 16 <= total_bytes {
                let cb = vandq_u8(vsubq_u8(unsafe { vld1q_u8(r_ptr.add(idx)) }, vbase), vmask);
                let w16 = vreinterpretq_u16_u8(vshlq_u8(cb, s1));
                let w32 = vreinterpretq_u32_u16(vshlq_u16(w16, s2));
                let w64 = vshrq_n_u64::<4>(vreinterpretq_u64_u32(vshlq_u32(w32, s3)));
                unsafe {
                    vst1q_u8(
                        out_ptr.add((idx * 7) >> 3),
                        vqtbl1q_u8(vreinterpretq_u8_u64(w64), compact),
                    );
                }
                idx += 16;
            }
        }
        _ => {}
    }
    idx
}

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
/// Fused NEON 256-entry LUT lookup + flat bit-packing (`depth in 2..=7, base_rank == 0`) directly
/// from `symbols` into `out_ptr` (`cap_bytes` capacity), skipping `ranks_root` entirely.
///
/// # Safety
/// The CPU must support NEON and `out_ptr` must be valid for `cap_bytes` byte writes.
#[target_feature(enable = "neon")]
pub(super) unsafe fn encode_flat_root_neon<const CHECK_FF: bool>(
    depth: u8,
    symbols: &[u8],
    lut: &[u8; 256],
    out_ptr: *mut u8,
    cap_bytes: usize,
) -> core::result::Result<usize, ()> {
    let len = symbols.len();
    let lp = lut.as_ptr();
    // SAFETY: `lut` holds 256 bytes (`16 * 16`).
    let (t0, t1, t2, t3) = unsafe {
        (
            uint8x16x4_t(
                vld1q_u8(lp),
                vld1q_u8(lp.add(16)),
                vld1q_u8(lp.add(32)),
                vld1q_u8(lp.add(48)),
            ),
            uint8x16x4_t(
                vld1q_u8(lp.add(64)),
                vld1q_u8(lp.add(80)),
                vld1q_u8(lp.add(96)),
                vld1q_u8(lp.add(112)),
            ),
            uint8x16x4_t(
                vld1q_u8(lp.add(128)),
                vld1q_u8(lp.add(144)),
                vld1q_u8(lp.add(160)),
                vld1q_u8(lp.add(176)),
            ),
            uint8x16x4_t(
                vld1q_u8(lp.add(192)),
                vld1q_u8(lp.add(208)),
                vld1q_u8(lp.add(224)),
                vld1q_u8(lp.add(240)),
            ),
        )
    };
    let s64 = vdupq_n_u8(64);
    let s128 = vdupq_n_u8(128);
    let s192 = vdupq_n_u8(192);
    let vff = vdupq_n_u8(0xFF);
    let mut err = vdupq_n_u8(0);
    let sp = symbols.as_ptr();
    let mut idx = 0usize;

    match depth {
        2 => {
            static SH: [i8; 16] = [0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6];
            let sh = unsafe { vld1q_s8(SH.as_ptr()) };
            while idx + 64 <= len {
                unsafe {
                    let m0 =
                        lut256_lookup_16(vld1q_u8(sp.add(idx)), t0, t1, t2, t3, s64, s128, s192);
                    let m1 = lut256_lookup_16(
                        vld1q_u8(sp.add(idx + 16)),
                        t0,
                        t1,
                        t2,
                        t3,
                        s64,
                        s128,
                        s192,
                    );
                    let m2 = lut256_lookup_16(
                        vld1q_u8(sp.add(idx + 32)),
                        t0,
                        t1,
                        t2,
                        t3,
                        s64,
                        s128,
                        s192,
                    );
                    let m3 = lut256_lookup_16(
                        vld1q_u8(sp.add(idx + 48)),
                        t0,
                        t1,
                        t2,
                        t3,
                        s64,
                        s128,
                        s192,
                    );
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
            static COMPACT: [u8; 16] = [
                1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 0xFF, 0xFF, 0xFF, 0xFF,
            ];
            let shp = unsafe { vld1q_s8(SHP.as_ptr()) };
            let s1 = unsafe { vld1q_s8(S1.as_ptr()) };
            let s2 = unsafe { vld1q_s16(S2.as_ptr()) };
            let s3 = unsafe { vld1q_s32(S3.as_ptr()) };
            let compact = unsafe { vld1q_u8(COMPACT.as_ptr()) };
            while idx + 32 <= len && ((idx * 3) >> 3) + 16 <= cap_bytes {
                unsafe {
                    let m0 =
                        lut256_lookup_16(vld1q_u8(sp.add(idx)), t0, t1, t2, t3, s64, s128, s192);
                    let m1 = lut256_lookup_16(
                        vld1q_u8(sp.add(idx + 16)),
                        t0,
                        t1,
                        t2,
                        t3,
                        s64,
                        s128,
                        s192,
                    );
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
                    let m0 =
                        lut256_lookup_16(vld1q_u8(sp.add(idx)), t0, t1, t2, t3, s64, s128, s192);
                    let m1 = lut256_lookup_16(
                        vld1q_u8(sp.add(idx + 16)),
                        t0,
                        t1,
                        t2,
                        t3,
                        s64,
                        s128,
                        s192,
                    );
                    let m2 = lut256_lookup_16(
                        vld1q_u8(sp.add(idx + 32)),
                        t0,
                        t1,
                        t2,
                        t3,
                        s64,
                        s128,
                        s192,
                    );
                    let m3 = lut256_lookup_16(
                        vld1q_u8(sp.add(idx + 48)),
                        t0,
                        t1,
                        t2,
                        t3,
                        s64,
                        s128,
                        s192,
                    );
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
                    let m0 =
                        lut256_lookup_16(vld1q_u8(sp.add(idx)), t0, t1, t2, t3, s64, s128, s192);
                    let m1 = lut256_lookup_16(
                        vld1q_u8(sp.add(idx + 16)),
                        t0,
                        t1,
                        t2,
                        t3,
                        s64,
                        s128,
                        s192,
                    );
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
        5 => {
            static SH1: [i8; 16] = [3, 0, 3, 0, 3, 0, 3, 0, 3, 0, 3, 0, 3, 0, 3, 0];
            static SH2: [i16; 8] = [3, -3, 3, -3, 3, -3, 3, -3];
            static SH3: [i32; 4] = [6, -6, 6, -6];
            static COMPACT: [u8; 16] = [
                1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
            ];
            let s1 = unsafe { vld1q_s8(SH1.as_ptr()) };
            let s2 = unsafe { vld1q_s16(SH2.as_ptr()) };
            let s3 = unsafe { vld1q_s32(SH3.as_ptr()) };
            let compact = unsafe { vld1q_u8(COMPACT.as_ptr()) };
            let vmask = vdupq_n_u8(0x1F);
            while idx + 32 <= len && ((idx * 5) >> 3) + 26 <= cap_bytes {
                unsafe {
                    let m0 =
                        lut256_lookup_16(vld1q_u8(sp.add(idx)), t0, t1, t2, t3, s64, s128, s192);
                    let m1 = lut256_lookup_16(
                        vld1q_u8(sp.add(idx + 16)),
                        t0,
                        t1,
                        t2,
                        t3,
                        s64,
                        s128,
                        s192,
                    );
                    if CHECK_FF {
                        err = vorrq_u8(err, vorrq_u8(vceqq_u8(m0, vff), vceqq_u8(m1, vff)));
                    }
                    let c0 = if CHECK_FF { vandq_u8(m0, vmask) } else { m0 };
                    let c1 = if CHECK_FF { vandq_u8(m1, vmask) } else { m1 };
                    let a16 = vreinterpretq_u16_u8(vshlq_u8(c0, s1));
                    let b16 = vreinterpretq_u16_u8(vshlq_u8(c1, s1));
                    let a32 = vreinterpretq_u32_u16(vshlq_u16(a16, s2));
                    let b32 = vreinterpretq_u32_u16(vshlq_u16(b16, s2));
                    let a64 = vshrq_n_u64::<4>(vreinterpretq_u64_u32(vshlq_u32(a32, s3)));
                    let b64 = vshrq_n_u64::<4>(vreinterpretq_u64_u32(vshlq_u32(b32, s3)));
                    let dst_off = (idx * 5) >> 3;
                    vst1q_u8(
                        out_ptr.add(dst_off),
                        vqtbl1q_u8(vreinterpretq_u8_u64(a64), compact),
                    );
                    vst1q_u8(
                        out_ptr.add(dst_off + 10),
                        vqtbl1q_u8(vreinterpretq_u8_u64(b64), compact),
                    );
                }
                idx += 32;
            }
        }
        6 => {
            static SH1: [i8; 16] = [2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0];
            static SH2: [i16; 8] = [2, -2, 2, -2, 2, -2, 2, -2];
            static SH3: [i32; 4] = [4, -4, 4, -4];
            static COMPACT: [u8; 16] = [
                1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 0xFF, 0xFF, 0xFF, 0xFF,
            ];
            let s1 = unsafe { vld1q_s8(SH1.as_ptr()) };
            let s2 = unsafe { vld1q_s16(SH2.as_ptr()) };
            let s3 = unsafe { vld1q_s32(SH3.as_ptr()) };
            let compact = unsafe { vld1q_u8(COMPACT.as_ptr()) };
            let vmask = vdupq_n_u8(0x3F);
            while idx + 32 <= len && ((idx * 6) >> 3) + 28 <= cap_bytes {
                unsafe {
                    let m0 =
                        lut256_lookup_16(vld1q_u8(sp.add(idx)), t0, t1, t2, t3, s64, s128, s192);
                    let m1 = lut256_lookup_16(
                        vld1q_u8(sp.add(idx + 16)),
                        t0,
                        t1,
                        t2,
                        t3,
                        s64,
                        s128,
                        s192,
                    );
                    if CHECK_FF {
                        err = vorrq_u8(err, vorrq_u8(vceqq_u8(m0, vff), vceqq_u8(m1, vff)));
                    }
                    let c0 = if CHECK_FF { vandq_u8(m0, vmask) } else { m0 };
                    let c1 = if CHECK_FF { vandq_u8(m1, vmask) } else { m1 };
                    let a16 = vreinterpretq_u16_u8(vshlq_u8(c0, s1));
                    let b16 = vreinterpretq_u16_u8(vshlq_u8(c1, s1));
                    let a32 = vreinterpretq_u32_u16(vshlq_u16(a16, s2));
                    let b32 = vreinterpretq_u32_u16(vshlq_u16(b16, s2));
                    let a64 = vreinterpretq_u64_u32(vshlq_u32(a32, s3));
                    let b64 = vreinterpretq_u64_u32(vshlq_u32(b32, s3));
                    let dst_off = (idx * 6) >> 3;
                    vst1q_u8(
                        out_ptr.add(dst_off),
                        vqtbl1q_u8(vreinterpretq_u8_u64(a64), compact),
                    );
                    vst1q_u8(
                        out_ptr.add(dst_off + 12),
                        vqtbl1q_u8(vreinterpretq_u8_u64(b64), compact),
                    );
                }
                idx += 32;
            }
        }
        7 => {
            static SH1: [i8; 16] = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0];
            static SH2: [i16; 8] = [1, -1, 1, -1, 1, -1, 1, -1];
            static SH3: [i32; 4] = [2, -2, 2, -2];
            static COMPACT: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 0xFF, 0xFF];
            let s1 = unsafe { vld1q_s8(SH1.as_ptr()) };
            let s2 = unsafe { vld1q_s16(SH2.as_ptr()) };
            let s3 = unsafe { vld1q_s32(SH3.as_ptr()) };
            let compact = unsafe { vld1q_u8(COMPACT.as_ptr()) };
            let vmask = vdupq_n_u8(0x7F);
            while idx + 32 <= len && ((idx * 7) >> 3) + 30 <= cap_bytes {
                unsafe {
                    let m0 =
                        lut256_lookup_16(vld1q_u8(sp.add(idx)), t0, t1, t2, t3, s64, s128, s192);
                    let m1 = lut256_lookup_16(
                        vld1q_u8(sp.add(idx + 16)),
                        t0,
                        t1,
                        t2,
                        t3,
                        s64,
                        s128,
                        s192,
                    );
                    if CHECK_FF {
                        err = vorrq_u8(err, vorrq_u8(vceqq_u8(m0, vff), vceqq_u8(m1, vff)));
                    }
                    let c0 = if CHECK_FF { vandq_u8(m0, vmask) } else { m0 };
                    let c1 = if CHECK_FF { vandq_u8(m1, vmask) } else { m1 };
                    let a16 = vreinterpretq_u16_u8(vshlq_u8(c0, s1));
                    let b16 = vreinterpretq_u16_u8(vshlq_u8(c1, s1));
                    let a32 = vreinterpretq_u32_u16(vshlq_u16(a16, s2));
                    let b32 = vreinterpretq_u32_u16(vshlq_u16(b16, s2));
                    let a64 = vshrq_n_u64::<4>(vreinterpretq_u64_u32(vshlq_u32(a32, s3)));
                    let b64 = vshrq_n_u64::<4>(vreinterpretq_u64_u32(vshlq_u32(b32, s3)));
                    let dst_off = (idx * 7) >> 3;
                    vst1q_u8(
                        out_ptr.add(dst_off),
                        vqtbl1q_u8(vreinterpretq_u8_u64(a64), compact),
                    );
                    vst1q_u8(
                        out_ptr.add(dst_off + 14),
                        vqtbl1q_u8(vreinterpretq_u8_u64(b64), compact),
                    );
                }
                idx += 32;
            }
        }
        _ => {}
    }

    if CHECK_FF && vmaxvq_u8(err) != 0 {
        return Err(());
    }
    Ok(idx)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn masks64v_ge_neon(
    v0: uint8x16_t,
    v1: uint8x16_t,
    v2: uint8x16_t,
    v3: uint8x16_t,
    vpivot: uint8x16_t,
    vweights: uint8x16_t,
) -> uint8x8_t {
    let w0 = vandq_u8(vcgeq_u8(v0, vpivot), vweights);
    let w1 = vandq_u8(vcgeq_u8(v1, vpivot), vweights);
    let w2 = vandq_u8(vcgeq_u8(v2, vpivot), vweights);
    let w3 = vandq_u8(vcgeq_u8(v3, vpivot), vweights);
    let t0 = vpaddq_u8(w0, w1);
    let t1 = vpaddq_u8(w2, w3);
    let u0 = vpaddq_u8(t0, t1);
    vget_low_u8(vpaddq_u8(u0, u0))
}

/// Pure bitmap builder for `(Leaf, Leaf)` nodes (neither child's ranks are needed).
#[target_feature(enable = "neon")]
pub(super) unsafe fn build_bitmap_ge_neon(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
) -> usize {
    let len = ranks.len();
    let vpivot = vdupq_n_u8(pivot_rank);
    let vweights = unsafe { vld1q_u8(BIT_WEIGHTS_16.as_ptr()) };
    let r_ptr = ranks.as_ptr();
    let bm_ptr = bm_out.as_mut_ptr();
    let mut acc = vdupq_n_u16(0);
    let mut idx = 0usize;

    while idx + 64 <= len {
        let v0 = unsafe { vld1q_u8(r_ptr.add(idx)) };
        let v1 = unsafe { vld1q_u8(r_ptr.add(idx + 16)) };
        let v2 = unsafe { vld1q_u8(r_ptr.add(idx + 32)) };
        let v3 = unsafe { vld1q_u8(r_ptr.add(idx + 48)) };
        let mv = unsafe { masks64v_ge_neon(v0, v1, v2, v3, vpivot, vweights) };
        unsafe { vst1_u8(bm_ptr.add(idx >> 3), mv) };
        acc = vaddw_u8(acc, vcnt_u8(mv));
        idx += 64;
    }
    let mut rc = vaddlvq_u16(acc) as usize;
    if idx < len {
        bm_out[idx >> 3..len.div_ceil(8)].fill(0);
        while idx < len {
            if ranks[idx] >= pivot_rank {
                bm_out[idx >> 3] |= 1u8 << (idx & 7);
                rc += 1;
            }
            idx += 1;
        }
    }
    rc
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn scatter_one_side_64(
    v0: uint8x16_t,
    v1: uint8x16_t,
    v2: uint8x16_t,
    v3: uint8x16_t,
    mask_word: u64,
    pcw: u64,
    dst: *mut u8,
) -> usize {
    let pfx = pcw.wrapping_mul(0x0101_0101_0101_0101);
    let vg = [v0, v1, v2, v3];
    for g in 0..4usize {
        let m0 = ((mask_word >> (16 * g)) & 0xFF) as usize;
        let m1 = ((mask_word >> (16 * g + 8)) & 0xFF) as usize;
        let pc0 = ((pcw >> (16 * g)) & 0xFF) as usize;
        let cr = if g == 0 {
            0usize
        } else {
            ((pfx >> (8 * (2 * g - 1))) & 0xFF) as usize
        };
        let shuf = vandq_u8(unsafe { vld1q_u8(P16_COMPACT_A.0[m0].as_ptr()) }, unsafe {
            vld1q_u8(P16_COMPACT_B0.0[m1].as_ptr().add(8 - pc0))
        });
        unsafe { vst1q_u8(dst.add(cr), vqtbl1q_u8(vg[g], shuf)) };
    }
    (pfx >> 56) as usize
}

/// One-sided 1-iter software-pipelined 64-wide NEON partition (`KEEP_RIGHT = true` scatters
/// `>= pivot_rank` into `side_out`; `false` scatters `< pivot_rank`). Always writes the `>=`
/// bitmap to `bm_out` and returns `k_right`.
#[target_feature(enable = "neon")]
pub(super) unsafe fn partition_one_side_neon<const KEEP_RIGHT: bool>(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
    side_out: &mut [u8],
) -> usize {
    let len = ranks.len();
    let vpivot = vdupq_n_u8(pivot_rank);
    let vweights = unsafe { vld1q_u8(BIT_WEIGHTS_16.as_ptr()) };
    let r_ptr = ranks.as_ptr();
    let bm_ptr = bm_out.as_mut_ptr();
    let s_dst = side_out.as_mut_ptr();

    let mut sc = 0usize;
    let mut rc = 0usize;
    let mut idx = 0usize;

    if idx + 64 <= len {
        let mut c0 = unsafe { vld1q_u8(r_ptr) };
        let mut c1 = unsafe { vld1q_u8(r_ptr.add(16)) };
        let mut c2 = unsafe { vld1q_u8(r_ptr.add(32)) };
        let mut c3 = unsafe { vld1q_u8(r_ptr.add(48)) };
        let mut mv = unsafe { masks64v_ge_neon(c0, c1, c2, c3, vpivot, vweights) };

        while idx + 128 <= len {
            let n0 = unsafe { vld1q_u8(r_ptr.add(idx + 64)) };
            let n1 = unsafe { vld1q_u8(r_ptr.add(idx + 80)) };
            let n2 = unsafe { vld1q_u8(r_ptr.add(idx + 96)) };
            let n3 = unsafe { vld1q_u8(r_ptr.add(idx + 112)) };
            let nmv = unsafe { masks64v_ge_neon(n0, n1, n2, n3, vpivot, vweights) };

            unsafe { vst1_u8(bm_ptr.add(idx >> 3), mv) };
            let eff_mv = if KEEP_RIGHT { mv } else { vmvn_u8(mv) };
            let eff_w = vget_lane_u64::<0>(vreinterpret_u64_u8(eff_mv));
            let pcw = vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(eff_mv)));
            let cnt = unsafe { scatter_one_side_64(c0, c1, c2, c3, eff_w, pcw, s_dst.add(sc)) };
            sc += cnt;
            rc += if KEEP_RIGHT { cnt } else { 64 - cnt };
            idx += 64;
            c0 = n0;
            c1 = n1;
            c2 = n2;
            c3 = n3;
            mv = nmv;
        }
        unsafe { vst1_u8(bm_ptr.add(idx >> 3), mv) };
        let eff_mv = if KEEP_RIGHT { mv } else { vmvn_u8(mv) };
        let eff_w = vget_lane_u64::<0>(vreinterpret_u64_u8(eff_mv));
        let pcw = vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(eff_mv)));
        let cnt = unsafe { scatter_one_side_64(c0, c1, c2, c3, eff_w, pcw, s_dst.add(sc)) };
        sc += cnt;
        rc += if KEEP_RIGHT { cnt } else { 64 - cnt };
        idx += 64;
    }

    if idx < len {
        bm_out[idx >> 3..len.div_ceil(8)].fill(0);
        while idx < len {
            let rank = ranks[idx];
            if rank >= pivot_rank {
                bm_out[idx >> 3] |= 1u8 << (idx & 7);
                rc += 1;
                if KEEP_RIGHT {
                    side_out[sc] = rank;
                    sc += 1;
                }
            } else if !KEEP_RIGHT {
                side_out[sc] = rank;
                sc += 1;
            }
            idx += 1;
        }
    }
    rc
}

#[target_feature(enable = "neon")]
#[inline]
#[expect(clippy::too_many_arguments)]
unsafe fn part64_full_p16rev(
    v0: uint8x16_t,
    v1: uint8x16_t,
    v2: uint8x16_t,
    v3: uint8x16_t,
    mask_word: u64,
    pcw: u64,
    rev16: uint8x16_t,
    ldst: *mut u8,
    rdst: *mut u8,
) -> usize {
    let pfx = pcw.wrapping_mul(0x0101_0101_0101_0101);
    let vg = [v0, v1, v2, v3];
    for g in 0..4usize {
        let m0 = ((mask_word >> (16 * g)) & 0xFF) as usize;
        let m1 = ((mask_word >> (16 * g + 8)) & 0xFF) as usize;
        let pc0 = ((pcw >> (16 * g)) & 0xFF) as usize;
        let cr = if g == 0 {
            0usize
        } else {
            ((pfx >> (8 * (2 * g - 1))) & 0xFF) as usize
        };
        let ri = vorrq_u8(unsafe { vld1q_u8(P16REV_TABA.0[m0].as_ptr()) }, unsafe {
            vld1q_u8(P16REV_TABB0.0[m1].as_ptr().add(pc0))
        });
        let comb = vqtbl1q_u8(vg[g], ri);
        unsafe {
            vst1q_u8(ldst.add(16 * g - cr), comb);
            vst1q_u8(rdst.add(cr), vqtbl1q_u8(comb, rev16));
        }
    }
    (pfx >> 56) as usize
}

/// 1-iter software-pipelined 64-wide `p16rev` NEON encoder partition (`neon.h:1046-1120`).
/// Requires `left_out.len() >= ranks.len() + 64` and `right_out.len() >= ranks.len() + 64` when
/// `ranks.len() >= 64` (falls back to 16-wide `vtbl1_u8` for `16..64`).
#[target_feature(enable = "neon")]
pub(super) unsafe fn partition_ranks_neon(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
) -> usize {
    static REV16: [u8; 16] = [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0];
    let len = ranks.len();
    let vpivot = vdupq_n_u8(pivot_rank);
    let vweights = unsafe { vld1q_u8(BIT_WEIGHTS_16.as_ptr()) };
    let rev16 = unsafe { vld1q_u8(REV16.as_ptr()) };
    let r_ptr = ranks.as_ptr();
    let bm_ptr = bm_out.as_mut_ptr();
    let l_dst = left_out.as_mut_ptr();
    let r_dst = right_out.as_mut_ptr();

    let mut lc = 0usize;
    let mut rc = 0usize;
    let mut idx = 0usize;

    if idx + 64 <= len && left_out.len() >= len + 64 && right_out.len() >= len + 64 {
        let mut c0 = unsafe { vld1q_u8(r_ptr) };
        let mut c1 = unsafe { vld1q_u8(r_ptr.add(16)) };
        let mut c2 = unsafe { vld1q_u8(r_ptr.add(32)) };
        let mut c3 = unsafe { vld1q_u8(r_ptr.add(48)) };
        let mut mv = unsafe { masks64v_ge_neon(c0, c1, c2, c3, vpivot, vweights) };
        let mut w = vget_lane_u64::<0>(vreinterpret_u64_u8(mv));
        let mut pcw = vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(mv)));

        while idx + 128 <= len {
            let n0 = unsafe { vld1q_u8(r_ptr.add(idx + 64)) };
            let n1 = unsafe { vld1q_u8(r_ptr.add(idx + 80)) };
            let n2 = unsafe { vld1q_u8(r_ptr.add(idx + 96)) };
            let n3 = unsafe { vld1q_u8(r_ptr.add(idx + 112)) };
            let nmv = unsafe { masks64v_ge_neon(n0, n1, n2, n3, vpivot, vweights) };
            let nw = vget_lane_u64::<0>(vreinterpret_u64_u8(nmv));
            let npcw = vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(nmv)));

            unsafe { vst1_u8(bm_ptr.add(idx >> 3), mv) };
            let tr = unsafe {
                part64_full_p16rev(c0, c1, c2, c3, w, pcw, rev16, l_dst.add(lc), r_dst.add(rc))
            };
            rc += tr;
            lc += 64 - tr;
            idx += 64;
            c0 = n0;
            c1 = n1;
            c2 = n2;
            c3 = n3;
            mv = nmv;
            w = nw;
            pcw = npcw;
        }
        unsafe { vst1_u8(bm_ptr.add(idx >> 3), mv) };
        let tr = unsafe {
            part64_full_p16rev(c0, c1, c2, c3, w, pcw, rev16, l_dst.add(lc), r_dst.add(rc))
        };
        rc += tr;
        lc += 64 - tr;
        idx += 64;
    }

    while idx + 16 <= len {
        let vec = unsafe { vld1q_u8(r_ptr.add(idx)) };
        let weighted = vandq_u8(vcgeq_u8(vec, vpivot), vweights);
        let p1 = vpaddq_u8(weighted, weighted);
        let p2 = vpaddq_u8(p1, p1);
        let p3 = vpaddq_u8(p2, p2);
        let m16 = vget_lane_u64::<0>(vreinterpret_u64_u8(vget_low_u8(p3))) as u16;
        let m0 = usize::from(m16 & 0xFF);
        let m1 = usize::from(m16 >> 8);
        bm_out[idx >> 3] = m0 as u8;
        bm_out[(idx >> 3) + 1] = m1 as u8;

        let vlo = vget_low_u8(vec);
        let vhi = vget_high_u8(vec);
        unsafe {
            vst1_u8(
                l_dst.add(lc),
                vtbl1_u8(vlo, vld1_u8(COMPRESS_LEFT_TAB.0[m0].as_ptr())),
            );
            vst1_u8(
                r_dst.add(rc),
                vtbl1_u8(vlo, vld1_u8(COMPRESS_RIGHT_TAB.0[m0].as_ptr())),
            );
        }
        let pop0 = usize::from(POPCNT8[m0]);
        lc += 8 - pop0;
        rc += pop0;

        unsafe {
            vst1_u8(
                l_dst.add(lc),
                vtbl1_u8(vhi, vld1_u8(COMPRESS_LEFT_TAB.0[m1].as_ptr())),
            );
            vst1_u8(
                r_dst.add(rc),
                vtbl1_u8(vhi, vld1_u8(COMPRESS_RIGHT_TAB.0[m1].as_ptr())),
            );
        }
        let pop1 = usize::from(POPCNT8[m1]);
        lc += 8 - pop1;
        rc += pop1;
        idx += 16;
    }

    if idx < len {
        bm_out[idx >> 3..len.div_ceil(8)].fill(0);
        while idx < len {
            let rank = ranks[idx];
            if rank >= pivot_rank {
                bm_out[idx >> 3] |= 1u8 << (idx & 7);
                right_out[rc] = rank;
                rc += 1;
            } else {
                left_out[lc] = rank;
                lc += 1;
            }
            idx += 1;
        }
    }
    rc
}

/// Fast NEON histogram accumulator with 64-byte uniform-run shortcut (`vceqq_u8` + `vminvq_u8`)
/// and 8 independent scalar stripes to eliminate store-to-load forwarding stalls on skewed inputs.
#[target_feature(enable = "neon")]
pub(super) unsafe fn accumulate_histogram_neon(bytes: &[u8], counts: &mut [u64; 256]) {
    let mut s0 = [0u32; 256];
    let mut s1 = [0u32; 256];
    let mut s2 = [0u32; 256];
    let mut s3 = [0u32; 256];
    let mut s4 = [0u32; 256];
    let mut s5 = [0u32; 256];
    let mut s6 = [0u32; 256];
    let mut s7 = [0u32; 256];

    // Process in chunks of up to 2^30 bytes so u32 stripes never overflow.
    for block in bytes.chunks(1 << 30) {
        s0.fill(0);
        s1.fill(0);
        s2.fill(0);
        s3.fill(0);
        s4.fill(0);
        s5.fill(0);
        s6.fill(0);
        s7.fill(0);

        let ptr = block.as_ptr();
        let len = block.len();
        let mut idx = 0usize;
        while idx + 64 <= len {
            let b0 = block[idx];
            let vb = vdupq_n_u8(b0);
            let v0 = unsafe { vld1q_u8(ptr.add(idx)) };
            let v1 = unsafe { vld1q_u8(ptr.add(idx + 16)) };
            let v2 = unsafe { vld1q_u8(ptr.add(idx + 32)) };
            let v3 = unsafe { vld1q_u8(ptr.add(idx + 48)) };
            let eq01 = vandq_u8(vceqq_u8(v0, vb), vceqq_u8(v1, vb));
            let eq23 = vandq_u8(vceqq_u8(v2, vb), vceqq_u8(v3, vb));
            if vminvq_u8(vandq_u8(eq01, eq23)) == 0xFF {
                s0[usize::from(b0)] += 64;
                idx += 64;
                continue;
            }
            for step in (0..64).step_by(8) {
                let p = idx + step;
                s0[usize::from(block[p])] += 1;
                s1[usize::from(block[p + 1])] += 1;
                s2[usize::from(block[p + 2])] += 1;
                s3[usize::from(block[p + 3])] += 1;
                s4[usize::from(block[p + 4])] += 1;
                s5[usize::from(block[p + 5])] += 1;
                s6[usize::from(block[p + 6])] += 1;
                s7[usize::from(block[p + 7])] += 1;
            }
            idx += 64;
        }
        while idx < len {
            s0[usize::from(block[idx])] += 1;
            idx += 1;
        }
        for i in 0..256 {
            let sum = u64::from(s0[i])
                + u64::from(s1[i])
                + u64::from(s2[i])
                + u64::from(s3[i])
                + u64::from(s4[i])
                + u64::from(s5[i])
                + u64::from(s6[i])
                + u64::from(s7[i]);
            counts[i] = counts[i].saturating_add(sum);
        }
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn dp_take4(r: &mut float32x4_t, pk: &mut uint16x4_t, cand: float32x4_t, kq: uint16x4_t) {
    let m = vcltq_f32(cand, *r);
    *r = vbslq_f32(m, cand, *r);
    *pk = vbsl_u16(vmovn_u32(m), kq, *pk);
}

/// Register-resident NEON 0/1 row knapsack sweep for `solve_slot_dp` when `jcap < 36`
/// (`5 × float32x4_t` for `jcap < 20`, `9 × float32x4_t` for `20 <= jcap < 36`).
///
/// # Safety
/// The CPU must support NEON, `jcap < 36`, `row.len() > jcap`, `prow.len() > jcap`, and for each
/// `b <= bmax` in `border`, `dpt_parity` must contain `(b + 1) * dpt_stride` floats with
/// `dpt_stride >= 36`.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
pub(super) unsafe fn dp_sweep_row_neon(
    row: &mut [f32],
    prow: &mut [core::mem::MaybeUninit<u16>],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    level: usize,
    lam: f64,
    kap: &[f64],
    tc1: f32,
    dpt_parity: &[f32],
    dpt_stride: usize,
) {
    let need_len = if jcap < 20 { 20 } else { 36 };
    debug_assert!(jcap < 36 && dpt_stride >= 36 && row.len() >= need_len && prow.len() >= need_len);
    let r_ptr = row.as_mut_ptr();
    let p_ptr = prow.as_mut_ptr().cast::<u16>();

    let vinf = vdupq_n_f32(f32::INFINITY);
    let z16 = vdup_n_u16(0);
    let vtc = vdupq_n_f32(tc1);

    if jcap < 20 {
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
            let a = ((level as f64) + lam * (((level - b) as f64) + kap[b])) as f32;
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
            unsafe {
                match jstep {
                    1 => {
                        dp_take4(
                            &mut r4,
                            &mut p4,
                            vextq_f32::<3>(c3, c4),
                            vext_u16::<3>(q3, q4),
                        );
                        dp_take4(
                            &mut r3,
                            &mut p3,
                            vextq_f32::<3>(c2, c3),
                            vext_u16::<3>(q2, q3),
                        );
                        dp_take4(
                            &mut r2,
                            &mut p2,
                            vextq_f32::<3>(c1, c2),
                            vext_u16::<3>(q1, q2),
                        );
                        dp_take4(
                            &mut r1,
                            &mut p1,
                            vextq_f32::<3>(c0, c1),
                            vext_u16::<3>(q0, q1),
                        );
                        dp_take4(
                            &mut r0,
                            &mut p0,
                            vextq_f32::<3>(vinf, c0),
                            vext_u16::<3>(z16, q0),
                        );
                    }
                    2 => {
                        dp_take4(
                            &mut r4,
                            &mut p4,
                            vextq_f32::<2>(c3, c4),
                            vext_u16::<2>(q3, q4),
                        );
                        dp_take4(
                            &mut r3,
                            &mut p3,
                            vextq_f32::<2>(c2, c3),
                            vext_u16::<2>(q2, q3),
                        );
                        dp_take4(
                            &mut r2,
                            &mut p2,
                            vextq_f32::<2>(c1, c2),
                            vext_u16::<2>(q1, q2),
                        );
                        dp_take4(
                            &mut r1,
                            &mut p1,
                            vextq_f32::<2>(c0, c1),
                            vext_u16::<2>(q0, q1),
                        );
                        dp_take4(
                            &mut r0,
                            &mut p0,
                            vextq_f32::<2>(vinf, c0),
                            vext_u16::<2>(z16, q0),
                        );
                    }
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
    } else {
        // Keep all 9 groups (`18` NEON regs <= `32`) in scalar SSA variables with compile-time
        // group shifts so LLVM never spills vector arrays to the stack.
        // SAFETY: Caller padded and initialized `row[..36]` (`+inf` past `jcap`).
        let (mut r0, mut r1, mut r2, mut r3, mut r4, mut r5, mut r6, mut r7, mut r8) = unsafe {
            (
                vld1q_f32(r_ptr),
                vld1q_f32(r_ptr.add(4)),
                vld1q_f32(r_ptr.add(8)),
                vld1q_f32(r_ptr.add(12)),
                vld1q_f32(r_ptr.add(16)),
                vld1q_f32(r_ptr.add(20)),
                vld1q_f32(r_ptr.add(24)),
                vld1q_f32(r_ptr.add(28)),
                vld1q_f32(r_ptr.add(32)),
            )
        };
        let (mut p0, mut p1, mut p2, mut p3, mut p4, mut p5, mut p6, mut p7, mut p8) =
            (z16, z16, z16, z16, z16, z16, z16, z16, z16);

        for &b in border {
            if b > bmax {
                continue;
            }
            let jstep = 1usize << (b - 1);
            if jcap < jstep {
                continue;
            }
            let a = ((level as f64) + lam * (((level - b) as f64) + kap[b])) as f32;
            let va = vdupq_n_f32(a);
            let vbit = vdup_n_u16(1u16 << b);
            let dpb = unsafe { dpt_parity.as_ptr().add(b * dpt_stride) };

            macro_rules! cand {
                ($rg:ident, $off:expr) => {
                    vaddq_f32(vfmaq_f32($rg, vld1q_f32(dpb.add($off)), va), vtc)
                };
            }
            macro_rules! shift_groups {
                ($( ($dst_r:ident, $dst_p:ident) <= ($src_r:ident, $src_p:ident, $off:expr) ),+ $(,)?) => {{
                    $(
                        let c = cand!($src_r, $off);
                        let q = vorr_u16($src_p, vbit);
                        dp_take4(&mut $dst_r, &mut $dst_p, c, q);
                    )+
                }};
            }

            // SAFETY: `dpt_stride >= 36 == 9 * 4` and `dp_take4` uses NEON.
            unsafe {
                match jstep {
                    1 => {
                        let (mut chi, mut khi) = (cand!(r8, 32), vorr_u16(p8, vbit));
                        let (clo, klo) = (cand!(r7, 28), vorr_u16(p7, vbit));
                        dp_take4(
                            &mut r8,
                            &mut p8,
                            vextq_f32::<3>(clo, chi),
                            vext_u16::<3>(klo, khi),
                        );
                        (chi, khi) = (clo, klo);
                        let (clo, klo) = (cand!(r6, 24), vorr_u16(p6, vbit));
                        dp_take4(
                            &mut r7,
                            &mut p7,
                            vextq_f32::<3>(clo, chi),
                            vext_u16::<3>(klo, khi),
                        );
                        (chi, khi) = (clo, klo);
                        let (clo, klo) = (cand!(r5, 20), vorr_u16(p5, vbit));
                        dp_take4(
                            &mut r6,
                            &mut p6,
                            vextq_f32::<3>(clo, chi),
                            vext_u16::<3>(klo, khi),
                        );
                        (chi, khi) = (clo, klo);
                        let (clo, klo) = (cand!(r4, 16), vorr_u16(p4, vbit));
                        dp_take4(
                            &mut r5,
                            &mut p5,
                            vextq_f32::<3>(clo, chi),
                            vext_u16::<3>(klo, khi),
                        );
                        (chi, khi) = (clo, klo);
                        let (clo, klo) = (cand!(r3, 12), vorr_u16(p3, vbit));
                        dp_take4(
                            &mut r4,
                            &mut p4,
                            vextq_f32::<3>(clo, chi),
                            vext_u16::<3>(klo, khi),
                        );
                        (chi, khi) = (clo, klo);
                        let (clo, klo) = (cand!(r2, 8), vorr_u16(p2, vbit));
                        dp_take4(
                            &mut r3,
                            &mut p3,
                            vextq_f32::<3>(clo, chi),
                            vext_u16::<3>(klo, khi),
                        );
                        (chi, khi) = (clo, klo);
                        let (clo, klo) = (cand!(r1, 4), vorr_u16(p1, vbit));
                        dp_take4(
                            &mut r2,
                            &mut p2,
                            vextq_f32::<3>(clo, chi),
                            vext_u16::<3>(klo, khi),
                        );
                        (chi, khi) = (clo, klo);
                        let (clo, klo) = (cand!(r0, 0), vorr_u16(p0, vbit));
                        dp_take4(
                            &mut r1,
                            &mut p1,
                            vextq_f32::<3>(clo, chi),
                            vext_u16::<3>(klo, khi),
                        );
                        dp_take4(
                            &mut r0,
                            &mut p0,
                            vextq_f32::<3>(vinf, clo),
                            vext_u16::<3>(z16, klo),
                        );
                    }
                    2 => {
                        let (mut chi, mut khi) = (cand!(r8, 32), vorr_u16(p8, vbit));
                        let (clo, klo) = (cand!(r7, 28), vorr_u16(p7, vbit));
                        dp_take4(
                            &mut r8,
                            &mut p8,
                            vextq_f32::<2>(clo, chi),
                            vext_u16::<2>(klo, khi),
                        );
                        (chi, khi) = (clo, klo);
                        let (clo, klo) = (cand!(r6, 24), vorr_u16(p6, vbit));
                        dp_take4(
                            &mut r7,
                            &mut p7,
                            vextq_f32::<2>(clo, chi),
                            vext_u16::<2>(klo, khi),
                        );
                        (chi, khi) = (clo, klo);
                        let (clo, klo) = (cand!(r5, 20), vorr_u16(p5, vbit));
                        dp_take4(
                            &mut r6,
                            &mut p6,
                            vextq_f32::<2>(clo, chi),
                            vext_u16::<2>(klo, khi),
                        );
                        (chi, khi) = (clo, klo);
                        let (clo, klo) = (cand!(r4, 16), vorr_u16(p4, vbit));
                        dp_take4(
                            &mut r5,
                            &mut p5,
                            vextq_f32::<2>(clo, chi),
                            vext_u16::<2>(klo, khi),
                        );
                        (chi, khi) = (clo, klo);
                        let (clo, klo) = (cand!(r3, 12), vorr_u16(p3, vbit));
                        dp_take4(
                            &mut r4,
                            &mut p4,
                            vextq_f32::<2>(clo, chi),
                            vext_u16::<2>(klo, khi),
                        );
                        (chi, khi) = (clo, klo);
                        let (clo, klo) = (cand!(r2, 8), vorr_u16(p2, vbit));
                        dp_take4(
                            &mut r3,
                            &mut p3,
                            vextq_f32::<2>(clo, chi),
                            vext_u16::<2>(klo, khi),
                        );
                        (chi, khi) = (clo, klo);
                        let (clo, klo) = (cand!(r1, 4), vorr_u16(p1, vbit));
                        dp_take4(
                            &mut r2,
                            &mut p2,
                            vextq_f32::<2>(clo, chi),
                            vext_u16::<2>(klo, khi),
                        );
                        (chi, khi) = (clo, klo);
                        let (clo, klo) = (cand!(r0, 0), vorr_u16(p0, vbit));
                        dp_take4(
                            &mut r1,
                            &mut p1,
                            vextq_f32::<2>(clo, chi),
                            vext_u16::<2>(klo, khi),
                        );
                        dp_take4(
                            &mut r0,
                            &mut p0,
                            vextq_f32::<2>(vinf, clo),
                            vext_u16::<2>(z16, klo),
                        );
                    }
                    4 => shift_groups!(
                        (r8, p8) <= (r7, p7, 28),
                        (r7, p7) <= (r6, p6, 24),
                        (r6, p6) <= (r5, p5, 20),
                        (r5, p5) <= (r4, p4, 16),
                        (r4, p4) <= (r3, p3, 12),
                        (r3, p3) <= (r2, p2, 8),
                        (r2, p2) <= (r1, p1, 4),
                        (r1, p1) <= (r0, p0, 0),
                    ),
                    8 => shift_groups!(
                        (r8, p8) <= (r6, p6, 24),
                        (r7, p7) <= (r5, p5, 20),
                        (r6, p6) <= (r4, p4, 16),
                        (r5, p5) <= (r3, p3, 12),
                        (r4, p4) <= (r2, p2, 8),
                        (r3, p3) <= (r1, p1, 4),
                        (r2, p2) <= (r0, p0, 0),
                    ),
                    16 => shift_groups!(
                        (r8, p8) <= (r4, p4, 16),
                        (r7, p7) <= (r3, p3, 12),
                        (r6, p6) <= (r2, p2, 8),
                        (r5, p5) <= (r1, p1, 4),
                        (r4, p4) <= (r0, p0, 0),
                    ),
                    _ => shift_groups!((r8, p8) <= (r0, p0, 0)),
                }
            }
        }

        // SAFETY: `row` and `prow` hold at least 36 elements (`9 * 4`).
        unsafe {
            vst1q_f32(r_ptr, r0);
            vst1q_f32(r_ptr.add(4), r1);
            vst1q_f32(r_ptr.add(8), r2);
            vst1q_f32(r_ptr.add(12), r3);
            vst1q_f32(r_ptr.add(16), r4);
            vst1q_f32(r_ptr.add(20), r5);
            vst1q_f32(r_ptr.add(24), r6);
            vst1q_f32(r_ptr.add(28), r7);
            vst1q_f32(r_ptr.add(32), r8);
            vst1_u16(p_ptr, p0);
            vst1_u16(p_ptr.add(4), p1);
            vst1_u16(p_ptr.add(8), p2);
            vst1_u16(p_ptr.add(12), p3);
            vst1_u16(p_ptr.add(16), p4);
            vst1_u16(p_ptr.add(20), p5);
            vst1_u16(p_ptr.add(24), p6);
            vst1_u16(p_ptr.add(28), p7);
            vst1_u16(p_ptr.add(32), p8);
        }
    }
}

static RANS_EXPAND_U16_TAB: AlignedTab16 = build_rans_expand_u16_tab();
static RANS_COMPRESS_REV_U16_TAB: AlignedTab16 = build_rans_compress_rev_u16_tab();

const fn build_rans_expand_u16_tab() -> AlignedTab16 {
    let mut tab = [[0xFFu8; 16]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut src = 0u8;
        let mut lane = 0usize;
        while lane < 8 {
            if ((m >> lane) & 1) != 0 {
                tab[m][lane * 2] = src * 2;
                tab[m][lane * 2 + 1] = src * 2 + 1;
                src += 1;
            }
            lane += 1;
        }
        m += 1;
    }
    AlignedTab16(tab)
}

const fn build_rans_compress_rev_u16_tab() -> AlignedTab16 {
    let mut tab = [[0xFFu8; 16]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut dst_w = 0usize;
        let mut bit = 8usize;
        while bit > 0 {
            bit -= 1;
            if ((m >> bit) & 1) != 0 {
                tab[m][dst_w * 2] = (bit * 2) as u8;
                tab[m][dst_w * 2 + 1] = (bit * 2 + 1) as u8;
                dst_w += 1;
            }
        }
        m += 1;
    }
    AlignedTab16(tab)
}

/// 32-lane NEON byte-rANS decoder using `vmlaq_u32` state updates and 1-instruction `vqtbl1q_u8`
/// renormalization word expansion (`RANS_EXPAND_U16_TAB`), skipping word memory entirely when all 8
/// lanes stay `>= rans_l`.
#[target_feature(enable = "neon")]
pub(super) unsafe fn decode_byte_rans_neon(
    states: &mut [u32; 32],
    table: &[u32; 2048],
    words: &[[u8; 2]],
    xor_mask: u8,
    rans_l: u32,
    out: *mut u8,
    nbytes: usize,
) -> Option<usize> {
    static BW8: [u8; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
    let mut svecs: [uint32x4_t; 8] = [
        // SAFETY: `states` holds 32 `u32` lanes.
        unsafe { vld1q_u32(states.as_ptr()) },
        // SAFETY: `states` holds 32 `u32` lanes.
        unsafe { vld1q_u32(states.as_ptr().add(4)) },
        // SAFETY: `states` holds 32 `u32` lanes.
        unsafe { vld1q_u32(states.as_ptr().add(8)) },
        // SAFETY: `states` holds 32 `u32` lanes.
        unsafe { vld1q_u32(states.as_ptr().add(12)) },
        // SAFETY: `states` holds 32 `u32` lanes.
        unsafe { vld1q_u32(states.as_ptr().add(16)) },
        // SAFETY: `states` holds 32 `u32` lanes.
        unsafe { vld1q_u32(states.as_ptr().add(20)) },
        // SAFETY: `states` holds 32 `u32` lanes.
        unsafe { vld1q_u32(states.as_ptr().add(24)) },
        // SAFETY: `states` holds 32 `u32` lanes.
        unsafe { vld1q_u32(states.as_ptr().add(28)) },
    ];
    let low11 = vdupq_n_u32(0x7FF);
    let l_vec = vdupq_n_u32(rans_l);
    let flip8 = vdup_n_u8(xor_mask);
    // SAFETY: `BW8` holds 8 bytes.
    let bw8 = unsafe { vld1_u8(BW8.as_ptr()) };
    let words_len = words.len();
    let words_ptr = words.as_ptr().cast::<u8>();
    let tab_ptr = table.as_ptr();

    let mut word_pos = 0usize;
    let mut stripe_base = 0usize;
    while stripe_base < nbytes {
        for grp in 0..4usize {
            let base = stripe_base + grp * 8;
            let s0 = svecs[grp * 2];
            let s1 = svecs[grp * 2 + 1];

            let mut idx0 = [0u32; 4];
            let mut idx1 = [0u32; 4];
            // SAFETY: `idx0` and `idx1` hold 4 `u32`s each.
            unsafe {
                vst1q_u32(idx0.as_mut_ptr(), vandq_u32(s0, low11));
                vst1q_u32(idx1.as_mut_ptr(), vandq_u32(s1, low11));
            }
            // SAFETY: `idx0` and `idx1` entries are masked to `0..2048` (`table.len() == 2048`).
            let (slot0, slot1) = unsafe {
                let p0 = [
                    *tab_ptr.add(idx0[0] as usize),
                    *tab_ptr.add(idx0[1] as usize),
                    *tab_ptr.add(idx0[2] as usize),
                    *tab_ptr.add(idx0[3] as usize),
                ];
                let p1 = [
                    *tab_ptr.add(idx1[0] as usize),
                    *tab_ptr.add(idx1[1] as usize),
                    *tab_ptr.add(idx1[2] as usize),
                    *tab_ptr.add(idx1[3] as usize),
                ];
                (vld1q_u32(p0.as_ptr()), vld1q_u32(p1.as_ptr()))
            };

            let u16_8 = vcombine_u16(vmovn_u32(slot0), vmovn_u32(slot1));
            let bytes8 = veor_u8(vmovn_u16(u16_8), flip8);
            if base + 8 <= nbytes {
                // SAFETY: `base + 8 <= nbytes`, and `out` is valid for `nbytes` writes.
                unsafe { vst1_u8(out.add(base), bytes8) };
            } else if base < nbytes {
                let mut tmp = [0u8; 8];
                // SAFETY: `tmp` holds 8 bytes, and `base + j < nbytes`.
                unsafe {
                    vst1_u8(tmp.as_mut_ptr(), bytes8);
                    let valid = nbytes - base;
                    for (j, &byte) in tmp[..valid].iter().enumerate() {
                        *out.add(base + j) = byte;
                    }
                }
            }

            let next0 = vmlaq_u32(
                vandq_u32(vshrq_n_u32::<8>(slot0), low11),
                vshrq_n_u32::<19>(slot0),
                vshrq_n_u32::<11>(s0),
            );
            let next1 = vmlaq_u32(
                vandq_u32(vshrq_n_u32::<8>(slot1), low11),
                vshrq_n_u32::<19>(slot1),
                vshrq_n_u32::<11>(s1),
            );

            let need0 = vcltq_u32(next0, l_vec);
            let need1 = vcltq_u32(next1, l_vec);
            let need_u16 = vuzp2q_u16(vreinterpretq_u16_u32(need0), vreinterpretq_u16_u32(need1));
            let need_u8 = vget_low_u8(vuzp2q_u8(
                vreinterpretq_u8_u16(need_u16),
                vreinterpretq_u8_u16(need_u16),
            ));
            let mask8 = usize::from(vaddv_u8(vand_u8(need_u8, bw8)));

            if mask8 == 0 {
                svecs[grp * 2] = next0;
                svecs[grp * 2 + 1] = next1;
            } else if word_pos + 8 <= words_len {
                // SAFETY: `word_pos + 8 <= words_len` (`16` readable bytes) and `mask8 < 256`.
                let (raw16, shuf) = unsafe {
                    (
                        vld1q_u8(words_ptr.add(word_pos * 2)),
                        vld1q_u8(RANS_EXPAND_U16_TAB.0[mask8].as_ptr()),
                    )
                };
                let exp_u16 = vreinterpretq_u16_u8(vqtbl1q_u8(raw16, shuf));
                let w0 = vmovl_u16(vget_low_u16(exp_u16));
                let w1 = vmovl_u16(vget_high_u16(exp_u16));
                svecs[grp * 2] = vbslq_u32(need0, vorrq_u32(vshlq_n_u32::<16>(next0), w0), next0);
                svecs[grp * 2 + 1] =
                    vbslq_u32(need1, vorrq_u32(vshlq_n_u32::<16>(next1), w1), next1);
                word_pos += usize::from(POPCNT8[mask8]);
            } else {
                let need_cnt = usize::from(POPCNT8[mask8]);
                if word_pos + need_cnt > words_len {
                    return None;
                }
                let mut raw_tail = [0u8; 16];
                let avail_bytes = (words_len - word_pos) * 2;
                // SAFETY: `avail_bytes <= 16` and `words_ptr` has `avail_bytes` remaining.
                let (raw16, shuf) = unsafe {
                    core::ptr::copy_nonoverlapping(
                        words_ptr.add(word_pos * 2),
                        raw_tail.as_mut_ptr(),
                        avail_bytes,
                    );
                    (
                        vld1q_u8(raw_tail.as_ptr()),
                        vld1q_u8(RANS_EXPAND_U16_TAB.0[mask8].as_ptr()),
                    )
                };
                let exp_u16 = vreinterpretq_u16_u8(vqtbl1q_u8(raw16, shuf));
                let w0 = vmovl_u16(vget_low_u16(exp_u16));
                let w1 = vmovl_u16(vget_high_u16(exp_u16));
                svecs[grp * 2] = vbslq_u32(need0, vorrq_u32(vshlq_n_u32::<16>(next0), w0), next0);
                svecs[grp * 2 + 1] =
                    vbslq_u32(need1, vorrq_u32(vshlq_n_u32::<16>(next1), w1), next1);
                word_pos += need_cnt;
            }
        }
        stripe_base += 32;
    }

    for (g, &sv) in svecs.iter().enumerate() {
        // SAFETY: `states` holds 32 `u32` lanes.
        unsafe { vst1q_u32(states.as_mut_ptr().add(g * 4), sv) };
    }
    Some(word_pos)
}

#[target_feature(enable = "neon")]
#[inline]
#[expect(clippy::too_many_arguments)]
unsafe fn rans_encode_step8_neon(
    st0: &mut uint32x4_t,
    st1: &mut uint32x4_t,
    bytes8: u64,
    t: &super::RansEncTables,
    z_xmax: uint32x4_t,
    z_freq: uint32x4_t,
    z_cum: uint32x4_t,
    z_recip: uint32x2_t,
    z_rsh: int64x2_t,
    weights8: uint8x8_t,
    out_u8: *mut u8,
) -> usize {
    if bytes8 == 0 {
        let emit0 = vcgeq_u32(*st0, z_xmax);
        let emit1 = vcgeq_u32(*st1, z_xmax);
        let emit_u16 = vuzp2q_u16(vreinterpretq_u16_u32(emit0), vreinterpretq_u16_u32(emit1));
        let emit_u8 = vget_low_u8(vuzp2q_u8(
            vreinterpretq_u8_u16(emit_u16),
            vreinterpretq_u8_u16(emit_u16),
        ));
        let mask8 = vaddv_u8(vand_u8(emit_u8, weights8)) as usize;
        if mask8 != 0 {
            let low_u16 = vuzp1q_u16(vreinterpretq_u16_u32(*st0), vreinterpretq_u16_u32(*st1));
            // SAFETY: `mask8 < 256` and caller reserved 8-word (`16`-byte) overhang at `out_u8`.
            unsafe {
                let shuf = vld1q_u8(RANS_COMPRESS_REV_U16_TAB.0[mask8].as_ptr());
                vst1q_u8(out_u8, vqtbl1q_u8(vreinterpretq_u8_u16(low_u16), shuf));
            }
        }
        let s0 = vbslq_u32(emit0, vshrq_n_u32::<16>(*st0), *st0);
        let s1 = vbslq_u32(emit1, vshrq_n_u32::<16>(*st1), *st1);
        let q0_lo = vshlq_u64(vmull_u32(vget_low_u32(s0), z_recip), z_rsh);
        let q0_hi = vshlq_u64(vmull_u32(vget_high_u32(s0), z_recip), z_rsh);
        let q1_lo = vshlq_u64(vmull_u32(vget_low_u32(s1), z_recip), z_rsh);
        let q1_hi = vshlq_u64(vmull_u32(vget_high_u32(s1), z_recip), z_rsh);
        let q0 = vcombine_u32(vmovn_u64(q0_lo), vmovn_u64(q0_hi));
        let q1 = vcombine_u32(vmovn_u64(q1_lo), vmovn_u64(q1_hi));
        let rem0 = vmlsq_u32(s0, q0, z_freq);
        let rem1 = vmlsq_u32(s1, q1, z_freq);
        *st0 = vaddq_u32(vaddq_u32(vshlq_n_u32::<11>(q0), z_cum), rem0);
        *st1 = vaddq_u32(vaddq_u32(vshlq_n_u32::<11>(q1), z_cum), rem1);
        return usize::from(POPCNT8[mask8]);
    }

    let b = bytes8.to_le_bytes();
    let i0 = usize::from(b[0]);
    let i1 = usize::from(b[1]);
    let i2 = usize::from(b[2]);
    let i3 = usize::from(b[3]);
    let i4 = usize::from(b[4]);
    let i5 = usize::from(b[5]);
    let i6 = usize::from(b[6]);
    let i7 = usize::from(b[7]);

    let mut xm0 = vdupq_n_u32(0);
    xm0 = vsetq_lane_u32::<0>(t.x_max[i0], xm0);
    xm0 = vsetq_lane_u32::<1>(t.x_max[i1], xm0);
    xm0 = vsetq_lane_u32::<2>(t.x_max[i2], xm0);
    xm0 = vsetq_lane_u32::<3>(t.x_max[i3], xm0);
    let mut xm1 = vdupq_n_u32(0);
    xm1 = vsetq_lane_u32::<0>(t.x_max[i4], xm1);
    xm1 = vsetq_lane_u32::<1>(t.x_max[i5], xm1);
    xm1 = vsetq_lane_u32::<2>(t.x_max[i6], xm1);
    xm1 = vsetq_lane_u32::<3>(t.x_max[i7], xm1);

    let emit0 = vcgeq_u32(*st0, xm0);
    let emit1 = vcgeq_u32(*st1, xm1);
    let emit_u16 = vuzp2q_u16(vreinterpretq_u16_u32(emit0), vreinterpretq_u16_u32(emit1));
    let emit_u8 = vget_low_u8(vuzp2q_u8(
        vreinterpretq_u8_u16(emit_u16),
        vreinterpretq_u8_u16(emit_u16),
    ));
    let mask8 = vaddv_u8(vand_u8(emit_u8, weights8)) as usize;
    if mask8 != 0 {
        let low_u16 = vuzp1q_u16(vreinterpretq_u16_u32(*st0), vreinterpretq_u16_u32(*st1));
        // SAFETY: `mask8 < 256` and caller reserved 8-word (`16`-byte) overhang at `out_u8`.
        unsafe {
            let shuf = vld1q_u8(RANS_COMPRESS_REV_U16_TAB.0[mask8].as_ptr());
            vst1q_u8(out_u8, vqtbl1q_u8(vreinterpretq_u8_u16(low_u16), shuf));
        }
    }
    let s0 = vbslq_u32(emit0, vshrq_n_u32::<16>(*st0), *st0);
    let s1 = vbslq_u32(emit1, vshrq_n_u32::<16>(*st1), *st1);

    let mut r0 = vdupq_n_u32(0);
    r0 = vsetq_lane_u32::<0>(t.recip32[i0], r0);
    r0 = vsetq_lane_u32::<1>(t.recip32[i1], r0);
    r0 = vsetq_lane_u32::<2>(t.recip32[i2], r0);
    r0 = vsetq_lane_u32::<3>(t.recip32[i3], r0);
    let mut r1 = vdupq_n_u32(0);
    r1 = vsetq_lane_u32::<0>(t.recip32[i4], r1);
    r1 = vsetq_lane_u32::<1>(t.recip32[i5], r1);
    r1 = vsetq_lane_u32::<2>(t.recip32[i6], r1);
    r1 = vsetq_lane_u32::<3>(t.recip32[i7], r1);

    let sh0_lo = vsetq_lane_s64::<1>(t.neg_rshift[i1], vdupq_n_s64(t.neg_rshift[i0]));
    let sh0_hi = vsetq_lane_s64::<1>(t.neg_rshift[i3], vdupq_n_s64(t.neg_rshift[i2]));
    let sh1_lo = vsetq_lane_s64::<1>(t.neg_rshift[i5], vdupq_n_s64(t.neg_rshift[i4]));
    let sh1_hi = vsetq_lane_s64::<1>(t.neg_rshift[i7], vdupq_n_s64(t.neg_rshift[i6]));

    let q0_lo = vshlq_u64(vmull_u32(vget_low_u32(s0), vget_low_u32(r0)), sh0_lo);
    let q0_hi = vshlq_u64(vmull_u32(vget_high_u32(s0), vget_high_u32(r0)), sh0_hi);
    let q1_lo = vshlq_u64(vmull_u32(vget_low_u32(s1), vget_low_u32(r1)), sh1_lo);
    let q1_hi = vshlq_u64(vmull_u32(vget_high_u32(s1), vget_high_u32(r1)), sh1_hi);
    let q0 = vcombine_u32(vmovn_u64(q0_lo), vmovn_u64(q0_hi));
    let q1 = vcombine_u32(vmovn_u64(q1_lo), vmovn_u64(q1_hi));

    let mut f0 = vdupq_n_u32(0);
    f0 = vsetq_lane_u32::<0>(t.freq[i0], f0);
    f0 = vsetq_lane_u32::<1>(t.freq[i1], f0);
    f0 = vsetq_lane_u32::<2>(t.freq[i2], f0);
    f0 = vsetq_lane_u32::<3>(t.freq[i3], f0);
    let mut f1 = vdupq_n_u32(0);
    f1 = vsetq_lane_u32::<0>(t.freq[i4], f1);
    f1 = vsetq_lane_u32::<1>(t.freq[i5], f1);
    f1 = vsetq_lane_u32::<2>(t.freq[i6], f1);
    f1 = vsetq_lane_u32::<3>(t.freq[i7], f1);

    let mut c0 = vdupq_n_u32(0);
    c0 = vsetq_lane_u32::<0>(t.cumfreq[i0], c0);
    c0 = vsetq_lane_u32::<1>(t.cumfreq[i1], c0);
    c0 = vsetq_lane_u32::<2>(t.cumfreq[i2], c0);
    c0 = vsetq_lane_u32::<3>(t.cumfreq[i3], c0);
    let mut c1 = vdupq_n_u32(0);
    c1 = vsetq_lane_u32::<0>(t.cumfreq[i4], c1);
    c1 = vsetq_lane_u32::<1>(t.cumfreq[i5], c1);
    c1 = vsetq_lane_u32::<2>(t.cumfreq[i6], c1);
    c1 = vsetq_lane_u32::<3>(t.cumfreq[i7], c1);

    let rem0 = vmlsq_u32(s0, q0, f0);
    let rem1 = vmlsq_u32(s1, q1, f1);
    *st0 = vaddq_u32(vaddq_u32(vshlq_n_u32::<11>(q0), c0), rem0);
    *st1 = vaddq_u32(vaddq_u32(vshlq_n_u32::<11>(q1), c1), rem1);
    usize::from(POPCNT8[mask8])
}

/// 32-lane NEON static byte-rANS encoder with zero-byte fast path and branchless `vqtbl1q`
/// reverse word compression. `out` must have room for `n_stripes * 32 + 8` `u16`s.
#[target_feature(enable = "neon")]
pub(super) unsafe fn encode_byte_rans_neon(
    bm: &[u8],
    flip: u8,
    tail_mask: u8,
    t: &super::RansEncTables,
    states: &mut [u32; 32],
    out: *mut u16,
) -> usize {
    let nbytes = bm.len();
    let n_stripes = nbytes.div_ceil(32);
    let mut sv = [vdupq_n_u32(0); 8];
    for (g, slot) in sv.iter_mut().enumerate() {
        // SAFETY: `states` holds 32 `u32` lanes.
        *slot = unsafe { vld1q_u32(states.as_ptr().add(g * 4)) };
    }

    let z_xmax = vdupq_n_u32(t.x_max[0]);
    let z_freq = vdupq_n_u32(t.freq[0]);
    let z_cum = vdupq_n_u32(t.cumfreq[0]);
    let z_recip = vdup_n_u32(t.recip32[0]);
    let z_rsh = vdupq_n_s64(t.neg_rshift[0]);
    // SAFETY: `BIT_WEIGHTS_16` holds 16 bytes.
    let weights8 = unsafe { vld1_u8(BIT_WEIGHTS_16.as_ptr()) };
    let vflip = vdupq_n_u8(flip);
    let out_u8 = out.cast::<u8>();

    let mut written = 0usize;
    let bm_ptr = bm.as_ptr();

    for stripe in (0..n_stripes).rev() {
        let base = stripe * 32;
        let (w0, w1, w2, w3) = if base + 32 <= nbytes && (base + 32 < nbytes || tail_mask == 0xFF) {
            // SAFETY: `base + 32 <= nbytes`.
            let (v0, v1) = unsafe {
                (
                    veorq_u8(vld1q_u8(bm_ptr.add(base)), vflip),
                    veorq_u8(vld1q_u8(bm_ptr.add(base + 16)), vflip),
                )
            };
            let q0 = vreinterpretq_u64_u32(vreinterpretq_u32_u8(v0));
            let q1 = vreinterpretq_u64_u32(vreinterpretq_u32_u8(v1));
            (
                vgetq_lane_u64::<0>(q0),
                vgetq_lane_u64::<1>(q0),
                vgetq_lane_u64::<0>(q1),
                vgetq_lane_u64::<1>(q1),
            )
        } else {
            let mut sb = [0u8; 32];
            let end = (base + 32).min(nbytes);
            for (d, &b) in sb.iter_mut().zip(&bm[base..end]) {
                *d = b ^ flip;
            }
            if end == nbytes {
                sb[nbytes - 1 - base] &= tail_mask;
            }
            (
                u64::from_le_bytes([sb[0], sb[1], sb[2], sb[3], sb[4], sb[5], sb[6], sb[7]]),
                u64::from_le_bytes([sb[8], sb[9], sb[10], sb[11], sb[12], sb[13], sb[14], sb[15]]),
                u64::from_le_bytes([
                    sb[16], sb[17], sb[18], sb[19], sb[20], sb[21], sb[22], sb[23],
                ]),
                u64::from_le_bytes([
                    sb[24], sb[25], sb[26], sb[27], sb[28], sb[29], sb[30], sb[31],
                ]),
            )
        };

        // SAFETY: Caller reserved `n_stripes * 32 + 8` `u16`s, and each step writes at most 8 `u16`s.
        unsafe {
            let (s6, s7) = sv.split_at_mut(7);
            written += rans_encode_step8_neon(
                &mut s6[6],
                &mut s7[0],
                w3,
                t,
                z_xmax,
                z_freq,
                z_cum,
                z_recip,
                z_rsh,
                weights8,
                out_u8.add(written * 2),
            );
            let (s4, s5) = sv.split_at_mut(5);
            written += rans_encode_step8_neon(
                &mut s4[4],
                &mut s5[0],
                w2,
                t,
                z_xmax,
                z_freq,
                z_cum,
                z_recip,
                z_rsh,
                weights8,
                out_u8.add(written * 2),
            );
            let (s2, s3) = sv.split_at_mut(3);
            written += rans_encode_step8_neon(
                &mut s2[2],
                &mut s3[0],
                w1,
                t,
                z_xmax,
                z_freq,
                z_cum,
                z_recip,
                z_rsh,
                weights8,
                out_u8.add(written * 2),
            );
            let (s0, s1) = sv.split_at_mut(1);
            written += rans_encode_step8_neon(
                &mut s0[0],
                &mut s1[0],
                w0,
                t,
                z_xmax,
                z_freq,
                z_cum,
                z_recip,
                z_rsh,
                weights8,
                out_u8.add(written * 2),
            );
        }
    }

    for (g, &slot) in sv.iter().enumerate() {
        // SAFETY: `states` holds 32 `u32` lanes.
        unsafe { vst1q_u32(states.as_mut_ptr().add(g * 4), slot) };
    }
    written
}
