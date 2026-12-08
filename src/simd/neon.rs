// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! `aarch64` NEON SIMD decode and encode kernels for `pivco`.

use super::RansEncSlot16;
use core::arch::aarch64::float32x4_t;
use core::arch::aarch64::int32x4_t;
use core::arch::aarch64::uint8x8_t;
use core::arch::aarch64::uint8x16_t;
use core::arch::aarch64::uint8x16x2_t;
use core::arch::aarch64::uint8x16x4_t;
use core::arch::aarch64::uint16x4_t;
use core::arch::aarch64::uint32x4_t;
#[cfg(target_endian = "little")]
use core::arch::aarch64::uint64x2_t;
use core::arch::aarch64::vabdq_s8;
use core::arch::aarch64::vaddlvq_u16;
use core::arch::aarch64::vaddq_f32;
use core::arch::aarch64::vaddq_u8;
use core::arch::aarch64::vaddq_u16;
use core::arch::aarch64::vaddq_u32;
use core::arch::aarch64::vaddv_u8;
#[cfg(target_endian = "little")]
use core::arch::aarch64::vaddvq_u8;
use core::arch::aarch64::vaddw_u8;
use core::arch::aarch64::vand_u8;
use core::arch::aarch64::vandq_u8;
use core::arch::aarch64::vandq_u16;
use core::arch::aarch64::vandq_u32;
use core::arch::aarch64::vbicq_u8;
use core::arch::aarch64::vbsl_u16;
use core::arch::aarch64::vbslq_f32;
use core::arch::aarch64::vbslq_u8;
#[cfg(target_endian = "big")]
use core::arch::aarch64::vbslq_u16;
use core::arch::aarch64::vbslq_u32;
use core::arch::aarch64::vceq_u8;
use core::arch::aarch64::vceqq_u8;
use core::arch::aarch64::vcgeq_u8;
use core::arch::aarch64::vcgeq_u32;
use core::arch::aarch64::vcgtq_f32;
use core::arch::aarch64::vcltq_f32;
use core::arch::aarch64::vcltq_u32;
use core::arch::aarch64::vcnt_u8;
use core::arch::aarch64::vcntq_u8;
use core::arch::aarch64::vcombine_u8;
#[cfg(target_endian = "big")]
use core::arch::aarch64::vcombine_u16;
use core::arch::aarch64::vcombine_u32;
use core::arch::aarch64::vdup_n_u8;
use core::arch::aarch64::vdup_n_u16;
use core::arch::aarch64::vdupq_n_f32;
use core::arch::aarch64::vdupq_n_u8;
use core::arch::aarch64::vdupq_n_u16;
use core::arch::aarch64::vdupq_n_u32;
use core::arch::aarch64::vdupq_n_u64;
use core::arch::aarch64::veorq_u8;
use core::arch::aarch64::vext_u16;
use core::arch::aarch64::vextq_f32;
use core::arch::aarch64::vextq_u16;
use core::arch::aarch64::vextq_u32;
use core::arch::aarch64::vfmaq_f32;
use core::arch::aarch64::vget_high_u8;
use core::arch::aarch64::vget_lane_u64;
use core::arch::aarch64::vget_low_s32;
use core::arch::aarch64::vget_low_u8;
use core::arch::aarch64::vget_low_u32;
use core::arch::aarch64::vgetq_lane_u16;
use core::arch::aarch64::vgetq_lane_u32;
use core::arch::aarch64::vgetq_lane_u64;
use core::arch::aarch64::vld1_dup_u32;
use core::arch::aarch64::vld1_lane_u32;
use core::arch::aarch64::vld1_u8;
use core::arch::aarch64::vld1_u16;
use core::arch::aarch64::vld1q_f32;
use core::arch::aarch64::vld1q_s8;
use core::arch::aarch64::vld1q_s16;
use core::arch::aarch64::vld1q_s32;
use core::arch::aarch64::vld1q_u8;
use core::arch::aarch64::vld1q_u16;
use core::arch::aarch64::vld1q_u32;
use core::arch::aarch64::vmaxq_u8;
use core::arch::aarch64::vmaxvq_u8;
use core::arch::aarch64::vmlaq_u32;
use core::arch::aarch64::vmlsq_u32;
use core::arch::aarch64::vmovl_high_s32;
use core::arch::aarch64::vmovl_s32;
use core::arch::aarch64::vmovn_u16;
use core::arch::aarch64::vmovn_u32;
use core::arch::aarch64::vmull_high_u32;
use core::arch::aarch64::vmull_u32;
use core::arch::aarch64::vmulq_f32;
use core::arch::aarch64::vmvn_u8;
#[cfg(target_endian = "little")]
use core::arch::aarch64::vmvnq_u8;
use core::arch::aarch64::vorr_u16;
use core::arch::aarch64::vorrq_u8;
#[cfg(target_endian = "big")]
use core::arch::aarch64::vorrq_u16;
use core::arch::aarch64::vorrq_u32;
use core::arch::aarch64::vpadalq_u8;
use core::arch::aarch64::vpaddlq_u8;
use core::arch::aarch64::vpaddq_u8;
use core::arch::aarch64::vqtbl1q_u8;
use core::arch::aarch64::vqtbl2_u8;
use core::arch::aarch64::vqtbl2q_u8;
use core::arch::aarch64::vqtbl4_u8;
use core::arch::aarch64::vqtbl4q_u8;
use core::arch::aarch64::vqtbx4q_u8;
use core::arch::aarch64::vreinterpret_u64_u8;
use core::arch::aarch64::vreinterpretq_s32_u64;
use core::arch::aarch64::vreinterpretq_u8_s8;
use core::arch::aarch64::vreinterpretq_u8_u16;
use core::arch::aarch64::vreinterpretq_u8_u32;
use core::arch::aarch64::vreinterpretq_u8_u64;
use core::arch::aarch64::vreinterpretq_u16_u8;
use core::arch::aarch64::vreinterpretq_u16_u32;
use core::arch::aarch64::vreinterpretq_u32_u8;
use core::arch::aarch64::vreinterpretq_u32_u16;
use core::arch::aarch64::vreinterpretq_u32_u64;
#[cfg(target_endian = "little")]
use core::arch::aarch64::vreinterpretq_u64_u8;
use core::arch::aarch64::vreinterpretq_u64_u32;
use core::arch::aarch64::vrev64q_u16;
use core::arch::aarch64::vrev64q_u32;
use core::arch::aarch64::vsetq_lane_u8;
use core::arch::aarch64::vsetq_lane_u16;
use core::arch::aarch64::vsetq_lane_u32;
use core::arch::aarch64::vsetq_lane_u64;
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
#[cfg(target_endian = "big")]
use core::arch::aarch64::vst1q_u16;
use core::arch::aarch64::vst1q_u32;
use core::arch::aarch64::vst2q_u8;
use core::arch::aarch64::vst4q_u8;
use core::arch::aarch64::vsubq_u8;
use core::arch::aarch64::vtbl1_u8;
use core::arch::aarch64::vtrn1q_u32;
use core::arch::aarch64::vtrn2q_u32;
use core::arch::aarch64::vtstq_u8;
use core::arch::aarch64::vuzp1q_u8;
use core::arch::aarch64::vuzp1q_u16;
use core::arch::aarch64::vuzp1q_u32;
use core::arch::aarch64::vzip1q_u8;
use core::arch::aarch64::vzip1q_u64;
use core::arch::aarch64::vzip2q_u8;
use core::arch::aarch64::vzip2q_u64;

use super::AlignedU8Table16;
use super::AlignedU8Table32;
use super::COMPRESS_LEFT_TAB;
use super::COMPRESS_RIGHT_TAB;
use super::G_MERGE_SHUF0;
use super::G_MERGE_SHUF1;
use super::P16REV_TABA;
use super::P16REV_TABB0;
use super::POPCNT8;
use super::merge_cst_side_tail_raw;
use super::merge_vec_vec_tail_raw;
use super::unpack_flat_tail_scalar;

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
unsafe fn merge_vec_vec_neon_64b(
    o_ptr: *mut u8,
    l_ptr: *const u8,
    r_ptr: *const u8,
    mask: u64,
    pfx: u64,
) {
    let p0 = ((pfx >> 8) & 0xFF) as usize;
    let p1 = ((pfx >> 24) & 0xFF) as usize;
    let p2 = ((pfx >> 40) & 0xFF) as usize;
    unsafe {
        merge_neon_16b(o_ptr, l_ptr, r_ptr, mask as usize);
        merge_neon_16b(
            o_ptr.add(16),
            l_ptr.add(16 - p0),
            r_ptr.add(p0),
            (mask >> 16) as usize,
        );
        merge_neon_16b(
            o_ptr.add(32),
            l_ptr.add(32 - p1),
            r_ptr.add(p1),
            (mask >> 32) as usize,
        );
        merge_neon_16b(
            o_ptr.add(48),
            l_ptr.add(48 - p2),
            r_ptr.add(p2),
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

/// Fallback `merge_vec_vec_neon` when `l_len < k + 16 || r_len < k + 16` (final block or tight
/// caller buffer). Kept out-of-line so the common unchecked fast path uses minimal callee-saved
/// registers.
#[cold]
#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn merge_vec_vec_neon_checked(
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
        loop {
            let p3 = (pfx >> 56) as usize;
            if lc + (64 - p3) + 16 > l_len || rc + p3 + 16 > r_len {
                break;
            }
            unsafe {
                merge_vec_vec_neon_64b(out_ptr.add(idx), l_base.add(lc), r_base.add(rc), mask, pfx);
            }
            rc += p3;
            lc += 64 - p3;
            idx += 64;
            if idx + 64 > k {
                break;
            }
            (mask, pfx) = unsafe { load_mask_and_pfx::<false>(bm_ptr.add(idx >> 3)) };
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

/// Keep two prefetched masks and their byte counts in vector registers. Extract each
/// group only when it is consumed, so the four-group pipeline needs fewer live GPRs.
#[cfg(target_endian = "little")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn load_mask_counts_pair(bm: *const u8) -> (uint64x2_t, uint64x2_t) {
    let raw: uint8x16_t;
    // SAFETY: The caller provides 16 readable bitmap bytes.
    unsafe {
        core::arch::asm!(
            "ldr {raw:q}, [{ptr}]",
            raw = out(vreg) raw,
            ptr = in(reg) bm,
            options(readonly, nostack, preserves_flags),
        );
    }
    let counts = vreinterpretq_u64_u8(vcntq_u8(raw));
    (vreinterpretq_u64_u8(raw), counts)
}

#[cfg(target_endian = "little")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn mask_prefix_from_pair<const LANE: usize>(
    masks: uint64x2_t,
    counts: uint64x2_t,
) -> (u64, u64) {
    let mask: u64;
    let pfx: u64;
    // SAFETY: Callers select lane 0 or 1 from a pair returned by load_mask_counts_pair.
    // Its byte counts sum to at most 64, so multiplication forms byte prefixes without
    // carries. Early outputs must not alias the still-live multiplier input.
    unsafe {
        core::arch::asm!(
            "umov {mask}, {masks:v}.d[{lane}]",
            "umov {pfx}, {counts:v}.d[{lane}]",
            "mul {pfx}, {pfx}, {ones}",
            mask = out(reg) mask,
            pfx = out(reg) pfx,
            masks = in(vreg) masks,
            counts = in(vreg) counts,
            lane = const LANE,
            ones = in(reg) 0x0101_0101_0101_0101u64,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    (mask.to_le(), pfx)
}

/// NEON `SABD` two-table merge with a four-group pipeline for fully padded little-endian
/// inputs. Tight inputs retain the checked 64-byte loop and scalar tail.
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
    if l_len < k + 16 || r_len < k + 16 {
        return unsafe { merge_vec_vec_neon_checked(bm, k, l_base, l_len, r_base, r_len, out_ptr) };
    }

    // Unchecked fast path: `lc <= idx <= k` and `rc <= idx <= k`, so `+ 16` stays inside
    // `l_len` and `r_len` for every 64B, 16B, and 8B step without any loop-carried bounds check.
    let bm_ptr = bm.as_ptr();
    let mut l_ptr = l_base;
    let mut r_ptr = r_base;
    let mut o_ptr = out_ptr;
    let mut idx = 0usize;

    #[cfg(target_endian = "little")]
    macro_rules! consume_pair {
        ($masks:expr, $counts:expr) => {{
            let (mask, pfx) = unsafe { mask_prefix_from_pair::<0>($masks, $counts) };
            unsafe { merge_vec_vec_neon_64b(o_ptr, l_ptr, r_ptr, mask, pfx) };
            let pop = (pfx >> 56) as usize;
            r_ptr = unsafe { r_ptr.add(pop) };
            l_ptr = unsafe { l_ptr.add(64 - pop) };
            o_ptr = unsafe { o_ptr.add(64) };
            let (mask, pfx) = unsafe { mask_prefix_from_pair::<1>($masks, $counts) };
            unsafe { merge_vec_vec_neon_64b(o_ptr, l_ptr, r_ptr, mask, pfx) };
            let pop = (pfx >> 56) as usize;
            r_ptr = unsafe { r_ptr.add(pop) };
            l_ptr = unsafe { l_ptr.add(64 - pop) };
            o_ptr = unsafe { o_ptr.add(64) };
        }};
    }
    // Keep a full 256-output batch of masks/counts ahead of the merge loads. Consume
    // groups in output order so an in-place source is loaded before it is overwritten.
    #[cfg(target_endian = "little")]
    if k >= 256 {
        let (mut masks_ab, mut counts_ab) = unsafe { load_mask_counts_pair(bm_ptr) };
        let (mut masks_cd, mut counts_cd) = unsafe { load_mask_counts_pair(bm_ptr.add(16)) };
        while idx + 512 <= k {
            let (next_ab, next_counts_ab) =
                unsafe { load_mask_counts_pair(bm_ptr.add((idx + 256) >> 3)) };
            let (next_cd, next_counts_cd) =
                unsafe { load_mask_counts_pair(bm_ptr.add((idx + 384) >> 3)) };
            consume_pair!(masks_ab, counts_ab);
            consume_pair!(masks_cd, counts_cd);
            idx += 256;
            masks_ab = next_ab;
            counts_ab = next_counts_ab;
            masks_cd = next_cd;
            counts_cd = next_counts_cd;
        }
        consume_pair!(masks_ab, counts_ab);
        consume_pair!(masks_cd, counts_cd);
        idx += 256;
    }

    if idx + 64 <= k {
        let (mut mask, mut pfx) = unsafe { load_mask_and_pfx::<false>(bm_ptr.add(idx >> 3)) };
        let mut bm_cur = unsafe { bm_ptr.add(idx >> 3) };
        if idx + 128 <= k {
            let end_128 = unsafe { out_ptr.add(k - 128) };
            while o_ptr <= end_128 {
                bm_cur = unsafe { bm_cur.add(8) };
                let (next_mask, next_pfx) = unsafe { load_mask_and_pfx::<false>(bm_cur) };
                unsafe { merge_vec_vec_neon_64b(o_ptr, l_ptr, r_ptr, mask, pfx) };
                let p3 = (pfx >> 56) as usize;
                r_ptr = unsafe { r_ptr.add(p3) };
                l_ptr = unsafe { l_ptr.add(64 - p3) };
                o_ptr = unsafe { o_ptr.add(64) };
                mask = next_mask;
                pfx = next_pfx;
            }
        }
        unsafe { merge_vec_vec_neon_64b(o_ptr, l_ptr, r_ptr, mask, pfx) };
        let p3 = (pfx >> 56) as usize;
        r_ptr = unsafe { r_ptr.add(p3) };
        l_ptr = unsafe { l_ptr.add(64 - p3) };
        o_ptr = unsafe { o_ptr.add(64) };
        idx = unsafe { o_ptr.offset_from(out_ptr) as usize };
    }

    while idx + 16 <= k {
        let m16 = unsafe { bm_ptr.add(idx >> 3).cast::<u16>().read_unaligned() }.to_le() as usize;
        unsafe { merge_neon_16b(o_ptr, l_ptr, r_ptr, m16) };
        let pop = usize::from(POPCNT8[m16 & 0xFF]) + usize::from(POPCNT8[m16 >> 8]);
        r_ptr = unsafe { r_ptr.add(pop) };
        l_ptr = unsafe { l_ptr.add(16 - pop) };
        o_ptr = unsafe { o_ptr.add(16) };
        idx += 16;
    }
    if idx + 8 <= k {
        let m8 = usize::from(unsafe { *bm_ptr.add(idx >> 3) });
        unsafe { merge_neon_8b_lo(o_ptr, l_ptr, r_ptr, m8) };
        let pop = usize::from(POPCNT8[m8]);
        r_ptr = unsafe { r_ptr.add(pop) };
        l_ptr = unsafe { l_ptr.add(8 - pop) };
        idx += 8;
    }
    let lc = unsafe { l_ptr.offset_from(l_base) as usize };
    let rc = unsafe { r_ptr.offset_from(r_base) as usize };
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
    o_ptr: *mut u8,
    v_ptr: *const u8,
    cst_vec: uint8x16_t,
    mask: u64,
    pfx: u64,
) {
    let p0 = ((pfx >> 8) & 0xFF) as usize;
    let p1 = ((pfx >> 24) & 0xFF) as usize;
    let p2 = ((pfx >> 40) & 0xFF) as usize;
    unsafe {
        merge_cst_16b(o_ptr, v_ptr, cst_vec, mask as usize);
        merge_cst_16b(o_ptr.add(16), v_ptr.add(p0), cst_vec, (mask >> 16) as usize);
        merge_cst_16b(o_ptr.add(32), v_ptr.add(p1), cst_vec, (mask >> 32) as usize);
        merge_cst_16b(o_ptr.add(48), v_ptr.add(p2), cst_vec, (mask >> 48) as usize);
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

/// Fallback `merge_cst_side_neon` when `v_len < k + 16`. Kept out-of-line to keep the fast path
/// register footprint minimal.
#[cold]
#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn merge_cst_side_neon_checked<const INVERT: bool>(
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
        loop {
            let p3 = (pfx >> 56) as usize;
            if vc + p3 + 16 > v_len {
                break;
            }
            unsafe {
                merge_cst_neon_64b(out_ptr.add(idx), v_base.add(vc), cst_vec, mask, pfx);
            }
            vc += p3;
            idx += 64;
            if idx + 64 > k {
                break;
            }
            (mask, pfx) = unsafe { load_mask_and_pfx::<INVERT>(bm_ptr.add(idx >> 3)) };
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

/// Shared unchecked fast path for `merge_cst_side_neon` (`v_len >= k + 16`), specialized on
/// `SPARSE` so dense calls have zero branch overhead while sparse calls skip all-zero 64-bit
/// bitmap words with four 16-byte `cst_vec` stores.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn merge_cst_side_neon_fast<const INVERT: bool, const SPARSE: bool>(
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    v_base: *const u8,
    v_len: usize,
    out_ptr: *mut u8,
) -> usize {
    let cst_vec = vdupq_n_u8(cst_sym);
    let bm_ptr = bm.as_ptr();
    let mut v_ptr = v_base;
    let mut o_ptr = out_ptr;
    let mut idx = 0usize;

    if k >= 64 {
        let (mut mask, mut pfx) = unsafe { load_mask_and_pfx::<INVERT>(bm_ptr) };
        let mut bm_cur = bm_ptr;
        if k >= 128 {
            let end_128 = unsafe { out_ptr.add(k - 128) };
            while o_ptr <= end_128 {
                bm_cur = unsafe { bm_cur.add(8) };
                let (next_mask, next_pfx) = unsafe { load_mask_and_pfx::<INVERT>(bm_cur) };
                if SPARSE && mask == 0 {
                    unsafe {
                        vst1q_u8(o_ptr, cst_vec);
                        vst1q_u8(o_ptr.add(16), cst_vec);
                        vst1q_u8(o_ptr.add(32), cst_vec);
                        vst1q_u8(o_ptr.add(48), cst_vec);
                    }
                } else {
                    unsafe { merge_cst_neon_64b(o_ptr, v_ptr, cst_vec, mask, pfx) };
                    v_ptr = unsafe { v_ptr.add((pfx >> 56) as usize) };
                }
                o_ptr = unsafe { o_ptr.add(64) };
                mask = next_mask;
                pfx = next_pfx;
            }
        }
        if SPARSE && mask == 0 {
            unsafe {
                vst1q_u8(o_ptr, cst_vec);
                vst1q_u8(o_ptr.add(16), cst_vec);
                vst1q_u8(o_ptr.add(32), cst_vec);
                vst1q_u8(o_ptr.add(48), cst_vec);
            }
        } else {
            unsafe { merge_cst_neon_64b(o_ptr, v_ptr, cst_vec, mask, pfx) };
            v_ptr = unsafe { v_ptr.add((pfx >> 56) as usize) };
        }
        o_ptr = unsafe { o_ptr.add(64) };
        idx = unsafe { o_ptr.offset_from(out_ptr) as usize };
    }

    while idx + 16 <= k {
        let raw_m16 = unsafe { bm_ptr.add(idx >> 3).cast::<u16>().read_unaligned() }.to_le();
        let m16 = usize::from(if INVERT { !raw_m16 } else { raw_m16 });
        unsafe { merge_cst_16b(o_ptr, v_ptr, cst_vec, m16) };
        v_ptr =
            unsafe { v_ptr.add(usize::from(POPCNT8[m16 & 0xFF]) + usize::from(POPCNT8[m16 >> 8])) };
        o_ptr = unsafe { o_ptr.add(16) };
        idx += 16;
    }
    if idx + 8 <= k {
        let raw_m8 = unsafe { *bm_ptr.add(idx >> 3) };
        let m8 = usize::from(if INVERT { !raw_m8 } else { raw_m8 });
        unsafe { merge_cst_8b_lo(o_ptr, v_ptr, cst_vec, m8) };
        v_ptr = unsafe { v_ptr.add(usize::from(POPCNT8[m8])) };
        idx += 8;
    }
    let vc = unsafe { v_ptr.offset_from(v_base) as usize };
    unsafe { merge_cst_side_tail_raw::<INVERT>(bm, idx, k, cst_sym, v_base, vc, v_len, out_ptr) }
}

/// Out-of-line sparse entry point (`v_count * 8 < k`) so the dense fast path keeps a minimal
/// register footprint.
#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn merge_cst_side_neon_sparse<const INVERT: bool>(
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    v_base: *const u8,
    v_len: usize,
    out_ptr: *mut u8,
) -> usize {
    unsafe { merge_cst_side_neon_fast::<INVERT, true>(bm, k, cst_sym, v_base, v_len, out_ptr) }
}

/// 1-iter software-pipelined NEON constant-plus-vector merge. Returns `vc` (vector elements consumed).
#[target_feature(enable = "neon")]
pub(super) unsafe fn merge_cst_side_neon<const INVERT: bool>(
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    v_base: *const u8,
    v_len: usize,
    sparse: bool,
    out_ptr: *mut u8,
) -> usize {
    if v_len < k + 16 {
        return unsafe {
            merge_cst_side_neon_checked::<INVERT>(bm, k, cst_sym, v_base, v_len, out_ptr)
        };
    }
    if sparse && k >= 64 {
        return unsafe {
            merge_cst_side_neon_sparse::<INVERT>(bm, k, cst_sym, v_base, v_len, out_ptr)
        };
    }
    unsafe { merge_cst_side_neon_fast::<INVERT, false>(bm, k, cst_sym, v_base, v_len, out_ptr) }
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
    static DUP0: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    static DUP1: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    static DUP2: [u8; 16] = [4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5];
    static DUP3: [u8; 16] = [6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7];
    static BIT_MASK: [u8; 16] = [
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40,
        0x80,
    ];

    let l_vec = vdupq_n_u8(left_sym);
    let r_vec = vdupq_n_u8(right_sym);
    let dup0 = unsafe { vld1q_u8(DUP0.as_ptr()) };
    let dup1 = unsafe { vld1q_u8(DUP1.as_ptr()) };
    let dup2 = unsafe { vld1q_u8(DUP2.as_ptr()) };
    let dup3 = unsafe { vld1q_u8(DUP3.as_ptr()) };
    let bit_mask = unsafe { vld1q_u8(BIT_MASK.as_ptr()) };
    let bm_ptr = bm.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut pos = 0usize;

    // 64B/iter D=1 decode: 1 SIMD 8B load -> 4x (tbl + cmtst + bsl + st1), zero GPR->SIMD moves.
    // Inline `cmtst + bsl` prevents LLVM from splitting `vtstq_u8` + `vbslq_u8` into `and + cmeq + bsl`.
    while pos + 64 <= k {
        let mut o0: uint8x16_t;
        let mut o1: uint8x16_t;
        let mut o2: uint8x16_t;
        let mut o3: uint8x16_t;
        // SAFETY: `pos + 64 <= k`, so `bm_ptr.add(pos >> 3)` has 8 readable bytes.
        unsafe {
            core::arch::asm!(
                "ldr {b:d}, [{bm}]",
                "tbl {o0:v}.16b, {{{b:v}.16b}}, {d0:v}.16b",
                "tbl {o1:v}.16b, {{{b:v}.16b}}, {d1:v}.16b",
                "tbl {o2:v}.16b, {{{b:v}.16b}}, {d2:v}.16b",
                "tbl {o3:v}.16b, {{{b:v}.16b}}, {d3:v}.16b",
                "cmtst {o0:v}.16b, {o0:v}.16b, {m:v}.16b",
                "cmtst {o1:v}.16b, {o1:v}.16b, {m:v}.16b",
                "cmtst {o2:v}.16b, {o2:v}.16b, {m:v}.16b",
                "cmtst {o3:v}.16b, {o3:v}.16b, {m:v}.16b",
                "bsl {o0:v}.16b, {rv:v}.16b, {lv:v}.16b",
                "bsl {o1:v}.16b, {rv:v}.16b, {lv:v}.16b",
                "bsl {o2:v}.16b, {rv:v}.16b, {lv:v}.16b",
                "bsl {o3:v}.16b, {rv:v}.16b, {lv:v}.16b",
                bm = in(reg) bm_ptr.add(pos >> 3),
                b = out(vreg) _,
                o0 = out(vreg) o0,
                o1 = out(vreg) o1,
                o2 = out(vreg) o2,
                o3 = out(vreg) o3,
                d0 = in(vreg) dup0,
                d1 = in(vreg) dup1,
                d2 = in(vreg) dup2,
                d3 = in(vreg) dup3,
                m = in(vreg) bit_mask,
                lv = in(vreg) l_vec,
                rv = in(vreg) r_vec,
                options(readonly, nostack, preserves_flags),
            );
            vst1q_u8(out_ptr.add(pos), o0);
            vst1q_u8(out_ptr.add(pos + 16), o1);
            vst1q_u8(out_ptr.add(pos + 32), o2);
            vst1q_u8(out_ptr.add(pos + 48), o3);
        }
        pos += 64;
    }
    while pos + 16 <= k {
        let bm_word = unsafe { bm_ptr.add(pos >> 3).cast::<u16>().read_unaligned() }.to_le();
        let bm_lo = vreinterpretq_u8_u16(vsetq_lane_u16::<0>(bm_word, vdupq_n_u16(0)));
        let m = vtstq_u8(vqtbl1q_u8(bm_lo, dup0), bit_mask);
        unsafe { vst1q_u8(out_ptr.add(pos), vbslq_u8(m, r_vec, l_vec)) };
        pos += 16;
    }
    if pos + 8 <= k {
        let bm_vec = vdupq_n_u8(bm[pos >> 3]);
        let m = vtstq_u8(bm_vec, bit_mask);
        unsafe { vst1_u8(out_ptr.add(pos), vget_low_u8(vbslq_u8(m, r_vec, l_vec))) };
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
#[inline]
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

#[inline]
unsafe fn lut256_scalar4(sp: *const u8, lp: *const u8) -> u32 {
    let a = unsafe { sp.cast::<u32>().read_unaligned() }.to_le();
    let r0 = u32::from(unsafe { *lp.add((a & 0xFF) as usize) });
    let r1 = u32::from(unsafe { *lp.add(((a >> 8) & 0xFF) as usize) });
    let r2 = u32::from(unsafe { *lp.add(((a >> 16) & 0xFF) as usize) });
    let r3 = u32::from(unsafe { *lp.add((a >> 24) as usize) });
    (r0 | (r1 << 8)) | ((r2 | (r3 << 8)) << 16)
}

/// Maps `src` through a 256-entry `lut` into `dp` at 48 bytes/iter (`2 × 16B` 16-byte-aligned
/// parallel `4 × vqtbl4q_u8` + `vorrq_u8` NEON lookups interleaved sequentially with `4 × 4B`
/// scalar GPR `lut[]` gathers, avoiding both `vqtbx4q` serial chains and 64B cache-line splits).
/// When `CHECK_FF` is `true`, returns `true` iff any mapped byte equals `0xFF`.
///
/// # Safety
/// The CPU must support NEON and `dp` must be valid for `src.len()` byte writes.
#[target_feature(enable = "neon")]
pub(super) unsafe fn map_bytes_lut_neon<const CHECK_FF: bool>(
    src: &[u8],
    lut: &[u8; 256],
    dp: *mut u8,
) -> bool {
    let len = src.len();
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
    let mut err = vdupq_n_u8(0);
    let mut scalar_ff = 0u32;
    let sp = src.as_ptr();
    let mut idx = 0usize;

    while idx + 48 <= len {
        // SAFETY: `idx + 48 <= len`, and `lp` points to 256 bytes. Both halves store `r0`/`r1`
        // sequentially so only one `lut256_lookup_16` scratch set is live in NEON registers at once.
        unsafe {
            let c0 = vld1q_u8(sp.add(idx));
            let h0 = lut256_scalar4(sp.add(idx + 32), lp);
            let h1 = lut256_scalar4(sp.add(idx + 36), lp);
            let r0 = lut256_lookup_16(c0, t0, t1, t2, t3, s64, s128, s192);
            if CHECK_FF {
                err = vmaxq_u8(err, r0);
                // `h` has a `0xFF` byte iff `!h` has a `0x00` byte (Mycroft `haszero(!h)`).
                scalar_ff |=
                    ((!h0).wrapping_sub(0x0101_0101) & h0) | ((!h1).wrapping_sub(0x0101_0101) & h1);
            }
            vst1q_u8(dp.add(idx), r0);
            dp.add(idx + 32).cast::<u32>().write_unaligned(h0.to_le());
            dp.add(idx + 36).cast::<u32>().write_unaligned(h1.to_le());

            let c1 = vld1q_u8(sp.add(idx + 16));
            let h2 = lut256_scalar4(sp.add(idx + 40), lp);
            let h3 = lut256_scalar4(sp.add(idx + 44), lp);
            let r1 = lut256_lookup_16(c1, t0, t1, t2, t3, s64, s128, s192);
            if CHECK_FF {
                err = vmaxq_u8(err, r1);
                scalar_ff |=
                    ((!h2).wrapping_sub(0x0101_0101) & h2) | ((!h3).wrapping_sub(0x0101_0101) & h3);
            }
            vst1q_u8(dp.add(idx + 16), r1);
            dp.add(idx + 40).cast::<u32>().write_unaligned(h2.to_le());
            dp.add(idx + 44).cast::<u32>().write_unaligned(h3.to_le());
        }
        idx += 48;
    }

    while idx + 16 <= len {
        // SAFETY: `idx + 16 <= len`.
        unsafe {
            let v0 = vld1q_u8(sp.add(idx));
            let m0 = lut256_lookup_16(v0, t0, t1, t2, t3, s64, s128, s192);
            if CHECK_FF {
                err = vmaxq_u8(err, m0);
            }
            vst1q_u8(dp.add(idx), m0);
        }
        idx += 16;
    }

    let mut hit = CHECK_FF && (vmaxvq_u8(err) == 0xFF || (scalar_ff & 0x8080_8080) != 0);
    while idx < len {
        let v = lut[usize::from(src[idx])];
        if CHECK_FF {
            hit |= v == 0xFF;
        }
        unsafe { *dp.add(idx) = v };
        idx += 1;
    }
    hit
}

/// Maps `src` through `lut` into `dp` at 64 bytes/iter when `max_sym < 192` (`1`-table shuffle
/// for `< 64`, `2` parallel `vqtbl4q_u8` for `< 128`, `3` parallel `vqtbl4q_u8` for `< 192`).
///
/// When `CHECK_FF` is `true`, uses `vqtbx4q_u8`/`vcgeq_u8` to map out-of-range inputs (`> max_sym`)
/// to `0xFF` and returns `true` iff any mapped byte equals `0xFF`. When `CHECK_FF` is `false`,
/// assumes every byte in `src` is `<= max_sym` and skips sentinel tracking.
///
/// # Safety
/// The CPU must support NEON, `max_sym < 192`, `dp` must be valid for `src.len()` byte writes, and
/// when `CHECK_FF` is `true`, every entry in `lut[usize::from(max_sym) + 1..]` must be `0xFF`.
#[target_feature(enable = "neon")]
pub(super) unsafe fn map_bytes_lut_bounded_neon<const CHECK_FF: bool>(
    src: &[u8],
    lut: &[u8; 256],
    max_sym: u8,
    dp: *mut u8,
) -> bool {
    let len = src.len();
    let lp = lut.as_ptr();
    let sp = src.as_ptr();
    // SAFETY: `lut` holds 256 bytes.
    let t0 = unsafe {
        uint8x16x4_t(
            vld1q_u8(lp),
            vld1q_u8(lp.add(16)),
            vld1q_u8(lp.add(32)),
            vld1q_u8(lp.add(48)),
        )
    };
    let mut err = vdupq_n_u8(0);
    let mut idx = 0usize;

    if max_sym < 64 {
        let vff = vdupq_n_u8(0xFF);
        let map1 = |v: uint8x16_t| {
            if CHECK_FF {
                vqtbx4q_u8(vff, t0, v)
            } else {
                vqtbl4q_u8(t0, v)
            }
        };
        while idx + 64 <= len {
            // SAFETY: `idx + 64 <= len`.
            unsafe {
                let m0 = map1(vld1q_u8(sp.add(idx)));
                let m1 = map1(vld1q_u8(sp.add(idx + 16)));
                let m2 = map1(vld1q_u8(sp.add(idx + 32)));
                let m3 = map1(vld1q_u8(sp.add(idx + 48)));
                if CHECK_FF {
                    err = vmaxq_u8(err, vmaxq_u8(vmaxq_u8(m0, m1), vmaxq_u8(m2, m3)));
                }
                vst1q_u8(dp.add(idx), m0);
                vst1q_u8(dp.add(idx + 16), m1);
                vst1q_u8(dp.add(idx + 32), m2);
                vst1q_u8(dp.add(idx + 48), m3);
            }
            idx += 64;
        }
        while idx + 16 <= len {
            // SAFETY: `idx + 16 <= len`.
            unsafe {
                let m0 = map1(vld1q_u8(sp.add(idx)));
                if CHECK_FF {
                    err = vmaxq_u8(err, m0);
                }
                vst1q_u8(dp.add(idx), m0);
            }
            idx += 16;
        }
    } else if max_sym < 128 {
        // SAFETY: `lut` holds 256 bytes.
        let t1 = unsafe {
            uint8x16x4_t(
                vld1q_u8(lp.add(64)),
                vld1q_u8(lp.add(80)),
                vld1q_u8(lp.add(96)),
                vld1q_u8(lp.add(112)),
            )
        };
        let s64 = vdupq_n_u8(64);
        let s128 = vdupq_n_u8(128);
        let map2 = |v: uint8x16_t| {
            let base = vorrq_u8(vqtbl4q_u8(t0, v), vqtbl4q_u8(t1, vsubq_u8(v, s64)));
            if CHECK_FF {
                vorrq_u8(base, vcgeq_u8(v, s128))
            } else {
                base
            }
        };
        while idx + 64 <= len {
            // SAFETY: `idx + 64 <= len`.
            unsafe {
                let m0 = map2(vld1q_u8(sp.add(idx)));
                let m1 = map2(vld1q_u8(sp.add(idx + 16)));
                let m2 = map2(vld1q_u8(sp.add(idx + 32)));
                let m3 = map2(vld1q_u8(sp.add(idx + 48)));
                if CHECK_FF {
                    err = vmaxq_u8(err, vmaxq_u8(vmaxq_u8(m0, m1), vmaxq_u8(m2, m3)));
                }
                vst1q_u8(dp.add(idx), m0);
                vst1q_u8(dp.add(idx + 16), m1);
                vst1q_u8(dp.add(idx + 32), m2);
                vst1q_u8(dp.add(idx + 48), m3);
            }
            idx += 64;
        }
        while idx + 16 <= len {
            // SAFETY: `idx + 16 <= len`.
            unsafe {
                let m0 = map2(vld1q_u8(sp.add(idx)));
                if CHECK_FF {
                    err = vmaxq_u8(err, m0);
                }
                vst1q_u8(dp.add(idx), m0);
            }
            idx += 16;
        }
    } else {
        debug_assert!(max_sym < 192);
        // SAFETY: `lut` holds 256 bytes.
        let (t1, t2) = unsafe {
            (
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
            )
        };
        let s64 = vdupq_n_u8(64);
        let s128 = vdupq_n_u8(128);
        let s192 = vdupq_n_u8(192);
        let map3 = |v: uint8x16_t| {
            let lo = vorrq_u8(vqtbl4q_u8(t0, v), vqtbl4q_u8(t1, vsubq_u8(v, s64)));
            let hi = vqtbl4q_u8(t2, veorq_u8(v, s128));
            if CHECK_FF {
                vorrq_u8(lo, vorrq_u8(hi, vcgeq_u8(v, s192)))
            } else {
                vorrq_u8(lo, hi)
            }
        };
        while idx + 64 <= len {
            // SAFETY: `idx + 64 <= len`.
            unsafe {
                let m0 = map3(vld1q_u8(sp.add(idx)));
                let m1 = map3(vld1q_u8(sp.add(idx + 16)));
                let m2 = map3(vld1q_u8(sp.add(idx + 32)));
                let m3 = map3(vld1q_u8(sp.add(idx + 48)));
                if CHECK_FF {
                    err = vmaxq_u8(err, vmaxq_u8(vmaxq_u8(m0, m1), vmaxq_u8(m2, m3)));
                }
                vst1q_u8(dp.add(idx), m0);
                vst1q_u8(dp.add(idx + 16), m1);
                vst1q_u8(dp.add(idx + 32), m2);
                vst1q_u8(dp.add(idx + 48), m3);
            }
            idx += 64;
        }
        while idx + 16 <= len {
            // SAFETY: `idx + 16 <= len`.
            unsafe {
                let m0 = map3(vld1q_u8(sp.add(idx)));
                if CHECK_FF {
                    err = vmaxq_u8(err, m0);
                }
                vst1q_u8(dp.add(idx), m0);
            }
            idx += 16;
        }
    }

    let mut hit = CHECK_FF && vmaxvq_u8(err) == 0xFF;
    while idx < len {
        let v = lut[usize::from(src[idx])];
        if CHECK_FF {
            hit |= v == 0xFF;
        }
        // SAFETY: `idx < len`.
        unsafe { *dp.add(idx) = v };
        idx += 1;
    }
    hit
}

/// Returns `true` iff every byte in `bytes` equals `expected`.
#[target_feature(enable = "neon")]
pub(super) unsafe fn all_bytes_eq_neon(bytes: &[u8], expected: u8) -> bool {
    let vexp = vdupq_n_u8(expected);
    let sp = bytes.as_ptr();
    let len = bytes.len();
    let mut idx = 0usize;
    while idx + 64 <= len {
        // SAFETY: `idx + 64 <= len`.
        let diff = unsafe {
            let d0 = veorq_u8(vld1q_u8(sp.add(idx)), vexp);
            let d1 = veorq_u8(vld1q_u8(sp.add(idx + 16)), vexp);
            let d2 = veorq_u8(vld1q_u8(sp.add(idx + 32)), vexp);
            let d3 = veorq_u8(vld1q_u8(sp.add(idx + 48)), vexp);
            vorrq_u8(vorrq_u8(d0, d1), vorrq_u8(d2, d3))
        };
        if vmaxvq_u8(diff) != 0 {
            return false;
        }
        idx += 64;
    }
    while idx + 16 <= len {
        // SAFETY: `idx + 16 <= len`.
        let diff = unsafe { veorq_u8(vld1q_u8(sp.add(idx)), vexp) };
        if vmaxvq_u8(diff) != 0 {
            return false;
        }
        idx += 16;
    }
    while idx < len {
        if bytes[idx] != expected {
            return false;
        }
        idx += 1;
    }
    true
}

/// Returns the index of the first byte `b` in `bytes` whose bit in `seen_bits` is `0`.
#[target_feature(enable = "neon")]
pub(super) unsafe fn find_first_unseen_neon(bytes: &[u8], seen_bits: &[u8; 32]) -> Option<usize> {
    static BIT_LUT_ARR: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0];
    let sp = bytes.as_ptr();
    let len = bytes.len();
    // SAFETY: `BIT_LUT_ARR` has 16 bytes and `seen_bits` has 32 bytes.
    let bit_lut = unsafe { vld1q_u8(BIT_LUT_ARR.as_ptr()) };
    let seen32 = unsafe {
        uint8x16x2_t(
            vld1q_u8(seen_bits.as_ptr()),
            vld1q_u8(seen_bits.as_ptr().add(16)),
        )
    };
    let mask7 = vdupq_n_u8(7);
    let mut idx = 0usize;
    while idx < len {
        let chunk_end = (idx + 1024).min(len);
        let mut acc = vdupq_n_u8(0);
        let mut p = idx;
        while p + 64 <= chunk_end {
            // SAFETY: `p + 64 <= chunk_end <= len`.
            unsafe {
                let v0 = vld1q_u8(sp.add(p));
                let v1 = vld1q_u8(sp.add(p + 16));
                let v2 = vld1q_u8(sp.add(p + 32));
                let v3 = vld1q_u8(sp.add(p + 48));
                let u0 = vbicq_u8(
                    vqtbl1q_u8(bit_lut, vandq_u8(v0, mask7)),
                    vqtbl2q_u8(seen32, vshrq_n_u8::<3>(v0)),
                );
                let u1 = vbicq_u8(
                    vqtbl1q_u8(bit_lut, vandq_u8(v1, mask7)),
                    vqtbl2q_u8(seen32, vshrq_n_u8::<3>(v1)),
                );
                let u2 = vbicq_u8(
                    vqtbl1q_u8(bit_lut, vandq_u8(v2, mask7)),
                    vqtbl2q_u8(seen32, vshrq_n_u8::<3>(v2)),
                );
                let u3 = vbicq_u8(
                    vqtbl1q_u8(bit_lut, vandq_u8(v3, mask7)),
                    vqtbl2q_u8(seen32, vshrq_n_u8::<3>(v3)),
                );
                acc = vorrq_u8(acc, vorrq_u8(vorrq_u8(u0, u1), vorrq_u8(u2, u3)));
            }
            p += 64;
        }
        if vmaxvq_u8(acc) != 0 {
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

#[target_feature(enable = "neon")]
#[inline]
unsafe fn masks64_half_eq_neon(
    ptr: *const u8,
    vtarget: uint8x16_t,
    vweights: uint8x16_t,
) -> uint8x16_t {
    let v0 = unsafe { vld1q_u8(ptr) };
    let v1 = unsafe { vld1q_u8(ptr.add(16)) };
    let v2 = unsafe { vld1q_u8(ptr.add(32)) };
    let v3 = unsafe { vld1q_u8(ptr.add(48)) };
    let w0 = vandq_u8(vceqq_u8(v0, vtarget), vweights);
    let w1 = vandq_u8(vceqq_u8(v1, vtarget), vweights);
    let w2 = vandq_u8(vceqq_u8(v2, vtarget), vweights);
    let w3 = vandq_u8(vceqq_u8(v3, vtarget), vweights);
    vpaddq_u8(vpaddq_u8(w0, w1), vpaddq_u8(w2, w3))
}

/// Packs `src[i] == target_sym` across `src` into LSB-first bitmap `bm_out[..src.len().div_ceil(8)]`
/// (with trailing bits above `src.len()` cleared to `0`) and returns `k_right` (matching count),
/// letting 2-symbol root blocks skip `map_bytes_lut` + `ranks_root` completely.
#[target_feature(enable = "neon")]
pub(super) unsafe fn pack_eq_bytes_neon(src: &[u8], target_sym: u8, bm_out: &mut [u8]) -> usize {
    let len = src.len();
    let r_ptr = src.as_ptr();
    let bm_ptr = bm_out.as_mut_ptr();
    let vtarget = vdupq_n_u8(target_sym);
    let vweights = unsafe { vld1q_u8(BIT_WEIGHTS_16.as_ptr()) };
    let mut rc = 0usize;
    let mut idx = 0usize;

    while idx + 128 <= len {
        let chunk_end = (idx + 128 * 2048).min(len & !127);
        let mut acc = vdupq_n_u16(0);
        while idx < chunk_end {
            let u0 = unsafe { masks64_half_eq_neon(r_ptr.add(idx), vtarget, vweights) };
            let u1 = unsafe { masks64_half_eq_neon(r_ptr.add(idx + 64), vtarget, vweights) };
            let m128 = vpaddq_u8(u0, u1);
            unsafe { vst1q_u8(bm_ptr.add(idx >> 3), m128) };
            acc = vpadalq_u8(acc, vcntq_u8(m128));
            idx += 128;
        }
        rc += vaddlvq_u16(acc) as usize;
    }
    if idx + 64 <= len {
        let u0 = unsafe { masks64_half_eq_neon(r_ptr.add(idx), vtarget, vweights) };
        let mv = vget_low_u8(vpaddq_u8(u0, u0));
        unsafe { vst1_u8(bm_ptr.add(idx >> 3), mv) };
        rc += usize::from(vaddv_u8(vcnt_u8(mv)));
        idx += 64;
    }
    while idx + 16 <= len {
        let vec = unsafe { vld1q_u8(r_ptr.add(idx)) };
        let weighted = vandq_u8(vceqq_u8(vec, vtarget), vweights);
        let p1 = vpaddq_u8(weighted, weighted);
        let p2 = vpaddq_u8(p1, p1);
        let p3 = vpaddq_u8(p2, p2);
        let m16 = vgetq_lane_u16::<0>(vreinterpretq_u16_u8(p3));
        unsafe {
            bm_ptr
                .add(idx >> 3)
                .cast::<u16>()
                .write_unaligned(m16.to_le());
        }
        rc += usize::from(POPCNT8[usize::from(m16 & 0xFF)])
            + usize::from(POPCNT8[usize::from(m16 >> 8)]);
        idx += 16;
    }
    if idx + 8 <= len {
        let v8 = unsafe { vld1_u8(r_ptr.add(idx)) };
        let m8 = vaddv_u8(vand_u8(
            vceq_u8(v8, vget_low_u8(vtarget)),
            vget_low_u8(vweights),
        ));
        bm_out[idx >> 3] = m8;
        rc += usize::from(POPCNT8[usize::from(m8)]);
        idx += 8;
    }
    if idx < len {
        let mut byte = 0u8;
        let base = idx;
        while idx < len {
            if src[idx] == target_sym {
                byte |= 1u8 << (idx - base);
                rc += 1;
            }
            idx += 1;
        }
        bm_out[base >> 3] = byte;
    }
    rc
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
pub(super) unsafe fn dp_sweep_row_neon(
    row: &mut [f32],
    prow: &mut [core::mem::MaybeUninit<u16>],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    coefficients: &[f32],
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
            let a = coefficients[b];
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
        return;
    }

    // SAFETY: `row.len() >= 4 * ng`, `prow.len() >= 4 * ng`, `dpt_stride >= 36 >= 4 * ng`.
    unsafe {
        match ng {
            6 => dp_sweep_reg_neon::<6>(
                r_ptr,
                p_ptr,
                jcap,
                border,
                bmax,
                coefficients,
                tc1,
                dpt_parity,
                dpt_stride,
            ),
            7 => dp_sweep_reg_neon::<7>(
                r_ptr,
                p_ptr,
                jcap,
                border,
                bmax,
                coefficients,
                tc1,
                dpt_parity,
                dpt_stride,
            ),
            8 => dp_sweep_reg_neon::<8>(
                r_ptr,
                p_ptr,
                jcap,
                border,
                bmax,
                coefficients,
                tc1,
                dpt_parity,
                dpt_stride,
            ),
            _ => dp_sweep_reg_neon::<9>(
                r_ptr,
                p_ptr,
                jcap,
                border,
                bmax,
                coefficients,
                tc1,
                dpt_parity,
                dpt_stride,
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
    coefficients: &[f32],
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
        let a = coefficients[b];
        let va = vdupq_n_f32(a);
        let vbit = vdup_n_u16(1u16 << b);
        // SAFETY: `dpt_parity` holds `(bmax + 1) * dpt_stride` floats and `dpt_stride >= 4 * NG`.
        let dpb = unsafe { dpt_parity.as_ptr().add(b * dpt_stride) };

        // SAFETY: `neon` is enabled and `4 * g < 4 * NG <= dpt_stride`.
        unsafe {
            match jstep {
                1 => {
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
                            vextq_f32::<3>(clo, chi),
                            vext_u16::<3>(klo, khi),
                        );
                        chi = clo;
                        khi = klo;
                    }
                    dp_take4(
                        &mut r[0],
                        &mut pk[0],
                        vextq_f32::<3>(vinf, chi),
                        vext_u16::<3>(z16, khi),
                    );
                }
                2 => {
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
                            vextq_f32::<2>(clo, chi),
                            vext_u16::<2>(klo, khi),
                        );
                        chi = clo;
                        khi = klo;
                    }
                    dp_take4(
                        &mut r[0],
                        &mut pk[0],
                        vextq_f32::<2>(vinf, chi),
                        vext_u16::<2>(z16, khi),
                    );
                }
                4 => {
                    for g in (1..NG).rev() {
                        let c = vaddq_f32(
                            vfmaq_f32(r[g - 1], vld1q_f32(dpb.add(4 * (g - 1))), va),
                            vtc,
                        );
                        let kq = vorr_u16(pk[g - 1], vbit);
                        dp_take4(&mut r[g], &mut pk[g], c, kq);
                    }
                }
                8 => {
                    for g in (2..NG).rev() {
                        let c = vaddq_f32(
                            vfmaq_f32(r[g - 2], vld1q_f32(dpb.add(4 * (g - 2))), va),
                            vtc,
                        );
                        let kq = vorr_u16(pk[g - 2], vbit);
                        dp_take4(&mut r[g], &mut pk[g], c, kq);
                    }
                }
                16 => {
                    for g in (4..NG).rev() {
                        let c = vaddq_f32(
                            vfmaq_f32(r[g - 4], vld1q_f32(dpb.add(4 * (g - 4))), va),
                            vtc,
                        );
                        let kq = vorr_u16(pk[g - 4], vbit);
                        dp_take4(&mut r[g], &mut pk[g], c, kq);
                    }
                }
                _ => {
                    // `jstep == 32` (`shift_g == 8`), only reachable when `NG == 9`.
                    if NG > 8 {
                        let c = vaddq_f32(vfmaq_f32(r[0], vld1q_f32(dpb), va), vtc);
                        let kq = vorr_u16(pk[0], vbit);
                        dp_take4(&mut r[8], &mut pk[8], c, kq);
                    }
                }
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
pub(super) unsafe fn dp_sweep_row_neon_general(
    row: &mut [f32],
    prow: &mut [core::mem::MaybeUninit<u16>],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    coefficients: &[f32],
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
        let a = coefficients[b];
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
pub(super) unsafe fn dp_double_row_neon(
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

#[cfg(target_endian = "little")]
#[repr(align(16))]
struct RenormShuf4([[u8; 16]; 16]);

/// Expands 0..=4 packed little-endian `u16` words from an 8-byte load into the 4 `u32` lanes
/// selected by 4-bit mask `m4` (`0xFF` zeroes unselected bytes via `vqtbl1q_u8`).
#[cfg(target_endian = "little")]
static RENORM_SHUF4: RenormShuf4 = {
    let mut tab = [[0xFFu8; 16]; 16];
    let mut mask = 0usize;
    while mask < 16 {
        let mut rank = 0u8;
        let mut lane = 0usize;
        while lane < 4 {
            if ((mask >> lane) & 1) != 0 {
                tab[mask][lane * 4] = rank * 2;
                tab[mask][lane * 4 + 1] = rank * 2 + 1;
                rank += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    RenormShuf4(tab)
};

#[cfg(target_endian = "little")]
static WEIGHTS4_U8: [u8; 16] = [1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8];

#[cfg(target_endian = "little")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn rans_lookup_step4(
    s: uint32x4_t,
    t_ptr: *const u32,
    mask_2047: uint32x4_t,
) -> (uint32x4_t, uint32x4_t) {
    let s64 = vreinterpretq_u64_u32(s);
    let p01 = vgetq_lane_u64::<0>(s64);
    let p23 = vgetq_lane_u64::<1>(s64);
    // Extract slots directly in GPRs to avoid a vector-mask dependency before each gather.
    // SAFETY: Each index is masked with 2047. Load the two 64-bit
    // halves independently so `lo` and `hi` execute in parallel instead of a 4-deep lane chain.
    let entry = unsafe {
        let lo = vld1_lane_u32::<1>(
            t_ptr.add(((p01 >> 32) & 2047) as usize),
            vld1_dup_u32(t_ptr.add((p01 & 2047) as usize)),
        );
        let hi = vld1_lane_u32::<1>(
            t_ptr.add(((p23 >> 32) & 2047) as usize),
            vld1_dup_u32(t_ptr.add((p23 & 2047) as usize)),
        );
        vcombine_u32(lo, hi)
    };
    let freq = vshrq_n_u32::<19>(entry);
    let bias = vandq_u32(vshrq_n_u32::<8>(entry), mask_2047);
    let next = vmlaq_u32(bias, vshrq_n_u32::<11>(s), freq);
    (entry, next)
}

#[cfg(target_endian = "little")]
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
#[inline]
fn pack_8_masks4_neon(
    need0: uint32x4_t,
    need1: uint32x4_t,
    need2: uint32x4_t,
    need3: uint32x4_t,
    need4: uint32x4_t,
    need5: uint32x4_t,
    need6: uint32x4_t,
    need7: uint32x4_t,
    vweights4: uint8x16_t,
) -> (u64, u64) {
    let p01 = vuzp1q_u16(vreinterpretq_u16_u32(need0), vreinterpretq_u16_u32(need1));
    let p23 = vuzp1q_u16(vreinterpretq_u16_u32(need2), vreinterpretq_u16_u32(need3));
    let p45 = vuzp1q_u16(vreinterpretq_u16_u32(need4), vreinterpretq_u16_u32(need5));
    let p67 = vuzp1q_u16(vreinterpretq_u16_u32(need6), vreinterpretq_u16_u32(need7));
    let b_lo = vuzp1q_u8(vreinterpretq_u8_u16(p01), vreinterpretq_u8_u16(p23));
    let b_hi = vuzp1q_u8(vreinterpretq_u8_u16(p45), vreinterpretq_u8_u16(p67));
    let pairs = vpaddq_u8(vandq_u8(b_lo, vweights4), vandq_u8(b_hi, vweights4));
    let m8_vec = vget_low_u8(vpaddq_u8(pairs, pairs));
    let m8_u64 = vget_lane_u64::<0>(vreinterpret_u64_u8(m8_vec));
    let pfx = vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(m8_vec)))
        .wrapping_mul(0x0101_0101_0101_0101);
    (m8_u64, pfx)
}

#[cfg(target_endian = "little")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn rans_renorm4_at(
    next: uint32x4_t,
    need: uint32x4_t,
    m4: usize,
    zero8: uint8x8_t,
    w_bytes: *const u8,
    word_off: usize,
) -> uint32x4_t {
    // SAFETY: Caller verified `word_off + 4 <= words.len()`, so 8 bytes are readable at `word_off * 2`,
    // and `m4 < 16` indexes `RENORM_SHUF4`.
    let (raw_w, shuf) = unsafe {
        (
            vcombine_u8(vld1_u8(w_bytes.add(word_off * 2)), zero8),
            vld1q_u8(RENORM_SHUF4.0[m4].as_ptr()),
        )
    };
    let words32 = vreinterpretq_u32_u8(vqtbl1q_u8(raw_w, shuf));
    // Unselected words are zero. Shifting only selected states avoids a dependent select
    // after the shift/OR; both paths retain exactly the same 32-bit state arithmetic.
    let shifts = core::arch::aarch64::vreinterpretq_s32_u32(vandq_u32(need, vdupq_n_u32(16)));
    vorrq_u32(core::arch::aarch64::vshlq_u32(next, shifts), words32)
}

#[cfg(target_endian = "little")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn rans_renorm4_checked(
    next: uint32x4_t,
    rans_l: u32,
    words: &[[u8; 2]],
    word_pos: &mut usize,
) -> Option<uint32x4_t> {
    let mut arr = [0u32; 4];
    // SAFETY: `arr` is a local 4-element `u32` array.
    unsafe { vst1q_u32(arr.as_mut_ptr(), next) };
    for st in &mut arr {
        if *st < rans_l {
            if *word_pos >= words.len() {
                return None;
            }
            let w = u32::from(u16::from_le_bytes(words[*word_pos]));
            *word_pos += 1;
            *st = (*st << 16) | w;
        }
    }
    // SAFETY: `arr` is a local 4-element `u32` array.
    Some(unsafe { vld1q_u32(arr.as_ptr()) })
}

#[cfg(target_endian = "little")]
#[target_feature(enable = "neon")]
#[inline]
fn pack_syms16(
    e0: uint32x4_t,
    e1: uint32x4_t,
    e2: uint32x4_t,
    e3: uint32x4_t,
    vflip: uint8x16_t,
) -> uint8x16_t {
    let p01 = vuzp1q_u16(vreinterpretq_u16_u32(e0), vreinterpretq_u16_u32(e1));
    let p23 = vuzp1q_u16(vreinterpretq_u16_u32(e2), vreinterpretq_u16_u32(e3));
    veorq_u8(
        vuzp1q_u8(vreinterpretq_u8_u16(p01), vreinterpretq_u8_u16(p23)),
        vflip,
    )
}

/// Decodes a 32-lane static byte-rANS bitmap stream using 8 NEON `uint32x4_t` state registers,
/// branchless `vqtbl1q_u8` renormalization, and fused `xor_mask` 32-byte stores.
///
/// `table[slot]` packs `byte | bias << 8 | freq << 19`. Returns `Some(words_read)` or `None` if
/// renormalization runs out of words.
///
/// # Safety
/// `out` must be valid for `nbytes` byte writes.
#[cfg(target_endian = "little")]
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
    let sp = states.as_ptr();
    // SAFETY: `states` has 32 `u32` elements and `WEIGHTS4_U8` has 16 `u8` elements.
    let (mut s0, mut s1, mut s2, mut s3, mut s4, mut s5, mut s6, mut s7, vweights4) = unsafe {
        (
            vld1q_u32(sp),
            vld1q_u32(sp.add(4)),
            vld1q_u32(sp.add(8)),
            vld1q_u32(sp.add(12)),
            vld1q_u32(sp.add(16)),
            vld1q_u32(sp.add(20)),
            vld1q_u32(sp.add(24)),
            vld1q_u32(sp.add(28)),
            vld1q_u8(WEIGHTS4_U8.as_ptr()),
        )
    };
    let mask_2047 = vdupq_n_u32(2047);
    let v_rans_l = vdupq_n_u32(rans_l);
    let vflip = vdupq_n_u8(xor_mask);
    let zero8 = vdup_n_u8(0);
    let t_ptr = table.as_ptr();
    let w_bytes = words.as_ptr().cast::<u8>();

    let mut word_pos = 0usize;
    let mut base = 0usize;

    // Renormalize each half before looking up the next one. This shortens the mask/count
    // dependency chain and keeps fewer lookup results live than the 32-state schedule.
    macro_rules! decode16 {
        ($a:ident, $b:ident, $c:ident, $d:ident, $offset:expr) => {{
            // SAFETY: The caller has room for 32 output bytes and at least 32 words.
            // Each half consumes at most 16 words; each 4-lane load stays within that bound.
            let ((e0, n0), (e1, n1), (e2, n2), (e3, n3)) = unsafe {
                (
                    rans_lookup_step4($a, t_ptr, mask_2047),
                    rans_lookup_step4($b, t_ptr, mask_2047),
                    rans_lookup_step4($c, t_ptr, mask_2047),
                    rans_lookup_step4($d, t_ptr, mask_2047),
                )
            };
            let symbols = pack_syms16(e0, e1, e2, e3, vflip);
            unsafe {
                vst1q_u8(out.add(base + $offset), symbols);
            }
            let need0 = vcltq_u32(n0, v_rans_l);
            let need1 = vcltq_u32(n1, v_rans_l);
            let need2 = vcltq_u32(n2, v_rans_l);
            let need3 = vcltq_u32(n3, v_rans_l);
            let a = vuzp1q_u16(vreinterpretq_u16_u32(need0), vreinterpretq_u16_u32(need1));
            let b = vuzp1q_u16(vreinterpretq_u16_u32(need2), vreinterpretq_u16_u32(need3));
            let bytes = vandq_u8(
                vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b)),
                vweights4,
            );
            let pairs = vpaddq_u8(bytes, bytes);
            let masks = vget_low_u8(vpaddq_u8(pairs, pairs));
            let m = vget_lane_u64::<0>(vreinterpret_u64_u8(masks));
            let pfx = vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(masks)))
                .wrapping_mul(0x0101010101010101);
            unsafe {
                $a = rans_renorm4_at(n0, need0, (m & 15) as usize, zero8, w_bytes, word_pos);
                $b = rans_renorm4_at(
                    n1,
                    need1,
                    ((m >> 8) & 15) as usize,
                    zero8,
                    w_bytes,
                    word_pos + (pfx & 255) as usize,
                );
                $c = rans_renorm4_at(
                    n2,
                    need2,
                    ((m >> 16) & 15) as usize,
                    zero8,
                    w_bytes,
                    word_pos + ((pfx >> 8) & 255) as usize,
                );
                $d = rans_renorm4_at(
                    n3,
                    need3,
                    ((m >> 24) & 15) as usize,
                    zero8,
                    w_bytes,
                    word_pos + ((pfx >> 16) & 255) as usize,
                );
            }
            word_pos += ((pfx >> 24) & 255) as usize;
        }};
    }

    while base < nbytes {
        if base + 32 <= nbytes && word_pos + 32 <= words.len() {
            decode16!(s0, s1, s2, s3, 0);
            decode16!(s4, s5, s6, s7, 16);
        } else {
            // SAFETY: `t_ptr` points to 2048 `u32`s.
            let ((e0, n0), (e1, n1), (e2, n2), (e3, n3), (e4, n4), (e5, n5), (e6, n6), (e7, n7)) = unsafe {
                (
                    rans_lookup_step4(s0, t_ptr, mask_2047),
                    rans_lookup_step4(s1, t_ptr, mask_2047),
                    rans_lookup_step4(s2, t_ptr, mask_2047),
                    rans_lookup_step4(s3, t_ptr, mask_2047),
                    rans_lookup_step4(s4, t_ptr, mask_2047),
                    rans_lookup_step4(s5, t_ptr, mask_2047),
                    rans_lookup_step4(s6, t_ptr, mask_2047),
                    rans_lookup_step4(s7, t_ptr, mask_2047),
                )
            };

            let syms_lo = pack_syms16(e0, e1, e2, e3, vflip);
            let syms_hi = pack_syms16(e4, e5, e6, e7, vflip);
            if base + 32 <= nbytes {
                // SAFETY: `base + 32 <= nbytes`.
                unsafe {
                    vst1q_u8(out.add(base), syms_lo);
                    vst1q_u8(out.add(base + 16), syms_hi);
                }
            } else {
                let mut tmp = [0u8; 32];
                // SAFETY: `tmp` holds 32 bytes and `nbytes - base < 32` is within `out[..nbytes]`.
                unsafe {
                    vst1q_u8(tmp.as_mut_ptr(), syms_lo);
                    vst1q_u8(tmp.as_mut_ptr().add(16), syms_hi);
                    core::ptr::copy_nonoverlapping(tmp.as_ptr(), out.add(base), nbytes - base);
                }
            }

            if word_pos + 32 <= words.len() {
                let need0 = vcltq_u32(n0, v_rans_l);
                let need1 = vcltq_u32(n1, v_rans_l);
                let need2 = vcltq_u32(n2, v_rans_l);
                let need3 = vcltq_u32(n3, v_rans_l);
                let need4 = vcltq_u32(n4, v_rans_l);
                let need5 = vcltq_u32(n5, v_rans_l);
                let need6 = vcltq_u32(n6, v_rans_l);
                let need7 = vcltq_u32(n7, v_rans_l);
                let (m8, pfx) = pack_8_masks4_neon(
                    need0, need1, need2, need3, need4, need5, need6, need7, vweights4,
                );
                // SAFETY: `word_pos + 32 <= words.len()`, and each group's prefix offset is `<= 28`,
                // so `word_off + 4 <= words.len()` holds for all 8 independent calls.
                unsafe {
                    s0 = rans_renorm4_at(n0, need0, (m8 & 0xF) as usize, zero8, w_bytes, word_pos);
                    s1 = rans_renorm4_at(
                        n1,
                        need1,
                        ((m8 >> 8) & 0xF) as usize,
                        zero8,
                        w_bytes,
                        word_pos + ((pfx & 0xFF) as usize),
                    );
                    s2 = rans_renorm4_at(
                        n2,
                        need2,
                        ((m8 >> 16) & 0xF) as usize,
                        zero8,
                        w_bytes,
                        word_pos + (((pfx >> 8) & 0xFF) as usize),
                    );
                    s3 = rans_renorm4_at(
                        n3,
                        need3,
                        ((m8 >> 24) & 0xF) as usize,
                        zero8,
                        w_bytes,
                        word_pos + (((pfx >> 16) & 0xFF) as usize),
                    );
                    s4 = rans_renorm4_at(
                        n4,
                        need4,
                        ((m8 >> 32) & 0xF) as usize,
                        zero8,
                        w_bytes,
                        word_pos + (((pfx >> 24) & 0xFF) as usize),
                    );
                    s5 = rans_renorm4_at(
                        n5,
                        need5,
                        ((m8 >> 40) & 0xF) as usize,
                        zero8,
                        w_bytes,
                        word_pos + (((pfx >> 32) & 0xFF) as usize),
                    );
                    s6 = rans_renorm4_at(
                        n6,
                        need6,
                        ((m8 >> 48) & 0xF) as usize,
                        zero8,
                        w_bytes,
                        word_pos + (((pfx >> 40) & 0xFF) as usize),
                    );
                    s7 = rans_renorm4_at(
                        n7,
                        need7,
                        ((m8 >> 56) & 0xF) as usize,
                        zero8,
                        w_bytes,
                        word_pos + (((pfx >> 48) & 0xFF) as usize),
                    );
                }
                word_pos += (pfx >> 56) as usize;
            } else {
                // SAFETY: `rans_renorm4_checked` bounds-checks `word_pos < words.len()`.
                unsafe {
                    s0 = rans_renorm4_checked(n0, rans_l, words, &mut word_pos)?;
                    s1 = rans_renorm4_checked(n1, rans_l, words, &mut word_pos)?;
                    s2 = rans_renorm4_checked(n2, rans_l, words, &mut word_pos)?;
                    s3 = rans_renorm4_checked(n3, rans_l, words, &mut word_pos)?;
                    s4 = rans_renorm4_checked(n4, rans_l, words, &mut word_pos)?;
                    s5 = rans_renorm4_checked(n5, rans_l, words, &mut word_pos)?;
                    s6 = rans_renorm4_checked(n6, rans_l, words, &mut word_pos)?;
                    s7 = rans_renorm4_checked(n7, rans_l, words, &mut word_pos)?;
                }
            }
        }
        base += 32;
    }

    let sp_mut = states.as_mut_ptr();
    // SAFETY: `states` has 32 `u32` elements.
    unsafe {
        vst1q_u32(sp_mut, s0);
        vst1q_u32(sp_mut.add(4), s1);
        vst1q_u32(sp_mut.add(8), s2);
        vst1q_u32(sp_mut.add(12), s3);
        vst1q_u32(sp_mut.add(16), s4);
        vst1q_u32(sp_mut.add(20), s5);
        vst1q_u32(sp_mut.add(24), s6);
        vst1q_u32(sp_mut.add(28), s7);
    }
    Some(word_pos)
}

#[cfg(target_endian = "little")]
#[repr(align(16))]
struct EmitShuf4([[u8; 16]; 16]);

/// Compacts the low `u16` of each selected `u32` lane (`mask` in `0..16`) into contiguous bytes at
/// the start of the 8-byte low half.
#[cfg(target_endian = "little")]
static EMIT_SHUF4: EmitShuf4 = {
    let mut tab = [[0xFFu8; 16]; 16];
    let mut mask = 0usize;
    while mask < 16 {
        let mut rank = 0usize;
        let mut lane = 0usize;
        while lane < 4 {
            if ((mask >> lane) & 1) != 0 {
                tab[mask][rank * 2] = (lane * 4) as u8;
                tab[mask][rank * 2 + 1] = (lane * 4 + 1) as u8;
                rank += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    EmitShuf4(tab)
};

#[cfg(target_endian = "little")]
#[target_feature(enable = "neon")]
#[inline]
fn rev4_u32(v: uint32x4_t) -> uint32x4_t {
    let r = vrev64q_u32(v);
    vextq_u32::<2>(r, r)
}

#[cfg(target_endian = "little")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn rans_enc_advance4(
    st: &mut uint32x4_t,
    slots: &[RansEncSlot16; 256],
    b_hi3: u8,
    b_hi2: u8,
    b_hi1: u8,
    b_lo0: u8,
    mask_u16: uint32x4_t,
) -> uint32x4_t {
    let sp = slots.as_ptr();
    // SAFETY: `b_*` are `u8`s (`< 256`), indexing the 16-byte-aligned 256-entry `slots` array.
    let (r0, r1, r2, r3) = unsafe {
        (
            vld1q_u32(sp.add(usize::from(b_hi3)).cast()),
            vld1q_u32(sp.add(usize::from(b_hi2)).cast()),
            vld1q_u32(sp.add(usize::from(b_hi1)).cast()),
            vld1q_u32(sp.add(usize::from(b_lo0)).cast()),
        )
    };
    let t0 = vtrn1q_u32(r0, r1);
    let t1 = vtrn2q_u32(r0, r1);
    let t2 = vtrn1q_u32(r2, r3);
    let t3 = vtrn2q_u32(r2, r3);
    let x_max = vreinterpretq_u32_u64(vzip1q_u64(
        vreinterpretq_u64_u32(t0),
        vreinterpretq_u64_u32(t2),
    ));
    let neg_sh: int32x4_t = vreinterpretq_s32_u64(vzip2q_u64(
        vreinterpretq_u64_u32(t0),
        vreinterpretq_u64_u32(t2),
    ));
    let mul32 = vreinterpretq_u32_u64(vzip1q_u64(
        vreinterpretq_u64_u32(t1),
        vreinterpretq_u64_u32(t3),
    ));
    let freq_cum = vreinterpretq_u32_u64(vzip2q_u64(
        vreinterpretq_u64_u32(t1),
        vreinterpretq_u64_u32(t3),
    ));

    let need = vcgeq_u32(*st, x_max);
    let s = vbslq_u32(need, vshrq_n_u32::<16>(*st), *st);
    let p_lo = vmull_u32(vget_low_u32(s), vget_low_u32(mul32));
    let p_hi = vmull_high_u32(s, mul32);
    let q_lo = vshlq_u64(p_lo, vmovl_s32(vget_low_s32(neg_sh)));
    let q_hi = vshlq_u64(p_hi, vmovl_high_s32(neg_sh));
    let q = vuzp1q_u32(vreinterpretq_u32_u64(q_lo), vreinterpretq_u32_u64(q_hi));
    let freq = vandq_u32(freq_cum, mask_u16);
    let cum = vshrq_n_u32::<16>(freq_cum);
    let rem = vmlsq_u32(s, q, freq);
    *st = vaddq_u32(vaddq_u32(vshlq_n_u32::<11>(q), cum), rem);
    need
}

#[cfg(target_endian = "little")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn rans_emit4_at(old_st: uint32x4_t, m4: usize, dst: *mut u16) {
    // SAFETY: `m4 < 16`, and caller reserved 16 overhang `u16` words past the maximum write cursor.
    unsafe {
        let shuf = vld1q_u8(EMIT_SHUF4.0[m4].as_ptr());
        let packed = vqtbl1q_u8(vreinterpretq_u8_u32(old_st), shuf);
        vst1_u8(dst.cast(), vget_low_u8(packed));
    }
}

#[cfg(target_endian = "little")]
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn rans_enc_stripe32(
    s0: &mut uint32x4_t,
    s1: &mut uint32x4_t,
    s2: &mut uint32x4_t,
    s3: &mut uint32x4_t,
    s4: &mut uint32x4_t,
    s5: &mut uint32x4_t,
    s6: &mut uint32x4_t,
    s7: &mut uint32x4_t,
    slots: &[RansEncSlot16; 256],
    stripe: &[u8; 32],
    flip: u8,
    vweights4: uint8x16_t,
    mask_u16: uint32x4_t,
    out: *mut u16,
    written: &mut usize,
) {
    let (o7, o6, o5, o4, o3, o2, o1, o0) = (*s7, *s6, *s5, *s4, *s3, *s2, *s1, *s0);
    // SAFETY: Caller upholds NEON and `out` overhang preconditions.
    let (n7, n6, n5, n4, n3, n2, n1, n0) = unsafe {
        (
            rans_enc_advance4(
                s7,
                slots,
                stripe[31] ^ flip,
                stripe[30] ^ flip,
                stripe[29] ^ flip,
                stripe[28] ^ flip,
                mask_u16,
            ),
            rans_enc_advance4(
                s6,
                slots,
                stripe[27] ^ flip,
                stripe[26] ^ flip,
                stripe[25] ^ flip,
                stripe[24] ^ flip,
                mask_u16,
            ),
            rans_enc_advance4(
                s5,
                slots,
                stripe[23] ^ flip,
                stripe[22] ^ flip,
                stripe[21] ^ flip,
                stripe[20] ^ flip,
                mask_u16,
            ),
            rans_enc_advance4(
                s4,
                slots,
                stripe[19] ^ flip,
                stripe[18] ^ flip,
                stripe[17] ^ flip,
                stripe[16] ^ flip,
                mask_u16,
            ),
            rans_enc_advance4(
                s3,
                slots,
                stripe[15] ^ flip,
                stripe[14] ^ flip,
                stripe[13] ^ flip,
                stripe[12] ^ flip,
                mask_u16,
            ),
            rans_enc_advance4(
                s2,
                slots,
                stripe[11] ^ flip,
                stripe[10] ^ flip,
                stripe[9] ^ flip,
                stripe[8] ^ flip,
                mask_u16,
            ),
            rans_enc_advance4(
                s1,
                slots,
                stripe[7] ^ flip,
                stripe[6] ^ flip,
                stripe[5] ^ flip,
                stripe[4] ^ flip,
                mask_u16,
            ),
            rans_enc_advance4(
                s0,
                slots,
                stripe[3] ^ flip,
                stripe[2] ^ flip,
                stripe[1] ^ flip,
                stripe[0] ^ flip,
                mask_u16,
            ),
        )
    };

    // Pack all 8 4-lane renormalization masks (`s7..s0` emission order) into one `u64` and compute
    // all 8 store offsets in a single prefix-sum multiply (`1` `vcnt` + `2` `fmov`s instead of `8`
    // serial `vaddvq_u32` + `fmov` steps).
    let (m8_u64, pfx) = pack_8_masks4_neon(n7, n6, n5, n4, n3, n2, n1, n0, vweights4);
    let base = *written;
    unsafe {
        rans_emit4_at(o7, (m8_u64 & 0xF) as usize, out.add(base));
        rans_emit4_at(
            o6,
            ((m8_u64 >> 8) & 0xF) as usize,
            out.add(base + (pfx & 0xFF) as usize),
        );
        rans_emit4_at(
            o5,
            ((m8_u64 >> 16) & 0xF) as usize,
            out.add(base + ((pfx >> 8) & 0xFF) as usize),
        );
        rans_emit4_at(
            o4,
            ((m8_u64 >> 24) & 0xF) as usize,
            out.add(base + ((pfx >> 16) & 0xFF) as usize),
        );
        rans_emit4_at(
            o3,
            ((m8_u64 >> 32) & 0xF) as usize,
            out.add(base + ((pfx >> 24) & 0xFF) as usize),
        );
        rans_emit4_at(
            o2,
            ((m8_u64 >> 40) & 0xF) as usize,
            out.add(base + ((pfx >> 32) & 0xFF) as usize),
        );
        rans_emit4_at(
            o1,
            ((m8_u64 >> 48) & 0xF) as usize,
            out.add(base + ((pfx >> 40) & 0xFF) as usize),
        );
        rans_emit4_at(
            o0,
            ((m8_u64 >> 56) & 0xF) as usize,
            out.add(base + ((pfx >> 48) & 0xFF) as usize),
        );
    }
    *written = base + ((pfx >> 56) as usize);
}

/// Register-resident NEON 32-lane static byte-rANS encoder: keeps all 32 states in 8 reversed
/// `uint32x4_t` registers, compacts renormalization `u16` words via `vqtbl1q_u8`, and performs
/// exact 32-bit reciprocal division via `vmull_u32` + `vshlq_u64`.
///
/// # Safety
/// `bm` must be non-empty and `out` must be valid for `bm.len().div_ceil(32) * 32 + 16` `u16` writes.
#[cfg(target_endian = "little")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn encode_byte_rans_neon(
    bm: &[u8],
    flip: u8,
    tail_mask: u8,
    slots: &[RansEncSlot16; 256],
    states: &mut [u32; 32],
    out: *mut u16,
) -> usize {
    let sp = states.as_ptr();
    // SAFETY: `states` has 32 `u32`s and `WEIGHTS4_U8` has 16 `u8`s.
    let (mut s0, mut s1, mut s2, mut s3, mut s4, mut s5, mut s6, mut s7, vweights4) = unsafe {
        (
            rev4_u32(vld1q_u32(sp)),
            rev4_u32(vld1q_u32(sp.add(4))),
            rev4_u32(vld1q_u32(sp.add(8))),
            rev4_u32(vld1q_u32(sp.add(12))),
            rev4_u32(vld1q_u32(sp.add(16))),
            rev4_u32(vld1q_u32(sp.add(20))),
            rev4_u32(vld1q_u32(sp.add(24))),
            rev4_u32(vld1q_u32(sp.add(28))),
            vld1q_u8(WEIGHTS4_U8.as_ptr()),
        )
    };
    let mask_u16 = vdupq_n_u32(0xFFFF);
    let nbytes = bm.len();
    let n_stripes = nbytes.div_ceil(32);
    let last_base = (n_stripes - 1) * 32;
    let mut tail_stripe = [0u8; 32];
    for (dst, &b) in tail_stripe.iter_mut().zip(&bm[last_base..nbytes]) {
        *dst = b ^ flip;
    }
    tail_stripe[nbytes - 1 - last_base] &= tail_mask;

    let mut written = 0usize;
    // SAFETY: `out` has capacity for all stripes plus 16 overhang words.
    unsafe {
        rans_enc_stripe32(
            &mut s0,
            &mut s1,
            &mut s2,
            &mut s3,
            &mut s4,
            &mut s5,
            &mut s6,
            &mut s7,
            slots,
            &tail_stripe,
            0,
            vweights4,
            mask_u16,
            out,
            &mut written,
        );
    }

    let (full_chunks, _) = bm[..last_base].as_chunks::<32>();
    for chunk in full_chunks.iter().rev() {
        // SAFETY: Same capacity invariant across the remaining full stripes.
        unsafe {
            rans_enc_stripe32(
                &mut s0,
                &mut s1,
                &mut s2,
                &mut s3,
                &mut s4,
                &mut s5,
                &mut s6,
                &mut s7,
                slots,
                chunk,
                flip,
                vweights4,
                mask_u16,
                out,
                &mut written,
            );
        }
    }

    let sp_mut = states.as_mut_ptr();
    // SAFETY: `states` has 32 `u32` elements.
    unsafe {
        vst1q_u32(sp_mut, rev4_u32(s0));
        vst1q_u32(sp_mut.add(4), rev4_u32(s1));
        vst1q_u32(sp_mut.add(8), rev4_u32(s2));
        vst1q_u32(sp_mut.add(12), rev4_u32(s3));
        vst1q_u32(sp_mut.add(16), rev4_u32(s4));
        vst1q_u32(sp_mut.add(20), rev4_u32(s5));
        vst1q_u32(sp_mut.add(24), rev4_u32(s6));
        vst1q_u32(sp_mut.add(28), rev4_u32(s7));
    }
    written
}

/// Reverses `words_rev` (`u16` words) and writes them in little-endian byte order to `dst_bytes`,
/// 8 words (`16` bytes) per NEON `vrev64q_u16` + `vextq_u16::<4>` vector store.
///
/// # Safety
/// `dst_bytes` must be valid for `words_rev.len() * 2` byte writes.
#[cfg(target_endian = "little")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn reverse_copy_u16_le_neon(words_rev: &[u16], dst_bytes: *mut u8) {
    let mut i = words_rev.len();
    let mut out_off = 0usize;
    let src_ptr = words_rev.as_ptr();
    while i >= 16 {
        i -= 16;
        // SAFETY: `i + 16 <= words_rev.len()` and `out_off + 32 <= words_rev.len() * 2`.
        unsafe {
            let v_lo = vld1q_u16(src_ptr.add(i));
            let v_hi = vld1q_u16(src_ptr.add(i + 8));
            let r_hi = vrev64q_u16(v_hi);
            let r_lo = vrev64q_u16(v_lo);
            vst1q_u8(
                dst_bytes.add(out_off),
                vreinterpretq_u8_u16(vextq_u16::<4>(r_hi, r_hi)),
            );
            vst1q_u8(
                dst_bytes.add(out_off + 16),
                vreinterpretq_u8_u16(vextq_u16::<4>(r_lo, r_lo)),
            );
        }
        out_off += 32;
    }
    if i >= 8 {
        i -= 8;
        // SAFETY: `i + 8 <= words_rev.len()` and `out_off + 16 <= words_rev.len() * 2`.
        unsafe {
            let v = vld1q_u16(src_ptr.add(i));
            let r = vrev64q_u16(v);
            vst1q_u8(
                dst_bytes.add(out_off),
                vreinterpretq_u8_u16(vextq_u16::<4>(r, r)),
            );
        }
        out_off += 16;
    }
    while i > 0 {
        i -= 1;
        let bytes = words_rev[i].to_le_bytes();
        // SAFETY: `out_off + 2 <= words_rev.len() * 2`.
        unsafe {
            *dst_bytes.add(out_off) = bytes[0];
            *dst_bytes.add(out_off + 1) = bytes[1];
        }
        out_off += 2;
    }
}

/// Counts `[w == 0, w == 1, w == 2, w == 3, w == 8]` where `w = (b ^ flip).count_ones()` across
/// `bytes` in NEON registers with zero stack memory.
#[target_feature(enable = "neon")]
pub(super) unsafe fn count_pop01238_bytes_neon(bytes: &[u8], flip: u8) -> [usize; 5] {
    let zero = vdupq_n_u8(0);
    let ff = vdupq_n_u8(0xFF);
    let (use_raw_invert, t0, t1, t2, t3, t8) = match flip {
        0x00 => (true, zero, vdupq_n_u8(1), vdupq_n_u8(2), vdupq_n_u8(3), ff),
        0xFF => (true, ff, vdupq_n_u8(7), vdupq_n_u8(6), vdupq_n_u8(5), zero),
        _ => (false, zero, vdupq_n_u8(1), vdupq_n_u8(2), vdupq_n_u8(3), ff),
    };
    let vflip = vdupq_n_u8(flip);
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let mut pos = 0usize;
    let mut totals = [0usize; 5];

    // Drain u8 lane counters every `120 * 32 = 3,840` bytes (`240 <= 255` vectors per drain),
    // combining each pair of `-1` (`0xFF`) equality masks via `vaddq_u8` before `vsubq_u8` to
    // halve accumulator dependency chains.
    while pos + 32 <= len {
        let round_end = (len - pos).min(120 * 32) & !31;
        let stop = pos + round_end;
        let mut c0 = zero;
        let mut c1 = zero;
        let mut c2 = zero;
        let mut c3 = zero;
        let mut c8 = zero;
        while pos < stop {
            // SAFETY: `pos + 32 <= stop <= len`.
            let (v0, v1) = unsafe { (vld1q_u8(ptr.add(pos)), vld1q_u8(ptr.add(pos + 16))) };
            let (x0, x1) = if use_raw_invert {
                (v0, v1)
            } else {
                (veorq_u8(v0, vflip), veorq_u8(v1, vflip))
            };
            let w0 = vcntq_u8(x0);
            let w1 = vcntq_u8(x1);
            c0 = vsubq_u8(c0, vaddq_u8(vceqq_u8(x0, t0), vceqq_u8(x1, t0)));
            c1 = vsubq_u8(c1, vaddq_u8(vceqq_u8(w0, t1), vceqq_u8(w1, t1)));
            c2 = vsubq_u8(c2, vaddq_u8(vceqq_u8(w0, t2), vceqq_u8(w1, t2)));
            c3 = vsubq_u8(c3, vaddq_u8(vceqq_u8(w0, t3), vceqq_u8(w1, t3)));
            c8 = vsubq_u8(c8, vaddq_u8(vceqq_u8(x0, t8), vceqq_u8(x1, t8)));
            pos += 32;
        }
        totals[0] += vaddlvq_u16(vpaddlq_u8(c0)) as usize;
        totals[1] += vaddlvq_u16(vpaddlq_u8(c1)) as usize;
        totals[2] += vaddlvq_u16(vpaddlq_u8(c2)) as usize;
        totals[3] += vaddlvq_u16(vpaddlq_u8(c3)) as usize;
        totals[4] += vaddlvq_u16(vpaddlq_u8(c8)) as usize;
    }

    if pos + 16 <= len {
        // SAFETY: `pos + 16 <= len`.
        let v = unsafe { vld1q_u8(ptr.add(pos)) };
        let x = if use_raw_invert {
            v
        } else {
            veorq_u8(v, vflip)
        };
        let w = vcntq_u8(x);
        totals[0] += vaddlvq_u16(vpaddlq_u8(vsubq_u8(zero, vceqq_u8(x, t0)))) as usize;
        totals[1] += vaddlvq_u16(vpaddlq_u8(vsubq_u8(zero, vceqq_u8(w, t1)))) as usize;
        totals[2] += vaddlvq_u16(vpaddlq_u8(vsubq_u8(zero, vceqq_u8(w, t2)))) as usize;
        totals[3] += vaddlvq_u16(vpaddlq_u8(vsubq_u8(zero, vceqq_u8(w, t3)))) as usize;
        totals[4] += vaddlvq_u16(vpaddlq_u8(vsubq_u8(zero, vceqq_u8(x, t8)))) as usize;
        pos += 16;
    }

    for &b in &bytes[pos..] {
        let w = (b ^ flip).count_ones();
        match w {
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

/// Counts exactly while avoiding updates for a sampled dominant byte. Rejection leaves counts
/// untouched. The probe selects a counting strategy; it never approximates frequencies.
///
/// # Safety
/// The caller guarantees NEON, little-endian byte order, and at least 16 input bytes.
#[target_feature(enable = "neon")]
#[cfg(target_endian = "little")]
pub(super) unsafe fn histogram_dominant_neon(bytes: &[u8], counts: &mut [u64; 256]) -> bool {
    let step = (bytes.len() - 16) / 7;
    let mut candidate = 0u8;
    let mut vote = 0u8;
    for i in 0..8 {
        let b = bytes[i * step];
        if vote == 0 {
            candidate = b;
            vote = 1;
        } else if b == candidate {
            vote += 1;
        } else {
            vote -= 1;
        }
    }
    let common = vdupq_n_u8(candidate);
    let mut misses = 0usize;
    for i in 0..8 {
        // SAFETY: i <= 7 and 7 * step <= bytes.len() - 16.
        let v = unsafe { vld1q_u8(bytes.as_ptr().add(i * step)) };
        misses += 16 - usize::from(vaddvq_u8(vshrq_n_u8::<7>(vceqq_u8(v, common))));
        if misses > 16 {
            return false;
        }
    }
    // Keep the large scratch frame out of the rejected-probe path.
    // SAFETY: NEON is enabled; both specializations count the complete input exactly.
    unsafe {
        if candidate == 0 {
            histogram_dominant_count_neon::<true>(bytes, candidate, counts);
        } else {
            histogram_dominant_count_neon::<false>(bytes, candidate, counts);
        }
    }
    true
}

#[inline(never)]
#[target_feature(enable = "neon")]
#[cfg(target_endian = "little")]
unsafe fn histogram_dominant_count_neon<const ZERO: bool>(
    bytes: &[u8],
    candidate: u8,
    counts: &mut [u64; 256],
) {
    let candidate = if ZERO { 0 } else { candidate };
    let common = vdupq_n_u8(candidate);
    // SAFETY: BIT_WEIGHTS_16 has 16 initialized bytes.
    let weights = unsafe { vld1q_u8(BIT_WEIGHTS_16.as_ptr()) };
    // Each stripe and the skipped-byte total are bounded by the chunk length.
    for sub in bytes.chunks(1usize << 30) {
        let mut stripes = [[0u32; 272]; 8];
        let mut skipped = 0usize;
        macro_rules! count_word {
            ($w:expr, $inc:expr) => {{
                let w: u64 = $w;
                let inc: u32 = $inc;
                stripes[0][(w & 255) as usize] += inc;
                stripes[1][((w >> 8) & 255) as usize] += inc;
                stripes[2][((w >> 16) & 255) as usize] += inc;
                stripes[3][((w >> 24) & 255) as usize] += inc;
                stripes[4][((w >> 32) & 255) as usize] += inc;
                stripes[5][((w >> 40) & 255) as usize] += inc;
                stripes[6][((w >> 48) & 255) as usize] += inc;
                stripes[7][(w >> 56) as usize] += inc;
            }};
        }
        let (blocks, tail) = sub.as_chunks::<64>();
        let mut block_idx = 0;
        while block_idx < blocks.len() {
            let block = &blocks[block_idx];
            block_idx += 1;
            let ptr = block.as_ptr();
            // SAFETY: block contains all 64 bytes read by these four loads.
            let (a, b, c, d) = unsafe {
                (
                    vld1q_u8(ptr),
                    vld1q_u8(ptr.add(16)),
                    vld1q_u8(ptr.add(32)),
                    vld1q_u8(ptr.add(48)),
                )
            };
            let diff = vorrq_u8(
                vorrq_u8(veorq_u8(a, common), veorq_u8(b, common)),
                vorrq_u8(veorq_u8(c, common), veorq_u8(d, common)),
            );
            if vmaxvq_u8(diff) == 0 {
                skipped += 64;
                continue;
            }
            let m0 = vandq_u8(vmvnq_u8(vceqq_u8(a, common)), weights);
            let m1 = vandq_u8(vmvnq_u8(vceqq_u8(b, common)), weights);
            let m2 = vandq_u8(vmvnq_u8(vceqq_u8(c, common)), weights);
            let m3 = vandq_u8(vmvnq_u8(vceqq_u8(d, common)), weights);
            let half = vpaddq_u8(vpaddq_u8(m0, m1), vpaddq_u8(m2, m3));
            let mut mask = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(half, half)));
            // A sampled common byte can be absent from a long run elsewhere. Preserve
            // repeated-word coalescing for those runs instead of doing dense updates.
            if mask == u64::MAX {
                let word = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(a));
                let pattern = vreinterpretq_u8_u64(vdupq_n_u64(word));
                let diff = vorrq_u8(
                    vorrq_u8(veorq_u8(a, pattern), veorq_u8(b, pattern)),
                    vorrq_u8(veorq_u8(c, pattern), veorq_u8(d, pattern)),
                );
                if vmaxvq_u8(diff) == 0 {
                    // SAFETY: NEON is enabled and the remaining slice contains whole blocks.
                    let extra = unsafe { repeated_word_prefix64_neon(&blocks[block_idx..], word) };
                    block_idx += extra;
                    count_word!(word, ((extra + 1) * 8) as u32);
                    continue;
                }
            }
            // Sparse masks avoid stores for the common byte. Dense masks use all eight
            // stripes so a misleading probe does not serialize updates in one counter.
            let minority = mask.count_ones() as usize;
            if minority <= 16 {
                let mut stripe = 0usize;
                while mask != 0 {
                    let pos = mask.trailing_zeros() as usize;
                    stripes[stripe][usize::from(block[pos])] += 1;
                    stripe = (stripe + 1) & 7;
                    mask &= mask - 1;
                }
                skipped += 64 - minority;
            } else {
                for &word in block.as_chunks::<8>().0 {
                    count_word!(u64::from_le_bytes(word), 1);
                }
            }
        }
        for &b in tail {
            stripes[0][usize::from(b)] += 1;
        }
        for i in 0..256 {
            let sum: u64 = stripes.iter().map(|stripe| u64::from(stripe[i])).sum();
            counts[i] = counts[i].saturating_add(sum);
        }
        counts[usize::from(candidate)] =
            counts[usize::from(candidate)].saturating_add(skipped as u64);
    }
}

/// The caller guarantees little-endian NEON and complete 64-byte blocks.
#[target_feature(enable = "neon")]
#[inline]
#[cfg(target_endian = "little")]
unsafe fn repeated_word_prefix64_neon(blocks: &[[u8; 64]], word: u64) -> usize {
    let pattern = vreinterpretq_u8_u64(vdupq_n_u64(word));
    let mut matched = 0;
    for block in blocks {
        let ptr = block.as_ptr();
        // SAFETY: block contains all 64 bytes read by these four loads.
        let (a, b, c, d) = unsafe {
            (
                vld1q_u8(ptr),
                vld1q_u8(ptr.add(16)),
                vld1q_u8(ptr.add(32)),
                vld1q_u8(ptr.add(48)),
            )
        };
        let diff = vorrq_u8(
            vorrq_u8(veorq_u8(a, pattern), veorq_u8(b, pattern)),
            vorrq_u8(veorq_u8(c, pattern), veorq_u8(d, pattern)),
        );
        if vmaxvq_u8(diff) != 0 {
            break;
        }
        matched += 1;
    }
    matched
}

/// Dense min-plus updates for the shallow flat-tree builder. Product bounds are established
/// by its scaled histogram; saturating addition keeps unreachable `u32::MAX` states unreachable.
#[target_feature(enable = "neon")]
pub(super) unsafe fn shallow_cost_row_neon(
    source: &[u32],
    prefix: &[u32],
    count: usize,
    unit: u32,
    destination: &mut [u32],
) -> usize {
    let unit = vdupq_n_u32(unit);
    let mut k = 0;
    while k + 4 <= source.len() {
        // SAFETY: The dispatcher checked source/destination lengths and prefix overhang.
        unsafe {
            let base = vld1q_u32(source.as_ptr().add(k));
            let low = vld1q_u32(prefix.as_ptr().add(k));
            let high = vld1q_u32(prefix.as_ptr().add(k + count));
            let weight = core::arch::aarch64::vsubq_u32(high, low);
            let cost =
                core::arch::aarch64::vqaddq_u32(base, core::arch::aarch64::vmulq_u32(weight, unit));
            let dst = destination.as_mut_ptr().add(k);
            let old = vld1q_u32(dst);
            vst1q_u32(dst, core::arch::aarch64::vminq_u32(cost, old));
        }
        k += 4;
    }
    k
}
