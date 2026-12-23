// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! NEON merge kernels (`merge_vec_vec`, `merge_cst_side`, `merge_cst_cst`).

use core::arch::aarch64::uint8x8_t;
use core::arch::aarch64::uint8x16_t;
use core::arch::aarch64::uint8x16x2_t;
#[cfg(target_endian = "little")]
use core::arch::aarch64::uint64x2_t;
use core::arch::aarch64::vabdq_s8;
use core::arch::aarch64::vbslq_u8;
use core::arch::aarch64::vcnt_u8;
use core::arch::aarch64::vcntq_u8;
use core::arch::aarch64::vcombine_u8;
use core::arch::aarch64::vdup_n_u8;
use core::arch::aarch64::vdupq_n_u8;
use core::arch::aarch64::vdupq_n_u16;
use core::arch::aarch64::vget_lane_u64;
use core::arch::aarch64::vget_low_u8;
#[cfg(target_endian = "little")]
use core::arch::aarch64::vgetq_lane_u64;
use core::arch::aarch64::vld1_u8;
use core::arch::aarch64::vld1q_s8;
use core::arch::aarch64::vld1q_u8;
use core::arch::aarch64::vmvn_u8;
use core::arch::aarch64::vqtbl1q_u8;
use core::arch::aarch64::vqtbl2q_u8;
use core::arch::aarch64::vreinterpret_u64_u8;
use core::arch::aarch64::vreinterpretq_u8_s8;
use core::arch::aarch64::vreinterpretq_u8_u16;
#[cfg(target_endian = "little")]
use core::arch::aarch64::vreinterpretq_u64_u8;
use core::arch::aarch64::vsetq_lane_u16;
use core::arch::aarch64::vst1_u8;
use core::arch::aarch64::vst1q_u8;
use core::arch::aarch64::vtstq_u8;

use super::BIT_WEIGHTS_16;

use super::super::POPCNT8;
use super::super::merge_cst_side_tail_raw;
use super::super::merge_vec_vec_tail_raw;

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

/// Use the normal eight-lane shuffle for the last partial bitmap byte.
/// Bits above the logical end must not contribute to the consumed count.
///
/// # Safety
/// `rem` is in 1..8 and `dst` has room for exactly those remaining symbols.
#[inline]
unsafe fn merge_partial_byte(
    bits: u8,
    rem: usize,
    dst: *mut u8,
    shuffle: impl FnOnce(*mut u8, usize),
) -> usize {
    debug_assert!((1..8).contains(&rem));
    let mask = bits & ((1 << rem) - 1);
    let mut tail = [0u8; 8];
    shuffle(tail.as_mut_ptr(), usize::from(mask));
    // SAFETY: All source loads are complete before writing the in-place result.
    // The local tail is disjoint from dst, which has rem writable bytes.
    unsafe { core::ptr::copy_nonoverlapping(tail.as_ptr(), dst, rem) };
    usize::from(POPCNT8[usize::from(mask)])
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
    if idx < k && k - idx < 8 && lc + 8 <= l_len && rc + 8 <= r_len {
        let bits = bm[idx >> 3];
        // SAFETY: The checks above cover both the remaining output and the eight-byte loads.
        return rc
            + unsafe {
                merge_partial_byte(bits, k - idx, out_ptr.add(idx), |dst, mask| {
                    merge_neon_8b_lo(dst, l_base.add(lc), r_base.add(rc), mask);
                })
            };
    }
    unsafe { merge_vec_vec_tail_raw(bm, idx, k, l_base, lc, l_len, r_base, rc, r_len, out_ptr) }
}

/// Keep two prefetched masks and their byte counts in vector registers. Extract each
/// group only when it is consumed, so the four-group pipeline needs fewer live GPRs.
#[cfg(target_endian = "little")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn load_mask_counts_pair(bm: *const u8) -> (uint64x2_t, uint64x2_t) {
    // Keep the explicit load. Replacing it with vld1q_u8 slowed the generic
    // AArch64 build on Dickens even when native builds were faster.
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
fn mask_prefix_from_pair<const LANE: i32>(masks: uint64x2_t, counts: uint64x2_t) -> (u64, u64) {
    // Each eight-byte lane sums to at most 64, so the prefix sums never carry.
    let mask = vgetq_lane_u64::<LANE>(masks);
    let pfx = vgetq_lane_u64::<LANE>(counts).wrapping_mul(0x0101_0101_0101_0101);
    (mask.to_le(), pfx)
}

/// NEON `SABD` two-table merge with a four-group pipeline for fully padded little-endian
/// inputs. Tight inputs take the checked loop and fall back to scalar when a load would overrun.
/// Returns the total right elements consumed (`rc`).
#[target_feature(enable = "neon")]
pub(in crate::simd) unsafe fn merge_vec_vec_neon(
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
            let (mask, pfx) = mask_prefix_from_pair::<0>($masks, $counts);
            unsafe { merge_vec_vec_neon_64b(o_ptr, l_ptr, r_ptr, mask, pfx) };
            let pop = (pfx >> 56) as usize;
            r_ptr = unsafe { r_ptr.add(pop) };
            l_ptr = unsafe { l_ptr.add(64 - pop) };
            o_ptr = unsafe { o_ptr.add(64) };
            let (mask, pfx) = mask_prefix_from_pair::<1>($masks, $counts);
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
    let mut rc = unsafe { r_ptr.offset_from(r_base) as usize };
    if idx < k {
        // SAFETY: Fewer than eight symbols remain and both inputs have 16 bytes of slack.
        rc += unsafe {
            merge_partial_byte(bm[idx >> 3], k - idx, out_ptr.add(idx), |dst, mask| {
                merge_neon_8b_lo(dst, l_ptr, r_ptr, mask);
            })
        };
    }
    rc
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
    if idx < k && k - idx < 8 && vc + 8 <= v_len {
        let raw = bm[idx >> 3];
        let bits = if INVERT { !raw } else { raw };
        // SAFETY: The checks above cover both the remaining output and the eight-byte loads.
        return vc
            + unsafe {
                merge_partial_byte(bits, k - idx, out_ptr.add(idx), |dst, mask| {
                    merge_cst_8b_lo(dst, v_base.add(vc), cst_vec, mask);
                })
            };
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
    let mut vc = unsafe { v_ptr.offset_from(v_base) as usize };
    if idx < k {
        let raw = bm[idx >> 3];
        let bits = if INVERT { !raw } else { raw };
        // SAFETY: Fewer than eight symbols remain and the input has 16 bytes of slack.
        vc += unsafe {
            merge_partial_byte(bits, k - idx, out_ptr.add(idx), |dst, mask| {
                merge_cst_8b_lo(dst, v_ptr, cst_vec, mask);
            })
        };
    }
    vc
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
    out_ptr: *mut u8,
) -> usize {
    unsafe { merge_cst_side_neon_fast::<INVERT, true>(bm, k, cst_sym, v_base, out_ptr) }
}

/// 1-iter software-pipelined NEON constant-plus-vector merge. Returns `vc` (vector elements consumed).
#[target_feature(enable = "neon")]
pub(in crate::simd) unsafe fn merge_cst_side_neon<const INVERT: bool>(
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
        return unsafe { merge_cst_side_neon_sparse::<INVERT>(bm, k, cst_sym, v_base, out_ptr) };
    }
    unsafe { merge_cst_side_neon_fast::<INVERT, false>(bm, k, cst_sym, v_base, out_ptr) }
}

/// Table-free D=1 `vqtbl1q` bit-spread `merge_cst_cst_neon` (`neon.h:297-334`).
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::simd) unsafe fn merge_cst_cst_neon(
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

    let l_vec = vdupq_n_u8(left_sym);
    let r_vec = vdupq_n_u8(right_sym);
    let dup0 = unsafe { vld1q_u8(DUP0.as_ptr()) };
    let dup1 = unsafe { vld1q_u8(DUP1.as_ptr()) };
    let dup2 = unsafe { vld1q_u8(DUP2.as_ptr()) };
    let dup3 = unsafe { vld1q_u8(DUP3.as_ptr()) };
    let bit_mask = unsafe { vld1q_u8(BIT_WEIGHTS_16.as_ptr()) };
    let bm_ptr = bm.as_ptr();
    let out_ptr = out.as_mut_ptr();
    if (1..16).contains(&k) {
        // Expand a short pair in a single vector. For k <= 8 the two
        // loads read the same byte and the high lanes are discarded.
        let bits = vcombine_u8(vdup_n_u8(bm[0]), vdup_n_u8(bm[(k - 1) >> 3]));
        let symbols = vbslq_u8(vtstq_u8(bits, bit_mask), r_vec, l_vec);
        let mut buf = [0; 16];
        // SAFETY: the local array holds all 16 lanes.
        unsafe { vst1q_u8(buf.as_mut_ptr(), symbols) };
        out[..k].copy_from_slice(&buf[..k]);
        return;
    }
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

#[repr(align(16))]
struct AlignedI8Table([[i8; 16]; 256]);

/// Low-byte shuffle table for NEON 2-source 16-byte merge (`src = {R16, L16}`), folded with
/// [`G_MERGE_SHUF1`] via `vabdq_s8(|shuf0 - shuf1|)`.
static G_MERGE_SHUF0: AlignedI8Table = build_merge_shuf0();

/// High-byte shuffle table for NEON 2-source 16-byte merge (`src = {R16, L16}`).
static G_MERGE_SHUF1: AlignedI8Table = build_merge_shuf1();

const fn build_merge_shuf0() -> AlignedI8Table {
    let mut tab = [[0i8; 16]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut pop = 0i8;
        let mut bit = 0usize;
        while bit < 8 {
            if ((mask >> bit) & 1) != 0 {
                tab[mask][bit] = pop;
                pop += 1;
            } else {
                tab[mask][bit] = -16 - (bit as i8) + pop;
            }
            bit += 1;
        }
        let mut hi = 8usize;
        while hi < 16 {
            tab[mask][hi] = pop;
            hi += 1;
        }
        mask += 1;
    }
    AlignedI8Table(tab)
}

const fn build_merge_shuf1() -> AlignedI8Table {
    let mut tab = [[0i8; 16]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut pop = 0i8;
        let mut bit = 0usize;
        while bit < 8 {
            if ((mask >> bit) & 1) != 0 {
                tab[mask][bit + 8] = -pop;
                pop += 1;
            } else {
                let val = -16 - (bit as i8) + pop;
                tab[mask][bit + 8] = 8 - val;
            }
            bit += 1;
        }
        mask += 1;
    }
    AlignedI8Table(tab)
}
