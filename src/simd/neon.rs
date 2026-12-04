// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! `aarch64` NEON SIMD decode and encode kernels for `vortex-pivco`.

#![expect(clippy::cast_possible_truncation)]

use super::RansEncSlot16;
use core::arch::aarch64::float32x4_t;
use core::arch::aarch64::int8x16_t;
use core::arch::aarch64::int32x4_t;
use core::arch::aarch64::int64x2_t;
use core::arch::aarch64::uint8x8_t;
use core::arch::aarch64::uint8x16_t;
use core::arch::aarch64::uint8x16x2_t;
use core::arch::aarch64::uint8x16x4_t;
use core::arch::aarch64::uint16x4_t;
use core::arch::aarch64::uint32x4_t;
use core::arch::aarch64::vabdq_s8;
use core::arch::aarch64::vaddlvq_u16;
use core::arch::aarch64::vaddq_f32;
use core::arch::aarch64::vaddq_u8;
use core::arch::aarch64::vaddq_u16;
use core::arch::aarch64::vaddq_u32;
use core::arch::aarch64::vaddv_u8;
use core::arch::aarch64::vand_u8;
use core::arch::aarch64::vandq_u8;
use core::arch::aarch64::vandq_u16;
use core::arch::aarch64::vandq_u32;
use core::arch::aarch64::vbic_u8;
use core::arch::aarch64::vbicq_u8;
use core::arch::aarch64::vbsl_u16;
use core::arch::aarch64::vbslq_f32;
use core::arch::aarch64::vbslq_u8;
use core::arch::aarch64::vbslq_u32;
use core::arch::aarch64::vceq_u8;
use core::arch::aarch64::vceqq_u8;
use core::arch::aarch64::vcge_u8;
use core::arch::aarch64::vcgeq_u8;
use core::arch::aarch64::vcgeq_u32;
use core::arch::aarch64::vcltq_f32;
use core::arch::aarch64::vcltq_u32;
use core::arch::aarch64::vcnt_u8;
use core::arch::aarch64::vcntq_u8;
use core::arch::aarch64::vcombine_u8;
use core::arch::aarch64::vcombine_u16;
use core::arch::aarch64::vcombine_u32;
use core::arch::aarch64::vcreate_u8;
use core::arch::aarch64::vdup_n_u8;
use core::arch::aarch64::vdup_n_u16;
use core::arch::aarch64::vdupq_n_f32;
use core::arch::aarch64::vdupq_n_u8;
use core::arch::aarch64::vdupq_n_u16;
use core::arch::aarch64::vdupq_n_u32;
use core::arch::aarch64::vdupq_n_u64;
use core::arch::aarch64::veor_u8;
use core::arch::aarch64::veorq_u8;
use core::arch::aarch64::vext_u16;
use core::arch::aarch64::vextq_f32;
use core::arch::aarch64::vextq_u16;
use core::arch::aarch64::vextq_u32;
use core::arch::aarch64::vfmaq_f32;
use core::arch::aarch64::vget_high_u8;
use core::arch::aarch64::vget_lane_u64;
use core::arch::aarch64::vget_low_s8;
use core::arch::aarch64::vget_low_s32;
use core::arch::aarch64::vget_low_u8;
use core::arch::aarch64::vget_low_u32;
use core::arch::aarch64::vgetq_lane_u16;
use core::arch::aarch64::vgetq_lane_u32;
use core::arch::aarch64::vgetq_lane_u64;
use core::arch::aarch64::vld1_dup_u32;
use core::arch::aarch64::vld1_lane_u32;
use core::arch::aarch64::vld1_u8;
use core::arch::aarch64::vld1q_dup_u32;
use core::arch::aarch64::vld1q_dup_u64;
use core::arch::aarch64::vld1q_f32;
use core::arch::aarch64::vld1q_lane_u32;
use core::arch::aarch64::vld1q_lane_u64;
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
use core::arch::aarch64::vmovl_u16;
use core::arch::aarch64::vmovn_u16;
use core::arch::aarch64::vmovn_u32;
use core::arch::aarch64::vmovn_u64;
use core::arch::aarch64::vmull_high_u32;
use core::arch::aarch64::vmull_u32;
use core::arch::aarch64::vmvn_u8;
use core::arch::aarch64::vmvnq_u8;
use core::arch::aarch64::vorr_u8;
use core::arch::aarch64::vorr_u16;
use core::arch::aarch64::vorrq_u8;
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
use core::arch::aarch64::vreinterpretq_s32_u32;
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
use core::arch::aarch64::vreinterpretq_u64_u8;
use core::arch::aarch64::vreinterpretq_u64_u32;
use core::arch::aarch64::vrev64q_u16;
use core::arch::aarch64::vrev64q_u32;
use core::arch::aarch64::vsetq_lane_s64;
use core::arch::aarch64::vsetq_lane_u8;
use core::arch::aarch64::vsetq_lane_u32;
use core::arch::aarch64::vsetq_lane_u64;
use core::arch::aarch64::vshl_u8;
use core::arch::aarch64::vshlq_n_u32;
use core::arch::aarch64::vshlq_u8;
use core::arch::aarch64::vshlq_u16;
use core::arch::aarch64::vshlq_u32;
use core::arch::aarch64::vshlq_u64;
use core::arch::aarch64::vshr_n_u8;
use core::arch::aarch64::vshrq_n_s32;
use core::arch::aarch64::vshrq_n_u8;
use core::arch::aarch64::vshrq_n_u32;
use core::arch::aarch64::vshrq_n_u64;
use core::arch::aarch64::vsliq_n_u8;
use core::arch::aarch64::vsriq_n_u8;
use core::arch::aarch64::vst1_u8;
use core::arch::aarch64::vst1q_f32;
use core::arch::aarch64::vst1q_u8;
use core::arch::aarch64::vst1q_u32;
use core::arch::aarch64::vsub_u8;
use core::arch::aarch64::vsubq_u8;
use core::arch::aarch64::vsubq_u32;
use core::arch::aarch64::vtbl1_u8;
use core::arch::aarch64::vtrn1q_u32;
use core::arch::aarch64::vtrn2q_u32;
use core::arch::aarch64::vtstq_u8;
use core::arch::aarch64::vuzp1q_u8;
use core::arch::aarch64::vuzp1q_u16;
use core::arch::aarch64::vuzp1q_u32;
use core::arch::aarch64::vuzp2q_u8;
use core::arch::aarch64::vuzp2q_u16;
use core::arch::aarch64::vuzp2q_u32;
use core::arch::aarch64::vzip1q_u8;
use core::arch::aarch64::vzip1q_u16;
use core::arch::aarch64::vzip1q_u64;
use core::arch::aarch64::vzip2q_u8;
use core::arch::aarch64::vzip2q_u16;
use core::arch::aarch64::vzip2q_u64;

use super::G_MERGE_SHUF0;
use super::G_MERGE_SHUF1;
use super::MERGE_BITS_TAB;
use super::POPCNT8;
use super::merge_cst_side_tail_raw;
use super::merge_vec_vec_tail_raw;
use super::unpack_flat_tail_scalar;

/// Writes the low `rem` (`1..=7`) bytes of little-endian `val` to `dst[..rem]` without loops or
/// data-dependent branches.
#[inline]
unsafe fn write_rem_lt8(dst: *mut u8, val: u64, rem: usize) {
    debug_assert!((1..8).contains(&rem));
    if rem >= 4 {
        let hi_shift = (rem - 4) << 3;
        unsafe {
            dst.cast::<u32>().write_unaligned((val as u32).to_le());
            dst.add(rem - 4)
                .cast::<u32>()
                .write_unaligned(((val >> hi_shift) as u32).to_le());
        }
    } else {
        let mid = rem >> 1;
        let last = rem - 1;
        unsafe {
            *dst = val as u8;
            *dst.add(mid) = (val >> (mid << 3)) as u8;
            *dst.add(last) = (val >> (last << 3)) as u8;
        }
    }
}

/// Writes the first `rem` (`1..=15`) lanes of `vec` to `dst[..rem]` without scalar loops.
#[target_feature(enable = "neon")]
#[inline]
unsafe fn write_rem_lt16(dst: *mut u8, vec: uint8x16_t, rem: usize) {
    debug_assert!((1..16).contains(&rem));
    let u64s = vreinterpretq_u64_u8(vec);
    let lo = vgetq_lane_u64::<0>(u64s);
    if rem >= 8 {
        unsafe { dst.cast::<u64>().write_unaligned(lo.to_le()) };
        if rem > 8 {
            let hi = vgetq_lane_u64::<1>(u64s);
            let k = rem - 8;
            let tail = (lo >> (k << 3)) | (hi << ((8 - k) << 3));
            unsafe { dst.add(k).cast::<u64>().write_unaligned(tail.to_le()) };
        }
    } else {
        unsafe { write_rem_lt8(dst, lo, rem) };
    }
}

/// 256B/iter `u8`-accumulated NEON popcount with branchless `u64` tail (`k >= 64`).
///
/// Accumulates up to 16 `uint8x16_t` vectors (`max = 16 * 8 = 128 <= 255`) in `u8` before widening
/// into `u16` (safe up to `8 * 65,535 = 524,280` bits, guarded by the caller) and horizontally
/// summing via `vaddlvq_u16`.
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn popcount_bits_neon(bm: &[u8], k: usize) -> usize {
    let nbytes = k.div_ceil(8);
    let full_bytes = k >> 3;
    let bm_ptr = bm.as_ptr();
    let mut acc_vec = vdupq_n_u16(0);
    let mut pos = 0usize;

    while pos + 256 <= full_bytes {
        let mut acc8 = vdupq_n_u8(0);
        for off in [0usize, 64, 128, 192] {
            let p = unsafe { bm_ptr.add(pos + off) };
            let s01 = vaddq_u8(
                vcntq_u8(unsafe { vld1q_u8(p) }),
                vcntq_u8(unsafe { vld1q_u8(p.add(16)) }),
            );
            let s23 = vaddq_u8(
                vcntq_u8(unsafe { vld1q_u8(p.add(32)) }),
                vcntq_u8(unsafe { vld1q_u8(p.add(48)) }),
            );
            acc8 = vaddq_u8(acc8, vaddq_u8(s01, s23));
        }
        acc_vec = vaddq_u16(acc_vec, vpaddlq_u8(acc8));
        pos += 256;
    }
    if pos + 16 <= full_bytes {
        let mut acc8 = vdupq_n_u8(0);
        while pos + 64 <= full_bytes {
            let p = unsafe { bm_ptr.add(pos) };
            let s01 = vaddq_u8(
                vcntq_u8(unsafe { vld1q_u8(p) }),
                vcntq_u8(unsafe { vld1q_u8(p.add(16)) }),
            );
            let s23 = vaddq_u8(
                vcntq_u8(unsafe { vld1q_u8(p.add(32)) }),
                vcntq_u8(unsafe { vld1q_u8(p.add(48)) }),
            );
            acc8 = vaddq_u8(acc8, vaddq_u8(s01, s23));
            pos += 64;
        }
        while pos + 16 <= full_bytes {
            acc8 = vaddq_u8(acc8, vcntq_u8(unsafe { vld1q_u8(bm_ptr.add(pos)) }));
            pos += 16;
        }
        acc_vec = vaddq_u16(acc_vec, vpaddlq_u8(acc8));
    }
    let mut sum = vaddlvq_u16(acc_vec) as usize;
    let mut rem_bits = k - (pos << 3);
    if rem_bits >= 64 {
        let w = unsafe { bm_ptr.add(pos).cast::<u64>().read_unaligned() }.to_le();
        sum += usize::from(vaddv_u8(vcnt_u8(vcreate_u8(w))));
        pos += 8;
        rem_bits -= 64;
    }
    if rem_bits > 0 {
        let tail_bytes = nbytes - pos;
        // `k >= 64` guarantees `nbytes >= 8`, so `bm_ptr.add(nbytes - 8)` is always in bounds.
        let w = unsafe { bm_ptr.add(nbytes - 8).cast::<u64>().read_unaligned() }.to_le();
        let shifted = w >> ((8 - tail_bytes) << 3);
        let valid = shifted & (!0u64 >> (64 - rem_bits));
        sum += usize::from(vaddv_u8(vcnt_u8(vcreate_u8(valid))));
    }
    sum
}

#[expect(clippy::inline_always)]
#[inline(always)]
unsafe fn merge_neon_16b(
    dest: *mut u8,
    l_ptr: *const u8,
    r_ptr: *const u8,
    mask16: usize,
    tab0: *const [i8; 16],
    tab1: *const [i8; 16],
) {
    unsafe {
        let shuf0 = vld1q_s8(tab0.add(mask16 & 0xFF).cast::<i8>());
        let shuf1 = vld1q_s8(tab1.add((mask16 >> 8) & 0xFF).cast::<i8>());
        let shuf = vreinterpretq_u8_s8(vabdq_s8(shuf0, shuf1));
        let src = uint8x16x2_t(vld1q_u8(r_ptr), vld1q_u8(l_ptr));
        vst1q_u8(dest, vqtbl2q_u8(src, shuf));
    }
}

#[expect(clippy::inline_always)]
#[inline(always)]
unsafe fn merge_vec_vec_neon_64b(
    dest: *mut u8,
    l_ptr: *const u8,
    r_ptr: *const u8,
    mask: u64,
    pfx: u64,
    tab0: *const [i8; 16],
    tab1: *const [i8; 16],
) {
    let p0 = ((pfx >> 8) & 0xFF) as usize;
    let p1 = ((pfx >> 24) & 0xFF) as usize;
    let p2 = ((pfx >> 40) & 0xFF) as usize;
    unsafe {
        merge_neon_16b(dest, l_ptr, r_ptr, mask as usize, tab0, tab1);
        merge_neon_16b(
            dest.add(16),
            l_ptr.add(16 - p0),
            r_ptr.add(p0),
            (mask >> 16) as usize,
            tab0,
            tab1,
        );
        merge_neon_16b(
            dest.add(32),
            l_ptr.add(32 - p1),
            r_ptr.add(p1),
            (mask >> 32) as usize,
            tab0,
            tab1,
        );
        merge_neon_16b(
            dest.add(48),
            l_ptr.add(48 - p2),
            r_ptr.add(p2),
            (mask >> 48) as usize,
            tab0,
            tab1,
        );
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn merge_neon_8b_val(
    l_ptr: *const u8,
    r_ptr: *const u8,
    m8: usize,
    tab0: *const [i8; 16],
    tab1: *const [i8; 16],
) -> uint8x8_t {
    let shuf0 = unsafe { vld1q_s8(tab0.add(m8 & 0xFF).cast::<i8>()) };
    let shuf1 = unsafe { vld1q_s8(tab1.cast::<i8>()) };
    let shuf = vreinterpretq_u8_s8(vabdq_s8(shuf0, shuf1));
    let zero8 = vdup_n_u8(0);
    let src = uint8x16x2_t(
        vcombine_u8(unsafe { vld1_u8(r_ptr) }, zero8),
        vcombine_u8(unsafe { vld1_u8(l_ptr) }, zero8),
    );
    vget_low_u8(vqtbl2q_u8(src, shuf))
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn merge_neon_8b_lo(
    dest: *mut u8,
    l_ptr: *const u8,
    r_ptr: *const u8,
    m8: usize,
    tab0: *const [i8; 16],
    tab1: *const [i8; 16],
) {
    let res = unsafe { merge_neon_8b_val(l_ptr, r_ptr, m8, tab0, tab1) };
    unsafe { vst1_u8(dest, res) };
}

/// 1-iter software-pipelined 128B/iter pointer-walking NEON `SABD` two-table merge, returning
/// `popcount_bits(bm, k)` (`actual_rc`) with zero per-iteration pointer-limit branches whenever
/// `l_len >= k + 8 && r_len >= k + 8` (guaranteed by `sym_arena_bytes`) and falling back to a
/// clamped loop otherwise.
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
    debug_assert!(l_len >= 16 && r_len >= 16);
    if l_len < k.saturating_add(8) || r_len < k.saturating_add(8) {
        return unsafe { merge_vec_vec_neon_clamped(bm, k, l_base, l_len, r_base, r_len, out_ptr) };
    }

    let tab0 = G_MERGE_SHUF0.0.as_ptr();
    let tab1 = G_MERGE_SHUF1.0.as_ptr();
    let bm_ptr = bm.as_ptr();
    let mut l_ptr = l_base;
    let mut r_ptr = r_base;
    let mut idx = 0usize;

    // SAFETY: `l_len >= k + 8` and `r_len >= k + 8` guarantee every 16B load in the 128B/64B/16B
    // loops (`<= k`) and every 8B load in the 8B/`1..8` tail (`<= k + 7`) stays strictly in bounds
    // regardless of `bm` contents.
    if idx + 128 <= k {
        let mut m_a = unsafe { bm_ptr.cast::<u64>().read_unaligned() }.to_le();
        let mut m_b = unsafe { bm_ptr.add(8).cast::<u64>().read_unaligned() }.to_le();
        let cnt16 = vreinterpretq_u64_u8(vcntq_u8(unsafe { vld1q_u8(bm_ptr) }));
        let mut pfx_a = vgetq_lane_u64::<0>(cnt16).wrapping_mul(0x0101_0101_0101_0101);
        let mut pfx_b = vgetq_lane_u64::<1>(cnt16).wrapping_mul(0x0101_0101_0101_0101);

        while idx + 256 <= k {
            let next_bm = unsafe { bm_ptr.add((idx + 128) >> 3) };
            let nm_a = unsafe { next_bm.cast::<u64>().read_unaligned() }.to_le();
            let nm_b = unsafe { next_bm.add(8).cast::<u64>().read_unaligned() }.to_le();
            let ncnt16 = vreinterpretq_u64_u8(vcntq_u8(unsafe { vld1q_u8(next_bm) }));
            let pa3 = (pfx_a >> 56) as usize;
            let pb3 = (pfx_b >> 56) as usize;
            unsafe {
                merge_vec_vec_neon_64b(out_ptr.add(idx), l_ptr, r_ptr, m_a, pfx_a, tab0, tab1);
                r_ptr = r_ptr.add(pa3);
                l_ptr = l_ptr.add(64 - pa3);
            }
            let npfx_a = vgetq_lane_u64::<0>(ncnt16).wrapping_mul(0x0101_0101_0101_0101);
            let npfx_b = vgetq_lane_u64::<1>(ncnt16).wrapping_mul(0x0101_0101_0101_0101);
            unsafe {
                merge_vec_vec_neon_64b(out_ptr.add(idx + 64), l_ptr, r_ptr, m_b, pfx_b, tab0, tab1);
                r_ptr = r_ptr.add(pb3);
                l_ptr = l_ptr.add(64 - pb3);
            }
            idx += 128;
            m_a = nm_a;
            m_b = nm_b;
            pfx_a = npfx_a;
            pfx_b = npfx_b;
        }
        let pa3 = (pfx_a >> 56) as usize;
        let pb3 = (pfx_b >> 56) as usize;
        unsafe {
            merge_vec_vec_neon_64b(out_ptr.add(idx), l_ptr, r_ptr, m_a, pfx_a, tab0, tab1);
            r_ptr = r_ptr.add(pa3);
            l_ptr = l_ptr.add(64 - pa3);
            merge_vec_vec_neon_64b(out_ptr.add(idx + 64), l_ptr, r_ptr, m_b, pfx_b, tab0, tab1);
            r_ptr = r_ptr.add(pb3);
            l_ptr = l_ptr.add(64 - pb3);
        }
        idx += 128;
    }

    if idx + 64 <= k {
        let pbm = unsafe { bm_ptr.add(idx >> 3) };
        let mask = unsafe { pbm.cast::<u64>().read_unaligned() }.to_le();
        let pfx = vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(unsafe { vld1_u8(pbm) })))
            .wrapping_mul(0x0101_0101_0101_0101);
        let p3 = (pfx >> 56) as usize;
        unsafe {
            merge_vec_vec_neon_64b(out_ptr.add(idx), l_ptr, r_ptr, mask, pfx, tab0, tab1);
            r_ptr = r_ptr.add(p3);
            l_ptr = l_ptr.add(64 - p3);
        }
        idx += 64;
    }

    while idx + 16 <= k {
        let m16 = unsafe { bm_ptr.add(idx >> 3).cast::<u16>().read_unaligned() }.to_le() as usize;
        unsafe { merge_neon_16b(out_ptr.add(idx), l_ptr, r_ptr, m16, tab0, tab1) };
        let pop = usize::from(POPCNT8[m16 & 0xFF]) + usize::from(POPCNT8[m16 >> 8]);
        unsafe {
            r_ptr = r_ptr.add(pop);
            l_ptr = l_ptr.add(16 - pop);
        }
        idx += 16;
    }
    if idx + 8 <= k {
        let m8 = usize::from(unsafe { *bm_ptr.add(idx >> 3) });
        unsafe { merge_neon_8b_lo(out_ptr.add(idx), l_ptr, r_ptr, m8, tab0, tab1) };
        let pop = usize::from(POPCNT8[m8]);
        unsafe {
            r_ptr = r_ptr.add(pop);
            l_ptr = l_ptr.add(8 - pop);
        }
        idx += 8;
    }
    if idx < k {
        let rem = k - idx;
        let m8 = usize::from(unsafe { *bm_ptr.add(idx >> 3) });
        let val8 = unsafe { merge_neon_8b_val(l_ptr, r_ptr, m8, tab0, tab1) };
        let val64 = vget_lane_u64::<0>(vreinterpret_u64_u8(val8));
        unsafe { write_rem_lt8(out_ptr.add(idx), val64, rem) };
        let rem_mask = (1usize << rem) - 1;
        return ((r_ptr as usize) - (r_base as usize)) + usize::from(POPCNT8[m8 & rem_mask]);
    }
    (r_ptr as usize) - (r_base as usize)
}

#[cold]
#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn merge_vec_vec_neon_clamped(
    bm: &[u8],
    k: usize,
    l_base: *const u8,
    l_len: usize,
    r_base: *const u8,
    r_len: usize,
    out_ptr: *mut u8,
) -> usize {
    debug_assert!(l_len >= 16 && r_len >= 16);
    let tab0 = G_MERGE_SHUF0.0.as_ptr();
    let tab1 = G_MERGE_SHUF1.0.as_ptr();
    let bm_ptr = bm.as_ptr();
    let mut l_ptr = l_base;
    let mut r_ptr = r_base;
    // SAFETY: Caller guarantees `l_len >= 16` and `r_len >= 16`.
    let (l_lim16, r_lim16, l_lim8, r_lim8) = unsafe {
        (
            l_base.add(l_len - 16),
            r_base.add(r_len - 16),
            l_base.add(l_len - 8),
            r_base.add(r_len - 8),
        )
    };
    let mut idx = 0usize;

    if idx + 128 <= k {
        let mut m_a = unsafe { bm_ptr.cast::<u64>().read_unaligned() }.to_le();
        let mut m_b = unsafe { bm_ptr.add(8).cast::<u64>().read_unaligned() }.to_le();
        let cnt16 = vreinterpretq_u64_u8(vcntq_u8(unsafe { vld1q_u8(bm_ptr) }));
        let mut pfx_a = vgetq_lane_u64::<0>(cnt16).wrapping_mul(0x0101_0101_0101_0101);
        let mut pfx_b = vgetq_lane_u64::<1>(cnt16).wrapping_mul(0x0101_0101_0101_0101);

        while idx + 256 <= k {
            let pa3 = (pfx_a >> 56) as usize;
            let pb3 = (pfx_b >> 56) as usize;
            let p128 = pa3 + pb3;
            if (l_lim16 as usize) - (l_ptr as usize) < 128 - p128
                || (r_lim16 as usize) - (r_ptr as usize) < p128
            {
                break;
            }
            let next_bm = unsafe { bm_ptr.add((idx + 128) >> 3) };
            let nm_a = unsafe { next_bm.cast::<u64>().read_unaligned() }.to_le();
            let nm_b = unsafe { next_bm.add(8).cast::<u64>().read_unaligned() }.to_le();
            let ncnt16 = vreinterpretq_u64_u8(vcntq_u8(unsafe { vld1q_u8(next_bm) }));
            let npfx_a = vgetq_lane_u64::<0>(ncnt16).wrapping_mul(0x0101_0101_0101_0101);
            let npfx_b = vgetq_lane_u64::<1>(ncnt16).wrapping_mul(0x0101_0101_0101_0101);
            unsafe {
                merge_vec_vec_neon_64b(out_ptr.add(idx), l_ptr, r_ptr, m_a, pfx_a, tab0, tab1);
                r_ptr = r_ptr.add(pa3);
                l_ptr = l_ptr.add(64 - pa3);
                merge_vec_vec_neon_64b(out_ptr.add(idx + 64), l_ptr, r_ptr, m_b, pfx_b, tab0, tab1);
                r_ptr = r_ptr.add(pb3);
                l_ptr = l_ptr.add(64 - pb3);
            }
            idx += 128;
            m_a = nm_a;
            m_b = nm_b;
            pfx_a = npfx_a;
            pfx_b = npfx_b;
        }
        let pa3 = (pfx_a >> 56) as usize;
        let pb3 = (pfx_b >> 56) as usize;
        let p128 = pa3 + pb3;
        if idx + 128 <= k
            && (l_lim16 as usize) - (l_ptr as usize) >= 128 - p128
            && (r_lim16 as usize) - (r_ptr as usize) >= p128
        {
            unsafe {
                merge_vec_vec_neon_64b(out_ptr.add(idx), l_ptr, r_ptr, m_a, pfx_a, tab0, tab1);
                r_ptr = r_ptr.add(pa3);
                l_ptr = l_ptr.add(64 - pa3);
                merge_vec_vec_neon_64b(out_ptr.add(idx + 64), l_ptr, r_ptr, m_b, pfx_b, tab0, tab1);
                r_ptr = r_ptr.add(pb3);
                l_ptr = l_ptr.add(64 - pb3);
            }
            idx += 128;
        }
    }

    if idx + 64 <= k {
        let pbm = unsafe { bm_ptr.add(idx >> 3) };
        let mask = unsafe { pbm.cast::<u64>().read_unaligned() }.to_le();
        let pfx = vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(unsafe { vld1_u8(pbm) })))
            .wrapping_mul(0x0101_0101_0101_0101);
        let p3 = (pfx >> 56) as usize;
        if l_ptr <= l_lim16
            && r_ptr <= r_lim16
            && (l_lim16 as usize) - (l_ptr as usize) >= 64 - p3
            && (r_lim16 as usize) - (r_ptr as usize) >= p3
        {
            unsafe {
                merge_vec_vec_neon_64b(out_ptr.add(idx), l_ptr, r_ptr, mask, pfx, tab0, tab1);
                r_ptr = r_ptr.add(p3);
                l_ptr = l_ptr.add(64 - p3);
            }
            idx += 64;
        }
    }

    while idx + 16 <= k && l_ptr <= l_lim16 && r_ptr <= r_lim16 {
        let m16 = unsafe { bm_ptr.add(idx >> 3).cast::<u16>().read_unaligned() }.to_le() as usize;
        unsafe { merge_neon_16b(out_ptr.add(idx), l_ptr, r_ptr, m16, tab0, tab1) };
        let pop = usize::from(POPCNT8[m16 & 0xFF]) + usize::from(POPCNT8[m16 >> 8]);
        unsafe {
            r_ptr = r_ptr.add(pop);
            l_ptr = l_ptr.add(16 - pop);
        }
        idx += 16;
    }
    if idx + 8 <= k && l_ptr <= l_lim8 && r_ptr <= r_lim8 {
        let m8 = usize::from(unsafe { *bm_ptr.add(idx >> 3) });
        unsafe { merge_neon_8b_lo(out_ptr.add(idx), l_ptr, r_ptr, m8, tab0, tab1) };
        let pop = usize::from(POPCNT8[m8]);
        unsafe {
            r_ptr = r_ptr.add(pop);
            l_ptr = l_ptr.add(8 - pop);
        }
        idx += 8;
    }
    if (1..8).contains(&(k - idx)) && l_ptr <= l_lim8 && r_ptr <= r_lim8 {
        let rem = k - idx;
        let m8 = usize::from(unsafe { *bm_ptr.add(idx >> 3) });
        let val8 = unsafe { merge_neon_8b_val(l_ptr, r_ptr, m8, tab0, tab1) };
        let val64 = vget_lane_u64::<0>(vreinterpret_u64_u8(val8));
        unsafe { write_rem_lt8(out_ptr.add(idx), val64, rem) };
        let rem_mask = (1usize << rem) - 1;
        return ((r_ptr as usize) - (r_base as usize)) + usize::from(POPCNT8[m8 & rem_mask]);
    }
    let lc = (l_ptr as usize) - (l_base as usize);
    let rc = (r_ptr as usize) - (r_base as usize);
    unsafe { merge_vec_vec_tail_raw(bm, idx, k, l_base, l_len, lc, r_base, r_len, rc, out_ptr) }
}

#[expect(clippy::inline_always)]
#[inline(always)]
unsafe fn merge_cst_16b(
    dst: *mut u8,
    v_ptr: *const u8,
    cst_vec: uint8x16_t,
    mask16: usize,
    tab0: *const [i8; 16],
    tab1: *const [i8; 16],
) {
    unsafe {
        let s0 = vld1q_s8(tab0.add(mask16 & 0xFF).cast::<i8>());
        let s1 = vld1q_s8(tab1.add((mask16 >> 8) & 0xFF).cast::<i8>());
        let sh = vreinterpretq_u8_s8(vabdq_s8(s0, s1));
        let src = uint8x16x2_t(vld1q_u8(v_ptr), cst_vec);
        vst1q_u8(dst, vqtbl2q_u8(src, sh));
    }
}

#[expect(clippy::inline_always)]
#[inline(always)]
unsafe fn merge_cst_neon_64b(
    dest: *mut u8,
    v_ptr: *const u8,
    cst_vec: uint8x16_t,
    mask: u64,
    pfx: u64,
    tab0: *const [i8; 16],
    tab1: *const [i8; 16],
) {
    let p0 = ((pfx >> 8) & 0xFF) as usize;
    let p1 = ((pfx >> 24) & 0xFF) as usize;
    let p2 = ((pfx >> 40) & 0xFF) as usize;
    unsafe {
        merge_cst_16b(dest, v_ptr, cst_vec, mask as usize, tab0, tab1);
        merge_cst_16b(
            dest.add(16),
            v_ptr.add(p0),
            cst_vec,
            (mask >> 16) as usize,
            tab0,
            tab1,
        );
        merge_cst_16b(
            dest.add(32),
            v_ptr.add(p1),
            cst_vec,
            (mask >> 32) as usize,
            tab0,
            tab1,
        );
        merge_cst_16b(
            dest.add(48),
            v_ptr.add(p2),
            cst_vec,
            (mask >> 48) as usize,
            tab0,
            tab1,
        );
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn merge_cst_8b_val(
    v_ptr: *const u8,
    cst_vec: uint8x16_t,
    m8: usize,
    tab0: *const [i8; 16],
    tab1: *const [i8; 16],
) -> uint8x8_t {
    let s0 = unsafe { vld1q_s8(tab0.add(m8 & 0xFF).cast::<i8>()) };
    let s1 = unsafe { vld1q_s8(tab1.cast::<i8>()) };
    let sh = vreinterpretq_u8_s8(vabdq_s8(s0, s1));
    let src = uint8x16x2_t(
        vcombine_u8(unsafe { vld1_u8(v_ptr) }, vdup_n_u8(0)),
        cst_vec,
    );
    vget_low_u8(vqtbl2q_u8(src, sh))
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn merge_cst_8b_lo(
    dst: *mut u8,
    v_ptr: *const u8,
    cst_vec: uint8x16_t,
    m8: usize,
    tab0: *const [i8; 16],
    tab1: *const [i8; 16],
) {
    let res = unsafe { merge_cst_8b_val(v_ptr, cst_vec, m8, tab0, tab1) };
    unsafe { vst1_u8(dst, res) };
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn load_cst_mask_pfx<const INVERT: bool>(bm_ptr: *const u8) -> (u64, u64) {
    let raw_mask = unsafe { bm_ptr.cast::<u64>().read_unaligned() }.to_le();
    let mask = if INVERT { !raw_mask } else { raw_mask };
    let bm_vec = unsafe { vld1_u8(bm_ptr) };
    let pop_vec = vcnt_u8(if INVERT { vmvn_u8(bm_vec) } else { bm_vec });
    let pfx = vget_lane_u64::<0>(vreinterpret_u64_u8(pop_vec)).wrapping_mul(0x0101_0101_0101_0101);
    (mask, pfx)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn load_cst_mask_pfx_128<const INVERT: bool>(bm_ptr: *const u8) -> (u64, u64, u64, u64) {
    let raw_a = unsafe { bm_ptr.cast::<u64>().read_unaligned() }.to_le();
    let raw_b = unsafe { bm_ptr.add(8).cast::<u64>().read_unaligned() }.to_le();
    let m_a = if INVERT { !raw_a } else { raw_a };
    let m_b = if INVERT { !raw_b } else { raw_b };
    let bm16 = unsafe { vld1q_u8(bm_ptr) };
    let pop16 = vreinterpretq_u64_u8(vcntq_u8(if INVERT { vmvnq_u8(bm16) } else { bm16 }));
    let pfx_a = vgetq_lane_u64::<0>(pop16).wrapping_mul(0x0101_0101_0101_0101);
    let pfx_b = vgetq_lane_u64::<1>(pop16).wrapping_mul(0x0101_0101_0101_0101);
    (m_a, m_b, pfx_a, pfx_b)
}

/// 1-iter software-pipelined 128B/iter pointer-walking NEON constant-plus-vector merge
/// (`INVERT = false` => `cst_vec`, `true` => `vec_cst`), returning `vc` (elements consumed from
/// `v_base`) with zero per-iteration pointer-limit branches whenever `v_len >= k + 8`.
#[target_feature(enable = "neon")]
pub(super) unsafe fn merge_cst_side_neon<const INVERT: bool>(
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    v_base: *const u8,
    v_len: usize,
    out_ptr: *mut u8,
) -> usize {
    debug_assert!(v_len >= 16);
    if v_len < k.saturating_add(8) {
        return unsafe {
            merge_cst_side_neon_clamped::<INVERT>(bm, k, cst_sym, v_base, v_len, out_ptr)
        };
    }

    let cst_vec = vdupq_n_u8(cst_sym);
    let tab0 = G_MERGE_SHUF0.0.as_ptr();
    let tab1 = G_MERGE_SHUF1.0.as_ptr();
    let bm_ptr = bm.as_ptr();
    let mut v_ptr = v_base;
    let mut idx = 0usize;

    // SAFETY: `v_len >= k + 8` guarantees every 16B load (`<= k`) and 8B load (`<= k + 7`) stays
    // strictly within `v_base[..v_len]` regardless of `bm` contents.
    if idx + 128 <= k {
        let (mut m_a, mut m_b, mut pfx_a, mut pfx_b) =
            unsafe { load_cst_mask_pfx_128::<INVERT>(bm_ptr) };
        while idx + 256 <= k {
            let next_bm = unsafe { bm_ptr.add((idx + 128) >> 3) };
            let raw_a = unsafe { next_bm.cast::<u64>().read_unaligned() }.to_le();
            let raw_b = unsafe { next_bm.add(8).cast::<u64>().read_unaligned() }.to_le();
            let nm_a = if INVERT { !raw_a } else { raw_a };
            let nm_b = if INVERT { !raw_b } else { raw_b };
            let bm16 = unsafe { vld1q_u8(next_bm) };
            let pop16 = vreinterpretq_u64_u8(vcntq_u8(if INVERT { vmvnq_u8(bm16) } else { bm16 }));
            let pa3 = (pfx_a >> 56) as usize;
            let pb3 = (pfx_b >> 56) as usize;
            unsafe {
                merge_cst_neon_64b(out_ptr.add(idx), v_ptr, cst_vec, m_a, pfx_a, tab0, tab1);
                v_ptr = v_ptr.add(pa3);
            }
            let npfx_a = vgetq_lane_u64::<0>(pop16).wrapping_mul(0x0101_0101_0101_0101);
            let npfx_b = vgetq_lane_u64::<1>(pop16).wrapping_mul(0x0101_0101_0101_0101);
            unsafe {
                merge_cst_neon_64b(
                    out_ptr.add(idx + 64),
                    v_ptr,
                    cst_vec,
                    m_b,
                    pfx_b,
                    tab0,
                    tab1,
                );
                v_ptr = v_ptr.add(pb3);
            }
            idx += 128;
            m_a = nm_a;
            m_b = nm_b;
            pfx_a = npfx_a;
            pfx_b = npfx_b;
        }
        let pa3 = (pfx_a >> 56) as usize;
        let pb3 = (pfx_b >> 56) as usize;
        unsafe {
            merge_cst_neon_64b(out_ptr.add(idx), v_ptr, cst_vec, m_a, pfx_a, tab0, tab1);
            v_ptr = v_ptr.add(pa3);
            merge_cst_neon_64b(
                out_ptr.add(idx + 64),
                v_ptr,
                cst_vec,
                m_b,
                pfx_b,
                tab0,
                tab1,
            );
            v_ptr = v_ptr.add(pb3);
        }
        idx += 128;
    }
    if idx + 64 <= k {
        let (mask, pfx) = unsafe { load_cst_mask_pfx::<INVERT>(bm_ptr.add(idx >> 3)) };
        let p3 = (pfx >> 56) as usize;
        unsafe {
            merge_cst_neon_64b(out_ptr.add(idx), v_ptr, cst_vec, mask, pfx, tab0, tab1);
            v_ptr = v_ptr.add(p3);
        }
        idx += 64;
    }
    while idx + 16 <= k {
        let raw_m16 = unsafe { bm_ptr.add(idx >> 3).cast::<u16>().read_unaligned() }.to_le();
        let m16 = usize::from(if INVERT { !raw_m16 } else { raw_m16 });
        unsafe { merge_cst_16b(out_ptr.add(idx), v_ptr, cst_vec, m16, tab0, tab1) };
        let pop = usize::from(POPCNT8[m16 & 0xFF]) + usize::from(POPCNT8[m16 >> 8]);
        v_ptr = unsafe { v_ptr.add(pop) };
        idx += 16;
    }
    if idx + 8 <= k {
        let raw_m8 = unsafe { *bm_ptr.add(idx >> 3) };
        let m8 = usize::from(if INVERT { !raw_m8 } else { raw_m8 });
        unsafe { merge_cst_8b_lo(out_ptr.add(idx), v_ptr, cst_vec, m8, tab0, tab1) };
        v_ptr = unsafe { v_ptr.add(usize::from(POPCNT8[m8])) };
        idx += 8;
    }
    if idx < k {
        let rem = k - idx;
        let raw_m8 = unsafe { *bm_ptr.add(idx >> 3) };
        let m8 = usize::from(if INVERT { !raw_m8 } else { raw_m8 });
        let val8 = unsafe { merge_cst_8b_val(v_ptr, cst_vec, m8, tab0, tab1) };
        let val64 = vget_lane_u64::<0>(vreinterpret_u64_u8(val8));
        unsafe { write_rem_lt8(out_ptr.add(idx), val64, rem) };
        let rem_mask = (1usize << rem) - 1;
        return ((v_ptr as usize) - (v_base as usize)) + usize::from(POPCNT8[m8 & rem_mask]);
    }
    (v_ptr as usize) - (v_base as usize)
}

#[cold]
#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn merge_cst_side_neon_clamped<const INVERT: bool>(
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    v_base: *const u8,
    v_len: usize,
    out_ptr: *mut u8,
) -> usize {
    debug_assert!(v_len >= 16);
    let cst_vec = vdupq_n_u8(cst_sym);
    let tab0 = G_MERGE_SHUF0.0.as_ptr();
    let tab1 = G_MERGE_SHUF1.0.as_ptr();
    let bm_ptr = bm.as_ptr();
    let mut v_ptr = v_base;
    // SAFETY: Caller guarantees `v_len >= 16`.
    let (v_lim16, v_lim8) = unsafe { (v_base.add(v_len - 16), v_base.add(v_len - 8)) };
    let mut idx = 0usize;

    if idx + 128 <= k {
        let (mut m_a, mut m_b, mut pfx_a, mut pfx_b) =
            unsafe { load_cst_mask_pfx_128::<INVERT>(bm_ptr) };
        while idx + 256 <= k {
            let pa3 = (pfx_a >> 56) as usize;
            let pb3 = (pfx_b >> 56) as usize;
            if (v_lim16 as usize) - (v_ptr as usize) < pa3 + pb3 {
                break;
            }
            let (nm_a, nm_b, npfx_a, npfx_b) =
                unsafe { load_cst_mask_pfx_128::<INVERT>(bm_ptr.add((idx + 128) >> 3)) };
            unsafe {
                merge_cst_neon_64b(out_ptr.add(idx), v_ptr, cst_vec, m_a, pfx_a, tab0, tab1);
                v_ptr = v_ptr.add(pa3);
                merge_cst_neon_64b(
                    out_ptr.add(idx + 64),
                    v_ptr,
                    cst_vec,
                    m_b,
                    pfx_b,
                    tab0,
                    tab1,
                );
                v_ptr = v_ptr.add(pb3);
            }
            idx += 128;
            m_a = nm_a;
            m_b = nm_b;
            pfx_a = npfx_a;
            pfx_b = npfx_b;
        }
        let pa3 = (pfx_a >> 56) as usize;
        let pb3 = (pfx_b >> 56) as usize;
        if idx + 128 <= k && (v_lim16 as usize) - (v_ptr as usize) >= pa3 + pb3 {
            unsafe {
                merge_cst_neon_64b(out_ptr.add(idx), v_ptr, cst_vec, m_a, pfx_a, tab0, tab1);
                v_ptr = v_ptr.add(pa3);
                merge_cst_neon_64b(
                    out_ptr.add(idx + 64),
                    v_ptr,
                    cst_vec,
                    m_b,
                    pfx_b,
                    tab0,
                    tab1,
                );
                v_ptr = v_ptr.add(pb3);
            }
            idx += 128;
        }
    }
    if idx + 64 <= k && v_ptr <= v_lim16 {
        let (mask, pfx) = unsafe { load_cst_mask_pfx::<INVERT>(bm_ptr.add(idx >> 3)) };
        let p3 = (pfx >> 56) as usize;
        if (v_lim16 as usize) - (v_ptr as usize) >= p3 {
            unsafe {
                merge_cst_neon_64b(out_ptr.add(idx), v_ptr, cst_vec, mask, pfx, tab0, tab1);
                v_ptr = v_ptr.add(p3);
            }
            idx += 64;
        }
    }
    while idx + 16 <= k && v_ptr <= v_lim16 {
        let raw_m16 = unsafe { bm_ptr.add(idx >> 3).cast::<u16>().read_unaligned() }.to_le();
        let m16 = usize::from(if INVERT { !raw_m16 } else { raw_m16 });
        unsafe { merge_cst_16b(out_ptr.add(idx), v_ptr, cst_vec, m16, tab0, tab1) };
        let pop = usize::from(POPCNT8[m16 & 0xFF]) + usize::from(POPCNT8[m16 >> 8]);
        v_ptr = unsafe { v_ptr.add(pop) };
        idx += 16;
    }
    if idx + 8 <= k && v_ptr <= v_lim8 {
        let raw_m8 = unsafe { *bm_ptr.add(idx >> 3) };
        let m8 = usize::from(if INVERT { !raw_m8 } else { raw_m8 });
        unsafe { merge_cst_8b_lo(out_ptr.add(idx), v_ptr, cst_vec, m8, tab0, tab1) };
        v_ptr = unsafe { v_ptr.add(usize::from(POPCNT8[m8])) };
        idx += 8;
    }
    if (1..8).contains(&(k - idx)) && v_ptr <= v_lim8 {
        let rem = k - idx;
        let raw_m8 = unsafe { *bm_ptr.add(idx >> 3) };
        let m8 = usize::from(if INVERT { !raw_m8 } else { raw_m8 });
        let val8 = unsafe { merge_cst_8b_val(v_ptr, cst_vec, m8, tab0, tab1) };
        let val64 = vget_lane_u64::<0>(vreinterpret_u64_u8(val8));
        unsafe { write_rem_lt8(out_ptr.add(idx), val64, rem) };
        let rem_mask = (1usize << rem) - 1;
        return ((v_ptr as usize) - (v_base as usize)) + usize::from(POPCNT8[m8 & rem_mask]);
    }
    let vc = (v_ptr as usize) - (v_base as usize);
    unsafe { merge_cst_side_tail_raw::<INVERT>(bm, idx, k, cst_sym, v_base, v_len, vc, out_ptr) }
}

static D1_DUP0: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
static D1_DUP1: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
static D1_DUP2: [u8; 16] = [4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5];
static D1_DUP3: [u8; 16] = [6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7];
static D1_LSH: [i8; 16] = [7, 6, 5, 4, 3, 2, 1, 0, 7, 6, 5, 4, 3, 2, 1, 0];

/// 64B/iter D=1 `vqtbl1q_u8` NEON `merge_cst_cst_neon` (`ushl` + `ushr #7` + `tbl`).
#[target_feature(enable = "neon")]
#[inline(never)]
pub(super) unsafe fn merge_cst_cst_neon(
    bm: &[u8],
    k: usize,
    left_sym: u8,
    right_sym: u8,
    out_ptr: *mut u8,
) {
    let c2s = vreinterpretq_u8_u16(vdupq_n_u16(
        u16::from(left_sym) | (u16::from(right_sym) << 8),
    ));
    let d0 = unsafe { vld1q_u8(D1_DUP0.as_ptr()) };
    let lsh = unsafe { vld1q_s8(D1_LSH.as_ptr()) };
    let bm_ptr = bm.as_ptr();
    let mut pos = 0usize;

    if k >= 64 {
        let d1 = unsafe { vld1q_u8(D1_DUP1.as_ptr()) };
        let d2 = unsafe { vld1q_u8(D1_DUP2.as_ptr()) };
        let d3 = unsafe { vld1q_u8(D1_DUP3.as_ptr()) };
        let zero8 = vdup_n_u8(0);
        while pos + 64 <= k {
            let bm8 = vcombine_u8(unsafe { vld1_u8(bm_ptr.add(pos >> 3)) }, zero8);
            let i0 = vshrq_n_u8::<7>(vshlq_u8(vqtbl1q_u8(bm8, d0), lsh));
            let i1 = vshrq_n_u8::<7>(vshlq_u8(vqtbl1q_u8(bm8, d1), lsh));
            let i2 = vshrq_n_u8::<7>(vshlq_u8(vqtbl1q_u8(bm8, d2), lsh));
            let i3 = vshrq_n_u8::<7>(vshlq_u8(vqtbl1q_u8(bm8, d3), lsh));
            unsafe {
                vst1q_u8(out_ptr.add(pos), vqtbl1q_u8(c2s, i0));
                vst1q_u8(out_ptr.add(pos + 16), vqtbl1q_u8(c2s, i1));
                vst1q_u8(out_ptr.add(pos + 32), vqtbl1q_u8(c2s, i2));
                vst1q_u8(out_ptr.add(pos + 48), vqtbl1q_u8(c2s, i3));
            }
            pos += 64;
        }
    }
    while pos + 16 <= k {
        let m16 = unsafe { bm_ptr.add(pos >> 3).cast::<u16>().read_unaligned() }.to_le();
        let vc = vreinterpretq_u8_u16(vdupq_n_u16(m16));
        let i0 = vshrq_n_u8::<7>(vshlq_u8(vqtbl1q_u8(vc, d0), lsh));
        unsafe { vst1q_u8(out_ptr.add(pos), vqtbl1q_u8(c2s, i0)) };
        pos += 16;
    }
    if pos + 8 <= k {
        let dup8 = vdup_n_u8(unsafe { *bm_ptr.add(pos >> 3) });
        let i8 = vshr_n_u8::<7>(vshl_u8(dup8, vget_low_s8(lsh)));
        unsafe { vst1_u8(out_ptr.add(pos), vtbl1_u8(vget_low_u8(c2s), i8)) };
        pos += 8;
    }
    if pos < k {
        let dup8 = vdup_n_u8(unsafe { *bm_ptr.add(pos >> 3) });
        let i8 = vshr_n_u8::<7>(vshl_u8(dup8, vget_low_s8(lsh)));
        let val64 = vget_lane_u64::<0>(vreinterpret_u64_u8(vtbl1_u8(vget_low_u8(c2s), i8)));
        unsafe { write_rem_lt8(out_ptr.add(pos), val64, k - pos) };
    }
}

#[expect(clippy::inline_always, clippy::too_many_arguments)]
#[inline(always)]
unsafe fn merge_cst_cstcst_16b(
    dest: *mut u8,
    bm_c: *const u8,
    cb: usize,
    m16: usize,
    cst_vec: uint8x16_t,
    s1v: uint8x16_t,
    s2v: uint8x16_t,
    mb_tab: *const [u8; 8],
    tab0: *const [i8; 16],
    tab1: *const [i8; 16],
) {
    let child_bits =
        (unsafe { bm_c.add(cb >> 3).cast::<u32>().read_unaligned() }.to_le() >> (cb & 7)) as usize;
    let r_vec = unsafe {
        let lo = vld1_u8(mb_tab.add(child_bits & 0xFF).cast::<u8>());
        let hi = vld1_u8(mb_tab.add((child_bits >> 8) & 0xFF).cast::<u8>());
        vbslq_u8(vcombine_u8(lo, hi), s2v, s1v)
    };
    unsafe {
        let sh0 = vld1q_s8(tab0.add(m16 & 0xFF).cast::<i8>());
        let sh1 = vld1q_s8(tab1.add((m16 >> 8) & 0xFF).cast::<i8>());
        let sh = vreinterpretq_u8_s8(vabdq_s8(sh0, sh1));
        vst1q_u8(dest, vqtbl2q_u8(uint8x16x2_t(r_vec, cst_vec), sh));
    }
}

#[expect(clippy::inline_always, clippy::too_many_arguments)]
#[inline(always)]
unsafe fn merge_cst_cstcst_64b<const CLAMP_12: bool>(
    dest: *mut u8,
    bm_c: *const u8,
    base: usize,
    mask: u64,
    pfx: u64,
    cst_vec: uint8x16_t,
    s1v: uint8x16_t,
    s2v: uint8x16_t,
    mb_tab: *const [u8; 8],
    tab0: *const [i8; 16],
    tab1: *const [i8; 16],
) -> usize {
    let p0 = ((pfx >> 8) & 0xFF) as usize;
    let p1 = ((pfx >> 24) & 0xFF) as usize;
    let p2 = ((pfx >> 40) & 0xFF) as usize;
    let p3 = (pfx >> 56) as usize;

    let clamp = |cb: usize| {
        if CLAMP_12 {
            ((cb >> 3).min(12) << 3) | (cb & 7)
        } else {
            cb
        }
    };
    unsafe {
        merge_cst_cstcst_16b(
            dest,
            bm_c,
            clamp(base),
            mask as usize,
            cst_vec,
            s1v,
            s2v,
            mb_tab,
            tab0,
            tab1,
        );
        merge_cst_cstcst_16b(
            dest.add(16),
            bm_c,
            clamp(base + p0),
            (mask >> 16) as usize,
            cst_vec,
            s1v,
            s2v,
            mb_tab,
            tab0,
            tab1,
        );
        merge_cst_cstcst_16b(
            dest.add(32),
            bm_c,
            clamp(base + p1),
            (mask >> 32) as usize,
            cst_vec,
            s1v,
            s2v,
            mb_tab,
            tab0,
            tab1,
        );
        merge_cst_cstcst_16b(
            dest.add(48),
            bm_c,
            clamp(base + p2),
            (mask >> 48) as usize,
            cst_vec,
            s1v,
            s2v,
            mb_tab,
            tab0,
            tab1,
        );
    }
    base + p3
}

/// Fused 2-level 3-leaf merge (`INVERT = false`: `(Leaf(cst_sym), CstCst(s1, s2))`;
/// `INVERT = true`: `(CstCst(s1, s2), Leaf(cst_sym))`), expanding `bm_c` in registers via
/// `MERGE_BITS_TAB` without intermediate symbol buffer reads or writes and returning `c_bit`
/// (number of child bits consumed).
#[target_feature(enable = "neon")]
#[inline(never)]
pub(super) unsafe fn merge_cst_cstcst_neon<const INVERT: bool>(
    bm_p: &[u8],
    bm_c: &[u8],
    k: usize,
    cst_sym: u8,
    s1: u8,
    s2: u8,
    out_ptr: *mut u8,
) -> usize {
    if k == 0 {
        return 0;
    }
    let mb_tab = MERGE_BITS_TAB.0.as_ptr();
    let tab0 = G_MERGE_SHUF0.0.as_ptr();
    let tab1 = G_MERGE_SHUF1.0.as_ptr();
    let cst_vec = vdupq_n_u8(cst_sym);
    let s1v = vdupq_n_u8(s1);
    let s2v = vdupq_n_u8(s2);
    let p_ptr = bm_p.as_ptr();
    let c_ptr = bm_c.as_ptr();
    let c_len = bm_c.len();

    let mut c_bit = 0usize;
    let mut idx = 0usize;

    // 1. Unchecked 128B/iter fast path when `bm_c` has `>= 4` bytes beyond `k / 8` (`c_bit <= k`),
    //    covering all interior wire blocks without per-iteration `c_len` checks.
    if c_len >= (k >> 3) + 4 {
        if idx + 128 <= k {
            let (mut m_a, mut m_b, mut pfx_a, mut pfx_b) =
                unsafe { load_cst_mask_pfx_128::<INVERT>(p_ptr) };
            while idx + 256 <= k {
                let next_p = unsafe { p_ptr.add((idx + 128) >> 3) };
                let raw_a = unsafe { next_p.cast::<u64>().read_unaligned() }.to_le();
                let raw_b = unsafe { next_p.add(8).cast::<u64>().read_unaligned() }.to_le();
                let nm_a = if INVERT { !raw_a } else { raw_a };
                let nm_b = if INVERT { !raw_b } else { raw_b };
                let bm16 = unsafe { vld1q_u8(next_p) };
                let pop16 =
                    vreinterpretq_u64_u8(vcntq_u8(if INVERT { vmvnq_u8(bm16) } else { bm16 }));
                c_bit = unsafe {
                    merge_cst_cstcst_64b::<false>(
                        out_ptr.add(idx),
                        c_ptr,
                        c_bit,
                        m_a,
                        pfx_a,
                        cst_vec,
                        s1v,
                        s2v,
                        mb_tab,
                        tab0,
                        tab1,
                    )
                };
                let npfx_a = vgetq_lane_u64::<0>(pop16).wrapping_mul(0x0101_0101_0101_0101);
                let npfx_b = vgetq_lane_u64::<1>(pop16).wrapping_mul(0x0101_0101_0101_0101);
                c_bit = unsafe {
                    merge_cst_cstcst_64b::<false>(
                        out_ptr.add(idx + 64),
                        c_ptr,
                        c_bit,
                        m_b,
                        pfx_b,
                        cst_vec,
                        s1v,
                        s2v,
                        mb_tab,
                        tab0,
                        tab1,
                    )
                };
                idx += 128;
                m_a = nm_a;
                m_b = nm_b;
                pfx_a = npfx_a;
                pfx_b = npfx_b;
            }
            c_bit = unsafe {
                let cb_mid = merge_cst_cstcst_64b::<false>(
                    out_ptr.add(idx),
                    c_ptr,
                    c_bit,
                    m_a,
                    pfx_a,
                    cst_vec,
                    s1v,
                    s2v,
                    mb_tab,
                    tab0,
                    tab1,
                );
                merge_cst_cstcst_64b::<false>(
                    out_ptr.add(idx + 64),
                    c_ptr,
                    cb_mid,
                    m_b,
                    pfx_b,
                    cst_vec,
                    s1v,
                    s2v,
                    mb_tab,
                    tab0,
                    tab1,
                )
            };
            idx += 128;
        }
        if idx + 64 <= k {
            let (mask, pfx) = unsafe { load_cst_mask_pfx::<INVERT>(p_ptr.add(idx >> 3)) };
            c_bit = unsafe {
                merge_cst_cstcst_64b::<false>(
                    out_ptr.add(idx),
                    c_ptr,
                    c_bit,
                    mask,
                    pfx,
                    cst_vec,
                    s1v,
                    s2v,
                    mb_tab,
                    tab0,
                    tab1,
                )
            };
            idx += 64;
        }
        while idx + 16 <= k {
            let raw_m16 = unsafe { p_ptr.add(idx >> 3).cast::<u16>().read_unaligned() }.to_le();
            let m16 = usize::from(if INVERT { !raw_m16 } else { raw_m16 });
            unsafe {
                merge_cst_cstcst_16b(
                    out_ptr.add(idx),
                    c_ptr,
                    c_bit,
                    m16,
                    cst_vec,
                    s1v,
                    s2v,
                    mb_tab,
                    tab0,
                    tab1,
                );
            }
            c_bit += usize::from(POPCNT8[m16 & 0xFF]) + usize::from(POPCNT8[m16 >> 8]);
            idx += 16;
        }
        if idx < k {
            let rem = k - idx;
            let raw_m16 = if rem > 8 {
                unsafe { p_ptr.add(idx >> 3).cast::<u16>().read_unaligned() }.to_le()
            } else {
                u16::from(unsafe { *p_ptr.add(idx >> 3) })
            };
            let valid_mask = (1u16 << rem) - 1;
            let m16 = usize::from((if INVERT { !raw_m16 } else { raw_m16 }) & valid_mask);
            let child_bits = (unsafe { c_ptr.add(c_bit >> 3).cast::<u32>().read_unaligned() }
                .to_le()
                >> (c_bit & 7)) as usize;
            let out16 = unsafe {
                let lo = vld1_u8(mb_tab.add(child_bits & 0xFF).cast::<u8>());
                let hi = vld1_u8(mb_tab.add((child_bits >> 8) & 0xFF).cast::<u8>());
                let r_vec = vbslq_u8(vcombine_u8(lo, hi), s2v, s1v);
                let sh0 = vld1q_s8(tab0.add(m16 & 0xFF).cast::<i8>());
                let sh1 = vld1q_s8(tab1.add(m16 >> 8).cast::<i8>());
                let sh = vreinterpretq_u8_s8(vabdq_s8(sh0, sh1));
                vqtbl2q_u8(uint8x16x2_t(r_vec, cst_vec), sh)
            };
            unsafe { write_rem_lt16(out_ptr.add(idx), out16, rem) };
            c_bit += usize::from(POPCNT8[m16 & 0xFF]) + usize::from(POPCNT8[m16 >> 8]);
        }
        return c_bit;
    }

    // 2. Arena / final-block path (`c_len < (k >> 3) + 4`): software-pipelined 128B/iter while
    //    `bm_c` has `>= 20` bytes ahead (`16` max advance + `4`-byte load), then zero-padded 24B
    //    stack tail so skewed / small `bm_c` finishes completely in NEON without scalar loops.
    if idx + 128 <= k && c_len >= 20 {
        let (mut m_a, mut m_b, mut pfx_a, mut pfx_b) =
            unsafe { load_cst_mask_pfx_128::<INVERT>(p_ptr) };
        while idx + 256 <= k && (c_bit >> 3) + 20 <= c_len {
            let next_p = unsafe { p_ptr.add((idx + 128) >> 3) };
            let raw_a = unsafe { next_p.cast::<u64>().read_unaligned() }.to_le();
            let raw_b = unsafe { next_p.add(8).cast::<u64>().read_unaligned() }.to_le();
            let nm_a = if INVERT { !raw_a } else { raw_a };
            let nm_b = if INVERT { !raw_b } else { raw_b };
            let bm16 = unsafe { vld1q_u8(next_p) };
            let pop16 = vreinterpretq_u64_u8(vcntq_u8(if INVERT { vmvnq_u8(bm16) } else { bm16 }));
            c_bit = unsafe {
                merge_cst_cstcst_64b::<false>(
                    out_ptr.add(idx),
                    c_ptr,
                    c_bit,
                    m_a,
                    pfx_a,
                    cst_vec,
                    s1v,
                    s2v,
                    mb_tab,
                    tab0,
                    tab1,
                )
            };
            let npfx_a = vgetq_lane_u64::<0>(pop16).wrapping_mul(0x0101_0101_0101_0101);
            let npfx_b = vgetq_lane_u64::<1>(pop16).wrapping_mul(0x0101_0101_0101_0101);
            c_bit = unsafe {
                merge_cst_cstcst_64b::<false>(
                    out_ptr.add(idx + 64),
                    c_ptr,
                    c_bit,
                    m_b,
                    pfx_b,
                    cst_vec,
                    s1v,
                    s2v,
                    mb_tab,
                    tab0,
                    tab1,
                )
            };
            idx += 128;
            m_a = nm_a;
            m_b = nm_b;
            pfx_a = npfx_a;
            pfx_b = npfx_b;
        }
        if (c_bit >> 3) + 20 <= c_len {
            c_bit = unsafe {
                let cb_mid = merge_cst_cstcst_64b::<false>(
                    out_ptr.add(idx),
                    c_ptr,
                    c_bit,
                    m_a,
                    pfx_a,
                    cst_vec,
                    s1v,
                    s2v,
                    mb_tab,
                    tab0,
                    tab1,
                );
                merge_cst_cstcst_64b::<false>(
                    out_ptr.add(idx + 64),
                    c_ptr,
                    cb_mid,
                    m_b,
                    pfx_b,
                    cst_vec,
                    s1v,
                    s2v,
                    mb_tab,
                    tab0,
                    tab1,
                )
            };
            idx += 128;
        }
    }

    while idx + 64 <= k && (c_bit >> 3) + 11 <= c_len {
        let (mask, pfx) = unsafe { load_cst_mask_pfx::<INVERT>(p_ptr.add(idx >> 3)) };
        c_bit = unsafe {
            merge_cst_cstcst_64b::<false>(
                out_ptr.add(idx),
                c_ptr,
                c_bit,
                mask,
                pfx,
                cst_vec,
                s1v,
                s2v,
                mb_tab,
                tab0,
                tab1,
            )
        };
        idx += 64;
    }

    if idx < k {
        let base_byte = (c_bit >> 3).min(c_len);
        let rem_c = (c_len - base_byte).min(12);
        let mut tail_c = [0u8; 24];
        if rem_c > 0 {
            unsafe {
                core::ptr::copy_nonoverlapping(c_ptr.add(base_byte), tail_c.as_mut_ptr(), rem_c);
            }
        }
        let mut rel_c_bit = c_bit - (base_byte << 3);
        let t_ptr = tail_c.as_ptr();

        while idx + 64 <= k {
            let (mask, pfx) = unsafe { load_cst_mask_pfx::<INVERT>(p_ptr.add(idx >> 3)) };
            rel_c_bit = unsafe {
                merge_cst_cstcst_64b::<true>(
                    out_ptr.add(idx),
                    t_ptr,
                    rel_c_bit,
                    mask,
                    pfx,
                    cst_vec,
                    s1v,
                    s2v,
                    mb_tab,
                    tab0,
                    tab1,
                )
            };
            idx += 64;
        }

        while idx + 16 <= k {
            let raw_m16 = unsafe { p_ptr.add(idx >> 3).cast::<u16>().read_unaligned() }.to_le();
            let m16 = usize::from(if INVERT { !raw_m16 } else { raw_m16 });
            let clamped_cb = ((rel_c_bit >> 3).min(12) << 3) | (rel_c_bit & 7);
            unsafe {
                merge_cst_cstcst_16b(
                    out_ptr.add(idx),
                    t_ptr,
                    clamped_cb,
                    m16,
                    cst_vec,
                    s1v,
                    s2v,
                    mb_tab,
                    tab0,
                    tab1,
                );
            }
            rel_c_bit += usize::from(POPCNT8[m16 & 0xFF]) + usize::from(POPCNT8[m16 >> 8]);
            idx += 16;
        }

        if idx < k {
            let rem = k - idx;
            let raw_m16 = if rem > 8 {
                unsafe { p_ptr.add(idx >> 3).cast::<u16>().read_unaligned() }.to_le()
            } else {
                u16::from(unsafe { *p_ptr.add(idx >> 3) })
            };
            let valid_mask = (1u16 << rem) - 1;
            let m16 = usize::from((if INVERT { !raw_m16 } else { raw_m16 }) & valid_mask);
            let byte_idx = (rel_c_bit >> 3).min(12);
            let child_bits = (unsafe { t_ptr.add(byte_idx).cast::<u32>().read_unaligned() }.to_le()
                >> (rel_c_bit & 7)) as usize;
            let out16 = unsafe {
                let lo = vld1_u8(mb_tab.add(child_bits & 0xFF).cast::<u8>());
                let hi = vld1_u8(mb_tab.add((child_bits >> 8) & 0xFF).cast::<u8>());
                let r_vec = vbslq_u8(vcombine_u8(lo, hi), s2v, s1v);
                let sh0 = vld1q_s8(tab0.add(m16 & 0xFF).cast::<i8>());
                let sh1 = vld1q_s8(tab1.add(m16 >> 8).cast::<i8>());
                let sh = vreinterpretq_u8_s8(vabdq_s8(sh0, sh1));
                vqtbl2q_u8(uint8x16x2_t(r_vec, cst_vec), sh)
            };
            unsafe { write_rem_lt16(out_ptr.add(idx), out16, rem) };
            rel_c_bit += usize::from(POPCNT8[m16 & 0xFF]) + usize::from(POPCNT8[m16 >> 8]);
        }

        c_bit = (base_byte << 3) + rel_c_bit;
    }

    c_bit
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
#[inline]
unsafe fn unpack_flat_d2_neon_tail(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    c2s_vec: uint8x16_t,
    out_ptr: *mut u8,
) {
    static TH_IDX: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
    let mut idx = 0usize;
    let p_ptr = packed.as_ptr();

    if len >= 64 {
        let word = u32::from_le_bytes([c2s[0], c2s[1], c2s[2], c2s[3]]);
        let tab_lo = vreinterpretq_u8_u32(vdupq_n_u32(word));
        let tab_hi = vqtbl1q_u8(tab_lo, unsafe { vld1q_u8(TH_IDX.as_ptr()) });
        let m0f = vdupq_n_u8(0x0F);
        while idx + 64 <= len {
            let vec = unsafe { vld1q_u8(p_ptr.add(idx >> 2)) };
            let lo = vandq_u8(vec, m0f);
            let hi = vshrq_n_u8::<4>(vec);
            let a0 = vqtbl1q_u8(tab_lo, lo);
            let a1 = vqtbl1q_u8(tab_hi, lo);
            let a2 = vqtbl1q_u8(tab_lo, hi);
            let a3 = vqtbl1q_u8(tab_hi, hi);
            let p01_lo = vreinterpretq_u16_u8(vzip1q_u8(a0, a1));
            let p01_hi = vreinterpretq_u16_u8(vzip2q_u8(a0, a1));
            let p23_lo = vreinterpretq_u16_u8(vzip1q_u8(a2, a3));
            let p23_hi = vreinterpretq_u16_u8(vzip2q_u8(a2, a3));
            unsafe {
                vst1q_u8(
                    out_ptr.add(idx),
                    vreinterpretq_u8_u16(vzip1q_u16(p01_lo, p23_lo)),
                );
                vst1q_u8(
                    out_ptr.add(idx + 16),
                    vreinterpretq_u8_u16(vzip2q_u16(p01_lo, p23_lo)),
                );
                vst1q_u8(
                    out_ptr.add(idx + 32),
                    vreinterpretq_u8_u16(vzip1q_u16(p01_hi, p23_hi)),
                );
                vst1q_u8(
                    out_ptr.add(idx + 48),
                    vreinterpretq_u8_u16(vzip2q_u16(p01_hi, p23_hi)),
                );
            }
            idx += 64;
        }
    }
    while idx + 16 <= len {
        let codes = unsafe { flat_d2_unpack_16(p_ptr.add(idx >> 2)) };
        unsafe { vst1q_u8(out_ptr.add(idx), vqtbl1q_u8(c2s_vec, codes)) };
        idx += 16;
    }
    if idx < len && (idx >> 2) + 4 <= packed.len() {
        let codes = unsafe { flat_d2_unpack_16(p_ptr.add(idx >> 2)) };
        unsafe { write_rem_lt16(out_ptr.add(idx), vqtbl1q_u8(c2s_vec, codes), len - idx) };
        return;
    }
    unsafe { unpack_flat_tail_scalar(2, idx, len, packed, c2s, out_ptr) };
}

/// Safe 8-code D=3 unpack via byte-wise `vsetq_lane_u8` (`neon_flat.h:66-77`).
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

/// NEON 64B/iter `vzip` pair-gather D=3 flat unpack.
#[target_feature(enable = "neon")]
#[inline]
unsafe fn unpack_flat_d3_neon_tail(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    m7: uint8x16_t,
    out_ptr: *mut u8,
) {
    static PAIR_SHUF: [u8; 16] = [0, 1, 0, 1, 1, 2, 2, 3, 3, 4, 3, 4, 4, 5, 5, 6];
    static HSHIFT: [i16; 8] = [5, -1, 1, 3, 5, -1, 1, 3];
    static BSHR: [i8; 16] = [-5, 0, -5, 0, -5, 0, -5, 0, -5, 0, -5, 0, -5, 0, -5, 0];

    let c2s8 = unsafe { vld1_u8(c2s.as_ptr()) };
    let c2s16 = vcombine_u8(c2s8, c2s8);
    let p_ptr = packed.as_ptr();
    let mut idx = 0usize;
    let mut byte_pos = 0usize;

    let fast_len = if packed.len() >= 16 {
        len.min(((packed.len() - 16) * 8) / 3)
    } else {
        0
    };

    if fast_len >= 32 {
        static PAIR6_SHUF: [u8; 16] = [0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11];
        static HSHIFT6: [i16; 8] = [2, -2, 2, -2, 2, -2, 2, -2];
        static BSHR6: [i8; 16] = [-2, 0, -2, 0, -2, 0, -2, 0, -2, 0, -2, 0, -2, 0, -2, 0];
        let c2s32 = uint8x16x2_t(c2s16, c2s16);
        let shuf = unsafe { vld1q_u8(PAIR6_SHUF.as_ptr()) };
        let hshift = unsafe { vld1q_s16(HSHIFT6.as_ptr()) };
        let bshr = unsafe { vld1q_s8(BSHR6.as_ptr()) };
        while idx + 64 <= fast_len {
            let raw0 = unsafe { vld1q_u8(p_ptr.add(byte_pos)) };
            let raw1 = unsafe { vld1q_u8(p_ptr.add(byte_pos + 12)) };
            let w0 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw0, shuf)), hshift);
            let w1 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw1, shuf)), hshift);
            let p0 = vshlq_u8(vreinterpretq_u8_u16(w0), bshr);
            let p1 = vshlq_u8(vreinterpretq_u8_u16(w1), bshr);
            let lo0 = vqtbl1q_u8(c2s16, vandq_u8(p0, m7));
            let hi0 = vqtbl2q_u8(c2s32, vshrq_n_u8::<3>(p0));
            let lo1 = vqtbl1q_u8(c2s16, vandq_u8(p1, m7));
            let hi1 = vqtbl2q_u8(c2s32, vshrq_n_u8::<3>(p1));
            unsafe {
                vst1q_u8(out_ptr.add(idx), vzip1q_u8(lo0, hi0));
                vst1q_u8(out_ptr.add(idx + 16), vzip2q_u8(lo0, hi0));
                vst1q_u8(out_ptr.add(idx + 32), vzip1q_u8(lo1, hi1));
                vst1q_u8(out_ptr.add(idx + 48), vzip2q_u8(lo1, hi1));
            }
            idx += 64;
            byte_pos += 24;
        }
        while idx + 32 <= fast_len {
            let raw0 = unsafe { vld1q_u8(p_ptr.add(byte_pos)) };
            let w0 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw0, shuf)), hshift);
            let p0 = vshlq_u8(vreinterpretq_u8_u16(w0), bshr);
            let lo0 = vqtbl1q_u8(c2s16, vandq_u8(p0, m7));
            let hi0 = vqtbl2q_u8(c2s32, vshrq_n_u8::<3>(p0));
            unsafe {
                vst1q_u8(out_ptr.add(idx), vzip1q_u8(lo0, hi0));
                vst1q_u8(out_ptr.add(idx + 16), vzip2q_u8(lo0, hi0));
            }
            idx += 32;
            byte_pos += 12;
        }
    }
    if idx < len && byte_pos + 16 <= packed.len() {
        let pshuf = unsafe { vld1q_u8(PAIR_SHUF.as_ptr()) };
        let phshift = unsafe { vld1q_s16(HSHIFT.as_ptr()) };
        let pbshr = unsafe { vld1q_s8(BSHR.as_ptr()) };
        while idx + 16 <= len && byte_pos + 16 <= packed.len() {
            let raw = unsafe { vld1q_u8(p_ptr.add(byte_pos)) };
            let words = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, pshuf)), phshift);
            let shifted = vshlq_u8(vreinterpretq_u8_u16(words), pbshr);
            unsafe { vst1q_u8(out_ptr.add(idx), vqtbl1q_u8(c2s16, vandq_u8(shifted, m7))) };
            idx += 16;
            byte_pos += 6;
        }
        if (1..16).contains(&(len - idx)) && byte_pos + 16 <= packed.len() {
            let raw = unsafe { vld1q_u8(p_ptr.add(byte_pos)) };
            let words = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, pshuf)), phshift);
            let shifted = vshlq_u8(vreinterpretq_u8_u16(words), pbshr);
            let syms = vqtbl1q_u8(c2s16, vandq_u8(shifted, m7));
            unsafe { write_rem_lt16(out_ptr.add(idx), syms, len - idx) };
            return;
        }
    }
    while idx + 8 <= len {
        let codes = unsafe { flat_d3_unpack_safe(p_ptr.add((idx * 3) >> 3)) };
        unsafe { vst1_u8(out_ptr.add(idx), vtbl1_u8(c2s8, codes)) };
        idx += 8;
    }
    unsafe { unpack_flat_tail_scalar(3, idx, len, packed, c2s, out_ptr) };
}

/// NEON D=4 flat unpack via `vzip1q`/`vzip2q` + `2x vst1q` (`neon.h:499-527`).
#[target_feature(enable = "neon")]
#[inline]
unsafe fn unpack_flat_d4_neon_tail(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    tab: uint8x16_t,
    m0f: uint8x16_t,
    out_ptr: *mut u8,
) {
    static DUP_TAB: [u8; 16] = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7];
    static SHIFT_TAB: [i8; 16] = [0, -4, 0, -4, 0, -4, 0, -4, 0, -4, 0, -4, 0, -4, 0, -4];
    let p_ptr = packed.as_ptr();
    let mut idx = 0usize;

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
    if idx < len && (idx >> 1) + 8 <= packed.len() {
        let raw = unsafe { p_ptr.add(idx >> 1).cast::<u64>().read_unaligned() }.to_le();
        let bm_lo = vreinterpretq_u8_u64(vsetq_lane_u64::<0>(raw, vdupq_n_u64(0)));
        let dup = vqtbl1q_u8(bm_lo, unsafe { vld1q_u8(DUP_TAB.as_ptr()) });
        let codes = vandq_u8(vshlq_u8(dup, unsafe { vld1q_s8(SHIFT_TAB.as_ptr()) }), m0f);
        unsafe { write_rem_lt16(out_ptr.add(idx), vqtbl1q_u8(tab, codes), len - idx) };
        return;
    }
    unsafe { unpack_flat_tail_scalar(4, idx, len, packed, c2s, out_ptr) };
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

/// NEON 2x-unrolled pair-gather D=5 flat unpack (`neon.h:533-569`).
#[target_feature(enable = "neon")]
#[inline]
unsafe fn unpack_flat_d5_neon_tail(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    c2s_vec: uint8x16x2_t,
    m31: uint8x16_t,
    out_ptr: *mut u8,
) {
    static PAIR_SHUF: [u8; 16] = [0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9];
    static HSHIFT: [i16; 8] = [3, 1, -1, -3, 3, 1, -1, -3];
    static BSHR: [i8; 16] = [-3, 0, -3, 0, -3, 0, -3, 0, -3, 0, -3, 0, -3, 0, -3, 0];

    let p_ptr = packed.as_ptr();
    let mut idx = 0usize;
    let mut byte_pos = 0usize;

    if packed.len() >= 16 {
        let fast_len = len.min(((packed.len() - 16) * 8) / 5);
        let shuf = unsafe { vld1q_u8(PAIR_SHUF.as_ptr()) };
        let hshift = unsafe { vld1q_s16(HSHIFT.as_ptr()) };
        let bshr = unsafe { vld1q_s8(BSHR.as_ptr()) };
        while idx + 32 <= fast_len {
            let raw0 = unsafe { vld1q_u8(p_ptr.add(byte_pos)) };
            let raw1 = unsafe { vld1q_u8(p_ptr.add(byte_pos + 10)) };
            let w0 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw0, shuf)), hshift);
            let w1 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw1, shuf)), hshift);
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
        if (1..16).contains(&(len - idx)) && byte_pos + 16 <= packed.len() {
            let raw = unsafe { vld1q_u8(p_ptr.add(byte_pos)) };
            let words = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, shuf)), hshift);
            let codes = vandq_u8(vshlq_u8(vreinterpretq_u8_u16(words), bshr), m31);
            unsafe { write_rem_lt16(out_ptr.add(idx), vqtbl2q_u8(c2s_vec, codes), len - idx) };
            return;
        }
    }
    while idx + 8 <= len {
        let codes = unsafe { flat_d5_unpack_safe(p_ptr.add((idx * 5) >> 3)) };
        unsafe { vst1_u8(out_ptr.add(idx), vqtbl2_u8(c2s_vec, codes)) };
        idx += 8;
    }
    unsafe { unpack_flat_tail_scalar(5, idx, len, packed, c2s, out_ptr) };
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

/// NEON 2x-unrolled pair-gather D=6 flat unpack (`neon.h:573-611`).
#[target_feature(enable = "neon")]
#[inline]
unsafe fn unpack_flat_d6_neon_tail(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    c2s_vec: uint8x16x4_t,
    m63: uint8x16_t,
    out_ptr: *mut u8,
) {
    static PAIR_SHUF: [u8; 16] = [0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11];
    static HSHIFT: [i16; 8] = [2, -2, 2, -2, 2, -2, 2, -2];
    static BSHR: [i8; 16] = [-2, 0, -2, 0, -2, 0, -2, 0, -2, 0, -2, 0, -2, 0, -2, 0];

    let p_ptr = packed.as_ptr();
    let mut idx = 0usize;
    let mut byte_pos = 0usize;

    if packed.len() >= 16 {
        let fast_len = len.min(((packed.len() - 16) * 8) / 6);
        let shuf = unsafe { vld1q_u8(PAIR_SHUF.as_ptr()) };
        let hshift = unsafe { vld1q_s16(HSHIFT.as_ptr()) };
        let bshr = unsafe { vld1q_s8(BSHR.as_ptr()) };
        while idx + 32 <= fast_len {
            let raw0 = unsafe { vld1q_u8(p_ptr.add(byte_pos)) };
            let raw1 = unsafe { vld1q_u8(p_ptr.add(byte_pos + 12)) };
            let w0 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw0, shuf)), hshift);
            let w1 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw1, shuf)), hshift);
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
        if (1..16).contains(&(len - idx)) && byte_pos + 16 <= packed.len() {
            let raw = unsafe { vld1q_u8(p_ptr.add(byte_pos)) };
            let words = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, shuf)), hshift);
            let codes = vandq_u8(vshlq_u8(vreinterpretq_u8_u16(words), bshr), m63);
            unsafe { write_rem_lt16(out_ptr.add(idx), vqtbl4q_u8(c2s_vec, codes), len - idx) };
            return;
        }
    }
    while idx + 8 <= len {
        let codes = unsafe { flat_d6_unpack_safe(p_ptr.add((idx * 6) >> 3)) };
        unsafe { vst1_u8(out_ptr.add(idx), vqtbl4_u8(c2s_vec, codes)) };
        idx += 8;
    }
    unsafe { unpack_flat_tail_scalar(6, idx, len, packed, c2s, out_ptr) };
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn flat_d7_unpack_safe(bm_ptr: *const u8) -> uint8x8_t {
    static SHUF_TAB: [u8; 16] = [0, 1, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 6];
    static SHIFT_TAB: [i16; 8] = [0, -7, -6, -5, -4, -3, -2, -1];
    let mut bm_lo = vdupq_n_u8(0);
    bm_lo = vsetq_lane_u8::<0>(unsafe { *bm_ptr }, bm_lo);
    bm_lo = vsetq_lane_u8::<1>(unsafe { *bm_ptr.add(1) }, bm_lo);
    bm_lo = vsetq_lane_u8::<2>(unsafe { *bm_ptr.add(2) }, bm_lo);
    bm_lo = vsetq_lane_u8::<3>(unsafe { *bm_ptr.add(3) }, bm_lo);
    bm_lo = vsetq_lane_u8::<4>(unsafe { *bm_ptr.add(4) }, bm_lo);
    bm_lo = vsetq_lane_u8::<5>(unsafe { *bm_ptr.add(5) }, bm_lo);
    bm_lo = vsetq_lane_u8::<6>(unsafe { *bm_ptr.add(6) }, bm_lo);
    let shuffled = vqtbl1q_u8(bm_lo, unsafe { vld1q_u8(SHUF_TAB.as_ptr()) });
    let shifted = vshlq_u16(vreinterpretq_u16_u8(shuffled), unsafe {
        vld1q_s16(SHIFT_TAB.as_ptr())
    });
    vmovn_u16(vandq_u16(shifted, vdupq_n_u16(0x7F)))
}

/// NEON 2x-unrolled 16-wide pair-gather D=7 natural flat unpack with parallel `vqtbl4q_u8` +
/// `vorrq_u8`.
#[target_feature(enable = "neon")]
#[inline]
#[expect(clippy::too_many_arguments)]
unsafe fn unpack_flat_d7_neon_tail(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 256],
    lo: uint8x16x4_t,
    hi: uint8x16x4_t,
    sub64q: uint8x16_t,
    m7f: uint8x16_t,
    out_ptr: *mut u8,
) {
    static GATHER_LO: [u8; 16] = [0, 1, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7];
    static GATHER_HI: [u8; 16] = [7, 8, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14];
    static SHIFT_D7: [i16; 8] = [0, -7, -6, -5, -4, -3, -2, -1];

    let p_ptr = packed.as_ptr();
    let mut idx = 0usize;
    let mut byte_pos = 0usize;

    if packed.len() >= 16 {
        let fast_len = len.min(((packed.len() - 16) * 8) / 7);
        let gather_lo = unsafe { vld1q_u8(GATHER_LO.as_ptr()) };
        let gather_hi = unsafe { vld1q_u8(GATHER_HI.as_ptr()) };
        let shift = unsafe { vld1q_s16(SHIFT_D7.as_ptr()) };
        while idx + 32 <= fast_len {
            let win0 = unsafe { vld1q_u8(p_ptr.add(byte_pos)) };
            let win1 = unsafe { vld1q_u8(p_ptr.add(byte_pos + 14)) };
            let vl0 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(win0, gather_lo)), shift);
            let vh0 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(win0, gather_hi)), shift);
            let vl1 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(win1, gather_lo)), shift);
            let vh1 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(win1, gather_hi)), shift);
            let c0 = vandq_u8(
                vuzp1q_u8(vreinterpretq_u8_u16(vl0), vreinterpretq_u8_u16(vh0)),
                m7f,
            );
            let c1 = vandq_u8(
                vuzp1q_u8(vreinterpretq_u8_u16(vl1), vreinterpretq_u8_u16(vh1)),
                m7f,
            );
            let s0 = vorrq_u8(vqtbl4q_u8(lo, c0), vqtbl4q_u8(hi, vsubq_u8(c0, sub64q)));
            let s1 = vorrq_u8(vqtbl4q_u8(lo, c1), vqtbl4q_u8(hi, vsubq_u8(c1, sub64q)));
            unsafe {
                vst1q_u8(out_ptr.add(idx), s0);
                vst1q_u8(out_ptr.add(idx + 16), s1);
            }
            idx += 32;
            byte_pos += 28;
        }
        while idx + 16 <= len && byte_pos + 16 <= packed.len() {
            let win = unsafe { vld1q_u8(p_ptr.add(byte_pos)) };
            let vl = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(win, gather_lo)), shift);
            let vh = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(win, gather_hi)), shift);
            let codes = vandq_u8(
                vuzp1q_u8(vreinterpretq_u8_u16(vl), vreinterpretq_u8_u16(vh)),
                m7f,
            );
            let syms = vorrq_u8(
                vqtbl4q_u8(lo, codes),
                vqtbl4q_u8(hi, vsubq_u8(codes, sub64q)),
            );
            unsafe { vst1q_u8(out_ptr.add(idx), syms) };
            idx += 16;
            byte_pos += 14;
        }
        if (1..16).contains(&(len - idx)) && byte_pos + 16 <= packed.len() {
            let win = unsafe { vld1q_u8(p_ptr.add(byte_pos)) };
            let vl = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(win, gather_lo)), shift);
            let vh = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(win, gather_hi)), shift);
            let codes = vandq_u8(
                vuzp1q_u8(vreinterpretq_u8_u16(vl), vreinterpretq_u8_u16(vh)),
                m7f,
            );
            let syms = vorrq_u8(
                vqtbl4q_u8(lo, codes),
                vqtbl4q_u8(hi, vsubq_u8(codes, sub64q)),
            );
            unsafe { write_rem_lt16(out_ptr.add(idx), syms, len - idx) };
            return;
        }
    }
    let sub64 = vget_low_u8(sub64q);
    while idx + 8 <= len {
        let codes = unsafe { flat_d7_unpack_safe(p_ptr.add((idx * 7) >> 3)) };
        let syms = vorr_u8(vqtbl4_u8(lo, codes), vqtbl4_u8(hi, vsub_u8(codes, sub64)));
        unsafe { vst1_u8(out_ptr.add(idx), syms) };
        idx += 8;
    }
    while idx < len {
        let bp = idx * 7;
        let byte_idx = bp >> 3;
        let bit_off = bp & 7;
        let mut val = u32::from(packed[byte_idx]);
        if bit_off + 7 > 8 && byte_idx + 1 < packed.len() {
            val |= u32::from(packed[byte_idx + 1]) << 8;
        }
        unsafe { *out_ptr.add(idx) = c2s[((val >> bit_off) & 0x7F) as usize] };
        idx += 1;
    }
}

pub(super) static BIT_WEIGHTS_16: [u8; 16] =
    [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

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

/// NEON SIMD natural flat packers for `D in 2..=7` (`neon.h:1189-1291` + `neon_pack.h`).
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

// ============================================================================
// Hybrid Vertical Flat-Region Kernels (`D in 2..=7`)
// - Compile-time immediate `vshrq_n_u8` + single-instruction `vsliq_n_u8` on
//   byte-straddling steps (eliminating shift-table vectors + `vorrq_u8`).
// - `vqtbx4q_u8` high-half lookup on `D = 7` (eliminating `vorrq_u8`).
// - 2-quarter (`+0` and `+16`) paired `ldp`/`stp` interleaving in `vert512_*`
//   to hide `vqtbl4q`/`vqtbx4q` latency and coalesce 32-byte cache-line accesses.
// ============================================================================

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vert_merge_subblock_d2(blk: *const u8, out: *mut u8, tab: uint8x16_t, maskv: uint8x16_t) {
    let (c0, c1) = unsafe { (vld1q_u8(blk), vld1q_u8(blk.add(16))) };
    unsafe {
        vst1q_u8(out, vqtbl1q_u8(tab, vandq_u8(c0, maskv)));
        vst1q_u8(
            out.add(16),
            vqtbl1q_u8(tab, vandq_u8(vshrq_n_u8::<2>(c0), maskv)),
        );
        vst1q_u8(
            out.add(32),
            vqtbl1q_u8(tab, vandq_u8(vshrq_n_u8::<4>(c0), maskv)),
        );
        vst1q_u8(out.add(48), vqtbl1q_u8(tab, vshrq_n_u8::<6>(c0)));
        vst1q_u8(out.add(64), vqtbl1q_u8(tab, vandq_u8(c1, maskv)));
        vst1q_u8(
            out.add(80),
            vqtbl1q_u8(tab, vandq_u8(vshrq_n_u8::<2>(c1), maskv)),
        );
        vst1q_u8(
            out.add(96),
            vqtbl1q_u8(tab, vandq_u8(vshrq_n_u8::<4>(c1), maskv)),
        );
        vst1q_u8(out.add(112), vqtbl1q_u8(tab, vshrq_n_u8::<6>(c1)));
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vert512_merge_pair_d2(blk: *const u8, out: *mut u8, tab: uint8x16_t, maskv: uint8x16_t) {
    let (a0, b0, a1, b1) = unsafe {
        (
            vld1q_u8(blk),
            vld1q_u8(blk.add(16)),
            vld1q_u8(blk.add(64)),
            vld1q_u8(blk.add(80)),
        )
    };
    unsafe {
        vst1q_u8(out, vqtbl1q_u8(tab, vandq_u8(a0, maskv)));
        vst1q_u8(out.add(16), vqtbl1q_u8(tab, vandq_u8(b0, maskv)));
        vst1q_u8(
            out.add(64),
            vqtbl1q_u8(tab, vandq_u8(vshrq_n_u8::<2>(a0), maskv)),
        );
        vst1q_u8(
            out.add(80),
            vqtbl1q_u8(tab, vandq_u8(vshrq_n_u8::<2>(b0), maskv)),
        );
        vst1q_u8(
            out.add(128),
            vqtbl1q_u8(tab, vandq_u8(vshrq_n_u8::<4>(a0), maskv)),
        );
        vst1q_u8(
            out.add(144),
            vqtbl1q_u8(tab, vandq_u8(vshrq_n_u8::<4>(b0), maskv)),
        );
        vst1q_u8(out.add(192), vqtbl1q_u8(tab, vshrq_n_u8::<6>(a0)));
        vst1q_u8(out.add(208), vqtbl1q_u8(tab, vshrq_n_u8::<6>(b0)));
        vst1q_u8(out.add(256), vqtbl1q_u8(tab, vandq_u8(a1, maskv)));
        vst1q_u8(out.add(272), vqtbl1q_u8(tab, vandq_u8(b1, maskv)));
        vst1q_u8(
            out.add(320),
            vqtbl1q_u8(tab, vandq_u8(vshrq_n_u8::<2>(a1), maskv)),
        );
        vst1q_u8(
            out.add(336),
            vqtbl1q_u8(tab, vandq_u8(vshrq_n_u8::<2>(b1), maskv)),
        );
        vst1q_u8(
            out.add(384),
            vqtbl1q_u8(tab, vandq_u8(vshrq_n_u8::<4>(a1), maskv)),
        );
        vst1q_u8(
            out.add(400),
            vqtbl1q_u8(tab, vandq_u8(vshrq_n_u8::<4>(b1), maskv)),
        );
        vst1q_u8(out.add(448), vqtbl1q_u8(tab, vshrq_n_u8::<6>(a1)));
        vst1q_u8(out.add(464), vqtbl1q_u8(tab, vshrq_n_u8::<6>(b1)));
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vert_merge_subblock_d3(blk: *const u8, out: *mut u8, tab: uint8x16_t, maskv: uint8x16_t) {
    let (c0, c1, c2) = unsafe { (vld1q_u8(blk), vld1q_u8(blk.add(16)), vld1q_u8(blk.add(32))) };
    let k0 = vandq_u8(c0, maskv);
    let k1 = vandq_u8(vshrq_n_u8::<3>(c0), maskv);
    let k2 = vandq_u8(vsliq_n_u8::<2>(vshrq_n_u8::<6>(c0), c1), maskv);
    let k3 = vandq_u8(vshrq_n_u8::<1>(c1), maskv);
    let k4 = vandq_u8(vshrq_n_u8::<4>(c1), maskv);
    let k5 = vandq_u8(vsliq_n_u8::<1>(vshrq_n_u8::<7>(c1), c2), maskv);
    let k6 = vandq_u8(vshrq_n_u8::<2>(c2), maskv);
    let k7 = vshrq_n_u8::<5>(c2);
    unsafe {
        vst1q_u8(out, vqtbl1q_u8(tab, k0));
        vst1q_u8(out.add(16), vqtbl1q_u8(tab, k1));
        vst1q_u8(out.add(32), vqtbl1q_u8(tab, k2));
        vst1q_u8(out.add(48), vqtbl1q_u8(tab, k3));
        vst1q_u8(out.add(64), vqtbl1q_u8(tab, k4));
        vst1q_u8(out.add(80), vqtbl1q_u8(tab, k5));
        vst1q_u8(out.add(96), vqtbl1q_u8(tab, k6));
        vst1q_u8(out.add(112), vqtbl1q_u8(tab, k7));
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vert512_merge_pair_d3(blk: *const u8, out: *mut u8, tab: uint8x16_t, maskv: uint8x16_t) {
    let (a0, b0, a1, b1, a2, b2) = unsafe {
        (
            vld1q_u8(blk),
            vld1q_u8(blk.add(16)),
            vld1q_u8(blk.add(64)),
            vld1q_u8(blk.add(80)),
            vld1q_u8(blk.add(128)),
            vld1q_u8(blk.add(144)),
        )
    };
    unsafe {
        vst1q_u8(out, vqtbl1q_u8(tab, vandq_u8(a0, maskv)));
        vst1q_u8(out.add(16), vqtbl1q_u8(tab, vandq_u8(b0, maskv)));
        vst1q_u8(
            out.add(64),
            vqtbl1q_u8(tab, vandq_u8(vshrq_n_u8::<3>(a0), maskv)),
        );
        vst1q_u8(
            out.add(80),
            vqtbl1q_u8(tab, vandq_u8(vshrq_n_u8::<3>(b0), maskv)),
        );
        vst1q_u8(
            out.add(128),
            vqtbl1q_u8(
                tab,
                vandq_u8(vsliq_n_u8::<2>(vshrq_n_u8::<6>(a0), a1), maskv),
            ),
        );
        vst1q_u8(
            out.add(144),
            vqtbl1q_u8(
                tab,
                vandq_u8(vsliq_n_u8::<2>(vshrq_n_u8::<6>(b0), b1), maskv),
            ),
        );
        vst1q_u8(
            out.add(192),
            vqtbl1q_u8(tab, vandq_u8(vshrq_n_u8::<1>(a1), maskv)),
        );
        vst1q_u8(
            out.add(208),
            vqtbl1q_u8(tab, vandq_u8(vshrq_n_u8::<1>(b1), maskv)),
        );
        vst1q_u8(
            out.add(256),
            vqtbl1q_u8(tab, vandq_u8(vshrq_n_u8::<4>(a1), maskv)),
        );
        vst1q_u8(
            out.add(272),
            vqtbl1q_u8(tab, vandq_u8(vshrq_n_u8::<4>(b1), maskv)),
        );
        vst1q_u8(
            out.add(320),
            vqtbl1q_u8(
                tab,
                vandq_u8(vsliq_n_u8::<1>(vshrq_n_u8::<7>(a1), a2), maskv),
            ),
        );
        vst1q_u8(
            out.add(336),
            vqtbl1q_u8(
                tab,
                vandq_u8(vsliq_n_u8::<1>(vshrq_n_u8::<7>(b1), b2), maskv),
            ),
        );
        vst1q_u8(
            out.add(384),
            vqtbl1q_u8(tab, vandq_u8(vshrq_n_u8::<2>(a2), maskv)),
        );
        vst1q_u8(
            out.add(400),
            vqtbl1q_u8(tab, vandq_u8(vshrq_n_u8::<2>(b2), maskv)),
        );
        vst1q_u8(out.add(448), vqtbl1q_u8(tab, vshrq_n_u8::<5>(a2)));
        vst1q_u8(out.add(464), vqtbl1q_u8(tab, vshrq_n_u8::<5>(b2)));
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vert_merge_subblock_d4(blk: *const u8, out: *mut u8, tab: uint8x16_t, maskv: uint8x16_t) {
    let (c0, c1, c2, c3) = unsafe {
        (
            vld1q_u8(blk),
            vld1q_u8(blk.add(16)),
            vld1q_u8(blk.add(32)),
            vld1q_u8(blk.add(48)),
        )
    };
    unsafe {
        vst1q_u8(out, vqtbl1q_u8(tab, vandq_u8(c0, maskv)));
        vst1q_u8(out.add(16), vqtbl1q_u8(tab, vshrq_n_u8::<4>(c0)));
        vst1q_u8(out.add(32), vqtbl1q_u8(tab, vandq_u8(c1, maskv)));
        vst1q_u8(out.add(48), vqtbl1q_u8(tab, vshrq_n_u8::<4>(c1)));
        vst1q_u8(out.add(64), vqtbl1q_u8(tab, vandq_u8(c2, maskv)));
        vst1q_u8(out.add(80), vqtbl1q_u8(tab, vshrq_n_u8::<4>(c2)));
        vst1q_u8(out.add(96), vqtbl1q_u8(tab, vandq_u8(c3, maskv)));
        vst1q_u8(out.add(112), vqtbl1q_u8(tab, vshrq_n_u8::<4>(c3)));
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vert512_merge_pair_d4(blk: *const u8, out: *mut u8, tab: uint8x16_t, maskv: uint8x16_t) {
    let (a0, b0, a1, b1, a2, b2, a3, b3) = unsafe {
        (
            vld1q_u8(blk),
            vld1q_u8(blk.add(16)),
            vld1q_u8(blk.add(64)),
            vld1q_u8(blk.add(80)),
            vld1q_u8(blk.add(128)),
            vld1q_u8(blk.add(144)),
            vld1q_u8(blk.add(192)),
            vld1q_u8(blk.add(208)),
        )
    };
    unsafe {
        vst1q_u8(out, vqtbl1q_u8(tab, vandq_u8(a0, maskv)));
        vst1q_u8(out.add(16), vqtbl1q_u8(tab, vandq_u8(b0, maskv)));
        vst1q_u8(out.add(64), vqtbl1q_u8(tab, vshrq_n_u8::<4>(a0)));
        vst1q_u8(out.add(80), vqtbl1q_u8(tab, vshrq_n_u8::<4>(b0)));
        vst1q_u8(out.add(128), vqtbl1q_u8(tab, vandq_u8(a1, maskv)));
        vst1q_u8(out.add(144), vqtbl1q_u8(tab, vandq_u8(b1, maskv)));
        vst1q_u8(out.add(192), vqtbl1q_u8(tab, vshrq_n_u8::<4>(a1)));
        vst1q_u8(out.add(208), vqtbl1q_u8(tab, vshrq_n_u8::<4>(b1)));
        vst1q_u8(out.add(256), vqtbl1q_u8(tab, vandq_u8(a2, maskv)));
        vst1q_u8(out.add(272), vqtbl1q_u8(tab, vandq_u8(b2, maskv)));
        vst1q_u8(out.add(320), vqtbl1q_u8(tab, vshrq_n_u8::<4>(a2)));
        vst1q_u8(out.add(336), vqtbl1q_u8(tab, vshrq_n_u8::<4>(b2)));
        vst1q_u8(out.add(384), vqtbl1q_u8(tab, vandq_u8(a3, maskv)));
        vst1q_u8(out.add(400), vqtbl1q_u8(tab, vandq_u8(b3, maskv)));
        vst1q_u8(out.add(448), vqtbl1q_u8(tab, vshrq_n_u8::<4>(a3)));
        vst1q_u8(out.add(464), vqtbl1q_u8(tab, vshrq_n_u8::<4>(b3)));
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vert_merge_subblock_d5(
    blk: *const u8,
    out: *mut u8,
    tab: uint8x16x2_t,
    maskv: uint8x16_t,
) {
    let (c0, c1, c2, c3, c4) = unsafe {
        (
            vld1q_u8(blk),
            vld1q_u8(blk.add(16)),
            vld1q_u8(blk.add(32)),
            vld1q_u8(blk.add(48)),
            vld1q_u8(blk.add(64)),
        )
    };
    let k0 = vandq_u8(c0, maskv);
    let k1 = vandq_u8(vsliq_n_u8::<3>(vshrq_n_u8::<5>(c0), c1), maskv);
    let k2 = vandq_u8(vshrq_n_u8::<2>(c1), maskv);
    let k3 = vandq_u8(vsliq_n_u8::<1>(vshrq_n_u8::<7>(c1), c2), maskv);
    let k4 = vandq_u8(vsliq_n_u8::<4>(vshrq_n_u8::<4>(c2), c3), maskv);
    let k5 = vandq_u8(vshrq_n_u8::<1>(c3), maskv);
    let k6 = vandq_u8(vsliq_n_u8::<2>(vshrq_n_u8::<6>(c3), c4), maskv);
    let k7 = vshrq_n_u8::<3>(c4);
    unsafe {
        vst1q_u8(out, vqtbl2q_u8(tab, k0));
        vst1q_u8(out.add(16), vqtbl2q_u8(tab, k1));
        vst1q_u8(out.add(32), vqtbl2q_u8(tab, k2));
        vst1q_u8(out.add(48), vqtbl2q_u8(tab, k3));
        vst1q_u8(out.add(64), vqtbl2q_u8(tab, k4));
        vst1q_u8(out.add(80), vqtbl2q_u8(tab, k5));
        vst1q_u8(out.add(96), vqtbl2q_u8(tab, k6));
        vst1q_u8(out.add(112), vqtbl2q_u8(tab, k7));
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vert512_merge_pair_d5(
    blk: *const u8,
    out: *mut u8,
    tab: uint8x16x2_t,
    maskv: uint8x16_t,
) {
    let (a0, b0, a1, b1, a2, b2, a3, b3, a4, b4) = unsafe {
        (
            vld1q_u8(blk),
            vld1q_u8(blk.add(16)),
            vld1q_u8(blk.add(64)),
            vld1q_u8(blk.add(80)),
            vld1q_u8(blk.add(128)),
            vld1q_u8(blk.add(144)),
            vld1q_u8(blk.add(192)),
            vld1q_u8(blk.add(208)),
            vld1q_u8(blk.add(256)),
            vld1q_u8(blk.add(272)),
        )
    };
    unsafe {
        vst1q_u8(out, vqtbl2q_u8(tab, vandq_u8(a0, maskv)));
        vst1q_u8(out.add(16), vqtbl2q_u8(tab, vandq_u8(b0, maskv)));
        vst1q_u8(
            out.add(64),
            vqtbl2q_u8(
                tab,
                vandq_u8(vsliq_n_u8::<3>(vshrq_n_u8::<5>(a0), a1), maskv),
            ),
        );
        vst1q_u8(
            out.add(80),
            vqtbl2q_u8(
                tab,
                vandq_u8(vsliq_n_u8::<3>(vshrq_n_u8::<5>(b0), b1), maskv),
            ),
        );
        vst1q_u8(
            out.add(128),
            vqtbl2q_u8(tab, vandq_u8(vshrq_n_u8::<2>(a1), maskv)),
        );
        vst1q_u8(
            out.add(144),
            vqtbl2q_u8(tab, vandq_u8(vshrq_n_u8::<2>(b1), maskv)),
        );
        vst1q_u8(
            out.add(192),
            vqtbl2q_u8(
                tab,
                vandq_u8(vsliq_n_u8::<1>(vshrq_n_u8::<7>(a1), a2), maskv),
            ),
        );
        vst1q_u8(
            out.add(208),
            vqtbl2q_u8(
                tab,
                vandq_u8(vsliq_n_u8::<1>(vshrq_n_u8::<7>(b1), b2), maskv),
            ),
        );
        vst1q_u8(
            out.add(256),
            vqtbl2q_u8(
                tab,
                vandq_u8(vsliq_n_u8::<4>(vshrq_n_u8::<4>(a2), a3), maskv),
            ),
        );
        vst1q_u8(
            out.add(272),
            vqtbl2q_u8(
                tab,
                vandq_u8(vsliq_n_u8::<4>(vshrq_n_u8::<4>(b2), b3), maskv),
            ),
        );
        vst1q_u8(
            out.add(320),
            vqtbl2q_u8(tab, vandq_u8(vshrq_n_u8::<1>(a3), maskv)),
        );
        vst1q_u8(
            out.add(336),
            vqtbl2q_u8(tab, vandq_u8(vshrq_n_u8::<1>(b3), maskv)),
        );
        vst1q_u8(
            out.add(384),
            vqtbl2q_u8(
                tab,
                vandq_u8(vsliq_n_u8::<2>(vshrq_n_u8::<6>(a3), a4), maskv),
            ),
        );
        vst1q_u8(
            out.add(400),
            vqtbl2q_u8(
                tab,
                vandq_u8(vsliq_n_u8::<2>(vshrq_n_u8::<6>(b3), b4), maskv),
            ),
        );
        vst1q_u8(out.add(448), vqtbl2q_u8(tab, vshrq_n_u8::<3>(a4)));
        vst1q_u8(out.add(464), vqtbl2q_u8(tab, vshrq_n_u8::<3>(b4)));
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vert_merge_subblock_d6(
    blk: *const u8,
    out: *mut u8,
    tab: uint8x16x4_t,
    maskv: uint8x16_t,
) {
    let (c0, c1, c2, c3, c4, c5) = unsafe {
        (
            vld1q_u8(blk),
            vld1q_u8(blk.add(16)),
            vld1q_u8(blk.add(32)),
            vld1q_u8(blk.add(48)),
            vld1q_u8(blk.add(64)),
            vld1q_u8(blk.add(80)),
        )
    };
    let k0 = vandq_u8(c0, maskv);
    let k1 = vandq_u8(vsliq_n_u8::<2>(vshrq_n_u8::<6>(c0), c1), maskv);
    let k2 = vandq_u8(vsliq_n_u8::<4>(vshrq_n_u8::<4>(c1), c2), maskv);
    let k3 = vshrq_n_u8::<2>(c2);
    let k4 = vandq_u8(c3, maskv);
    let k5 = vandq_u8(vsliq_n_u8::<2>(vshrq_n_u8::<6>(c3), c4), maskv);
    let k6 = vandq_u8(vsliq_n_u8::<4>(vshrq_n_u8::<4>(c4), c5), maskv);
    let k7 = vshrq_n_u8::<2>(c5);
    unsafe {
        vst1q_u8(out, vqtbl4q_u8(tab, k0));
        vst1q_u8(out.add(16), vqtbl4q_u8(tab, k1));
        vst1q_u8(out.add(32), vqtbl4q_u8(tab, k2));
        vst1q_u8(out.add(48), vqtbl4q_u8(tab, k3));
        vst1q_u8(out.add(64), vqtbl4q_u8(tab, k4));
        vst1q_u8(out.add(80), vqtbl4q_u8(tab, k5));
        vst1q_u8(out.add(96), vqtbl4q_u8(tab, k6));
        vst1q_u8(out.add(112), vqtbl4q_u8(tab, k7));
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vert512_merge_pair_d6(
    blk: *const u8,
    out: *mut u8,
    tab: uint8x16x4_t,
    maskv: uint8x16_t,
) {
    unsafe {
        let (a0, b0, a1, b1, a2, b2) = (
            vld1q_u8(blk),
            vld1q_u8(blk.add(16)),
            vld1q_u8(blk.add(64)),
            vld1q_u8(blk.add(80)),
            vld1q_u8(blk.add(128)),
            vld1q_u8(blk.add(144)),
        );
        vst1q_u8(out, vqtbl4q_u8(tab, vandq_u8(a0, maskv)));
        vst1q_u8(out.add(16), vqtbl4q_u8(tab, vandq_u8(b0, maskv)));
        vst1q_u8(
            out.add(64),
            vqtbl4q_u8(
                tab,
                vandq_u8(vsliq_n_u8::<2>(vshrq_n_u8::<6>(a0), a1), maskv),
            ),
        );
        vst1q_u8(
            out.add(80),
            vqtbl4q_u8(
                tab,
                vandq_u8(vsliq_n_u8::<2>(vshrq_n_u8::<6>(b0), b1), maskv),
            ),
        );
        vst1q_u8(
            out.add(128),
            vqtbl4q_u8(
                tab,
                vandq_u8(vsliq_n_u8::<4>(vshrq_n_u8::<4>(a1), a2), maskv),
            ),
        );
        vst1q_u8(
            out.add(144),
            vqtbl4q_u8(
                tab,
                vandq_u8(vsliq_n_u8::<4>(vshrq_n_u8::<4>(b1), b2), maskv),
            ),
        );
        vst1q_u8(out.add(192), vqtbl4q_u8(tab, vshrq_n_u8::<2>(a2)));
        vst1q_u8(out.add(208), vqtbl4q_u8(tab, vshrq_n_u8::<2>(b2)));

        let (a3, b3, a4, b4, a5, b5) = (
            vld1q_u8(blk.add(192)),
            vld1q_u8(blk.add(208)),
            vld1q_u8(blk.add(256)),
            vld1q_u8(blk.add(272)),
            vld1q_u8(blk.add(320)),
            vld1q_u8(blk.add(336)),
        );
        vst1q_u8(out.add(256), vqtbl4q_u8(tab, vandq_u8(a3, maskv)));
        vst1q_u8(out.add(272), vqtbl4q_u8(tab, vandq_u8(b3, maskv)));
        vst1q_u8(
            out.add(320),
            vqtbl4q_u8(
                tab,
                vandq_u8(vsliq_n_u8::<2>(vshrq_n_u8::<6>(a3), a4), maskv),
            ),
        );
        vst1q_u8(
            out.add(336),
            vqtbl4q_u8(
                tab,
                vandq_u8(vsliq_n_u8::<2>(vshrq_n_u8::<6>(b3), b4), maskv),
            ),
        );
        vst1q_u8(
            out.add(384),
            vqtbl4q_u8(
                tab,
                vandq_u8(vsliq_n_u8::<4>(vshrq_n_u8::<4>(a4), a5), maskv),
            ),
        );
        vst1q_u8(
            out.add(400),
            vqtbl4q_u8(
                tab,
                vandq_u8(vsliq_n_u8::<4>(vshrq_n_u8::<4>(b4), b5), maskv),
            ),
        );
        vst1q_u8(out.add(448), vqtbl4q_u8(tab, vshrq_n_u8::<2>(a5)));
        vst1q_u8(out.add(464), vqtbl4q_u8(tab, vshrq_n_u8::<2>(b5)));
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vert_merge_subblock_d7(
    blk: *const u8,
    out: *mut u8,
    lo: uint8x16x4_t,
    hi: uint8x16x4_t,
    s64: uint8x16_t,
    maskv: uint8x16_t,
) {
    let map =
        |codes: uint8x16_t| vorrq_u8(vqtbl4q_u8(lo, codes), vqtbl4q_u8(hi, vsubq_u8(codes, s64)));
    unsafe {
        let (c0, c1, c2, c3) = (
            vld1q_u8(blk),
            vld1q_u8(blk.add(16)),
            vld1q_u8(blk.add(32)),
            vld1q_u8(blk.add(48)),
        );
        vst1q_u8(out, map(vandq_u8(c0, maskv)));
        vst1q_u8(
            out.add(16),
            map(vandq_u8(vsliq_n_u8::<1>(vshrq_n_u8::<7>(c0), c1), maskv)),
        );
        vst1q_u8(
            out.add(32),
            map(vandq_u8(vsliq_n_u8::<2>(vshrq_n_u8::<6>(c1), c2), maskv)),
        );
        let (c4, c5, c6) = (
            vld1q_u8(blk.add(64)),
            vld1q_u8(blk.add(80)),
            vld1q_u8(blk.add(96)),
        );
        vst1q_u8(
            out.add(48),
            map(vandq_u8(vsliq_n_u8::<3>(vshrq_n_u8::<5>(c2), c3), maskv)),
        );
        vst1q_u8(
            out.add(64),
            map(vandq_u8(vsliq_n_u8::<4>(vshrq_n_u8::<4>(c3), c4), maskv)),
        );
        vst1q_u8(
            out.add(80),
            map(vandq_u8(vsliq_n_u8::<5>(vshrq_n_u8::<3>(c4), c5), maskv)),
        );
        vst1q_u8(
            out.add(96),
            map(vandq_u8(vsliq_n_u8::<6>(vshrq_n_u8::<2>(c5), c6), maskv)),
        );
        vst1q_u8(out.add(112), map(vshrq_n_u8::<1>(c6)));
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vert512_merge_pair_d7(
    blk: *const u8,
    out: *mut u8,
    lo: uint8x16x4_t,
    hi: uint8x16x4_t,
    s64: uint8x16_t,
    maskv: uint8x16_t,
) {
    let map =
        |codes: uint8x16_t| vorrq_u8(vqtbl4q_u8(lo, codes), vqtbl4q_u8(hi, vsubq_u8(codes, s64)));
    unsafe {
        let (a0, b0) = (vld1q_u8(blk), vld1q_u8(blk.add(16)));
        let (a1, b1) = (vld1q_u8(blk.add(64)), vld1q_u8(blk.add(80)));
        vst1q_u8(out, map(vandq_u8(a0, maskv)));
        vst1q_u8(out.add(16), map(vandq_u8(b0, maskv)));

        let (a2, b2) = (vld1q_u8(blk.add(128)), vld1q_u8(blk.add(144)));
        vst1q_u8(
            out.add(64),
            map(vandq_u8(vsliq_n_u8::<1>(vshrq_n_u8::<7>(a0), a1), maskv)),
        );
        vst1q_u8(
            out.add(80),
            map(vandq_u8(vsliq_n_u8::<1>(vshrq_n_u8::<7>(b0), b1), maskv)),
        );

        let (a3, b3) = (vld1q_u8(blk.add(192)), vld1q_u8(blk.add(208)));
        vst1q_u8(
            out.add(128),
            map(vandq_u8(vsliq_n_u8::<2>(vshrq_n_u8::<6>(a1), a2), maskv)),
        );
        vst1q_u8(
            out.add(144),
            map(vandq_u8(vsliq_n_u8::<2>(vshrq_n_u8::<6>(b1), b2), maskv)),
        );

        let (a4, b4) = (vld1q_u8(blk.add(256)), vld1q_u8(blk.add(272)));
        vst1q_u8(
            out.add(192),
            map(vandq_u8(vsliq_n_u8::<3>(vshrq_n_u8::<5>(a2), a3), maskv)),
        );
        vst1q_u8(
            out.add(208),
            map(vandq_u8(vsliq_n_u8::<3>(vshrq_n_u8::<5>(b2), b3), maskv)),
        );

        let (a5, b5) = (vld1q_u8(blk.add(320)), vld1q_u8(blk.add(336)));
        vst1q_u8(
            out.add(256),
            map(vandq_u8(vsliq_n_u8::<4>(vshrq_n_u8::<4>(a3), a4), maskv)),
        );
        vst1q_u8(
            out.add(272),
            map(vandq_u8(vsliq_n_u8::<4>(vshrq_n_u8::<4>(b3), b4), maskv)),
        );

        let (a6, b6) = (vld1q_u8(blk.add(384)), vld1q_u8(blk.add(400)));
        vst1q_u8(
            out.add(320),
            map(vandq_u8(vsliq_n_u8::<5>(vshrq_n_u8::<3>(a4), a5), maskv)),
        );
        vst1q_u8(
            out.add(336),
            map(vandq_u8(vsliq_n_u8::<5>(vshrq_n_u8::<3>(b4), b5), maskv)),
        );

        vst1q_u8(
            out.add(384),
            map(vandq_u8(vsliq_n_u8::<6>(vshrq_n_u8::<2>(a5), a6), maskv)),
        );
        vst1q_u8(
            out.add(400),
            map(vandq_u8(vsliq_n_u8::<6>(vshrq_n_u8::<2>(b5), b6), maskv)),
        );

        vst1q_u8(out.add(448), map(vshrq_n_u8::<1>(a6)));
        vst1q_u8(out.add(464), map(vshrq_n_u8::<1>(b6)));
    }
}

/// Unified NEON decode of hybrid `512` / `128` / natural `Flat(d)` regions (`d in 2..=7`), loading
/// `c2s` vectors and bitmask constants once across all three stages.
///
/// # Safety
/// The CPU must support NEON, `d` must be in `2..=7`, `packed.len() >= (n * usize::from(d)).div_ceil(8)`,
/// and `dst` must be valid for `n` byte writes.
#[target_feature(enable = "neon")]
pub(super) unsafe fn unpack_flat_codes_neon(
    d: u8,
    n: usize,
    packed: &[u8],
    c2s: &[u8; 256],
    dst: *mut u8,
) {
    let bm = packed.as_ptr();
    let cp = c2s.as_ptr();
    let blocks512 = n >> 9;
    let n512 = blocks512 << 9;
    let rem512 = n - n512;
    let blocks128 = rem512 >> 7;
    let n128 = blocks128 << 7;
    let nat = rem512 - n128;
    let du = usize::from(d);
    let bytes512 = (n512 * du) >> 3;
    let bytes128 = (n128 * du) >> 3;
    let c2s64 = c2s
        .first_chunk::<64>()
        .unwrap_or_else(|| unreachable!("256-byte c2s holds 64 bytes"));

    match d {
        2 => {
            let tab = unsafe { vld1q_u8(cp) };
            let maskv = vdupq_n_u8(0x03);
            for b in 0..blocks512 {
                unsafe {
                    vert512_merge_pair_d2(bm.add(b * 128), dst.add(b << 9), tab, maskv);
                    vert512_merge_pair_d2(bm.add(b * 128 + 32), dst.add((b << 9) + 32), tab, maskv);
                }
            }
            for b in 0..blocks128 {
                unsafe {
                    vert_merge_subblock_d2(
                        bm.add(bytes512 + b * 32),
                        dst.add(n512 + (b << 7)),
                        tab,
                        maskv,
                    );
                }
            }
            if nat > 0 {
                unsafe {
                    unpack_flat_d2_neon_tail(
                        nat,
                        packed.get_unchecked(bytes512 + bytes128..),
                        c2s64,
                        tab,
                        dst.add(n512 + n128),
                    );
                }
            }
        }
        3 => {
            let tab = unsafe { vld1q_u8(cp) };
            let maskv = vdupq_n_u8(0x07);
            for b in 0..blocks512 {
                unsafe {
                    vert512_merge_pair_d3(bm.add(b * 192), dst.add(b << 9), tab, maskv);
                    vert512_merge_pair_d3(bm.add(b * 192 + 32), dst.add((b << 9) + 32), tab, maskv);
                }
            }
            for b in 0..blocks128 {
                unsafe {
                    vert_merge_subblock_d3(
                        bm.add(bytes512 + b * 48),
                        dst.add(n512 + (b << 7)),
                        tab,
                        maskv,
                    );
                }
            }
            if nat > 0 {
                unsafe {
                    unpack_flat_d3_neon_tail(
                        nat,
                        packed.get_unchecked(bytes512 + bytes128..),
                        c2s64,
                        maskv,
                        dst.add(n512 + n128),
                    );
                }
            }
        }
        4 => {
            let tab = unsafe { vld1q_u8(cp) };
            let maskv = vdupq_n_u8(0x0F);
            for b in 0..blocks512 {
                unsafe {
                    vert512_merge_pair_d4(bm.add(b * 256), dst.add(b << 9), tab, maskv);
                    vert512_merge_pair_d4(bm.add(b * 256 + 32), dst.add((b << 9) + 32), tab, maskv);
                }
            }
            for b in 0..blocks128 {
                unsafe {
                    vert_merge_subblock_d4(
                        bm.add(bytes512 + b * 64),
                        dst.add(n512 + (b << 7)),
                        tab,
                        maskv,
                    );
                }
            }
            if nat > 0 {
                unsafe {
                    unpack_flat_d4_neon_tail(
                        nat,
                        packed.get_unchecked(bytes512 + bytes128..),
                        c2s64,
                        tab,
                        maskv,
                        dst.add(n512 + n128),
                    );
                }
            }
        }
        5 => {
            let tab = uint8x16x2_t(unsafe { vld1q_u8(cp) }, unsafe { vld1q_u8(cp.add(16)) });
            let maskv = vdupq_n_u8(0x1F);
            for b in 0..blocks512 {
                unsafe {
                    vert512_merge_pair_d5(bm.add(b * 320), dst.add(b << 9), tab, maskv);
                    vert512_merge_pair_d5(bm.add(b * 320 + 32), dst.add((b << 9) + 32), tab, maskv);
                }
            }
            for b in 0..blocks128 {
                unsafe {
                    vert_merge_subblock_d5(
                        bm.add(bytes512 + b * 80),
                        dst.add(n512 + (b << 7)),
                        tab,
                        maskv,
                    );
                }
            }
            if nat > 0 {
                unsafe {
                    unpack_flat_d5_neon_tail(
                        nat,
                        packed.get_unchecked(bytes512 + bytes128..),
                        c2s64,
                        tab,
                        maskv,
                        dst.add(n512 + n128),
                    );
                }
            }
        }
        6 => {
            let tab = uint8x16x4_t(
                unsafe { vld1q_u8(cp) },
                unsafe { vld1q_u8(cp.add(16)) },
                unsafe { vld1q_u8(cp.add(32)) },
                unsafe { vld1q_u8(cp.add(48)) },
            );
            let maskv = vdupq_n_u8(0x3F);
            for b in 0..blocks512 {
                unsafe {
                    vert512_merge_pair_d6(bm.add(b * 384), dst.add(b << 9), tab, maskv);
                    vert512_merge_pair_d6(bm.add(b * 384 + 32), dst.add((b << 9) + 32), tab, maskv);
                }
            }
            for b in 0..blocks128 {
                unsafe {
                    vert_merge_subblock_d6(
                        bm.add(bytes512 + b * 96),
                        dst.add(n512 + (b << 7)),
                        tab,
                        maskv,
                    );
                }
            }
            if nat > 0 {
                unsafe {
                    unpack_flat_d6_neon_tail(
                        nat,
                        packed.get_unchecked(bytes512 + bytes128..),
                        c2s64,
                        tab,
                        maskv,
                        dst.add(n512 + n128),
                    );
                }
            }
        }
        _ => {
            let lo = uint8x16x4_t(
                unsafe { vld1q_u8(cp) },
                unsafe { vld1q_u8(cp.add(16)) },
                unsafe { vld1q_u8(cp.add(32)) },
                unsafe { vld1q_u8(cp.add(48)) },
            );
            let hi = uint8x16x4_t(
                unsafe { vld1q_u8(cp.add(64)) },
                unsafe { vld1q_u8(cp.add(80)) },
                unsafe { vld1q_u8(cp.add(96)) },
                unsafe { vld1q_u8(cp.add(112)) },
            );
            let s64 = vdupq_n_u8(64);
            let maskv = vdupq_n_u8(0x7F);
            for b in 0..blocks512 {
                unsafe {
                    vert512_merge_pair_d7(bm.add(b * 448), dst.add(b << 9), lo, hi, s64, maskv);
                    vert512_merge_pair_d7(
                        bm.add(b * 448 + 32),
                        dst.add((b << 9) + 32),
                        lo,
                        hi,
                        s64,
                        maskv,
                    );
                }
            }
            for b in 0..blocks128 {
                unsafe {
                    vert_merge_subblock_d7(
                        bm.add(bytes512 + b * 112),
                        dst.add(n512 + (b << 7)),
                        lo,
                        hi,
                        s64,
                        maskv,
                    );
                }
            }
            if nat > 0 {
                unsafe {
                    unpack_flat_d7_neon_tail(
                        nat,
                        packed.get_unchecked(bytes512 + bytes128..),
                        c2s,
                        lo,
                        hi,
                        s64,
                        maskv,
                        dst.add(n512 + n128),
                    );
                }
            }
        }
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn ld16_sub<const BASE_ZERO: bool>(p: *const u8, basev: uint8x16_t) -> uint8x16_t {
    let v = unsafe { vld1q_u8(p) };
    if BASE_ZERO { v } else { vsubq_u8(v, basev) }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vert_pack_subblock_d2<const BASE_ZERO: bool>(
    blk: *mut u8,
    r: *const u8,
    basev: uint8x16_t,
) {
    let v0 = unsafe { ld16_sub::<BASE_ZERO>(r, basev) };
    let v1 = unsafe { ld16_sub::<BASE_ZERO>(r.add(16), basev) };
    let v2 = unsafe { ld16_sub::<BASE_ZERO>(r.add(32), basev) };
    let v3 = unsafe { ld16_sub::<BASE_ZERO>(r.add(48), basev) };
    let v4 = unsafe { ld16_sub::<BASE_ZERO>(r.add(64), basev) };
    let v5 = unsafe { ld16_sub::<BASE_ZERO>(r.add(80), basev) };
    let v6 = unsafe { ld16_sub::<BASE_ZERO>(r.add(96), basev) };
    let v7 = unsafe { ld16_sub::<BASE_ZERO>(r.add(112), basev) };
    let mut c0 = v0;
    c0 = vsliq_n_u8::<2>(c0, v1);
    c0 = vsliq_n_u8::<4>(c0, v2);
    c0 = vsliq_n_u8::<6>(c0, v3);
    let mut c1 = v4;
    c1 = vsliq_n_u8::<2>(c1, v5);
    c1 = vsliq_n_u8::<4>(c1, v6);
    c1 = vsliq_n_u8::<6>(c1, v7);
    unsafe {
        vst1q_u8(blk, c0);
        vst1q_u8(blk.add(16), c1);
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vert_pack_subblock_d3<const BASE_ZERO: bool>(
    blk: *mut u8,
    r: *const u8,
    basev: uint8x16_t,
) {
    let v0 = unsafe { ld16_sub::<BASE_ZERO>(r, basev) };
    let v1 = unsafe { ld16_sub::<BASE_ZERO>(r.add(16), basev) };
    let v2 = unsafe { ld16_sub::<BASE_ZERO>(r.add(32), basev) };
    let v3 = unsafe { ld16_sub::<BASE_ZERO>(r.add(48), basev) };
    let v4 = unsafe { ld16_sub::<BASE_ZERO>(r.add(64), basev) };
    let v5 = unsafe { ld16_sub::<BASE_ZERO>(r.add(80), basev) };
    let v6 = unsafe { ld16_sub::<BASE_ZERO>(r.add(96), basev) };
    let v7 = unsafe { ld16_sub::<BASE_ZERO>(r.add(112), basev) };
    let mut c0 = v0;
    c0 = vsliq_n_u8::<3>(c0, v1);
    c0 = vsliq_n_u8::<6>(c0, v2);
    let mut c1 = vshrq_n_u8::<2>(v2);
    c1 = vsliq_n_u8::<1>(c1, v3);
    c1 = vsliq_n_u8::<4>(c1, v4);
    c1 = vsliq_n_u8::<7>(c1, v5);
    let mut c2 = vshrq_n_u8::<1>(v5);
    c2 = vsliq_n_u8::<2>(c2, v6);
    c2 = vsliq_n_u8::<5>(c2, v7);
    unsafe {
        vst1q_u8(blk, c0);
        vst1q_u8(blk.add(16), c1);
        vst1q_u8(blk.add(32), c2);
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vert_pack_subblock_d4<const BASE_ZERO: bool>(
    blk: *mut u8,
    r: *const u8,
    basev: uint8x16_t,
) {
    let v0 = unsafe { ld16_sub::<BASE_ZERO>(r, basev) };
    let v1 = unsafe { ld16_sub::<BASE_ZERO>(r.add(16), basev) };
    let v2 = unsafe { ld16_sub::<BASE_ZERO>(r.add(32), basev) };
    let v3 = unsafe { ld16_sub::<BASE_ZERO>(r.add(48), basev) };
    let v4 = unsafe { ld16_sub::<BASE_ZERO>(r.add(64), basev) };
    let v5 = unsafe { ld16_sub::<BASE_ZERO>(r.add(80), basev) };
    let v6 = unsafe { ld16_sub::<BASE_ZERO>(r.add(96), basev) };
    let v7 = unsafe { ld16_sub::<BASE_ZERO>(r.add(112), basev) };
    let c0 = vsliq_n_u8::<4>(v0, v1);
    let c1 = vsliq_n_u8::<4>(v2, v3);
    let c2 = vsliq_n_u8::<4>(v4, v5);
    let c3 = vsliq_n_u8::<4>(v6, v7);
    unsafe {
        vst1q_u8(blk, c0);
        vst1q_u8(blk.add(16), c1);
        vst1q_u8(blk.add(32), c2);
        vst1q_u8(blk.add(48), c3);
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vert_pack_subblock_d5<const BASE_ZERO: bool>(
    blk: *mut u8,
    r: *const u8,
    basev: uint8x16_t,
) {
    let v0 = unsafe { ld16_sub::<BASE_ZERO>(r, basev) };
    let v1 = unsafe { ld16_sub::<BASE_ZERO>(r.add(16), basev) };
    let v2 = unsafe { ld16_sub::<BASE_ZERO>(r.add(32), basev) };
    let v3 = unsafe { ld16_sub::<BASE_ZERO>(r.add(48), basev) };
    let v4 = unsafe { ld16_sub::<BASE_ZERO>(r.add(64), basev) };
    let v5 = unsafe { ld16_sub::<BASE_ZERO>(r.add(80), basev) };
    let v6 = unsafe { ld16_sub::<BASE_ZERO>(r.add(96), basev) };
    let v7 = unsafe { ld16_sub::<BASE_ZERO>(r.add(112), basev) };
    let c0 = vsliq_n_u8::<5>(v0, v1);
    let mut c1 = vshrq_n_u8::<3>(v1);
    c1 = vsliq_n_u8::<2>(c1, v2);
    c1 = vsliq_n_u8::<7>(c1, v3);
    let c2 = vsliq_n_u8::<4>(vshrq_n_u8::<1>(v3), v4);
    let mut c3 = vshrq_n_u8::<4>(v4);
    c3 = vsliq_n_u8::<1>(c3, v5);
    c3 = vsliq_n_u8::<6>(c3, v6);
    let c4 = vsliq_n_u8::<3>(vshrq_n_u8::<2>(v6), v7);
    unsafe {
        vst1q_u8(blk, c0);
        vst1q_u8(blk.add(16), c1);
        vst1q_u8(blk.add(32), c2);
        vst1q_u8(blk.add(48), c3);
        vst1q_u8(blk.add(64), c4);
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vert_pack_subblock_d6<const BASE_ZERO: bool>(
    blk: *mut u8,
    r: *const u8,
    basev: uint8x16_t,
) {
    let v0 = unsafe { ld16_sub::<BASE_ZERO>(r, basev) };
    let v1 = unsafe { ld16_sub::<BASE_ZERO>(r.add(16), basev) };
    let v2 = unsafe { ld16_sub::<BASE_ZERO>(r.add(32), basev) };
    let v3 = unsafe { ld16_sub::<BASE_ZERO>(r.add(48), basev) };
    let v4 = unsafe { ld16_sub::<BASE_ZERO>(r.add(64), basev) };
    let v5 = unsafe { ld16_sub::<BASE_ZERO>(r.add(80), basev) };
    let v6 = unsafe { ld16_sub::<BASE_ZERO>(r.add(96), basev) };
    let v7 = unsafe { ld16_sub::<BASE_ZERO>(r.add(112), basev) };
    let c0 = vsliq_n_u8::<6>(v0, v1);
    let c1 = vsliq_n_u8::<4>(vshrq_n_u8::<2>(v1), v2);
    let c2 = vsliq_n_u8::<2>(vshrq_n_u8::<4>(v2), v3);
    let c3 = vsliq_n_u8::<6>(v4, v5);
    let c4 = vsliq_n_u8::<4>(vshrq_n_u8::<2>(v5), v6);
    let c5 = vsliq_n_u8::<2>(vshrq_n_u8::<4>(v6), v7);
    unsafe {
        vst1q_u8(blk, c0);
        vst1q_u8(blk.add(16), c1);
        vst1q_u8(blk.add(32), c2);
        vst1q_u8(blk.add(48), c3);
        vst1q_u8(blk.add(64), c4);
        vst1q_u8(blk.add(80), c5);
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vert_pack_subblock_d7<const BASE_ZERO: bool>(
    blk: *mut u8,
    r: *const u8,
    basev: uint8x16_t,
) {
    let v0 = unsafe { ld16_sub::<BASE_ZERO>(r, basev) };
    let v1 = unsafe { ld16_sub::<BASE_ZERO>(r.add(16), basev) };
    let v2 = unsafe { ld16_sub::<BASE_ZERO>(r.add(32), basev) };
    let v3 = unsafe { ld16_sub::<BASE_ZERO>(r.add(48), basev) };
    let v4 = unsafe { ld16_sub::<BASE_ZERO>(r.add(64), basev) };
    let v5 = unsafe { ld16_sub::<BASE_ZERO>(r.add(80), basev) };
    let v6 = unsafe { ld16_sub::<BASE_ZERO>(r.add(96), basev) };
    let v7 = unsafe { ld16_sub::<BASE_ZERO>(r.add(112), basev) };
    let c0 = vsliq_n_u8::<7>(v0, v1);
    let c1 = vsliq_n_u8::<6>(vshrq_n_u8::<1>(v1), v2);
    let c2 = vsliq_n_u8::<5>(vshrq_n_u8::<2>(v2), v3);
    let c3 = vsliq_n_u8::<4>(vshrq_n_u8::<3>(v3), v4);
    let c4 = vsliq_n_u8::<3>(vshrq_n_u8::<4>(v4), v5);
    let c5 = vsliq_n_u8::<2>(vshrq_n_u8::<5>(v5), v6);
    let c6 = vsliq_n_u8::<1>(vshrq_n_u8::<6>(v6), v7);
    unsafe {
        vst1q_u8(blk, c0);
        vst1q_u8(blk.add(16), c1);
        vst1q_u8(blk.add(32), c2);
        vst1q_u8(blk.add(48), c3);
        vst1q_u8(blk.add(64), c4);
        vst1q_u8(blk.add(80), c5);
        vst1q_u8(blk.add(96), c6);
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vert_pack_neon_impl<const BASE_ZERO: bool>(
    d: u8,
    ranks: &[u8],
    base_rank: u8,
    out: *mut u8,
) {
    let basev = vdupq_n_u8(base_rank);
    let rp = ranks.as_ptr();
    let blocks = ranks.len() >> 7;
    match d {
        2 => {
            for b in 0..blocks {
                unsafe {
                    vert_pack_subblock_d2::<BASE_ZERO>(out.add(b * 32), rp.add(b << 7), basev);
                }
            }
        }
        3 => {
            for b in 0..blocks {
                unsafe {
                    vert_pack_subblock_d3::<BASE_ZERO>(out.add(b * 48), rp.add(b << 7), basev);
                }
            }
        }
        4 => {
            for b in 0..blocks {
                unsafe {
                    vert_pack_subblock_d4::<BASE_ZERO>(out.add(b * 64), rp.add(b << 7), basev);
                }
            }
        }
        5 => {
            for b in 0..blocks {
                unsafe {
                    vert_pack_subblock_d5::<BASE_ZERO>(out.add(b * 80), rp.add(b << 7), basev);
                }
            }
        }
        6 => {
            for b in 0..blocks {
                unsafe {
                    vert_pack_subblock_d6::<BASE_ZERO>(out.add(b * 96), rp.add(b << 7), basev);
                }
            }
        }
        _ => {
            for b in 0..blocks {
                unsafe {
                    vert_pack_subblock_d7::<BASE_ZERO>(out.add(b * 112), rp.add(b << 7), basev);
                }
            }
        }
    }
}

/// Packs `ranks.len()` (`128`-multiple) codes into 16-lane vertical flat blocks without reading or
/// pre-zeroing `out`.
///
/// # Safety
/// The CPU must support NEON, `ranks.len()` must be a multiple of `128`, every `ranks[i] - base_rank`
/// must be `< (1 << d)`, and `out` must be valid for writes of `(ranks.len() * d) >> 3` bytes.
#[target_feature(enable = "neon")]
pub(super) unsafe fn vert_pack_neon(d: u8, ranks: &[u8], base_rank: u8, out: *mut u8) {
    if base_rank == 0 {
        unsafe { vert_pack_neon_impl::<true>(d, ranks, 0, out) };
    } else {
        unsafe { vert_pack_neon_impl::<false>(d, ranks, base_rank, out) };
    }
}

type Quad16 = (uint8x16_t, uint8x16_t, uint8x16_t, uint8x16_t);

#[target_feature(enable = "neon")]
#[inline]
unsafe fn ld64_sub<const BASE_ZERO: bool>(ptr: *const u8, basev: uint8x16_t) -> Quad16 {
    let (q0, q1, q2, q3) = unsafe {
        (
            vld1q_u8(ptr),
            vld1q_u8(ptr.add(16)),
            vld1q_u8(ptr.add(32)),
            vld1q_u8(ptr.add(48)),
        )
    };
    if BASE_ZERO {
        (q0, q1, q2, q3)
    } else {
        (
            vsubq_u8(q0, basev),
            vsubq_u8(q1, basev),
            vsubq_u8(q2, basev),
            vsubq_u8(q3, basev),
        )
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn st64_quad(p: *mut u8, q: Quad16) {
    unsafe {
        vst1q_u8(p, q.0);
        vst1q_u8(p.add(16), q.1);
        vst1q_u8(p.add(32), q.2);
        vst1q_u8(p.add(48), q.3);
    }
}

#[target_feature(enable = "neon")]
#[inline]
fn sli4<const N: i32>(acc: Quad16, v: Quad16) -> Quad16 {
    (
        vsliq_n_u8::<N>(acc.0, v.0),
        vsliq_n_u8::<N>(acc.1, v.1),
        vsliq_n_u8::<N>(acc.2, v.2),
        vsliq_n_u8::<N>(acc.3, v.3),
    )
}

#[target_feature(enable = "neon")]
#[inline]
fn shr4<const N: i32>(v: Quad16) -> Quad16 {
    (
        vshrq_n_u8::<N>(v.0),
        vshrq_n_u8::<N>(v.1),
        vshrq_n_u8::<N>(v.2),
        vshrq_n_u8::<N>(v.3),
    )
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vert512_pack_neon_impl<const BASE_ZERO: bool>(
    d: u8,
    ranks: &[u8],
    base_rank: u8,
    out: *mut u8,
) {
    let basev = vdupq_n_u8(base_rank);
    let rp = ranks.as_ptr();
    let blocks = ranks.len() >> 9;
    match d {
        2 => {
            for b in 0..blocks {
                unsafe {
                    let r = rp.add(b << 9);
                    let o = out.add(b * 128);
                    let v0 = ld64_sub::<BASE_ZERO>(r, basev);
                    let v1 = ld64_sub::<BASE_ZERO>(r.add(64), basev);
                    let mut c0 = sli4::<2>(v0, v1);
                    let v2 = ld64_sub::<BASE_ZERO>(r.add(128), basev);
                    c0 = sli4::<4>(c0, v2);
                    let v3 = ld64_sub::<BASE_ZERO>(r.add(192), basev);
                    st64_quad(o, sli4::<6>(c0, v3));

                    let v4 = ld64_sub::<BASE_ZERO>(r.add(256), basev);
                    let v5 = ld64_sub::<BASE_ZERO>(r.add(320), basev);
                    let mut c1 = sli4::<2>(v4, v5);
                    let v6 = ld64_sub::<BASE_ZERO>(r.add(384), basev);
                    c1 = sli4::<4>(c1, v6);
                    let v7 = ld64_sub::<BASE_ZERO>(r.add(448), basev);
                    st64_quad(o.add(64), sli4::<6>(c1, v7));
                }
            }
        }
        3 => {
            for b in 0..blocks {
                unsafe {
                    let r = rp.add(b << 9);
                    let o = out.add(b * 192);
                    let v0 = ld64_sub::<BASE_ZERO>(r, basev);
                    let v1 = ld64_sub::<BASE_ZERO>(r.add(64), basev);
                    let c0 = sli4::<3>(v0, v1);
                    let v2 = ld64_sub::<BASE_ZERO>(r.add(128), basev);
                    st64_quad(o, sli4::<6>(c0, v2));

                    let mut c1 = shr4::<2>(v2);
                    let v3 = ld64_sub::<BASE_ZERO>(r.add(192), basev);
                    c1 = sli4::<1>(c1, v3);
                    let v4 = ld64_sub::<BASE_ZERO>(r.add(256), basev);
                    c1 = sli4::<4>(c1, v4);
                    let v5 = ld64_sub::<BASE_ZERO>(r.add(320), basev);
                    st64_quad(o.add(64), sli4::<7>(c1, v5));

                    let mut c2 = shr4::<1>(v5);
                    let v6 = ld64_sub::<BASE_ZERO>(r.add(384), basev);
                    c2 = sli4::<2>(c2, v6);
                    let v7 = ld64_sub::<BASE_ZERO>(r.add(448), basev);
                    st64_quad(o.add(128), sli4::<5>(c2, v7));
                }
            }
        }
        4 => {
            for b in 0..blocks {
                unsafe {
                    let r = rp.add(b << 9);
                    let o = out.add(b * 256);
                    let v0 = ld64_sub::<BASE_ZERO>(r, basev);
                    let v1 = ld64_sub::<BASE_ZERO>(r.add(64), basev);
                    st64_quad(o, sli4::<4>(v0, v1));
                    let v2 = ld64_sub::<BASE_ZERO>(r.add(128), basev);
                    let v3 = ld64_sub::<BASE_ZERO>(r.add(192), basev);
                    st64_quad(o.add(64), sli4::<4>(v2, v3));
                    let v4 = ld64_sub::<BASE_ZERO>(r.add(256), basev);
                    let v5 = ld64_sub::<BASE_ZERO>(r.add(320), basev);
                    st64_quad(o.add(128), sli4::<4>(v4, v5));
                    let v6 = ld64_sub::<BASE_ZERO>(r.add(384), basev);
                    let v7 = ld64_sub::<BASE_ZERO>(r.add(448), basev);
                    st64_quad(o.add(192), sli4::<4>(v6, v7));
                }
            }
        }
        5 => {
            for b in 0..blocks {
                unsafe {
                    let r = rp.add(b << 9);
                    let o = out.add(b * 320);
                    let v0 = ld64_sub::<BASE_ZERO>(r, basev);
                    let v1 = ld64_sub::<BASE_ZERO>(r.add(64), basev);
                    st64_quad(o, sli4::<5>(v0, v1));

                    let mut c1 = shr4::<3>(v1);
                    let v2 = ld64_sub::<BASE_ZERO>(r.add(128), basev);
                    c1 = sli4::<2>(c1, v2);
                    let v3 = ld64_sub::<BASE_ZERO>(r.add(192), basev);
                    st64_quad(o.add(64), sli4::<7>(c1, v3));

                    let v4 = ld64_sub::<BASE_ZERO>(r.add(256), basev);
                    st64_quad(o.add(128), sli4::<4>(shr4::<1>(v3), v4));

                    let mut c3 = shr4::<4>(v4);
                    let v5 = ld64_sub::<BASE_ZERO>(r.add(320), basev);
                    c3 = sli4::<1>(c3, v5);
                    let v6 = ld64_sub::<BASE_ZERO>(r.add(384), basev);
                    st64_quad(o.add(192), sli4::<6>(c3, v6));

                    let v7 = ld64_sub::<BASE_ZERO>(r.add(448), basev);
                    st64_quad(o.add(256), sli4::<3>(shr4::<2>(v6), v7));
                }
            }
        }
        6 => {
            for b in 0..blocks {
                unsafe {
                    let r = rp.add(b << 9);
                    let o = out.add(b * 384);
                    let v0 = ld64_sub::<BASE_ZERO>(r, basev);
                    let v1 = ld64_sub::<BASE_ZERO>(r.add(64), basev);
                    st64_quad(o, sli4::<6>(v0, v1));
                    let v2 = ld64_sub::<BASE_ZERO>(r.add(128), basev);
                    st64_quad(o.add(64), sli4::<4>(shr4::<2>(v1), v2));
                    let v3 = ld64_sub::<BASE_ZERO>(r.add(192), basev);
                    st64_quad(o.add(128), sli4::<2>(shr4::<4>(v2), v3));

                    let v4 = ld64_sub::<BASE_ZERO>(r.add(256), basev);
                    let v5 = ld64_sub::<BASE_ZERO>(r.add(320), basev);
                    st64_quad(o.add(192), sli4::<6>(v4, v5));
                    let v6 = ld64_sub::<BASE_ZERO>(r.add(384), basev);
                    st64_quad(o.add(256), sli4::<4>(shr4::<2>(v5), v6));
                    let v7 = ld64_sub::<BASE_ZERO>(r.add(448), basev);
                    st64_quad(o.add(320), sli4::<2>(shr4::<4>(v6), v7));
                }
            }
        }
        _ => {
            for b in 0..blocks {
                unsafe {
                    let r = rp.add(b << 9);
                    let o = out.add(b * 448);
                    let v0 = ld64_sub::<BASE_ZERO>(r, basev);
                    let v1 = ld64_sub::<BASE_ZERO>(r.add(64), basev);
                    st64_quad(o, sli4::<7>(v0, v1));
                    let v2 = ld64_sub::<BASE_ZERO>(r.add(128), basev);
                    st64_quad(o.add(64), sli4::<6>(shr4::<1>(v1), v2));
                    let v3 = ld64_sub::<BASE_ZERO>(r.add(192), basev);
                    st64_quad(o.add(128), sli4::<5>(shr4::<2>(v2), v3));
                    let v4 = ld64_sub::<BASE_ZERO>(r.add(256), basev);
                    st64_quad(o.add(192), sli4::<4>(shr4::<3>(v3), v4));
                    let v5 = ld64_sub::<BASE_ZERO>(r.add(320), basev);
                    st64_quad(o.add(256), sli4::<3>(shr4::<4>(v4), v5));
                    let v6 = ld64_sub::<BASE_ZERO>(r.add(384), basev);
                    st64_quad(o.add(320), sli4::<2>(shr4::<5>(v5), v6));
                    let v7 = ld64_sub::<BASE_ZERO>(r.add(448), basev);
                    st64_quad(o.add(384), sli4::<1>(shr4::<6>(v6), v7));
                }
            }
        }
    }
}

/// Packs `ranks.len()` (`512`-multiple) codes into 64-lane (4 interleaved 16-lane quarters)
/// vertical flat blocks using row-streaming 64-byte full-cache-line loads/stores and 4-wide
/// `vsliq_n_u8` ILP without reading or pre-zeroing `out`.
///
/// # Safety
/// The CPU must support NEON, `ranks.len()` must be a multiple of `512`, every `ranks[i] - base_rank`
/// must be `< (1 << d)`, and `out` must be valid for writes of `(ranks.len() * d) >> 3` bytes.
#[target_feature(enable = "neon")]
pub(super) unsafe fn vert512_pack_neon(d: u8, ranks: &[u8], base_rank: u8, out: *mut u8) {
    if base_rank == 0 {
        unsafe { vert512_pack_neon_impl::<true>(d, ranks, 0, out) };
    } else {
        unsafe { vert512_pack_neon_impl::<false>(d, ranks, base_rank, out) };
    }
}

#[repr(align(16))]
struct P16RevTabA([[u8; 16]; 256]);

#[repr(align(32))]
struct P16RevTabB0([[u8; 32]; 256]);

/// Low-byte (`0..8`) `p16rev` partition shuffle table (`neon.h:889-925`): left source lanes pack
/// forward from lane `0`, right source lanes pack reversed from lane `15`, and middle lanes stay
/// `0` so OR-ing with [`P16REV_TAB_B0`] tiles all 16 lanes without collision.
static P16REV_TAB_A: P16RevTabA = {
    let mut tab = [[0u8; 16]; 256];
    let mut m0 = 0usize;
    while m0 < 256 {
        let mut lp = 0usize;
        let mut rp = 15usize;
        let mut k = 0usize;
        while k < 8 {
            if ((m0 >> k) & 1) != 0 {
                tab[m0][rp] = k as u8;
                rp -= 1;
            } else {
                tab[m0][lp] = k as u8;
                lp += 1;
            }
            k += 1;
        }
        m0 += 1;
    }
    P16RevTabA(tab)
};

/// High-byte (`8..16`) `p16rev` partition shuffle table (`neon.h:894-934`), padded to 32 bytes per
/// row so a byte-offset load `&P16REV_TAB_B0.0[m1][pc0]` (`pc0 <= 8`) shifts the `pc0 = 0` layout
/// left by `pc0` lanes within a single 32-byte aligned row (`8 KiB` total).
static P16REV_TAB_B0: P16RevTabB0 = {
    let mut tab = [[0u8; 32]; 256];
    let mut m1 = 0usize;
    while m1 < 256 {
        let mut lp = 8usize;
        let mut rp = 15usize;
        let mut k = 0usize;
        while k < 8 {
            if ((m1 >> k) & 1) != 0 {
                tab[m1][rp] = (8 + k) as u8;
                rp -= 1;
            } else {
                tab[m1][lp] = (8 + k) as u8;
                lp += 1;
            }
            k += 1;
        }
        m1 += 1;
    }
    P16RevTabB0(tab)
};

#[target_feature(enable = "neon")]
#[inline]
unsafe fn masks64_half_ge_neon(
    ptr: *const u8,
    vpivot: uint8x16_t,
    vweights: uint8x16_t,
) -> uint8x16_t {
    let v0 = unsafe { vld1q_u8(ptr) };
    let v1 = unsafe { vld1q_u8(ptr.add(16)) };
    let v2 = unsafe { vld1q_u8(ptr.add(32)) };
    let v3 = unsafe { vld1q_u8(ptr.add(48)) };
    let w0 = vandq_u8(vcgeq_u8(v0, vpivot), vweights);
    let w1 = vandq_u8(vcgeq_u8(v1, vpivot), vweights);
    let w2 = vandq_u8(vcgeq_u8(v2, vpivot), vweights);
    let w3 = vandq_u8(vcgeq_u8(v3, vpivot), vweights);
    let t0 = vpaddq_u8(w0, w1);
    let t1 = vpaddq_u8(w2, w3);
    vpaddq_u8(t0, t1)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn load_masks64_half_ge_neon(
    ptr: *const u8,
    vpivot: uint8x16_t,
    vweights: uint8x16_t,
) -> (uint8x16_t, uint8x16_t, uint8x16_t, uint8x16_t, uint8x16_t) {
    let v0 = unsafe { vld1q_u8(ptr) };
    let v1 = unsafe { vld1q_u8(ptr.add(16)) };
    let v2 = unsafe { vld1q_u8(ptr.add(32)) };
    let v3 = unsafe { vld1q_u8(ptr.add(48)) };
    let w0 = vandq_u8(vcgeq_u8(v0, vpivot), vweights);
    let w1 = vandq_u8(vcgeq_u8(v1, vpivot), vweights);
    let w2 = vandq_u8(vcgeq_u8(v2, vpivot), vweights);
    let w3 = vandq_u8(vcgeq_u8(v3, vpivot), vweights);
    let u = vpaddq_u8(vpaddq_u8(w0, w1), vpaddq_u8(w2, w3));
    (v0, v1, v2, v3, u)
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

#[target_feature(enable = "neon")]
#[inline]
#[expect(clippy::too_many_arguments)]
unsafe fn part16_p16rev_neon<const EMIT_LEFT: bool, const EMIT_RIGHT: bool>(
    vg: uint8x16_t,
    m0: usize,
    m1: usize,
    pc0: usize,
    rev16: uint8x16_t,
    ldst: *mut u8,
    l_off: usize,
    rdst: *mut u8,
    r_off: usize,
) {
    let ri = unsafe {
        vorrq_u8(
            vld1q_u8(P16REV_TAB_A.0[m0].as_ptr()),
            vld1q_u8(P16REV_TAB_B0.0[m1].as_ptr().add(pc0)),
        )
    };
    let comb = vqtbl1q_u8(vg, ri);
    if EMIT_LEFT {
        unsafe { vst1q_u8(ldst.add(l_off), comb) };
    }
    if EMIT_RIGHT {
        unsafe { vst1q_u8(rdst.add(r_off), vqtbl1q_u8(comb, rev16)) };
    }
}

/// Scatters one 64-rank group-set (`4 × 16` lanes) via `p16rev` (`neon.h:1046-1070`), advancing
/// cursors once per 64 ranks using precomputed `0x0101..` byte-popcount prefix sum `pfx`.
#[target_feature(enable = "neon")]
#[inline]
#[expect(clippy::too_many_arguments)]
unsafe fn part64_p16rev_neon<const EMIT_LEFT: bool, const EMIT_RIGHT: bool>(
    v0: uint8x16_t,
    v1: uint8x16_t,
    v2: uint8x16_t,
    v3: uint8x16_t,
    mask_word: u64,
    pcw: u64,
    pfx: u64,
    rev16: uint8x16_t,
    ldst: *mut u8,
    rdst: *mut u8,
) -> usize {
    let cr1 = ((pfx >> 8) & 0xFF) as usize;
    let cr2 = ((pfx >> 24) & 0xFF) as usize;
    let cr3 = ((pfx >> 40) & 0xFF) as usize;
    unsafe {
        part16_p16rev_neon::<EMIT_LEFT, EMIT_RIGHT>(
            v0,
            (mask_word & 0xFF) as usize,
            ((mask_word >> 8) & 0xFF) as usize,
            (pcw & 0xFF) as usize,
            rev16,
            ldst,
            0,
            rdst,
            0,
        );
        part16_p16rev_neon::<EMIT_LEFT, EMIT_RIGHT>(
            v1,
            ((mask_word >> 16) & 0xFF) as usize,
            ((mask_word >> 24) & 0xFF) as usize,
            ((pcw >> 16) & 0xFF) as usize,
            rev16,
            ldst,
            16 - cr1,
            rdst,
            cr1,
        );
        part16_p16rev_neon::<EMIT_LEFT, EMIT_RIGHT>(
            v2,
            ((mask_word >> 32) & 0xFF) as usize,
            ((mask_word >> 40) & 0xFF) as usize,
            ((pcw >> 32) & 0xFF) as usize,
            rev16,
            ldst,
            32 - cr2,
            rdst,
            cr2,
        );
        part16_p16rev_neon::<EMIT_LEFT, EMIT_RIGHT>(
            v3,
            ((mask_word >> 48) & 0xFF) as usize,
            ((mask_word >> 56) & 0xFF) as usize,
            ((pcw >> 48) & 0xFF) as usize,
            rev16,
            ldst,
            48 - cr3,
            rdst,
            cr3,
        );
    }
    (pfx >> 56) as usize
}

/// 1-iter software-pipelined 128-wide NEON `p16rev` encoder partition (`neon.h:1004-1120`),
/// specialized by `<EMIT_LEFT, EMIT_RIGHT>`. Supports in-place left compaction (`l_dst == r_ptr`).
#[target_feature(enable = "neon")]
pub(super) unsafe fn partition_ranks_neon<const EMIT_LEFT: bool, const EMIT_RIGHT: bool>(
    r_ptr: *const u8,
    len: usize,
    pivot_rank: u8,
    bm_out: &mut [u8],
    l_dst: *mut u8,
    r_dst: *mut u8,
) -> usize {
    static REV16_TAB: [u8; 16] = [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0];
    let vpivot = vdupq_n_u8(pivot_rank);
    let vweights = unsafe { vld1q_u8(BIT_WEIGHTS_16.as_ptr()) };
    let bm_ptr = bm_out.as_mut_ptr();

    let mut lc = 0usize;
    let mut rc = 0usize;
    let mut idx = 0usize;

    if !EMIT_LEFT && !EMIT_RIGHT {
        while idx + 128 <= len {
            let chunk_end = (idx + 128 * 2048).min(len & !127);
            let mut acc = vdupq_n_u16(0);
            while idx < chunk_end {
                let u0 = unsafe { masks64_half_ge_neon(r_ptr.add(idx), vpivot, vweights) };
                let u1 = unsafe { masks64_half_ge_neon(r_ptr.add(idx + 64), vpivot, vweights) };
                let m128 = vpaddq_u8(u0, u1);
                unsafe { vst1q_u8(bm_ptr.add(idx >> 3), m128) };
                acc = vpadalq_u8(acc, vcntq_u8(m128));
                idx += 128;
            }
            rc += vaddlvq_u16(acc) as usize;
        }
        if idx + 64 <= len {
            let u0 = unsafe { masks64_half_ge_neon(r_ptr.add(idx), vpivot, vweights) };
            let mv = vget_low_u8(vpaddq_u8(u0, u0));
            unsafe { vst1_u8(bm_ptr.add(idx >> 3), mv) };
            rc += usize::from(vaddv_u8(vcnt_u8(mv)));
            idx += 64;
        }
        while idx + 16 <= len {
            let vec = unsafe { vld1q_u8(r_ptr.add(idx)) };
            let weighted = vandq_u8(vcgeq_u8(vec, vpivot), vweights);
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
                vcge_u8(v8, vget_low_u8(vpivot)),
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
                if unsafe { *r_ptr.add(idx) } >= pivot_rank {
                    byte |= 1u8 << (idx - base);
                    rc += 1;
                }
                idx += 1;
            }
            bm_out[base >> 3] = byte;
        }
        return rc;
    }

    let rev16 = unsafe { vld1q_u8(REV16_TAB.as_ptr()) };

    if idx + 128 <= len {
        let (mut a0, mut a1, mut a2, mut a3, ua) =
            unsafe { load_masks64_half_ge_neon(r_ptr, vpivot, vweights) };
        let (mut b0, mut b1, mut b2, mut b3, ub) =
            unsafe { load_masks64_half_ge_neon(r_ptr.add(64), vpivot, vweights) };
        let mut m16 = vpaddq_u8(ua, ub);
        let mut w_a = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(m16));
        let mut w_b = vgetq_lane_u64::<1>(vreinterpretq_u64_u8(m16));
        let cnt16 = vreinterpretq_u64_u8(vcntq_u8(m16));
        let mut pc_a = vgetq_lane_u64::<0>(cnt16);
        let mut pc_b = vgetq_lane_u64::<1>(cnt16);
        let mut pfx_a = pc_a.wrapping_mul(0x0101_0101_0101_0101);
        let mut pfx_b = pc_b.wrapping_mul(0x0101_0101_0101_0101);

        while idx + 256 <= len {
            let (na0, na1, na2, na3, nua) =
                unsafe { load_masks64_half_ge_neon(r_ptr.add(idx + 128), vpivot, vweights) };
            let (nb0, nb1, nb2, nb3, nub) =
                unsafe { load_masks64_half_ge_neon(r_ptr.add(idx + 192), vpivot, vweights) };
            let nm16 = vpaddq_u8(nua, nub);
            let nw_a = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(nm16));
            let nw_b = vgetq_lane_u64::<1>(vreinterpretq_u64_u8(nm16));
            let ncnt16 = vreinterpretq_u64_u8(vcntq_u8(nm16));
            let npc_a = vgetq_lane_u64::<0>(ncnt16);
            let npc_b = vgetq_lane_u64::<1>(ncnt16);
            let npfx_a = npc_a.wrapping_mul(0x0101_0101_0101_0101);
            let npfx_b = npc_b.wrapping_mul(0x0101_0101_0101_0101);

            unsafe {
                vst1q_u8(bm_ptr.add(idx >> 3), m16);
                let tra = part64_p16rev_neon::<EMIT_LEFT, EMIT_RIGHT>(
                    a0,
                    a1,
                    a2,
                    a3,
                    w_a,
                    pc_a,
                    pfx_a,
                    rev16,
                    if EMIT_LEFT { l_dst.add(lc) } else { l_dst },
                    if EMIT_RIGHT { r_dst.add(rc) } else { r_dst },
                );
                rc += tra;
                lc += 64 - tra;
                let trb = part64_p16rev_neon::<EMIT_LEFT, EMIT_RIGHT>(
                    b0,
                    b1,
                    b2,
                    b3,
                    w_b,
                    pc_b,
                    pfx_b,
                    rev16,
                    if EMIT_LEFT { l_dst.add(lc) } else { l_dst },
                    if EMIT_RIGHT { r_dst.add(rc) } else { r_dst },
                );
                rc += trb;
                lc += 64 - trb;
            }
            a0 = na0;
            a1 = na1;
            a2 = na2;
            a3 = na3;
            b0 = nb0;
            b1 = nb1;
            b2 = nb2;
            b3 = nb3;
            m16 = nm16;
            w_a = nw_a;
            w_b = nw_b;
            pc_a = npc_a;
            pc_b = npc_b;
            pfx_a = npfx_a;
            pfx_b = npfx_b;
            idx += 128;
        }

        unsafe {
            vst1q_u8(bm_ptr.add(idx >> 3), m16);
            let tra = part64_p16rev_neon::<EMIT_LEFT, EMIT_RIGHT>(
                a0,
                a1,
                a2,
                a3,
                w_a,
                pc_a,
                pfx_a,
                rev16,
                if EMIT_LEFT { l_dst.add(lc) } else { l_dst },
                if EMIT_RIGHT { r_dst.add(rc) } else { r_dst },
            );
            rc += tra;
            lc += 64 - tra;
            let trb = part64_p16rev_neon::<EMIT_LEFT, EMIT_RIGHT>(
                b0,
                b1,
                b2,
                b3,
                w_b,
                pc_b,
                pfx_b,
                rev16,
                if EMIT_LEFT { l_dst.add(lc) } else { l_dst },
                if EMIT_RIGHT { r_dst.add(rc) } else { r_dst },
            );
            rc += trb;
            lc += 64 - trb;
        }
        idx += 128;
    }

    if idx + 64 <= len {
        let (c0, c1, c2, c3, u0) =
            unsafe { load_masks64_half_ge_neon(r_ptr.add(idx), vpivot, vweights) };
        let mv = vget_low_u8(vpaddq_u8(u0, u0));
        let w = vget_lane_u64::<0>(vreinterpret_u64_u8(mv));
        let pcw = vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(mv)));
        let pfx = pcw.wrapping_mul(0x0101_0101_0101_0101);
        unsafe {
            vst1_u8(bm_ptr.add(idx >> 3), mv);
            let tr = part64_p16rev_neon::<EMIT_LEFT, EMIT_RIGHT>(
                c0,
                c1,
                c2,
                c3,
                w,
                pcw,
                pfx,
                rev16,
                if EMIT_LEFT { l_dst.add(lc) } else { l_dst },
                if EMIT_RIGHT { r_dst.add(rc) } else { r_dst },
            );
            rc += tr;
            lc += 64 - tr;
        }
        idx += 64;
    }

    while idx + 16 <= len {
        let vec = unsafe { vld1q_u8(r_ptr.add(idx)) };
        let weighted = vandq_u8(vcgeq_u8(vec, vpivot), vweights);
        let p1 = vpaddq_u8(weighted, weighted);
        let p2 = vpaddq_u8(p1, p1);
        let p3 = vpaddq_u8(p2, p2);
        let m16 = vgetq_lane_u16::<0>(vreinterpretq_u16_u8(p3));
        let m0 = usize::from(m16 & 0xFF);
        let m1 = usize::from(m16 >> 8);
        unsafe {
            bm_ptr
                .add(idx >> 3)
                .cast::<u16>()
                .write_unaligned(m16.to_le());
        }
        let pc0 = usize::from(POPCNT8[m0]);
        let pc1 = usize::from(POPCNT8[m1]);
        unsafe {
            part16_p16rev_neon::<EMIT_LEFT, EMIT_RIGHT>(
                vec,
                m0,
                m1,
                pc0,
                rev16,
                if EMIT_LEFT { l_dst.add(lc) } else { l_dst },
                0,
                if EMIT_RIGHT { r_dst.add(rc) } else { r_dst },
                0,
            );
        }
        let pop = pc0 + pc1;
        lc += 16 - pop;
        rc += pop;
        idx += 16;
    }

    if idx + 8 <= len {
        let v8 = unsafe { vld1_u8(r_ptr.add(idx)) };
        let m0 = usize::from(vaddv_u8(vand_u8(
            vcge_u8(v8, vget_low_u8(vpivot)),
            vget_low_u8(vweights),
        )));
        bm_out[idx >> 3] = m0 as u8;
        let comb = vqtbl1q_u8(vcombine_u8(v8, vdup_n_u8(0)), unsafe {
            vld1q_u8(P16REV_TAB_A.0[m0].as_ptr())
        });
        if EMIT_LEFT {
            unsafe { vst1_u8(l_dst.add(lc), vget_low_u8(comb)) };
        }
        if EMIT_RIGHT {
            unsafe { vst1_u8(r_dst.add(rc), vget_low_u8(vqtbl1q_u8(comb, rev16))) };
        }
        let pop0 = usize::from(POPCNT8[m0]);
        lc += 8 - pop0;
        rc += pop0;
        idx += 8;
    }

    if idx < len {
        let mut byte = 0u8;
        let base = idx;
        while idx < len {
            let rank = unsafe { *r_ptr.add(idx) };
            if rank >= pivot_rank {
                byte |= 1u8 << (idx - base);
                if EMIT_RIGHT {
                    unsafe { *r_dst.add(rc) = rank };
                }
                rc += 1;
            } else {
                if EMIT_LEFT {
                    unsafe { *l_dst.add(lc) = rank };
                }
                lc += 1;
            }
            idx += 1;
        }
        bm_out[base >> 3] = byte;
    }
    rc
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
    // Unsigned wrap property: for any `v in 0..=255`, exactly one of `{v, v - 64, v ^ 128, v - 192}`
    // (mod 256) lies in `0..64`, and the other three lie in `64..=255` where `vqtbl4q_u8` zeroes
    // the lane, letting all four 64-byte table lookups issue in parallel without serial `vqtbx4q`
    // read-modify-write chains.
    let r0 = vqtbl4q_u8(t0, v);
    let r1 = vqtbl4q_u8(t1, vsubq_u8(v, s64));
    let r2 = vqtbl4q_u8(t2, veorq_u8(v, s128));
    let r3 = vqtbl4q_u8(t3, vsubq_u8(v, s192));
    vorrq_u8(vorrq_u8(r0, r1), vorrq_u8(r2, r3))
}

/// Maps `src` through `lut` into `dp` at 64 bytes/iter when every byte in `src` is guaranteed
/// `<= max_sym` (`max_sym < 192`: 1-table `vqtbl4q_u8` for `< 64`, 2 parallel `vqtbl4q_u8` +
/// `vorrq_u8` for `< 128`, 3 parallel `vqtbl4q_u8` + `vorrq_u8` for `< 192`, with zero `0xFF`
/// sentinel checks).
///
/// # Safety
/// The CPU must support NEON, `max_sym < 192`, and `dp` must be valid for `src.len()` byte writes.
#[target_feature(enable = "neon")]
pub(super) unsafe fn map_bytes_lut_bounded_neon(
    src: &[u8],
    lut: &[u8; 256],
    max_sym: u8,
    dp: *mut u8,
) {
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
    let mut idx = 0usize;

    if max_sym < 64 {
        while idx + 64 <= len {
            // SAFETY: `idx + 64 <= len`.
            unsafe {
                let v0 = vld1q_u8(sp.add(idx));
                let v1 = vld1q_u8(sp.add(idx + 16));
                let v2 = vld1q_u8(sp.add(idx + 32));
                let v3 = vld1q_u8(sp.add(idx + 48));
                vst1q_u8(dp.add(idx), vqtbl4q_u8(t0, v0));
                vst1q_u8(dp.add(idx + 16), vqtbl4q_u8(t0, v1));
                vst1q_u8(dp.add(idx + 32), vqtbl4q_u8(t0, v2));
                vst1q_u8(dp.add(idx + 48), vqtbl4q_u8(t0, v3));
            }
            idx += 64;
        }
        while idx + 16 <= len {
            // SAFETY: `idx + 16 <= len`.
            unsafe {
                vst1q_u8(dp.add(idx), vqtbl4q_u8(t0, vld1q_u8(sp.add(idx))));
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
        while idx + 64 <= len {
            // SAFETY: `idx + 64 <= len`.
            unsafe {
                let v0 = vld1q_u8(sp.add(idx));
                let v1 = vld1q_u8(sp.add(idx + 16));
                let v2 = vld1q_u8(sp.add(idx + 32));
                let v3 = vld1q_u8(sp.add(idx + 48));
                let m0 = vorrq_u8(vqtbl4q_u8(t0, v0), vqtbl4q_u8(t1, vsubq_u8(v0, s64)));
                let m1 = vorrq_u8(vqtbl4q_u8(t0, v1), vqtbl4q_u8(t1, vsubq_u8(v1, s64)));
                let m2 = vorrq_u8(vqtbl4q_u8(t0, v2), vqtbl4q_u8(t1, vsubq_u8(v2, s64)));
                let m3 = vorrq_u8(vqtbl4q_u8(t0, v3), vqtbl4q_u8(t1, vsubq_u8(v3, s64)));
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
                let v0 = vld1q_u8(sp.add(idx));
                let m0 = vorrq_u8(vqtbl4q_u8(t0, v0), vqtbl4q_u8(t1, vsubq_u8(v0, s64)));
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
        let map3 = |v: uint8x16_t| {
            vorrq_u8(
                vorrq_u8(vqtbl4q_u8(t0, v), vqtbl4q_u8(t1, vsubq_u8(v, s64))),
                vqtbl4q_u8(t2, veorq_u8(v, s128)),
            )
        };
        while idx + 64 <= len {
            // SAFETY: `idx + 64 <= len`.
            unsafe {
                let v0 = vld1q_u8(sp.add(idx));
                let v1 = vld1q_u8(sp.add(idx + 16));
                let v2 = vld1q_u8(sp.add(idx + 32));
                let v3 = vld1q_u8(sp.add(idx + 48));
                vst1q_u8(dp.add(idx), map3(v0));
                vst1q_u8(dp.add(idx + 16), map3(v1));
                vst1q_u8(dp.add(idx + 32), map3(v2));
                vst1q_u8(dp.add(idx + 48), map3(v3));
            }
            idx += 64;
        }
        while idx + 16 <= len {
            // SAFETY: `idx + 16 <= len`.
            unsafe {
                vst1q_u8(dp.add(idx), map3(vld1q_u8(sp.add(idx))));
            }
            idx += 16;
        }
    }

    while idx < len {
        unsafe { *dp.add(idx) = lut[usize::from(src[idx])] };
        idx += 1;
    }
}

/// Maps `src` through `lut` into `dp` at 64 bytes/iter when `max_sym < 192` (`1`-table `vqtbx4q_u8`
/// for `< 64`, `2` parallel `vqtbl4q_u8` + `vcgeq_u8` for `< 128`, `3` parallel `vqtbl4q_u8` +
/// `vcgeq_u8` for `< 192`), returning `true` iff any mapped byte equals `0xFF` (covering both
/// absent symbols `<= max_sym` and any out-of-range byte `> max_sym`).
///
/// # Safety
/// The CPU must support NEON, `max_sym < 192`, every entry in `lut[usize::from(max_sym) + 1..]`
/// must be `0xFF`, and `dp` must be valid for `src.len()` byte writes.
#[target_feature(enable = "neon")]
pub(super) unsafe fn map_bytes_lut_bounded_checked_neon(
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
        while idx + 64 <= len {
            // SAFETY: `idx + 64 <= len`.
            unsafe {
                let v0 = vld1q_u8(sp.add(idx));
                let v1 = vld1q_u8(sp.add(idx + 16));
                let v2 = vld1q_u8(sp.add(idx + 32));
                let v3 = vld1q_u8(sp.add(idx + 48));
                let m0 = vqtbx4q_u8(vff, t0, v0);
                let m1 = vqtbx4q_u8(vff, t0, v1);
                let m2 = vqtbx4q_u8(vff, t0, v2);
                let m3 = vqtbx4q_u8(vff, t0, v3);
                err = vmaxq_u8(err, vmaxq_u8(vmaxq_u8(m0, m1), vmaxq_u8(m2, m3)));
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
                let m0 = vqtbx4q_u8(vff, t0, vld1q_u8(sp.add(idx)));
                err = vmaxq_u8(err, m0);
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
            vorrq_u8(
                vorrq_u8(vqtbl4q_u8(t0, v), vqtbl4q_u8(t1, vsubq_u8(v, s64))),
                vcgeq_u8(v, s128),
            )
        };
        while idx + 64 <= len {
            // SAFETY: `idx + 64 <= len`.
            unsafe {
                let m0 = map2(vld1q_u8(sp.add(idx)));
                let m1 = map2(vld1q_u8(sp.add(idx + 16)));
                let m2 = map2(vld1q_u8(sp.add(idx + 32)));
                let m3 = map2(vld1q_u8(sp.add(idx + 48)));
                err = vmaxq_u8(err, vmaxq_u8(vmaxq_u8(m0, m1), vmaxq_u8(m2, m3)));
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
                err = vmaxq_u8(err, m0);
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
            vorrq_u8(
                vorrq_u8(vqtbl4q_u8(t0, v), vqtbl4q_u8(t1, vsubq_u8(v, s64))),
                vorrq_u8(vqtbl4q_u8(t2, veorq_u8(v, s128)), vcgeq_u8(v, s192)),
            )
        };
        while idx + 64 <= len {
            // SAFETY: `idx + 64 <= len`.
            unsafe {
                let m0 = map3(vld1q_u8(sp.add(idx)));
                let m1 = map3(vld1q_u8(sp.add(idx + 16)));
                let m2 = map3(vld1q_u8(sp.add(idx + 32)));
                let m3 = map3(vld1q_u8(sp.add(idx + 48)));
                err = vmaxq_u8(err, vmaxq_u8(vmaxq_u8(m0, m1), vmaxq_u8(m2, m3)));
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
                err = vmaxq_u8(err, m0);
                vst1q_u8(dp.add(idx), m0);
            }
            idx += 16;
        }
    }

    let mut hit = vmaxvq_u8(err) == 0xFF;
    while idx < len {
        let v = lut[usize::from(src[idx])];
        hit |= v == 0xFF;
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

/// Scans `bytes` against the 256-bit unseen-symbol bitmap `unseen_bm` (`unseen_bm[b >> 3]` bit
/// `b & 7` is `1` iff `b` was unseen), adding exact occurrence counts of unseen bytes into
/// `counts` and aborting early once total unseen occurrences exceed `max_unseen`.
#[target_feature(enable = "neon")]
pub(super) unsafe fn patch_unseen_counts_neon(
    bytes: &[u8],
    unseen_bm: &[u8; 32],
    counts: &mut [u64; 256],
    max_unseen: usize,
) -> usize {
    static BIT_LUT16: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    // SAFETY: `unseen_bm` has 32 bytes and `BIT_LUT16` has 16 bytes.
    let (bm_tab, bit_lut) = unsafe {
        (
            uint8x16x2_t(
                vld1q_u8(unseen_bm.as_ptr()),
                vld1q_u8(unseen_bm.as_ptr().add(16)),
            ),
            vld1q_u8(BIT_LUT16.as_ptr()),
        )
    };
    let v7 = vdupq_n_u8(7);
    let sp = bytes.as_ptr();
    let len = bytes.len();
    let mut idx = 0usize;
    let mut unseen_hits = 0usize;

    while idx + 64 <= len {
        let block_start = idx;
        let stop = (idx + 1024).min(len & !63);
        let mut any = vdupq_n_u8(0);
        while idx < stop {
            // SAFETY: `idx + 64 <= stop <= len`.
            let h = unsafe {
                let v0 = vld1q_u8(sp.add(idx));
                let v1 = vld1q_u8(sp.add(idx + 16));
                let v2 = vld1q_u8(sp.add(idx + 32));
                let v3 = vld1q_u8(sp.add(idx + 48));
                let h0 = vtstq_u8(
                    vqtbl2q_u8(bm_tab, vshrq_n_u8::<3>(v0)),
                    vqtbl1q_u8(bit_lut, vandq_u8(v0, v7)),
                );
                let h1 = vtstq_u8(
                    vqtbl2q_u8(bm_tab, vshrq_n_u8::<3>(v1)),
                    vqtbl1q_u8(bit_lut, vandq_u8(v1, v7)),
                );
                let h2 = vtstq_u8(
                    vqtbl2q_u8(bm_tab, vshrq_n_u8::<3>(v2)),
                    vqtbl1q_u8(bit_lut, vandq_u8(v2, v7)),
                );
                let h3 = vtstq_u8(
                    vqtbl2q_u8(bm_tab, vshrq_n_u8::<3>(v3)),
                    vqtbl1q_u8(bit_lut, vandq_u8(v3, v7)),
                );
                vorrq_u8(vorrq_u8(h0, h1), vorrq_u8(h2, h3))
            };
            any = vorrq_u8(any, h);
            idx += 64;
        }
        if vmaxvq_u8(any) != 0 {
            let mut sub = block_start;
            while sub < stop {
                // SAFETY: `sub + 64 <= stop <= len`.
                unsafe {
                    for off in [0usize, 16, 32, 48] {
                        let p = sp.add(sub + off);
                        let v = vld1q_u8(p);
                        let hv = vtstq_u8(
                            vqtbl2q_u8(bm_tab, vshrq_n_u8::<3>(v)),
                            vqtbl1q_u8(bit_lut, vandq_u8(v, v7)),
                        );
                        if vmaxvq_u8(hv) != 0 {
                            for j in 0..16 {
                                let b = *p.add(j);
                                if (unseen_bm[usize::from(b) >> 3] >> (b & 7)) & 1 != 0 {
                                    counts[usize::from(b)] += 1;
                                    unseen_hits += 1;
                                }
                            }
                        }
                    }
                }
                if unseen_hits > max_unseen {
                    return unseen_hits;
                }
                sub += 64;
            }
        }
    }
    for &b in &bytes[idx..] {
        if (unseen_bm[usize::from(b) >> 3] >> (b & 7)) & 1 != 0 {
            counts[usize::from(b)] += 1;
            unseen_hits += 1;
            if unseen_hits > max_unseen {
                return unseen_hits;
            }
        }
    }
    unseen_hits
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
    let slots = vandq_u32(s, mask_2047);
    let s64 = vreinterpretq_u64_u32(slots);
    let p01 = vgetq_lane_u64::<0>(s64);
    let p23 = vgetq_lane_u64::<1>(s64);
    // SAFETY: `slots` is masked with `2047`, so all 4 indices are `< 2048`. Load the two 64-bit
    // halves independently so `lo` and `hi` execute in parallel instead of a 4-deep lane chain.
    let entry = unsafe {
        let lo = vld1_lane_u32::<1>(
            t_ptr.add((p01 >> 32) as usize),
            vld1_dup_u32(t_ptr.add((p01 as u32) as usize)),
        );
        let hi = vld1_lane_u32::<1>(
            t_ptr.add((p23 >> 32) as usize),
            vld1_dup_u32(t_ptr.add((p23 as u32) as usize)),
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
    vbslq_u32(need, vorrq_u32(vshlq_n_u32::<16>(next), words32), next)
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

    while base < nbytes {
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

/// Exact 4-lane unsigned quotient `s / freq` for `0 <= s < (freq << 20)` and `1 <= freq <= 2047`
/// using 32-bit reciprocal `UMULL` + `UMULL2` + `UZP2` + signed right shift `USHL`.
#[cfg(all(test, target_endian = "little"))]
#[target_feature(enable = "neon")]
#[inline]
pub(super) fn rans_div4_neon(
    s: uint32x4_t,
    recip: uint32x4_t,
    meta: uint32x4_t,
    vone: uint32x4_t,
) -> uint32x4_t {
    let neg_sh = vshrq_n_s32::<24>(vreinterpretq_s32_u32(meta));
    let s1 = vaddq_u32(s, vone);
    let p_lo = vmull_u32(vget_low_u32(s1), vget_low_u32(recip));
    let p_hi = vmull_high_u32(s1, recip);
    let hi32 = vuzp2q_u32(vreinterpretq_u32_u64(p_lo), vreinterpretq_u32_u64(p_hi));
    vshlq_u32(hi32, neg_sh)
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

#[target_feature(enable = "neon")]
#[inline]
unsafe fn dp_take4(r: &mut float32x4_t, pk: &mut uint16x4_t, cand: float32x4_t, kq: uint16x4_t) {
    let m = vcltq_f32(cand, *r);
    *r = vbslq_f32(m, cand, *r);
    *pk = vbsl_u16(vmovn_u32(m), kq, *pk);
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn store_pk4(dst: *mut u8, p: uint16x4_t) {
    let b8 = vmovn_u16(vcombine_u16(p, p));
    let w = vget_lane_u64::<0>(vreinterpret_u64_u8(b8)) as u32;
    // SAFETY: caller guarantees `dst` has at least 4 writable bytes.
    unsafe {
        dst.cast::<[u8; 4]>().write(w.to_le_bytes());
    }
}

/// Zero-bounce register-resident NEON 0/1 row knapsack sweep for `solve_slot_dp` when `jcap < 36`.
///
/// Operates directly on 4-lane-padded `row` and `prow` (`len >= ((jcap + 4) & !3)` with lanes
/// `jcap + 1 .. ((jcap + 4) & !3)` pre-filled to `+inf`) with zero stack bounce buffers.
///
/// # Safety
/// The CPU supports NEON, `jcap < 36`, `row.len() >= ((jcap + 4) & !3)`,
/// `prow.len() >= ((jcap + 4) & !3)`, and for each `b <= bmax` in `border`, `dpt_parity` has
/// `(b + 1) * dpt_stride` initialized floats with `dpt_stride >= 36`.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn dp_sweep_row_neon(
    row: &mut [f32],
    prow: &mut [core::mem::MaybeUninit<u8>],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    a_row: &[f32; 9],
    tc1: f32,
    dpt_parity: &[f32],
    dpt_stride: usize,
) {
    if jcap == 0 {
        prow[0].write(0);
        return;
    }
    if jcap >= 36 {
        prow[..=jcap].fill(core::mem::MaybeUninit::new(0));
        let r_ptr = row.as_mut_ptr();
        let p_ptr = prow.as_mut_ptr().cast::<u8>();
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
            let va = vdupq_n_f32(a_row[b]);
            let bit = 1u8 << (b - 1);
            let bit4 = u32::from_ne_bytes([bit; 4]);
            // SAFETY: `dpt_parity` holds `(bmax + 1) * dpt_stride` floats and `dpt_stride > jcap`.
            let dpb = unsafe { dpt_parity.as_ptr().add(b * dpt_stride) };
            let mut end = jcap - jstep + 1;
            while end >= 4 {
                let start = end - 4;
                // SAFETY: `start + 4 <= jcap - jstep + 1`, so `start..start+4` and
                // `start+jstep..start+jstep+4` are within `row`, `prow`, and `dpb`.
                unsafe {
                    let src = vld1q_f32(r_ptr.add(start));
                    let dp = vld1q_f32(dpb.add(start));
                    let dst = vld1q_f32(r_ptr.add(start + jstep));
                    let cand = vaddq_f32(vfmaq_f32(src, dp, va), vtc);
                    let take = vandq_u32(vcltq_f32(cand, dst), vcltq_f32(vneg_inf, src));
                    vst1q_f32(r_ptr.add(start + jstep), vbslq_f32(take, cand, dst));

                    let mask4 = core::arch::aarch64::vget_lane_u32::<0>(
                        core::arch::aarch64::vreinterpret_u32_u8(vmovn_u16(vcombine_u16(
                            vmovn_u32(take),
                            vmovn_u32(take),
                        ))),
                    );
                    let src_p = core::ptr::read_unaligned(p_ptr.add(start).cast::<u32>());
                    let dst_p = core::ptr::read_unaligned(p_ptr.add(start + jstep).cast::<u32>());
                    let merged = ((src_p | bit4) & mask4) | (dst_p & !mask4);
                    core::ptr::write_unaligned(p_ptr.add(start + jstep).cast::<u32>(), merged);
                }
                end = start;
            }
            for j in (0..end).rev() {
                // SAFETY: `j + jstep <= jcap`.
                unsafe {
                    let v = *r_ptr.add(j);
                    if !v.is_finite() {
                        continue;
                    }
                    let cand = v + a_row[b] * *dpb.add(j) + tc1;
                    let dst = j + jstep;
                    if cand < *r_ptr.add(dst) {
                        *r_ptr.add(dst) = cand;
                        *p_ptr.add(dst) = *p_ptr.add(j) | bit;
                    }
                }
            }
        }
        return;
    }
    let ng = (jcap >> 2) + 1;
    debug_assert!(jcap < 36 && dpt_stride >= 4 * ng && row.len() >= 4 * ng && prow.len() >= 4 * ng);
    let r_ptr = row.as_mut_ptr();
    let p_ptr = prow.as_mut_ptr().cast::<u8>();
    let vinf = vdupq_n_f32(f32::INFINITY);
    let z16 = vdup_n_u16(0);
    let vtc = vdupq_n_f32(tc1);

    // Note: `kap[b] - b` is strictly decreasing in `b` (`kap[b] <= 0.18`), so `border` is always
    // descending `bmax, ..., 2, 1`. Unrolling `b` directly eliminates dynamic loop + jump tables.
    if ng == 1 {
        // SAFETY: `row.len() >= 4`, `dpt_stride >= 36`.
        unsafe {
            let mut r0 = vld1q_f32(r_ptr);
            let mut p0 = z16;
            if jcap >= 2 && bmax >= 2 {
                let dpb = dpt_parity.as_ptr().add(2 * dpt_stride);
                let c0 = vaddq_f32(vfmaq_f32(r0, vld1q_f32(dpb), vdupq_n_f32(a_row[2])), vtc);
                let q0 = vorr_u16(p0, vdup_n_u16(2));
                dp_take4(
                    &mut r0,
                    &mut p0,
                    vextq_f32::<2>(vinf, c0),
                    vext_u16::<2>(z16, q0),
                );
            }
            if bmax >= 1 {
                let dpb = dpt_parity.as_ptr().add(dpt_stride);
                let c0 = vaddq_f32(vfmaq_f32(r0, vld1q_f32(dpb), vdupq_n_f32(a_row[1])), vtc);
                let q0 = vorr_u16(p0, vdup_n_u16(1));
                dp_take4(
                    &mut r0,
                    &mut p0,
                    vextq_f32::<3>(vinf, c0),
                    vext_u16::<3>(z16, q0),
                );
            }
            vst1q_f32(r_ptr, r0);
            store_pk4(p_ptr, p0);
        }
        return;
    }

    if ng == 2 {
        // SAFETY: `row.len() >= 8`, `dpt_stride >= 36`.
        unsafe {
            let (mut r0, mut r1) = (vld1q_f32(r_ptr), vld1q_f32(r_ptr.add(4)));
            let (mut p0, mut p1) = (z16, z16);
            if bmax >= 3 {
                let dpb = dpt_parity.as_ptr().add(3 * dpt_stride);
                let c0 = vaddq_f32(vfmaq_f32(r0, vld1q_f32(dpb), vdupq_n_f32(a_row[3])), vtc);
                let q0 = vorr_u16(p0, vdup_n_u16(4));
                dp_take4(&mut r1, &mut p1, c0, q0);
            }
            if bmax >= 2 {
                let va = vdupq_n_f32(a_row[2]);
                let vbit = vdup_n_u16(2);
                let dpb = dpt_parity.as_ptr().add(2 * dpt_stride);
                let c0 = vaddq_f32(vfmaq_f32(r0, vld1q_f32(dpb), va), vtc);
                let c1 = vaddq_f32(vfmaq_f32(r1, vld1q_f32(dpb.add(4)), va), vtc);
                let (q0, q1) = (vorr_u16(p0, vbit), vorr_u16(p1, vbit));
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
            if bmax >= 1 {
                let va = vdupq_n_f32(a_row[1]);
                let vbit = vdup_n_u16(1);
                let dpb = dpt_parity.as_ptr().add(dpt_stride);
                let c0 = vaddq_f32(vfmaq_f32(r0, vld1q_f32(dpb), va), vtc);
                let c1 = vaddq_f32(vfmaq_f32(r1, vld1q_f32(dpb.add(4)), va), vtc);
                let (q0, q1) = (vorr_u16(p0, vbit), vorr_u16(p1, vbit));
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
            vst1q_f32(r_ptr, r0);
            vst1q_f32(r_ptr.add(4), r1);
            vst1_u8(p_ptr, vmovn_u16(vcombine_u16(p0, p1)));
        }
        return;
    }

    if ng <= 4 {
        // SAFETY: `row.len() >= 4 * ng`, `dpt_stride >= 36`.
        unsafe {
            let (mut r0, mut r1, mut r2) = (
                vld1q_f32(r_ptr),
                vld1q_f32(r_ptr.add(4)),
                vld1q_f32(r_ptr.add(8)),
            );
            let mut r3 = if ng == 4 {
                vld1q_f32(r_ptr.add(12))
            } else {
                vinf
            };
            let (mut p0, mut p1, mut p2, mut p3) = (z16, z16, z16, z16);

            if bmax >= 4 {
                let va = vdupq_n_f32(a_row[4]);
                let vbit = vdup_n_u16(8);
                let dpb = dpt_parity.as_ptr().add(4 * dpt_stride);
                let c0 = vaddq_f32(vfmaq_f32(r0, vld1q_f32(dpb), va), vtc);
                let q0 = vorr_u16(p0, vbit);
                if ng == 4 {
                    let c1 = vaddq_f32(vfmaq_f32(r1, vld1q_f32(dpb.add(4)), va), vtc);
                    dp_take4(&mut r3, &mut p3, c1, vorr_u16(p1, vbit));
                }
                dp_take4(&mut r2, &mut p2, c0, q0);
            }
            if bmax >= 3 {
                let va = vdupq_n_f32(a_row[3]);
                let vbit = vdup_n_u16(4);
                let dpb = dpt_parity.as_ptr().add(3 * dpt_stride);
                let c0 = vaddq_f32(vfmaq_f32(r0, vld1q_f32(dpb), va), vtc);
                let c1 = vaddq_f32(vfmaq_f32(r1, vld1q_f32(dpb.add(4)), va), vtc);
                let (q0, q1) = (vorr_u16(p0, vbit), vorr_u16(p1, vbit));
                if ng == 4 {
                    let c2 = vaddq_f32(vfmaq_f32(r2, vld1q_f32(dpb.add(8)), va), vtc);
                    dp_take4(&mut r3, &mut p3, c2, vorr_u16(p2, vbit));
                }
                dp_take4(&mut r2, &mut p2, c1, q1);
                dp_take4(&mut r1, &mut p1, c0, q0);
            }
            if bmax >= 2 {
                let va = vdupq_n_f32(a_row[2]);
                let vbit = vdup_n_u16(2);
                let dpb = dpt_parity.as_ptr().add(2 * dpt_stride);
                let c0 = vaddq_f32(vfmaq_f32(r0, vld1q_f32(dpb), va), vtc);
                let c1 = vaddq_f32(vfmaq_f32(r1, vld1q_f32(dpb.add(4)), va), vtc);
                let c2 = vaddq_f32(vfmaq_f32(r2, vld1q_f32(dpb.add(8)), va), vtc);
                let (q0, q1, q2) = (vorr_u16(p0, vbit), vorr_u16(p1, vbit), vorr_u16(p2, vbit));
                if ng == 4 {
                    let c3 = vaddq_f32(vfmaq_f32(r3, vld1q_f32(dpb.add(12)), va), vtc);
                    let q3 = vorr_u16(p3, vbit);
                    dp_take4(
                        &mut r3,
                        &mut p3,
                        vextq_f32::<2>(c2, c3),
                        vext_u16::<2>(q2, q3),
                    );
                }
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
            if bmax >= 1 {
                let va = vdupq_n_f32(a_row[1]);
                let vbit = vdup_n_u16(1);
                let dpb = dpt_parity.as_ptr().add(dpt_stride);
                let c0 = vaddq_f32(vfmaq_f32(r0, vld1q_f32(dpb), va), vtc);
                let c1 = vaddq_f32(vfmaq_f32(r1, vld1q_f32(dpb.add(4)), va), vtc);
                let c2 = vaddq_f32(vfmaq_f32(r2, vld1q_f32(dpb.add(8)), va), vtc);
                let (q0, q1, q2) = (vorr_u16(p0, vbit), vorr_u16(p1, vbit), vorr_u16(p2, vbit));
                if ng == 4 {
                    let c3 = vaddq_f32(vfmaq_f32(r3, vld1q_f32(dpb.add(12)), va), vtc);
                    let q3 = vorr_u16(p3, vbit);
                    dp_take4(
                        &mut r3,
                        &mut p3,
                        vextq_f32::<3>(c2, c3),
                        vext_u16::<3>(q2, q3),
                    );
                }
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
            vst1q_f32(r_ptr, r0);
            vst1q_f32(r_ptr.add(4), r1);
            vst1q_f32(r_ptr.add(8), r2);
            if ng == 4 {
                vst1q_f32(r_ptr.add(12), r3);
                vst1q_u8(
                    p_ptr,
                    vcombine_u8(
                        vmovn_u16(vcombine_u16(p0, p1)),
                        vmovn_u16(vcombine_u16(p2, p3)),
                    ),
                );
            } else {
                vst1_u8(p_ptr, vmovn_u16(vcombine_u16(p0, p1)));
                store_pk4(p_ptr.add(8), p2);
            }
        }
        return;
    }

    let mut r = [vinf; 9];
    let mut pk = [z16; 9];
    for g in 0..ng {
        // SAFETY: `row.len() >= 4 * ng`.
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
        let va = vdupq_n_f32(a_row[b]);
        let vbit = vdup_n_u16(1u16 << (b - 1));
        let dpb = unsafe { dpt_parity.as_ptr().add(b * dpt_stride) };

        let mut cand = [vinf; 9];
        let mut kq = [z16; 9];
        for g in 0..ng {
            // SAFETY: `dpt_stride >= 36 >= 4 * ng`.
            cand[g] = unsafe { vaddq_f32(vfmaq_f32(r[g], vld1q_f32(dpb.add(4 * g)), va), vtc) };
            kq[g] = vorr_u16(pk[g], vbit);
        }

        // SAFETY: `neon` is enabled on this function.
        unsafe {
            match jstep {
                1 => {
                    for g in (1..ng).rev() {
                        dp_take4(
                            &mut r[g],
                            &mut pk[g],
                            vextq_f32::<3>(cand[g - 1], cand[g]),
                            vext_u16::<3>(kq[g - 1], kq[g]),
                        );
                    }
                    dp_take4(
                        &mut r[0],
                        &mut pk[0],
                        vextq_f32::<3>(vinf, cand[0]),
                        vext_u16::<3>(z16, kq[0]),
                    );
                }
                2 => {
                    for g in (1..ng).rev() {
                        dp_take4(
                            &mut r[g],
                            &mut pk[g],
                            vextq_f32::<2>(cand[g - 1], cand[g]),
                            vext_u16::<2>(kq[g - 1], kq[g]),
                        );
                    }
                    dp_take4(
                        &mut r[0],
                        &mut pk[0],
                        vextq_f32::<2>(vinf, cand[0]),
                        vext_u16::<2>(z16, kq[0]),
                    );
                }
                _ => {
                    let shift_g = jstep >> 2;
                    for g in (shift_g..ng).rev() {
                        dp_take4(&mut r[g], &mut pk[g], cand[g - shift_g], kq[g - shift_g]);
                    }
                }
            }
        }
    }

    for g in 0..ng {
        // SAFETY: `row` and `prow` hold `4 * ng` elements.
        unsafe {
            vst1q_f32(r_ptr.add(4 * g), r[g]);
            store_pk4(p_ptr.add(4 * g), pk[g]);
        }
    }
}

// -------------------------------------------------------------------------------------------------
// RawQuad (4-way / 2-bitplane) SABD0 NEON decode, quad_counts, and 1-pass part_quad_neon encode.

#[repr(align(64))]
struct Sabd0Table([[i8; 16]; 256]);

/// Low-byte (`m16 & 0xFF`) zero-masking `SABD` table (`4 KiB`):
/// - `1`-lanes in `0..8`: `rank_lo` (`0..=7`).
/// - `0`-lanes in `0..8`: `-64` (`|-64 - 0| = 64 >= 16` -> `vqtbl1q_u8` outputs `0x00`).
/// - Lanes `8..16`: `pop_lo` (`0..=8`).
static SABD0_LO: Sabd0Table = {
    let mut tab = [[0i8; 16]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut rank = 0i8;
        let mut j = 0usize;
        while j < 8 {
            if ((m >> j) & 1) != 0 {
                tab[m][j] = rank;
                rank += 1;
            } else {
                tab[m][j] = -64;
            }
            j += 1;
        }
        let mut hi = 8usize;
        while hi < 16 {
            tab[m][hi] = rank;
            hi += 1;
        }
        m += 1;
    }
    Sabd0Table(tab)
};

/// High-byte (`m16 >> 8`) zero-masking `SABD` table (`4 KiB`):
/// - Lanes `0..8`: `0`.
/// - `1`-lanes in `8..16`: `-rank_hi` (`|pop_lo - (-rank_hi)| = pop_lo + rank_hi in 0..=15`).
/// - `0`-lanes in `8..16`: `-64` (`|pop_lo - (-64)| = pop_lo + 64 in 64..=72 >= 16` -> `0x00`).
static SABD0_HI: Sabd0Table = {
    let mut tab = [[0i8; 16]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut rank = 0i8;
        let mut j = 0usize;
        while j < 8 {
            if ((m >> j) & 1) != 0 {
                tab[m][8 + j] = -rank;
                rank += 1;
            } else {
                tab[m][8 + j] = -64;
            }
            j += 1;
        }
        m += 1;
    }
    Sabd0Table(tab)
};

/// 256B/iter NEON 2-bitplane popcount returning `[c0, c1, c2, c3]` over `0..k` (`64 <= k <= 524_280`).
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn quad_counts_neon(plane0: &[u8], plane1: &[u8], k: usize) -> [usize; 4] {
    let nbytes = k.div_ceil(8);
    let full_bytes = k >> 3;
    let p0_ptr = plane0.as_ptr();
    let p1_ptr = plane1.as_ptr();
    let mut acc0 = vdupq_n_u16(0);
    let mut acc1 = vdupq_n_u16(0);
    let mut acc3 = vdupq_n_u16(0);
    let mut pos = 0usize;

    while pos + 256 <= full_bytes {
        let mut u0 = vdupq_n_u8(0);
        let mut u1 = vdupq_n_u8(0);
        let mut u3 = vdupq_n_u8(0);
        for off in [0usize, 64, 128, 192] {
            for sub in [0usize, 16, 32, 48] {
                let a = unsafe { vld1q_u8(p0_ptr.add(pos + off + sub)) };
                let b = unsafe { vld1q_u8(p1_ptr.add(pos + off + sub)) };
                u0 = vaddq_u8(u0, vcntq_u8(a));
                u1 = vaddq_u8(u1, vcntq_u8(b));
                u3 = vaddq_u8(u3, vcntq_u8(vandq_u8(a, b)));
            }
        }
        acc0 = vpadalq_u8(acc0, u0);
        acc1 = vpadalq_u8(acc1, u1);
        acc3 = vpadalq_u8(acc3, u3);
        pos += 256;
    }
    if pos + 16 <= full_bytes {
        let mut u0 = vdupq_n_u8(0);
        let mut u1 = vdupq_n_u8(0);
        let mut u3 = vdupq_n_u8(0);
        while pos + 16 <= full_bytes {
            let a = unsafe { vld1q_u8(p0_ptr.add(pos)) };
            let b = unsafe { vld1q_u8(p1_ptr.add(pos)) };
            u0 = vaddq_u8(u0, vcntq_u8(a));
            u1 = vaddq_u8(u1, vcntq_u8(b));
            u3 = vaddq_u8(u3, vcntq_u8(vandq_u8(a, b)));
            pos += 16;
        }
        acc0 = vpadalq_u8(acc0, u0);
        acc1 = vpadalq_u8(acc1, u1);
        acc3 = vpadalq_u8(acc3, u3);
    }

    let mut s_p0 = vaddlvq_u16(acc0) as usize;
    let mut s_p1 = vaddlvq_u16(acc1) as usize;
    let mut s_3 = vaddlvq_u16(acc3) as usize;

    let mut rem_bits = k - (pos << 3);
    if rem_bits >= 64 {
        let w0 = unsafe { p0_ptr.add(pos).cast::<u64>().read_unaligned() }.to_le();
        let w1 = unsafe { p1_ptr.add(pos).cast::<u64>().read_unaligned() }.to_le();
        s_p0 += usize::from(vaddv_u8(vcnt_u8(vcreate_u8(w0))));
        s_p1 += usize::from(vaddv_u8(vcnt_u8(vcreate_u8(w1))));
        s_3 += usize::from(vaddv_u8(vcnt_u8(vcreate_u8(w0 & w1))));
        pos += 8;
        rem_bits -= 64;
    }
    if rem_bits > 0 {
        let tail_bytes = nbytes - pos;
        let shift = (8 - tail_bytes) << 3;
        let mask = !0u64 >> (64 - rem_bits);
        let w0 = ((unsafe { p0_ptr.add(nbytes - 8).cast::<u64>().read_unaligned() }.to_le())
            >> shift)
            & mask;
        let w1 = ((unsafe { p1_ptr.add(nbytes - 8).cast::<u64>().read_unaligned() }.to_le())
            >> shift)
            & mask;
        s_p0 += usize::from(vaddv_u8(vcnt_u8(vcreate_u8(w0))));
        s_p1 += usize::from(vaddv_u8(vcnt_u8(vcreate_u8(w1))));
        s_3 += usize::from(vaddv_u8(vcnt_u8(vcreate_u8(w0 & w1))));
    }
    [k - (s_p0 + s_p1 - s_3), s_p1 - s_3, s_p0 - s_3, s_3]
}

#[expect(clippy::inline_always)]
#[inline(always)]
unsafe fn sabd0_16b(
    src_ptr: *const u8,
    m16: usize,
    tab_lo: *const [i8; 16],
    tab_hi: *const [i8; 16],
) -> uint8x16_t {
    unsafe {
        let s0 = vld1q_s8(tab_lo.add(m16 & 0xFF).cast::<i8>());
        let s1 = vld1q_s8(tab_hi.add((m16 >> 8) & 0xFF).cast::<i8>());
        let shuf = vreinterpretq_u8_s8(vabdq_s8(s0, s1));
        vqtbl1q_u8(vld1q_u8(src_ptr), shuf)
    }
}

#[expect(clippy::inline_always)]
#[inline(always)]
unsafe fn leaf_quad_16b(
    bm0_16: uint8x16_t,
    bm1_16: uint8x16_t,
    d_q: uint8x16_t,
    lsh: int8x16_t,
    c2s_vec: uint8x16_t,
) -> uint8x16_t {
    unsafe {
        let b0_hi = vshlq_u8(vqtbl1q_u8(bm0_16, d_q), lsh);
        let b1_hi = vshlq_u8(vqtbl1q_u8(bm1_16, d_q), lsh);
        let code = vshrq_n_u8::<6>(vsriq_n_u8::<1>(b0_hi, b1_hi));
        vqtbl1q_u8(c2s_vec, code)
    }
}

#[expect(clippy::inline_always)]
#[inline(always)]
unsafe fn load_quad4_cnt(
    p0_ptr: *const u8,
    p1_ptr: *const u8,
) -> (u64, u64, uint8x16_t, uint8x16_t) {
    unsafe {
        let v0 = vld1_u8(p0_ptr);
        let v1 = vld1_u8(p1_ptr);
        let w0 = vget_lane_u64::<0>(vreinterpret_u64_u8(v0));
        let w1 = vget_lane_u64::<0>(vreinterpret_u64_u8(v1));
        let vm0 = vmvn_u8(vorr_u8(v0, v1));
        let vm1 = vbic_u8(v1, v0);
        let vm2 = vbic_u8(v0, v1);
        let vm3 = vand_u8(v0, v1);
        let cnt01 = vcntq_u8(vcombine_u8(vm0, vm1));
        let cnt23 = vcntq_u8(vcombine_u8(vm2, vm3));
        (w0, w1, cnt01, cnt23)
    }
}

#[expect(clippy::inline_always)]
#[inline(always)]
unsafe fn cnt_to_pfx4(cnt01: uint8x16_t, cnt23: uint8x16_t) -> (u64, u64, u64, u64) {
    unsafe {
        let u01 = vreinterpretq_u64_u8(cnt01);
        let u23 = vreinterpretq_u64_u8(cnt23);
        (
            vgetq_lane_u64::<0>(u01).wrapping_mul(0x0101_0101_0101_0101),
            vgetq_lane_u64::<1>(u01).wrapping_mul(0x0101_0101_0101_0101),
            vgetq_lane_u64::<0>(u23).wrapping_mul(0x0101_0101_0101_0101),
            vgetq_lane_u64::<1>(u23).wrapping_mul(0x0101_0101_0101_0101),
        )
    }
}

#[expect(clippy::inline_always, clippy::too_many_arguments)]
#[inline(always)]
unsafe fn merge_quad4_64b(
    dest: *mut u8,
    p0: *const u8,
    p1: *const u8,
    p2: *const u8,
    p3: *const u8,
    w0: u64,
    w1: u64,
    pfx0: u64,
    pfx1: u64,
    pfx2: u64,
    pfx3: u64,
    tab_lo: *const [i8; 16],
    tab_hi: *const [i8; 16],
) {
    let m0 = !(w0 | w1);
    let m1 = !w0 & w1;
    let m2 = w0 & !w1;
    let m3 = w0 & w1;
    unsafe {
        let a0 = sabd0_16b(p0, (m0 & 0xFFFF) as usize, tab_lo, tab_hi);
        let a1 = sabd0_16b(p1, (m1 & 0xFFFF) as usize, tab_lo, tab_hi);
        let a2 = sabd0_16b(p2, (m2 & 0xFFFF) as usize, tab_lo, tab_hi);
        let a3 = sabd0_16b(p3, (m3 & 0xFFFF) as usize, tab_lo, tab_hi);
        vst1q_u8(dest, vorrq_u8(vorrq_u8(a0, a1), vorrq_u8(a2, a3)));

        let b0 = sabd0_16b(
            p0.add(((pfx0 >> 8) & 0xFF) as usize),
            ((m0 >> 16) & 0xFFFF) as usize,
            tab_lo,
            tab_hi,
        );
        let b1 = sabd0_16b(
            p1.add(((pfx1 >> 8) & 0xFF) as usize),
            ((m1 >> 16) & 0xFFFF) as usize,
            tab_lo,
            tab_hi,
        );
        let b2 = sabd0_16b(
            p2.add(((pfx2 >> 8) & 0xFF) as usize),
            ((m2 >> 16) & 0xFFFF) as usize,
            tab_lo,
            tab_hi,
        );
        let b3 = sabd0_16b(
            p3.add(((pfx3 >> 8) & 0xFF) as usize),
            ((m3 >> 16) & 0xFFFF) as usize,
            tab_lo,
            tab_hi,
        );
        vst1q_u8(dest.add(16), vorrq_u8(vorrq_u8(b0, b1), vorrq_u8(b2, b3)));

        let c0 = sabd0_16b(
            p0.add(((pfx0 >> 24) & 0xFF) as usize),
            ((m0 >> 32) & 0xFFFF) as usize,
            tab_lo,
            tab_hi,
        );
        let c1 = sabd0_16b(
            p1.add(((pfx1 >> 24) & 0xFF) as usize),
            ((m1 >> 32) & 0xFFFF) as usize,
            tab_lo,
            tab_hi,
        );
        let c2 = sabd0_16b(
            p2.add(((pfx2 >> 24) & 0xFF) as usize),
            ((m2 >> 32) & 0xFFFF) as usize,
            tab_lo,
            tab_hi,
        );
        let c3 = sabd0_16b(
            p3.add(((pfx3 >> 24) & 0xFF) as usize),
            ((m3 >> 32) & 0xFFFF) as usize,
            tab_lo,
            tab_hi,
        );
        vst1q_u8(dest.add(32), vorrq_u8(vorrq_u8(c0, c1), vorrq_u8(c2, c3)));

        let d0 = sabd0_16b(
            p0.add(((pfx0 >> 40) & 0xFF) as usize),
            (m0 >> 48) as usize,
            tab_lo,
            tab_hi,
        );
        let d1 = sabd0_16b(
            p1.add(((pfx1 >> 40) & 0xFF) as usize),
            (m1 >> 48) as usize,
            tab_lo,
            tab_hi,
        );
        let d2 = sabd0_16b(
            p2.add(((pfx2 >> 40) & 0xFF) as usize),
            (m2 >> 48) as usize,
            tab_lo,
            tab_hi,
        );
        let d3 = sabd0_16b(
            p3.add(((pfx3 >> 40) & 0xFF) as usize),
            (m3 >> 48) as usize,
            tab_lo,
            tab_hi,
        );
        vst1q_u8(dest.add(48), vorrq_u8(vorrq_u8(d0, d1), vorrq_u8(d2, d3)));
    }
}

/// 1-iter software-pipelined 64B/iter `SABD0` NEON 4-way merge when all 4 grandchildren are `Vec`.
#[target_feature(enable = "neon")]
#[inline(never)]
unsafe fn merge_quad_4vec_neon(
    plane0: &[u8],
    plane1: &[u8],
    k: usize,
    streams: [*const u8; 4],
    caps: [usize; 4],
    out_ptr: *mut u8,
) -> [usize; 4] {
    let tab_lo = SABD0_LO.0.as_ptr();
    let tab_hi = SABD0_HI.0.as_ptr();
    let bm0_ptr = plane0.as_ptr();
    let bm1_ptr = plane1.as_ptr();
    let (mut p0, mut p1, mut p2, mut p3) = (streams[0], streams[1], streams[2], streams[3]);
    let (lim0, lim1, lim2, lim3) = unsafe {
        (
            p0.add(caps[0] - 16),
            p1.add(caps[1] - 16),
            p2.add(caps[2] - 16),
            p3.add(caps[3] - 16),
        )
    };
    let mut idx = 0usize;

    if idx + 64 <= k {
        let (mut w0, mut w1, cnt01, cnt23) = unsafe { load_quad4_cnt(bm0_ptr, bm1_ptr) };
        let (mut pfx0, mut pfx1, mut pfx2, mut pfx3) = unsafe { cnt_to_pfx4(cnt01, cnt23) };

        while idx + 128 <= k {
            let (s0, s1, s2, s3) = (
                (pfx0 >> 56) as usize,
                (pfx1 >> 56) as usize,
                (pfx2 >> 56) as usize,
                (pfx3 >> 56) as usize,
            );
            if (lim0 as usize) - (p0 as usize) < s0
                || (lim1 as usize) - (p1 as usize) < s1
                || (lim2 as usize) - (p2 as usize) < s2
                || (lim3 as usize) - (p3 as usize) < s3
            {
                break;
            }
            let next_off = (idx + 64) >> 3;
            let (nw0, nw1, ncnt01, ncnt23) =
                unsafe { load_quad4_cnt(bm0_ptr.add(next_off), bm1_ptr.add(next_off)) };
            unsafe {
                merge_quad4_64b(
                    out_ptr.add(idx),
                    p0,
                    p1,
                    p2,
                    p3,
                    w0,
                    w1,
                    pfx0,
                    pfx1,
                    pfx2,
                    pfx3,
                    tab_lo,
                    tab_hi,
                );
                p0 = p0.add(s0);
                p1 = p1.add(s1);
                p2 = p2.add(s2);
                p3 = p3.add(s3);
            }
            (pfx0, pfx1, pfx2, pfx3) = unsafe { cnt_to_pfx4(ncnt01, ncnt23) };
            w0 = nw0;
            w1 = nw1;
            idx += 64;
        }

        let (s0, s1, s2, s3) = (
            (pfx0 >> 56) as usize,
            (pfx1 >> 56) as usize,
            (pfx2 >> 56) as usize,
            (pfx3 >> 56) as usize,
        );
        if idx + 64 <= k
            && (lim0 as usize) - (p0 as usize) >= s0
            && (lim1 as usize) - (p1 as usize) >= s1
            && (lim2 as usize) - (p2 as usize) >= s2
            && (lim3 as usize) - (p3 as usize) >= s3
        {
            unsafe {
                merge_quad4_64b(
                    out_ptr.add(idx),
                    p0,
                    p1,
                    p2,
                    p3,
                    w0,
                    w1,
                    pfx0,
                    pfx1,
                    pfx2,
                    pfx3,
                    tab_lo,
                    tab_hi,
                );
                p0 = p0.add(s0);
                p1 = p1.add(s1);
                p2 = p2.add(s2);
                p3 = p3.add(s3);
            }
            idx += 64;
        }
    }

    while idx + 16 <= k && p0 <= lim0 && p1 <= lim1 && p2 <= lim2 && p3 <= lim3 {
        let off = idx >> 3;
        let r0 = unsafe { bm0_ptr.add(off).cast::<u16>().read_unaligned() }.to_le();
        let r1 = unsafe { bm1_ptr.add(off).cast::<u16>().read_unaligned() }.to_le();
        let m0 = usize::from(!(r0 | r1));
        let m1 = usize::from(!r0 & r1);
        let m2 = usize::from(r0 & !r1);
        let m3 = usize::from(r0 & r1);
        unsafe {
            let v0 = sabd0_16b(p0, m0, tab_lo, tab_hi);
            let v1 = sabd0_16b(p1, m1, tab_lo, tab_hi);
            let v2 = sabd0_16b(p2, m2, tab_lo, tab_hi);
            let v3 = sabd0_16b(p3, m3, tab_lo, tab_hi);
            vst1q_u8(
                out_ptr.add(idx),
                vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3)),
            );
            p0 = p0.add(usize::from(POPCNT8[m0 & 0xFF]) + usize::from(POPCNT8[m0 >> 8]));
            p1 = p1.add(usize::from(POPCNT8[m1 & 0xFF]) + usize::from(POPCNT8[m1 >> 8]));
            p2 = p2.add(usize::from(POPCNT8[m2 & 0xFF]) + usize::from(POPCNT8[m2 >> 8]));
            p3 = p3.add(usize::from(POPCNT8[m3 & 0xFF]) + usize::from(POPCNT8[m3 >> 8]));
        }
        idx += 16;
    }

    if (1..16).contains(&(k - idx)) && p0 <= lim0 && p1 <= lim1 && p2 <= lim2 && p3 <= lim3 {
        let rem = k - idx;
        let rem_mask = (1u16 << rem) - 1;
        let off = idx >> 3;
        let (r0, r1) = if rem > 8 {
            (
                unsafe { bm0_ptr.add(off).cast::<u16>().read_unaligned() }.to_le(),
                unsafe { bm1_ptr.add(off).cast::<u16>().read_unaligned() }.to_le(),
            )
        } else {
            (
                u16::from(unsafe { *bm0_ptr.add(off) }),
                u16::from(unsafe { *bm1_ptr.add(off) }),
            )
        };
        let m0 = usize::from((!(r0 | r1)) & rem_mask);
        let m1 = usize::from((!r0 & r1) & rem_mask);
        let m2 = usize::from((r0 & !r1) & rem_mask);
        let m3 = usize::from((r0 & r1) & rem_mask);
        unsafe {
            let v0 = sabd0_16b(p0, m0, tab_lo, tab_hi);
            let v1 = sabd0_16b(p1, m1, tab_lo, tab_hi);
            let v2 = sabd0_16b(p2, m2, tab_lo, tab_hi);
            let v3 = sabd0_16b(p3, m3, tab_lo, tab_hi);
            write_rem_lt16(
                out_ptr.add(idx),
                vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3)),
                rem,
            );
            p0 = p0.add(usize::from(POPCNT8[m0 & 0xFF]) + usize::from(POPCNT8[m0 >> 8]));
            p1 = p1.add(usize::from(POPCNT8[m1 & 0xFF]) + usize::from(POPCNT8[m1 >> 8]));
            p2 = p2.add(usize::from(POPCNT8[m2 & 0xFF]) + usize::from(POPCNT8[m2 >> 8]));
            p3 = p3.add(usize::from(POPCNT8[m3 & 0xFF]) + usize::from(POPCNT8[m3 >> 8]));
        }
        idx = k;
    }

    let counts = [
        (p0 as usize) - (streams[0] as usize),
        (p1 as usize) - (streams[1] as usize),
        (p2 as usize) - (streams[2] as usize),
        (p3 as usize) - (streams[3] as usize),
    ];
    if idx == k {
        return counts;
    }
    unsafe {
        super::merge_quad_tail_scalar(
            plane0, plane1, idx, k, 0x0F, [0; 4], streams, caps, counts, out_ptr,
        )
    }
}

#[inline]
fn solve_quad_counts_from_one(
    k: usize,
    s_p0: usize,
    s_p1: usize,
    q0: usize,
    c_q0: usize,
) -> [usize; 4] {
    let n_l = k - s_p0;
    match q0 & 3 {
        0 => {
            let c1 = n_l - c_q0;
            let c3 = s_p1 - c1;
            [c_q0, c1, s_p0 - c3, c3]
        }
        1 => {
            let c0 = n_l - c_q0;
            let c3 = s_p1 - c_q0;
            [c0, c_q0, s_p0 - c3, c3]
        }
        2 => {
            let c3 = s_p0 - c_q0;
            let c1 = s_p1 - c3;
            [n_l - c1, c1, c_q0, c3]
        }
        _ => {
            let c2 = s_p0 - c_q0;
            let c1 = s_p1 - c_q0;
            [n_l - c1, c1, c2, c_q0]
        }
    }
}

#[expect(clippy::inline_always)]
#[inline(always)]
unsafe fn sum_u16x8_halves(acc: core::arch::aarch64::uint16x8_t) -> (usize, usize) {
    unsafe {
        let u = vreinterpretq_u64_u8(vreinterpretq_u8_u16(acc));
        let lo = vgetq_lane_u64::<0>(u);
        let hi = vgetq_lane_u64::<1>(u);
        let s0 =
            ((lo & 0xFFFF) + ((lo >> 16) & 0xFFFF) + ((lo >> 32) & 0xFFFF) + (lo >> 48)) as usize;
        let s1 =
            ((hi & 0xFFFF) + ((hi >> 16) & 0xFFFF) + ((hi >> 32) & 0xFFFF) + (hi >> 48)) as usize;
        (s0, s1)
    }
}

/// 64B/iter 2-bitplane `D=2` lookup when all active grandchildren are leaves (`vec_mask == 0`).
#[target_feature(enable = "neon")]
#[inline(never)]
unsafe fn merge_quad_0vec_neon(
    plane0: &[u8],
    plane1: &[u8],
    k: usize,
    leaf_c2s: [u8; 4],
    out_ptr: *mut u8,
) -> [usize; 4] {
    let c2s_vec = vreinterpretq_u8_u32(vdupq_n_u32(u32::from_le_bytes(leaf_c2s)));
    let lsh = unsafe { vld1q_s8(D1_LSH.as_ptr()) };
    let d0 = unsafe { vld1q_u8(D1_DUP0.as_ptr()) };
    let d1 = unsafe { vld1q_u8(D1_DUP1.as_ptr()) };
    let d2 = unsafe { vld1q_u8(D1_DUP2.as_ptr()) };
    let d3 = unsafe { vld1q_u8(D1_DUP3.as_ptr()) };
    let zero8 = vdup_n_u8(0);
    let bm0_ptr = plane0.as_ptr();
    let bm1_ptr = plane1.as_ptr();
    let mut s_p0 = 0usize;
    let mut s_p1 = 0usize;
    let mut s_3 = 0usize;
    let mut idx = 0usize;

    while idx + 64 <= k {
        let chunk_end = (idx + 64 * 4096).min(k & !63);
        let mut acc01 = vdupq_n_u16(0);
        let mut acc3 = vdupq_n_u16(0);
        while idx < chunk_end {
            let off = idx >> 3;
            let v0 = unsafe { vld1_u8(bm0_ptr.add(off)) };
            let v1 = unsafe { vld1_u8(bm1_ptr.add(off)) };
            acc01 = vpadalq_u8(acc01, vcntq_u8(vcombine_u8(v0, v1)));
            acc3 = vpadalq_u8(acc3, vcntq_u8(vcombine_u8(vand_u8(v0, v1), zero8)));
            let b0_16 = vcombine_u8(v0, zero8);
            let b1_16 = vcombine_u8(v1, zero8);
            unsafe {
                vst1q_u8(
                    out_ptr.add(idx),
                    leaf_quad_16b(b0_16, b1_16, d0, lsh, c2s_vec),
                );
                vst1q_u8(
                    out_ptr.add(idx + 16),
                    leaf_quad_16b(b0_16, b1_16, d1, lsh, c2s_vec),
                );
                vst1q_u8(
                    out_ptr.add(idx + 32),
                    leaf_quad_16b(b0_16, b1_16, d2, lsh, c2s_vec),
                );
                vst1q_u8(
                    out_ptr.add(idx + 48),
                    leaf_quad_16b(b0_16, b1_16, d3, lsh, c2s_vec),
                );
            }
            idx += 64;
        }
        let (a0, a1) = unsafe { sum_u16x8_halves(acc01) };
        let (a3, _) = unsafe { sum_u16x8_halves(acc3) };
        s_p0 += a0;
        s_p1 += a1;
        s_3 += a3;
    }
    while idx + 16 <= k {
        let off = idx >> 3;
        let r0 = unsafe { bm0_ptr.add(off).cast::<u16>().read_unaligned() }.to_le();
        let r1 = unsafe { bm1_ptr.add(off).cast::<u16>().read_unaligned() }.to_le();
        let b0_16 = vreinterpretq_u8_u16(vdupq_n_u16(r0));
        let b1_16 = vreinterpretq_u8_u16(vdupq_n_u16(r1));
        unsafe {
            vst1q_u8(
                out_ptr.add(idx),
                leaf_quad_16b(b0_16, b1_16, d0, lsh, c2s_vec),
            );
        }
        let r3 = r0 & r1;
        s_p0 += usize::from(POPCNT8[usize::from(r0 & 0xFF)])
            + usize::from(POPCNT8[usize::from(r0 >> 8)]);
        s_p1 += usize::from(POPCNT8[usize::from(r1 & 0xFF)])
            + usize::from(POPCNT8[usize::from(r1 >> 8)]);
        s_3 += usize::from(POPCNT8[usize::from(r3 & 0xFF)])
            + usize::from(POPCNT8[usize::from(r3 >> 8)]);
        idx += 16;
    }
    if idx < k {
        let rem = k - idx;
        let rem_mask = (1u16 << rem) - 1;
        let off = idx >> 3;
        let (r0, r1) = if rem > 8 {
            (
                unsafe { bm0_ptr.add(off).cast::<u16>().read_unaligned() }.to_le(),
                unsafe { bm1_ptr.add(off).cast::<u16>().read_unaligned() }.to_le(),
            )
        } else {
            (
                u16::from(unsafe { *bm0_ptr.add(off) }),
                u16::from(unsafe { *bm1_ptr.add(off) }),
            )
        };
        let b0_16 = vreinterpretq_u8_u16(vdupq_n_u16(r0));
        let b1_16 = vreinterpretq_u8_u16(vdupq_n_u16(r1));
        let v = unsafe { leaf_quad_16b(b0_16, b1_16, d0, lsh, c2s_vec) };
        unsafe { write_rem_lt16(out_ptr.add(idx), v, rem) };
        let m0 = r0 & rem_mask;
        let m1 = r1 & rem_mask;
        let m3 = m0 & m1;
        s_p0 += usize::from(POPCNT8[usize::from(m0 & 0xFF)])
            + usize::from(POPCNT8[usize::from(m0 >> 8)]);
        s_p1 += usize::from(POPCNT8[usize::from(m1 & 0xFF)])
            + usize::from(POPCNT8[usize::from(m1 >> 8)]);
        s_3 += usize::from(POPCNT8[usize::from(m3 & 0xFF)])
            + usize::from(POPCNT8[usize::from(m3 >> 8)]);
    }
    [k - (s_p0 + s_p1 - s_3), s_p1 - s_3, s_p0 - s_3, s_3]
}

#[target_feature(enable = "neon")]
#[inline(never)]
#[expect(clippy::too_many_arguments)]
unsafe fn merge_quad_nvec_neon<const N_VEC: usize, const HAS_LEAF_LUT: bool>(
    plane0: &[u8],
    plane1: &[u8],
    k: usize,
    vec_mask: u8,
    leaf_c2s: [u8; 4],
    streams: [*const u8; 4],
    caps: [usize; 4],
    packed_q: u32,
    out_ptr: *mut u8,
) -> [usize; 4] {
    debug_assert!((1..=3).contains(&N_VEC));
    let tab_lo = SABD0_LO.0.as_ptr();
    let tab_hi = SABD0_HI.0.as_ptr();
    let bm0_ptr = plane0.as_ptr();
    let bm1_ptr = plane1.as_ptr();

    let c2s_vec = vreinterpretq_u8_u32(vdupq_n_u32(u32::from_le_bytes(leaf_c2s)));
    let lsh = unsafe { vld1q_s8(D1_LSH.as_ptr()) };
    let d0 = unsafe { vld1q_u8(D1_DUP0.as_ptr()) };
    let d1 = unsafe { vld1q_u8(D1_DUP1.as_ptr()) };
    let d2 = unsafe { vld1q_u8(D1_DUP2.as_ptr()) };
    let d3 = unsafe { vld1q_u8(D1_DUP3.as_ptr()) };
    let zero8 = vdup_n_u8(0);

    let q0 = (packed_q & 3) as usize;
    let q1 = ((packed_q >> 8) & 3) as usize;
    let q2 = ((packed_q >> 16) & 3) as usize;

    let mut p0 = streams[q0];
    let lim0 = unsafe { p0.add(caps[q0] - 16) };
    let x0_0 = if (q0 & 2) == 0 { !0u64 } else { 0u64 };
    let x1_0 = if (q0 & 1) == 0 { !0u64 } else { 0u64 };
    let vx0_0 = vdup_n_u8(x0_0 as u8);
    let vx1_0 = vdup_n_u8(x1_0 as u8);

    let mut p1 = if N_VEC >= 2 { streams[q1] } else { p0 };
    let lim1 = if N_VEC >= 2 {
        unsafe { p1.add(caps[q1] - 16) }
    } else {
        lim0
    };
    let x0_1 = if (q1 & 2) == 0 { !0u64 } else { 0u64 };
    let x1_1 = if (q1 & 1) == 0 { !0u64 } else { 0u64 };
    let vx0_1 = vdup_n_u8(x0_1 as u8);
    let vx1_1 = vdup_n_u8(x1_1 as u8);

    let mut p2 = if N_VEC >= 3 { streams[q2] } else { p0 };
    let lim2 = if N_VEC >= 3 {
        unsafe { p2.add(caps[q2] - 16) }
    } else {
        lim0
    };
    let x0_2 = if (q2 & 2) == 0 { !0u64 } else { 0u64 };
    let x1_2 = if (q2 & 1) == 0 { !0u64 } else { 0u64 };
    let vx0_2 = vdup_n_u8(x0_2 as u8);
    let vx1_2 = vdup_n_u8(x1_2 as u8);

    macro_rules! step_sub {
        ($sub_off:expr, $shift_m:expr, $shift_p:expr, $dq:expr, $b0_16:expr, $b1_16:expr, $m0:expr, $m1:expr, $m2:expr, $pfx0:expr, $pfx1:expr, $pfx2:expr, $dest:expr) => {{
            let po0 = if $sub_off == 0 {
                0
            } else {
                (($pfx0 >> $shift_p) & 0xFF) as usize
            };
            let mut acc = unsafe {
                sabd0_16b(
                    p0.add(po0),
                    (($m0 >> $shift_m) & 0xFFFF) as usize,
                    tab_lo,
                    tab_hi,
                )
            };
            if N_VEC >= 2 {
                let po1 = if $sub_off == 0 {
                    0
                } else {
                    (($pfx1 >> $shift_p) & 0xFF) as usize
                };
                let sv1 = unsafe {
                    sabd0_16b(
                        p1.add(po1),
                        (($m1 >> $shift_m) & 0xFFFF) as usize,
                        tab_lo,
                        tab_hi,
                    )
                };
                acc = vorrq_u8(acc, sv1);
            }
            if N_VEC >= 3 {
                let po2 = if $sub_off == 0 {
                    0
                } else {
                    (($pfx2 >> $shift_p) & 0xFF) as usize
                };
                let sv2 = unsafe {
                    sabd0_16b(
                        p2.add(po2),
                        (($m2 >> $shift_m) & 0xFFFF) as usize,
                        tab_lo,
                        tab_hi,
                    )
                };
                acc = vorrq_u8(acc, sv2);
            }
            if HAS_LEAF_LUT {
                let lv = unsafe { leaf_quad_16b($b0_16, $b1_16, $dq, lsh, c2s_vec) };
                acc = vorrq_u8(acc, lv);
            }
            unsafe { vst1q_u8($dest.add($sub_off), acc) };
        }};
    }

    let unchecked = caps[q0] >= k.saturating_add(16)
        && (N_VEC < 2 || caps[q1] >= k.saturating_add(16))
        && (N_VEC < 3 || caps[q2] >= k.saturating_add(16));
    let mut acc01 = vdupq_n_u16(0);
    let mut s_p0 = 0usize;
    let mut s_p1 = 0usize;
    let mut iter64 = 0usize;
    let mut idx = 0usize;
    if idx + 64 <= k {
        let mut v0 = unsafe { vld1_u8(bm0_ptr) };
        let mut v1 = unsafe { vld1_u8(bm1_ptr) };
        let mut w0 = vget_lane_u64::<0>(vreinterpret_u64_u8(v0));
        let mut w1 = vget_lane_u64::<0>(vreinterpret_u64_u8(v1));
        let vm0 = vand_u8(veor_u8(v0, vx0_0), veor_u8(v1, vx1_0));
        let (mut pfx0, mut pfx1, mut pfx2) = if N_VEC == 1 {
            (
                vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(vm0)))
                    .wrapping_mul(0x0101_0101_0101_0101),
                0,
                0,
            )
        } else {
            let vm1 = vand_u8(veor_u8(v0, vx0_1), veor_u8(v1, vx1_1));
            let c01 = vreinterpretq_u64_u8(vcntq_u8(vcombine_u8(vm0, vm1)));
            let f0 = vgetq_lane_u64::<0>(c01).wrapping_mul(0x0101_0101_0101_0101);
            let f1 = vgetq_lane_u64::<1>(c01).wrapping_mul(0x0101_0101_0101_0101);
            let f2 = if N_VEC >= 3 {
                let vm2 = vand_u8(veor_u8(v0, vx0_2), veor_u8(v1, vx1_2));
                vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(vm2)))
                    .wrapping_mul(0x0101_0101_0101_0101)
            } else {
                0
            };
            (f0, f1, f2)
        };

        while idx + 128 <= k {
            let a0 = (pfx0 >> 56) as usize;
            let a1 = (pfx1 >> 56) as usize;
            let a2 = (pfx2 >> 56) as usize;
            if !unchecked
                && ((lim0 as usize) - (p0 as usize) < a0
                    || (N_VEC >= 2 && (lim1 as usize) - (p1 as usize) < a1)
                    || (N_VEC >= 3 && (lim2 as usize) - (p2 as usize) < a2))
            {
                break;
            }
            if N_VEC < 3 {
                acc01 = vpadalq_u8(acc01, vcntq_u8(vcombine_u8(v0, v1)));
                iter64 += 1;
                if iter64 == 4096 {
                    let (d_p0, d_p1) = unsafe { sum_u16x8_halves(acc01) };
                    s_p0 += d_p0;
                    s_p1 += d_p1;
                    acc01 = vdupq_n_u16(0);
                    iter64 = 0;
                }
            }
            let next_off = (idx + 64) >> 3;
            let nv0 = unsafe { vld1_u8(bm0_ptr.add(next_off)) };
            let nv1 = unsafe { vld1_u8(bm1_ptr.add(next_off)) };
            let nw0 = vget_lane_u64::<0>(vreinterpret_u64_u8(nv0));
            let nw1 = vget_lane_u64::<0>(vreinterpret_u64_u8(nv1));
            let next_mask0 = vand_u8(veor_u8(nv0, vx0_0), veor_u8(nv1, vx1_0));
            let ncnt01 = if N_VEC == 1 {
                vcombine_u8(vcnt_u8(next_mask0), zero8)
            } else {
                let next_mask1 = vand_u8(veor_u8(nv0, vx0_1), veor_u8(nv1, vx1_1));
                vcntq_u8(vcombine_u8(next_mask0, next_mask1))
            };
            let ncnt2 = if N_VEC >= 3 {
                vcnt_u8(vand_u8(veor_u8(nv0, vx0_2), veor_u8(nv1, vx1_2)))
            } else {
                zero8
            };

            let m0 = (w0 ^ x0_0) & (w1 ^ x1_0);
            let m1 = if N_VEC >= 2 {
                (w0 ^ x0_1) & (w1 ^ x1_1)
            } else {
                0
            };
            let m2 = if N_VEC >= 3 {
                (w0 ^ x0_2) & (w1 ^ x1_2)
            } else {
                0
            };
            let b0_16 = vcombine_u8(v0, zero8);
            let b1_16 = vcombine_u8(v1, zero8);
            let dest = unsafe { out_ptr.add(idx) };
            step_sub!(
                0, 0, 0, d0, b0_16, b1_16, m0, m1, m2, pfx0, pfx1, pfx2, dest
            );
            step_sub!(
                16, 16, 8, d1, b0_16, b1_16, m0, m1, m2, pfx0, pfx1, pfx2, dest
            );
            step_sub!(
                32, 32, 24, d2, b0_16, b1_16, m0, m1, m2, pfx0, pfx1, pfx2, dest
            );
            step_sub!(
                48, 48, 40, d3, b0_16, b1_16, m0, m1, m2, pfx0, pfx1, pfx2, dest
            );

            p0 = unsafe { p0.add(a0) };
            if N_VEC >= 2 {
                p1 = unsafe { p1.add(a1) };
            }
            if N_VEC >= 3 {
                p2 = unsafe { p2.add(a2) };
            }

            let nu01 = vreinterpretq_u64_u8(ncnt01);
            pfx0 = vgetq_lane_u64::<0>(nu01).wrapping_mul(0x0101_0101_0101_0101);
            if N_VEC >= 2 {
                pfx1 = vgetq_lane_u64::<1>(nu01).wrapping_mul(0x0101_0101_0101_0101);
            }
            if N_VEC >= 3 {
                pfx2 = vget_lane_u64::<0>(vreinterpret_u64_u8(ncnt2))
                    .wrapping_mul(0x0101_0101_0101_0101);
            }
            v0 = nv0;
            v1 = nv1;
            w0 = nw0;
            w1 = nw1;
            idx += 64;
        }

        let a0 = (pfx0 >> 56) as usize;
        let a1 = (pfx1 >> 56) as usize;
        let a2 = (pfx2 >> 56) as usize;
        if idx + 64 <= k
            && (unchecked
                || ((lim0 as usize) - (p0 as usize) >= a0
                    && (N_VEC < 2 || (lim1 as usize) - (p1 as usize) >= a1)
                    && (N_VEC < 3 || (lim2 as usize) - (p2 as usize) >= a2)))
        {
            if N_VEC < 3 {
                acc01 = vpadalq_u8(acc01, vcntq_u8(vcombine_u8(v0, v1)));
            }
            let m0 = (w0 ^ x0_0) & (w1 ^ x1_0);
            let m1 = if N_VEC >= 2 {
                (w0 ^ x0_1) & (w1 ^ x1_1)
            } else {
                0
            };
            let m2 = if N_VEC >= 3 {
                (w0 ^ x0_2) & (w1 ^ x1_2)
            } else {
                0
            };
            let b0_16 = vcombine_u8(v0, zero8);
            let b1_16 = vcombine_u8(v1, zero8);
            let dest = unsafe { out_ptr.add(idx) };
            step_sub!(
                0, 0, 0, d0, b0_16, b1_16, m0, m1, m2, pfx0, pfx1, pfx2, dest
            );
            step_sub!(
                16, 16, 8, d1, b0_16, b1_16, m0, m1, m2, pfx0, pfx1, pfx2, dest
            );
            step_sub!(
                32, 32, 24, d2, b0_16, b1_16, m0, m1, m2, pfx0, pfx1, pfx2, dest
            );
            step_sub!(
                48, 48, 40, d3, b0_16, b1_16, m0, m1, m2, pfx0, pfx1, pfx2, dest
            );
            p0 = unsafe { p0.add(a0) };
            if N_VEC >= 2 {
                p1 = unsafe { p1.add(a1) };
            }
            if N_VEC >= 3 {
                p2 = unsafe { p2.add(a2) };
            }
            idx += 64;
        }
        if N_VEC < 3 {
            let (d_p0, d_p1) = unsafe { sum_u16x8_halves(acc01) };
            s_p0 += d_p0;
            s_p1 += d_p1;
        }
    }

    while idx + 16 <= k
        && (unchecked || (p0 <= lim0 && (N_VEC < 2 || p1 <= lim1) && (N_VEC < 3 || p2 <= lim2)))
    {
        let off = idx >> 3;
        let r0 = unsafe { bm0_ptr.add(off).cast::<u16>().read_unaligned() }.to_le();
        let r1 = unsafe { bm1_ptr.add(off).cast::<u16>().read_unaligned() }.to_le();
        if N_VEC < 3 {
            s_p0 += usize::from(POPCNT8[usize::from(r0 & 0xFF)])
                + usize::from(POPCNT8[usize::from(r0 >> 8)]);
            s_p1 += usize::from(POPCNT8[usize::from(r1 & 0xFF)])
                + usize::from(POPCNT8[usize::from(r1 >> 8)]);
        }
        let m0 = usize::from((r0 ^ (x0_0 as u16)) & (r1 ^ (x1_0 as u16)));
        let mut acc = unsafe { sabd0_16b(p0, m0, tab_lo, tab_hi) };
        p0 = unsafe { p0.add(usize::from(POPCNT8[m0 & 0xFF]) + usize::from(POPCNT8[m0 >> 8])) };
        if N_VEC >= 2 {
            let m1 = usize::from((r0 ^ (x0_1 as u16)) & (r1 ^ (x1_1 as u16)));
            acc = vorrq_u8(acc, unsafe { sabd0_16b(p1, m1, tab_lo, tab_hi) });
            p1 = unsafe { p1.add(usize::from(POPCNT8[m1 & 0xFF]) + usize::from(POPCNT8[m1 >> 8])) };
        }
        if N_VEC >= 3 {
            let m2 = usize::from((r0 ^ (x0_2 as u16)) & (r1 ^ (x1_2 as u16)));
            acc = vorrq_u8(acc, unsafe { sabd0_16b(p2, m2, tab_lo, tab_hi) });
            p2 = unsafe { p2.add(usize::from(POPCNT8[m2 & 0xFF]) + usize::from(POPCNT8[m2 >> 8])) };
        }
        if HAS_LEAF_LUT {
            let b0_16 = vreinterpretq_u8_u16(vdupq_n_u16(r0));
            let b1_16 = vreinterpretq_u8_u16(vdupq_n_u16(r1));
            acc = vorrq_u8(acc, unsafe {
                leaf_quad_16b(b0_16, b1_16, d0, lsh, c2s_vec)
            });
        }
        unsafe { vst1q_u8(out_ptr.add(idx), acc) };
        idx += 16;
    }

    if (1..16).contains(&(k - idx))
        && (unchecked || (p0 <= lim0 && (N_VEC < 2 || p1 <= lim1) && (N_VEC < 3 || p2 <= lim2)))
    {
        let rem = k - idx;
        let rem_mask = (1u16 << rem) - 1;
        let off = idx >> 3;
        let (r0, r1) = if rem > 8 {
            (
                unsafe { bm0_ptr.add(off).cast::<u16>().read_unaligned() }.to_le(),
                unsafe { bm1_ptr.add(off).cast::<u16>().read_unaligned() }.to_le(),
            )
        } else {
            (
                u16::from(unsafe { *bm0_ptr.add(off) }),
                u16::from(unsafe { *bm1_ptr.add(off) }),
            )
        };
        if N_VEC < 3 {
            let mr0 = r0 & rem_mask;
            let mr1 = r1 & rem_mask;
            s_p0 += usize::from(POPCNT8[usize::from(mr0 & 0xFF)])
                + usize::from(POPCNT8[usize::from(mr0 >> 8)]);
            s_p1 += usize::from(POPCNT8[usize::from(mr1 & 0xFF)])
                + usize::from(POPCNT8[usize::from(mr1 >> 8)]);
        }
        let m0 = usize::from(((r0 ^ (x0_0 as u16)) & (r1 ^ (x1_0 as u16))) & rem_mask);
        let mut acc = unsafe { sabd0_16b(p0, m0, tab_lo, tab_hi) };
        p0 = unsafe { p0.add(usize::from(POPCNT8[m0 & 0xFF]) + usize::from(POPCNT8[m0 >> 8])) };
        if N_VEC >= 2 {
            let m1 = usize::from(((r0 ^ (x0_1 as u16)) & (r1 ^ (x1_1 as u16))) & rem_mask);
            acc = vorrq_u8(acc, unsafe { sabd0_16b(p1, m1, tab_lo, tab_hi) });
            p1 = unsafe { p1.add(usize::from(POPCNT8[m1 & 0xFF]) + usize::from(POPCNT8[m1 >> 8])) };
        }
        if N_VEC >= 3 {
            let m2 = usize::from(((r0 ^ (x0_2 as u16)) & (r1 ^ (x1_2 as u16))) & rem_mask);
            acc = vorrq_u8(acc, unsafe { sabd0_16b(p2, m2, tab_lo, tab_hi) });
            p2 = unsafe { p2.add(usize::from(POPCNT8[m2 & 0xFF]) + usize::from(POPCNT8[m2 >> 8])) };
        }
        if HAS_LEAF_LUT {
            let b0_16 = vreinterpretq_u8_u16(vdupq_n_u16(r0));
            let b1_16 = vreinterpretq_u8_u16(vdupq_n_u16(r1));
            acc = vorrq_u8(acc, unsafe {
                leaf_quad_16b(b0_16, b1_16, d0, lsh, c2s_vec)
            });
        }
        unsafe { write_rem_lt16(out_ptr.add(idx), acc, rem) };
        idx = k;
    }

    if idx == k {
        let c0 = (p0 as usize) - (streams[q0] as usize);
        if N_VEC == 3 {
            let mut counts = [0usize; 4];
            let c1 = (p1 as usize) - (streams[q1] as usize);
            let c2 = (p2 as usize) - (streams[q2] as usize);
            counts[q0] = c0;
            counts[q1] = c1;
            counts[q2] = c2;
            let missing = 6 - (q0 + q1 + q2);
            counts[missing] = k - (c0 + c1 + c2);
            return counts;
        }
        return solve_quad_counts_from_one(k, s_p0, s_p1, q0, c0);
    }

    let counts = super::quad_counts(plane0, plane1, idx);
    unsafe {
        super::merge_quad_tail_scalar(
            plane0, plane1, idx, k, vec_mask, leaf_c2s, streams, caps, counts, out_ptr,
        )
    }
}

#[target_feature(enable = "neon")]
#[inline]
#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn merge_quad_neon(
    plane0: &[u8],
    plane1: &[u8],
    k: usize,
    vec_mask: u8,
    leaf_c2s: [u8; 4],
    streams: [*const u8; 4],
    caps: [usize; 4],
    out_ptr: *mut u8,
) -> [usize; 4] {
    if vec_mask == 0x0F {
        return unsafe { merge_quad_4vec_neon(plane0, plane1, k, streams, caps, out_ptr) };
    }
    let has_leaf = u32::from_le_bytes(leaf_c2s) != 0;
    if vec_mask == 0 {
        if !has_leaf {
            unsafe { core::ptr::write_bytes(out_ptr, 0, k) };
            return super::quad_counts(plane0, plane1, k);
        }
        return unsafe { merge_quad_0vec_neon(plane0, plane1, k, leaf_c2s, out_ptr) };
    }
    let mut packed_q = 0u32;
    let mut n_vec = 0usize;
    for q in 0..4u32 {
        if ((vec_mask >> q) & 1) != 0 {
            packed_q |= q << (8 * n_vec);
            n_vec += 1;
        }
    }
    match (n_vec, has_leaf) {
        (1, false) => unsafe {
            merge_quad_nvec_neon::<1, false>(
                plane0, plane1, k, vec_mask, leaf_c2s, streams, caps, packed_q, out_ptr,
            )
        },
        (1, true) => unsafe {
            merge_quad_nvec_neon::<1, true>(
                plane0, plane1, k, vec_mask, leaf_c2s, streams, caps, packed_q, out_ptr,
            )
        },
        (2, false) => unsafe {
            merge_quad_nvec_neon::<2, false>(
                plane0, plane1, k, vec_mask, leaf_c2s, streams, caps, packed_q, out_ptr,
            )
        },
        (2, true) => unsafe {
            merge_quad_nvec_neon::<2, true>(
                plane0, plane1, k, vec_mask, leaf_c2s, streams, caps, packed_q, out_ptr,
            )
        },
        (3, false) => unsafe {
            merge_quad_nvec_neon::<3, false>(
                plane0, plane1, k, vec_mask, leaf_c2s, streams, caps, packed_q, out_ptr,
            )
        },
        (3, true) => unsafe {
            merge_quad_nvec_neon::<3, true>(
                plane0, plane1, k, vec_mask, leaf_c2s, streams, caps, packed_q, out_ptr,
            )
        },
        _ => unreachable!(),
    }
}

#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn quad_stratified64_neon(
    r_ptr: *const u8,
    o1: usize,
    o2: usize,
    o3: usize,
    piv_l: u8,
    piv_p: u8,
    piv_r: u8,
) -> [usize; 4] {
    let vpiv_l = vdupq_n_u8(piv_l);
    let vpiv_p = vdupq_n_u8(piv_p);
    let vpiv_r = vdupq_n_u8(piv_r);
    let zero = vdupq_n_u8(0);
    let (v0, v1, v2, v3) = unsafe {
        (
            vld1q_u8(r_ptr),
            vld1q_u8(r_ptr.add(o1)),
            vld1q_u8(r_ptr.add(o2)),
            vld1q_u8(r_ptr.add(o3)),
        )
    };
    let p0_0 = vcgeq_u8(v0, vpiv_p);
    let p0_1 = vcgeq_u8(v1, vpiv_p);
    let p0_2 = vcgeq_u8(v2, vpiv_p);
    let p0_3 = vcgeq_u8(v3, vpiv_p);

    let r0 = vcgeq_u8(v0, vpiv_r);
    let r1 = vcgeq_u8(v1, vpiv_r);
    let r2 = vcgeq_u8(v2, vpiv_r);
    let r3 = vcgeq_u8(v3, vpiv_r);

    let l0 = vbicq_u8(vcgeq_u8(v0, vpiv_l), p0_0);
    let l1 = vbicq_u8(vcgeq_u8(v1, vpiv_l), p0_1);
    let l2 = vbicq_u8(vcgeq_u8(v2, vpiv_l), p0_2);
    let l3 = vbicq_u8(vcgeq_u8(v3, vpiv_l), p0_3);

    let sp = vsubq_u8(vsubq_u8(vsubq_u8(vsubq_u8(zero, p0_0), p0_1), p0_2), p0_3);
    let sc3 = vsubq_u8(vsubq_u8(vsubq_u8(vsubq_u8(zero, r0), r1), r2), r3);
    let sc1 = vsubq_u8(vsubq_u8(vsubq_u8(vsubq_u8(zero, l0), l1), l2), l3);

    let s_r = vaddlvq_u16(vpaddlq_u8(sp)) as usize;
    let c3 = vaddlvq_u16(vpaddlq_u8(sc3)) as usize;
    let c1 = vaddlvq_u16(vpaddlq_u8(sc1)) as usize;
    [(64 - s_r) - c1, c1, s_r - c3, c3]
}

#[expect(clippy::inline_always, clippy::too_many_arguments)]
#[inline(always)]
unsafe fn masks64_quad_neon(
    v0: uint8x16_t,
    v1: uint8x16_t,
    v2: uint8x16_t,
    v3: uint8x16_t,
    vpiv_l: uint8x16_t,
    vpiv_p: uint8x16_t,
    vpiv_r: uint8x16_t,
    vweights: uint8x16_t,
) -> uint8x16_t {
    unsafe {
        let p0_0 = vcgeq_u8(v0, vpiv_p);
        let p0_1 = vcgeq_u8(v1, vpiv_p);
        let p0_2 = vcgeq_u8(v2, vpiv_p);
        let p0_3 = vcgeq_u8(v3, vpiv_p);

        let p1_0 = vbslq_u8(p0_0, vcgeq_u8(v0, vpiv_r), vcgeq_u8(v0, vpiv_l));
        let p1_1 = vbslq_u8(p0_1, vcgeq_u8(v1, vpiv_r), vcgeq_u8(v1, vpiv_l));
        let p1_2 = vbslq_u8(p0_2, vcgeq_u8(v2, vpiv_r), vcgeq_u8(v2, vpiv_l));
        let p1_3 = vbslq_u8(p0_3, vcgeq_u8(v3, vpiv_r), vcgeq_u8(v3, vpiv_l));

        let a0 = vpaddq_u8(vandq_u8(p0_0, vweights), vandq_u8(p0_1, vweights));
        let a1 = vpaddq_u8(vandq_u8(p0_2, vweights), vandq_u8(p0_3, vweights));
        let u0 = vpaddq_u8(a0, a1);

        let b0 = vpaddq_u8(vandq_u8(p1_0, vweights), vandq_u8(p1_1, vweights));
        let b1 = vpaddq_u8(vandq_u8(p1_2, vweights), vandq_u8(p1_3, vweights));
        let u1 = vpaddq_u8(b0, b1);

        vpaddq_u8(u0, u1)
    }
}

#[expect(clippy::inline_always)]
#[inline(always)]
unsafe fn compact16_p16_neon(
    vg: uint8x16_t,
    inv0: usize,
    inv1: usize,
    pc_ones_lo: usize,
    dst: *mut u8,
) {
    unsafe {
        let ri = vorrq_u8(
            vld1q_u8(P16REV_TAB_A.0[inv0].as_ptr()),
            vld1q_u8(P16REV_TAB_B0.0[inv1].as_ptr().add(8 - pc_ones_lo)),
        );
        vst1q_u8(dst, vqtbl1q_u8(vg, ri));
    }
}

#[expect(clippy::inline_always, clippy::too_many_arguments)]
#[inline(always)]
unsafe fn compact64_p16_neon(
    v0: uint8x16_t,
    v1: uint8x16_t,
    v2: uint8x16_t,
    v3: uint8x16_t,
    inv_word: u64,
    pcw: u64,
    pfx: u64,
    dst: *mut u8,
) {
    unsafe {
        compact16_p16_neon(
            v0,
            (inv_word & 0xFF) as usize,
            ((inv_word >> 8) & 0xFF) as usize,
            (pcw & 0xFF) as usize,
            dst,
        );
        compact16_p16_neon(
            v1,
            ((inv_word >> 16) & 0xFF) as usize,
            ((inv_word >> 24) & 0xFF) as usize,
            ((pcw >> 16) & 0xFF) as usize,
            dst.add(((pfx >> 8) & 0xFF) as usize),
        );
        compact16_p16_neon(
            v2,
            ((inv_word >> 32) & 0xFF) as usize,
            ((inv_word >> 40) & 0xFF) as usize,
            ((pcw >> 32) & 0xFF) as usize,
            dst.add(((pfx >> 24) & 0xFF) as usize),
        );
        compact16_p16_neon(
            v3,
            ((inv_word >> 48) & 0xFF) as usize,
            ((inv_word >> 56) & 0xFF) as usize,
            ((pcw >> 48) & 0xFF) as usize,
            dst.add(((pfx >> 40) & 0xFF) as usize),
        );
    }
}

#[target_feature(enable = "neon")]
#[inline(never)]
#[expect(clippy::too_many_arguments)]
unsafe fn part_quad_emit_neon<const N_EMIT: usize>(
    ranks: &[u8],
    piv_l: u8,
    piv_p: u8,
    piv_r: u8,
    plane0_out: &mut [u8],
    plane1_out: &mut [u8],
    packed_q: u32,
    out_ptrs: [*mut u8; 4],
) -> [usize; 4] {
    let len = ranks.len();
    let r_ptr = ranks.as_ptr();
    let p0_ptr = plane0_out.as_mut_ptr();
    let p1_ptr = plane1_out.as_mut_ptr();
    let vpiv_l = vdupq_n_u8(piv_l);
    let vpiv_p = vdupq_n_u8(piv_p);
    let vpiv_r = vdupq_n_u8(piv_r);
    let vweights = unsafe { vld1q_u8(BIT_WEIGHTS_16.as_ptr()) };
    let zero8 = vdup_n_u8(0);

    let q0 = (packed_q & 3) as usize;
    let q1 = ((packed_q >> 8) & 3) as usize;
    let q2 = ((packed_q >> 16) & 3) as usize;
    let q3 = ((packed_q >> 24) & 3) as usize;

    let base0 = if N_EMIT >= 1 {
        out_ptrs[q0]
    } else {
        core::ptr::null_mut()
    };
    let base1 = if N_EMIT >= 2 {
        out_ptrs[q1]
    } else {
        core::ptr::null_mut()
    };
    let base2 = if N_EMIT >= 3 {
        out_ptrs[q2]
    } else {
        core::ptr::null_mut()
    };
    let base3 = if N_EMIT >= 4 {
        out_ptrs[q3]
    } else {
        core::ptr::null_mut()
    };
    let mut dst0 = base0;
    let mut dst1 = base1;
    let mut dst2 = base2;
    let mut dst3 = base3;

    let x0_0 = if (q0 & 2) == 0 { !0u64 } else { 0u64 };
    let x1_0 = if (q0 & 1) == 0 { !0u64 } else { 0u64 };
    let vx0_0 = vdup_n_u8(x0_0 as u8);
    let vx1_0 = vdup_n_u8(x1_0 as u8);

    let x0_1 = if (q1 & 2) == 0 { !0u64 } else { 0u64 };
    let x1_1 = if (q1 & 1) == 0 { !0u64 } else { 0u64 };
    let vx0_1 = vdup_n_u8(x0_1 as u8);
    let vx1_1 = vdup_n_u8(x1_1 as u8);

    let x0_2 = if (q2 & 2) == 0 { !0u64 } else { 0u64 };
    let x1_2 = if (q2 & 1) == 0 { !0u64 } else { 0u64 };
    let vx0_2 = vdup_n_u8(x0_2 as u8);
    let vx1_2 = vdup_n_u8(x1_2 as u8);

    let x0_3 = if (q3 & 2) == 0 { !0u64 } else { 0u64 };
    let x1_3 = if (q3 & 1) == 0 { !0u64 } else { 0u64 };
    let vx0_3 = vdup_n_u8(x0_3 as u8);
    let vx1_3 = vdup_n_u8(x1_3 as u8);

    let mut s_p0 = 0usize;
    let mut s_p1 = 0usize;
    let mut s_3 = 0usize;
    let mut idx = 0usize;

    if N_EMIT == 0 {
        while idx + 64 <= len {
            let chunk_end = (idx + 64 * 4096).min(len & !63);
            let mut acc01 = vdupq_n_u16(0);
            let mut acc3 = vdupq_n_u16(0);
            while idx < chunk_end {
                let (v0, v1, v2, v3) = unsafe {
                    (
                        vld1q_u8(r_ptr.add(idx)),
                        vld1q_u8(r_ptr.add(idx + 16)),
                        vld1q_u8(r_ptr.add(idx + 32)),
                        vld1q_u8(r_ptr.add(idx + 48)),
                    )
                };
                let both =
                    unsafe { masks64_quad_neon(v0, v1, v2, v3, vpiv_l, vpiv_p, vpiv_r, vweights) };
                let b0_8 = vget_low_u8(both);
                let b1_8 = vget_high_u8(both);
                let off = idx >> 3;
                unsafe {
                    vst1_u8(p0_ptr.add(off), b0_8);
                    vst1_u8(p1_ptr.add(off), b1_8);
                }
                acc01 = vpadalq_u8(acc01, vcntq_u8(both));
                acc3 = vpadalq_u8(acc3, vcntq_u8(vcombine_u8(vand_u8(b0_8, b1_8), zero8)));
                idx += 64;
            }
            let (d0, d1) = unsafe { sum_u16x8_halves(acc01) };
            let (d3, _) = unsafe { sum_u16x8_halves(acc3) };
            s_p0 += d0;
            s_p1 += d1;
            s_3 += d3;
        }
    } else if idx + 64 <= len {
        let mut acc01 = vdupq_n_u16(0);
        let mut iter64 = 0usize;
        let (mut v0, mut v1, mut v2, mut v3) = unsafe {
            (
                vld1q_u8(r_ptr),
                vld1q_u8(r_ptr.add(16)),
                vld1q_u8(r_ptr.add(32)),
                vld1q_u8(r_ptr.add(48)),
            )
        };
        let mut both =
            unsafe { masks64_quad_neon(v0, v1, v2, v3, vpiv_l, vpiv_p, vpiv_r, vweights) };
        let b0_8 = vget_low_u8(both);
        let b1_8 = vget_high_u8(both);
        unsafe {
            vst1_u8(p0_ptr, b0_8);
            vst1_u8(p1_ptr, b1_8);
        }
        let u64s = vreinterpretq_u64_u8(both);
        let mut w0 = vgetq_lane_u64::<0>(u64s);
        let mut w1 = vgetq_lane_u64::<1>(u64s);

        let vm0 = vand_u8(veor_u8(b0_8, vx0_0), veor_u8(b1_8, vx1_0));
        let (mut pcw0, mut pcw1, mut pcw2, mut pcw3) = if N_EMIT == 1 {
            (
                vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(vm0))),
                0,
                0,
                0,
            )
        } else {
            let vm1 = vand_u8(veor_u8(b0_8, vx0_1), veor_u8(b1_8, vx1_1));
            let c01 = vreinterpretq_u64_u8(vcntq_u8(vcombine_u8(vm0, vm1)));
            let p0 = vgetq_lane_u64::<0>(c01);
            let p1 = vgetq_lane_u64::<1>(c01);
            if N_EMIT == 2 {
                (p0, p1, 0, 0)
            } else if N_EMIT == 3 {
                let vm2 = vand_u8(veor_u8(b0_8, vx0_2), veor_u8(b1_8, vx1_2));
                (
                    p0,
                    p1,
                    vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(vm2))),
                    0,
                )
            } else {
                let vm2 = vand_u8(veor_u8(b0_8, vx0_2), veor_u8(b1_8, vx1_2));
                let vm3 = vand_u8(veor_u8(b0_8, vx0_3), veor_u8(b1_8, vx1_3));
                let c23 = vreinterpretq_u64_u8(vcntq_u8(vcombine_u8(vm2, vm3)));
                (p0, p1, vgetq_lane_u64::<0>(c23), vgetq_lane_u64::<1>(c23))
            }
        };

        while idx + 128 <= len {
            if N_EMIT < 3 {
                acc01 = vpadalq_u8(acc01, vcntq_u8(both));
                iter64 += 1;
                if iter64 == 4096 {
                    let (d0, d1) = unsafe { sum_u16x8_halves(acc01) };
                    s_p0 += d0;
                    s_p1 += d1;
                    acc01 = vdupq_n_u16(0);
                    iter64 = 0;
                }
            }
            let next_idx = idx + 64;
            let (nv0, nv1, nv2, nv3) = unsafe {
                (
                    vld1q_u8(r_ptr.add(next_idx)),
                    vld1q_u8(r_ptr.add(next_idx + 16)),
                    vld1q_u8(r_ptr.add(next_idx + 32)),
                    vld1q_u8(r_ptr.add(next_idx + 48)),
                )
            };
            let nboth =
                unsafe { masks64_quad_neon(nv0, nv1, nv2, nv3, vpiv_l, vpiv_p, vpiv_r, vweights) };
            let nb0_8 = vget_low_u8(nboth);
            let nb1_8 = vget_high_u8(nboth);
            let noff = next_idx >> 3;
            unsafe {
                vst1_u8(p0_ptr.add(noff), nb0_8);
                vst1_u8(p1_ptr.add(noff), nb1_8);
            }
            let next_mask0 = vand_u8(veor_u8(nb0_8, vx0_0), veor_u8(nb1_8, vx1_0));
            let ncnt01 = if N_EMIT == 1 {
                vcombine_u8(vcnt_u8(next_mask0), zero8)
            } else {
                let next_mask1 = vand_u8(veor_u8(nb0_8, vx0_1), veor_u8(nb1_8, vx1_1));
                vcntq_u8(vcombine_u8(next_mask0, next_mask1))
            };
            let ncnt23 = if N_EMIT == 3 {
                vcombine_u8(
                    vcnt_u8(vand_u8(veor_u8(nb0_8, vx0_2), veor_u8(nb1_8, vx1_2))),
                    zero8,
                )
            } else if N_EMIT >= 4 {
                let next_mask2 = vand_u8(veor_u8(nb0_8, vx0_2), veor_u8(nb1_8, vx1_2));
                let next_mask3 = vand_u8(veor_u8(nb0_8, vx0_3), veor_u8(nb1_8, vx1_3));
                vcntq_u8(vcombine_u8(next_mask2, next_mask3))
            } else {
                vcombine_u8(zero8, zero8)
            };

            let m0 = (w0 ^ x0_0) & (w1 ^ x1_0);
            let pfx0 = pcw0.wrapping_mul(0x0101_0101_0101_0101);
            unsafe {
                compact64_p16_neon(v0, v1, v2, v3, !m0, pcw0, pfx0, dst0);
                dst0 = dst0.add((pfx0 >> 56) as usize);
            }
            if N_EMIT >= 2 {
                let m1 = (w0 ^ x0_1) & (w1 ^ x1_1);
                let pfx1 = pcw1.wrapping_mul(0x0101_0101_0101_0101);
                unsafe {
                    compact64_p16_neon(v0, v1, v2, v3, !m1, pcw1, pfx1, dst1);
                    dst1 = dst1.add((pfx1 >> 56) as usize);
                }
            }
            if N_EMIT >= 3 {
                let m2 = (w0 ^ x0_2) & (w1 ^ x1_2);
                let pfx2 = pcw2.wrapping_mul(0x0101_0101_0101_0101);
                unsafe {
                    compact64_p16_neon(v0, v1, v2, v3, !m2, pcw2, pfx2, dst2);
                    dst2 = dst2.add((pfx2 >> 56) as usize);
                }
            }
            if N_EMIT >= 4 {
                let m3 = (w0 ^ x0_3) & (w1 ^ x1_3);
                let pfx3 = pcw3.wrapping_mul(0x0101_0101_0101_0101);
                unsafe {
                    compact64_p16_neon(v0, v1, v2, v3, !m3, pcw3, pfx3, dst3);
                    dst3 = dst3.add((pfx3 >> 56) as usize);
                }
            }

            let nu64s = vreinterpretq_u64_u8(nboth);
            w0 = vgetq_lane_u64::<0>(nu64s);
            w1 = vgetq_lane_u64::<1>(nu64s);
            let nu01 = vreinterpretq_u64_u8(ncnt01);
            pcw0 = vgetq_lane_u64::<0>(nu01);
            if N_EMIT >= 2 {
                pcw1 = vgetq_lane_u64::<1>(nu01);
            }
            if N_EMIT >= 3 {
                let nu23 = vreinterpretq_u64_u8(ncnt23);
                pcw2 = vgetq_lane_u64::<0>(nu23);
                if N_EMIT >= 4 {
                    pcw3 = vgetq_lane_u64::<1>(nu23);
                }
            }
            v0 = nv0;
            v1 = nv1;
            v2 = nv2;
            v3 = nv3;
            both = nboth;
            idx += 64;
        }

        if N_EMIT < 3 {
            acc01 = vpadalq_u8(acc01, vcntq_u8(both));
            let (d0, d1) = unsafe { sum_u16x8_halves(acc01) };
            s_p0 += d0;
            s_p1 += d1;
        }
        let m0 = (w0 ^ x0_0) & (w1 ^ x1_0);
        let pfx0 = pcw0.wrapping_mul(0x0101_0101_0101_0101);
        unsafe {
            compact64_p16_neon(v0, v1, v2, v3, !m0, pcw0, pfx0, dst0);
            dst0 = dst0.add((pfx0 >> 56) as usize);
        }
        if N_EMIT >= 2 {
            let m1 = (w0 ^ x0_1) & (w1 ^ x1_1);
            let pfx1 = pcw1.wrapping_mul(0x0101_0101_0101_0101);
            unsafe {
                compact64_p16_neon(v0, v1, v2, v3, !m1, pcw1, pfx1, dst1);
                dst1 = dst1.add((pfx1 >> 56) as usize);
            }
        }
        if N_EMIT >= 3 {
            let m2 = (w0 ^ x0_2) & (w1 ^ x1_2);
            let pfx2 = pcw2.wrapping_mul(0x0101_0101_0101_0101);
            unsafe {
                compact64_p16_neon(v0, v1, v2, v3, !m2, pcw2, pfx2, dst2);
                dst2 = dst2.add((pfx2 >> 56) as usize);
            }
        }
        if N_EMIT >= 4 {
            let m3 = (w0 ^ x0_3) & (w1 ^ x1_3);
            let pfx3 = pcw3.wrapping_mul(0x0101_0101_0101_0101);
            unsafe {
                compact64_p16_neon(v0, v1, v2, v3, !m3, pcw3, pfx3, dst3);
                dst3 = dst3.add((pfx3 >> 56) as usize);
            }
        }
        idx += 64;
    }

    while idx + 16 <= len {
        let vg = unsafe { vld1q_u8(r_ptr.add(idx)) };
        let ge_p = vcgeq_u8(vg, vpiv_p);
        let p1_m = vbslq_u8(ge_p, vcgeq_u8(vg, vpiv_r), vcgeq_u8(vg, vpiv_l));
        let w_p0 = vandq_u8(ge_p, vweights);
        let w_p1 = vandq_u8(p1_m, vweights);
        let pair = vpaddq_u8(w_p0, w_p1);
        let quad = vpaddq_u8(pair, pair);
        let oct = vpaddq_u8(quad, quad);
        let u16s = vreinterpretq_u16_u8(oct);
        let m_p0 = vgetq_lane_u16::<0>(u16s);
        let m_p1 = vgetq_lane_u16::<1>(u16s);
        let off = idx >> 3;
        unsafe {
            p0_ptr.add(off).cast::<u16>().write_unaligned(m_p0.to_le());
            p1_ptr.add(off).cast::<u16>().write_unaligned(m_p1.to_le());
        }
        if N_EMIT < 3 {
            s_p0 += usize::from(POPCNT8[usize::from(m_p0 & 0xFF)])
                + usize::from(POPCNT8[usize::from(m_p0 >> 8)]);
            s_p1 += usize::from(POPCNT8[usize::from(m_p1 & 0xFF)])
                + usize::from(POPCNT8[usize::from(m_p1 >> 8)]);
            if N_EMIT == 0 {
                let m_3 = m_p0 & m_p1;
                s_3 += usize::from(POPCNT8[usize::from(m_3 & 0xFF)])
                    + usize::from(POPCNT8[usize::from(m_3 >> 8)]);
            }
        }
        if N_EMIT >= 1 {
            let m16 = (m_p0 ^ (x0_0 as u16)) & (m_p1 ^ (x1_0 as u16));
            let inv16 = !m16;
            let pc0 = usize::from(POPCNT8[usize::from(m16 & 0xFF)]);
            let pc1 = usize::from(POPCNT8[usize::from(m16 >> 8)]);
            unsafe {
                compact16_p16_neon(
                    vg,
                    usize::from(inv16 & 0xFF),
                    usize::from(inv16 >> 8),
                    pc0,
                    dst0,
                );
                dst0 = dst0.add(pc0 + pc1);
            }
        }
        if N_EMIT >= 2 {
            let m16 = (m_p0 ^ (x0_1 as u16)) & (m_p1 ^ (x1_1 as u16));
            let inv16 = !m16;
            let pc0 = usize::from(POPCNT8[usize::from(m16 & 0xFF)]);
            let pc1 = usize::from(POPCNT8[usize::from(m16 >> 8)]);
            unsafe {
                compact16_p16_neon(
                    vg,
                    usize::from(inv16 & 0xFF),
                    usize::from(inv16 >> 8),
                    pc0,
                    dst1,
                );
                dst1 = dst1.add(pc0 + pc1);
            }
        }
        if N_EMIT >= 3 {
            let m16 = (m_p0 ^ (x0_2 as u16)) & (m_p1 ^ (x1_2 as u16));
            let inv16 = !m16;
            let pc0 = usize::from(POPCNT8[usize::from(m16 & 0xFF)]);
            let pc1 = usize::from(POPCNT8[usize::from(m16 >> 8)]);
            unsafe {
                compact16_p16_neon(
                    vg,
                    usize::from(inv16 & 0xFF),
                    usize::from(inv16 >> 8),
                    pc0,
                    dst2,
                );
                dst2 = dst2.add(pc0 + pc1);
            }
        }
        if N_EMIT >= 4 {
            let m16 = (m_p0 ^ (x0_3 as u16)) & (m_p1 ^ (x1_3 as u16));
            let inv16 = !m16;
            let pc0 = usize::from(POPCNT8[usize::from(m16 & 0xFF)]);
            let pc1 = usize::from(POPCNT8[usize::from(m16 >> 8)]);
            unsafe {
                compact16_p16_neon(
                    vg,
                    usize::from(inv16 & 0xFF),
                    usize::from(inv16 >> 8),
                    pc0,
                    dst3,
                );
                dst3 = dst3.add(pc0 + pc1);
            }
        }
        idx += 16;
    }

    if idx < len {
        let base = idx;
        let mut b0_16 = 0u16;
        let mut b1_16 = 0u16;
        while idx < len {
            let r = unsafe { *r_ptr.add(idx) };
            let bit = 1u16 << (idx - base);
            let p0 = r >= piv_p;
            let p1 = if p0 { r >= piv_r } else { r >= piv_l };
            if p0 {
                b0_16 |= bit;
                s_p0 += 1;
            }
            if p1 {
                b1_16 |= bit;
                s_p1 += 1;
            }
            if p0 && p1 {
                s_3 += 1;
            }
            let q = (usize::from(p0) << 1) | usize::from(p1);
            if N_EMIT >= 1 && q == q0 {
                unsafe {
                    *dst0 = r;
                    dst0 = dst0.add(1);
                }
            } else if N_EMIT >= 2 && q == q1 {
                unsafe {
                    *dst1 = r;
                    dst1 = dst1.add(1);
                }
            } else if N_EMIT >= 3 && q == q2 {
                unsafe {
                    *dst2 = r;
                    dst2 = dst2.add(1);
                }
            } else if N_EMIT >= 4 && q == q3 {
                unsafe {
                    *dst3 = r;
                    dst3 = dst3.add(1);
                }
            }
            idx += 1;
        }
        let off = base >> 3;
        plane0_out[off] = b0_16 as u8;
        plane1_out[off] = b1_16 as u8;
        if len - base > 8 {
            plane0_out[off + 1] = (b0_16 >> 8) as u8;
            plane1_out[off + 1] = (b1_16 >> 8) as u8;
        }
    }

    if N_EMIT == 0 {
        return [len - (s_p0 + s_p1 - s_3), s_p1 - s_3, s_p0 - s_3, s_3];
    }
    let c0 = (dst0 as usize) - (base0 as usize);
    if N_EMIT == 4 {
        return [
            c0,
            (dst1 as usize) - (base1 as usize),
            (dst2 as usize) - (base2 as usize),
            (dst3 as usize) - (base3 as usize),
        ];
    }
    if N_EMIT == 3 {
        let mut counts = [0usize; 4];
        let c1 = (dst1 as usize) - (base1 as usize);
        let c2 = (dst2 as usize) - (base2 as usize);
        counts[q0] = c0;
        counts[q1] = c1;
        counts[q2] = c2;
        let missing = 6 - (q0 + q1 + q2);
        counts[missing] = len - (c0 + c1 + c2);
        return counts;
    }
    solve_quad_counts_from_one(len, s_p0, s_p1, q0, c0)
}

#[target_feature(enable = "neon")]
#[inline]
#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn part_quad_neon(
    ranks: &[u8],
    piv_l: u8,
    piv_p: u8,
    piv_r: u8,
    plane0_out: &mut [u8],
    plane1_out: &mut [u8],
    emit_mask: u8,
    out_ptrs: [*mut u8; 4],
) -> [usize; 4] {
    let mut packed_q = 0u32;
    let mut n_emit = 0usize;
    for q in 0..4u32 {
        if ((emit_mask >> q) & 1) != 0 {
            packed_q |= q << (n_emit * 8);
            n_emit += 1;
        }
    }
    match n_emit {
        0 => unsafe {
            part_quad_emit_neon::<0>(
                ranks, piv_l, piv_p, piv_r, plane0_out, plane1_out, packed_q, out_ptrs,
            )
        },
        1 => unsafe {
            part_quad_emit_neon::<1>(
                ranks, piv_l, piv_p, piv_r, plane0_out, plane1_out, packed_q, out_ptrs,
            )
        },
        2 => unsafe {
            part_quad_emit_neon::<2>(
                ranks, piv_l, piv_p, piv_r, plane0_out, plane1_out, packed_q, out_ptrs,
            )
        },
        3 => unsafe {
            part_quad_emit_neon::<3>(
                ranks, piv_l, piv_p, piv_r, plane0_out, plane1_out, packed_q, out_ptrs,
            )
        },
        4 => unsafe {
            part_quad_emit_neon::<4>(
                ranks, piv_l, piv_p, piv_r, plane0_out, plane1_out, packed_q, out_ptrs,
            )
        },
        _ => unreachable!(),
    }
}
