// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! NEON encode helpers: LUT mapping, partitioning, bitmap packing, and popcount.

use core::arch::aarch64::uint8x8_t;
use core::arch::aarch64::uint8x16_t;
use core::arch::aarch64::uint8x16x2_t;
use core::arch::aarch64::vaddlvq_u16;
use core::arch::aarch64::vaddq_u8;
use core::arch::aarch64::vaddq_u16;
use core::arch::aarch64::vaddv_u8;
use core::arch::aarch64::vaddw_u8;
use core::arch::aarch64::vand_u8;
use core::arch::aarch64::vandq_u8;
use core::arch::aarch64::vbicq_u8;
use core::arch::aarch64::vceq_u8;
use core::arch::aarch64::vceqq_u8;
use core::arch::aarch64::vcgeq_u8;
use core::arch::aarch64::vcnt_u8;
use core::arch::aarch64::vcntq_u8;
use core::arch::aarch64::vdupq_n_u8;
use core::arch::aarch64::vdupq_n_u16;
use core::arch::aarch64::veorq_u8;
use core::arch::aarch64::vget_high_u8;
use core::arch::aarch64::vget_lane_u64;
use core::arch::aarch64::vget_low_u8;
use core::arch::aarch64::vgetq_lane_u16;
use core::arch::aarch64::vld1_u8;
use core::arch::aarch64::vld1q_u8;
use core::arch::aarch64::vmaxq_u8;
use core::arch::aarch64::vmaxvq_u8;
use core::arch::aarch64::vmvn_u8;
use core::arch::aarch64::vorrq_u8;
use core::arch::aarch64::vpadalq_u8;
use core::arch::aarch64::vpaddlq_u8;
use core::arch::aarch64::vpaddq_u8;
use core::arch::aarch64::vqtbl1q_u8;
use core::arch::aarch64::vqtbl2q_u8;
use core::arch::aarch64::vqtbl4q_u8;
use core::arch::aarch64::vqtbx4q_u8;
use core::arch::aarch64::vreinterpret_u64_u8;
use core::arch::aarch64::vreinterpretq_u16_u8;
use core::arch::aarch64::vshrq_n_u8;
use core::arch::aarch64::vst1_u8;
use core::arch::aarch64::vst1q_u8;
use core::arch::aarch64::vsubq_u8;
use core::arch::aarch64::vtbl1_u8;
use core::arch::aarch64::vtstq_u8;

use super::BIT_WEIGHTS_16;
use super::P16_COMPACT_A;
use super::P16_COMPACT_B0;
use super::load_lut64_neon;
use super::lut256_lookup_16;

use super::super::POPCNT8;
use super::super::tables::COMPRESS_LEFT_TAB;
use super::super::tables::COMPRESS_RIGHT_TAB;
use super::super::tables::P16REV_TABA;
use super::super::tables::P16REV_TABB0;

/// Rank of bit `pos` in `bm`, excluding the bit itself. Counts the whole vectors below `pos` with
/// [`popcount_bits_neon`], then masks the vector holding `pos` instead of counting its bytes one
/// by one.
///
/// # Safety
/// The CPU must support NEON. `bm` must hold the whole 16-byte vector containing bit `pos`, and
/// `pos < 524_288` (the `u16` lane counters' limit).
#[inline]
pub(in crate::simd) unsafe fn rank_before_neon(bm: &[u8], pos: usize) -> usize {
    let full = pos & !127;
    let head = if full == 0 {
        0
    } else {
        // SAFETY: the caller's contract covers `full < pos` bits.
        unsafe { popcount_bits_neon(bm, full) }
    };
    let mask = (1u128 << (pos % 128)) - 1;
    head + (u128::from_le_bytes(bm.as_chunks::<16>().0[pos / 128]) & mask).count_ones() as usize
}

/// 64B/iter NEON popcount (`pivco-huffman/src/prims/neon.h:53-89`).
///
/// Accumulates into 8 `u16` lanes (safe up to `8 * 65,535 = 524,280` bits, guarded by the caller)
/// and horizontally widens into `u32` via `vaddlvq_u16`.
#[target_feature(enable = "neon")]
pub(in crate::simd) unsafe fn popcount_bits_neon(bm: &[u8], k: usize) -> usize {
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

/// Packs 64 `0/1` bytes into one `u64` bitmask using 4x16B pairwise reduction.
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::simd) unsafe fn pack_64_bytes01_neon(chunk64: &[u8]) -> u64 {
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
pub(in crate::simd) unsafe fn map_bytes_lut_neon<const CHECK_FF: bool>(
    src: &[u8],
    lut: &[u8; 256],
    dp: *mut u8,
) -> bool {
    let len = src.len();
    let lp = lut.as_ptr();
    // SAFETY: `lut` holds 256 bytes (`4 * 64`).
    let (t0, t1, t2, t3) = unsafe {
        (
            load_lut64_neon(lp),
            load_lut64_neon(lp.add(64)),
            load_lut64_neon(lp.add(128)),
            load_lut64_neon(lp.add(192)),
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

#[target_feature(enable = "neon")]
#[inline]
unsafe fn map_lut_loop_neon<const CHECK_FF: bool>(
    sp: *const u8,
    dp: *mut u8,
    len: usize,
    mut map: impl FnMut(uint8x16_t) -> uint8x16_t,
) -> (usize, uint8x16_t) {
    let mut err = vdupq_n_u8(0);
    let mut idx = 0usize;
    while idx + 64 <= len {
        // SAFETY: `idx + 64 <= len`.
        unsafe {
            let m0 = map(vld1q_u8(sp.add(idx)));
            let m1 = map(vld1q_u8(sp.add(idx + 16)));
            let m2 = map(vld1q_u8(sp.add(idx + 32)));
            let m3 = map(vld1q_u8(sp.add(idx + 48)));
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
            let m0 = map(vld1q_u8(sp.add(idx)));
            if CHECK_FF {
                err = vmaxq_u8(err, m0);
            }
            vst1q_u8(dp.add(idx), m0);
        }
        idx += 16;
    }
    (idx, err)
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
pub(in crate::simd) unsafe fn map_bytes_lut_bounded_neon<const CHECK_FF: bool>(
    src: &[u8],
    lut: &[u8; 256],
    max_sym: u8,
    dp: *mut u8,
) -> bool {
    let len = src.len();
    let lp = lut.as_ptr();
    let sp = src.as_ptr();
    // SAFETY: `lut` holds 256 bytes.
    let t0 = unsafe { load_lut64_neon(lp) };

    let (mut idx, err) = if max_sym < 64 {
        let vff = vdupq_n_u8(0xFF);
        unsafe {
            map_lut_loop_neon::<CHECK_FF>(sp, dp, len, |v| {
                if CHECK_FF {
                    vqtbx4q_u8(vff, t0, v)
                } else {
                    vqtbl4q_u8(t0, v)
                }
            })
        }
    } else if max_sym < 128 {
        // SAFETY: `lut` holds 256 bytes.
        let t1 = unsafe { load_lut64_neon(lp.add(64)) };
        let s64 = vdupq_n_u8(64);
        let s128 = vdupq_n_u8(128);
        unsafe {
            map_lut_loop_neon::<CHECK_FF>(sp, dp, len, |v| {
                let base = vorrq_u8(vqtbl4q_u8(t0, v), vqtbl4q_u8(t1, vsubq_u8(v, s64)));
                if CHECK_FF {
                    vorrq_u8(base, vcgeq_u8(v, s128))
                } else {
                    base
                }
            })
        }
    } else {
        debug_assert!(max_sym < 192);
        // SAFETY: `lut` holds 256 bytes.
        let (t1, t2) = unsafe { (load_lut64_neon(lp.add(64)), load_lut64_neon(lp.add(128))) };
        let s64 = vdupq_n_u8(64);
        let s128 = vdupq_n_u8(128);
        let s192 = vdupq_n_u8(192);
        unsafe {
            map_lut_loop_neon::<CHECK_FF>(sp, dp, len, |v| {
                let lo = vorrq_u8(vqtbl4q_u8(t0, v), vqtbl4q_u8(t1, vsubq_u8(v, s64)));
                let hi = vqtbl4q_u8(t2, veorq_u8(v, s128));
                if CHECK_FF {
                    vorrq_u8(lo, vorrq_u8(hi, vcgeq_u8(v, s192)))
                } else {
                    vorrq_u8(lo, hi)
                }
            })
        }
    };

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
pub(in crate::simd) unsafe fn all_bytes_eq_neon(bytes: &[u8], expected: u8) -> bool {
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
pub(in crate::simd) unsafe fn find_first_unseen_neon(
    bytes: &[u8],
    seen_bits: &[u8; 32],
) -> Option<usize> {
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
pub(in crate::simd) unsafe fn pack_eq_bytes_neon(
    src: &[u8],
    target_sym: u8,
    bm_out: &mut [u8],
) -> usize {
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
pub(in crate::simd) unsafe fn build_bitmap_ge_neon(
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
pub(in crate::simd) unsafe fn partition_one_side_neon<const KEEP_RIGHT: bool>(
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
/// Both outputs must hold `ranks.len() + 8` bytes. The 64-wide loop runs only when both hold
/// `ranks.len() + 64`; shorter outputs and the last `16..64` ranks use 2x8-wide `vtbl1_u8`.
#[target_feature(enable = "neon")]
pub(in crate::simd) unsafe fn partition_ranks_neon(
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

/// Counts a verified zero/one alphabet without dependent indexed counter updates.
/// Returns false with counts untouched if any other symbol occurs.
///
/// # Safety
/// NEON must be available.
#[target_feature(enable = "neon")]
pub(in crate::simd) unsafe fn accumulate_boolean(bytes: &[u8], counts: &mut [u64; 256]) -> bool {
    let mut ones = 0u64;
    for chunk in bytes.chunks(16 * 1024) {
        let mut sum = vdupq_n_u16(0);
        let (blocks, tail) = chunk.as_chunks::<64>();
        for block in blocks {
            // SAFETY: Each block contains four complete 16-byte vectors.
            let [a, b, c, d] = unsafe {
                let p = block.as_ptr();
                [
                    vld1q_u8(p),
                    vld1q_u8(p.add(16)),
                    vld1q_u8(p.add(32)),
                    vld1q_u8(p.add(48)),
                ]
            };
            if vmaxvq_u8(vorrq_u8(vorrq_u8(a, b), vorrq_u8(c, d))) > 1 {
                return false;
            }
            // Each byte sum is at most four; each widened lane is at most 2048
            // after at most 256 iterations, so neither accumulation can overflow.
            sum = vpadalq_u8(sum, vaddq_u8(vaddq_u8(a, b), vaddq_u8(c, d)));
        }
        ones += u64::from(vaddlvq_u16(sum));
        for &b in tail {
            if b > 1 {
                return false;
            }
            ones += u64::from(b);
        }
    }
    counts[0] = counts[0].saturating_add(bytes.len() as u64 - ones);
    counts[1] = counts[1].saturating_add(ones);
    true
}
