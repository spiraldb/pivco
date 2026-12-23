// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! NEON 32-lane static byte-rANS decode, encode, and byte-histogram kernels.

use core::arch::aarch64::int32x4_t;
use core::arch::aarch64::uint8x8_t;
use core::arch::aarch64::uint8x16_t;
use core::arch::aarch64::uint32x4_t;
use core::arch::aarch64::vaddlvq_u16;
use core::arch::aarch64::vaddq_u8;
use core::arch::aarch64::vaddq_u32;
use core::arch::aarch64::vandq_u8;
use core::arch::aarch64::vandq_u32;
use core::arch::aarch64::vbslq_u32;
use core::arch::aarch64::vceqq_u8;
use core::arch::aarch64::vcgeq_u32;
use core::arch::aarch64::vcltq_u32;
use core::arch::aarch64::vcnt_u8;
use core::arch::aarch64::vcntq_u8;
use core::arch::aarch64::vcombine_u8;
use core::arch::aarch64::vcombine_u32;
use core::arch::aarch64::vdup_n_u8;
use core::arch::aarch64::vdupq_n_u8;
use core::arch::aarch64::vdupq_n_u32;
use core::arch::aarch64::veorq_u8;
use core::arch::aarch64::vextq_u16;
use core::arch::aarch64::vextq_u32;
use core::arch::aarch64::vget_lane_u64;
use core::arch::aarch64::vget_low_s32;
use core::arch::aarch64::vget_low_u8;
use core::arch::aarch64::vget_low_u32;
use core::arch::aarch64::vgetq_lane_u64;
use core::arch::aarch64::vld1_dup_u32;
use core::arch::aarch64::vld1_lane_u32;
use core::arch::aarch64::vld1_u8;
use core::arch::aarch64::vld1q_u8;
use core::arch::aarch64::vld1q_u16;
use core::arch::aarch64::vld1q_u32;
use core::arch::aarch64::vmlaq_u32;
use core::arch::aarch64::vmlsq_u32;
use core::arch::aarch64::vmovl_high_s32;
use core::arch::aarch64::vmovl_s32;
use core::arch::aarch64::vmull_high_u32;
use core::arch::aarch64::vmull_u32;
use core::arch::aarch64::vorrq_u32;
use core::arch::aarch64::vpaddlq_u8;
use core::arch::aarch64::vpaddq_u8;
use core::arch::aarch64::vqtbl1q_u8;
use core::arch::aarch64::vreinterpret_u64_u8;
use core::arch::aarch64::vreinterpretq_s32_u32;
use core::arch::aarch64::vreinterpretq_s32_u64;
use core::arch::aarch64::vreinterpretq_u8_u16;
use core::arch::aarch64::vreinterpretq_u8_u32;
use core::arch::aarch64::vreinterpretq_u16_u32;
use core::arch::aarch64::vreinterpretq_u32_u8;
use core::arch::aarch64::vreinterpretq_u32_u64;
use core::arch::aarch64::vreinterpretq_u64_u32;
use core::arch::aarch64::vrev64q_u16;
use core::arch::aarch64::vrev64q_u32;
use core::arch::aarch64::vshlq_n_u32;
use core::arch::aarch64::vshlq_u32;
use core::arch::aarch64::vshlq_u64;
use core::arch::aarch64::vshrq_n_u32;
use core::arch::aarch64::vst1_u8;
use core::arch::aarch64::vst1q_u8;
use core::arch::aarch64::vst1q_u32;
use core::arch::aarch64::vsubq_u8;
use core::arch::aarch64::vtrn1q_u32;
use core::arch::aarch64::vtrn2q_u32;
use core::arch::aarch64::vuzp1q_u8;
use core::arch::aarch64::vuzp1q_u16;
use core::arch::aarch64::vuzp1q_u32;
use core::arch::aarch64::vzip1q_u64;
use core::arch::aarch64::vzip2q_u64;

use super::super::arch::RansEncSlot16;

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
    let shifts = vreinterpretq_s32_u32(vandq_u32(need, vdupq_n_u32(16)));
    vorrq_u32(vshlq_u32(next, shifts), words32)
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
pub(in crate::simd) unsafe fn decode_byte_rans_neon(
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
                .wrapping_mul(0x0101_0101_0101_0101);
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
pub(in crate::simd) unsafe fn encode_byte_rans_neon(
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
pub(in crate::simd) unsafe fn reverse_copy_u16_le_neon(words_rev: &[u16], dst_bytes: *mut u8) {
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
pub(in crate::simd) unsafe fn count_pop01238_bytes_neon(bytes: &[u8], flip: u8) -> [usize; 5] {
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
        let round_len = (len - pos).min(120 * 32) & !31;
        let stop = pos + round_len;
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
