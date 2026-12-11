// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Portable SIMD (`aarch64` NEON) and scalar kernels for PIVCO++ v3 wavelet-tree
//! splitting, merging, flat-subtree packing/unpacking, bitmap popcount, and
//! RRR-15 class-header packing/unpacking.

use alloc::vec::Vec;

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[allow(clippy::wildcard_imports)]
use core::arch::aarch64::*;

/// 8-bit popcount lookup table.
pub(crate) static POPCNT8: [u8; 256] = build_popcnt8();

const fn build_popcnt8() -> [u8; 256] {
    let mut tab = [0u8; 256];
    let mut mask = 0usize;
    while mask < 256 {
        tab[mask] = (mask as u8).count_ones() as u8;
        mask += 1;
    }
    tab
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[repr(align(16))]
struct AlignedI8Table([[i8; 16]; 256]);

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[repr(align(16))]
struct AlignedU8x8Table([[u8; 8]; 256]);

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
static G_MERGE_SHUF0: AlignedI8Table = build_merge_shuf0();
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
static G_MERGE_SHUF1: AlignedI8Table = build_merge_shuf1();
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
static G_SPLIT_LEFT_SHUF: AlignedU8x8Table = build_split_left_shuf();
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
static G_SPLIT_RIGHT_SHUF: AlignedU8x8Table = build_split_right_shuf();

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
const fn build_split_left_shuf() -> AlignedU8x8Table {
    let mut tab = [[0u8; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut k = 0usize;
        let mut bit = 0usize;
        while bit < 8 {
            if ((mask >> bit) & 1) == 0 {
                tab[mask][k] = bit as u8;
                k += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    AlignedU8x8Table(tab)
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
const fn build_split_right_shuf() -> AlignedU8x8Table {
    let mut tab = [[0u8; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut k = 0usize;
        let mut bit = 0usize;
        while bit < 8 {
            if ((mask >> bit) & 1) != 0 {
                tab[mask][k] = bit as u8;
                k += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    AlignedU8x8Table(tab)
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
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

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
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

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
static IDENTITY64: [u8; 64] = {
    let mut arr = [0u8; 64];
    let mut idx = 0usize;
    while idx < 64 {
        arr[idx] = idx as u8;
        idx += 1;
    }
    arr
};

/// 4-way unrolled byte histogram (breaks store-to-load forwarding stalls on repeated bytes).
#[inline]
#[must_use]
pub(crate) fn histogram_u8_4way(data: &[u8]) -> [u64; 256] {
    let mut h0 = [0u64; 256];
    let mut h1 = [0u64; 256];
    let mut h2 = [0u64; 256];
    let mut h3 = [0u64; 256];
    let (chunks, rem) = data.as_chunks::<8>();
    for chunk in chunks {
        h0[usize::from(chunk[0])] += 1;
        h1[usize::from(chunk[1])] += 1;
        h2[usize::from(chunk[2])] += 1;
        h3[usize::from(chunk[3])] += 1;
        h0[usize::from(chunk[4])] += 1;
        h1[usize::from(chunk[5])] += 1;
        h2[usize::from(chunk[6])] += 1;
        h3[usize::from(chunk[7])] += 1;
    }
    for &byte in rem {
        h0[usize::from(byte)] += 1;
    }
    for i in 0..256 {
        h0[i] += h1[i] + h2[i] + h3[i];
    }
    h0
}

// ============================================================================
// Portable Scalar Implementations (used on non-aarch64 and cross-checked in tests)
// ============================================================================

#[cfg(any(
    not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )),
    test
))]
#[inline]
pub(crate) fn popcount_bits_scalar(bm: &[u8], k: usize) -> usize {
    if k == 0 {
        return 0;
    }
    let full_bytes = k >> 3;
    let partial_bits = k & 7;
    let mut sum = 0usize;
    let (chunks, rem_bytes) = bm[..full_bytes].as_chunks::<8>();
    for &chunk in chunks {
        sum += u64::from_le_bytes(chunk).count_ones() as usize;
    }
    for &byte in rem_bytes {
        sum += usize::from(POPCNT8[usize::from(byte)]);
    }
    if partial_bits > 0 {
        let mask = (1u8 << partial_bits) - 1;
        sum += usize::from(POPCNT8[usize::from(bm[full_bytes] & mask)]);
    }
    sum
}

#[cfg(any(
    not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )),
    test
))]
#[inline]
pub(crate) fn split_syms_scalar(
    syms: &[u8],
    sym_code_aligned: &[u16; 256],
    shift: usize,
    left_out: &mut [u8],
    right_out: &mut [u8],
    bm_words: &mut [u64],
) -> (usize, usize) {
    let n = syms.len();
    let n_words = n.div_ceil(64);
    bm_words[..n_words].fill(0);
    let mut lc = 0usize;
    let mut rc = 0usize;
    for (idx, &sym) in syms.iter().enumerate() {
        let bit = usize::from((sym_code_aligned[usize::from(sym)] >> shift) & 1);
        if bit != 0 {
            right_out[rc] = sym;
            rc += 1;
            bm_words[idx >> 6] |= 1u64 << (idx & 63);
        } else {
            left_out[lc] = sym;
            lc += 1;
        }
    }
    (lc, rc)
}

#[cfg(any(
    not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )),
    test
))]
#[inline]
pub(crate) fn merge_vec_vec_scalar(bm: &[u8], k: usize, left: &[u8], right: &[u8], out: &mut [u8]) {
    let mut lc = 0usize;
    let mut rc = 0usize;
    for idx in 0..k {
        let bit = (bm[idx >> 3] >> (idx & 7)) & 1;
        if bit != 0 {
            out[idx] = right[rc];
            rc += 1;
        } else {
            out[idx] = left[lc];
            lc += 1;
        }
    }
}

#[cfg(any(
    not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )),
    test
))]
#[inline]
pub(crate) fn merge_cst_side_scalar<const INVERT: bool>(
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    vec: &[u8],
    out: &mut [u8],
) {
    let mut vc = 0usize;
    for idx in 0..k {
        let raw_bit = (bm[idx >> 3] >> (idx & 7)) & 1;
        let take_vec = if INVERT { raw_bit == 0 } else { raw_bit != 0 };
        if take_vec {
            out[idx] = vec[vc];
            vc += 1;
        } else {
            out[idx] = cst_sym;
        }
    }
}

#[cfg(any(
    not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )),
    test
))]
#[inline]
pub(crate) fn merge_cst_cst_scalar(
    bm: &[u8],
    k: usize,
    left_sym: u8,
    right_sym: u8,
    out: &mut [u8],
) {
    for idx in 0..k {
        let bit = (bm[idx >> 3] >> (idx & 7)) & 1;
        out[idx] = if bit != 0 { right_sym } else { left_sym };
    }
}

/// Decodes a single symbol at `pos` from a flat-subtree bit-packed stream of `depth` bits/symbol.
#[inline]
#[must_use]
pub(crate) fn decode_flat_at(packed: &[u8], depth: usize, pos: usize, c2s: &[u8; 64]) -> u8 {
    let bit_pos = pos * depth;
    let byte_idx = bit_pos >> 3;
    let bit_off = bit_pos & 7;
    let mut val = u32::from(packed[byte_idx]);
    if bit_off + depth > 8 && byte_idx + 1 < packed.len() {
        val |= u32::from(packed[byte_idx + 1]) << 8;
    }
    let code = ((val >> bit_off) & ((1u32 << depth) - 1)) as usize;
    c2s[code]
}

#[inline]
fn unpack_flat_tail_scalar(
    depth: usize,
    mut idx: usize,
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    while idx < len {
        out[idx] = decode_flat_at(packed, depth, idx, c2s);
        idx += 1;
    }
}

#[cfg(any(
    not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )),
    test
))]
#[inline]
pub(crate) fn unpack_flat_scalar(
    depth: u8,
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    unpack_flat_tail_scalar(usize::from(depth), 0, len, packed, c2s, out);
}

#[cfg(any(
    not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )),
    test
))]
#[inline]
pub(crate) fn unpack_classes_bp_scalar(w: u32, src: &[u8], n: usize, out: &mut [u8]) {
    let width = w as usize;
    let mask = (1u64 << w) - 1;
    let mut bit_pos = 0usize;
    for dst in &mut out[..n] {
        let byte_pos = bit_pos >> 3;
        let shift = bit_pos & 7;
        let mut val = u64::from(src[byte_pos]);
        if shift + width > 8 && byte_pos + 1 < src.len() {
            val |= u64::from(src[byte_pos + 1]) << 8;
        }
        *dst = ((val >> shift) & mask) as u8;
        bit_pos += width;
    }
}

#[cfg(any(
    not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )),
    test
))]
#[inline]
pub(crate) fn widen_u8_to_u32_scalar(src: &[u8], dst: &mut [u32]) {
    for (out, &val) in dst[..src.len()].iter_mut().zip(src.iter()) {
        *out = u32::from(val);
    }
}

// ============================================================================
// AArch64 NEON Implementations
// ============================================================================

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
pub(crate) fn split_syms(
    syms: &[u8],
    sym_code_aligned: &[u16; 256],
    shift: usize,
    left_out: &mut [u8],
    right_out: &mut [u8],
    bm_words: &mut [u64],
) -> (usize, usize) {
    let n = syms.len();
    debug_assert!(left_out.len() >= n + 8);
    debug_assert!(right_out.len() >= n + 8);
    debug_assert!(bm_words.len() >= n.div_ceil(64));

    let sp = syms.as_ptr();
    let lp = left_out.as_mut_ptr();
    let rp = right_out.as_mut_ptr();
    let ca = sym_code_aligned.as_ptr();
    let bm_bytes = bm_words.as_mut_ptr().cast::<u8>();

    let mut lc = 0usize;
    let mut rc = 0usize;
    let mut idx = 0usize;

    // SAFETY: `left_out` and `right_out` have at least `n + 8` bytes so 8-byte NEON
    // compress-stores at `lc` and `rc` stay in-bounds; `bm_words` has at least `ceil(n/64)` words.
    unsafe {
        let full_8 = n & !7;
        while idx < full_8 {
            let m8 = usize::from((*ca.add(usize::from(*sp.add(idx))) >> shift) & 1)
                | (usize::from((*ca.add(usize::from(*sp.add(idx + 1))) >> shift) & 1) << 1)
                | (usize::from((*ca.add(usize::from(*sp.add(idx + 2))) >> shift) & 1) << 2)
                | (usize::from((*ca.add(usize::from(*sp.add(idx + 3))) >> shift) & 1) << 3)
                | (usize::from((*ca.add(usize::from(*sp.add(idx + 4))) >> shift) & 1) << 4)
                | (usize::from((*ca.add(usize::from(*sp.add(idx + 5))) >> shift) & 1) << 5)
                | (usize::from((*ca.add(usize::from(*sp.add(idx + 6))) >> shift) & 1) << 6)
                | (usize::from((*ca.add(usize::from(*sp.add(idx + 7))) >> shift) & 1) << 7);

            *bm_bytes.add(idx >> 3) = m8 as u8;
            let v = vld1_u8(sp.add(idx));
            let sl = vld1_u8(G_SPLIT_LEFT_SHUF.0.get_unchecked(m8).as_ptr());
            let sr = vld1_u8(G_SPLIT_RIGHT_SHUF.0.get_unchecked(m8).as_ptr());
            vst1_u8(lp.add(lc), vtbl1_u8(v, sl));
            vst1_u8(rp.add(rc), vtbl1_u8(v, sr));
            let pop = usize::from(*POPCNT8.get_unchecked(m8));
            lc += 8 - pop;
            rc += pop;
            idx += 8;
        }
        if idx < n {
            let mut m8 = 0u8;
            let mut bit_idx = 0u32;
            while idx < n {
                let sym = *sp.add(idx);
                let bit = usize::from((*ca.add(usize::from(sym)) >> shift) & 1);
                *lp.add(lc) = sym;
                *rp.add(rc) = sym;
                lc += 1 - bit;
                rc += bit;
                m8 |= (bit as u8) << bit_idx;
                idx += 1;
                bit_idx += 1;
            }
            *bm_bytes.add(full_8 >> 3) = m8;
        }
        let used_bytes = n.div_ceil(8);
        let n_words = n.div_ceil(64);
        let total_word_bytes = n_words * 8;
        for bi in used_bytes..total_word_bytes {
            *bm_bytes.add(bi) = 0;
        }
    }
    (lc, rc)
}

#[cfg(not(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
)))]
#[inline]
pub(crate) fn split_syms(
    syms: &[u8],
    sym_code_aligned: &[u16; 256],
    shift: usize,
    left_out: &mut [u8],
    right_out: &mut [u8],
    bm_words: &mut [u64],
) -> (usize, usize) {
    split_syms_scalar(syms, sym_code_aligned, shift, left_out, right_out, bm_words)
}

/// Popcount of the first `k` bits of `bm`.
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
#[must_use]
pub(crate) fn popcount_bits(bm: &[u8], k: usize) -> usize {
    if k == 0 {
        return 0;
    }
    let full_bytes = k >> 3;
    let partial_bits = k & 7;
    let bm_ptr = bm.as_ptr();
    let mut pos = 0usize;
    let mut sum = 0usize;

    if full_bytes >= 16 {
        // SAFETY: `pos + 64 <= full_bytes <= bm.len()` and `pos + 16 <= full_bytes <= bm.len()`.
        unsafe {
            let mut acc_vec = vdupq_n_u16(0);
            while pos + 64 <= full_bytes {
                let v0 = vld1q_u8(bm_ptr.add(pos));
                let v1 = vld1q_u8(bm_ptr.add(pos + 16));
                let v2 = vld1q_u8(bm_ptr.add(pos + 32));
                let v3 = vld1q_u8(bm_ptr.add(pos + 48));
                let s01 = vaddq_u8(vcntq_u8(v0), vcntq_u8(v1));
                let s23 = vaddq_u8(vcntq_u8(v2), vcntq_u8(v3));
                acc_vec = vaddq_u16(acc_vec, vpaddlq_u8(vaddq_u8(s01, s23)));
                pos += 64;
            }
            while pos + 16 <= full_bytes {
                let v0 = vld1q_u8(bm_ptr.add(pos));
                acc_vec = vaddq_u16(acc_vec, vpaddlq_u8(vcntq_u8(v0)));
                pos += 16;
            }
            sum = vaddlvq_u16(acc_vec) as usize;
        }
    }
    while pos + 8 <= full_bytes {
        // SAFETY: `pos + 8 <= full_bytes <= bm.len()`.
        let word = u64::from_le(unsafe { bm_ptr.add(pos).cast::<u64>().read_unaligned() });
        sum += word.count_ones() as usize;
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

#[cfg(not(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
)))]
#[inline]
#[must_use]
pub(crate) fn popcount_bits(bm: &[u8], k: usize) -> usize {
    popcount_bits_scalar(bm, k)
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
unsafe fn merge_neon_16b(dest: *mut u8, l_ptr: *const u8, r_ptr: *const u8, mask16: usize) {
    unsafe {
        let shuf0 = vld1q_s8(G_MERGE_SHUF0.0[mask16 & 0xFF].as_ptr());
        let shuf1 = vld1q_s8(G_MERGE_SHUF1.0[(mask16 >> 8) & 0xFF].as_ptr());
        let shuf = vreinterpretq_u8_s8(vabdq_s8(shuf0, shuf1));
        let src = uint8x16x2_t(vld1q_u8(r_ptr), vld1q_u8(l_ptr));
        vst1q_u8(dest, vqtbl2q_u8(src, shuf));
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
#[allow(clippy::too_many_arguments)]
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

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
unsafe fn merge_neon_8b_lo(dest: *mut u8, l_ptr: *const u8, r_ptr: *const u8, m8: usize) {
    unsafe {
        let shuf0 = vld1q_s8(G_MERGE_SHUF0.0[m8 & 0xFF].as_ptr());
        let shuf1 = vld1q_s8(G_MERGE_SHUF1.0[0].as_ptr());
        let shuf = vreinterpretq_u8_s8(vabdq_s8(shuf0, shuf1));
        let zero8 = vdup_n_u8(0);
        let src = uint8x16x2_t(
            vcombine_u8(vld1_u8(r_ptr), zero8),
            vcombine_u8(vld1_u8(l_ptr), zero8),
        );
        vst1_u8(dest, vget_low_u8(vqtbl2q_u8(src, shuf)));
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
pub(crate) fn merge_vec_vec(
    bm: &[u8],
    k: usize,
    left: &[u8],
    left_cap: usize,
    right: &[u8],
    right_cap: usize,
    out: &mut [u8],
) {
    let l_base = left.as_ptr();
    let r_base = right.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let bm_ptr = bm.as_ptr();
    let mut lc = 0usize;
    let mut rc = 0usize;
    let mut idx = 0usize;

    // SAFETY: Every vector load/store is guarded by explicit capacity bounds (`left_cap`,
    // `right_cap`, `bm.len()`, and `k <= out.len()`).
    unsafe {
        if idx + 64 <= k && bm.len() >= 8 {
            let mut mask = bm_ptr.cast::<u64>().read_unaligned().to_le();
            let mut pfx = vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(vld1_u8(bm_ptr))))
                .wrapping_mul(0x0101_0101_0101_0101);

            while idx + 128 <= k && ((idx + 64) >> 3) + 8 <= bm.len() {
                let p3 = (pfx >> 56) as usize;
                if lc + (64 - p3) + 16 > left_cap || rc + p3 + 16 > right_cap {
                    break;
                }
                let next_bm = bm_ptr.add((idx + 64) >> 3);
                let next_mask = next_bm.cast::<u64>().read_unaligned().to_le();
                let next_pfx = vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(vld1_u8(next_bm))))
                    .wrapping_mul(0x0101_0101_0101_0101);

                merge_vec_vec_neon_64b(out_ptr, l_base, r_base, idx, lc, rc, mask, pfx);
                rc += p3;
                lc += 64 - p3;
                idx += 64;
                mask = next_mask;
                pfx = next_pfx;
            }
            let p3 = (pfx >> 56) as usize;
            if idx + 64 <= k && lc + (64 - p3) + 16 <= left_cap && rc + p3 + 16 <= right_cap {
                merge_vec_vec_neon_64b(out_ptr, l_base, r_base, idx, lc, rc, mask, pfx);
                rc += p3;
                lc += 64 - p3;
                idx += 64;
            }
        }

        while idx + 16 <= k && lc + 16 <= left_cap && rc + 16 <= right_cap {
            let m16 = usize::from(bm_ptr.add(idx >> 3).cast::<u16>().read_unaligned().to_le());
            merge_neon_16b(out_ptr.add(idx), l_base.add(lc), r_base.add(rc), m16);
            let pop = usize::from(POPCNT8[m16 & 0xFF]) + usize::from(POPCNT8[m16 >> 8]);
            rc += pop;
            lc += 16 - pop;
            idx += 16;
        }
        if idx + 8 <= k && lc + 8 <= left_cap && rc + 8 <= right_cap {
            let m8 = usize::from(bm[idx >> 3]);
            merge_neon_8b_lo(out_ptr.add(idx), l_base.add(lc), r_base.add(rc), m8);
            let pop = usize::from(POPCNT8[m8]);
            rc += pop;
            lc += 8 - pop;
            idx += 8;
        }
        while idx < k {
            let bit = (bm[idx >> 3] >> (idx & 7)) & 1;
            if bit != 0 {
                *out_ptr.add(idx) = *r_base.add(rc);
                rc += 1;
            } else {
                *out_ptr.add(idx) = *l_base.add(lc);
                lc += 1;
            }
            idx += 1;
        }
    }
}

#[cfg(not(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
)))]
#[inline]
pub(crate) fn merge_vec_vec(
    bm: &[u8],
    k: usize,
    left: &[u8],
    _left_cap: usize,
    right: &[u8],
    _right_cap: usize,
    out: &mut [u8],
) {
    merge_vec_vec_scalar(bm, k, left, right, out);
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
unsafe fn merge_cst_16b(dst: *mut u8, v_ptr: *const u8, cst_vec: uint8x16_t, mask16: usize) {
    unsafe {
        let s0 = vld1q_s8(G_MERGE_SHUF0.0[mask16 & 0xFF].as_ptr());
        let s1 = vld1q_s8(G_MERGE_SHUF1.0[(mask16 >> 8) & 0xFF].as_ptr());
        let sh = vreinterpretq_u8_s8(vabdq_s8(s0, s1));
        let src = uint8x16x2_t(vld1q_u8(v_ptr), cst_vec);
        vst1q_u8(dst, vqtbl2q_u8(src, sh));
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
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

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
unsafe fn merge_cst_8b_lo(dst: *mut u8, v_ptr: *const u8, cst_vec: uint8x16_t, m8: usize) {
    unsafe {
        let s0 = vld1q_s8(G_MERGE_SHUF0.0[m8 & 0xFF].as_ptr());
        let s1 = vld1q_s8(G_MERGE_SHUF1.0[0].as_ptr());
        let sh = vreinterpretq_u8_s8(vabdq_s8(s0, s1));
        let src = uint8x16x2_t(vcombine_u8(vld1_u8(v_ptr), vdup_n_u8(0)), cst_vec);
        vst1_u8(dst, vget_low_u8(vqtbl2q_u8(src, sh)));
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
pub(crate) fn merge_cst_side<const INVERT: bool>(
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    vec: &[u8],
    vec_cap: usize,
    out: &mut [u8],
) {
    let v_base = vec.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let bm_ptr = bm.as_ptr();
    let mut vc = 0usize;
    let mut idx = 0usize;

    // SAFETY: Every vector load/store is guarded by `vec_cap`, `bm.len()`, and `k <= out.len()`.
    unsafe {
        let cst_vec = vdupq_n_u8(cst_sym);
        while idx + 64 <= k && (idx >> 3) + 8 <= bm.len() {
            let raw_mask = bm_ptr.add(idx >> 3).cast::<u64>().read_unaligned().to_le();
            let mask = if INVERT { !raw_mask } else { raw_mask };
            if mask == 0 {
                vst1q_u8(out_ptr.add(idx), cst_vec);
                vst1q_u8(out_ptr.add(idx + 16), cst_vec);
                vst1q_u8(out_ptr.add(idx + 32), cst_vec);
                vst1q_u8(out_ptr.add(idx + 48), cst_vec);
                idx += 64;
                continue;
            }
            let bm_vec = vld1_u8(bm_ptr.add(idx >> 3));
            let pop_vec = vcnt_u8(if INVERT { vmvn_u8(bm_vec) } else { bm_vec });
            let pfx = vget_lane_u64::<0>(vreinterpret_u64_u8(pop_vec))
                .wrapping_mul(0x0101_0101_0101_0101);
            let p3 = (pfx >> 56) as usize;
            if vc + p3 + 16 > vec_cap {
                break;
            }
            merge_cst_neon_64b(out_ptr, v_base, cst_vec, idx, vc, mask, pfx);
            vc += p3;
            idx += 64;
        }
        while idx + 16 <= k && vc + 16 <= vec_cap {
            let raw_m16 = bm_ptr.add(idx >> 3).cast::<u16>().read_unaligned().to_le();
            let m16 = usize::from(if INVERT { !raw_m16 } else { raw_m16 });
            merge_cst_16b(out_ptr.add(idx), v_base.add(vc), cst_vec, m16);
            vc += usize::from(POPCNT8[m16 & 0xFF]) + usize::from(POPCNT8[m16 >> 8]);
            idx += 16;
        }
        if idx + 8 <= k && vc + 8 <= vec_cap {
            let raw_m8 = bm[idx >> 3];
            let m8 = usize::from(if INVERT { !raw_m8 } else { raw_m8 });
            merge_cst_8b_lo(out_ptr.add(idx), v_base.add(vc), cst_vec, m8);
            vc += usize::from(POPCNT8[m8]);
            idx += 8;
        }
        while idx < k {
            let raw_bit = (bm[idx >> 3] >> (idx & 7)) & 1;
            let take_vec = if INVERT { raw_bit == 0 } else { raw_bit != 0 };
            if take_vec {
                *out_ptr.add(idx) = *v_base.add(vc);
                vc += 1;
            } else {
                *out_ptr.add(idx) = cst_sym;
            }
            idx += 1;
        }
    }
}

#[cfg(not(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
)))]
#[inline]
pub(crate) fn merge_cst_side<const INVERT: bool>(
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    vec: &[u8],
    _vec_cap: usize,
    out: &mut [u8],
) {
    merge_cst_side_scalar::<INVERT>(bm, k, cst_sym, vec, out);
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
pub(crate) fn merge_cst_cst(bm: &[u8], k: usize, left_sym: u8, right_sym: u8, out: &mut [u8]) {
    static DUP_TAB: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    static SHIFT_TAB: [i8; 16] = [0, -1, -2, -3, -4, -5, -6, -7, 0, -1, -2, -3, -4, -5, -6, -7];

    let bm_ptr = bm.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut pos = 0usize;

    // SAFETY: `pos + 16 <= k` implies `(pos >> 3) + 2 <= bm.len()` and `pos + 16 <= out.len()`.
    unsafe {
        let lr_word = u16::from(left_sym) | (u16::from(right_sym) << 8);
        let c2s_vec = vreinterpretq_u8_u16(vdupq_n_u16(lr_word));
        let dup_vec = vld1q_u8(DUP_TAB.as_ptr());
        let shift_vec = vld1q_s8(SHIFT_TAB.as_ptr());
        let one_vec = vdupq_n_u8(1);

        while pos + 16 <= k {
            let bm_word = bm_ptr.add(pos >> 3).cast::<u16>().read_unaligned().to_le();
            let bm_lo = vreinterpretq_u8_u16(vsetq_lane_u16::<0>(bm_word, vdupq_n_u16(0)));
            let dup = vqtbl1q_u8(bm_lo, dup_vec);
            let idx = vandq_u8(vshlq_u8(dup, shift_vec), one_vec);
            vst1q_u8(out_ptr.add(pos), vqtbl1q_u8(c2s_vec, idx));
            pos += 16;
        }
        if pos + 8 <= k {
            let bm_vec = vdup_n_u8(bm[pos >> 3]);
            let dup = vtbl1_u8(bm_vec, vget_low_u8(dup_vec));
            let idx = vand_u8(vshl_u8(dup, vget_low_s8(shift_vec)), vget_low_u8(one_vec));
            vst1_u8(out_ptr.add(pos), vtbl1_u8(vget_low_u8(c2s_vec), idx));
            pos += 8;
        }
        while pos < k {
            let bit = (bm[pos >> 3] >> (pos & 7)) & 1;
            *out_ptr.add(pos) = if bit != 0 { right_sym } else { left_sym };
            pos += 1;
        }
    }
}

#[cfg(not(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
)))]
#[inline]
pub(crate) fn merge_cst_cst(bm: &[u8], k: usize, left_sym: u8, right_sym: u8, out: &mut [u8]) {
    merge_cst_cst_scalar(bm, k, left_sym, right_sym, out);
}

// ============================================================================
// Flat-Subtree Unpack (D = 2..=6)
// ============================================================================

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
unsafe fn flat_d2_unpack_16(bm_ptr: *const u8) -> uint8x16_t {
    static DUP_TAB: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
    static SHIFT_TAB: [i8; 16] = [0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6];
    unsafe {
        let packed = bm_ptr.cast::<u32>().read_unaligned().to_le();
        let bm_lo = vreinterpretq_u8_u32(vsetq_lane_u32::<0>(packed, vdupq_n_u32(0)));
        let dup = vqtbl1q_u8(bm_lo, vld1q_u8(DUP_TAB.as_ptr()));
        vandq_u8(
            vshlq_u8(dup, vld1q_s8(SHIFT_TAB.as_ptr())),
            vdupq_n_u8(0x03),
        )
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
unsafe fn unpack_flat_d2_neon(len: usize, packed: &[u8], c2s: &[u8; 64], out: &mut [u8]) {
    static TH_IDX: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
    let mut idx = 0usize;
    let p_ptr = packed.as_ptr();
    let out_ptr = out.as_mut_ptr();

    unsafe {
        if len >= 64 {
            let word = u32::from_le_bytes([c2s[0], c2s[1], c2s[2], c2s[3]]);
            let tab_lo = vreinterpretq_u8_u32(vdupq_n_u32(word));
            let tab_hi = vqtbl1q_u8(tab_lo, vld1q_u8(TH_IDX.as_ptr()));
            let m0f = vdupq_n_u8(0x0F);
            while idx + 64 <= len {
                let vec = vld1q_u8(p_ptr.add(idx >> 2));
                let lo = vandq_u8(vec, m0f);
                let hi = vshrq_n_u8::<4>(vec);
                let quad = uint8x16x4_t(
                    vqtbl1q_u8(tab_lo, lo),
                    vqtbl1q_u8(tab_hi, lo),
                    vqtbl1q_u8(tab_lo, hi),
                    vqtbl1q_u8(tab_hi, hi),
                );
                vst4q_u8(out_ptr.add(idx), quad);
                idx += 64;
            }
        }
        let c2s_vec = vld1q_u8(c2s.as_ptr());
        while idx + 16 <= len {
            let codes = flat_d2_unpack_16(p_ptr.add(idx >> 2));
            vst1q_u8(out_ptr.add(idx), vqtbl1q_u8(c2s_vec, codes));
            idx += 16;
        }
    }
    unpack_flat_tail_scalar(2, idx, len, packed, c2s, out);
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
unsafe fn flat_d3_unpack_safe(bm_ptr: *const u8) -> uint8x8_t {
    static SHUF_TAB: [u8; 16] = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 2, 1, 2, 1, 2];
    static SHIFT_TAB: [i16; 8] = [0, -3, -6, -9, -12, -7, -10, -13];
    unsafe {
        let mut bm_lo = vdupq_n_u8(0);
        bm_lo = vsetq_lane_u8::<0>(*bm_ptr, bm_lo);
        bm_lo = vsetq_lane_u8::<1>(*bm_ptr.add(1), bm_lo);
        bm_lo = vsetq_lane_u8::<2>(*bm_ptr.add(2), bm_lo);
        let shuffled = vqtbl1q_u8(bm_lo, vld1q_u8(SHUF_TAB.as_ptr()));
        let shifted = vshlq_u16(
            vreinterpretq_u16_u8(shuffled),
            vld1q_s16(SHIFT_TAB.as_ptr()),
        );
        vmovn_u16(vandq_u16(shifted, vdupq_n_u16(0x07)))
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
unsafe fn unpack_flat_d3_neon(len: usize, packed: &[u8], c2s: &[u8; 64], out: &mut [u8]) {
    unsafe {
        let c2s8 = vld1_u8(c2s.as_ptr());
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
            let shuf = vld1q_u8(PAIR6_SHUF.as_ptr());
            let hshift = vld1q_s16(HSHIFT6.as_ptr());
            let bshr = vld1q_s8(BSHR6.as_ptr());
            while idx + 32 <= len && byte_pos + 16 <= packed.len() {
                let raw = vld1q_u8(p_ptr.add(byte_pos));
                let words = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, shuf)), hshift);
                let pair6 = vshlq_u8(vreinterpretq_u8_u16(words), bshr);
                let pair_out = uint8x16x2_t(
                    vqtbl1q_u8(c2s16, vandq_u8(pair6, m7)),
                    vqtbl2q_u8(c2s32, vshrq_n_u8::<3>(pair6)),
                );
                vst2q_u8(out_ptr.add(idx), pair_out);
                idx += 32;
                byte_pos += 12;
            }
        }
        while idx + 8 <= len {
            let codes = flat_d3_unpack_safe(p_ptr.add((idx * 3) >> 3));
            vst1_u8(out_ptr.add(idx), vtbl1_u8(c2s8, codes));
            idx += 8;
        }
        unpack_flat_tail_scalar(3, idx, len, packed, c2s, out);
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
unsafe fn unpack_flat_d4_neon(len: usize, packed: &[u8], c2s: &[u8; 64], out: &mut [u8]) {
    static DUP_TAB: [u8; 16] = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7];
    static SHIFT_TAB: [i8; 16] = [0, -4, 0, -4, 0, -4, 0, -4, 0, -4, 0, -4, 0, -4, 0, -4];
    unsafe {
        let tab = vld1q_u8(c2s.as_ptr());
        let m0f = vdupq_n_u8(0x0F);
        let p_ptr = packed.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let mut idx = 0usize;

        while idx + 32 <= len {
            let vec = vld1q_u8(p_ptr.add(idx >> 1));
            let lo = vqtbl1q_u8(tab, vandq_u8(vec, m0f));
            let hi = vqtbl1q_u8(tab, vshrq_n_u8::<4>(vec));
            vst1q_u8(out_ptr.add(idx), vzip1q_u8(lo, hi));
            vst1q_u8(out_ptr.add(idx + 16), vzip2q_u8(lo, hi));
            idx += 32;
        }
        while idx + 16 <= len {
            let raw = p_ptr.add(idx >> 1).cast::<u64>().read_unaligned().to_le();
            let bm_lo = vreinterpretq_u8_u64(vsetq_lane_u64::<0>(raw, vdupq_n_u64(0)));
            let dup = vqtbl1q_u8(bm_lo, vld1q_u8(DUP_TAB.as_ptr()));
            let codes = vandq_u8(vshlq_u8(dup, vld1q_s8(SHIFT_TAB.as_ptr())), m0f);
            vst1q_u8(out_ptr.add(idx), vqtbl1q_u8(tab, codes));
            idx += 16;
        }
        unpack_flat_tail_scalar(4, idx, len, packed, c2s, out);
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
unsafe fn flat_d5_unpack_safe(bm_ptr: *const u8) -> uint8x8_t {
    static SHUF_TAB: [u8; 16] = [0, 1, 0, 1, 0, 1, 1, 2, 2, 3, 2, 3, 3, 4, 3, 4];
    static SHIFT_TAB: [i16; 8] = [0, -5, -10, -7, -4, -9, -6, -11];
    unsafe {
        let mut bm_lo = vdupq_n_u8(0);
        bm_lo = vsetq_lane_u8::<0>(*bm_ptr, bm_lo);
        bm_lo = vsetq_lane_u8::<1>(*bm_ptr.add(1), bm_lo);
        bm_lo = vsetq_lane_u8::<2>(*bm_ptr.add(2), bm_lo);
        bm_lo = vsetq_lane_u8::<3>(*bm_ptr.add(3), bm_lo);
        bm_lo = vsetq_lane_u8::<4>(*bm_ptr.add(4), bm_lo);
        let shuffled = vqtbl1q_u8(bm_lo, vld1q_u8(SHUF_TAB.as_ptr()));
        let shifted = vshlq_u16(
            vreinterpretq_u16_u8(shuffled),
            vld1q_s16(SHIFT_TAB.as_ptr()),
        );
        vmovn_u16(vandq_u16(shifted, vdupq_n_u16(0x1F)))
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
unsafe fn unpack_flat_d5_neon(len: usize, packed: &[u8], c2s: &[u8; 64], out: &mut [u8]) {
    unsafe {
        let c2s_vec = uint8x16x2_t(vld1q_u8(c2s.as_ptr()), vld1q_u8(c2s.as_ptr().add(16)));
        let p_ptr = packed.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let mut idx = 0usize;
        let mut byte_pos = 0usize;

        if len >= 16 && packed.len() >= 16 {
            static PAIR_SHUF: [u8; 16] = [0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9];
            static HSHIFT: [i16; 8] = [3, 1, -1, -3, 3, 1, -1, -3];
            static BSHR: [i8; 16] = [-3, 0, -3, 0, -3, 0, -3, 0, -3, 0, -3, 0, -3, 0, -3, 0];
            let shuf = vld1q_u8(PAIR_SHUF.as_ptr());
            let hshift = vld1q_s16(HSHIFT.as_ptr());
            let bshr = vld1q_s8(BSHR.as_ptr());
            let m31 = vdupq_n_u8(0x1F);
            while idx + 16 <= len && byte_pos + 16 <= packed.len() {
                let raw = vld1q_u8(p_ptr.add(byte_pos));
                let words = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, shuf)), hshift);
                let codes = vandq_u8(vshlq_u8(vreinterpretq_u8_u16(words), bshr), m31);
                vst1q_u8(out_ptr.add(idx), vqtbl2q_u8(c2s_vec, codes));
                idx += 16;
                byte_pos += 10;
            }
        }
        while idx + 8 <= len {
            let codes = flat_d5_unpack_safe(p_ptr.add((idx * 5) >> 3));
            vst1_u8(out_ptr.add(idx), vqtbl2_u8(c2s_vec, codes));
            idx += 8;
        }
        unpack_flat_tail_scalar(5, idx, len, packed, c2s, out);
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
unsafe fn flat_d6_unpack_safe(bm_ptr: *const u8) -> uint8x8_t {
    static SHUF_TAB: [u8; 16] = [0, 1, 0, 1, 1, 2, 1, 2, 3, 4, 3, 4, 4, 5, 4, 5];
    static SHIFT_TAB: [i16; 8] = [0, -6, -4, -10, 0, -6, -4, -10];
    unsafe {
        let mut bm_lo = vdupq_n_u8(0);
        bm_lo = vsetq_lane_u8::<0>(*bm_ptr, bm_lo);
        bm_lo = vsetq_lane_u8::<1>(*bm_ptr.add(1), bm_lo);
        bm_lo = vsetq_lane_u8::<2>(*bm_ptr.add(2), bm_lo);
        bm_lo = vsetq_lane_u8::<3>(*bm_ptr.add(3), bm_lo);
        bm_lo = vsetq_lane_u8::<4>(*bm_ptr.add(4), bm_lo);
        bm_lo = vsetq_lane_u8::<5>(*bm_ptr.add(5), bm_lo);
        let shuffled = vqtbl1q_u8(bm_lo, vld1q_u8(SHUF_TAB.as_ptr()));
        let shifted = vshlq_u16(
            vreinterpretq_u16_u8(shuffled),
            vld1q_s16(SHIFT_TAB.as_ptr()),
        );
        vmovn_u16(vandq_u16(shifted, vdupq_n_u16(0x3F)))
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
unsafe fn unpack_flat_d6_neon(len: usize, packed: &[u8], c2s: &[u8; 64], out: &mut [u8]) {
    unsafe {
        let c2s_vec = uint8x16x4_t(
            vld1q_u8(c2s.as_ptr()),
            vld1q_u8(c2s.as_ptr().add(16)),
            vld1q_u8(c2s.as_ptr().add(32)),
            vld1q_u8(c2s.as_ptr().add(48)),
        );
        let p_ptr = packed.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let mut idx = 0usize;
        let mut byte_pos = 0usize;

        if len >= 16 && packed.len() >= 16 {
            static PAIR_SHUF: [u8; 16] = [0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11];
            static HSHIFT: [i16; 8] = [2, -2, 2, -2, 2, -2, 2, -2];
            static BSHR: [i8; 16] = [-2, 0, -2, 0, -2, 0, -2, 0, -2, 0, -2, 0, -2, 0, -2, 0];
            let shuf = vld1q_u8(PAIR_SHUF.as_ptr());
            let hshift = vld1q_s16(HSHIFT.as_ptr());
            let bshr = vld1q_s8(BSHR.as_ptr());
            let m63 = vdupq_n_u8(0x3F);
            while idx + 16 <= len && byte_pos + 16 <= packed.len() {
                let raw = vld1q_u8(p_ptr.add(byte_pos));
                let words = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, shuf)), hshift);
                let codes = vandq_u8(vshlq_u8(vreinterpretq_u8_u16(words), bshr), m63);
                vst1q_u8(out_ptr.add(idx), vqtbl4q_u8(c2s_vec, codes));
                idx += 16;
                byte_pos += 12;
            }
        }
        while idx + 8 <= len {
            let codes = flat_d6_unpack_safe(p_ptr.add((idx * 6) >> 3));
            vst1_u8(out_ptr.add(idx), vqtbl4_u8(c2s_vec, codes));
            idx += 8;
        }
        unpack_flat_tail_scalar(6, idx, len, packed, c2s, out);
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
pub(crate) fn unpack_flat(depth: u8, len: usize, packed: &[u8], c2s: &[u8; 64], out: &mut [u8]) {
    // SAFETY: Caller guarantees `packed.len() >= ceil(len * depth / 8)` and `out.len() >= len`.
    unsafe {
        match depth {
            2 => unpack_flat_d2_neon(len, packed, c2s, out),
            3 => unpack_flat_d3_neon(len, packed, c2s, out),
            4 => unpack_flat_d4_neon(len, packed, c2s, out),
            5 => unpack_flat_d5_neon(len, packed, c2s, out),
            6 => unpack_flat_d6_neon(len, packed, c2s, out),
            _ => unpack_flat_tail_scalar(usize::from(depth), 0, len, packed, c2s, out),
        }
    }
}

#[cfg(not(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
)))]
#[inline]
pub(crate) fn unpack_flat(depth: u8, len: usize, packed: &[u8], c2s: &[u8; 64], out: &mut [u8]) {
    unpack_flat_scalar(depth, len, packed, c2s, out);
}

// ============================================================================
// Flat-Subtree Pack (D = 2..=6)
// ============================================================================

#[inline]
pub(crate) fn pack_flat_codes(depth: u8, syms: &[u8], sym_code: &[u16; 256], out: &mut Vec<u8>) {
    let n = syms.len();
    if n == 0 {
        return;
    }
    let out_bytes = (n * usize::from(depth)).div_ceil(8);
    let old_len = out.len();
    out.reserve(out_bytes + 8);
    let sp = syms.as_ptr();
    let cp = sym_code.as_ptr();

    // SAFETY: `out` has reserved at least `out_bytes + 8` additional bytes; all reads from `sp`
    // are `< n` and all indices into `cp` are `u8` (`0..=255`).
    match depth {
        2 => unsafe {
            let mut dst = out.as_mut_ptr().add(old_len);
            let mut i = 0usize;
            while i + 4 <= n {
                let c0 = (*cp.add(usize::from(*sp.add(i))) & 3) as u8;
                let c1 = (*cp.add(usize::from(*sp.add(i + 1))) & 3) as u8;
                let c2 = (*cp.add(usize::from(*sp.add(i + 2))) & 3) as u8;
                let c3 = (*cp.add(usize::from(*sp.add(i + 3))) & 3) as u8;
                *dst = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
                dst = dst.add(1);
                i += 4;
            }
            if i < n {
                let mut byte = 0u8;
                let mut sh = 0u32;
                while i < n {
                    byte |= ((*cp.add(usize::from(*sp.add(i))) & 3) as u8) << sh;
                    sh += 2;
                    i += 1;
                }
                *dst = byte;
            }
            out.set_len(old_len + out_bytes);
        },
        3 => unsafe {
            let mut dst = out.as_mut_ptr().add(old_len);
            let mut i = 0usize;
            while i + 8 <= n {
                let val = u32::from(*cp.add(usize::from(*sp.add(i))) & 7)
                    | (u32::from(*cp.add(usize::from(*sp.add(i + 1))) & 7) << 3)
                    | (u32::from(*cp.add(usize::from(*sp.add(i + 2))) & 7) << 6)
                    | (u32::from(*cp.add(usize::from(*sp.add(i + 3))) & 7) << 9)
                    | (u32::from(*cp.add(usize::from(*sp.add(i + 4))) & 7) << 12)
                    | (u32::from(*cp.add(usize::from(*sp.add(i + 5))) & 7) << 15)
                    | (u32::from(*cp.add(usize::from(*sp.add(i + 6))) & 7) << 18)
                    | (u32::from(*cp.add(usize::from(*sp.add(i + 7))) & 7) << 21);
                *dst = val as u8;
                *dst.add(1) = (val >> 8) as u8;
                *dst.add(2) = (val >> 16) as u8;
                dst = dst.add(3);
                i += 8;
            }
            if i < n {
                let mut val = 0u32;
                let mut sh = 0u32;
                while i < n {
                    val |= u32::from(*cp.add(usize::from(*sp.add(i))) & 7) << sh;
                    sh += 3;
                    i += 1;
                }
                let rem_b = (sh as usize).div_ceil(8);
                let bytes = val.to_le_bytes();
                for k in 0..rem_b {
                    *dst.add(k) = bytes[k];
                }
            }
            out.set_len(old_len + out_bytes);
        },
        4 => unsafe {
            let mut dst = out.as_mut_ptr().add(old_len);
            let mut i = 0usize;
            while i + 8 <= n {
                let word = u32::from(*cp.add(usize::from(*sp.add(i))) & 15)
                    | (u32::from(*cp.add(usize::from(*sp.add(i + 1))) & 15) << 4)
                    | (u32::from(*cp.add(usize::from(*sp.add(i + 2))) & 15) << 8)
                    | (u32::from(*cp.add(usize::from(*sp.add(i + 3))) & 15) << 12)
                    | (u32::from(*cp.add(usize::from(*sp.add(i + 4))) & 15) << 16)
                    | (u32::from(*cp.add(usize::from(*sp.add(i + 5))) & 15) << 20)
                    | (u32::from(*cp.add(usize::from(*sp.add(i + 6))) & 15) << 24)
                    | (u32::from(*cp.add(usize::from(*sp.add(i + 7))) & 15) << 28);
                let bytes = word.to_le_bytes();
                *dst = bytes[0];
                *dst.add(1) = bytes[1];
                *dst.add(2) = bytes[2];
                *dst.add(3) = bytes[3];
                dst = dst.add(4);
                i += 8;
            }
            while i + 2 <= n {
                let c0 = (*cp.add(usize::from(*sp.add(i))) & 15) as u8;
                let c1 = (*cp.add(usize::from(*sp.add(i + 1))) & 15) as u8;
                *dst = c0 | (c1 << 4);
                dst = dst.add(1);
                i += 2;
            }
            if i < n {
                *dst = (*cp.add(usize::from(*sp.add(i))) & 15) as u8;
            }
            out.set_len(old_len + out_bytes);
        },
        5 => unsafe {
            let mut dst = out.as_mut_ptr().add(old_len);
            let mut i = 0usize;
            while i + 8 <= n {
                let val = u64::from(*cp.add(usize::from(*sp.add(i))) & 31)
                    | (u64::from(*cp.add(usize::from(*sp.add(i + 1))) & 31) << 5)
                    | (u64::from(*cp.add(usize::from(*sp.add(i + 2))) & 31) << 10)
                    | (u64::from(*cp.add(usize::from(*sp.add(i + 3))) & 31) << 15)
                    | (u64::from(*cp.add(usize::from(*sp.add(i + 4))) & 31) << 20)
                    | (u64::from(*cp.add(usize::from(*sp.add(i + 5))) & 31) << 25)
                    | (u64::from(*cp.add(usize::from(*sp.add(i + 6))) & 31) << 30)
                    | (u64::from(*cp.add(usize::from(*sp.add(i + 7))) & 31) << 35);
                let bytes = val.to_le_bytes();
                *dst = bytes[0];
                *dst.add(1) = bytes[1];
                *dst.add(2) = bytes[2];
                *dst.add(3) = bytes[3];
                *dst.add(4) = bytes[4];
                dst = dst.add(5);
                i += 8;
            }
            if i < n {
                let mut val = 0u64;
                let mut sh = 0u32;
                while i < n {
                    val |= u64::from(*cp.add(usize::from(*sp.add(i))) & 31) << sh;
                    sh += 5;
                    i += 1;
                }
                let rem_b = (sh as usize).div_ceil(8);
                let bytes = val.to_le_bytes();
                for k in 0..rem_b {
                    *dst.add(k) = bytes[k];
                }
            }
            out.set_len(old_len + out_bytes);
        },
        6 => unsafe {
            let mut dst = out.as_mut_ptr().add(old_len);
            let mut i = 0usize;
            while i + 4 <= n {
                let val = u32::from(*cp.add(usize::from(*sp.add(i))) & 63)
                    | (u32::from(*cp.add(usize::from(*sp.add(i + 1))) & 63) << 6)
                    | (u32::from(*cp.add(usize::from(*sp.add(i + 2))) & 63) << 12)
                    | (u32::from(*cp.add(usize::from(*sp.add(i + 3))) & 63) << 18);
                *dst = val as u8;
                *dst.add(1) = (val >> 8) as u8;
                *dst.add(2) = (val >> 16) as u8;
                dst = dst.add(3);
                i += 4;
            }
            if i < n {
                let mut val = 0u32;
                let mut sh = 0u32;
                while i < n {
                    val |= u32::from(*cp.add(usize::from(*sp.add(i))) & 63) << sh;
                    sh += 6;
                    i += 1;
                }
                let rem_b = (sh as usize).div_ceil(8);
                let bytes = val.to_le_bytes();
                for k in 0..rem_b {
                    *dst.add(k) = bytes[k];
                }
            }
            out.set_len(old_len + out_bytes);
        },
        _ => {
            let mut bit_buf = 0u64;
            let mut bits = 0u32;
            let mask = (1u64 << depth) - 1;
            for &sym in syms {
                let code = u64::from(sym_code[usize::from(sym)]) & mask;
                bit_buf |= code << bits;
                bits += u32::from(depth);
                while bits >= 8 {
                    out.push(bit_buf as u8);
                    bit_buf >>= 8;
                    bits -= 8;
                }
            }
            if bits > 0 {
                out.push(bit_buf as u8);
            }
        }
    }
}

// ============================================================================
// RRR-15 Class Header Bit-Pack / Unpack (w = 1..=4)
// ============================================================================

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
pub(crate) fn unpack_classes_bp(w: u32, src: &[u8], n: usize, out: &mut [u8]) {
    match w {
        1 => merge_cst_cst(src, n, 0, 1, out),
        // SAFETY: `src.len() >= ceil(n * w / 8)` and `out.len() >= n`.
        2 => unsafe { unpack_flat_d2_neon(n, src, &IDENTITY64, out) },
        3 => unsafe { unpack_flat_d3_neon(n, src, &IDENTITY64, out) },
        4 => unsafe { unpack_flat_d4_neon(n, src, &IDENTITY64, out) },
        _ => {
            let width = w as usize;
            let mask = (1u64 << w) - 1;
            let mut bit_pos = 0usize;
            for dst in &mut out[..n] {
                let byte_pos = bit_pos >> 3;
                let shift = bit_pos & 7;
                let mut val = u64::from(src[byte_pos]);
                if shift + width > 8 && byte_pos + 1 < src.len() {
                    val |= u64::from(src[byte_pos + 1]) << 8;
                }
                *dst = ((val >> shift) & mask) as u8;
                bit_pos += width;
            }
        }
    }
}

#[cfg(not(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
)))]
#[inline]
pub(crate) fn unpack_classes_bp(w: u32, src: &[u8], n: usize, out: &mut [u8]) {
    unpack_classes_bp_scalar(w, src, n, out);
}

#[inline]
pub(crate) fn pack_classes_bp(w: u32, classes: &[u8], out: &mut Vec<u8>) {
    let n = classes.len();
    if n == 0 {
        return;
    }
    let out_bytes = (n * (w as usize)).div_ceil(8);
    let old_len = out.len();
    out.reserve(out_bytes + 8);
    let cp = classes.as_ptr();
    // SAFETY: `out` has reserved at least `out_bytes + 8` bytes; all reads from `cp` are `< n`.
    unsafe {
        let mut dst = out.as_mut_ptr().add(old_len);
        match w {
            1 => {
                let mut i = 0usize;
                while i + 8 <= n {
                    let byte = (*cp.add(i) & 1)
                        | ((*cp.add(i + 1) & 1) << 1)
                        | ((*cp.add(i + 2) & 1) << 2)
                        | ((*cp.add(i + 3) & 1) << 3)
                        | ((*cp.add(i + 4) & 1) << 4)
                        | ((*cp.add(i + 5) & 1) << 5)
                        | ((*cp.add(i + 6) & 1) << 6)
                        | ((*cp.add(i + 7) & 1) << 7);
                    *dst = byte;
                    dst = dst.add(1);
                    i += 8;
                }
                if i < n {
                    let mut byte = 0u8;
                    let mut sh = 0u32;
                    while i < n {
                        byte |= (*cp.add(i) & 1) << sh;
                        sh += 1;
                        i += 1;
                    }
                    *dst = byte;
                }
            }
            2 => {
                let mut i = 0usize;
                while i + 4 <= n {
                    let byte = (*cp.add(i) & 3)
                        | ((*cp.add(i + 1) & 3) << 2)
                        | ((*cp.add(i + 2) & 3) << 4)
                        | ((*cp.add(i + 3) & 3) << 6);
                    *dst = byte;
                    dst = dst.add(1);
                    i += 4;
                }
                if i < n {
                    let mut byte = 0u8;
                    let mut sh = 0u32;
                    while i < n {
                        byte |= (*cp.add(i) & 3) << sh;
                        sh += 2;
                        i += 1;
                    }
                    *dst = byte;
                }
            }
            3 => {
                let mut i = 0usize;
                while i + 8 <= n {
                    let val = u32::from(*cp.add(i) & 7)
                        | (u32::from(*cp.add(i + 1) & 7) << 3)
                        | (u32::from(*cp.add(i + 2) & 7) << 6)
                        | (u32::from(*cp.add(i + 3) & 7) << 9)
                        | (u32::from(*cp.add(i + 4) & 7) << 12)
                        | (u32::from(*cp.add(i + 5) & 7) << 15)
                        | (u32::from(*cp.add(i + 6) & 7) << 18)
                        | (u32::from(*cp.add(i + 7) & 7) << 21);
                    *dst = val as u8;
                    *dst.add(1) = (val >> 8) as u8;
                    *dst.add(2) = (val >> 16) as u8;
                    dst = dst.add(3);
                    i += 8;
                }
                if i < n {
                    let mut val = 0u32;
                    let mut sh = 0u32;
                    while i < n {
                        val |= u32::from(*cp.add(i) & 7) << sh;
                        sh += 3;
                        i += 1;
                    }
                    let rem_b = (sh as usize).div_ceil(8);
                    let bytes = val.to_le_bytes();
                    for k in 0..rem_b {
                        *dst.add(k) = bytes[k];
                    }
                }
            }
            4 => {
                let mut i = 0usize;
                #[cfg(all(
                    target_arch = "aarch64",
                    target_feature = "neon",
                    target_endian = "little"
                ))]
                while i + 32 <= n {
                    let v0 = vld1q_u8(cp.add(i));
                    let v1 = vld1q_u8(cp.add(i + 16));
                    let even = vuzp1q_u8(v0, v1);
                    let odd = vuzp2q_u8(v0, v1);
                    let packed = vorrq_u8(even, vshlq_n_u8::<4>(odd));
                    vst1q_u8(dst, packed);
                    dst = dst.add(16);
                    i += 32;
                }
                while i + 2 <= n {
                    *dst = (*cp.add(i) & 15) | ((*cp.add(i + 1) & 15) << 4);
                    dst = dst.add(1);
                    i += 2;
                }
                if i < n {
                    *dst = *cp.add(i) & 15;
                }
            }
            _ => {}
        }
        out.set_len(old_len + out_bytes);
    }
}

// ============================================================================
// Byte Widening (u8 -> u32)
// ============================================================================

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
pub(crate) fn widen_u8_to_u32(src: &[u8], dst: &mut [u32]) {
    let n = src.len();
    debug_assert!(dst.len() >= n);
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    // SAFETY: `i + 16 <= n <= dst.len()`.
    unsafe {
        while i + 16 <= n {
            let vec = vld1q_u8(sp.add(i));
            let lo16 = vmovl_u8(vget_low_u8(vec));
            let hi16 = vmovl_high_u8(vec);
            vst1q_u32(dp.add(i), vmovl_u16(vget_low_u16(lo16)));
            vst1q_u32(dp.add(i + 4), vmovl_high_u16(lo16));
            vst1q_u32(dp.add(i + 8), vmovl_u16(vget_low_u16(hi16)));
            vst1q_u32(dp.add(i + 12), vmovl_high_u16(hi16));
            i += 16;
        }
    }
    while i < n {
        dst[i] = u32::from(src[i]);
        i += 1;
    }
}

#[cfg(not(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
)))]
#[inline]
pub(crate) fn widen_u8_to_u32(src: &[u8], dst: &mut [u32]) {
    widen_u8_to_u32_scalar(src, dst);
}
