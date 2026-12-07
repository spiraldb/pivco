// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! SIMD wavelet-tree decode merge, flat-subtree pack/unpack, encoder partition, LUT, histogram,
//! and 32-lane static byte-rANS kernels adapted from Marcin Żukowski's Apache-2.0 `pivco-huffman`
//! (`src/prims/`):
//! - `aarch64` NEON: 64B/iter `vcntq` popcount, 1-iter software-pipelined `SABD` two-table
//!   `vqtbl2q` merges, 64B/iter table-free `vqtbl1q` `merge_cst_cst`, `d in 2..=8` flat pack and
//!   unpack (including 16-wide `ryg` `d = 7`), 16-register 256-entry LUT gather, node-specialized
//!   encoder partitions (`build_bitmap_ge_neon`, `partition_one_side_neon`, `p16rev`
//!   `partition_ranks_neon`), 32-lane byte-rANS encode/decode, and 8-stripe histogram.
//! - `x86_64` runtime-dispatched: `AVX-512` (`VPEXPANDB`, `VPCOMPRESSB`, `VPMULTISHIFTQB`,
//!   `VPERMI2B`, `VPOPCNTQ`, gather rANS, and `GFNI`+`BITALG` histogram) and `AVX2` (`+ POPCNT`).
//! - Portable bounded scalar fallbacks on all other targets.

use alloc::vec::Vec;
use core::mem::MaybeUninit;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
mod sve;
#[cfg(target_arch = "x86_64")]
pub(crate) mod x86;
#[cfg(target_arch = "x86_64")]
pub(crate) mod x86_512;

/// Writes `map_out(src[i])` into `dst[i]` for every `i`, using a loop compiled for the widest
/// vector unit available so widening (`u8` to `u64`) and narrowing conversions vectorize.
#[inline]
pub(crate) fn map_into<In, Out, F>(dst: &mut [MaybeUninit<Out>], src: &[In], map_out: F)
where
    In: Copy + Into<u64>,
    F: Fn(u64) -> Out,
{
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set.
            unsafe { x86_512::map_into(dst, src, map_out) };
            return;
        }
        if feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2`.
            unsafe { x86::map_into(dst, src, map_out) };
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src) {
        d.write(map_out(s.into()));
    }
}

/// Trailing readable slack bytes required behind child merge buffers so full-width vector loads
/// (64 bytes with AVX-512) never read out of bounds or drop out of the fast loop.
pub(crate) const MERGE_OVERREAD: usize = 64;

/// Bytes past `len` reserved in [`partition_ranks_by_pivot`]'s left and right outputs so 64-wide
/// SIMD kernels can store whole vectors.
pub(crate) const PARTITION_SLACK: usize = 64;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[repr(align(16))]
struct AlignedI8Table([[i8; 16]; 256]);

#[cfg(target_arch = "x86_64")]
#[repr(align(16))]
struct AlignedU8Table16([[u8; 16]; 256]);

#[cfg(target_arch = "x86_64")]
#[repr(align(32))]
struct AlignedU8Table32([[u8; 32]; 256]);

#[repr(align(16))]
struct AlignedU8Table8([[u8; 8]; 256]);

/// Low-byte shuffle table for NEON 2-source 16-byte merge (`src = {R16, L16}`), folded with
/// [`G_MERGE_SHUF1`] via `vabdq_s8(|shuf0 - shuf1|)`.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
static G_MERGE_SHUF0: AlignedI8Table = build_merge_shuf0();

/// High-byte shuffle table for NEON 2-source 16-byte merge (`src = {R16, L16}`).
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
static G_MERGE_SHUF1: AlignedI8Table = build_merge_shuf1();

/// Low-byte shuffle table for `x86_64` AVX2 PSHUFB-complement + OR merge (`x86.h:120`):
/// bytes `0..8` hold `r_idx` (for bit=1) or `255 - l_idx` (for bit=0, MSB=1 zeroes in `pshufb`);
/// bytes `8..16` replicate `popcnt(m_lo)`.
#[cfg(target_arch = "x86_64")]
static X86_MERGE_SHUF0: AlignedU8Table16 = build_x86_merge_shuf0();

/// High-byte shuffle table for `x86_64` AVX2 PSHUFB-complement + OR merge (`x86.h:121`):
/// bytes `0..8` hold `r_idx` (for bit=1) or `247 - l_idx` (for bit=0); adding `popcnt(m_lo)` yields
/// `pop + r_idx` for bit=1 and `255 - ((8 - pop) + l_idx)` for bit=0 so `^ 0xFF` indexes `L16`.
#[cfg(target_arch = "x86_64")]
static X86_MERGE_SHUF1: AlignedU8Table8 = build_x86_merge_shuf1();

/// Expands 1 byte (`8` bits) into `8` mask bytes (`0xFF` if bit is `1`, `0x00` if `0`).
static MERGE_BITS_TAB: AlignedU8Table8 = build_merge_bits_tab();

/// Low-half `p16rev` partition shuffle table (`0..8` packed from both ends of a 16-byte lane).
#[cfg(target_arch = "x86_64")]
static P16REV_TABA: AlignedU8Table16 = build_p16rev_taba();

/// High-half `p16rev` partition shuffle table (`8..16` packed around the middle of a 32-byte row).
#[cfg(target_arch = "x86_64")]
static P16REV_TABB0: AlignedU8Table32 = build_p16rev_tabb0();

/// Compresses the indices `0..8` where `(mask >> j) & 1 == 0` (left partition).
#[cfg(target_arch = "x86_64")]
static COMPRESS_LEFT_TAB: AlignedU8Table8 = build_compress_tab(false);

/// Compresses the indices `0..8` where `(mask >> j) & 1 == 1` (right partition).
#[cfg(target_arch = "x86_64")]
static COMPRESS_RIGHT_TAB: AlignedU8Table8 = build_compress_tab(true);

/// Precomputed byte popcount table (`0..=8`), avoiding GPR->SIMD round-trips on `aarch64`.
static POPCNT8: [u8; 256] = build_popcnt8();

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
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

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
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

#[cfg(target_arch = "x86_64")]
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

#[cfg(target_arch = "x86_64")]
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

const fn build_merge_bits_tab() -> AlignedU8Table8 {
    let mut tab = [[0u8; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut bit = 0usize;
        while bit < 8 {
            tab[mask][bit] = if ((mask >> bit) & 1) != 0 { 0xFF } else { 0x00 };
            bit += 1;
        }
        mask += 1;
    }
    AlignedU8Table8(tab)
}

#[cfg(target_arch = "x86_64")]
const fn build_p16rev_taba() -> AlignedU8Table16 {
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
    AlignedU8Table16(tab)
}

#[cfg(target_arch = "x86_64")]
const fn build_p16rev_tabb0() -> AlignedU8Table32 {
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
    AlignedU8Table32(tab)
}

#[cfg(target_arch = "x86_64")]
const fn build_compress_tab(want_one: bool) -> AlignedU8Table8 {
    let mut tab = [[0u8; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut out_idx = 0usize;
        let mut bit = 0usize;
        while bit < 8 {
            let is_one = ((mask >> bit) & 1) != 0;
            if is_one == want_one {
                tab[mask][out_idx] = bit as u8;
                out_idx += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    AlignedU8Table8(tab)
}

const fn build_popcnt8() -> [u8; 256] {
    let mut tab = [0u8; 256];
    let mut mask = 0usize;
    while mask < 256 {
        tab[mask] = (mask as u8).count_ones() as u8;
        mask += 1;
    }
    tab
}

/// Counts set bits in the first `bit_len` bits of `bm`.
#[inline]
pub(crate) fn popcount_bits(bm: &[u8], bit_len: usize) -> usize {
    assert!(
        bm.len() >= bit_len.div_ceil(8),
        "bitmap too short for bit_len={bit_len}"
    );
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // `popcount_bits_neon` accumulates into 8 `u16` lanes (each <= 65,535 -> safe up to
        // 524,280 bits) and widens horizontally via `vaddlvq_u16` (`u32`).
        if (128..=524_280).contains(&bit_len) {
            // SAFETY: `cfg` guarantees NEON; `bm` has at least `ceil(bit_len / 8)` bytes.
            return unsafe { neon::popcount_bits_neon(bm, bit_len) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512_vpopcnt {
            // SAFETY: Runtime CPUID verified `avx512f+bw+vpopcntdq`; `bm` covers `bit_len` bits.
            return unsafe { x86_512::popcount_bits_avx512(bm, bit_len) };
        }
        if bit_len >= 512 && feats.avx2 && feats.popcnt {
            // SAFETY: Runtime CPUID verified `avx2+popcnt`; `bm` covers `bit_len` bits.
            return unsafe { x86::popcount_bits_avx2(bm, bit_len) };
        }
        if feats.popcnt {
            // SAFETY: Runtime CPUID verified `popcnt`; `bm` covers `bit_len` bits.
            return unsafe { x86::popcount_bits_popcnt(bm, bit_len) };
        }
    }
    popcount_bits_scalar(bm, bit_len)
}

/// Portable scalar implementation of [`popcount_bits`].
#[inline]
fn popcount_bits_scalar(bm: &[u8], bit_len: usize) -> usize {
    assert!(
        bm.len() >= bit_len.div_ceil(8),
        "bitmap too short for bit_len={bit_len}"
    );
    let full_bytes = bit_len >> 3;
    let rem_bits = bit_len & 7;
    let mut sum = 0usize;
    let (u64_chunks, tail) = bm[..full_bytes].as_chunks::<8>();
    for &chunk in u64_chunks {
        sum += u64::from_le_bytes(chunk).count_ones() as usize;
    }
    for &byte in tail {
        sum += usize::from(POPCNT8[usize::from(byte)]);
    }
    if rem_bits > 0 {
        let mask = (1u8 << rem_bits) - 1;
        sum += usize::from(POPCNT8[usize::from(bm[full_bytes] & mask)]);
    }
    sum
}

/// Raw-pointer inner dispatcher for bounded 2-way merge (`left` or `right` may alias `out`).
///
/// Returns `rc`, the exact number of `1`-bits in `bm[0..k]`. Reads from `l_base` and `r_base`
/// are clamped to `l_len` and `r_len` (substituting `0` once exhausted).
///
/// # Safety
/// - `bm.len() >= k.div_ceil(8)`.
/// - `out_ptr` must be valid for writes of `k` bytes.
/// - `l_base` must be valid for reads of `l_len` bytes (if `l_len > 0`).
/// - `r_base` must be valid for reads of `r_len` bytes (if `r_len > 0`).
/// - If `l_base` or `r_base` aliases `out_ptr`, both pointers must share provenance over the
///   underlying buffer.
#[inline]
unsafe fn merge_vec_vec_raw(
    bm: &[u8],
    k: usize,
    l_base: *const u8,
    l_len: usize,
    r_base: *const u8,
    r_len: usize,
    out_ptr: *mut u8,
) -> usize {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if l_len >= 16 && r_len >= 16 {
            // SAFETY: Preconditions guarantee valid ranges and `cfg` guarantees NEON.
            return unsafe {
                neon::merge_vec_vec_neon(bm, k, l_base, l_len, r_base, r_len, out_ptr)
            };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set; preconditions as above.
            return unsafe {
                x86_512::merge_vec_vec_avx512(bm, k, l_base, l_len, r_base, r_len, out_ptr)
            };
        }
        if l_len >= 16 && r_len >= 16 && feats.avx2 && feats.popcnt {
            // SAFETY: Runtime CPUID verified `avx2+popcnt`; preconditions as above.
            return unsafe {
                x86::merge_vec_vec_avx2(bm, k, l_base, l_len, r_base, r_len, out_ptr)
            };
        }
    }
    // SAFETY: Caller upholds slice/pointer bounds; reads are clamped to `l_len` and `r_len`.
    unsafe { merge_vec_vec_tail_raw(bm, 0, k, l_base, 0, l_len, r_base, 0, r_len, out_ptr) }
}

#[inline]
#[expect(clippy::too_many_arguments)]
unsafe fn merge_vec_vec_tail_raw(
    bm: &[u8],
    mut idx: usize,
    k: usize,
    l_base: *const u8,
    mut lc: usize,
    l_len: usize,
    r_base: *const u8,
    mut rc: usize,
    r_len: usize,
    out_ptr: *mut u8,
) -> usize {
    while idx < k {
        let bit = (bm[idx >> 3] >> (idx & 7)) & 1;
        if bit != 0 {
            let val = if rc < r_len {
                // SAFETY: `rc < r_len` and caller guarantees `r_base` is valid for `r_len` reads.
                unsafe { *r_base.add(rc) }
            } else {
                0
            };
            // SAFETY: `idx < k` and caller guarantees `out_ptr` is valid for `k` writes.
            unsafe { *out_ptr.add(idx) = val };
            rc += 1;
        } else {
            let val = if lc < l_len {
                // SAFETY: `lc < l_len` and caller guarantees `l_base` is valid for `l_len` reads.
                unsafe { *l_base.add(lc) }
            } else {
                0
            };
            // SAFETY: `idx < k` and caller guarantees `out_ptr` is valid for `k` writes.
            unsafe { *out_ptr.add(idx) = val };
            lc += 1;
        }
        idx += 1;
    }
    rc
}

/// Bottom-up 2-way merge where both `left` and `right` are disjoint decoded symbol buffers.
///
/// Writes `k` merged bytes to `out[..k]` and returns `rc`, the count of `1`-bits in `bm[0..k]`.
/// Reads beyond `left.len()` or `right.len()` are clamped to `0`.
#[inline]
pub(crate) fn merge_vec_vec(
    bm: &[u8],
    k: usize,
    left: &[u8],
    right: &[u8],
    out: &mut [u8],
) -> usize {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    let out = &mut out[..k];
    // SAFETY: Disjoint slices; `bm` covers `k` bits, `out` has length `k`, and reads clamp to
    // `left.len()` and `right.len()`.
    unsafe {
        merge_vec_vec_raw(
            bm,
            k,
            left.as_ptr(),
            left.len(),
            right.as_ptr(),
            right.len(),
            out.as_mut_ptr(),
        )
    }
}

/// In-arena 2-way merge reading `left` from `arena[left_off..]` and `right` from
/// `arena[right_off..]` and writing `k` merged bytes to `arena[dst_off..dst_off + k]`, returning
/// `rc`, the count of `1`-bits in `bm[0..k]`.
#[inline]
pub(crate) fn merge_vec_vec_in_arena(
    bm: &[u8],
    k: usize,
    dst_off: usize,
    left_off: usize,
    right_off: usize,
    arena: &mut [u8],
) -> usize {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    assert!(
        dst_off + k <= arena.len() && left_off <= arena.len() && right_off <= arena.len(),
        "in-arena vec_vec offsets out of bounds"
    );
    let l_len = arena.len() - left_off;
    let r_len = arena.len() - right_off;
    let base = arena.as_mut_ptr();
    // SAFETY: All pointers are derived from `base` within `arena.len()`, and `merge_vec_vec_raw`
    // clamps all source reads strictly within `l_len` and `r_len`.
    unsafe {
        merge_vec_vec_raw(
            bm,
            k,
            base.add(left_off).cast_const(),
            l_len,
            base.add(right_off).cast_const(),
            r_len,
            base.add(dst_off),
        )
    }
}

/// Portable scalar implementation of [`merge_vec_vec`].
#[cfg(test)]
#[inline]
fn merge_vec_vec_scalar(bm: &[u8], k: usize, left: &[u8], right: &[u8], out: &mut [u8]) -> usize {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    let out = &mut out[..k];
    // SAFETY: Disjoint slices; `bm` covers `k` bits, `out` has length `k`, and reads clamp to
    // `left.len()` and `right.len()`.
    unsafe {
        merge_vec_vec_tail_raw(
            bm,
            0,
            k,
            left.as_ptr(),
            0,
            left.len(),
            right.as_ptr(),
            0,
            right.len(),
            out.as_mut_ptr(),
        )
    }
}

/// In-place 2-way merge where `left` resides at `buf[k_right..]` and `right` is a separate
/// buffer, writing the merged `k` symbols to `buf[..k]` and returning `rc`, the count of `1`-bits
/// in `bm[0..k]`.
///
/// Reads are clamped to `buf[k_right..]` and `right` so a corrupted `k_right` that disagrees with
/// `popcount_bits(bm, k)` never reads out of bounds or panics; callers compare the returned `rc`
/// against `k_right` afterwards.
#[inline]
#[cfg(test)]
pub(crate) fn merge_vec_vec_in_place_left(
    bm: &[u8],
    k: usize,
    k_right: usize,
    right: &[u8],
    buf: &mut [u8],
) -> usize {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    assert!(buf.len() >= k, "in-place left buffer too short for k={k}");
    let buf_len = buf.len();
    let out_ptr = buf.as_mut_ptr();
    let l_off = k_right.min(buf_len);
    let l_len = buf_len - l_off;
    // SAFETY: `l_off <= buf_len`, `out_ptr` is valid for `k <= buf_len` writes, `l_base` shares
    // `out_ptr`'s provenance over `buf` with `l_len` readable bytes, and `merge_vec_vec_raw`
    // clamps reads to `l_len` and `right.len()`.
    unsafe {
        let l_base = out_ptr.add(l_off).cast_const();
        merge_vec_vec_raw(bm, k, l_base, l_len, right.as_ptr(), right.len(), out_ptr)
    }
}

/// In-place 2-way merge where `right` resides at `buf[k_left..]` and `left` is a separate buffer,
/// writing the merged `k` symbols to `buf[..k]` and returning `rc`, the count of `1`-bits in
/// `bm[0..k]`.
///
/// Reads are clamped to `left` and `buf[k_left..]` so a corrupted `k_left` that disagrees with
/// `k - popcount_bits(bm, k)` never reads out of bounds or panics; callers compare the returned
/// `rc` against `k - k_left` afterwards.
#[inline]
#[cfg(test)]
pub(crate) fn merge_vec_vec_in_place_right(
    bm: &[u8],
    k: usize,
    left: &[u8],
    k_left: usize,
    buf: &mut [u8],
) -> usize {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    assert!(buf.len() >= k, "in-place right buffer too short for k={k}");
    let buf_len = buf.len();
    let out_ptr = buf.as_mut_ptr();
    let r_off = k_left.min(buf_len);
    let r_len = buf_len - r_off;
    // SAFETY: `r_off <= buf_len`, `out_ptr` is valid for `k <= buf_len` writes, `r_base` shares
    // `out_ptr`'s provenance over `buf` with `r_len` readable bytes, and `merge_vec_vec_raw`
    // clamps reads to `left.len()` and `r_len`.
    unsafe {
        let r_base = out_ptr.add(r_off).cast_const();
        merge_vec_vec_raw(bm, k, left.as_ptr(), left.len(), r_base, r_len, out_ptr)
    }
}

/// Raw-pointer inner dispatcher for bounded constant-plus-vector merge:
/// - `INVERT == false`: `0 -> cst_sym`, `1 -> v_base` (`merge_cst_vec`, returns `1`-bit count)
/// - `INVERT == true`:  `0 -> v_base`, `1 -> cst_sym` (`merge_vec_cst`, returns `0`-bit count)
///
/// # Safety
/// Same bounds and tail-aliasing provenance invariants as [`merge_vec_vec_raw`].
#[inline]
unsafe fn merge_cst_side_raw<const INVERT: bool>(
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    v_base: *const u8,
    v_len: usize,
    out_ptr: *mut u8,
) -> usize {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if v_len >= 16 {
            // SAFETY: Preconditions guarantee valid ranges and `cfg` guarantees NEON.
            return unsafe {
                neon::merge_cst_side_neon::<INVERT, 0>(bm, k, cst_sym, v_base, v_len, out_ptr)
            };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set; preconditions as above.
            return unsafe {
                x86_512::merge_cst_side_avx512::<INVERT>(bm, k, cst_sym, v_base, v_len, out_ptr)
            };
        }
        if v_len >= 16 && feats.avx2 && feats.popcnt {
            // SAFETY: Runtime CPUID verified `avx2+popcnt`; preconditions as above.
            return unsafe {
                x86::merge_cst_side_avx2::<INVERT>(bm, k, cst_sym, v_base, v_len, out_ptr)
            };
        }
    }
    // SAFETY: Caller upholds slice/pointer bounds; reads from `v_base` are clamped to `v_len`.
    unsafe { merge_cst_side_tail_raw::<INVERT>(bm, 0, k, cst_sym, v_base, 0, v_len, out_ptr) }
}

#[inline]
#[expect(clippy::too_many_arguments)]
unsafe fn merge_cst_side_tail_raw<const INVERT: bool>(
    bm: &[u8],
    mut idx: usize,
    k: usize,
    cst_sym: u8,
    v_base: *const u8,
    mut vc: usize,
    v_len: usize,
    out_ptr: *mut u8,
) -> usize {
    while idx < k {
        let bit = ((bm[idx >> 3] >> (idx & 7)) & 1) != 0;
        let take_vec = bit ^ INVERT;
        if take_vec {
            let val = if vc < v_len {
                // SAFETY: `vc < v_len` and caller guarantees `v_base` is valid for `v_len` reads.
                unsafe { *v_base.add(vc) }
            } else {
                0
            };
            // SAFETY: `idx < k` and caller guarantees `out_ptr` is valid for `k` writes.
            unsafe { *out_ptr.add(idx) = val };
            vc += 1;
        } else {
            // SAFETY: `idx < k` and caller guarantees `out_ptr` is valid for `k` writes.
            unsafe { *out_ptr.add(idx) = cst_sym };
        }
        idx += 1;
    }
    vc
}

// The plan already has the vector count. It is only a performance hint: the
// kernels retain source bounds, and the caller still checks actual consumption.
#[inline]
unsafe fn merge_cst_side_count_raw<const INVERT: bool>(
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    v_base: *const u8,
    v_len: usize,
    out_ptr: *mut u8,
    vector_count: usize,
) -> usize {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if v_len >= 16 && vector_count <= k / 4 {
            // SAFETY: Same bounds as the ordinary dispatcher; NEON is enabled.
            return unsafe {
                neon::merge_cst_side_neon::<INVERT, 2>(bm, k, cst_sym, v_base, v_len, out_ptr)
            };
        }
    }
    let _ = vector_count;
    // SAFETY: The ordinary bounded dispatcher has identical range preconditions.
    unsafe { merge_cst_side_raw::<INVERT>(bm, k, cst_sym, v_base, v_len, out_ptr) }
}

/// Disjoint constant-plus-vector merge writing `k` bytes to `out[..k]` and returning the count of
/// vector elements selected by `bm[..k]` (`popcount(bm, k)` for `INVERT == false`,
/// `k - popcount(bm, k)` for `INVERT == true`).
#[inline]
pub(crate) fn merge_cst_side<const INVERT: bool>(
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    vec_in: &[u8],
    vector_count: usize,
    out: &mut [u8],
) -> usize {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    let out = &mut out[..k];
    // SAFETY: Disjoint slices; `bm` covers `k` bits, `out` has length `k`, and reads clamp to
    // `vec_in.len()`.
    unsafe {
        merge_cst_side_count_raw::<INVERT>(
            bm,
            k,
            cst_sym,
            vec_in.as_ptr(),
            vec_in.len(),
            out.as_mut_ptr(),
            vector_count,
        )
    }
}

/// In-arena constant-plus-vector merge reading from `arena[src_off..]` and writing `k` bytes to
/// `arena[dst_off..dst_off + k]`, returning the count of vector elements selected by `bm[..k]`.
#[inline]
pub(crate) fn merge_cst_side_in_arena<const INVERT: bool>(
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    dst_off: usize,
    src_off: usize,
    vector_count: usize,
    arena: &mut [u8],
) -> usize {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    assert!(
        dst_off + k <= arena.len() && src_off <= arena.len(),
        "in-arena cst_side offsets out of bounds"
    );
    let v_len = arena.len() - src_off;
    let base = arena.as_mut_ptr();
    // SAFETY: Both pointers derive from `base` within `arena.len()`, and `merge_cst_side_raw`
    // clamps all source reads strictly within `v_len`.
    unsafe {
        merge_cst_side_count_raw::<INVERT>(
            bm,
            k,
            cst_sym,
            base.add(src_off).cast_const(),
            v_len,
            base.add(dst_off),
            vector_count,
        )
    }
}

/// Bottom-up merge where `left` is a constant leaf symbol `cst0` and `right` is a decoded buffer
/// `vec_right`, returning `vc`, the count of `1`-bits in `bm[0..k]`.
#[inline]
#[cfg(test)]
pub(crate) fn merge_cst_vec(
    bm: &[u8],
    k: usize,
    cst0: u8,
    vec_right: &[u8],
    out: &mut [u8],
) -> usize {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    let out = &mut out[..k];
    // SAFETY: Disjoint slices; `bm` covers `k` bits, `out` has length `k`, and reads clamp to
    // `vec_right.len()`.
    unsafe {
        merge_cst_side_raw::<false>(
            bm,
            k,
            cst0,
            vec_right.as_ptr(),
            vec_right.len(),
            out.as_mut_ptr(),
        )
    }
}

/// Portable scalar implementation of a constant-left, vector-right merge.
#[cfg(test)]
#[inline]
fn merge_cst_vec_scalar(bm: &[u8], k: usize, cst0: u8, vec_right: &[u8], out: &mut [u8]) -> usize {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    let out = &mut out[..k];
    // SAFETY: Disjoint slices; `bm` covers `k` bits, `out` has length `k`, and reads clamp to
    // `vec_right.len()`.
    unsafe {
        merge_cst_side_tail_raw::<false>(
            bm,
            0,
            k,
            cst0,
            vec_right.as_ptr(),
            0,
            vec_right.len(),
            out.as_mut_ptr(),
        )
    }
}

/// In-place `merge_cst_vec` where `right` resides at `buf[k_left..]`, writing `k` merged bytes to
/// `buf[..k]` and returning `vc`, the count of `1`-bits in `bm[0..k]`.
///
/// Reads are clamped to `buf[k_left..]` so a corrupted `k_left` never reads out of bounds.
#[inline]
pub(crate) fn merge_cst_vec_in_place(
    bm: &[u8],
    k: usize,
    cst0: u8,
    k_left: usize,
    buf: &mut [u8],
) -> usize {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    assert!(
        buf.len() >= k,
        "in-place cst_vec buffer too short for k={k}"
    );
    let buf_len = buf.len();
    let out_ptr = buf.as_mut_ptr();
    let v_off = k_left.min(buf_len);
    let v_len = buf_len - v_off;
    // SAFETY: `v_off <= buf_len`, `out_ptr` is valid for `k <= buf_len` writes, `v_base` shares
    // `out_ptr`'s provenance over `buf` with `v_len` readable bytes, and `merge_cst_side_raw`
    // clamps reads to `v_len`.
    unsafe {
        let v_base = out_ptr.add(v_off).cast_const();
        merge_cst_side_raw::<false>(bm, k, cst0, v_base, v_len, out_ptr)
    }
}

/// Bottom-up merge where `left` is a decoded buffer `vec_left` and `right` is a constant leaf
/// symbol `cst1`, returning `vc`, the count of `0`-bits in `bm[0..k]`.
#[inline]
#[cfg(test)]
pub(crate) fn merge_vec_cst(
    bm: &[u8],
    k: usize,
    vec_left: &[u8],
    cst1: u8,
    out: &mut [u8],
) -> usize {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    let out = &mut out[..k];
    // SAFETY: Disjoint slices; `bm` covers `k` bits, `out` has length `k`, and reads clamp to
    // `vec_left.len()`.
    unsafe {
        merge_cst_side_raw::<true>(
            bm,
            k,
            cst1,
            vec_left.as_ptr(),
            vec_left.len(),
            out.as_mut_ptr(),
        )
    }
}

/// Portable scalar implementation of a vector-left, constant-right merge.
#[cfg(test)]
#[inline]
fn merge_vec_cst_scalar(bm: &[u8], k: usize, vec_left: &[u8], cst1: u8, out: &mut [u8]) -> usize {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    let out = &mut out[..k];
    // SAFETY: Disjoint slices; `bm` covers `k` bits, `out` has length `k`, and reads clamp to
    // `vec_left.len()`.
    unsafe {
        merge_cst_side_tail_raw::<true>(
            bm,
            0,
            k,
            cst1,
            vec_left.as_ptr(),
            0,
            vec_left.len(),
            out.as_mut_ptr(),
        )
    }
}

/// In-place `merge_vec_cst` where `left` resides at `buf[k_right..]`, writing `k` merged bytes to
/// `buf[..k]` and returning `vc`, the count of `0`-bits in `bm[0..k]`.
///
/// Reads are clamped to `buf[k_right..]` so a corrupted `k_right` never reads out of bounds.
#[inline]
pub(crate) fn merge_vec_cst_in_place(
    bm: &[u8],
    k: usize,
    k_right: usize,
    cst1: u8,
    buf: &mut [u8],
) -> usize {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    assert!(
        buf.len() >= k,
        "in-place vec_cst buffer too short for k={k}"
    );
    let buf_len = buf.len();
    let out_ptr = buf.as_mut_ptr();
    let v_off = k_right.min(buf_len);
    let v_len = buf_len - v_off;
    // SAFETY: `v_off <= buf_len`, `out_ptr` is valid for `k <= buf_len` writes, `v_base` shares
    // `out_ptr`'s provenance over `buf` with `v_len` readable bytes, and `merge_cst_side_raw`
    // clamps reads to `v_len`.
    unsafe {
        let v_base = out_ptr.add(v_off).cast_const();
        merge_cst_side_raw::<true>(bm, k, cst1, v_base, v_len, out_ptr)
    }
}

/// Bottom-up merge where both children are leaf symbols (`0 -> cst0`, `1 -> cst1`).
#[inline]
pub(crate) fn merge_cst_cst(bm: &[u8], k: usize, cst0: u8, cst1: u8, out: &mut [u8]) {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    let out = &mut out[..k];
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `cfg` guarantees NEON; `bm` covers all `k` bits and `out.len() == k`.
        unsafe { neon::merge_cst_cst_neon(bm, k, cst0, cst1, out) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set; `bm` covers `k` bits and `out.len() == k`.
            unsafe { x86_512::merge_cst_cst_avx512(bm, k, cst0, cst1, out.as_mut_ptr()) };
            return;
        }
        if feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2`; `bm` covers `k` bits and `out.len() == k`.
            unsafe { x86::merge_cst_cst_avx2(bm, k, cst0, cst1, out) };
            return;
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    merge_cst_cst_scalar(bm, k, cst0, cst1, out);
}

/// Portable scalar implementation of [`merge_cst_cst`].
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[inline]
fn merge_cst_cst_scalar(bm: &[u8], k: usize, cst0: u8, cst1: u8, out: &mut [u8]) {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    let out = &mut out[..k];
    let delta = cst0 ^ cst1;
    let mut pos = 0usize;
    while pos + 8 <= k {
        let row = MERGE_BITS_TAB.0[usize::from(bm[pos >> 3])];
        for bit in 0..8 {
            out[pos + bit] = cst0 ^ (delta & row[bit]);
        }
        pos += 8;
    }
    while pos < k {
        let mb = (bm[pos >> 3] >> (pos & 7)) & 1;
        out[pos] = if mb != 0 { cst1 } else { cst0 };
        pos += 1;
    }
}

/// Fused 2-level 3-leaf merge (`INVERT == false`: `(Leaf(cst_sym), CstCst(s1, s2))`;
/// `INVERT == true`: `(CstCst(s1, s2), Leaf(cst_sym))`), writing `k` bytes to `out[..k]` and
/// returning `c_bit` (number of child bits selected by `bm_p[..k]`).
#[inline]
pub(crate) fn merge_cst_cstcst<const INVERT: bool>(
    bm_p: &[u8],
    bm_c: &[u8],
    k: usize,
    cst_sym: u8,
    s1: u8,
    s2: u8,
    out: &mut [u8],
) -> usize {
    assert!(bm_p.len() * 8 >= k, "bitmap too short for k={k}");
    let out = &mut out[..k];
    // SAFETY: `bm_p` covers `k` bits and `out` holds `k` writable bytes.
    unsafe { merge_cst_cstcst_raw::<INVERT>(bm_p, bm_c, k, cst_sym, s1, s2, out.as_mut_ptr()) }
}

/// Fused 2-level 3-leaf merge (`INVERT == false`: `(Leaf(cst_sym), CstCst(s1, s2))`;
/// `INVERT == true`: `(CstCst(s1, s2), Leaf(cst_sym))`), returning `c_bit` (number of child bits
/// selected by `bm_p[..k]`, clamping any out-of-range `bm_c` reads on corrupt `bm_p`).
///
/// # Safety
/// - `out_ptr` must be valid for writes of `k` bytes.
/// - `bm_p.len() * 8 >= k`.
#[inline]
unsafe fn merge_cst_cstcst_raw<const INVERT: bool>(
    bm_p: &[u8],
    bm_c: &[u8],
    k: usize,
    cst_sym: u8,
    s1: u8,
    s2: u8,
    out_ptr: *mut u8,
) -> usize {
    debug_assert!(bm_p.len() * 8 >= k);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() {
            // SAFETY: `cfg` guarantees NEON; caller guarantees `bm_p` and `out_ptr` bounds.
            return unsafe {
                neon::merge_cst_cstcst_neon::<INVERT>(bm_p, bm_c, k, cst_sym, s1, s2, out_ptr)
            };
        }
    }
    // SAFETY: Caller guarantees `bm_p` and `out_ptr` bounds.
    unsafe { merge_cst_cstcst_scalar_raw::<INVERT>(bm_p, bm_c, k, cst_sym, s1, s2, out_ptr) }
}

#[inline]
unsafe fn merge_cst_cstcst_scalar_raw<const INVERT: bool>(
    bm_p: &[u8],
    bm_c: &[u8],
    k: usize,
    cst_sym: u8,
    s1: u8,
    s2: u8,
    out_ptr: *mut u8,
) -> usize {
    // SAFETY: Forwarded from caller.
    unsafe { merge_cst_cstcst_tail_scalar::<INVERT>(bm_p, bm_c, 0, k, 0, cst_sym, s1, s2, out_ptr) }
}

#[inline]
#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn merge_cst_cstcst_tail_scalar<const INVERT: bool>(
    bm_p: &[u8],
    bm_c: &[u8],
    mut idx: usize,
    k: usize,
    mut c_bit: usize,
    cst_sym: u8,
    s1: u8,
    s2: u8,
    out_ptr: *mut u8,
) -> usize {
    let c_len = bm_c.len();
    while idx < k {
        let bit = ((bm_p[idx >> 3] >> (idx & 7)) & 1) != 0;
        let out_b = if bit ^ INVERT {
            let byte_idx = c_bit >> 3;
            let cb = if byte_idx < c_len {
                (bm_c[byte_idx] >> (c_bit & 7)) & 1
            } else {
                0
            };
            c_bit += 1;
            if cb != 0 { s2 } else { s1 }
        } else {
            cst_sym
        };
        // SAFETY: `idx < k` and `out_ptr` is valid for `k` writes.
        unsafe { *out_ptr.add(idx) = out_b };
        idx += 1;
    }
    c_bit
}

/// Unpacks `n` packed `d`-bit codes (`d in 2..=8`) from `packed` through `c2s[0..(1 << d)]` into
/// `out[..n]`.
#[inline]
pub(crate) fn unpack_flat_codes(d: u8, n: usize, packed: &[u8], c2s: &[u8; 256], out: &mut [u8]) {
    let out = &mut out[..n];
    assert!((2..=8).contains(&d), "invalid flat subtree depth {d}");
    assert!(
        packed.len() >= (n * usize::from(d)).div_ceil(8),
        "packed flat-code buffer too short"
    );
    if d >= 7 {
        unpack_flat_wide(d, n, packed, c2s, out);
        return;
    }
    let Some(c2s_64) = c2s.first_chunk::<64>() else {
        return;
    };
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        match d {
            2 if n >= 16 => {
                // SAFETY: `aarch64` provides NEON, `out.len() == n`, `packed` covers `n` codes.
                unsafe { neon::unpack_flat_d2_neon(n, packed, c2s_64, out) };
                return;
            }
            3 if n >= 8 => {
                // SAFETY: `aarch64` provides NEON, `out.len() == n`, `packed` covers `n` codes.
                unsafe { neon::unpack_flat_d3_neon(n, packed, c2s_64, out) };
                return;
            }
            4 if n >= 16 => {
                // SAFETY: `aarch64` provides NEON, `out.len() == n`, `packed` covers `n` codes.
                unsafe { neon::unpack_flat_d4_neon(n, packed, c2s_64, out) };
                return;
            }
            5 if n >= 8 => {
                // SAFETY: `aarch64` provides NEON, `out.len() == n`, `packed` covers `n` codes.
                unsafe { neon::unpack_flat_d5_neon(n, packed, c2s_64, out) };
                return;
            }
            6 if n >= 8 => {
                // SAFETY: `aarch64` provides NEON, `out.len() == n`, `packed` covers `n` codes.
                unsafe { neon::unpack_flat_d6_neon(n, packed, c2s_64, out) };
                return;
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set, `packed` covers `n` codes and
            // `out.len() == n`.
            unsafe { x86_512::unpack_flat_avx512(d, n, packed, c2s_64, out.as_mut_ptr()) };
            return;
        }
        if feats.avx2 {
            match d {
                2 if n >= 16 => {
                    // SAFETY: Runtime CPUID verified `avx2` and `out.len() == n`.
                    unsafe { x86::unpack_flat_d2_avx2(n, packed, c2s_64, out) };
                    return;
                }
                3 if n >= 32 => {
                    // SAFETY: Runtime CPUID verified `avx2` and `out.len() == n`.
                    unsafe { x86::unpack_flat_d3_avx2(n, packed, c2s_64, out) };
                    return;
                }
                4 if n >= 16 => {
                    // SAFETY: Runtime CPUID verified `avx2` and `out.len() == n`.
                    unsafe { x86::unpack_flat_d4_avx2(n, packed, c2s_64, out) };
                    return;
                }
                5 if n >= 16 => {
                    // SAFETY: Runtime CPUID verified `avx2` and `out.len() == n`.
                    unsafe { x86::unpack_flat_d5_avx2(n, packed, c2s_64, out) };
                    return;
                }
                6 if n >= 16 => {
                    // SAFETY: Runtime CPUID verified `avx2` and `out.len() == n`.
                    unsafe { x86::unpack_flat_d6_avx2(n, packed, c2s_64, out) };
                    return;
                }
                _ => {}
            }
        }
    }
    unpack_flat_codes_scalar(d, n, packed, c2s_64, out);
}

/// Depth-7 and depth-8 flat subtrees. A depth-8 subtree is the whole 256-symbol tree, so its
/// codes are bytes: an identity table makes decode a copy, and any other table a byte lookup.
#[inline]
fn unpack_flat_wide(d: u8, n: usize, packed: &[u8], c2s: &[u8; 256], out: &mut [u8]) {
    if d == 8 {
        let codes = &packed[..n];
        if c2s.iter().enumerate().all(|(i, &s)| usize::from(s) == i) {
            out.copy_from_slice(codes);
        } else {
            map_bytes_lut_unchecked(codes, c2s, out);
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if d == 7 && n >= 16 {
            // SAFETY: `aarch64` provides NEON, `packed` covers `n` codes, and `out.len() == n`.
            unsafe { neon::unpack_flat_d7_neon(n, packed, c2s, out) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set, `packed` covers `n` codes and
            // `out.len() == n`.
            unsafe { x86_512::unpack_flat_d7_avx512(n, packed, c2s, out.as_mut_ptr()) };
            return;
        }
        if packed.len() >= (n * usize::from(d)).div_ceil(8) && feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2`, `packed` covers `n` codes and
            // `out.len() == n`.
            unsafe { x86::unpack_flat_d7_avx2(n, packed, c2s, out) };
            return;
        }
    }
    unpack_flat_wide_scalar(d, n, packed, c2s, out);
}

/// Scalar unpack for any depth `2..=8`, reading codes LSB-first through a 16-bit window.
fn unpack_flat_wide_scalar(d: u8, n: usize, packed: &[u8], c2s: &[u8; 256], out: &mut [u8]) {
    assert!((2..=8).contains(&d), "invalid flat subtree depth {d}");
    assert!(
        packed.len() >= (n * usize::from(d)).div_ceil(8),
        "packed flat-code buffer too short"
    );
    let du = usize::from(d);
    let mask = (1u16 << d) - 1;
    for (i, o) in out[..n].iter_mut().enumerate() {
        let bit = i * du;
        let byte = bit >> 3;
        let lo = u16::from(packed[byte]);
        let hi = packed.get(byte + 1).copied().map_or(0, u16::from);
        let code = ((lo | (hi << 8)) >> (bit & 7)) & mask;
        *o = c2s[usize::from(code)];
    }
}

/// Portable scalar unpack for flat subtrees of depth `2..=6` (`2^d <= 64` symbols).
#[inline]
fn unpack_flat_codes_scalar(d: u8, n: usize, packed: &[u8], c2s: &[u8; 64], out: &mut [u8]) {
    assert!(
        (2..=6).contains(&d),
        "invalid narrow flat subtree depth {d}"
    );
    assert!(
        packed.len() >= (n * usize::from(d)).div_ceil(8),
        "packed flat-code buffer too short"
    );
    unpack_flat_tail_scalar(usize::from(d), 0, n, packed, c2s, &mut out[..n]);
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
    match depth {
        2 => {
            while idx + 4 <= len {
                let byte = packed[idx >> 2];
                out[idx] = c2s[usize::from(byte & 3)];
                out[idx + 1] = c2s[usize::from((byte >> 2) & 3)];
                out[idx + 2] = c2s[usize::from((byte >> 4) & 3)];
                out[idx + 3] = c2s[usize::from((byte >> 6) & 3)];
                idx += 4;
            }
            if idx < len {
                let byte = packed[idx >> 2];
                for rem in 0..(len - idx) {
                    out[idx + rem] = c2s[usize::from((byte >> (rem * 2)) & 3)];
                }
            }
        }
        4 => {
            while idx + 2 <= len {
                let byte = packed[idx >> 1];
                out[idx] = c2s[usize::from(byte & 0x0F)];
                out[idx + 1] = c2s[usize::from(byte >> 4)];
                idx += 2;
            }
            if idx < len {
                out[idx] = c2s[usize::from(packed[idx >> 1] & 0x0F)];
            }
        }
        _ => {
            let mask = (1u64 << depth) - 1;
            while idx + 8 <= len && ((idx * depth) >> 3) + 8 <= packed.len() {
                let bp = idx * depth;
                let byte_off = bp >> 3;
                let chunk: [u8; 8] = [
                    packed[byte_off],
                    packed[byte_off + 1],
                    packed[byte_off + 2],
                    packed[byte_off + 3],
                    packed[byte_off + 4],
                    packed[byte_off + 5],
                    packed[byte_off + 6],
                    packed[byte_off + 7],
                ];
                let word = u64::from_le_bytes(chunk) >> (bp & 7);
                for slot in 0..8 {
                    let code = ((word >> (slot * depth)) & mask) as usize;
                    out[idx + slot] = c2s[code];
                }
                idx += 8;
            }
            let mask32 = mask as u32;
            while idx < len {
                let bp = idx * depth;
                let byte_idx = bp >> 3;
                let bit_off = bp & 7;
                let mut val = u32::from(packed[byte_idx]);
                if bit_off + depth > 8 && byte_idx + 1 < packed.len() {
                    val |= u32::from(packed[byte_idx + 1]) << 8;
                }
                if bit_off + depth > 16 && byte_idx + 2 < packed.len() {
                    val |= u32::from(packed[byte_idx + 2]) << 16;
                }
                out[idx] = c2s[((val >> bit_off) & mask32) as usize];
                idx += 1;
            }
        }
    }
}

/// Raw-pointer inner dispatcher for side-specialized encoder partition (`l_dst` may alias `r_ptr`
/// for in-place left compaction).
///
/// # Safety
/// - `r_ptr` must be valid for `len` byte reads.
/// - `bm_out.len() >= len.div_ceil(8)`.
/// - When `EMIT_LEFT`, `l_dst` must be valid for `l_cap >= len` byte writes (and may alias `r_ptr`).
/// - When `EMIT_RIGHT`, `r_dst` must be valid for `r_cap >= len` byte writes and disjoint from
///   `r_ptr` and `l_dst`.
#[inline]
#[expect(clippy::too_many_arguments)]
unsafe fn partition_ranks_raw<const EMIT_LEFT: bool, const EMIT_RIGHT: bool>(
    r_ptr: *const u8,
    len: usize,
    pivot_rank: u8,
    bm_out: &mut [u8],
    l_dst: *mut u8,
    l_cap: usize,
    r_dst: *mut u8,
    r_cap: usize,
) -> usize {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests()
            && len >= 8
            && bm_out.len() >= len.div_ceil(8)
            && (!EMIT_LEFT || l_cap >= len)
            && (!EMIT_RIGHT || r_cap >= len)
        {
            // SAFETY: `cfg` guarantees NEON and enabled output buffers hold at least `len` bytes
            // (every 64/16/8-wide NEON store stays strictly within `..len`).
            return unsafe {
                neon::partition_ranks_neon::<EMIT_LEFT, EMIT_RIGHT, 0>(
                    r_ptr, len, pivot_rank, bm_out, l_dst, r_dst,
                )
            };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if len >= 64
            && bm_out.len() >= len.div_ceil(8)
            && (!EMIT_LEFT || l_cap >= len + PARTITION_SLACK)
            && (!EMIT_RIGHT || r_cap >= len + PARTITION_SLACK)
            && feats.avx512
        {
            // SAFETY: Runtime CPUID verified the AVX-512 set, and enabled outputs hold
            // `PARTITION_SLACK` bytes past `len`.
            return unsafe {
                x86_512::partition_ranks_sides_avx512::<EMIT_LEFT, EMIT_RIGHT>(
                    r_ptr, len, pivot_rank, bm_out, l_dst, r_dst,
                )
            };
        }
        if len >= 16
            && bm_out.len() >= len.div_ceil(8)
            && (!EMIT_LEFT || l_cap >= len + 8)
            && (!EMIT_RIGHT || r_cap >= len + 8)
            && feats.avx2
            && feats.popcnt
        {
            // SAFETY: Runtime CPUID verified `avx2+popcnt`.
            return unsafe {
                x86::partition_ranks_avx2::<EMIT_LEFT, EMIT_RIGHT>(
                    r_ptr,
                    len,
                    pivot_rank,
                    bm_out,
                    l_dst,
                    r_dst,
                    (!EMIT_LEFT || l_cap >= len + 16) && (!EMIT_RIGHT || r_cap >= len + 16),
                )
            };
        }
    }
    let _ = (l_cap, r_cap);
    // SAFETY: Caller guarantees valid pointer ranges and aliasing rules.
    unsafe {
        partition_ranks_scalar_raw::<EMIT_LEFT, EMIT_RIGHT>(
            r_ptr, len, pivot_rank, bm_out, l_dst, r_dst,
        )
    }
}

/// Partitions original symbols around a root leaf, retaining only the non-leaf child.
/// Returns the root's right-child count and emits its normal bitmap.
pub(crate) fn partition_leaf_bytes(
    symbols: &[u8],
    leaf: u8,
    leaf_right: bool,
    bitmap: &mut [u8],
    out: &mut [u8],
) -> usize {
    let n = symbols.len();
    assert!(bitmap.len() >= n.div_ceil(8));
    assert!(out.len() >= n + PARTITION_SLACK);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if n >= 8 && !neon_disabled_for_tests() {
        // SAFETY: Slices provide disjoint ranges and output store slack. The disabled output
        // is never accessed. Equality identifies the right leaf, inequality the right subtree.
        return unsafe {
            if leaf_right {
                neon::partition_ranks_neon::<true, false, 1>(
                    symbols.as_ptr(),
                    n,
                    leaf,
                    bitmap,
                    out.as_mut_ptr(),
                    core::ptr::null_mut(),
                )
            } else {
                neon::partition_ranks_neon::<false, true, 2>(
                    symbols.as_ptr(),
                    n,
                    leaf,
                    bitmap,
                    core::ptr::null_mut(),
                    out.as_mut_ptr(),
                )
            }
        };
    }
    bitmap[..n.div_ceil(8)].fill(0);
    let mut retained = 0;
    let mut right = 0;
    for (i, &b) in symbols.iter().enumerate() {
        let is_right = (b == leaf) == leaf_right;
        bitmap[i >> 3] |= u8::from(is_right) << (i & 7);
        right += usize::from(is_right);
        if b != leaf {
            out[retained] = b;
            retained += 1;
        }
    }
    right
}

/// Top-down rank partition for encoder: splits `ranks` by `rank >= pivot_rank`, writing the
/// `ceil(ranks.len() / 8)`-byte bitmap into `bm_out`, left ranks (`< pivot_rank`) into `left_out`,
/// and right ranks (`>= pivot_rank`) into `right_out`. Returns `k_right`.
#[cfg(test)]
#[inline]
fn partition_ranks_by_pivot(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
) -> usize {
    partition_ranks_for_children(ranks, pivot_rank, bm_out, left_out, right_out, true, true)
}

/// [`partition_ranks_by_pivot`] for a node whose children may be leaves: ranks are written only
/// to the sides marked `keep_left`/`keep_right`, as a leaf never reads its ranks. The bitmap and
/// return value match [`partition_ranks_by_pivot`].
#[inline]
#[cfg(test)]
pub(crate) fn partition_ranks_for_children(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
    keep_left: bool,
    keep_right: bool,
) -> usize {
    let len = ranks.len();
    assert!(bm_out.len() >= len.div_ceil(8));
    assert!(!keep_left || left_out.len() >= len);
    assert!(!keep_right || right_out.len() >= len);
    // SAFETY: Slices are disjoint and bounds-checked above.
    unsafe {
        match (keep_left, keep_right) {
            (false, false) => partition_ranks_raw::<false, false>(
                ranks.as_ptr(),
                len,
                pivot_rank,
                bm_out,
                left_out.as_mut_ptr(),
                left_out.len(),
                right_out.as_mut_ptr(),
                right_out.len(),
            ),
            (false, true) => partition_ranks_raw::<false, true>(
                ranks.as_ptr(),
                len,
                pivot_rank,
                bm_out,
                left_out.as_mut_ptr(),
                left_out.len(),
                right_out.as_mut_ptr(),
                right_out.len(),
            ),
            (true, false) => partition_ranks_raw::<true, false>(
                ranks.as_ptr(),
                len,
                pivot_rank,
                bm_out,
                left_out.as_mut_ptr(),
                left_out.len(),
                right_out.as_mut_ptr(),
                right_out.len(),
            ),
            (true, true) => partition_ranks_raw::<true, true>(
                ranks.as_ptr(),
                len,
                pivot_rank,
                bm_out,
                left_out.as_mut_ptr(),
                left_out.len(),
                right_out.as_mut_ptr(),
                right_out.len(),
            ),
        }
    }
}

/// In-place side-specialized encoder partition: reads `ranks_buf[..len]`, compacts left ranks
/// (`< pivot_rank`) in place into `ranks_buf[..k_left]` when `EMIT_LEFT`, and compacts right ranks
/// (`>= pivot_rank`) into `right_out[..k_right]` when `EMIT_RIGHT`. Returns `k_right`.
#[inline]
pub(crate) fn partition_ranks_in_place_sides<const EMIT_LEFT: bool, const EMIT_RIGHT: bool>(
    ranks_buf: &mut [u8],
    len: usize,
    pivot_rank: u8,
    bm_out: &mut [u8],
    right_out: &mut [u8],
) -> usize {
    assert!(ranks_buf.len() >= len);
    assert!(bm_out.len() >= len.div_ceil(8));
    assert!(!EMIT_RIGHT || right_out.len() >= len);
    let l_cap = ranks_buf.len();
    let l_dst = ranks_buf.as_mut_ptr();
    let r_ptr = l_dst.cast_const();
    // SAFETY: `r_ptr` and `l_dst` are derived from the same `ranks_buf` borrow (`l_cap >= len`),
    // `right_out` is disjoint, and `bm_out` holds `len.div_ceil(8)` bytes.
    unsafe {
        partition_ranks_raw::<EMIT_LEFT, EMIT_RIGHT>(
            r_ptr,
            len,
            pivot_rank,
            bm_out,
            l_dst,
            l_cap,
            right_out.as_mut_ptr(),
            right_out.len(),
        )
    }
}

/// [`partition_ranks_in_place_sides`] for a node whose children may be leaves.
#[inline]
pub(crate) fn partition_ranks_in_place_for_children(
    ranks_buf: &mut [u8],
    len: usize,
    pivot_rank: u8,
    bm_out: &mut [u8],
    right_out: &mut [u8],
    need_left: bool,
    need_right: bool,
) -> usize {
    match (need_left, need_right) {
        (false, false) => partition_ranks_in_place_sides::<false, false>(
            ranks_buf, len, pivot_rank, bm_out, right_out,
        ),
        (false, true) => partition_ranks_in_place_sides::<false, true>(
            ranks_buf, len, pivot_rank, bm_out, right_out,
        ),
        (true, false) => partition_ranks_in_place_sides::<true, false>(
            ranks_buf, len, pivot_rank, bm_out, right_out,
        ),
        (true, true) => partition_ranks_in_place_sides::<true, true>(
            ranks_buf, len, pivot_rank, bm_out, right_out,
        ),
    }
}

#[inline]
unsafe fn partition_ranks_scalar_raw<const EMIT_LEFT: bool, const EMIT_RIGHT: bool>(
    r_ptr: *const u8,
    len: usize,
    pivot_rank: u8,
    bm_out: &mut [u8],
    l_dst: *mut u8,
    r_dst: *mut u8,
) -> usize {
    let nbytes = len.div_ceil(8);
    bm_out[..nbytes].fill(0);
    let mut lc = 0usize;
    let mut rc = 0usize;
    let mut idx = 0usize;
    while idx < len {
        // SAFETY: `idx < len`.
        let rank = unsafe { *r_ptr.add(idx) };
        if rank >= pivot_rank {
            bm_out[idx >> 3] |= 1u8 << (idx & 7);
            if EMIT_RIGHT {
                // SAFETY: `rc < len <= r_cap`.
                unsafe { *r_dst.add(rc) = rank };
            }
            rc += 1;
        } else {
            if EMIT_LEFT {
                // SAFETY: `lc <= idx < len <= l_cap`.
                unsafe { *l_dst.add(lc) = rank };
            }
            lc += 1;
        }
        idx += 1;
    }
    rc
}

/// Portable scalar implementation of [`partition_ranks_by_pivot`].
#[cfg(test)]
#[inline]
fn partition_ranks_scalar(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
) -> usize {
    let len = ranks.len();
    assert!(bm_out.len() >= len.div_ceil(8));
    assert!(left_out.len() >= len);
    assert!(right_out.len() >= len);
    // SAFETY: Disjoint slices bounds-checked above.
    unsafe {
        partition_ranks_scalar_raw::<true, true>(
            ranks.as_ptr(),
            len,
            pivot_rank,
            bm_out,
            left_out.as_mut_ptr(),
            right_out.as_mut_ptr(),
        )
    }
}

/// Shortest input for which the `x86_64` AVX-512 histogram beats scalar counting, including its
/// scratch allocation.
#[cfg(target_arch = "x86_64")]
const HIST_SIMD_MIN_BYTES: usize = 16 * 1024;

/// Adds the byte histogram of `bytes` into `counts` with a SIMD kernel, returning `false` (and
/// leaving `counts` untouched) when no SIMD kernel applies so the caller counts with scalar code.
#[inline]
pub(crate) fn accumulate_histogram_simd(bytes: &[u8], counts: &mut [u64; 256]) -> bool {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    if bytes.len() >= 32768 && !neon_disabled_for_tests() {
        // SAFETY: NEON is available and the probe can read 16 bytes at each selected offset.
        if unsafe { neon::histogram_dominant_neon(bytes, counts) } {
            return true;
        }
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    if bytes.len() >= 65536 && !neon_disabled_for_tests() && has_sve2() {
        // Keep the repeated-word coalescer when distributed probes frequently find full runs.
        let step = (bytes.len() - 64) / 7;
        let mut repeated = 0;
        let mut sample = [0u16; 256];
        for i in 0..8 {
            let off = (i * step) & !63;
            let words = bytes[off..off + 64].as_chunks::<8>().0;
            for &b in &bytes[off..off + 16] {
                sample[usize::from(b)] += 1;
            }
            for half in words.as_chunks::<4>().0 {
                if half.iter().all(|word| *word == half[0]) {
                    repeated += 1;
                    if repeated >= 6 {
                        return false;
                    }
                }
            }
        }
        // HISTCNT helps when duplicate keys limit scalar counter updates. Estimate the
        // collision probability from 128 distributed sample bytes without changing counts.
        let collisions: u32 = sample
            .iter()
            .map(|&n| u32::from(n) * u32::from(n.saturating_sub(1)))
            .sum();
        if collisions * 12 < 128 * 127 {
            return false;
        }
        // Each chunk fits every u32 bin; folding preserves saturating u64 accumulation.
        for sub in bytes.chunks(1usize << 30) {
            let mut stripes = [[0u32; 272]; 4];
            // SAFETY: SVE2 is available and each initialized stripe has enough headroom.
            unsafe { sve::histogram_4stripe(sub, &mut stripes) };
            for i in 0..256 {
                let sum = stripes.iter().map(|stripe| u64::from(stripe[i])).sum();
                counts[i] = counts[i].saturating_add(sum);
            }
        }
        return true;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= HIST_SIMD_MIN_BYTES && x86::features().avx512_hist {
            let mut scratch = Vec::with_capacity(x86_512::HIST_SCRATCH_BYTES);
            // SAFETY: Runtime CPUID verified the AVX-512, `GFNI`, and `BITALG` sets, and
            // `spare_capacity_mut()` holds `HIST_SCRATCH_BYTES` uninitialized bytes.
            unsafe {
                x86_512::histogram_avx512(
                    bytes,
                    counts,
                    &mut scratch.spare_capacity_mut()[..x86_512::HIST_SCRATCH_BYTES],
                );
            }
            return true;
        }
    }
    let _ = (bytes, counts);
    false
}

/// Writes `lut[src[i]]` into `dst[i]` and returns `true` if any written byte equals `0xFF`.
///
/// Encoders map absent symbols to `0xFF`, so the result flags a symbol that may be missing from
/// the tree. When the tree holds all 256 symbols, `0xFF` is also the last real rank, so a `true`
/// result is not proof of a missing symbol: callers must check the tree's symbol count first.
#[inline]
pub(crate) fn map_bytes_lut(src: &[u8], lut: &[u8; 256], dst: &mut [u8]) -> bool {
    map_bytes_lut_inner::<true>(src, lut, dst)
}

/// Writes `lut[src[i]]` into `dst[i]` without checking for `0xFF` (for full 256-leaf trees and
/// `Flat(8)` decode).
#[inline]
pub(crate) fn map_bytes_lut_unchecked(src: &[u8], lut: &[u8; 256], dst: &mut [u8]) {
    let _ = map_bytes_lut_inner::<false>(src, lut, dst);
}

/// Writes `lut[src[i]]` into `dst[i]` without checking for `0xFF`, exploiting `max_sym` when every
/// byte in `src` is known to be `<= max_sym` (1-table `64B/iter` NEON shuffle for `< 64`, 2-table
/// `64B/iter` for `< 128`, 3-table `64B/iter` for `< 192`, and 48B/iter parallel NEON + GPR above).
/// Large NEON inputs with a wider alphabet first try an ASCII prefix with exact exception
/// correction; a dense exception block falls back to the full lookup for the remaining suffix.
#[inline]
pub(crate) fn map_bytes_lut_bounded(src: &[u8], lut: &[u8; 256], max_sym: u8, dst: &mut [u8]) {
    assert!(dst.len() >= src.len(), "LUT output buffer too short");
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let (src, dst) = if !neon_disabled_for_tests() && max_sym >= 128 && src.len() >= 1024 {
        // SAFETY: NEON is available, the output covers the input, and the slice borrows exclude
        // overlap between the output and either source table or input.
        let done = unsafe { neon::map_ascii_prefix_neon(src, lut, dst.as_mut_ptr()) };
        (&src[done..], &mut dst[done..])
    } else {
        (src, dst)
    };
    if src.is_empty() {
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() && src.len() >= 16 && max_sym < 192 {
            // SAFETY: `cfg` guarantees NEON and `dst.len() >= src.len()`.
            unsafe { neon::map_bytes_lut_bounded_neon(src, lut, max_sym, dst.as_mut_ptr()) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set and `dst.len() >= src.len()`.
            let _ =
                unsafe { x86_512::map_bytes_lut_bounded_avx512::<false>(src, lut, max_sym, dst) };
            return;
        }
        if src.len() >= 32 && feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2` and `dst.len() >= src.len()`.
            let _ = unsafe { x86::map_bytes_lut_bounded_avx2::<false>(src, lut, max_sym, dst) };
            return;
        }
    }
    let _ = max_sym;
    map_bytes_lut_unchecked(src, lut, dst);
}

/// Writes `lut[src[i]]` into `dst[i]` and returns `true` iff any mapped byte equals `0xFF`,
/// exploiting `max_sym` (`lut[usize::from(max_sym) + 1..]` must all be `0xFF`) to use 1-table
/// (`< 64`), 2-table (`< 128`), or 3-table (`< 192`) `64B/iter` NEON shuffles, and 48B/iter
/// parallel `4 × vqtbl4q` + GPR gathers above that.
#[inline]
pub(crate) fn map_bytes_lut_checked(
    src: &[u8],
    lut: &[u8; 256],
    max_sym: u8,
    dst: &mut [u8],
) -> bool {
    assert!(dst.len() >= src.len(), "LUT output buffer too short");
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() && src.len() >= 16 && max_sym < 192 {
            debug_assert!(lut[usize::from(max_sym) + 1..].iter().all(|&v| v == 0xFF));
            // SAFETY: `cfg` guarantees NEON, `max_sym < 192`, `lut` past `max_sym` is `0xFF`,
            // and `dst.len() >= src.len()`.
            return unsafe {
                neon::map_bytes_lut_bounded_checked_neon(src, lut, max_sym, dst.as_mut_ptr())
            };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            debug_assert!(lut[usize::from(max_sym) + 1..].iter().all(|&v| v == 0xFF));
            // SAFETY: Runtime CPUID verified the AVX-512 set, `lut` past `max_sym` is `0xFF`, and
            // `dst.len() >= src.len()`.
            return unsafe {
                x86_512::map_bytes_lut_bounded_avx512::<true>(src, lut, max_sym, dst)
            };
        }
        if src.len() >= 32 && feats.avx2 {
            debug_assert!(lut[usize::from(max_sym) + 1..].iter().all(|&v| v == 0xFF));
            // SAFETY: Runtime CPUID verified `avx2`, `lut` past `max_sym` is `0xFF`, and
            // `dst.len() >= src.len()`.
            return unsafe { x86::map_bytes_lut_bounded_avx2::<true>(src, lut, max_sym, dst) };
        }
    }
    let _ = max_sym;
    map_bytes_lut(src, lut, dst)
}

/// Returns `true` iff every byte in `bytes` equals `expected`.
#[inline]
pub(crate) fn all_bytes_eq(bytes: &[u8], expected: u8) -> bool {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() && bytes.len() >= 16 {
            // SAFETY: `cfg` guarantees NEON.
            return unsafe { neon::all_bytes_eq_neon(bytes, expected) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if bytes.len() >= 64 && feats.avx512 {
            // SAFETY: Runtime CPUID verified `avx512f+bw+bmi2`.
            return unsafe { x86_512::all_bytes_eq_avx512(bytes, expected) };
        }
        if bytes.len() >= 32 && feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2`.
            return unsafe { x86::all_bytes_eq_avx2(bytes, expected) };
        }
    }
    let rep = u64::from(expected) * 0x0101_0101_0101_0101;
    let (words, tail) = bytes.as_chunks::<8>();
    for chunk in words {
        if u64::from_le_bytes(*chunk) != rep {
            return false;
        }
    }
    tail.iter().all(|&b| b == expected)
}

/// Returns the index of the first byte `b` in `bytes` whose bit in `seen_bits` is `0`.
#[inline]
fn find_first_unseen(bytes: &[u8], seen_bits: &[u8; 32]) -> Option<usize> {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() && bytes.len() >= 64 {
            // SAFETY: `cfg` guarantees NEON.
            return unsafe { neon::find_first_unseen_neon(bytes, seen_bits) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 64 && x86::features().avx2 {
            // SAFETY: Runtime CPUID verified `avx2`.
            return unsafe { x86::find_first_unseen_avx2(bytes, seen_bits) };
        }
    }
    bytes
        .iter()
        .position(|&b| seen_bits[usize::from(b >> 3)] & (1u8 << (b & 7)) == 0)
}

/// Ensures every byte occurring in `bytes` has a non-zero count in `counts` by setting
/// `counts[b] = 1` for any byte `b` whose count is currently `0`.
#[inline]
pub(crate) fn patch_unseen_presence(bytes: &[u8], counts: &mut [u64; 256]) {
    let mut seen_bits = [0u8; 32];
    let mut active = 0usize;
    let mut s0 = 0u8;
    for (sym, &c) in counts.iter().enumerate() {
        if c != 0 {
            seen_bits[sym >> 3] |= 1u8 << (sym & 7);
            s0 = sym as u8;
            active += 1;
        }
    }
    if active == 256 || bytes.is_empty() || (active == 1 && all_bytes_eq(bytes, s0)) {
        return;
    }
    let mut idx = 0usize;
    while let Some(rel) = find_first_unseen(&bytes[idx..], &seen_bits) {
        let start = idx + rel;
        let end = (start + 256).min(bytes.len());
        for &b in &bytes[start..end] {
            let c = &mut counts[usize::from(b)];
            if *c == 0 {
                *c = 1;
                seen_bits[usize::from(b >> 3)] |= 1u8 << (b & 7);
                active += 1;
            }
        }
        if active == 256 {
            return;
        }
        idx = end;
    }
}

/// Returns `true` iff every byte `b` in `bytes` has `lens[b] != 0`.
#[inline]
pub(crate) fn all_bytes_covered(bytes: &[u8], lens: &[u8; 256]) -> bool {
    let mut seen_bits = [0u8; 32];
    let mut active = 0usize;
    let mut s0 = 0u8;
    for (sym, &l) in lens.iter().enumerate() {
        if l != 0 {
            seen_bits[sym >> 3] |= 1u8 << (sym & 7);
            s0 = sym as u8;
            active += 1;
        }
    }
    if active == 256 || bytes.is_empty() {
        return true;
    }
    if active == 1 {
        return all_bytes_eq(bytes, s0);
    }
    find_first_unseen(bytes, &seen_bits).is_none()
}

/// Packs `src[i] == target_sym` into LSB-first bitmap `bm_out[..src.len().div_ceil(8)]` (clearing
/// trailing bits past `src.len()`) and returns `k_right` (number of matching bytes).
#[inline]
pub(crate) fn pack_eq_bytes(src: &[u8], target_sym: u8, bm_out: &mut [u8]) -> usize {
    let len = src.len();
    let nbytes = len.div_ceil(8);
    assert!(bm_out.len() >= nbytes);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() && len >= 8 {
            // SAFETY: `cfg` guarantees NEON and `bm_out` holds `nbytes` writable bytes.
            return unsafe { neon::pack_eq_bytes_neon(src, target_sym, &mut bm_out[..nbytes]) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set and `bm_out` holds `nbytes` bytes.
            return unsafe {
                x86_512::pack_eq_bytes_avx512(src, target_sym, &mut bm_out[..nbytes])
            };
        }
        if len >= 32 && feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2` and `bm_out` holds `nbytes` bytes.
            return unsafe { x86::pack_eq_bytes_avx2(src, target_sym, &mut bm_out[..nbytes]) };
        }
    }
    bm_out[..nbytes].fill(0);
    let mut rc = 0usize;
    for (idx, &b) in src.iter().enumerate() {
        if b == target_sym {
            bm_out[idx >> 3] |= 1u8 << (idx & 7);
            rc += 1;
        }
    }
    rc
}

/// Portable scalar implementation of [`map_bytes_lut`].
#[cfg(test)]
#[inline]
fn map_bytes_lut_scalar(src: &[u8], lut: &[u8; 256], dst: &mut [u8]) -> bool {
    assert!(dst.len() >= src.len(), "LUT output buffer too short");
    unsafe { map_bytes_lut_scalar_raw::<true>(src, lut, dst.as_mut_ptr()) }
}

#[inline]
unsafe fn map_bytes_lut_scalar_raw<const CHECK_FF: bool>(
    src: &[u8],
    lut: &[u8; 256],
    dst_ptr: *mut u8,
) -> bool {
    let mut hit = 0u8;
    for (i, &s) in src.iter().enumerate() {
        let v = lut[usize::from(s)];
        if CHECK_FF {
            hit |= u8::from(v == 0xFF);
        }
        unsafe { *dst_ptr.add(i) = v };
    }
    CHECK_FF && hit != 0
}

#[inline]
fn map_bytes_lut_inner<const CHECK_FF: bool>(src: &[u8], lut: &[u8; 256], dst: &mut [u8]) -> bool {
    assert!(dst.len() >= src.len(), "LUT output buffer too short");
    unsafe { map_bytes_lut_raw::<CHECK_FF>(src, lut, dst.as_mut_ptr()) }
}

#[inline]
unsafe fn map_bytes_lut_raw<const CHECK_FF: bool>(
    src: &[u8],
    lut: &[u8; 256],
    dst_ptr: *mut u8,
) -> bool {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() && src.len() >= 16 {
            // SAFETY: `cfg` guarantees NEON and caller guarantees `dst_ptr` holds `src.len()` bytes.
            return unsafe { neon::map_bytes_lut_neon::<CHECK_FF>(src, lut, dst_ptr) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set.
            let dst = unsafe { core::slice::from_raw_parts_mut(dst_ptr, src.len()) };
            return unsafe { x86_512::map_bytes_lut_avx512::<CHECK_FF>(src, lut, dst) };
        }
        if feats.avx2 && src.len() >= 64 {
            // SAFETY: Runtime CPUID verified `avx2` and `dst_ptr` holds `src.len()` bytes.
            let dst = unsafe { core::slice::from_raw_parts_mut(dst_ptr, src.len()) };
            return unsafe { x86::map_bytes_lut_avx2::<CHECK_FF>(src, lut, dst) };
        }
    }
    unsafe { map_bytes_lut_scalar_raw::<CHECK_FF>(src, lut, dst_ptr) }
}

/// Fused symbol-to-code LUT + flat bit-packer for root `Flat(d)` (`d in 2..=7`, `base_rank == 0`).
///
/// Appends `ceil(symbols.len() * d / 8)` packed bytes directly to `dst` without materializing a
/// separate `ranks_root` buffer, returning `Some(missing)` when handled (`missing == true` iff
/// `!has_all_256` and at least one symbol maps to `0xFF`). Returns `None` when no fused SIMD
/// kernel applies so the caller falls back to the two-pass path.
#[inline]
pub(crate) fn try_encode_flat_root(
    d: u8,
    symbols: &[u8],
    sym_to_rank: &[u8; 256],
    has_all_256: bool,
    dst: &mut Vec<u8>,
) -> Option<bool> {
    debug_assert!((2..=7).contains(&d));
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() && symbols.len() >= 32 {
            let len = symbols.len();
            let depth_usize = usize::from(d);
            let start_len = dst.len();
            let nbytes = (len * depth_usize).div_ceil(8);
            // Reserve 16 bytes past `nbytes` so 16-byte SIMD stores never touch unreserved memory.
            dst.reserve(nbytes + 16);
            // SAFETY: `dst` has at least `nbytes + 16` spare bytes, and `encode_flat_root_neon`
            // plus `pack_flat_mapped_tail_raw` initialize every byte in `0..nbytes`.
            let res = unsafe {
                let out_ptr = dst.as_mut_ptr().add(start_len);
                if has_all_256 {
                    neon::encode_flat_root_neon::<false>(
                        d,
                        symbols,
                        sym_to_rank,
                        out_ptr,
                        nbytes + 16,
                    )
                } else {
                    neon::encode_flat_root_neon::<true>(
                        d,
                        symbols,
                        sym_to_rank,
                        out_ptr,
                        nbytes + 16,
                    )
                }
            };
            let Ok(done) = res else {
                return Some(true);
            };
            if done < len {
                if !has_all_256
                    && symbols[done..]
                        .iter()
                        .any(|&s| sym_to_rank[usize::from(s)] == 0xFF)
                {
                    return Some(true);
                }
                // SAFETY: `done` is a multiple of 8 (`done * d` is byte-aligned) and
                // `dst[start_len..start_len + nbytes]` covers the remaining packed bytes.
                unsafe {
                    pack_flat_mapped_tail_raw(
                        d,
                        symbols,
                        done,
                        sym_to_rank,
                        dst.as_mut_ptr().add(start_len),
                    );
                }
            }
            // SAFETY: Every byte in `start_len..start_len + nbytes` was initialized above.
            unsafe { dst.set_len(start_len + nbytes) };
            return Some(false);
        }
    }
    let _ = (d, symbols, sym_to_rank, has_all_256, dst);
    None
}

/// Packs `n` codes (`ranks[i] - base_rank`, each in `0..(1 << d)`) into `ceil(n * d / 8)` bytes
/// appended to `dst`.
#[inline]
pub(crate) fn pack_flat_codes(d: u8, ranks: &[u8], base_rank: u8, dst: &mut Vec<u8>) {
    assert!((2..=8).contains(&d), "invalid flat subtree depth {d}");
    debug_assert!(
        ranks
            .iter()
            .all(|&r| u16::from(r.wrapping_sub(base_rank)) < (1u16 << d)),
        "pack_flat_codes rank out of range for d={d}, base_rank={base_rank}"
    );
    let len = ranks.len();
    let depth_usize = usize::from(d);
    let start_len = dst.len();
    let nbytes = (len * depth_usize).div_ceil(8);
    if d == 8 && base_rank == 0 {
        dst.extend_from_slice(ranks);
        return;
    }
    // Reserve 16 bytes of store slack past `nbytes` so SIMD packers can write whole 16-byte vectors
    // without zero-filling `dst[start_len..start_len + nbytes]` up front.
    dst.reserve(nbytes + 16);
    // SAFETY: `dst` has at least `nbytes + 16` spare bytes after `start_len`.
    let out_ptr = unsafe { dst.as_mut_ptr().add(start_len) };

    #[cfg_attr(
        not(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_feature = "neon")
        )),
        expect(unused_mut, reason = "only SIMD paths advance `done`")
    )]
    let mut done = 0usize;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if len >= 16 {
            // SAFETY: `cfg` guarantees NEON and all SIMD stores stay within `nbytes + 16` bytes.
            done = unsafe { neon::pack_flat_codes_neon(d, ranks, base_rank, out_ptr, nbytes + 16) };
        }
    }
    if d == 8 {
        for (i, &r) in ranks[done..len].iter().enumerate() {
            // SAFETY: `done + i < len == nbytes`.
            unsafe { *out_ptr.add(done + i) = r.wrapping_sub(base_rank) };
        }
        // SAFETY: Every byte in `0..len == nbytes` was written above.
        unsafe { dst.set_len(start_len + nbytes) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if d == 7 && len >= 64 && feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set and `out_ptr` holds `nbytes` bytes.
            done = unsafe { x86_512::pack_flat_d7_avx512(ranks, base_rank, out_ptr) };
        }
        if done == 0 && len >= 32 && d <= 7 && feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2` and `out_ptr` holds `nbytes + 16` bytes.
            done = unsafe { x86::pack_flat_codes_avx2(d, ranks, base_rank, out_ptr, nbytes + 16) };
        }
    }
    if done < len {
        // SAFETY: Every SIMD packer advances `done` by a multiple of 8 (`done * d` is byte-aligned)
        // and `out_ptr` has `nbytes` reserved bytes.
        unsafe { pack_flat_codes_tail_raw(d, ranks, done, base_rank, out_ptr) };
    }
    // SAFETY: Every byte in `start_len..start_len + nbytes` was initialized above.
    unsafe { dst.set_len(start_len + nbytes) };
}

/// Portable scalar implementation of [`pack_flat_codes`].
#[cfg(test)]
#[inline]
fn pack_flat_codes_scalar(d: u8, ranks: &[u8], base_rank: u8, dst: &mut Vec<u8>) {
    assert!((2..=8).contains(&d), "invalid flat subtree depth {d}");
    let depth_usize = usize::from(d);
    let start_len = dst.len();
    let nbytes = (ranks.len() * depth_usize).div_ceil(8);
    dst.resize(start_len + nbytes, 0);
    // SAFETY: `dst[start_len..]` has `nbytes` initialized bytes.
    unsafe {
        pack_flat_codes_tail_raw(d, ranks, 0, base_rank, dst.as_mut_ptr().add(start_len));
    }
}

#[inline]
unsafe fn pack_flat_codes_tail_raw(
    depth: u8,
    ranks: &[u8],
    start: usize,
    base_rank: u8,
    out_ptr: *mut u8,
) {
    let len = ranks.len();
    let depth_usize = usize::from(depth);
    let bit_pos = start * depth_usize;
    debug_assert_eq!(bit_pos & 7, 0);
    let mut byte_idx = bit_pos >> 3;
    let mut bits = 0usize;
    let mut acc = 0u64;
    let code_mask = (1u64 << depth_usize) - 1;
    for &rank in &ranks[start..len] {
        let code = u64::from(rank.wrapping_sub(base_rank)) & code_mask;
        acc |= code << bits;
        bits += depth_usize;
        while bits >= 8 {
            // SAFETY: Caller reserved `ceil(len * depth / 8)` bytes at `out_ptr`.
            unsafe { *out_ptr.add(byte_idx) = acc as u8 };
            acc >>= 8;
            bits -= 8;
            byte_idx += 1;
        }
    }
    if bits > 0 {
        // SAFETY: Final partial byte sits at `ceil(len * depth / 8) - 1`.
        unsafe { *out_ptr.add(byte_idx) = acc as u8 };
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn pack_flat_mapped_tail_raw(
    depth: u8,
    symbols: &[u8],
    start: usize,
    sym_to_rank: &[u8; 256],
    out_ptr: *mut u8,
) {
    let len = symbols.len();
    let depth_usize = usize::from(depth);
    let bit_pos = start * depth_usize;
    debug_assert_eq!(bit_pos & 7, 0);
    let mut byte_idx = bit_pos >> 3;
    let mut bits = 0usize;
    let mut acc = 0u64;
    let code_mask = (1u64 << depth_usize) - 1;
    for &sym in &symbols[start..len] {
        let code = u64::from(sym_to_rank[usize::from(sym)]) & code_mask;
        acc |= code << bits;
        bits += depth_usize;
        while bits >= 8 {
            // SAFETY: Caller reserved `ceil(len * depth / 8)` bytes at `out_ptr`.
            unsafe { *out_ptr.add(byte_idx) = acc as u8 };
            acc >>= 8;
            bits -= 8;
            byte_idx += 1;
        }
    }
    if bits > 0 {
        // SAFETY: Final partial byte sits at `ceil(len * depth / 8) - 1`.
        unsafe { *out_ptr.add(byte_idx) = acc as u8 };
    }
}

/// Packs 64 `0/1` bytes (each byte must be strictly `0` or `1`) into one `u64` bitmask in `O(1)`
/// SIMD / SWAR instructions.
#[inline]
pub(crate) fn pack_64_bytes01(bytes01: &[u8]) -> u64 {
    let chunk64 = &bytes01[..64];
    debug_assert!(chunk64.iter().all(|&b| b <= 1));
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `cfg` guarantees NEON and `chunk64.len() == 64`.
        unsafe { neon::pack_64_bytes01_neon(chunk64) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86::features().avx2 {
            // SAFETY: Runtime CPUID verified `avx2` and `chunk64.len() == 64`.
            return unsafe { x86::pack_64_bytes01_avx2(chunk64) };
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    pack_64_bytes01_scalar(chunk64)
}

/// Packs each 64-byte chunk of `0/1` bytes as [`pack_64_bytes01`] does, xor-ed with `xor`, into
/// the matching little-endian word of `dst`, checking CPU features once for the whole run.
#[inline]
pub(crate) fn pack_bytes01_words(chunks: &[[u8; 64]], xor: u64, dst: &mut [[MaybeUninit<u8>; 8]]) {
    #[cfg(target_arch = "x86_64")]
    if x86::features().avx2 {
        // SAFETY: Runtime CPUID verified `avx2`.
        unsafe { x86::pack_bytes01_words_avx2(chunks, xor, dst) };
        return;
    }
    for (d, c) in dst.iter_mut().zip(chunks) {
        *d = (pack_64_bytes01(c) ^ xor)
            .to_le_bytes()
            .map(MaybeUninit::new);
    }
}

/// Portable scalar SWAR implementation of [`pack_64_bytes01`].
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[inline]
fn pack_64_bytes01_scalar(bytes01: &[u8]) -> u64 {
    let chunk64 = &bytes01[..64];
    debug_assert!(chunk64.iter().all(|&b| b <= 1));
    let mut out = 0u64;
    for blk in 0..8 {
        let base = blk * 8;
        let word = u64::from_le_bytes([
            chunk64[base],
            chunk64[base + 1],
            chunk64[base + 2],
            chunk64[base + 3],
            chunk64[base + 4],
            chunk64[base + 5],
            chunk64[base + 6],
            chunk64[base + 7],
        ]);
        // Each byte is `0` or `1`: bit `8*k` * `1 << (56 - 7*k)` lands at bit `56 + k`,
        // with strictly zero cross-lane carry into bits `56..64`.
        let byte_bits = ((word & 0x0101_0101_0101_0101).wrapping_mul(0x0102_0408_1020_4080)) >> 56;
        out |= byte_bits << (blk * 8);
    }
    out
}

#[cfg(all(test, target_arch = "aarch64", feature = "std"))]
std::thread_local! {
    /// Lets tests exercise the NEON rANS decoder on machines with SVE.
    static DISABLE_SVE: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    /// Lets tests verify NEON slot-DP sweeps and rANS kernels against scalar fallbacks.
    static DISABLE_NEON_FAST: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
fn neon_disabled_for_tests() -> bool {
    #[cfg(all(test, feature = "std"))]
    {
        DISABLE_NEON_FAST.with(core::cell::Cell::get)
    }
    #[cfg(not(all(test, feature = "std")))]
    {
        false
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
fn has_sve() -> bool {
    #[cfg(all(test, feature = "std"))]
    if DISABLE_SVE.with(core::cell::Cell::get) {
        return false;
    }
    #[cfg(feature = "std")]
    {
        cfg!(target_feature = "sve") || std::arch::is_aarch64_feature_detected!("sve")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "sve")
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
fn has_sve2() -> bool {
    #[cfg(all(test, feature = "std"))]
    if DISABLE_SVE.with(core::cell::Cell::get) {
        return false;
    }
    #[cfg(feature = "std")]
    {
        cfg!(target_feature = "sve2") || std::arch::is_aarch64_feature_detected!("sve2")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "sve2")
    }
}

/// Accumulates into four padded histogram stripes when SVE2 is available. Returns false
/// without modifying the stripes otherwise. Callers must leave headroom for `bytes.len()`
/// increments in each u32 bin; the stripe distribution is unspecified.
#[inline]
pub(crate) fn accumulate_histogram_4stripe(bytes: &[u8], counts: &mut [[u32; 272]; 4]) -> bool {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    if !neon_disabled_for_tests() && has_sve2() {
        // SAFETY: SVE2 was checked and four initialized histogram stripes are provided.
        unsafe {
            sve::histogram_4stripe(bytes, counts);
        }
        return true;
    }
    let _ = (bytes, counts);
    false
}

/// Scans `bytes` for symbols whose `counts[b] == 0`, adding their exact occurrence counts in
/// `bytes` to `counts` and stopping early once unseen occurrences exceed `max_unseen`.
pub(crate) fn patch_unseen_counts(
    bytes: &[u8],
    counts: &mut [u64; 256],
    max_unseen: usize,
) -> usize {
    let mut unseen_bm = [0u8; 32];
    let mut any_unseen = false;
    for (i, &c) in counts.iter().enumerate() {
        if c == 0 {
            unseen_bm[i >> 3] |= 1u8 << (i & 7);
            any_unseen = true;
        }
    }
    if !any_unseen {
        return 0;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() && bytes.len() >= 64 {
            // SAFETY: `cfg` guarantees NEON.
            return unsafe {
                neon::patch_unseen_counts_neon(bytes, &unseen_bm, counts, max_unseen)
            };
        }
    }
    let mut unseen_hits = 0usize;
    for &b in bytes {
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

/// Runs the slot-DP 0/1 row sweep with a target kernel, returning `true` if handled.
/// NEON keeps small rows in registers and sweeps wide rows in descending chunks.
#[expect(clippy::too_many_arguments)]
#[inline]
pub(crate) fn dp_sweep_row_simd(
    row: &mut [f32],
    prow: &mut [MaybeUninit<u16>],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    coefficients: &[f32],
    tc1: f32,
    dpt_parity: &[f32],
    dpt_stride: usize,
) -> bool {
    assert!(
        row.len() > jcap
            && prow.len() > jcap
            && coefficients.len() > bmax
            && dpt_stride > jcap
            && bmax
                .checked_add(1)
                .and_then(|rows| rows.checked_mul(dpt_stride))
                .is_some_and(|need| dpt_parity.len() >= need),
        "dp_sweep_row_simd slice bounds mismatch"
    );
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() {
            let need_len = if jcap < 20 { 20 } else { 36 };
            if jcap >= 36 {
                // SAFETY: NEON and slice bounds are checked; the solver supplies b in 1..=8.
                unsafe {
                    neon::dp_sweep_row_neon_general(
                        row,
                        prow,
                        jcap,
                        border,
                        bmax,
                        coefficients,
                        tc1,
                        dpt_parity,
                        dpt_stride,
                    );
                }
            } else if dpt_stride >= 36 && row.len() >= need_len && prow.len() >= need_len {
                // SAFETY: NEON and all padded row/stride bounds are checked above.
                unsafe {
                    neon::dp_sweep_row_neon(
                        row,
                        prow,
                        jcap,
                        border,
                        bmax,
                        coefficients,
                        tc1,
                        dpt_parity,
                        dpt_stride,
                    );
                }
            } else {
                // SAFETY: NEON and the unpadded row/stride bounds are checked above.
                unsafe {
                    neon::dp_sweep_row_neon_general(
                        row,
                        prow,
                        jcap,
                        border,
                        bmax,
                        coefficients,
                        tc1,
                        dpt_parity,
                        dpt_stride,
                    );
                }
            }
            return true;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified `AVX512F`+`BW`+`VL`; slice bounds were asserted above.
            unsafe {
                x86_512::dp_sweep_row_avx512(
                    row,
                    prow,
                    jcap,
                    border,
                    bmax,
                    coefficients,
                    tc1,
                    dpt_parity,
                    dpt_stride,
                );
            }
            return true;
        }
        if feats.avx2 {
            // SAFETY: Runtime CPUID verified `AVX2`; slice bounds were asserted above.
            unsafe {
                x86::dp_sweep_row_avx2(
                    row,
                    prow,
                    jcap,
                    border,
                    bmax,
                    coefficients,
                    tc1,
                    dpt_parity,
                    dpt_stride,
                );
            }
            return true;
        }
    }
    let _ = (
        row,
        prow,
        jcap,
        border,
        bmax,
        coefficients,
        tc1,
        dpt_parity,
        dpt_stride,
    );
    false
}
/// Runs one destination row of the `solve_slot_dp` doubling transition with a SIMD kernel,
/// returning `false` without touching `cost` when none applies.
///
/// # Safety
///
/// Every source cell `cost[(t0 + jp2) * w + src_j]` read for `jp2 in jlo..=jhi2` (with
/// `k1 = 2 * jp2 + pp`, `t1 = t0 + jp2`, `src_j = (k1 - (t1 & 1)) >> 1` when `((t1 ^ k1) & 1) == 0`
/// and `src_j = (k1 - 1 - (t1 & 1)) >> 1` when `((t1 ^ k1) & 1) != 0 && k1 > 0`) must be
/// initialized.
#[expect(clippy::too_many_arguments)]
#[inline]
pub(crate) unsafe fn dp_double_row_simd(
    cost: &mut [MaybeUninit<f32>],
    w: usize,
    nrow_off: usize,
    jlo: usize,
    jhi2: usize,
    t0: usize,
    pp: usize,
    a0: f32,
    tcz: f32,
    dp0: &[f32],
) -> bool {
    assert!(
        pp <= 1
            && jhi2 < w
            && nrow_off + jhi2 < cost.len()
            && (t0 + jhi2) * w + jhi2 < cost.len()
            && 2 * jhi2 + pp < dp0.len(),
        "dp_double_row_simd slice bounds mismatch"
    );
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() {
            // SAFETY: `cfg` guarantees NEON and slice bounds were asserted above.
            unsafe {
                neon::dp_double_row_neon(cost, w, nrow_off, jlo, jhi2, t0, pp, a0, tcz, dp0);
            }
            return true;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 && cost.len() < i32::MAX as usize {
            // SAFETY: Runtime CPUID verified `AVX512F`; `solve_slot_dp_inner` passes the bounds
            // its scalar loop reads, and `cost` indices fit `i32`.
            unsafe {
                x86_512::dp_double_row_avx512(cost, w, nrow_off, jlo, jhi2, t0, pp, a0, tcz, dp0);
            }
            return true;
        }
        if feats.avx2 && cost.len() < i32::MAX as usize {
            // SAFETY: Runtime CPUID verified `AVX2`; bounds match scalar and `cost` indices fit `i32`.
            unsafe {
                x86::dp_double_row_avx2(cost, w, nrow_off, jlo, jhi2, t0, pp, a0, tcz, dp0);
            }
            return true;
        }
    }
    let _ = (cost, w, nrow_off, jlo, jhi2, t0, pp, a0, tcz, dp0);
    false
}

/// Compact 16-byte per-symbol rANS encode slot for NEON transpose and rounded Q31 division.
#[cfg(any(target_arch = "aarch64", test))]
#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
pub(crate) struct RansEncSlot16 {
    pub(crate) x_max: u32,
    /// Rounded Q31 multiplier; all entries in one table have the same sign bit.
    pub(crate) mul32: u32,
    pub(crate) neg_sh: i32,
    /// Low 16 bits: probability scale minus frequency; high 16 bits: cumulative frequency.
    pub(crate) complement_cum: u32,
}

/// Struct-of-arrays and 16B-aligned slot encode tables of one static byte-rANS model.
pub(crate) struct RansEncTables {
    #[cfg(any(target_arch = "x86_64", test))]
    pub(crate) x_max: [u32; 256],
    #[cfg(any(target_arch = "x86_64", test))]
    pub(crate) freq: [u32; 256],
    #[cfg(any(target_arch = "x86_64", test))]
    pub(crate) cumfreq: [u32; 256],
    #[cfg(any(target_arch = "x86_64", test))]
    pub(crate) recip: [u64; 256],
    /// Packed AVX2 encode slot: `mul32 | ((freq | (cumfreq << 12) | (shift << 23)) << 32)`.
    #[cfg(target_arch = "x86_64")]
    pub(crate) avx2_pack: [u64; 256],
    #[cfg(any(target_arch = "aarch64", test))]
    pub(crate) slots16: [RansEncSlot16; 256],
}

/// Runs the 32-lane static byte-rANS encoder over `bm` with a SIMD kernel, pushing renormalization
/// words to `emitted_rev` in the exact same order as the scalar encoder. Returns `false` without
/// touching anything when no SIMD kernel applies.
#[inline]
pub(crate) fn encode_byte_rans_simd(
    bm: &[u8],
    flip: u8,
    tail_mask: u8,
    tables: &RansEncTables,
    states: &mut [u32; 32],
    emitted_rev: &mut Vec<u16>,
) -> bool {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        if !bm.is_empty() && !neon_disabled_for_tests() {
            let n_stripes = bm.len().div_ceil(32);
            emitted_rev.reserve(n_stripes * 32 + 16);
            // SAFETY: `aarch64` guarantees NEON, and `emitted_rev` has room for 16-word overhang.
            unsafe {
                let base = emitted_rev.len();
                let written = neon::encode_byte_rans_neon(
                    bm,
                    flip,
                    tail_mask,
                    &tables.slots16,
                    states,
                    emitted_rev.as_mut_ptr().add(base),
                );
                emitted_rev.set_len(base + written);
            }
            return true;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 && !bm.is_empty() {
            let n_stripes = bm.len().div_ceil(32);
            emitted_rev.reserve(n_stripes * 32 + 16);
            // SAFETY: Runtime CPUID verified the AVX-512 set, and `emitted_rev` has room for one
            // word per lane per stripe plus a 16-word store overhang.
            unsafe {
                let base = emitted_rev.len();
                let written = x86_512::encode_byte_rans_avx512(
                    bm,
                    flip,
                    tail_mask,
                    tables,
                    states,
                    emitted_rev.as_mut_ptr().add(base),
                );
                emitted_rev.set_len(base + written);
            }
            return true;
        }
        if feats.avx2 && feats.popcnt && !bm.is_empty() {
            let n_stripes = bm.len().div_ceil(32);
            emitted_rev.reserve(n_stripes * 32 + 16);
            // SAFETY: Runtime CPUID verified `AVX2`+`POPCNT`, and `emitted_rev` has room for one
            // word per lane per stripe plus a 16-word store overhang.
            unsafe {
                let base = emitted_rev.len();
                let written = x86::encode_byte_rans_avx2(
                    bm,
                    flip,
                    tail_mask,
                    tables,
                    states,
                    emitted_rev.as_mut_ptr().add(base),
                );
                emitted_rev.set_len(base + written);
            }
            return true;
        }
    }
    let _ = (bm, flip, tail_mask, tables, states, emitted_rev);
    false
}

/// Decodes a 32-lane static byte-rANS bitmap stream with SIMD when this CPU has a kernel for it.
/// Returns `None` without touching anything when it has none. Otherwise every byte of `out` is
/// written, `states` holds the final lane states and the result is the number of words read, or
/// an error when the stream runs out of renormalization words.
///
/// `table[slot]` packs `byte | bias << 8 | freq << 19` for each of the 2048 slots.
#[inline]
pub(crate) fn decode_byte_rans(
    states: &mut [u32; 32],
    table: &[u32; 2048],
    words: &[[u8; 2]],
    xor_mask: u8,
    rans_l: u32,
    out: &mut [MaybeUninit<u8>],
) -> Option<crate::error::Result<usize>> {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        if !neon_disabled_for_tests() {
            // SAFETY: `cfg` guarantees NEON; `has_sve` checks SVE before its entry point.
            // `out` holds `out.len()` bytes on this little-endian target.
            let read = unsafe {
                if has_sve() {
                    neon::decode_byte_rans_sve(
                        states,
                        table,
                        words,
                        xor_mask,
                        rans_l,
                        out.as_mut_ptr().cast(),
                        out.len(),
                    )
                } else {
                    neon::decode_byte_rans_neon(
                        states,
                        table,
                        words,
                        xor_mask,
                        rans_l,
                        out.as_mut_ptr().cast(),
                        out.len(),
                    )
                }
            };
            return Some(read.ok_or_else(|| {
                crate::error::pivco_err!("Truncated PIVCO byte-rANS renormalization word stream")
            }));
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: AVX-512 support was checked at runtime; `out` holds `out.len()` bytes.
            let read = unsafe {
                x86_512::decode_byte_rans_avx512(
                    states,
                    table,
                    words,
                    xor_mask,
                    rans_l,
                    out.as_mut_ptr().cast(),
                    out.len(),
                )
            };
            return Some(read.ok_or_else(|| {
                crate::error::pivco_err!("Truncated PIVCO byte-rANS renormalization word stream")
            }));
        }
        if feats.avx2 && feats.popcnt {
            // SAFETY: Runtime CPUID verified `avx2+popcnt`; `out` holds `out.len()` bytes.
            let read = unsafe {
                x86::decode_byte_rans_avx2(
                    states,
                    table,
                    words,
                    xor_mask,
                    rans_l,
                    out.as_mut_ptr().cast(),
                    out.len(),
                )
            };
            return Some(read.ok_or_else(|| {
                crate::error::pivco_err!("Truncated PIVCO byte-rANS renormalization word stream")
            }));
        }
    }
    let _ = (states, table, words, xor_mask, rans_l, out);
    None
}

/// Reverses `words_rev` (`u16` words) and writes them in little-endian byte order to `dst_bytes`.
///
/// # Safety
/// `dst_bytes` must be valid for `words_rev.len() * 2` byte writes.
#[inline]
pub(crate) unsafe fn reverse_copy_u16_le(words_rev: &[u16], dst_bytes: *mut u8) {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        if !neon_disabled_for_tests() {
            // SAFETY: `cfg` guarantees NEON on little-endian `aarch64`; caller upholds `dst_bytes`.
            unsafe { neon::reverse_copy_u16_le_neon(words_rev, dst_bytes) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if words_rev.len() >= 32 && feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set; caller upholds `dst_bytes`.
            unsafe { x86_512::reverse_copy_u16_le_avx512(words_rev, dst_bytes) };
            return;
        }
        if words_rev.len() >= 16 && feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2`; caller upholds `dst_bytes`.
            unsafe { x86::reverse_copy_u16_le_avx2(words_rev, dst_bytes) };
            return;
        }
    }
    for (idx, &word) in words_rev.iter().rev().enumerate() {
        let le = word.to_le_bytes();
        // SAFETY: `idx * 2 + 2 <= words_rev.len() * 2`.
        unsafe {
            *dst_bytes.add(idx * 2) = le[0];
            *dst_bytes.add(idx * 2 + 1) = le[1];
        }
    }
}

/// Counts `[w == 0, w == 1, w == 2, w == 3, w == 8]` where `w = (b ^ flip).count_ones()` across
/// `bytes` with SIMD when available, using zero stack memory.
#[inline]
pub(crate) fn count_pop01238_bytes(bytes: &[u8], flip: u8) -> [usize; 5] {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() && bytes.len() >= 16 {
            // SAFETY: `cfg` guarantees NEON.
            return unsafe { neon::count_pop01238_bytes_neon(bytes, flip) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512_hist {
            // SAFETY: Runtime CPUID verified `avx512f+bw+bitalg+bmi2+popcnt`.
            return unsafe { x86_512::count_pop01238_bytes_avx512(bytes, flip) };
        }
        if bytes.len() >= 32 && feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2`.
            return unsafe { x86::count_pop01238_bytes_avx2(bytes, flip) };
        }
    }
    count_pop01238_bytes_scalar(bytes, flip)
}

#[inline]
pub(crate) fn count_pop01238_bytes_scalar(bytes: &[u8], flip: u8) -> [usize; 5] {
    let mut totals = [0usize; 5];
    for &b in bytes {
        match POPCNT8[usize::from(b ^ flip)] {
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

/// Runs the `solve_slot_dp` 0/1 row knapsack sweep in SIMD registers when a target kernel is
/// available, returning `true` if handled.
#[expect(clippy::too_many_arguments)]
#[inline]
pub(crate) fn dp_sweep_row_compact_simd(
    row: &mut [f32],
    prow: &mut [MaybeUninit<u8>],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    a_row: &[f32; 9],
    tc1: f32,
    dpt_parity: &[f32],
    dpt_stride: usize,
) -> bool {
    let padded = (jcap + 4) & !3;
    assert!(
        jcap < 256
            && bmax <= 8
            && row.len() >= padded
            && prow.len() >= padded
            && dpt_stride >= padded
            && dpt_parity.len() >= (bmax + 1) * dpt_stride,
        "compact DP sweep slice bounds mismatch",
    );
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() {
            // SAFETY: `cfg` guarantees NEON and bounds were checked above.
            unsafe {
                neon::dp_sweep_row_compact_neon(
                    row, prow, jcap, border, bmax, a_row, tc1, dpt_parity, dpt_stride,
                );
            }
            return true;
        }
    }

    let _ = (
        row, prow, jcap, border, bmax, a_row, tc1, dpt_parity, dpt_stride,
    );
    false
}

#[cfg(test)]
pub(crate) mod test_only {
    #[cfg(all(target_arch = "aarch64", feature = "std"))]
    pub(crate) fn set_sve_disabled(disabled: bool) {
        super::DISABLE_SVE.with(|cell| cell.set(disabled));
    }

    use alloc::vec::Vec;

    pub(crate) fn popcount_bits_scalar(bm: &[u8], bit_len: usize) -> usize {
        super::popcount_bits_scalar(bm, bit_len)
    }

    pub(crate) fn merge_vec_vec_scalar(
        bm: &[u8],
        k: usize,
        left: &[u8],
        right: &[u8],
        out: &mut [u8],
    ) -> usize {
        super::merge_vec_vec_scalar(bm, k, left, right, out)
    }

    pub(crate) fn merge_cst_vec_scalar(
        bm: &[u8],
        k: usize,
        cst0: u8,
        vec_right: &[u8],
        out: &mut [u8],
    ) -> usize {
        super::merge_cst_vec_scalar(bm, k, cst0, vec_right, out)
    }

    pub(crate) fn merge_vec_cst_scalar(
        bm: &[u8],
        k: usize,
        vec_left: &[u8],
        cst1: u8,
        out: &mut [u8],
    ) -> usize {
        super::merge_vec_cst_scalar(bm, k, vec_left, cst1, out)
    }

    pub(crate) fn merge_cst_cst_scalar(bm: &[u8], k: usize, cst0: u8, cst1: u8, out: &mut [u8]) {
        super::merge_cst_cst_scalar(bm, k, cst0, cst1, out);
    }

    pub(crate) fn merge_cst_cstcst_scalar<const INVERT: bool>(
        bm_p: &[u8],
        bm_c: &[u8],
        k: usize,
        cst_sym: u8,
        s1: u8,
        s2: u8,
        out: &mut [u8],
    ) -> usize {
        assert!(bm_p.len() * 8 >= k, "bitmap too short for k={k}");
        let out = &mut out[..k];
        // SAFETY: `bm_p` covers `k` bits and `out` has length `k`.
        unsafe {
            super::merge_cst_cstcst_scalar_raw::<INVERT>(
                bm_p,
                bm_c,
                k,
                cst_sym,
                s1,
                s2,
                out.as_mut_ptr(),
            )
        }
    }

    pub(crate) fn unpack_flat_wide_scalar(
        d: u8,
        n: usize,
        packed: &[u8],
        c2s: &[u8; 256],
        out: &mut [u8],
    ) {
        super::unpack_flat_wide_scalar(d, n, packed, c2s, out);
    }

    pub(crate) fn unpack_flat_codes_scalar(
        d: u8,
        n: usize,
        packed: &[u8],
        c2s: &[u8; 64],
        out: &mut [u8],
    ) {
        super::unpack_flat_codes_scalar(d, n, packed, c2s, out);
    }

    pub(crate) fn partition_ranks_by_pivot(
        ranks: &[u8],
        pivot_rank: u8,
        bm_out: &mut [u8],
        left_out: &mut [u8],
        right_out: &mut [u8],
    ) -> usize {
        super::partition_ranks_by_pivot(ranks, pivot_rank, bm_out, left_out, right_out)
    }

    pub(crate) fn partition_ranks_scalar(
        ranks: &[u8],
        pivot_rank: u8,
        bm_out: &mut [u8],
        left_out: &mut [u8],
        right_out: &mut [u8],
    ) -> usize {
        super::partition_ranks_scalar(ranks, pivot_rank, bm_out, left_out, right_out)
    }

    pub(crate) fn map_bytes_lut_scalar(input: &[u8], lut: &[u8; 256], out: &mut [u8]) -> bool {
        super::map_bytes_lut_scalar(input, lut, out)
    }

    pub(crate) fn pack_flat_codes_scalar(d: u8, ranks: &[u8], base_rank: u8, dst: &mut Vec<u8>) {
        super::pack_flat_codes_scalar(d, ranks, base_rank, dst);
    }

    pub(crate) fn pack_64_bytes01_scalar(bytes01: &[u8]) -> u64 {
        super::pack_64_bytes01_scalar(bytes01)
    }

    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    pub(crate) fn has_avx512() -> bool {
        super::x86::features().avx512
    }

    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    pub(crate) fn has_avx2() -> bool {
        super::x86::features().avx2
    }

    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    pub(crate) fn set_avx512_disabled(disabled: bool) {
        super::x86::DISABLE_AVX512.with(|cell| cell.set(disabled));
    }

    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    pub(crate) fn set_avx2_disabled(disabled: bool) {
        super::x86::DISABLE_AVX2.with(|cell| cell.set(disabled));
    }

    #[cfg(all(target_arch = "aarch64", feature = "std"))]
    pub(crate) fn set_neon_disabled(disabled: bool) {
        super::DISABLE_NEON_FAST.with(|cell| cell.set(disabled));
    }
}

/// Exact code-weight sum for one byte block. Length <= 32768 and weights <= 11 ensure
/// that the NEON kernel's eight u16 lanes cannot overflow (each is at most 45056).
pub(crate) fn sum_byte_code_lengths(src: &[u8], lens: &[u8; 256]) -> usize {
    debug_assert!(src.len() <= 32768 && lens.iter().all(|&x| x <= 11));
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if !neon_disabled_for_tests() && src.len() >= 16 {
        // SAFETY: NEON is guaranteed by cfg; input length and weights satisfy the lane bound.
        return unsafe { neon::sum_byte_code_lengths_neon(src, lens) };
    }
    src.iter()
        .map(|&sym| usize::from(lens[usize::from(sym)]))
        .sum()
}

#[cfg(test)]
mod constant_density_tests {
    use super::{merge_cst_side, merge_cst_side_in_arena};

    fn check<const INVERT: bool>() {
        for n in [0usize, 1, 15, 16, 17, 63, 64, 65, 127, 128, 129, 512] {
            for stride in [1usize, 2, 4, 8, 16, 64] {
                let mut bm = alloc::vec![0; n.div_ceil(8)];
                let mut count = 0;
                for i in 0..n {
                    let take = i % stride == 0;
                    count += usize::from(take);
                    if take ^ INVERT {
                        bm[i / 8] |= 1 << (i % 8);
                    }
                }
                for hint in [0, count, n, usize::MAX] {
                    for available in [0, count.saturating_sub(1), count, n + 16] {
                        let values: alloc::vec::Vec<u8> = (0..available)
                            .map(|i| u8::try_from(i % 251 + 1).unwrap())
                            .collect();
                        let mut expected = alloc::vec::Vec::with_capacity(n);
                        let mut cursor = 0;
                        for i in 0..n {
                            if i % stride == 0 {
                                expected.push(values.get(cursor).copied().unwrap_or(0));
                                cursor += 1;
                            } else {
                                expected.push(193);
                            }
                        }
                        let mut out = alloc::vec![0xa5; n + 16];
                        assert_eq!(
                            merge_cst_side::<INVERT>(&bm, n, 193, &values, hint, &mut out),
                            count
                        );
                        assert_eq!(&out[..n], expected);
                        assert!(out[n..].iter().all(|&x| x == 0xa5));
                        if available >= count {
                            let offset = n - count;
                            let mut arena = alloc::vec![0xa5; n + 32 + available];
                            arena[offset..offset + available].copy_from_slice(&values);
                            let suffix = arena[n..].to_vec();
                            assert_eq!(
                                merge_cst_side_in_arena::<INVERT>(
                                    &bm, n, 193, 0, offset, hint, &mut arena
                                ),
                                count
                            );
                            assert_eq!(&arena[..n], expected);
                            assert_eq!(&arena[n..], suffix);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn constant_density_hint_preserves_bounds_and_consumption() {
        check::<false>();
        check::<true>();
    }
}

/// Whether the deferred rANS/constant-side merge has a native implementation.
pub(crate) fn has_rans_merge() -> bool {
    cfg!(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))
}

/// # Safety
/// `values` covers `readable` initialized bytes; `out` covers `len` writable bytes.
/// Positive aliases have the same contract as `merge_cst_side_count_raw`.
#[expect(clippy::too_many_arguments)]
pub(crate) unsafe fn decode_byte_rans_merge_raw<const INVERT: bool>(
    states: &mut [u32; 32],
    table: &[u32; 2048],
    words: &[[u8; 2]],
    xor_mask: u8,
    rans_l: u32,
    len: usize,
    constant: u8,
    values: *const u8,
    readable: usize,
    out: *mut u8,
) -> Option<crate::error::Result<(usize, usize)>> {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    if !neon_disabled_for_tests() {
        // SAFETY: NEON is enabled; has_sve checks SVE. Pointer bounds come from the caller.
        let result = unsafe {
            if has_sve() {
                neon::decode_byte_rans_merge_sve::<INVERT>(
                    states, table, words, xor_mask, rans_l, len, constant, values, readable, out,
                )
            } else {
                neon::decode_byte_rans_merge_neon::<INVERT>(
                    states, table, words, xor_mask, rans_l, len, constant, values, readable, out,
                )
            }
        };
        return Some(result.ok_or_else(|| {
            crate::error::pivco_err!("Truncated PIVCO byte-rANS renormalization word stream")
        }));
    }
    let _ = (
        states, table, words, xor_mask, rans_l, len, constant, values, readable, out,
    );
    None
}

/// # Safety
/// Bounded input/output pointers, with positive source aliases permitted.
pub(crate) unsafe fn merge_rans_fallback<const INVERT: bool>(
    bitmap: &[u8],
    len: usize,
    constant: u8,
    values: *const u8,
    readable: usize,
    out: *mut u8,
) -> usize {
    // SAFETY: Caller supplies the same bounds as merge_cst_side_raw.
    unsafe { merge_cst_side_raw::<INVERT>(bitmap, len, constant, values, readable, out) }
}
