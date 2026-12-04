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

/// Compresses the indices `0..8` where `(mask >> j) & 1 == 0` (left partition).
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    target_arch = "x86_64"
))]
static COMPRESS_LEFT_TAB: AlignedU8Table8 = build_compress_tab(false);

/// Compresses the indices `0..8` where `(mask >> j) & 1 == 1` (right partition).
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    target_arch = "x86_64"
))]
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

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    target_arch = "x86_64"
))]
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

/// Counts exact occurrences `[c0, c1, c2, c3]` of `(00, 01, 10, 11)` (`(plane0_bit << 1) |
/// plane1_bit`) in the first `k` bits of `(plane0, plane1)`.
#[inline]
pub(crate) fn quad_counts(plane0: &[u8], plane1: &[u8], k: usize) -> [usize; 4] {
    if k == 0 {
        return [0; 4];
    }
    let nbytes = k.div_ceil(8);
    debug_assert!(plane0.len() >= nbytes && plane1.len() >= nbytes);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests()
            && (64..=524_280).contains(&k)
            && plane0.len() >= nbytes
            && plane1.len() >= nbytes
        {
            // SAFETY: `cfg` guarantees NEON; `plane0` and `plane1` cover `k` bits.
            return unsafe { neon::quad_counts_neon(plane0, plane1, k) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if plane0.len() >= nbytes && plane1.len() >= nbytes {
            let feats = x86::features();
            if feats.avx512_vpopcnt {
                // SAFETY: Runtime CPUID verified `avx512f+bw+vpopcntdq`; planes cover `k` bits.
                return unsafe { x86_512::quad_counts_avx512(plane0, plane1, k) };
            }
            if k >= 64 && feats.popcnt {
                // SAFETY: Runtime CPUID verified `popcnt`; planes cover `k` bits.
                return unsafe { x86::quad_counts_x86(plane0, plane1, k) };
            }
        }
    }
    quad_counts_scalar(plane0, plane1, k)
}

#[inline]
pub(crate) fn quad_counts_scalar(plane0: &[u8], plane1: &[u8], k: usize) -> [usize; 4] {
    let full_bytes = k >> 3;
    let rem_bits = k & 7;
    let mut s_p0 = 0usize;
    let mut s_p1 = 0usize;
    let mut s_3 = 0usize;
    let (c0_u64, t0) = plane0[..full_bytes].as_chunks::<8>();
    let (c1_u64, t1) = plane1[..full_bytes].as_chunks::<8>();
    for (&a, &b) in c0_u64.iter().zip(c1_u64.iter()) {
        let w0 = u64::from_le_bytes(a);
        let w1 = u64::from_le_bytes(b);
        s_p0 += w0.count_ones() as usize;
        s_p1 += w1.count_ones() as usize;
        s_3 += (w0 & w1).count_ones() as usize;
    }
    for (&b0, &b1) in t0.iter().zip(t1.iter()) {
        s_p0 += usize::from(POPCNT8[usize::from(b0)]);
        s_p1 += usize::from(POPCNT8[usize::from(b1)]);
        s_3 += usize::from(POPCNT8[usize::from(b0 & b1)]);
    }
    if rem_bits > 0 {
        let mask = (1u8 << rem_bits) - 1;
        let b0 = plane0[full_bytes] & mask;
        let b1 = plane1[full_bytes] & mask;
        s_p0 += usize::from(POPCNT8[usize::from(b0)]);
        s_p1 += usize::from(POPCNT8[usize::from(b1)]);
        s_3 += usize::from(POPCNT8[usize::from(b0 & b1)]);
    }
    let c3 = s_3;
    let c2 = s_p0 - s_3;
    let c1 = s_p1 - s_3;
    let c0 = k - (s_p0 + s_p1 - s_3);
    [c0, c1, c2, c3]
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
    if x86::features().avx512 {
        // SAFETY: Runtime CPUID verified the AVX-512 set; preconditions as above.
        return unsafe {
            x86_512::merge_vec_vec_avx512(bm, k, l_base, l_len, r_base, r_len, out_ptr)
        };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if l_len >= 16 && r_len >= 16 {
            let feats = x86::features();
            if feats.avx2 && feats.popcnt {
                // SAFETY: Runtime CPUID verified `avx2+popcnt`; preconditions as above.
                return unsafe {
                    x86::merge_vec_vec_avx2(bm, k, l_base, l_len, r_base, r_len, out_ptr)
                };
            }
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
                neon::merge_cst_side_neon::<INVERT>(bm, k, cst_sym, v_base, v_len, out_ptr)
            };
        }
    }
    #[cfg(target_arch = "x86_64")]
    if x86::features().avx512 {
        // SAFETY: Runtime CPUID verified the AVX-512 set; preconditions as above.
        return unsafe {
            x86_512::merge_cst_side_avx512::<INVERT>(bm, k, cst_sym, v_base, v_len, out_ptr)
        };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if v_len >= 16 {
            let feats = x86::features();
            if feats.avx2 && feats.popcnt {
                // SAFETY: Runtime CPUID verified `avx2+popcnt`; preconditions as above.
                return unsafe {
                    x86::merge_cst_side_avx2::<INVERT>(bm, k, cst_sym, v_base, v_len, out_ptr)
                };
            }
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

/// Disjoint constant-plus-vector merge writing `k` bytes to `out[..k]` and returning the count of
/// vector elements selected by `bm[..k]` (`popcount(bm, k)` for `INVERT == false`,
/// `k - popcount(bm, k)` for `INVERT == true`).
#[inline]
pub(crate) fn merge_cst_side<const INVERT: bool>(
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    vec_in: &[u8],
    out: &mut [u8],
) -> usize {
    assert!(bm.len() >= k.div_ceil(8), "bitmap too short for k={k}");
    let out = &mut out[..k];
    // SAFETY: Disjoint slices; `bm` covers `k` bits, `out` has length `k`, and reads clamp to
    // `vec_in.len()`.
    unsafe {
        merge_cst_side_raw::<INVERT>(
            bm,
            k,
            cst_sym,
            vec_in.as_ptr(),
            vec_in.len(),
            out.as_mut_ptr(),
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
        merge_cst_side_raw::<INVERT>(
            bm,
            k,
            cst_sym,
            base.add(src_off).cast_const(),
            v_len,
            base.add(dst_off),
        )
    }
}

/// Bottom-up merge where `left` is a constant leaf symbol `cst0` and `right` is a decoded buffer
/// `vec_right`, returning `vc`, the count of `1`-bits in `bm[0..k]`.
#[inline]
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

/// Portable scalar implementation of [`merge_cst_vec`].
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

/// Portable scalar implementation of [`merge_vec_cst`].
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
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if x86::features().avx512 {
        // SAFETY: Runtime CPUID verified the AVX-512 set; `bm` covers `k` bits and `out.len() == k`.
        unsafe { x86_512::merge_cst_cst_avx512(bm, k, cst0, cst1, out.as_mut_ptr()) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86::features().avx2 {
            // SAFETY: Runtime CPUID verified `avx2`; `bm` covers `k` bits and `out.len() == k`.
            unsafe { x86::merge_cst_cst_avx2(bm, k, cst0, cst1, out) };
            return;
        }
    }
    #[allow(unreachable_code)]
    merge_cst_cst_scalar(bm, k, cst0, cst1, out);
}

/// Portable scalar implementation of [`merge_cst_cst`].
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
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set; caller guarantees bounds.
            return unsafe {
                x86_512::merge_cst_cstcst_avx512::<INVERT>(bm_p, bm_c, k, cst_sym, s1, s2, out_ptr)
            };
        }
        if k >= 16 && feats.avx2 && feats.popcnt {
            // SAFETY: Runtime CPUID verified `avx2+popcnt`; caller guarantees bounds.
            return unsafe {
                x86::merge_cst_cstcst_avx2::<INVERT>(bm_p, bm_c, k, cst_sym, s1, s2, out_ptr)
            };
        }
    }
    // SAFETY: Caller guarantees `bm_p` and `out_ptr` bounds.
    unsafe { merge_cst_cstcst_scalar_raw::<INVERT>(bm_p, bm_c, k, cst_sym, s1, s2, out_ptr) }
}

/// 4-way (`RawQuad`) bottom-up merge reading active `Vec` grandchildren from `other[src_offs[q]..]`
/// and writing `k` merged bytes to `out[..k]`, returning the exact observed counts `[c0, c1, c2, c3]`.
#[inline]
#[expect(clippy::too_many_arguments)]
pub(crate) fn merge_quad(
    plane0: &[u8],
    plane1: &[u8],
    k: usize,
    vec_mask: u8,
    leaf_c2s: [u8; 4],
    other: &[u8],
    src_offs: [usize; 4],
    out: &mut [u8],
) -> [usize; 4] {
    let out = &mut out[..k];
    assert!(
        plane0.len() * 8 >= k && plane1.len() * 8 >= k,
        "quad bitmap too short for k={k}"
    );
    let mut streams = [core::ptr::null::<u8>(); 4];
    let mut caps = [0usize; 4];
    for q in 0..4 {
        if ((vec_mask >> q) & 1) != 0 {
            assert!(
                src_offs[q] <= other.len() && leaf_c2s[q] == 0,
                "invalid RawQuad stream offset or leaf_c2s"
            );
            // SAFETY: `src_offs[q] <= other.len()`.
            streams[q] = unsafe { other.as_ptr().add(src_offs[q]) };
            caps[q] = other.len() - src_offs[q];
        }
    }
    // SAFETY: `out` holds `k` writable bytes, `plane0`/`plane1` cover `k` bits, and each active
    // stream is valid for `caps[q]` readable bytes.
    unsafe {
        merge_quad_raw(
            plane0,
            plane1,
            k,
            vec_mask,
            leaf_c2s,
            streams,
            caps,
            out.as_mut_ptr(),
        )
    }
}

/// In-arena 4-way (`RawQuad`) bottom-up merge reading active `Vec` grandchildren from
/// `arena[src_offs[q]..]` and writing `k` merged bytes to `arena[dst_off..dst_off + k]`.
#[inline]
#[expect(clippy::too_many_arguments)]
pub(crate) fn merge_quad_in_arena(
    plane0: &[u8],
    plane1: &[u8],
    k: usize,
    vec_mask: u8,
    leaf_c2s: [u8; 4],
    dst_off: usize,
    src_offs: [usize; 4],
    arena: &mut [u8],
) -> [usize; 4] {
    assert!(
        plane0.len() * 8 >= k && plane1.len() * 8 >= k,
        "quad bitmap too short for k={k}"
    );
    assert!(dst_off + k <= arena.len(), "RawQuad dst_off out of bounds");
    let base = arena.as_mut_ptr();
    let mut streams = [core::ptr::null::<u8>(); 4];
    let mut caps = [0usize; 4];
    for q in 0..4 {
        if ((vec_mask >> q) & 1) != 0 {
            assert!(
                src_offs[q] <= arena.len() && leaf_c2s[q] == 0,
                "invalid RawQuad arena stream offset or leaf_c2s"
            );
            // SAFETY: `src_offs[q] <= arena.len()`.
            streams[q] = unsafe { base.add(src_offs[q]).cast_const() };
            caps[q] = arena.len() - src_offs[q];
        }
    }
    // SAFETY: All pointers derive from `base` within `arena.len()`.
    unsafe {
        merge_quad_raw(
            plane0,
            plane1,
            k,
            vec_mask,
            leaf_c2s,
            streams,
            caps,
            base.add(dst_off),
        )
    }
}

/// In-place 4-way (`RawQuad`) merge for a single active grandchild `aq` residing at `out[sub_off..]`,
/// writing `k` merged bytes to `out[..k]`.
#[inline]
pub(crate) fn merge_quad_in_place_single(
    plane0: &[u8],
    plane1: &[u8],
    k: usize,
    aq: usize,
    sub_off: usize,
    leaf_c2s: [u8; 4],
    out: &mut [u8],
) -> [usize; 4] {
    assert!(
        plane0.len() * 8 >= k && plane1.len() * 8 >= k,
        "quad bitmap too short for k={k}"
    );
    assert!(
        aq < 4 && sub_off <= out.len() && out.len() >= k && leaf_c2s[aq] == 0,
        "invalid in-place RawQuad single-child bounds"
    );
    let mut streams = [core::ptr::null::<u8>(); 4];
    let mut caps = [0usize; 4];
    let out_ptr = out.as_mut_ptr();
    caps[aq] = out.len() - sub_off;
    // SAFETY: `streams[aq]` derives from `out_ptr` at `sub_off <= out.len()` with `caps[aq]`
    // readable bytes, and `out_ptr` holds `>= k` writable bytes.
    unsafe {
        streams[aq] = out_ptr.add(sub_off).cast_const();
        merge_quad_raw(
            plane0,
            plane1,
            k,
            1u8 << aq,
            leaf_c2s,
            streams,
            caps,
            out_ptr,
        )
    }
}

#[inline]
#[expect(clippy::too_many_arguments)]
unsafe fn merge_quad_raw(
    plane0: &[u8],
    plane1: &[u8],
    k: usize,
    vec_mask: u8,
    leaf_c2s: [u8; 4],
    streams: [*const u8; 4],
    caps: [usize; 4],
    out_ptr: *mut u8,
) -> [usize; 4] {
    if k == 0 {
        return [0; 4];
    }
    debug_assert!(plane0.len() * 8 >= k && plane1.len() * 8 >= k);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() {
            let all_ge16 = (0..4).all(|q| ((vec_mask >> q) & 1) == 0 || caps[q] >= 16);
            if all_ge16 {
                // SAFETY: `cfg` guarantees NEON; caller guarantees `plane0`, `plane1`, `streams`,
                // and `out_ptr` bounds, and every active `Vec` stream has `caps[q] >= 16`.
                return unsafe {
                    neon::merge_quad_neon(
                        plane0, plane1, k, vec_mask, leaf_c2s, streams, caps, out_ptr,
                    )
                };
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set; caller guarantees bounds.
            return unsafe {
                x86_512::merge_quad_avx512(
                    plane0, plane1, k, vec_mask, leaf_c2s, streams, caps, out_ptr,
                )
            };
        }
        if k >= 16 && feats.avx2 && feats.popcnt {
            // SAFETY: Runtime CPUID verified `avx2+popcnt`; caller guarantees bounds.
            return unsafe {
                x86::merge_quad_avx2(
                    plane0, plane1, k, vec_mask, leaf_c2s, streams, caps, out_ptr,
                )
            };
        }
    }
    // SAFETY: Caller guarantees valid pointer/slice bounds; tail clamps within `caps[q]`.
    unsafe {
        merge_quad_tail_scalar(
            plane0, plane1, 0, k, vec_mask, leaf_c2s, streams, caps, [0; 4], out_ptr,
        )
    }
}

#[inline]
#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn merge_quad_tail_scalar(
    plane0: &[u8],
    plane1: &[u8],
    mut idx: usize,
    k: usize,
    vec_mask: u8,
    leaf_c2s: [u8; 4],
    streams: [*const u8; 4],
    caps: [usize; 4],
    mut counts: [usize; 4],
    out_ptr: *mut u8,
) -> [usize; 4] {
    while idx < k {
        let byte_idx = idx >> 3;
        let bit_off = idx & 7;
        let b0 = (plane0[byte_idx] >> bit_off) & 1;
        let b1 = (plane1[byte_idx] >> bit_off) & 1;
        let q = usize::from((b0 << 1) | b1);
        let cur = counts[q];
        counts[q] = cur + 1;
        let val = if ((vec_mask >> q) & 1) != 0 {
            if cur < caps[q] {
                // SAFETY: `cur < caps[q]`.
                unsafe { *streams[q].add(cur) }
            } else {
                0
            }
        } else {
            leaf_c2s[q]
        };
        // SAFETY: `idx < k` and `out_ptr` holds `k` bytes.
        unsafe { *out_ptr.add(idx) = val };
        idx += 1;
    }
    counts
}

/// Counts `r >= pivot_rank` across 4 stratified 16-byte slices (`64` elements total) of `ranks`
/// (`ranks.len() >= 64`), used as an `O(1)` skew pre-filter before `part_quad` in `PHA` mode.
#[inline]
pub(crate) fn quad_stratified64(ranks: &[u8], piv_l: u8, piv_p: u8, piv_r: u8) -> [usize; 4] {
    let n = ranks.len();
    debug_assert!(n >= 64);
    debug_assert!(piv_l < piv_p && piv_p < piv_r);
    let o1 = (n / 3) & !15;
    let o2 = ((2 * n) / 3) & !15;
    let o3 = n - 16;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() {
            // SAFETY: `cfg` guarantees NEON and `0, o1, o2, o3 <= n - 16`.
            return unsafe {
                neon::quad_stratified64_neon(ranks.as_ptr(), o1, o2, o3, piv_l, piv_p, piv_r)
            };
        }
    }
    let mut c = [0usize; 4];
    for base in [0, o1, o2, o3] {
        for &r in &ranks[base..base + 16] {
            let b0 = usize::from(r >= piv_p);
            let b1 = if b0 != 0 {
                usize::from(r >= piv_r)
            } else {
                usize::from(r >= piv_l)
            };
            c[(b0 << 1) | b1] += 1;
        }
    }
    c
}

/// 1-pass 4-way (`RawQuad`) partition writing `plane0` / `plane1` bitplanes and routing each active
/// grandchild `q` (`(emit_mask >> q) & 1 != 0`) into `alt_buf[slot_of[q] * stride..]`.
#[inline]
#[expect(clippy::too_many_arguments)]
pub(crate) fn part_quad(
    ranks: &[u8],
    piv_l: u8,
    piv_p: u8,
    piv_r: u8,
    plane0_out: &mut [u8],
    plane1_out: &mut [u8],
    emit_mask: u8,
    alt_buf: &mut [u8],
    slot_of: [usize; 4],
    stride: usize,
) -> [usize; 4] {
    let len = ranks.len();
    if len == 0 {
        return [0; 4];
    }
    let nbytes = len.div_ceil(8);
    assert!(
        plane0_out.len() >= nbytes && plane1_out.len() >= nbytes,
        "part_quad bitplane buffer too short"
    );
    assert!(
        piv_l < piv_p && piv_p < piv_r,
        "part_quad pivots out of order"
    );
    assert!(
        emit_mask == 0 || stride >= len + PARTITION_SLACK,
        "part_quad stride too small"
    );
    let alt_base = alt_buf.as_mut_ptr();
    let mut out_ptrs = [core::ptr::null_mut::<u8>(); 4];
    for q in 0..4 {
        if ((emit_mask >> q) & 1) != 0 {
            let end = (slot_of[q] + 1).checked_mul(stride);
            assert!(
                end.is_some_and(|e| e <= alt_buf.len()),
                "part_quad alt_buf too short"
            );
            for prev in 0..q {
                if ((emit_mask >> prev) & 1) != 0 {
                    assert_ne!(slot_of[q], slot_of[prev], "duplicate part_quad slot");
                }
            }
            // SAFETY: `slot_of[q] * stride + stride <= alt_buf.len()` and active slots are distinct.
            out_ptrs[q] = unsafe { alt_base.add(slot_of[q] * stride) };
        }
    }
    // SAFETY: All bounds and disjointness invariants were checked above.
    unsafe {
        part_quad_raw(
            ranks, piv_l, piv_p, piv_r, plane0_out, plane1_out, emit_mask, out_ptrs,
        )
    }
}

#[inline]
#[expect(clippy::too_many_arguments)]
unsafe fn part_quad_raw(
    ranks: &[u8],
    piv_l: u8,
    piv_p: u8,
    piv_r: u8,
    plane0_out: &mut [u8],
    plane1_out: &mut [u8],
    emit_mask: u8,
    out_ptrs: [*mut u8; 4],
) -> [usize; 4] {
    let len = ranks.len();
    if len == 0 {
        return [0; 4];
    }
    let nbytes = len.div_ceil(8);
    debug_assert!(plane0_out.len() >= nbytes && plane1_out.len() >= nbytes);
    debug_assert!(piv_l < piv_p && piv_p < piv_r);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() && len >= 16 {
            // SAFETY: `cfg` guarantees NEON; caller guarantees `plane0_out`, `plane1_out`, and
            // `out_ptrs` bounds.
            return unsafe {
                neon::part_quad_neon(
                    ranks,
                    piv_l,
                    piv_p,
                    piv_r,
                    &mut plane0_out[..nbytes],
                    &mut plane1_out[..nbytes],
                    emit_mask,
                    out_ptrs,
                )
            };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set; caller guarantees `out_ptrs` have
            // `PARTITION_SLACK` (`64`) bytes of trailing slack past `len`.
            return unsafe {
                x86_512::part_quad_avx512(
                    ranks,
                    piv_l,
                    piv_p,
                    piv_r,
                    &mut plane0_out[..nbytes],
                    &mut plane1_out[..nbytes],
                    emit_mask,
                    out_ptrs,
                )
            };
        }
        if len >= 16 && feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2`; caller guarantees `out_ptrs` have
            // `PARTITION_SLACK` bytes of trailing slack past `len`.
            return unsafe {
                x86::part_quad_avx2(
                    ranks,
                    piv_l,
                    piv_p,
                    piv_r,
                    &mut plane0_out[..nbytes],
                    &mut plane1_out[..nbytes],
                    emit_mask,
                    out_ptrs,
                )
            };
        }
    }
    // SAFETY: Caller guarantees valid pointer/slice bounds.
    unsafe {
        part_quad_scalar_raw(
            ranks,
            piv_l,
            piv_p,
            piv_r,
            &mut plane0_out[..nbytes],
            &mut plane1_out[..nbytes],
            emit_mask,
            out_ptrs,
        )
    }
}

#[inline]
#[expect(clippy::too_many_arguments)]
unsafe fn part_quad_scalar_raw(
    ranks: &[u8],
    piv_l: u8,
    piv_p: u8,
    piv_r: u8,
    plane0_out: &mut [u8],
    plane1_out: &mut [u8],
    emit_mask: u8,
    out_ptrs: [*mut u8; 4],
) -> [usize; 4] {
    plane0_out.fill(0);
    plane1_out.fill(0);
    let mut counts = [0usize; 4];
    for (idx, &r) in ranks.iter().enumerate() {
        let b0 = u8::from(r >= piv_p);
        let b1 = if b0 != 0 {
            u8::from(r >= piv_r)
        } else {
            u8::from(r >= piv_l)
        };
        let bit = 1u8 << (idx & 7);
        if b0 != 0 {
            plane0_out[idx >> 3] |= bit;
        }
        if b1 != 0 {
            plane1_out[idx >> 3] |= bit;
        }
        let q = usize::from((b0 << 1) | b1);
        let c = counts[q];
        counts[q] = c + 1;
        if ((emit_mask >> q) & 1) != 0 {
            // SAFETY: `c < ranks.len()` and `out_ptrs[q]` holds `ranks.len() + PARTITION_SLACK`.
            unsafe { *out_ptrs[q].add(c) = r };
        }
    }
    counts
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
        if x86::features().avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set, `packed` covers `n` codes and
            // `out.len() == n`.
            unsafe { x86_512::unpack_flat_avx512(d, n, packed, c2s_64, out.as_mut_ptr()) };
            return;
        }
        if x86::features().avx2 {
            match d {
                2 if n >= 16 => {
                    // SAFETY: Runtime CPUID verified `avx2` and `out.len() == n`.
                    unsafe { x86::unpack_flat_d2_avx2(n, packed, c2s_64, out) };
                    return;
                }
                3 if n >= 16 => {
                    // SAFETY: Runtime CPUID verified `avx2` and `out.len() == n`.
                    unsafe { x86::unpack_flat_d3_avx2(n, packed, c2s_64, out) };
                    return;
                }
                4 if n >= 64 => {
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
fn unpack_flat_wide(d: u8, n: usize, packed: &[u8], c2s: &[u8; 256], out: &mut [u8]) {
    if d == 8 {
        let codes = &packed[..n];
        if c2s.iter().enumerate().all(|(i, &s)| usize::from(s) == i) {
            out.copy_from_slice(codes);
        } else {
            map_bytes_lut(codes, c2s, out);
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
        if x86::features().avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set, `packed` covers `n` codes and
            // `out.len() == n`.
            unsafe { x86_512::unpack_flat_d7_avx512(n, packed, c2s, out.as_mut_ptr()) };
            return;
        }
        if packed.len() >= (n * usize::from(d)).div_ceil(8) && x86::features().avx2 {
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
                neon::partition_ranks_neon::<EMIT_LEFT, EMIT_RIGHT>(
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
        {
            // SAFETY: Runtime CPUID verified `avx2`.
            return unsafe {
                x86::partition_ranks_avx2::<EMIT_LEFT, EMIT_RIGHT>(
                    r_ptr, len, pivot_rank, bm_out, l_dst, r_dst,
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
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if bytes.len() >= 4096 {
            // SAFETY: `aarch64` guarantees NEON.
            unsafe { neon::accumulate_histogram_neon(bytes, counts) };
            return true;
        }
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

/// Writes `lut[input[i]]` into `out[i]` and returns `true` if any written byte equals `0xFF`.
///
/// Encoders map absent symbols to `0xFF`, so the result flags a symbol that may be missing from
/// the tree. When the tree holds all 256 symbols, `0xFF` is also the last real rank, so a `true`
/// result is not proof of a missing symbol: callers must check the tree's symbol count first.
#[inline]
pub(crate) fn map_bytes_lut(input: &[u8], lut: &[u8; 256], out: &mut [u8]) -> bool {
    let out = &mut out[..input.len()];
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `aarch64` guarantees NEON and `out.len() == input.len()`.
        return unsafe { neon::map_bytes_lut_neon(input, lut, out) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86::features().avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set and `out.len() == input.len()`.
            return unsafe { x86_512::map_bytes_lut_avx512(input, lut, out) };
        }
        if x86::features().avx2 && input.len() >= 64 {
            // SAFETY: Runtime CPUID verified `avx2` and `out.len() == input.len()`.
            return unsafe { x86::map_bytes_lut_avx2(input, lut, out) };
        }
    }
    #[allow(unreachable_code)]
    map_bytes_lut_scalar(input, lut, out)
}

/// Portable scalar implementation of [`map_bytes_lut`].
#[inline]
fn map_bytes_lut_scalar(input: &[u8], lut: &[u8; 256], out: &mut [u8]) -> bool {
    let out = &mut out[..input.len()];
    let mut hit = 0u8;
    for (d, &s) in out.iter_mut().zip(input) {
        let v = lut[usize::from(s)];
        hit |= u8::from(v == 0xFF);
        *d = v;
    }
    hit != 0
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
        if d == 7 && len >= 64 && x86::features().avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set and `out_ptr` holds `nbytes` bytes.
            done = unsafe { x86_512::pack_flat_d7_avx512(ranks, base_rank, out_ptr) };
        }
        if len >= 32 && d <= 6 && x86::features().avx2 {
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
        return unsafe { neon::pack_64_bytes01_neon(chunk64) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86::features().avx2 {
            // SAFETY: Runtime CPUID verified `avx2` and `chunk64.len() == 64`.
            return unsafe { x86::pack_64_bytes01_avx2(chunk64) };
        }
    }
    #[allow(unreachable_code)]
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
    /// Lets tests verify NEON slot-DP sweeps against the scalar fallback on `aarch64`.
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

/// Runs the `solve_slot_dp` 0/1 row knapsack sweep in SIMD registers when `jcap < 36` and a target
/// kernel is available, returning `true` if handled.
#[expect(clippy::too_many_arguments)]
#[inline]
pub(crate) fn dp_sweep_row_simd(
    row: &mut [f32],
    prow: &mut [MaybeUninit<u16>],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    level: usize,
    lam: f64,
    kap: &[f64],
    tc1: f32,
    dpt_parity: &[f32],
    dpt_stride: usize,
) -> bool {
    assert!(
        row.len() > jcap
            && prow.len() > jcap
            && kap.len() > bmax
            && dpt_parity.len() >= (bmax + 1) * dpt_stride,
        "dp_sweep_row_simd slice bounds mismatch"
    );
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if jcap < 36 && dpt_stride >= 36 && !neon_disabled_for_tests() {
            // SAFETY: `cfg` guarantees NEON and slice bounds were asserted above.
            unsafe {
                neon::dp_sweep_row_neon(
                    row, prow, jcap, border, bmax, level, lam, kap, tc1, dpt_parity, dpt_stride,
                );
            }
            return true;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86::features().avx512 && dp_sweep_avx512_enabled() {
            // SAFETY: Runtime CPUID verified `AVX512F`+`BW`+`VL`; `row` and `prow` hold `jcap + 1`
            // elements and `solve_slot_dp_inner` sizes every `dpt` row to `dpt_stride > jcap`.
            unsafe {
                x86_512::dp_sweep_row_avx512(
                    row, prow, jcap, border, bmax, level, lam, kap, tc1, dpt_parity, dpt_stride,
                );
            }
            return true;
        }
    }
    let _ = (
        row, prow, jcap, border, bmax, level, lam, kap, tc1, dpt_parity, dpt_stride,
    );
    false
}
/// Runs one destination row of the `solve_slot_dp` doubling transition with a SIMD kernel,
/// returning `false` without touching `cost` when none applies.
#[expect(clippy::too_many_arguments)]
#[inline]
pub(crate) fn dp_double_row_simd(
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
        jhi2 < w
            && nrow_off + jhi2 < cost.len()
            && (t0 + jhi2) * w + jhi2 < cost.len()
            && 2 * jhi2 + pp < dp0.len(),
        "dp_double_row_simd slice bounds mismatch"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if x86::features().avx512 && dp_sweep_avx512_enabled() && cost.len() < i32::MAX as usize {
            // SAFETY: Runtime CPUID verified `AVX512F`; `solve_slot_dp_inner` passes the bounds
            // its scalar loop reads, and `cost` indices fit `i32`.
            unsafe {
                x86_512::dp_double_row_avx512(cost, w, nrow_off, jlo, jhi2, t0, pp, a0, tcz, dp0);
            }
            return true;
        }
    }
    let _ = (cost, w, nrow_off, jlo, jhi2, t0, pp, a0, tcz, dp0);
    false
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn dp_sweep_avx512_enabled() -> bool {
    #[cfg(all(test, feature = "std"))]
    {
        !x86::DISABLE_AVX512.with(core::cell::Cell::get)
    }
    #[cfg(not(all(test, feature = "std")))]
    {
        true
    }
}

/// Compact 16-byte per-symbol rANS encode slot for 4x4 NEON transpose + 32-bit reciprocal division.
#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
pub(crate) struct RansEncSlot16 {
    pub(crate) x_max: u32,
    pub(crate) mul32: u32,
    pub(crate) neg_sh: i32,
    pub(crate) freq_cum: u32,
}

/// Struct-of-arrays and 16B-aligned slot encode tables of one static byte-rANS model.
pub(crate) struct RansEncTables {
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) x_max: [u32; 256],
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) freq: [u32; 256],
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) cumfreq: [u32; 256],
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) recip: [u64; 256],
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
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
        if x86::features().avx512 && !bm.is_empty() {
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
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() {
            // SAFETY: `aarch64` guarantees NEON; `out` holds `out.len()` bytes.
            let read = unsafe {
                neon::decode_byte_rans_neon(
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
    #[cfg(target_arch = "x86_64")]
    {
        if x86::features().avx512 {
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

#[cfg(test)]
pub(crate) mod test_only {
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
    pub(crate) fn set_avx512_disabled(disabled: bool) {
        super::x86::DISABLE_AVX512.with(|cell| cell.set(disabled));
    }

    #[cfg(all(target_arch = "aarch64", feature = "std"))]
    pub(crate) fn set_neon_disabled(disabled: bool) {
        super::DISABLE_NEON_FAST.with(|cell| cell.set(disabled));
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) unsafe fn part_quad_raw(
        ranks: &[u8],
        piv_l: u8,
        piv_p: u8,
        piv_r: u8,
        plane0_out: &mut [u8],
        plane1_out: &mut [u8],
        emit_mask: u8,
        out_ptrs: [*mut u8; 4],
    ) -> [usize; 4] {
        // SAFETY: Forwarded from unit test caller.
        unsafe {
            super::part_quad_raw(
                ranks, piv_l, piv_p, piv_r, plane0_out, plane1_out, emit_mask, out_ptrs,
            )
        }
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) unsafe fn merge_quad_raw(
        plane0: &[u8],
        plane1: &[u8],
        k: usize,
        vec_mask: u8,
        leaf_c2s: [u8; 4],
        streams: [*const u8; 4],
        caps: [usize; 4],
        out_ptr: *mut u8,
    ) -> [usize; 4] {
        // SAFETY: Forwarded from unit test caller.
        unsafe {
            super::merge_quad_raw(
                plane0, plane1, k, vec_mask, leaf_c2s, streams, caps, out_ptr,
            )
        }
    }
}
