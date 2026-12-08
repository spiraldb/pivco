// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! SIMD bottom-up wavelet-tree decode merge, flat-subtree unpack, and popcount kernels adapted
//! from Marcin Żukowski's Apache-2.0 `pivco-huffman` (`src/prims/`):
//! - `aarch64` NEON: 64B/iter `vcntq` popcount (`vaddlvq_u16` widened sum), 1-iter
//!   software-pipelined `SABD` two-table `vqtbl2q` merges with 8B residue, table-free D=1
//!   `vqtbl1q` `merge_cst_cst`, and pair-gather SIMD flat unpack (`D in 2..=6`).
//! - `x86_64` runtime-dispatched (cached once via `LazyLock`):
//!   * `AVX2` (`+ POPCNT`): 32B/step two-table `PSHUFB`-complement + OR merges, table-free
//!     `vpblendvb` `merge_cst_cst`, and SIMD flat unpack (`D in 2..=6`).
//! - Portable scalar fallbacks on all other targets and for encoder kernels.

#![expect(clippy::cast_possible_truncation)]

use alloc::vec::Vec;
use core::mem::MaybeUninit;

/// Converts decoded symbols or temporary values directly into the caller's output type.
pub(crate) fn map_into<In: Copy + Into<u64>, Out, F: Fn(u64) -> Out>(
    dst: &mut [MaybeUninit<Out>],
    src: &[In],
    map_out: F,
) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512_base {
            // SAFETY: Runtime CPUID verified F/BW/VL.
            unsafe { x86_512::map_into(dst, src, map_out) };
            return;
        }
        if feats.avx2 {
            // SAFETY: Runtime CPUID verified AVX2.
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

/// Bytes past `len` that [`partition_ranks_by_pivot`]'s left and right outputs must hold so the
/// AVX-512 kernel can store whole 64-byte vectors.
pub(crate) const PARTITION_SLACK: usize = 64;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[repr(align(128))]
pub(super) struct AlignedI8Table(pub(super) [[i8; 16]; 256]);

#[cfg(target_arch = "x86_64")]
#[repr(align(16))]
pub(crate) struct AlignedU8Table16(pub(crate) [[u8; 16]; 256]);

#[repr(align(128))]
pub(crate) struct AlignedU8Table8(pub(crate) [[u8; 8]; 256]);

/// Low-byte shuffle table for NEON 2-source 16-byte merge (`src = {R16, L16}`), folded with
/// [`G_MERGE_SHUF1`] via `vabdq_s8(|shuf0 - shuf1|)`.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(super) static G_MERGE_SHUF0: AlignedI8Table = build_merge_shuf0();

/// High-byte shuffle table for NEON 2-source 16-byte merge (`src = {R16, L16}`).
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(super) static G_MERGE_SHUF1: AlignedI8Table = build_merge_shuf1();

/// Low-byte shuffle table for `x86_64` AVX2 PSHUFB-complement + OR merge (`x86.h:120`):
/// bytes `0..8` hold `r_idx` (for bit=1) or `255 - l_idx` (for bit=0, MSB=1 zeroes in `pshufb`);
/// bytes `8..16` replicate `popcnt(m_lo)`.
#[cfg(target_arch = "x86_64")]
pub(crate) static X86_MERGE_SHUF0: AlignedU8Table16 = build_x86_merge_shuf0();

/// High-byte shuffle table for `x86_64` AVX2 PSHUFB-complement + OR merge (`x86.h:121`):
/// bytes `0..8` hold `r_idx` (for bit=1) or `247 - l_idx` (for bit=0); adding `popcnt(m_lo)` yields
/// `pop + r_idx` for bit=1 and `255 - ((8 - pop) + l_idx)` for bit=0 so `^ 0xFF` indexes `L16`.
#[cfg(target_arch = "x86_64")]
pub(crate) static X86_MERGE_SHUF1: AlignedU8Table8 = build_x86_merge_shuf1();

/// Expands 1 byte (`8` bits) into `8` mask bytes (`0xFF` if bit is `1`, `0x00` if `0`).
pub(super) static MERGE_BITS_TAB: AlignedU8Table8 = build_merge_bits_tab();

/// Compresses the indices `0..8` where `(mask >> j) & 1 == 0` (left partition).
#[cfg(target_arch = "x86_64")]
pub(super) static COMPRESS_LEFT_TAB: AlignedU8Table8 = build_compress_tab(false);

/// Compresses the indices `0..8` where `(mask >> j) & 1 == 1` (right partition).
#[cfg(target_arch = "x86_64")]
pub(super) static COMPRESS_RIGHT_TAB: AlignedU8Table8 = build_compress_tab(true);

/// Precomputed byte popcount table (`0..=8`), avoiding GPR->SIMD round-trips on `aarch64`.
pub(super) static POPCNT8: [u8; 256] = build_popcnt8();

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

/// Counts set bits in the first `k` bits of `bm`.
#[inline]
pub(crate) fn popcount_bits(bm: &[u8], k: usize) -> usize {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() && (64..=524_280).contains(&k) && bm.len() >= k.div_ceil(8) {
            // SAFETY: `cfg` guarantees NEON; `bm` has at least `ceil(k/8)` bytes.
            return unsafe { neon::popcount_bits_neon(bm, k) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if bm.len() >= k.div_ceil(8) && x86::features().avx512_vpopcnt {
            // SAFETY: Runtime CPUID verified `avx512f+bw+vpopcntdq`; `bm` covers `k` bits.
            return unsafe { x86_512::popcount_bits_avx512(bm, k) };
        }
        if k >= 512 && bm.len() >= k.div_ceil(8) {
            let f = x86::features();
            if f.avx2 && f.popcnt {
                // Exact bounded input; the existing AVX-512 dispatch stays first.
                return unsafe { x86::popcount_bits_avx2(bm, k) };
            }
        }
        if k >= 64 && bm.len() >= k.div_ceil(8) && x86::features().popcnt {
            // SAFETY: Runtime CPUID verified `popcnt`.
            return unsafe { x86::popcount_bits_x86(bm, k) };
        }
    }
    popcount_bits_scalar(bm, k)
}

#[inline]
pub(crate) fn popcount_bits_scalar(bm: &[u8], k: usize) -> usize {
    let full_bytes = k >> 3;
    let rem_bits = k & 7;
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

/// Raw-pointer inner dispatcher for 2-way merge (`left` and `right` may alias `out`'s tail),
/// returning the actual number of `1`-bits (`rc == popcount_bits(bm, k)`).
///
/// # Safety
/// - `out_ptr` must be valid for writes of `k` bytes.
/// - `l_base` must be valid for reads of `l_len` bytes, and `r_base` for reads of `r_len` bytes.
/// - `bm.len() * 8 >= k`.
/// - Any aliasing between `l_base` or `r_base` and `out_ptr` must share raw-pointer provenance over
///   the same allocation. When `l_len` and `r_len` cover the true child counts (`k_left` and
///   `k_right`), `out_ptr[..k]` receives the exact merged symbols; on a corrupt bitmap whose
///   popcount disagrees with `k_right`, reads and writes still stay strictly within `l_len`,
///   `r_len`, and `k` so the caller can inspect the returned `rc` and reject the stream.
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
        if !neon_disabled_for_tests() && l_len >= 16 && r_len >= 16 {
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
                // SAFETY: Runtime CPUID verified `avx2+popcnt`.
                return unsafe {
                    x86::merge_vec_vec_avx2(bm, k, l_base, l_len, r_base, r_len, out_ptr)
                };
            }
        }
    }
    // SAFETY: Preconditions guarantee all reads/writes stay in bounds.
    unsafe { merge_vec_vec_tail_raw(bm, 0, k, l_base, l_len, 0, r_base, r_len, 0, out_ptr) }
}

#[inline]
#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn merge_vec_vec_tail_raw(
    bm: &[u8],
    mut idx: usize,
    k: usize,
    l_base: *const u8,
    l_len: usize,
    mut lc: usize,
    r_base: *const u8,
    r_len: usize,
    mut rc: usize,
    out_ptr: *mut u8,
) -> usize {
    let rem = k - idx;
    if lc + rem <= l_len && rc + rem <= r_len {
        while idx < k {
            let bit = (bm[idx >> 3] >> (idx & 7)) & 1;
            if bit != 0 {
                // SAFETY: `rc < rc_start + rem <= r_len` and `idx < k`.
                unsafe { *out_ptr.add(idx) = *r_base.add(rc) };
                rc += 1;
            } else {
                // SAFETY: `lc < lc_start + rem <= l_len` and `idx < k`.
                unsafe { *out_ptr.add(idx) = *l_base.add(lc) };
                lc += 1;
            }
            idx += 1;
        }
    } else {
        while idx < k {
            let bit = (bm[idx >> 3] >> (idx & 7)) & 1;
            if bit != 0 {
                let b = if rc < r_len {
                    // SAFETY: `rc < r_len`.
                    unsafe { *r_base.add(rc) }
                } else {
                    0
                };
                // SAFETY: `idx < k`.
                unsafe { *out_ptr.add(idx) = b };
                rc += 1;
            } else {
                let b = if lc < l_len {
                    // SAFETY: `lc < l_len`.
                    unsafe { *l_base.add(lc) }
                } else {
                    0
                };
                // SAFETY: `idx < k`.
                unsafe { *out_ptr.add(idx) = b };
                lc += 1;
            }
            idx += 1;
        }
    }
    rc
}

/// Bottom-up 2-way merge where both `left` and `right` are disjoint decoded symbol buffers,
/// returning `popcount_bits(bm, k)`.
#[inline]
pub(crate) fn merge_vec_vec(
    bm: &[u8],
    k: usize,
    left: &[u8],
    right: &[u8],
    out: &mut [u8],
) -> usize {
    let out = &mut out[..k];
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    // SAFETY: Disjoint slices; `out` has length `k`; tail clamps any out-of-range cursor on corrupt `bm`.
    let rc = unsafe {
        merge_vec_vec_raw(
            bm,
            k,
            left.as_ptr(),
            left.len(),
            right.as_ptr(),
            right.len(),
            out.as_mut_ptr(),
        )
    };
    debug_assert_eq!(rc, popcount_bits(bm, k));
    rc
}

/// In-arena 2-way merge reading `left` from `arena[left_off..]` and `right` from
/// `arena[right_off..]` and writing `k` merged bytes to `arena[dst_off..dst_off + k]`, returning
/// `popcount_bits(bm, k)`.
#[inline]
pub(crate) fn merge_vec_vec_in_arena(
    bm: &[u8],
    k: usize,
    dst_off: usize,
    left_off: usize,
    right_off: usize,
    arena: &mut [u8],
) -> usize {
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    assert!(
        dst_off + k <= arena.len() && left_off <= arena.len() && right_off <= arena.len(),
        "in-arena vec_vec offsets out of bounds"
    );
    let l_len = arena.len() - left_off;
    let r_len = arena.len() - right_off;
    let base = arena.as_mut_ptr();
    // SAFETY: All pointers are derived from `base` within `arena.len()`, and `merge_vec_vec_raw`
    // clamps all source reads strictly within `l_len` and `r_len`.
    let rc = unsafe {
        merge_vec_vec_raw(
            bm,
            k,
            base.add(left_off).cast_const(),
            l_len,
            base.add(right_off).cast_const(),
            r_len,
            base.add(dst_off),
        )
    };
    debug_assert_eq!(rc, popcount_bits(bm, k));
    rc
}

/// In-place 2-way merge where `left` resides at `buf[k_right..]` and `right` is a separate buffer,
/// writing the merged `k` symbols to `buf[..k]` and returning `popcount_bits(bm, k)`.
#[cfg(test)]
#[inline]
pub(crate) fn merge_vec_vec_in_place_left(
    bm: &[u8],
    k: usize,
    k_right: usize,
    right: &[u8],
    buf: &mut [u8],
) -> usize {
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    assert!(
        k_right <= k && buf.len() >= k && right.len() >= k_right,
        "in-place left buffer too short"
    );
    let l_len = buf.len() - k_right;
    let out_ptr = buf.as_mut_ptr();
    // SAFETY: `l_base` is derived from `out_ptr` at offset `k_right <= buf.len()` with `l_len`
    // readable bytes, and all loops clamp reads strictly within `l_len` and `right.len()`.
    let rc = unsafe {
        let l_base = out_ptr.add(k_right).cast_const();
        merge_vec_vec_raw(bm, k, l_base, l_len, right.as_ptr(), right.len(), out_ptr)
    };
    debug_assert_eq!(rc, popcount_bits(bm, k));
    rc
}

/// In-place 2-way merge where `right` resides at `buf[k_left..]` and `left` is a separate buffer,
/// writing the merged `k` symbols to `buf[..k]` and returning `popcount_bits(bm, k)`.
#[cfg(test)]
#[inline]
pub(crate) fn merge_vec_vec_in_place_right(
    bm: &[u8],
    k: usize,
    left: &[u8],
    k_left: usize,
    buf: &mut [u8],
) -> usize {
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    assert!(
        k_left <= k && buf.len() >= k && left.len() >= k_left,
        "in-place right buffer too short"
    );
    let r_len = buf.len() - k_left;
    let out_ptr = buf.as_mut_ptr();
    // SAFETY: `r_base` is derived from `out_ptr` at offset `k_left <= buf.len()` with `r_len`
    // readable bytes, and all loops clamp reads strictly within `left.len()` and `r_len`.
    let rc = unsafe {
        let r_base = out_ptr.add(k_left).cast_const();
        merge_vec_vec_raw(bm, k, left.as_ptr(), left.len(), r_base, r_len, out_ptr)
    };
    debug_assert_eq!(rc, popcount_bits(bm, k));
    rc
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
    let out = &mut out[..k];
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    // SAFETY: Disjoint slices; `out` has length `k`; all reads clamp within `vec_in.len()`.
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
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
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

/// Raw-pointer inner dispatcher for constant-plus-vector merge, returning `vc` (number of vector
/// elements selected by `bm[..k]`):
/// - `INVERT == false`: `0 -> cst_sym`, `1 -> vec_buf` (`vc == popcount(bm, k)`)
/// - `INVERT == true`:  `0 -> vec_buf`, `1 -> cst_sym` (`vc == k - popcount(bm, k)`)
///
/// # Safety
/// Same bounds and raw-pointer provenance invariants as [`merge_vec_vec_raw`].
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
        if !neon_disabled_for_tests() && v_len >= 16 {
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
                // SAFETY: Runtime CPUID verified `avx2+popcnt`.
                return unsafe {
                    x86::merge_cst_side_avx2::<INVERT>(bm, k, cst_sym, v_base, v_len, out_ptr)
                };
            }
        }
    }
    // SAFETY: Preconditions guarantee all reads/writes stay in bounds.
    unsafe { merge_cst_side_tail_raw::<INVERT>(bm, 0, k, cst_sym, v_base, v_len, 0, out_ptr) }
}

#[inline]
#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn merge_cst_side_tail_raw<const INVERT: bool>(
    bm: &[u8],
    mut idx: usize,
    k: usize,
    cst_sym: u8,
    v_base: *const u8,
    v_len: usize,
    mut vc: usize,
    out_ptr: *mut u8,
) -> usize {
    let rem = k - idx;
    if vc + rem <= v_len {
        while idx < k {
            let bit = ((bm[idx >> 3] >> (idx & 7)) & 1) != 0;
            let take_vec = bit ^ INVERT;
            if take_vec {
                // SAFETY: `vc < vc_start + rem <= v_len` and `idx < k`.
                unsafe { *out_ptr.add(idx) = *v_base.add(vc) };
                vc += 1;
            } else {
                // SAFETY: `idx < k`.
                unsafe { *out_ptr.add(idx) = cst_sym };
            }
            idx += 1;
        }
    } else {
        while idx < k {
            let bit = ((bm[idx >> 3] >> (idx & 7)) & 1) != 0;
            let take_vec = bit ^ INVERT;
            if take_vec {
                let b = if vc < v_len {
                    // SAFETY: `vc < v_len`.
                    unsafe { *v_base.add(vc) }
                } else {
                    0
                };
                // SAFETY: `idx < k`.
                unsafe { *out_ptr.add(idx) = b };
                vc += 1;
            } else {
                // SAFETY: `idx < k`.
                unsafe { *out_ptr.add(idx) = cst_sym };
            }
            idx += 1;
        }
    }
    vc
}

/// Bottom-up merge where `left` is a constant leaf symbol `left_sym` and `right` is a decoded
/// buffer, returning `popcount_bits(bm, k)`.
#[cfg(test)]
#[inline]
pub(crate) fn merge_cst_vec(
    bm: &[u8],
    k: usize,
    left_sym: u8,
    right: &[u8],
    out: &mut [u8],
) -> usize {
    let out = &mut out[..k];
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    // SAFETY: Disjoint slices and `out` has length `k`.
    let rc = unsafe {
        merge_cst_side_raw::<false>(
            bm,
            k,
            left_sym,
            right.as_ptr(),
            right.len(),
            out.as_mut_ptr(),
        )
    };
    debug_assert_eq!(rc, popcount_bits(bm, k));
    rc
}

/// In-place `merge_cst_vec` where `right` resides at `buf[k_left..]`, returning
/// `popcount_bits(bm, k)`.
#[inline]
pub(crate) fn merge_cst_vec_in_place(
    bm: &[u8],
    k: usize,
    left_sym: u8,
    k_left: usize,
    buf: &mut [u8],
) -> usize {
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    assert!(
        k_left <= k && buf.len() >= k,
        "in-place cst_vec buffer too short"
    );
    let v_len = buf.len() - k_left;
    let out_ptr = buf.as_mut_ptr();
    // SAFETY: `v_base` is derived from `out_ptr` at offset `k_left <= buf.len()` with `v_len`
    // readable bytes, and all loops clamp reads strictly within `v_len`.
    let rc = unsafe {
        let v_base = out_ptr.add(k_left).cast_const();
        merge_cst_side_raw::<false>(bm, k, left_sym, v_base, v_len, out_ptr)
    };
    debug_assert_eq!(rc, popcount_bits(bm, k));
    rc
}

/// Bottom-up merge where `left` is a decoded buffer and `right` is a constant leaf symbol
/// `right_sym`, returning `popcount_bits(bm, k)`.
#[cfg(test)]
#[inline]
pub(crate) fn merge_vec_cst(
    bm: &[u8],
    k: usize,
    left: &[u8],
    right_sym: u8,
    out: &mut [u8],
) -> usize {
    let out = &mut out[..k];
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    // SAFETY: Disjoint slices and `out` has length `k`.
    let lc = unsafe {
        merge_cst_side_raw::<true>(
            bm,
            k,
            right_sym,
            left.as_ptr(),
            left.len(),
            out.as_mut_ptr(),
        )
    };
    let rc = k - lc;
    debug_assert_eq!(rc, popcount_bits(bm, k));
    rc
}

/// In-place `merge_vec_cst` where `left` resides at `buf[k_right..]`, returning
/// `popcount_bits(bm, k)`.
#[inline]
pub(crate) fn merge_vec_cst_in_place(
    bm: &[u8],
    k: usize,
    k_right: usize,
    right_sym: u8,
    buf: &mut [u8],
) -> usize {
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    assert!(
        k_right <= k && buf.len() >= k,
        "in-place vec_cst buffer too short"
    );
    let v_len = buf.len() - k_right;
    let out_ptr = buf.as_mut_ptr();
    // SAFETY: `v_base` is derived from `out_ptr` at offset `k_right <= buf.len()` with `v_len`
    // readable bytes, and all loops clamp reads strictly within `v_len`.
    let lc = unsafe {
        let v_base = out_ptr.add(k_right).cast_const();
        merge_cst_side_raw::<true>(bm, k, right_sym, v_base, v_len, out_ptr)
    };
    let rc = k - lc;
    debug_assert_eq!(rc, popcount_bits(bm, k));
    rc
}

/// Bottom-up merge where both children are leaf symbols (`0 -> left_sym`, `1 -> right_sym`).
#[inline]
pub(crate) fn merge_cst_cst(bm: &[u8], k: usize, left_sym: u8, right_sym: u8, out: &mut [u8]) {
    let out = &mut out[..k];
    // SAFETY: `out` has length `k`.
    unsafe { merge_cst_cst_raw(bm, k, left_sym, right_sym, out.as_mut_ptr()) };
}

/// Raw-pointer `merge_cst_cst` writing `k` bytes to `out_ptr` without requiring `out_ptr` to be
/// initialized beforehand.
///
/// # Safety
/// `out_ptr` must be valid for `k` byte writes.
#[inline]
unsafe fn merge_cst_cst_raw(bm: &[u8], k: usize, left_sym: u8, right_sym: u8, out_ptr: *mut u8) {
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if !neon_disabled_for_tests() {
            // SAFETY: `cfg` guarantees NEON; `bm` covers all `k` bits and `out_ptr` holds `k` bytes.
            unsafe { neon::merge_cst_cst_neon(bm, k, left_sym, right_sym, out_ptr) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if x86::features().avx512 {
        // SAFETY: Runtime CPUID verified the AVX-512 set and `out_ptr` holds `k` bytes.
        unsafe { x86_512::merge_cst_cst_avx512(bm, k, left_sym, right_sym, out_ptr) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86::features().avx2 {
            // SAFETY: Runtime CPUID verified `avx2` and `out_ptr` holds `k` bytes.
            unsafe { x86::merge_cst_cst_avx2(bm, k, left_sym, right_sym, out_ptr) };
            return;
        }
    }
    // SAFETY: `out_ptr` holds `k` bytes.
    unsafe { merge_cst_cst_scalar_raw(bm, k, left_sym, right_sym, out_ptr) };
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
    let out = &mut out[..k];
    assert!(bm_p.len() * 8 >= k, "bitmap too short for k={k}");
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
        if feats.avx512_base {
            // SAFETY: Runtime CPUID verified the AVX-512 set; caller guarantees bounds.
            return unsafe {
                x86_512::merge_cst_cstcst_avx512::<INVERT>(bm_p, bm_c, k, cst_sym, s1, s2, out_ptr)
            };
        }
        if k >= 16 && feats.avx2 && feats.popcnt {
            // SAFETY: Runtime CPUID verified `avx2+popcnt`; caller guarantees bounds.
            if k >= 32 && feats.fast_pdep {
                // SAFETY: Runtime detection verifies BMI2 in addition to AVX2+POPCNT above.
                return unsafe {
                    x86::merge_cst_cstcst_pdep_avx2::<INVERT>(
                        bm_p, bm_c, k, cst_sym, s1, s2, out_ptr,
                    )
                };
            }
            return unsafe {
                x86::merge_cst_cstcst_avx2::<INVERT>(bm_p, bm_c, k, cst_sym, s1, s2, out_ptr)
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
        // SAFETY: `idx < k` and `out_ptr` holds `k` bytes.
        unsafe { *out_ptr.add(idx) = out_b };
        idx += 1;
    }
    c_bit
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

#[cfg(test)]
#[inline]
pub(crate) fn merge_cst_cst_scalar(
    bm: &[u8],
    k: usize,
    left_sym: u8,
    right_sym: u8,
    out: &mut [u8],
) {
    let out = &mut out[..k];
    // SAFETY: `out` has length `k`.
    unsafe { merge_cst_cst_scalar_raw(bm, k, left_sym, right_sym, out.as_mut_ptr()) };
}

#[inline]
unsafe fn merge_cst_cst_scalar_raw(
    bm: &[u8],
    k: usize,
    left_sym: u8,
    right_sym: u8,
    out_ptr: *mut u8,
) {
    let delta = left_sym ^ right_sym;
    let mut pos = 0usize;
    while pos + 8 <= k {
        let row = MERGE_BITS_TAB.0[usize::from(bm[pos >> 3])];
        for bit in 0..8 {
            unsafe { *out_ptr.add(pos + bit) = left_sym ^ (delta & row[bit]) };
        }
        pos += 8;
    }
    while pos < k {
        let mb = (bm[pos >> 3] >> (pos & 7)) & 1;
        unsafe { *out_ptr.add(pos) = if mb != 0 { right_sym } else { left_sym } };
        pos += 1;
    }
}

#[cfg(test)]
#[inline]
pub(crate) fn merge_vec_vec_scalar(bm: &[u8], k: usize, left: &[u8], right: &[u8], out: &mut [u8]) {
    let out = &mut out[..k];
    // SAFETY: Disjoint slices and `out.len() == k`.
    let _ = unsafe {
        merge_vec_vec_tail_raw(
            bm,
            0,
            k,
            left.as_ptr(),
            left.len(),
            0,
            right.as_ptr(),
            right.len(),
            0,
            out.as_mut_ptr(),
        )
    };
}

#[cfg(test)]
#[inline]
pub(crate) fn merge_cst_vec_scalar(
    bm: &[u8],
    k: usize,
    left_sym: u8,
    right: &[u8],
    out: &mut [u8],
) {
    let out = &mut out[..k];
    // SAFETY: Disjoint slices and `out.len() == k`.
    let _ = unsafe {
        merge_cst_side_tail_raw::<false>(
            bm,
            0,
            k,
            left_sym,
            right.as_ptr(),
            right.len(),
            0,
            out.as_mut_ptr(),
        )
    };
}

#[cfg(test)]
#[inline]
pub(crate) fn merge_vec_cst_scalar(
    bm: &[u8],
    k: usize,
    left: &[u8],
    right_sym: u8,
    out: &mut [u8],
) {
    let out = &mut out[..k];
    // SAFETY: Disjoint slices and `out.len() == k`.
    let _ = unsafe {
        merge_cst_side_tail_raw::<true>(
            bm,
            0,
            k,
            right_sym,
            left.as_ptr(),
            left.len(),
            0,
            out.as_mut_ptr(),
        )
    };
}

/// Number of leading codes in a `Flat(d)` region of length `n` stored in 512-value (`64`-lane)
/// vertical blocks (`pivco_vert_n512` in `pivco_huffman_vertical.h`).
#[inline]
pub(crate) const fn vert_n512(n: usize, d: u8) -> usize {
    if d >= 2 && d <= 7 && n >= 512 {
        n & !511
    } else {
        0
    }
}

/// Number of codes in the post-512 remainder `n` stored in 128-value (`16`-lane) vertical blocks
/// (`pivco_vert_n` in `pivco_huffman_vertical.h`).
#[inline]
pub(crate) const fn vert_n128(n: usize, d: u8) -> usize {
    if d >= 2 && d <= 7 && n >= 128 {
        n & !127
    } else {
        0
    }
}

/// Reads a single `depth`-bit code at logical index `pos` (`pos < len`) from a hybrid-vertical
/// flat region `packed` (`ceil(len * depth / 8)` bytes).
#[inline]
pub(crate) fn read_flat_code(packed: &[u8], len: usize, depth: u8, pos: usize) -> usize {
    debug_assert!(pos < len);
    if depth == 8 {
        return usize::from(packed[pos]);
    }
    let du = usize::from(depth);
    let mask = (1usize << du) - 1;
    let n512 = vert_n512(len, depth);
    if pos < n512 {
        let b = pos >> 9;
        let v = pos & 511;
        let lane = v & 63;
        let bit = (v >> 6) * du;
        let j = bit >> 3;
        let off = bit & 7;
        let blk_off = b * 64 * du;
        let mut w = usize::from(packed[blk_off + 64 * j + lane]);
        if off + du > 8 {
            w |= usize::from(packed[blk_off + 64 * (j + 1) + lane]) << 8;
        }
        return (w >> off) & mask;
    }

    let rem = len - n512;
    let n128 = vert_n128(rem, depth);
    let bytes512 = (n512 * du) >> 3;
    if pos < n512 + n128 {
        let rel = pos - n512;
        let b = rel >> 7;
        let v = rel & 127;
        let lane = v & 15;
        let bit = (v >> 4) * du;
        let j = bit >> 3;
        let off = bit & 7;
        let blk_off = bytes512 + b * 16 * du;
        let mut w = usize::from(packed[blk_off + 16 * j + lane]);
        if off + du > 8 {
            w |= usize::from(packed[blk_off + 16 * (j + 1) + lane]) << 8;
        }
        return (w >> off) & mask;
    }

    let bytes_vert = bytes512 + ((n128 * du) >> 3);
    let nat_pos = pos - n512 - n128;
    let bit_pos = nat_pos * du;
    let byte_idx = bytes_vert + (bit_pos >> 3);
    let bit_off = bit_pos & 7;
    let mut w = usize::from(packed[byte_idx]);
    if bit_off + du > 8 && byte_idx + 1 < packed.len() {
        w |= usize::from(packed[byte_idx + 1]) << 8;
    }
    (w >> bit_off) & mask
}

#[inline]
unsafe fn vert_merge_scalar_raw_w<const LN: usize>(
    d: u8,
    n_v: usize,
    packed: &[u8],
    c2s: &[u8],
    out_ptr: *mut u8,
) {
    let du = usize::from(d);
    let mask = (1u32 << du) - 1;
    let bv = LN * 8;
    debug_assert!(n_v.is_multiple_of(bv));
    debug_assert!(c2s.len() >= (1usize << du));
    for b in 0..(n_v / bv) {
        let blk = &packed[b * LN * du..(b + 1) * LN * du];
        let out_blk = unsafe { out_ptr.add(b * bv) };
        for v in 0..bv {
            let lane = v % LN;
            let bit = (v / LN) * du;
            let j = bit >> 3;
            let off = bit & 7;
            let mut w = u32::from(blk[LN * j + lane]);
            if off + du > 8 {
                w |= u32::from(blk[LN * (j + 1) + lane]) << 8;
            }
            unsafe { *out_blk.add(v) = c2s[((w >> off) & mask) as usize] };
        }
    }
}

/// Scalar reference decode of 128-value (`16`-lane) vertical flat blocks.
#[cfg(test)]
#[inline]
pub(crate) fn vert_merge_scalar(d: u8, n_v: usize, packed: &[u8], c2s: &[u8], out: &mut [u8]) {
    assert!(out.len() >= n_v);
    unsafe { vert_merge_scalar_raw_w::<16>(d, n_v, packed, c2s, out.as_mut_ptr()) };
}

/// Scalar reference decode of 512-value (`64`-lane) vertical flat blocks.
#[cfg(test)]
#[inline]
pub(crate) fn vert512_merge_scalar(d: u8, n_v: usize, packed: &[u8], c2s: &[u8], out: &mut [u8]) {
    assert!(out.len() >= n_v);
    unsafe { vert_merge_scalar_raw_w::<64>(d, n_v, packed, c2s, out.as_mut_ptr()) };
}

#[inline]
unsafe fn vert_pack_scalar_w<const LN: usize>(d: u8, ranks: &[u8], base_rank: u8, out: *mut u8) {
    let du = usize::from(d);
    let mask = (1u32 << du) - 1;
    let bv = LN * 8;
    let n_v = ranks.len();
    debug_assert!(n_v.is_multiple_of(bv));
    for b in 0..(n_v / bv) {
        let blk = unsafe { out.add(b * LN * du) };
        unsafe { core::ptr::write_bytes(blk, 0, LN * du) };
        let r_blk = &ranks[b * bv..(b + 1) * bv];
        for (v, &r) in r_blk.iter().enumerate() {
            let val = u32::from(r.wrapping_sub(base_rank)) & mask;
            let lane = v % LN;
            let bit = (v / LN) * du;
            let j = bit >> 3;
            let off = bit & 7;
            unsafe {
                *blk.add(LN * j + lane) |= (val << off) as u8;
                if off + du > 8 {
                    *blk.add(LN * (j + 1) + lane) |= (val >> (8 - off)) as u8;
                }
            }
        }
    }
}

/// Scalar reference pack of 128-value (`16`-lane) vertical flat blocks.
///
/// # Safety
/// `ranks.len()` must be a multiple of `128` and `out` must be valid for writes of
/// `(ranks.len() * d) >> 3` bytes.
#[inline]
pub(crate) unsafe fn vert_pack_scalar(d: u8, ranks: &[u8], base_rank: u8, out: *mut u8) {
    unsafe { vert_pack_scalar_w::<16>(d, ranks, base_rank, out) };
}

/// Scalar reference pack of 512-value (`64`-lane) vertical flat blocks.
///
/// # Safety
/// `ranks.len()` must be a multiple of `512` and `out` must be valid for writes of
/// `(ranks.len() * d) >> 3` bytes.
#[inline]
pub(crate) unsafe fn vert512_pack_scalar(d: u8, ranks: &[u8], base_rank: u8, out: *mut u8) {
    unsafe { vert_pack_scalar_w::<64>(d, ranks, base_rank, out) };
}

/// Unpacks `n` packed `d`-bit codes (`d in 2..=8`) from `packed` through `c2s[0..(1<<d)]` into
/// `out[..n]` using the hybrid `512` / `128` / natural vertical flat layout (`d in 2..=7`).
#[inline]
pub(crate) fn unpack_flat_codes(d: u8, n: usize, packed: &[u8], c2s: &[u8; 256], out: &mut [u8]) {
    let out = &mut out[..n];
    // SAFETY: `out` holds `n` writable bytes.
    unsafe { unpack_flat_codes_raw(d, n, packed, c2s, out.as_mut_ptr()) };
}

/// Raw-pointer `unpack_flat_codes` writing `n` bytes to `out_ptr` without requiring `out_ptr` to
/// be initialized beforehand.
///
/// # Safety
/// `out_ptr` must be valid for `n` byte writes.
#[inline]
unsafe fn unpack_flat_codes_raw(d: u8, n: usize, packed: &[u8], c2s: &[u8; 256], out_ptr: *mut u8) {
    debug_assert!((2..=8).contains(&d));
    if n == 0 {
        return;
    }
    if d == 8 {
        assert!(packed.len() >= n, "packed flat(8) buffer too short");
        let codes = &packed[..n];
        if c2s.iter().enumerate().all(|(i, &s)| usize::from(s) == i) {
            unsafe { core::ptr::copy_nonoverlapping(codes.as_ptr(), out_ptr, n) };
        } else {
            let _ = unsafe { map_bytes_lut_raw::<false>(codes, c2s, out_ptr) };
        }
        return;
    }

    let du = usize::from(d);
    assert!(
        packed.len() >= (n * du).div_ceil(8),
        "packed flat buffer too short for d={d}, n={n}"
    );
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if !neon_disabled_for_tests() {
        // SAFETY: `cfg` guarantees NEON, `packed` covers `n` `d`-bit codes, and `out_ptr` holds `n` bytes.
        unsafe { neon::unpack_flat_codes_neon(d, n, packed, c2s, out_ptr) };
        return;
    }

    let n512 = vert_n512(n, d);
    let rem = n - n512;
    let n128 = vert_n128(rem, d);
    let nat = rem - n128;
    let bytes512 = (n512 * du) >> 3;
    let bytes128 = (n128 * du) >> 3;

    if n512 > 0 {
        unsafe { vert512_merge_raw(d, n512, &packed[..bytes512], c2s, out_ptr) };
    }

    if n128 > 0 {
        unsafe {
            vert_merge_raw(
                d,
                n128,
                &packed[bytes512..bytes512 + bytes128],
                c2s,
                out_ptr.add(n512),
            );
        }
    }

    if nat > 0 {
        unsafe {
            unpack_flat_nat_raw(
                d,
                nat,
                &packed[bytes512 + bytes128..],
                c2s,
                out_ptr.add(n512 + n128),
            );
        }
    }
}

#[inline]
unsafe fn vert512_merge_raw(d: u8, n512: usize, bm512: &[u8], c2s: &[u8; 256], out512: *mut u8) {
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set; pointer/slice bounds checked by caller.
            unsafe { x86_512::vert512_merge_avx512(d, n512, bm512, c2s, out512) };
            return;
        }
        if feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2`; pointer/slice bounds checked by caller.
            unsafe { x86::vert512_merge_avx2(d, n512, bm512, c2s, out512) };
            return;
        }
    }
    unsafe { vert_merge_scalar_raw_w::<64>(d, n512, bm512, c2s, out512) };
}

#[inline]
unsafe fn vert_merge_raw(d: u8, n128: usize, bm128: &[u8], c2s: &[u8; 256], out128: *mut u8) {
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set; pointer/slice bounds checked by caller.
            unsafe { x86_512::vert_merge_avx512(d, n128, bm128, c2s, out128) };
            return;
        }
        if feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2`; pointer/slice bounds checked by caller.
            unsafe { x86::vert_merge_avx2(d, n128, bm128, c2s, out128) };
            return;
        }
    }
    unsafe { vert_merge_scalar_raw_w::<16>(d, n128, bm128, c2s, out128) };
}

/// Unpacks `n` natural-layout `d`-bit codes (`d in 2..=7`, typically the `< 128` tail) to `out_ptr`.
#[inline]
unsafe fn unpack_flat_nat_raw(d: u8, n: usize, packed: &[u8], c2s: &[u8; 256], out_ptr: *mut u8) {
    if d == 7 {
        #[cfg(target_arch = "x86_64")]
        if packed.len() >= (n * 7).div_ceil(8) {
            let feats = x86::features();
            if feats.avx512 {
                // SAFETY: Runtime CPUID verified the AVX-512 set, `packed` covers `n` codes and
                // `out_ptr` holds `n` bytes.
                unsafe { x86_512::unpack_flat_d7_avx512(n, packed, c2s, out_ptr) };
                return;
            }
            if feats.avx2 {
                // SAFETY: Runtime CPUID verified `avx2`, `packed` covers `n` codes and
                // `out_ptr` is valid for `n` byte writes.
                let out = unsafe { core::slice::from_raw_parts_mut(out_ptr, n) };
                unsafe { x86::unpack_flat_d7_avx2(n, packed, c2s, out) };
                return;
            }
        }
        unsafe { unpack_flat_nat_wide_scalar_raw(7, n, packed, c2s, out_ptr) };
        return;
    }

    let c2s = c2s
        .first_chunk::<64>()
        .unwrap_or_else(|| unreachable!("a 256-byte table holds 64 bytes"));
    #[cfg(target_arch = "x86_64")]
    {
        if packed.len() >= (n * usize::from(d)).div_ceil(8) && x86::features().avx512 {
            unsafe { x86_512::unpack_flat_avx512(d, n, packed, c2s, out_ptr) };
            return;
        }
        if packed.len() >= (n * usize::from(d)).div_ceil(8) && x86::features().avx2 {
            match d {
                2 if n >= 16 => {
                    unsafe { x86::unpack_flat_d2_avx2(n, packed, c2s, out_ptr) };
                    return;
                }
                3 if n >= 16 => {
                    unsafe { x86::unpack_flat_d3_avx2(n, packed, c2s, out_ptr) };
                    return;
                }
                4 if n >= 64 => {
                    unsafe { x86::unpack_flat_d4_avx2(n, packed, c2s, out_ptr) };
                    return;
                }
                5 if n >= 16 => {
                    unsafe { x86::unpack_flat_d5_avx2(n, packed, c2s, out_ptr) };
                    return;
                }
                6 if n >= 16 => {
                    unsafe { x86::unpack_flat_d6_avx2(n, packed, c2s, out_ptr) };
                    return;
                }
                _ => {}
            }
        }
    }

    unsafe { unpack_flat_tail_scalar(usize::from(d), 0, n, packed, c2s, out_ptr) };
}

unsafe fn unpack_flat_nat_wide_scalar_raw(
    d: u8,
    n: usize,
    packed: &[u8],
    c2s: &[u8; 256],
    out_ptr: *mut u8,
) {
    let du = usize::from(d);
    let mask = (1u16 << d) - 1;
    for i in 0..n {
        let bit = i * du;
        let byte = bit >> 3;
        let lo = u16::from(packed[byte]);
        let hi = packed.get(byte + 1).map_or(0, |&b| u16::from(b));
        let code = ((lo | (hi << 8)) >> (bit & 7)) & mask;
        unsafe { *out_ptr.add(i) = c2s[usize::from(code)] };
    }
}

/// Scalar unpack for any depth `2..=8` over the hybrid `512` / `128` / natural flat layout.
#[cfg(test)]
pub(crate) fn unpack_flat_wide_scalar(
    d: u8,
    n: usize,
    packed: &[u8],
    c2s: &[u8; 256],
    out: &mut [u8],
) {
    let out = &mut out[..n];
    if n == 0 {
        return;
    }
    if d == 8 {
        for (o, &code) in out.iter_mut().zip(&packed[..n]) {
            *o = c2s[usize::from(code)];
        }
        return;
    }
    let du = usize::from(d);
    let n512 = vert_n512(n, d);
    let rem = n - n512;
    let n128 = vert_n128(rem, d);
    let nat = rem - n128;
    let bytes512 = (n512 * du) >> 3;
    let bytes128 = (n128 * du) >> 3;
    if n512 > 0 {
        vert512_merge_scalar(d, n512, &packed[..bytes512], c2s, &mut out[..n512]);
    }
    if n128 > 0 {
        vert_merge_scalar(
            d,
            n128,
            &packed[bytes512..bytes512 + bytes128],
            c2s,
            &mut out[n512..n512 + n128],
        );
    }
    if nat > 0 {
        unsafe {
            unpack_flat_nat_wide_scalar_raw(
                d,
                nat,
                &packed[bytes512 + bytes128..],
                c2s,
                out[n512 + n128..].as_mut_ptr(),
            );
        }
    }
}

/// Scalar unpack for `depth in 2..=6` over the hybrid `512` / `128` / natural flat layout.
#[cfg(test)]
#[inline]
pub(crate) fn unpack_flat_codes_scalar(
    depth: u8,
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    let out = &mut out[..len];
    if len == 0 {
        return;
    }
    let du = usize::from(depth);
    let n512 = vert_n512(len, depth);
    let rem = len - n512;
    let n128 = vert_n128(rem, depth);
    let nat = rem - n128;
    let bytes512 = (n512 * du) >> 3;
    let bytes128 = (n128 * du) >> 3;
    if n512 > 0 {
        vert512_merge_scalar(depth, n512, &packed[..bytes512], c2s, &mut out[..n512]);
    }
    if n128 > 0 {
        vert_merge_scalar(
            depth,
            n128,
            &packed[bytes512..bytes512 + bytes128],
            c2s,
            &mut out[n512..n512 + n128],
        );
    }
    if nat > 0 {
        unsafe {
            unpack_flat_tail_scalar(
                du,
                0,
                nat,
                &packed[bytes512 + bytes128..],
                c2s,
                out[n512 + n128..].as_mut_ptr(),
            );
        }
    }
}

#[inline]
pub(super) unsafe fn unpack_flat_tail_scalar(
    depth: usize,
    mut idx: usize,
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out_ptr: *mut u8,
) {
    match depth {
        2 => {
            while idx + 4 <= len {
                let byte = packed[idx >> 2];
                unsafe {
                    *out_ptr.add(idx) = c2s[usize::from(byte & 3)];
                    *out_ptr.add(idx + 1) = c2s[usize::from((byte >> 2) & 3)];
                    *out_ptr.add(idx + 2) = c2s[usize::from((byte >> 4) & 3)];
                    *out_ptr.add(idx + 3) = c2s[usize::from((byte >> 6) & 3)];
                }
                idx += 4;
            }
            if idx < len {
                let byte = packed[idx >> 2];
                for rem in 0..(len - idx) {
                    unsafe {
                        *out_ptr.add(idx + rem) = c2s[usize::from((byte >> (rem * 2)) & 3)];
                    }
                }
            }
        }
        4 => {
            while idx + 2 <= len {
                let byte = packed[idx >> 1];
                unsafe {
                    *out_ptr.add(idx) = c2s[usize::from(byte & 0x0F)];
                    *out_ptr.add(idx + 1) = c2s[usize::from(byte >> 4)];
                }
                idx += 2;
            }
            if idx < len {
                unsafe { *out_ptr.add(idx) = c2s[usize::from(packed[idx >> 1] & 0x0F)] };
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
                    unsafe { *out_ptr.add(idx + slot) = c2s[code] };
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
                unsafe { *out_ptr.add(idx) = c2s[((val >> bit_off) & mask32) as usize] };
                idx += 1;
            }
        }
    }
}

/// Top-down SIMD partition for encoder: splits `ranks[..n]` by `rank >= pivot_rank`, writing the
/// `ceil(n/8)`-byte bitmap into `bm_out`, left ranks (`< pivot_rank`) into `left_out`, and right
/// ranks (`>= pivot_rank`) into `right_out`. Returns `k_right`.
#[cfg(test)]
#[inline]
pub(crate) fn partition_ranks_by_pivot(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
) -> usize {
    partition_ranks_sides::<true, true>(ranks, pivot_rank, bm_out, left_out, right_out)
}

/// Raw-pointer inner dispatcher for encoder rank partitioning (`l_dst` may equal `r_ptr` for
/// in-place left compaction when derived from the same mutable slice).
///
/// # Safety
/// - `r_ptr` must be valid for reads of `len` bytes.
/// - `bm_out.len() >= len.div_ceil(8)`.
/// - If `EMIT_LEFT`, `l_dst` must be valid for writes of `l_cap` bytes (`l_cap >= len`), and must
///   either equal `r_ptr` (derived from the same `&mut [u8]`) or be disjoint from `r_ptr..+len`.
/// - If `EMIT_RIGHT`, `r_dst` must be valid for writes of `r_cap` bytes (`r_cap >= len`), disjoint
///   from `r_ptr..+len` and `l_dst..+l_cap`.
#[expect(clippy::too_many_arguments)]
#[inline]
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
        let _ = (l_cap, r_cap);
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
        if len >= 64
            && bm_out.len() >= len.div_ceil(8)
            && (!EMIT_LEFT || l_cap >= len + PARTITION_SLACK)
            && (!EMIT_RIGHT || r_cap >= len + PARTITION_SLACK)
            && x86::features().avx512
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
            && x86::features().avx2
            && x86::features().popcnt
        {
            // SAFETY: Runtime CPUID verified `avx2+popcnt`.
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

/// Side-specialized encoder partition (`EMIT_LEFT` / `EMIT_RIGHT` skip scattering into child
/// buffers whose children are leaves).
#[cfg(test)]
#[inline]
pub(crate) fn partition_ranks_sides<const EMIT_LEFT: bool, const EMIT_RIGHT: bool>(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
) -> usize {
    let len = ranks.len();
    assert!(bm_out.len() >= len.div_ceil(8));
    assert!(!EMIT_LEFT || left_out.len() >= len);
    assert!(!EMIT_RIGHT || right_out.len() >= len);
    // SAFETY: Slices are disjoint and bounds-checked above.
    unsafe {
        partition_ranks_raw::<EMIT_LEFT, EMIT_RIGHT>(
            ranks.as_ptr(),
            len,
            pivot_rank,
            bm_out,
            left_out.as_mut_ptr(),
            left_out.len(),
            right_out.as_mut_ptr(),
            right_out.len(),
        )
    }
}

/// [`partition_ranks_sides`] for a node whose children may be leaves: ranks are written only to
/// the sides marked `need_left`/`need_right`, as a leaf never reads its ranks.
#[cfg(test)]
#[inline]
pub(crate) fn partition_ranks_for_children(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
    need_left: bool,
    need_right: bool,
) -> usize {
    match (need_left, need_right) {
        (false, false) => {
            partition_ranks_sides::<false, false>(ranks, pivot_rank, bm_out, left_out, right_out)
        }
        (false, true) => {
            partition_ranks_sides::<false, true>(ranks, pivot_rank, bm_out, left_out, right_out)
        }
        (true, false) => {
            partition_ranks_sides::<true, false>(ranks, pivot_rank, bm_out, left_out, right_out)
        }
        (true, true) => {
            partition_ranks_sides::<true, true>(ranks, pivot_rank, bm_out, left_out, right_out)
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
        if len >= 64 && feats.avx512 {
            // SAFETY: CPUID verifies native byte compress and POPCNT; caller guarantees
            // exact planes and distinct n+PARTITION_SLACK output allocations.
            return unsafe {
                x86_512::part_quad_grouped_avx512(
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
        if len >= 32 && feats.avx2 && feats.popcnt {
            // SAFETY: CPUID verifies AVX2+POPCNT; complete source groups and plane
            // words are bounded, and every active output has the existing 64-byte slack.
            return unsafe {
                x86::part_quad_grouped_avx2(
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

#[cfg(test)]
#[inline]
pub(crate) fn partition_ranks_scalar(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
) -> usize {
    let len = ranks.len();
    assert!(bm_out.len() >= len.div_ceil(8));
    assert!(left_out.len() >= len && right_out.len() >= len);
    // SAFETY: Disjoint slices of sufficient length.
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
        let rank = unsafe { *r_ptr.add(idx) };
        if rank >= pivot_rank {
            bm_out[idx >> 3] |= 1u8 << (idx & 7);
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
    rc
}

/// Adds the byte histogram of `bytes` into `counts` with a SIMD kernel, returning `false` (and
/// leaving `counts` untouched) when none applies so the caller counts with scalar code.
#[inline]
pub(crate) fn accumulate_histogram_simd(bytes: &[u8], counts: &mut [u64; 256]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        // The vector fold uses ordinary additions. Preserve the public accumulator's
        // saturating semantics by using its scalar path when any bin could overflow.
        if bytes.len() >= HIST_SIMD_MIN_BYTES
            && x86::features().avx512_hist
            && counts
                .iter()
                .all(|&count| count <= u64::MAX - bytes.len() as u64)
        {
            // SAFETY: Runtime CPUID verified the complete histogram feature set.
            unsafe { x86_512::histogram_stack_avx512(bytes, counts) };
            return true;
        }
    }
    let _ = (bytes, counts);
    false
}

/// Collects up to five probe symbols and counts equal pairs of adjacent eight-byte words.
/// Returns `(equal_pairs, sorted_symbols, symbol_count)`, capping the alphabet at five.
/// `None` means no useful SIMD probe; offsets must cover complete 192-byte samples.
pub(crate) fn probe_sample_symbols(
    bytes: &[u8],
    offsets: &[usize],
) -> Option<(usize, [u8; 5], usize)> {
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512_base || feats.avx2 && feats.popcnt {
            assert!(
                offsets
                    .iter()
                    .all(|&o| o <= bytes.len().saturating_sub(192))
            );
            assert!(bytes.len() >= 192 || offsets.is_empty());
            // SAFETY: CPUID and exact sample bounds have been checked.
            return unsafe {
                if feats.avx512_base {
                    x86_probe::probe_avx512(bytes, offsets, feats.avx512_hist)
                } else {
                    x86_probe::probe_avx2(bytes, offsets, false)
                }
            };
        }
    }
    let _ = (bytes, offsets);
    None
}

/// Counts discontiguous 192-byte histogram samples with the positional histogram kernel.
/// Returns `false` without changing `counts` when no kernel applies.
#[inline]
pub(crate) fn accumulate_sampled_histogram_simd(
    bytes: &[u8],
    offsets: &[usize],
    symbols: &[u8],
    counts: &mut [u64; 256],
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if !(feats.avx512_hist || feats.avx2 && feats.popcnt && (1..=4).contains(&symbols.len())) {
            return false;
        }
        assert!(
            offsets
                .iter()
                .all(|&off| off <= bytes.len().saturating_sub(192))
        );
        assert!(bytes.len() >= 192 || offsets.is_empty());
        if (1..=4).contains(&symbols.len()) {
            let matched = if feats.avx512_base {
                // SAFETY: Runtime CPUID verified AVX-512 and POPCNT; sample bounds checked above.
                unsafe { x86_512::histogram_sampled_small_avx512(bytes, offsets, symbols, counts) }
            } else {
                // SAFETY: Runtime CPUID verified AVX2 and POPCNT; sample bounds checked above.
                unsafe { x86::histogram_sampled_small_avx2(bytes, offsets, symbols, counts) }
            };
            if matched {
                return true;
            }
        }
        if !feats.avx512_hist {
            return false;
        }
        counts.fill(0);
        // SAFETY: Runtime CPUID and sample bounds were checked above.
        unsafe { x86_512::histogram_sampled_stack_avx512(bytes, offsets, counts) };
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (bytes, offsets, symbols, counts);
        false
    }
}

/// Shortest input for which the SIMD histogram beats the scalar one, including its scratch.
#[cfg(target_arch = "x86_64")]
const HIST_SIMD_MIN_BYTES: usize = 16 * 1024;

/// Packs one static byte-rANS symbol's 32-bit reciprocal and metadata into a single `u64` for
/// the NEON encoder (`lo32 = recip32`, `hi32 = freq | (cumfreq << 12) | ((-p as i8 as u8) << 24)`).
#[inline]
pub(crate) const fn rans_neon_pack_entry(freq: u16, cumfreq: u16) -> u64 {
    let d = freq as u32;
    let p = d.ilog2();
    let recip32 = (((1u64 << (32 + p)) - 1) / (d as u64)) as u32;
    let neg_sh_u8 = (-(p as i8)) as u8;
    let meta32 = (freq as u32) | ((cumfreq as u32) << 12) | ((neg_sh_u8 as u32) << 24);
    (recip32 as u64) | ((meta32 as u64) << 32)
}

#[cfg(all(
    test,
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
pub(crate) fn rans_div4_neon_for_tests(states: [u32; 4], packed: [u64; 4]) -> [u32; 4] {
    use core::arch::aarch64::vdupq_n_u32;
    use core::arch::aarch64::vld1q_u32;
    use core::arch::aarch64::vld1q_u64;
    use core::arch::aarch64::vreinterpretq_u32_u64;
    use core::arch::aarch64::vst1q_u32;
    use core::arch::aarch64::vuzp1q_u32;
    use core::arch::aarch64::vuzp2q_u32;

    let mut out = [0u32; 4];
    // SAFETY: `cfg` guarantees NEON on little-endian `aarch64`, and arrays are fixed-size.
    unsafe {
        let s = vld1q_u32(states.as_ptr());
        let e01 = vld1q_u64(packed.as_ptr());
        let e23 = vld1q_u64(packed.as_ptr().add(2));
        let recip = vuzp1q_u32(vreinterpretq_u32_u64(e01), vreinterpretq_u32_u64(e23));
        let meta = vuzp2q_u32(vreinterpretq_u32_u64(e01), vreinterpretq_u32_u64(e23));
        let q = neon::rans_div4_neon(s, recip, meta, vdupq_n_u32(1));
        vst1q_u32(out.as_mut_ptr(), q);
    }
    out
}

/// Struct-of-arrays encode table of one static byte-rANS model.
pub(crate) struct RansEncTables {
    pub(crate) x_max: [u32; 256],
    pub(crate) freq: [u32; 256],
    pub(crate) cumfreq: [u32; 256],
    pub(crate) recip: [u64; 256],
    pub(crate) neon_packed: [u64; 256],
}

/// Runs the 32-lane static byte-rANS encoder over `bm[..nbytes]` with a SIMD kernel, pushing
/// renormalization words to `emitted_rev` exactly as the scalar encoder does. Returns `false`
/// without touching anything when no kernel applies.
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
        if !neon_disabled_for_tests() && !bm.is_empty() {
            let n_stripes = bm.len().div_ceil(32);
            emitted_rev.reserve(n_stripes * 32 + 16);
            // SAFETY: `cfg` guarantees NEON on little-endian `aarch64`, `bm` is non-empty, and
            // `emitted_rev` has capacity for `n_stripes * 32 + 16` words.
            unsafe {
                let base = emitted_rev.len();
                let written = neon::encode_byte_rans_neon(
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
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if (feats.avx512_base || feats.avx2 && feats.popcnt) && !bm.is_empty() {
            let n_stripes = bm.len().div_ceil(32);
            emitted_rev.reserve(n_stripes * 32 + 16);
            // SAFETY: Runtime CPUID verified the AVX-512 set, and `emitted_rev` has room for one
            // word per lane per stripe plus a 16-word store overhang.
            unsafe {
                let base = emitted_rev.len();
                let written = if feats.avx512_base {
                    x86_512::encode_byte_rans_avx512(
                        bm,
                        flip,
                        tail_mask,
                        tables,
                        states,
                        emitted_rev.as_mut_ptr().add(base),
                    )
                } else {
                    x86::encode_byte_rans_avx2(
                        bm,
                        flip,
                        tail_mask,
                        tables,
                        states,
                        emitted_rev.as_mut_ptr().add(base),
                    )
                };
                emitted_rev.set_len(base + written);
            }
            return true;
        }
    }
    let _ = (bm, flip, tail_mask, tables, states, emitted_rev);
    false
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
        if words_rev.len() >= 32 && feats.avx512_base {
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

/// Writes `lut[src[i]]` into `dst[i]` and returns `true` if any written byte equals `0xFF`.
///
/// Encoders map absent symbols to `0xFF`, so the result flags a symbol missing from the tree.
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
#[inline]
pub(crate) fn map_bytes_lut_bounded(src: &[u8], lut: &[u8; 256], max_sym: u8, dst: &mut [u8]) {
    assert!(dst.len() >= src.len(), "LUT output buffer too short");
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
        if bytes.len() >= 64 && feats.avx512_base {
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

/// Scans `bytes` for symbols whose `counts[b] == 0`, adding their exact occurrence counts in
/// `bytes` to `counts` and stopping early once unseen occurrences exceed `max_unseen`.
pub(crate) fn patch_unseen_counts(
    bytes: &[u8],
    counts: &mut [u64; 256],
    max_unseen: usize,
) -> usize {
    #[cfg(target_arch = "x86_64")]
    let mut known = [0u8; 4];
    #[cfg(target_arch = "x86_64")]
    let mut n_known = 0;
    let mut unseen_bm = [0u8; 32];
    let mut any_unseen = false;
    for (i, &c) in counts.iter().enumerate() {
        if c == 0 {
            unseen_bm[i >> 3] |= 1u8 << (i & 7);
            any_unseen = true;
        }
        #[cfg(target_arch = "x86_64")]
        if c != 0 {
            if n_known < known.len() {
                known[n_known] = i as u8;
            }
            n_known += 1;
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
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if (1..=4).contains(&n_known) {
            if bytes.len() >= 64 && feats.avx512_base {
                // SAFETY: CPUID verifies AVX-512F/BW and `known` holds 1..=4 initial symbols.
                return unsafe {
                    x86_512::patch_unseen_small_avx512(bytes, &known[..n_known], counts, max_unseen)
                };
            }
            if bytes.len() >= 32 && feats.avx2 {
                // SAFETY: CPUID verifies AVX2 and `known` holds 1..=4 initial symbols.
                return unsafe {
                    x86::patch_unseen_small_avx2(bytes, &known[..n_known], counts, max_unseen)
                };
            }
        }

        if bytes.len() >= 64 && feats.avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set.
            return unsafe {
                x86_512::patch_unseen_counts_avx512(bytes, &unseen_bm, counts, max_unseen)
            };
        }
        if bytes.len() >= 32 && feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2`.
            return unsafe { x86::patch_unseen_counts_avx2(bytes, &unseen_bm, counts, max_unseen) };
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

#[cfg(test)]
#[inline]
pub(crate) fn map_bytes_lut_scalar(src: &[u8], lut: &[u8; 256], dst: &mut [u8]) -> bool {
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

/// Packs `n` codes (`ranks[i] - base_rank`, each in `0..(1 << depth)`) into `ceil(n * depth / 8)`
/// bytes using the hybrid `512` / `128` / natural vertical flat layout (`depth in 2..=7`) without
/// zero-filling `dst` beforehand.
pub(crate) fn pack_flat_codes(depth: u8, ranks: &[u8], base_rank: u8, dst: &mut Vec<u8>) {
    debug_assert!((2..=8).contains(&depth));
    debug_assert!(
        ranks
            .iter()
            .all(|&r| u16::from(r.wrapping_sub(base_rank)) < (1u16 << depth)),
        "pack_flat_codes rank out of range for depth={depth}, base_rank={base_rank}"
    );
    let len = ranks.len();
    if len == 0 {
        return;
    }
    if depth == 8 && base_rank == 0 {
        dst.extend_from_slice(ranks);
        return;
    }
    if depth == 8 {
        let start = dst.len();
        dst.reserve(len);
        // SAFETY: `dst` reserved `len` bytes and every byte in `start..start + len` is written.
        unsafe {
            let p = dst.as_mut_ptr().add(start);
            for (i, &r) in ranks.iter().enumerate() {
                *p.add(i) = r.wrapping_sub(base_rank);
            }
            dst.set_len(start + len);
        }
        return;
    }

    let depth_usize = usize::from(depth);
    let start_len = dst.len();
    let nbytes = (len * depth_usize).div_ceil(8);
    let n512 = vert_n512(len, depth);
    let rem = len - n512;
    let n128 = vert_n128(rem, depth);
    let nat = rem - n128;
    let bytes512 = (n512 * depth_usize) >> 3;
    let bytes128 = (n128 * depth_usize) >> 3;

    dst.reserve(nbytes);
    // SAFETY: `dst.reserve(nbytes)` guarantees `start_len + nbytes <= dst.capacity()`.
    let base_ptr = unsafe { dst.as_mut_ptr().add(start_len) };

    if n512 > 0 {
        // SAFETY: `n512` is a multiple of `512` and `base_ptr` is valid for `bytes512` byte writes.
        unsafe { vert512_pack(depth, &ranks[..n512], base_rank, base_ptr) };
    }

    if n128 > 0 {
        // SAFETY: `n128` is a multiple of `128` and `base_ptr.add(bytes512)` is valid for `bytes128` byte writes.
        unsafe {
            vert_pack(
                depth,
                &ranks[n512..n512 + n128],
                base_rank,
                base_ptr.add(bytes512),
            );
        }
    }

    if nat > 0 {
        let nat_bytes = nbytes - bytes512 - bytes128;
        // SAFETY: `base_ptr.add(bytes512 + bytes128)` is valid for `nat_bytes` byte writes.
        unsafe {
            pack_flat_nat_raw(
                depth,
                &ranks[n512 + n128..],
                base_rank,
                base_ptr.add(bytes512 + bytes128),
                nat_bytes,
            );
        }
    }

    // SAFETY: Every byte in `start_len..start_len + nbytes` was initialized above.
    unsafe { dst.set_len(start_len + nbytes) };
}

/// # Safety
/// `ranks.len()` must be a multiple of `512`, every `ranks[i].wrapping_sub(base_rank)` must be
/// `< (1 << depth)`, and `out` must be valid for writes of `(ranks.len() * depth) >> 3` bytes.
#[inline]
unsafe fn vert512_pack(depth: u8, ranks: &[u8], base_rank: u8, out: *mut u8) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if !neon_disabled_for_tests() {
        // SAFETY: `cfg` guarantees NEON and caller upholds pointer/range preconditions.
        unsafe { neon::vert512_pack_neon(depth, ranks, base_rank, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512_base {
            // SAFETY: Runtime CPUID verified the AVX-512 set; caller upholds preconditions.
            unsafe { x86_512::vert512_pack_avx512(depth, ranks, base_rank, out) };
            return;
        }
        if feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2`; caller upholds preconditions.
            unsafe { x86::vert512_pack_avx2(depth, ranks, base_rank, out) };
            return;
        }
    }
    // SAFETY: Caller upholds pointer/range preconditions.
    unsafe { vert512_pack_scalar(depth, ranks, base_rank, out) };
}

/// # Safety
/// `ranks.len()` must be a multiple of `128`, every `ranks[i].wrapping_sub(base_rank)` must be
/// `< (1 << depth)`, and `out` must be valid for writes of `(ranks.len() * depth) >> 3` bytes.
#[inline]
unsafe fn vert_pack(depth: u8, ranks: &[u8], base_rank: u8, out: *mut u8) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if !neon_disabled_for_tests() {
        // SAFETY: `cfg` guarantees NEON and caller upholds pointer/range preconditions.
        unsafe { neon::vert_pack_neon(depth, ranks, base_rank, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512_base {
            // SAFETY: Runtime CPUID verified the AVX-512 set; caller upholds preconditions.
            unsafe { x86_512::vert_pack_avx512(depth, ranks, base_rank, out) };
            return;
        }
        if feats.avx2 {
            // SAFETY: Runtime CPUID verified `avx2`; caller upholds preconditions.
            unsafe { x86::vert_pack_avx2(depth, ranks, base_rank, out) };
            return;
        }
    }
    // SAFETY: Caller upholds pointer/range preconditions.
    unsafe { vert_pack_scalar(depth, ranks, base_rank, out) };
}

#[inline]
unsafe fn pack_flat_nat_raw(
    depth: u8,
    ranks: &[u8],
    base_rank: u8,
    out_ptr: *mut u8,
    nbytes: usize,
) {
    let len = ranks.len();
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let done = if !neon_disabled_for_tests() && len >= 16 && depth <= 7 {
        // SAFETY: `cfg` guarantees NEON and all SIMD stores stay within `out_ptr[..nbytes]`.
        unsafe { neon::pack_flat_codes_neon(depth, ranks, base_rank, out_ptr, nbytes) }
    } else {
        0
    };
    #[cfg(target_arch = "x86_64")]
    let done = if depth == 7 && len >= 64 && x86::features().avx512 {
        // SAFETY: Runtime CPUID verified the AVX-512 set and `out_ptr` holds `nbytes` bytes.
        unsafe { x86_512::pack_flat_d7_avx512(ranks, base_rank, out_ptr) }
    } else if len >= 32 && depth <= 7 && x86::features().avx2 {
        // SAFETY: Runtime CPUID verified `avx2` and `out_ptr` holds `nbytes` bytes.
        unsafe { x86::pack_flat_codes_avx2(depth, ranks, base_rank, out_ptr, nbytes) }
    } else {
        0
    };
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    let done = 0usize;
    if done < len {
        // SAFETY: `done` is a multiple of 8 (`(done * depth) % 8 == 0`), and the scalar tail
        // writes every remaining byte up to `nbytes`.
        unsafe { pack_flat_codes_tail_scalar(depth, ranks, done, base_rank, out_ptr, nbytes) };
    }
}

#[cfg(test)]
#[inline]
pub(crate) fn pack_flat_codes_scalar(depth: u8, ranks: &[u8], base_rank: u8, dst: &mut Vec<u8>) {
    let len = ranks.len();
    if len == 0 {
        return;
    }
    if depth == 8 {
        dst.extend(ranks.iter().map(|&r| r.wrapping_sub(base_rank)));
        return;
    }
    let depth_usize = usize::from(depth);
    let start_len = dst.len();
    let nbytes = (len * depth_usize).div_ceil(8);
    let n512 = vert_n512(len, depth);
    let rem = len - n512;
    let n128 = vert_n128(rem, depth);
    let nat = rem - n128;
    let bytes512 = (n512 * depth_usize) >> 3;
    let bytes128 = (n128 * depth_usize) >> 3;

    dst.reserve(nbytes);
    // SAFETY: `dst.reserve(nbytes)` guarantees `start_len + nbytes <= dst.capacity()`.
    let base_ptr = unsafe { dst.as_mut_ptr().add(start_len) };
    if n512 > 0 {
        // SAFETY: `base_ptr` is valid for `bytes512` writes.
        unsafe { vert512_pack_scalar(depth, &ranks[..n512], base_rank, base_ptr) };
    }
    if n128 > 0 {
        // SAFETY: `base_ptr.add(bytes512)` is valid for `bytes128` writes.
        unsafe {
            vert_pack_scalar(
                depth,
                &ranks[n512..n512 + n128],
                base_rank,
                base_ptr.add(bytes512),
            );
        }
    }
    if nat > 0 {
        let nat_bytes = nbytes - bytes512 - bytes128;
        // SAFETY: `base_ptr.add(bytes512 + bytes128)` is valid for `nat_bytes` writes.
        unsafe {
            pack_flat_codes_tail_scalar(
                depth,
                &ranks[n512 + n128..],
                0,
                base_rank,
                base_ptr.add(bytes512 + bytes128),
                nat_bytes,
            );
        }
    }
    // SAFETY: Every byte in `start_len..start_len + nbytes` was initialized above.
    unsafe { dst.set_len(start_len + nbytes) };
}

#[inline]
unsafe fn pack_flat_codes_tail_scalar(
    depth: u8,
    ranks: &[u8],
    start: usize,
    base_rank: u8,
    out_ptr: *mut u8,
    nbytes: usize,
) {
    let len = ranks.len();
    let depth_usize = usize::from(depth);
    let bit_pos = start * depth_usize;
    debug_assert_eq!(bit_pos & 7, 0);
    let mut byte_idx = bit_pos >> 3;
    let mut bits = bit_pos & 7;
    let mut acc = if bits > 0 {
        // SAFETY: When `bits > 0`, `out_ptr[byte_idx]` was already written by the prefix `< start`.
        u64::from(unsafe { *out_ptr.add(byte_idx) }) & ((1u64 << bits) - 1)
    } else {
        0u64
    };
    let code_mask = (1u64 << depth_usize) - 1;
    for &rank in &ranks[start..len] {
        let code = u64::from(rank.wrapping_sub(base_rank)) & code_mask;
        acc |= code << bits;
        bits += depth_usize;
        while bits >= 8 {
            // SAFETY: `byte_idx < nbytes`.
            unsafe { *out_ptr.add(byte_idx) = acc as u8 };
            acc >>= 8;
            bits -= 8;
            byte_idx += 1;
        }
    }
    if bits > 0 {
        // SAFETY: `byte_idx == nbytes - 1 < nbytes`.
        unsafe { *out_ptr.add(byte_idx) = acc as u8 };
        byte_idx += 1;
    }
    debug_assert_eq!(byte_idx, nbytes);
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
        if feats.avx512_base {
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

/// Compares complete 64-byte groups directly into packed output, dispatching once per batch.
pub(crate) fn byte_predicate_words_into<const LT: bool>(
    src: &[u8],
    target: u8,
    invert: bool,
    out: &mut [MaybeUninit<u8>],
) {
    assert!(src.len().is_multiple_of(64) && out.len() >= src.len() / 8);
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512_base {
            // SAFETY: Runtime CPUID verified F/BW; all loads and stores fit the slices.
            unsafe { x86_512::byte_predicate_words_avx512::<LT>(src, target, invert, out) };
            return;
        }
        if feats.avx2 {
            // SAFETY: Runtime CPUID verified AVX2; all loads and stores fit the slices.
            unsafe { x86::byte_predicate_words_avx2::<LT>(src, target, invert, out) };
            return;
        }
    }
    let (chunks, _) = src.as_chunks::<64>();
    let (destinations, _) = out.as_chunks_mut::<8>();
    for (chunk, dst) in chunks.iter().zip(destinations) {
        let word = chunk.iter().enumerate().fold(0u64, |mask, (i, &v)| {
            mask | (u64::from((if LT { v < target } else { v == target }) ^ invert) << i)
        });
        for (d, b) in dst.iter_mut().zip(word.to_le_bytes()) {
            d.write(b);
        }
    }
}

/// Packs 64 `0/1` bytes (each byte must be strictly `0` or `1`) into one `u64` bitmask in `O(1)`
/// SIMD / SWAR instructions.
#[inline]
pub(crate) fn pack_64_bytes01(chunk64: &[u8]) -> u64 {
    let chunk64 = &chunk64[..64];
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

#[inline]
pub(crate) fn pack_64_bytes01_scalar(chunk64: &[u8]) -> u64 {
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

/// Moves a frame body towards the start of its buffer. On the profiled Xeon, libc's ERMS
/// path serializes close left overlaps above 16 KiB; the vector loop avoids that cliff.
/// Keep libc for smaller moves and distances at least one cache line.
pub(crate) fn shift_frame_body_left(buf: &mut [u8], src: usize, dst: usize, n: usize) {
    assert!(dst <= src && src <= buf.len() && n <= buf.len() - src);
    if n > 16_384 && src - dst < 64 && src != dst {
        #[cfg(target_arch = "x86_64")]
        {
            let feats = x86::features();
            let base = buf.as_mut_ptr();
            if feats.avx512_base {
                // SAFETY: Runtime CPUID verified F/BW; the checked ranges fit the same buffer,
                // and dst < src makes forward traversal safe under overlap.
                unsafe { x86_512::copy_left_avx512(base.add(src), base.add(dst), n) };
                return;
            }
            if feats.avx2 {
                // SAFETY: Runtime CPUID verified AVX2, with the same checked bounds/order.
                unsafe { x86::copy_left_avx2(base.add(src), base.add(dst), n) };
                return;
            }
        }
    }
    buf.copy_within(src..src + n, dst);
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;
#[cfg(target_arch = "x86_64")]
pub(crate) mod x86;
#[cfg(target_arch = "x86_64")]
pub(crate) mod x86_512;
#[cfg(target_arch = "x86_64")]
mod x86_probe;

/// Highest SIMD kernel level a thread may use. Only tests change it, so that they run every kernel
/// a machine has, not only the widest one.
#[cfg(all(test, target_arch = "x86_64", feature = "std"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KernelCap {
    /// Every kernel this machine supports.
    Native,
    /// x86-64-v4 without VBMI/VBMI2, GFNI, BITALG, or vector popcount.
    V4,
    /// No `AVX-512` kernels: `AVX2` and narrower.
    NoAvx512,
}

/// Caps the SIMD kernels this thread uses at `cap`.
#[cfg(all(test, target_arch = "x86_64", feature = "std"))]
pub(crate) fn set_kernel_cap(cap: KernelCap) {
    x86::KERNEL_CAP.with(|cell| cell.set(cap));
}

/// Disables the AVX-512 kernels on this thread, so tests can run the AVX2 kernels too.
#[cfg(all(test, target_arch = "x86_64", feature = "std"))]
pub(crate) fn set_avx512_disabled_for_tests(disabled: bool) {
    set_kernel_cap(if disabled {
        KernelCap::NoAvx512
    } else {
        KernelCap::Native
    });
}

#[cfg(all(test, target_arch = "aarch64", feature = "std"))]
std::thread_local! {
    /// Lets tests verify NEON LUT, partition, byte-rANS, and slot-DP kernels against the scalar
    /// fallbacks on `aarch64`.
    static DISABLE_NEON_FAST: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

#[cfg(all(test, target_arch = "aarch64", feature = "std"))]
pub(crate) fn set_neon_disabled_for_tests(disabled: bool) {
    DISABLE_NEON_FAST.with(|cell| cell.set(disabled));
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
pub(crate) fn neon_disabled_for_tests() -> bool {
    #[cfg(all(test, feature = "std"))]
    {
        DISABLE_NEON_FAST.with(core::cell::Cell::get)
    }
    #[cfg(not(all(test, feature = "std")))]
    {
        false
    }
}

/// Runs one destination row of the `solve_slot_dp` doubling transition with a SIMD kernel,
/// returning `false` without touching `cost` when none applies.
#[expect(clippy::too_many_arguments)]
#[inline]
pub(crate) fn dp_double_row_simd(
    cost: &mut [MaybeUninit<f32>],
    row_off: &[u32],
    nrow_off: usize,
    jlo: usize,
    jhi2: usize,
    t0: usize,
    pp: usize,
    base_odd: usize,
    add_b0: &[f32],
) -> bool {
    assert!(
        nrow_off + jhi2 < cost.len() && t0 + jhi2 < row_off.len() && 2 * jhi2 + pp < add_b0.len(),
        "dp_double_row_simd slice bounds mismatch"
    );
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512_base && cost.len() < i32::MAX as usize {
            // SAFETY: Runtime CPUID verified `AVX512F`; `solve_slot_dp_inner` passes the bounds
            // its scalar loop reads, and `cost` indices fit `i32`.
            unsafe {
                x86_512::dp_double_row_avx512(
                    cost, row_off, nrow_off, jlo, jhi2, t0, pp, base_odd, add_b0,
                );
            }
            return true;
        }
        if feats.avx2 && cost.len() < i32::MAX as usize {
            // SAFETY: Runtime CPUID verified AVX2; source/destination bounds match the
            // AVX-512 and scalar transitions, and every gather index fits i32.
            unsafe {
                x86::dp_double_row_avx2(
                    cost, row_off, nrow_off, jlo, jhi2, t0, pp, base_odd, add_b0,
                );
            }
            return true;
        }
    }
    let _ = (cost, row_off, nrow_off, jlo, jhi2, t0, pp, base_odd, add_b0);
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
            // SAFETY: `cfg` guarantees NEON on little-endian `aarch64`; `out` holds `out.len()` bytes.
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
        let feats = x86::features();
        if feats.avx512_base {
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
            // SAFETY: Runtime CPUID verified AVX2+POPCNT; arrays have fixed table/state
            // bounds and the kernel checks word reads and exact output stores.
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

/// Runs the `solve_slot_dp` 0/1 row knapsack sweep in SIMD registers when `jcap < 36` and a target
/// kernel is available, returning `true` if handled.
#[expect(clippy::too_many_arguments)]
#[inline]
pub(crate) fn dp_sweep_row_simd(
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
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if dpt_stride >= ((jcap + 4) & !3) && !neon_disabled_for_tests() {
            // SAFETY: `cfg` guarantees NEON and bounds were checked above.
            unsafe {
                neon::dp_sweep_row_neon(
                    row, prow, jcap, border, bmax, a_row, tc1, dpt_parity, dpt_stride,
                );
            }
            return true;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512_base || feats.avx2 {
            assert!(
                row.len() > jcap
                    && prow.len() > jcap
                    && dpt_parity.len() >= (bmax + 1) * dpt_stride,
                "dp_sweep_row_simd slice bounds mismatch"
            );
            if feats.avx512_base {
                // SAFETY: CPUID verified AVX512F+BW+VL; slice bounds were asserted above.
                unsafe {
                    x86_512::dp_sweep_row_avx512(
                        row, prow, jcap, border, bmax, a_row, tc1, dpt_parity, dpt_stride,
                    );
                }
            } else {
                // SAFETY: CPUID verified AVX2; slice bounds were asserted above.
                unsafe {
                    x86::dp_sweep_row_avx2(
                        row, prow, jcap, border, bmax, a_row, tc1, dpt_parity, dpt_stride,
                    );
                }
            }
            return true;
        }
    }
    let _ = (
        row, prow, jcap, border, bmax, a_row, tc1, dpt_parity, dpt_stride,
    );
    false
}

/// Returns None without writes when SIMD compaction is unsupported. Only bytes unequal to
/// leaf are copied to out, with stable order and 64 bytes of writable slack.
pub(crate) fn partition_leaf_child(
    src: &[u8],
    leaf: u8,
    bm: &mut [u8],
    out: &mut [u8],
    left: bool,
) -> Option<usize> {
    assert!(bm.len() >= src.len().div_ceil(8));
    assert!(out.len() >= src.len() + PARTITION_SLACK);
    #[cfg(target_arch = "x86_64")]
    {
        let f = x86::features();
        if f.avx512 {
            // SAFETY: CPUID checked the complete feature set, slice borrows are disjoint,
            // and the upfront checks leave room for every full-width compacting store.
            return Some(unsafe {
                if left {
                    x86_512::partition_leaf_child_avx512::<true>(src, leaf, bm, out)
                } else {
                    x86_512::partition_leaf_child_avx512::<false>(src, leaf, bm, out)
                }
            });
        }
        if f.avx2 {
            // SAFETY: CPUID checked the complete feature set, slice borrows are disjoint,
            // and the upfront checks leave room for every full-width compacting store.
            return Some(unsafe {
                if left {
                    x86::partition_leaf_child_avx2::<true>(src, leaf, bm, out)
                } else {
                    x86::partition_leaf_child_avx2::<false>(src, leaf, bm, out)
                }
            });
        }
    }
    let _ = (src, leaf, bm, out, left);
    None
}

/// Returns the repeated symbol only after validating the complete slice.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
pub(crate) fn constant_byte(bytes: &[u8]) -> Option<u8> {
    let symbol = *bytes.first()?;
    if bytes.len() < 64 {
        return bytes.iter().all(|&b| b == symbol).then_some(symbol);
    }
    let repeated = u64::from_le_bytes([symbol; 8]);
    let word = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().expect("full word"));
    if word(0) != repeated || word(bytes.len() - 8) != repeated {
        return None;
    }
    let step = (bytes.len() - 8) / 7;
    for i in 1..7 {
        if word(i * step) != repeated {
            return None;
        }
    }
    let f = x86::features();
    let equal = if f.avx512_base {
        // SAFETY: complete CPU feature set checked; all input loads are bounded.
        unsafe { x86_512::all_equal_avx512(bytes, symbol) }
    } else if f.avx2 {
        // SAFETY: complete CPU feature set checked; all input loads are bounded.
        unsafe { x86::all_equal_avx2(bytes, symbol) }
    } else {
        bytes.iter().all(|&b| b == symbol)
    };
    equal.then_some(symbol)
}

/// Exact histogram shortcut for byte-valued boolean segments. The short probe only rejects;
/// the complete SIMD pass validates every byte and counts ones before reporting success.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
pub(crate) fn count_zero_one_bytes(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 64 {
        return bytes.iter().try_fold(0usize, |sum, &byte| {
            (byte <= 1).then(|| sum + usize::from(byte))
        });
    }
    if bytes[0] > 1 {
        return None;
    }
    let step = (bytes.len() - 8) / 7;
    let mut bits = 0u64;
    for octant in 0..8 {
        let at = octant * step;
        bits |= u64::from_le_bytes(
            bytes[at..at + 8]
                .try_into()
                .expect("eight-byte probe window"),
        );
    }
    if bits & 0xFEFE_FEFE_FEFE_FEFE != 0 {
        return None;
    }
    let f = x86::features();
    if f.avx512_base {
        // SAFETY: CPU features are checked; the kernel validates all input bytes and bounds.
        return unsafe { x86_512::count_zero_one_bytes_avx512(bytes) };
    }
    if f.avx2 {
        // SAFETY: same guarantees for AVX2.
        return unsafe { x86::count_zero_one_bytes_avx2(bytes) };
    }
    None
}

/// Copies initialized packed bytes into an uninitialized output, applying one byte XOR mask.
pub(crate) fn copy_xor_bytes_into(src: &[u8], xor: u8, out: &mut [core::mem::MaybeUninit<u8>]) {
    let out = &mut out[..src.len()];
    #[cfg(target_arch = "x86_64")]
    if src.len() >= 32 {
        let feats = x86::features();

        if feats.avx2 {
            // SAFETY: Runtime AVX2 check; disjoint slices bound every initialized read/write.
            unsafe { x86::copy_xor_bytes_avx2(src, xor, out) };
            return;
        }
    }
    let words = src.len() / 8;
    let mask = u64::from_ne_bytes([xor; 8]);
    let (source, _) = src[..words * 8].as_chunks::<8>();
    let (dest, _) = out[..words * 8].as_chunks_mut::<8>();
    for (s, d) in source.iter().zip(dest) {
        for (byte, value) in d
            .iter_mut()
            .zip((u64::from_ne_bytes(*s) ^ mask).to_ne_bytes())
        {
            byte.write(value);
        }
    }
    for (d, &s) in out[words * 8..].iter_mut().zip(&src[words * 8..]) {
        d.write(s ^ xor);
    }
}

/// Append whole input words to pending bits. Writes exactly `src.len()` bytes
/// and returns the new shift-bit prefix; input and output are disjoint safe slices.
pub(crate) fn copy_shift_packed_words(
    src: &[u8],
    invert: bool,
    shift: u32,
    carry: u64,
    out: &mut [core::mem::MaybeUninit<u8>],
) -> u64 {
    assert!((1..64).contains(&shift) && src.len().is_multiple_of(8) && out.len() >= src.len());
    #[cfg(target_arch = "x86_64")]
    if src.len() >= 32 {
        let f = x86::features();
        // The measured Xeon favors AVX-512 for medium spans and AVX2 at either end.
        if f.avx512_base && (256..2048).contains(&src.len()) {
            // SAFETY: Runtime base AVX512 and checked word/shift/output bounds. Safe slices are disjoint.
            return unsafe { x86_512::copy_shift_words_avx512(src, invert, shift, carry, out) };
        }
        if f.avx2 {
            // SAFETY: Runtime AVX2 and checked word/shift/output bounds. Safe slices are disjoint.
            return unsafe { x86::copy_shift_words_avx2(src, invert, shift, carry, out) };
        }
    }
    let xor = if invert { u64::MAX } else { 0 };
    let mut carry = carry;
    for (input, dest) in src
        .as_chunks::<8>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<8>().0)
    {
        let word = u64::from_le_bytes(*input) ^ xor;
        let merged = (carry | (word << shift)).to_le_bytes();
        for (d, b) in dest.iter_mut().zip(merged) {
            d.write(b);
        }
        carry = word >> (64 - shift);
    }
    carry
}

pub(crate) fn mapped_root_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        x86::features().avx512
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}
pub(crate) fn partition_mapped_root(
    src: &[u8],
    lut: &[u8; 256],
    max_sym: u8,
    pivot: u8,
    bm: &mut [u8],
    left: &mut [u8],
    right: &mut [u8],
) -> Option<usize> {
    if !mapped_root_available() {
        return None;
    }
    assert!(bm.len() >= src.len().div_ceil(8));
    assert!(left.len() >= src.len() + 64 && right.len() >= src.len() + 64);
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: Runtime dispatch checks every target feature; slice bounds above
        // cover each full-width output store and every bitmap byte. The caller
        // supplies trusted symbols below the selected lookup-table bound.
        Some(unsafe {
            if max_sym < 64 {
                x86_512::mapped_partition::<1, 4>(src, lut, pivot, bm, left, right)
            } else if max_sym < 128 {
                x86_512::mapped_partition::<2, 4>(src, lut, pivot, bm, left, right)
            } else {
                x86_512::mapped_partition::<4, 4>(src, lut, pivot, bm, left, right)
            }
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, lut, max_sym, pivot, bm, left, right);
        None
    }
}

/// BMI2 bit extraction follows the same CPU policy as the existing PDEP decoder.
pub(crate) fn encode_spine_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let f = x86::features();
        f.avx2 && f.fast_pdep && f.popcnt
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// The caller checks availability before growing the scratch bitmap buffer.
pub(crate) fn encode_spine_bits(
    src: &[u8],
    leaves: [u8; 2],
    root_right: bool,
    out: &mut [u8],
) -> (usize, usize) {
    let stride = src.len().div_ceil(8);
    assert!(out.len() >= 2 * stride);
    #[cfg(target_arch = "x86_64")]
    {
        let f = x86::features();
        assert!(f.avx2 && f.fast_pdep && f.popcnt);
        // SAFETY: feature checks cover the complete kernel requirements, input and output
        // borrows are disjoint, and the upfront bound covers both bitmap planes.
        unsafe {
            if f.avx512_base {
                let child_len = if root_right {
                    x86_512::encode_spine_bits_fast::<true>(src, leaves, out, stride)
                } else {
                    x86_512::encode_spine_bits_fast::<false>(src, leaves, out, stride)
                };
                // Count the completed bitmap with the existing SIMD popcount kernel.
                let child_ones =
                    popcount_bits(&out[stride..stride + child_len.div_ceil(8)], child_len);
                return (child_len, child_ones);
            }
            if root_right {
                x86::encode_spine_bits_fast::<true>(src, leaves, out, stride)
            } else {
                x86::encode_spine_bits_fast::<false>(src, leaves, out, stride)
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, leaves, root_right, out);
        unreachable!("feature-gated x86 kernel");
    }
}

/// Unpacks the fixed canonical table and counts every nibble, including invalid lengths.
#[inline]
pub(crate) fn decode_canonical_nibbles(
    nibbles: &[u8; 128],
    lens: &mut [u8; 256],
    hist: &mut [usize; 16],
) {
    #[cfg(target_arch = "x86_64")]
    {
        let f = x86::features();
        if f.avx512 && f.popcnt {
            // SAFETY: Fixed slices cover every load/store and dispatch verifies the ISA.
            unsafe { x86_512::decode_canonical_nibbles_avx512(nibbles, lens, hist) };
            return;
        }
    }
    hist.fill(0);
    for (i, &b) in nibbles.iter().enumerate() {
        let a = b & 15;
        let c = b >> 4;
        lens[2 * i] = a;
        lens[2 * i + 1] = c;
        hist[usize::from(a)] += 1;
        hist[usize::from(c)] += 1;
    }
}

/// Test-only scalar reference helpers and SIMD level toggles.
#[cfg(test)]
pub(crate) mod test_only {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    pub(crate) fn has_avx2() -> bool {
        super::x86::features().avx2
    }
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    pub(crate) fn has_avx512_base() -> bool {
        super::x86::features().avx512_base
    }
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    pub(crate) fn has_avx512() -> bool {
        super::x86::features().avx512
    }

    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    pub(crate) fn set_avx512_disabled(disabled: bool) {
        super::set_avx512_disabled_for_tests(disabled);
    }

    #[cfg(all(target_arch = "aarch64", feature = "std"))]
    pub(crate) fn set_neon_disabled(disabled: bool) {
        super::set_neon_disabled_for_tests(disabled);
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
