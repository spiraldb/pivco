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

/// Trailing readable slack bytes required behind child merge buffers so full-width vector loads
/// (64 bytes with AVX-512) never read out of bounds or drop out of the fast loop.
pub(crate) const MERGE_OVERREAD: usize = 64;

/// Bytes past `len` that [`partition_ranks_by_pivot`]'s left and right outputs must hold so the
/// AVX-512 kernel can store whole 64-byte vectors.
pub(crate) const PARTITION_SLACK: usize = 64;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[repr(align(16))]
pub(super) struct AlignedI8Table(pub(super) [[i8; 16]; 256]);

#[cfg(target_arch = "x86_64")]
#[repr(align(16))]
pub(crate) struct AlignedU8Table16(pub(crate) [[u8; 16]; 256]);

#[repr(align(16))]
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
static MERGE_BITS_TAB: AlignedU8Table8 = build_merge_bits_tab();

/// Compresses the indices `0..8` where `(mask >> j) & 1 == 0` (left partition).
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    target_arch = "x86_64"
))]
pub(super) static COMPRESS_LEFT_TAB: AlignedU8Table8 = build_compress_tab(false);

/// Compresses the indices `0..8` where `(mask >> j) & 1 == 1` (right partition).
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    target_arch = "x86_64"
))]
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

/// Counts set bits in the first `k` bits of `bm`.
#[inline]
pub(crate) fn popcount_bits(bm: &[u8], k: usize) -> usize {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // `popcount_bits_neon` accumulates into 8 `u16` lanes (each <= 65,535 -> safe up to
        // 524,280 bits) and widens horizontally via `vaddlvq_u16` (`u32`).
        if (128..=524_280).contains(&k) && bm.len() >= k.div_ceil(8) {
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

/// Raw-pointer inner dispatcher for 2-way merge (`left` and `right` may alias `out`'s tail
/// strictly at or after the write cursor, i.e., `side_offset + consumed >= idx`).
///
/// # Safety
/// - `out_ptr` must be valid for writes of `k` bytes.
/// - `l_base` must be valid for reads of `l_len` bytes, and `l_len >= k - popcount(bm, k)`.
/// - `r_base` must be valid for reads of `r_len` bytes, and `r_len >= popcount(bm, k)`.
/// - `bm.len() * 8 >= k`.
/// - If either `l_base` or `r_base` aliases `out_ptr`, it must be derived from `out_ptr` at an
///   offset `>= k_other` so writes at `idx` never overwrite unread bytes.
#[inline]
unsafe fn merge_vec_vec_raw(
    bm: &[u8],
    k: usize,
    l_base: *const u8,
    l_len: usize,
    r_base: *const u8,
    r_len: usize,
    out_ptr: *mut u8,
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if l_len >= 16 && r_len >= 16 {
            // SAFETY: Preconditions guarantee valid ranges and `cfg` guarantees NEON.
            unsafe { neon::merge_vec_vec_neon(bm, k, l_base, l_len, r_base, r_len, out_ptr) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if x86::features().avx512 {
        // SAFETY: Runtime CPUID verified the AVX-512 set; preconditions as above.
        unsafe { x86_512::merge_vec_vec_avx512(bm, k, l_base, l_len, r_base, r_len, out_ptr) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if l_len >= 16 && r_len >= 16 {
            let feats = x86::features();
            if feats.avx2 && feats.popcnt {
                // SAFETY: Runtime CPUID verified `avx2+popcnt`.
                unsafe { x86::merge_vec_vec_avx2(bm, k, l_base, l_len, r_base, r_len, out_ptr) };
                return;
            }
        }
    }
    // SAFETY: Preconditions guarantee all reads/writes stay in bounds.
    unsafe { merge_vec_vec_tail_raw(bm, 0, k, l_base, 0, r_base, 0, out_ptr) };
}

#[inline]
#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn merge_vec_vec_tail_raw(
    bm: &[u8],
    mut idx: usize,
    k: usize,
    l_base: *const u8,
    mut lc: usize,
    r_base: *const u8,
    mut rc: usize,
    out_ptr: *mut u8,
) {
    while idx < k {
        let bit = (bm[idx >> 3] >> (idx & 7)) & 1;
        if bit != 0 {
            // SAFETY: Caller guarantees `rc < r_len` and `idx < k`.
            unsafe { *out_ptr.add(idx) = *r_base.add(rc) };
            rc += 1;
        } else {
            // SAFETY: Caller guarantees `lc < l_len` and `idx < k`.
            unsafe { *out_ptr.add(idx) = *l_base.add(lc) };
            lc += 1;
        }
        idx += 1;
    }
}

/// Bottom-up 2-way merge where both `left` and `right` are disjoint decoded symbol buffers.
#[cfg(test)]
#[inline]
pub(crate) fn merge_vec_vec(bm: &[u8], k: usize, left: &[u8], right: &[u8], out: &mut [u8]) {
    let out = &mut out[..k];
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    // SAFETY: Disjoint slices; `out` has length `k`; callers guarantee `left`/`right` cover counts.
    unsafe {
        merge_vec_vec_raw(
            bm,
            k,
            left.as_ptr(),
            left.len(),
            right.as_ptr(),
            right.len(),
            out.as_mut_ptr(),
        );
    }
}

/// In-place 2-way merge where `left` resides at `buf[k_right..]` (`k_right == popcount(bm, k)`)
/// and `right` is a separate buffer, writing the merged `k` symbols to `buf[..k]`.
///
/// # Safety
/// - `k_right` must equal `popcount_bits(bm, k)` so the merge consumes exactly `k_right` bytes
///   from `right` and `k - k_right` bytes from `buf[k_right..]`, and writes never overtake reads.
#[inline]
pub(crate) unsafe fn merge_vec_vec_in_place_left(
    bm: &[u8],
    k: usize,
    k_right: usize,
    right: &[u8],
    buf: &mut [u8],
) {
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    assert!(
        k_right <= k && buf.len() >= k && right.len() >= k_right,
        "in-place left buffer too short"
    );
    debug_assert_eq!(k_right, popcount_bits(bm, k));
    let l_len = buf.len() - k_right;
    let out_ptr = buf.as_mut_ptr();
    // SAFETY: Caller guarantees `k_right == popcount(bm, k)`; `right.len() >= k_right` and
    // `l_base` is derived from `out_ptr` at offset `k_right`, so at every step
    // `k_right + lc >= idx` and writes to `out_ptr[..idx]` never overtake reads from `l_base`.
    unsafe {
        let l_base = out_ptr.add(k_right).cast_const();
        merge_vec_vec_raw(bm, k, l_base, l_len, right.as_ptr(), right.len(), out_ptr);
    }
}

/// In-place 2-way merge where `right` resides at `buf[k_left..]` (`k_left == k - popcount(bm, k)`)
/// and `left` is a separate buffer, writing the merged `k` symbols to `buf[..k]`.
///
/// # Safety
/// - `k_left` must equal `k - popcount_bits(bm, k)` so the merge consumes exactly `k_left` bytes
///   from `left` and `k - k_left` bytes from `buf[k_left..]`, and writes never overtake reads.
#[inline]
pub(crate) unsafe fn merge_vec_vec_in_place_right(
    bm: &[u8],
    k: usize,
    left: &[u8],
    k_left: usize,
    buf: &mut [u8],
) {
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    assert!(
        k_left <= k && buf.len() >= k && left.len() >= k_left,
        "in-place right buffer too short"
    );
    debug_assert_eq!(k_left, k - popcount_bits(bm, k));
    let r_len = buf.len() - k_left;
    let out_ptr = buf.as_mut_ptr();
    // SAFETY: Caller guarantees `k_left == k - popcount(bm, k)`; `left.len() >= k_left` and
    // `r_base` is derived from `out_ptr` at offset `k_left`, so at every step
    // `k_left + rc >= idx` and writes to `out_ptr[..idx]` never overtake reads from `r_base`.
    unsafe {
        let r_base = out_ptr.add(k_left).cast_const();
        merge_vec_vec_raw(bm, k, left.as_ptr(), left.len(), r_base, r_len, out_ptr);
    }
}

/// Raw-pointer inner dispatcher for constant-plus-vector merge:
/// - `INVERT == false`: `0 -> cst_sym`, `1 -> vec_buf` (`merge_cst_vec`)
/// - `INVERT == true`:  `0 -> vec_buf`, `1 -> cst_sym` (`merge_vec_cst`)
///
/// # Safety
/// Same bounds and in-place tail-aliasing invariants as [`merge_vec_vec_raw`].
#[inline]
unsafe fn merge_cst_side_raw<const INVERT: bool>(
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    v_base: *const u8,
    v_len: usize,
    out_ptr: *mut u8,
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if v_len >= 16 {
            // SAFETY: Preconditions guarantee valid ranges and `cfg` guarantees NEON.
            unsafe { neon::merge_cst_side_neon::<INVERT>(bm, k, cst_sym, v_base, v_len, out_ptr) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if x86::features().avx512 {
        // SAFETY: Runtime CPUID verified the AVX-512 set; preconditions as above.
        unsafe {
            x86_512::merge_cst_side_avx512::<INVERT>(bm, k, cst_sym, v_base, v_len, out_ptr);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if v_len >= 16 {
            let feats = x86::features();
            if feats.avx2 && feats.popcnt {
                // SAFETY: Runtime CPUID verified `avx2+popcnt`.
                unsafe {
                    x86::merge_cst_side_avx2::<INVERT>(bm, k, cst_sym, v_base, v_len, out_ptr);
                }
                return;
            }
        }
    }
    // SAFETY: Preconditions guarantee all reads/writes stay in bounds.
    unsafe { merge_cst_side_tail_raw::<INVERT>(bm, 0, k, cst_sym, v_base, 0, out_ptr) };
}

#[inline]
pub(super) unsafe fn merge_cst_side_tail_raw<const INVERT: bool>(
    bm: &[u8],
    mut idx: usize,
    k: usize,
    cst_sym: u8,
    v_base: *const u8,
    mut vc: usize,
    out_ptr: *mut u8,
) {
    while idx < k {
        let bit = ((bm[idx >> 3] >> (idx & 7)) & 1) != 0;
        let take_vec = bit ^ INVERT;
        if take_vec {
            // SAFETY: Caller guarantees `vc < v_len` and `idx < k`.
            unsafe { *out_ptr.add(idx) = *v_base.add(vc) };
            vc += 1;
        } else {
            // SAFETY: Caller guarantees `idx < k`.
            unsafe { *out_ptr.add(idx) = cst_sym };
        }
        idx += 1;
    }
}

/// Bottom-up merge where `left` is a constant leaf symbol `left_sym` and `right` is a decoded buffer.
#[cfg(test)]
#[inline]
pub(crate) fn merge_cst_vec(bm: &[u8], k: usize, left_sym: u8, right: &[u8], out: &mut [u8]) {
    let out = &mut out[..k];
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    // SAFETY: Disjoint slices and `out` has length `k`.
    unsafe {
        merge_cst_side_raw::<false>(
            bm,
            k,
            left_sym,
            right.as_ptr(),
            right.len(),
            out.as_mut_ptr(),
        );
    }
}

/// In-place `merge_cst_vec` where `right` resides at `buf[k_left..]` (`k_left == k - k_right`).
///
/// # Safety
/// - `k_left` must equal `k - popcount_bits(bm, k)` so the merge consumes exactly `k - k_left`
///   bytes from `buf[k_left..]` and writes never overtake reads.
#[inline]
pub(crate) unsafe fn merge_cst_vec_in_place(
    bm: &[u8],
    k: usize,
    left_sym: u8,
    k_left: usize,
    buf: &mut [u8],
) {
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    assert!(
        k_left <= k && buf.len() >= k,
        "in-place cst_vec buffer too short"
    );
    debug_assert_eq!(k_left, k - popcount_bits(bm, k));
    let v_len = buf.len() - k_left;
    let out_ptr = buf.as_mut_ptr();
    // SAFETY: Caller guarantees `k_left == k - popcount(bm, k)`; `v_base` is derived from
    // `out_ptr` at offset `k_left` so `k_left + rc >= idx`.
    unsafe {
        let v_base = out_ptr.add(k_left).cast_const();
        merge_cst_side_raw::<false>(bm, k, left_sym, v_base, v_len, out_ptr);
    }
}

/// Bottom-up merge where `left` is a decoded buffer and `right` is a constant leaf symbol `right_sym`.
#[cfg(test)]
#[inline]
pub(crate) fn merge_vec_cst(bm: &[u8], k: usize, left: &[u8], right_sym: u8, out: &mut [u8]) {
    let out = &mut out[..k];
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    // SAFETY: Disjoint slices and `out` has length `k`.
    unsafe {
        merge_cst_side_raw::<true>(
            bm,
            k,
            right_sym,
            left.as_ptr(),
            left.len(),
            out.as_mut_ptr(),
        );
    }
}

/// In-place `merge_vec_cst` where `left` resides at `buf[k_right..]`.
///
/// # Safety
/// - `k_right` must equal `popcount_bits(bm, k)` so the merge consumes exactly `k - k_right`
///   bytes from `buf[k_right..]` and writes never overtake reads.
#[inline]
pub(crate) unsafe fn merge_vec_cst_in_place(
    bm: &[u8],
    k: usize,
    k_right: usize,
    right_sym: u8,
    buf: &mut [u8],
) {
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    assert!(
        k_right <= k && buf.len() >= k,
        "in-place vec_cst buffer too short"
    );
    debug_assert_eq!(k_right, popcount_bits(bm, k));
    let v_len = buf.len() - k_right;
    let out_ptr = buf.as_mut_ptr();
    // SAFETY: Caller guarantees `k_right == popcount(bm, k)`; `v_base` is derived from
    // `out_ptr` at offset `k_right` so `k_right + lc >= idx`.
    unsafe {
        let v_base = out_ptr.add(k_right).cast_const();
        merge_cst_side_raw::<true>(bm, k, right_sym, v_base, v_len, out_ptr);
    }
}

/// Bottom-up merge where both children are leaf symbols (`0 -> left_sym`, `1 -> right_sym`).
#[inline]
pub(crate) fn merge_cst_cst(bm: &[u8], k: usize, left_sym: u8, right_sym: u8, out: &mut [u8]) {
    let out = &mut out[..k];
    assert!(bm.len() * 8 >= k, "bitmap too short for k={k}");
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `cfg` guarantees NEON; `bm` covers all `k` bits and `out.len() == k`.
        unsafe { neon::merge_cst_cst_neon(bm, k, left_sym, right_sym, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if x86::features().avx512 {
        // SAFETY: Runtime CPUID verified the AVX-512 set and `out.len() == k`.
        unsafe { x86_512::merge_cst_cst_avx512(bm, k, left_sym, right_sym, out.as_mut_ptr()) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86::features().avx2 {
            // SAFETY: Runtime CPUID verified `avx2` and `out.len() == k`.
            unsafe { x86::merge_cst_cst_avx2(bm, k, left_sym, right_sym, out) };
            return;
        }
    }
    #[allow(unreachable_code)]
    merge_cst_cst_scalar(bm, k, left_sym, right_sym, out);
}

#[inline]
pub(crate) fn merge_cst_cst_scalar(
    bm: &[u8],
    k: usize,
    left_sym: u8,
    right_sym: u8,
    out: &mut [u8],
) {
    let delta = left_sym ^ right_sym;
    let mut pos = 0usize;
    while pos + 8 <= k {
        let row = MERGE_BITS_TAB.0[usize::from(bm[pos >> 3])];
        for bit in 0..8 {
            out[pos + bit] = left_sym ^ (delta & row[bit]);
        }
        pos += 8;
    }
    while pos < k {
        let mb = (bm[pos >> 3] >> (pos & 7)) & 1;
        out[pos] = if mb != 0 { right_sym } else { left_sym };
        pos += 1;
    }
}

#[cfg(test)]
#[inline]
pub(crate) fn merge_vec_vec_scalar(bm: &[u8], k: usize, left: &[u8], right: &[u8], out: &mut [u8]) {
    let out = &mut out[..k];
    // SAFETY: Disjoint slices and `out.len() == k`.
    unsafe {
        merge_vec_vec_tail_raw(
            bm,
            0,
            k,
            left.as_ptr(),
            0,
            right.as_ptr(),
            0,
            out.as_mut_ptr(),
        );
    }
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
    unsafe {
        merge_cst_side_tail_raw::<false>(bm, 0, k, left_sym, right.as_ptr(), 0, out.as_mut_ptr());
    }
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
    unsafe {
        merge_cst_side_tail_raw::<true>(bm, 0, k, right_sym, left.as_ptr(), 0, out.as_mut_ptr());
    }
}

/// Unpacks `n` packed `d`-bit codes (`d in 2..=8`) from `packed` through `c2s[0..(1<<d)]` into
/// `out[..n]`.
#[inline]
pub(crate) fn unpack_flat_codes(d: u8, n: usize, packed: &[u8], c2s: &[u8; 256], out: &mut [u8]) {
    let out = &mut out[..n];
    debug_assert!((2..=8).contains(&d));
    if d >= 7 {
        unpack_flat_wide(d, n, packed, c2s, out);
        return;
    }
    let c2s = c2s
        .first_chunk::<64>()
        .unwrap_or_else(|| unreachable!("a 256-byte table holds 64 bytes"));
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if packed.len() >= (n * usize::from(d)).div_ceil(8) {
            match d {
                2 if n >= 16 => {
                    // SAFETY: `aarch64` provides NEON, `out.len() == n`, `packed` covers `n` codes.
                    unsafe { neon::unpack_flat_d2_neon(n, packed, c2s, out) };
                    return;
                }
                3 if n >= 8 => {
                    // SAFETY: `aarch64` provides NEON, `out.len() == n`, `packed` covers `n` codes.
                    unsafe { neon::unpack_flat_d3_neon(n, packed, c2s, out) };
                    return;
                }
                4 if n >= 16 => {
                    // SAFETY: `aarch64` provides NEON, `out.len() == n`, `packed` covers `n` codes.
                    unsafe { neon::unpack_flat_d4_neon(n, packed, c2s, out) };
                    return;
                }
                5 if n >= 8 => {
                    // SAFETY: `aarch64` provides NEON, `out.len() == n`, `packed` covers `n` codes.
                    unsafe { neon::unpack_flat_d5_neon(n, packed, c2s, out) };
                    return;
                }
                6 if n >= 8 => {
                    // SAFETY: `aarch64` provides NEON, `out.len() == n`, `packed` covers `n` codes.
                    unsafe { neon::unpack_flat_d6_neon(n, packed, c2s, out) };
                    return;
                }
                _ => {}
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if packed.len() >= (n * usize::from(d)).div_ceil(8) && x86::features().avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set, `packed` covers `n` codes and
            // `out.len() == n`.
            unsafe { x86_512::unpack_flat_avx512(d, n, packed, c2s, out.as_mut_ptr()) };
            return;
        }
        if packed.len() >= (n * usize::from(d)).div_ceil(8) && x86::features().avx2 {
            match d {
                2 if n >= 16 => {
                    // SAFETY: Runtime CPUID verified `avx2` and `out.len() == n`.
                    unsafe { x86::unpack_flat_d2_avx2(n, packed, c2s, out) };
                    return;
                }
                3 if n >= 16 => {
                    // SAFETY: Runtime CPUID verified `avx2` and `out.len() == n`.
                    unsafe { x86::unpack_flat_d3_avx2(n, packed, c2s, out) };
                    return;
                }
                4 if n >= 64 => {
                    // SAFETY: Runtime CPUID verified `avx2` and `out.len() == n`.
                    unsafe { x86::unpack_flat_d4_avx2(n, packed, c2s, out) };
                    return;
                }
                5 if n >= 16 => {
                    // SAFETY: Runtime CPUID verified `avx2` and `out.len() == n`.
                    unsafe { x86::unpack_flat_d5_avx2(n, packed, c2s, out) };
                    return;
                }
                6 if n >= 16 => {
                    // SAFETY: Runtime CPUID verified `avx2` and `out.len() == n`.
                    unsafe { x86::unpack_flat_d6_avx2(n, packed, c2s, out) };
                    return;
                }
                _ => {}
            }
        }
    }

    unpack_flat_codes_scalar(d, n, packed, c2s, out);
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
    #[cfg(target_arch = "x86_64")]
    {
        if packed.len() >= (n * usize::from(d)).div_ceil(8) && x86::features().avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set, `packed` covers `n` codes and
            // `out.len() == n`.
            unsafe { x86_512::unpack_flat_d7_avx512(n, packed, c2s, out.as_mut_ptr()) };
            return;
        }
    }
    unpack_flat_wide_scalar(d, n, packed, c2s, out);
}

/// Scalar unpack for any depth up to 8, reading codes LSB first through a 16-bit window.
pub(crate) fn unpack_flat_wide_scalar(
    d: u8,
    n: usize,
    packed: &[u8],
    c2s: &[u8; 256],
    out: &mut [u8],
) {
    let du = usize::from(d);
    let mask = (1u16 << d) - 1;
    for (i, o) in out[..n].iter_mut().enumerate() {
        let bit = i * du;
        let byte = bit >> 3;
        let lo = u16::from(packed[byte]);
        let hi = packed.get(byte + 1).map_or(0, |&b| u16::from(b));
        let code = ((lo | (hi << 8)) >> (bit & 7)) & mask;
        *o = c2s[usize::from(code)];
    }
}

#[inline]
pub(crate) fn unpack_flat_codes_scalar(
    depth: u8,
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    unpack_flat_tail_scalar(usize::from(depth), 0, len, packed, c2s, out);
}

#[inline]
pub(super) fn unpack_flat_tail_scalar(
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

/// Top-down SIMD partition for encoder: splits `ranks[..n]` by `rank >= pivot_rank`, writing the
/// `ceil(n/8)`-byte bitmap into `bm_out`, left ranks (`< pivot_rank`) into `left_out`, and right
/// ranks (`>= pivot_rank`) into `right_out`. Returns `k_right`.
#[inline]
pub(crate) fn partition_ranks_by_pivot(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
) -> usize {
    let len = ranks.len();
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if len >= 16
            && bm_out.len() >= len.div_ceil(8)
            && left_out.len() >= len + 8
            && right_out.len() >= len + 8
        {
            // SAFETY: `cfg` guarantees NEON and output slices have >= 8 bytes trailing slack.
            return unsafe {
                neon::partition_ranks_neon(ranks, pivot_rank, bm_out, left_out, right_out)
            };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if len >= 64
            && bm_out.len() >= len.div_ceil(8)
            && left_out.len() >= len + PARTITION_SLACK
            && right_out.len() >= len + PARTITION_SLACK
            && x86::features().avx512
        {
            // SAFETY: Runtime CPUID verified the AVX-512 set, and both outputs hold
            // `PARTITION_SLACK` bytes past `len`.
            return unsafe {
                x86_512::partition_ranks_avx512(ranks, pivot_rank, bm_out, left_out, right_out)
            };
        }
        if len >= 16
            && bm_out.len() >= len.div_ceil(8)
            && left_out.len() >= len + 8
            && right_out.len() >= len + 8
            && x86::features().avx2
        {
            // SAFETY: Runtime CPUID verified `avx2`.
            return unsafe {
                x86::partition_ranks_avx2(ranks, pivot_rank, bm_out, left_out, right_out)
            };
        }
    }
    partition_ranks_scalar(ranks, pivot_rank, bm_out, left_out, right_out)
}

/// [`partition_ranks_by_pivot`] for a node whose children may be leaves: ranks are written only
/// to the sides marked `need_left`/`need_right`, as a leaf never reads its ranks. Where no kernel
/// skips sides, both are written. The bitmap and return value match [`partition_ranks_by_pivot`].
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
    #[cfg(target_arch = "x86_64")]
    {
        let len = ranks.len();
        if len >= 64
            && !(need_left && need_right)
            && bm_out.len() >= len.div_ceil(8)
            && left_out.len() >= len + PARTITION_SLACK
            && right_out.len() >= len + PARTITION_SLACK
            && x86::features().avx512
        {
            // SAFETY: Runtime CPUID verified the AVX-512 set, and both outputs hold
            // `PARTITION_SLACK` bytes past `len`.
            return unsafe {
                match (need_left, need_right) {
                    (true, _) => x86_512::partition_ranks_sides_avx512::<true, false>(
                        ranks, pivot_rank, bm_out, left_out, right_out,
                    ),
                    (false, true) => x86_512::partition_ranks_sides_avx512::<false, true>(
                        ranks, pivot_rank, bm_out, left_out, right_out,
                    ),
                    (false, false) => x86_512::partition_ranks_sides_avx512::<false, false>(
                        ranks, pivot_rank, bm_out, left_out, right_out,
                    ),
                }
            };
        }
    }
    let _ = (need_left, need_right);
    partition_ranks_by_pivot(ranks, pivot_rank, bm_out, left_out, right_out)
}

#[inline]
pub(crate) fn partition_ranks_scalar(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
) -> usize {
    let len = ranks.len();
    let nbytes = len.div_ceil(8);
    bm_out[..nbytes].fill(0);
    let mut lc = 0usize;
    let mut rc = 0usize;
    for (idx, &rank) in ranks.iter().enumerate() {
        if rank >= pivot_rank {
            bm_out[idx >> 3] |= 1u8 << (idx & 7);
            right_out[rc] = rank;
            rc += 1;
        } else {
            left_out[lc] = rank;
            lc += 1;
        }
    }
    rc
}

/// Adds the byte histogram of `bytes` into `counts` with a SIMD kernel, returning `false` (and
/// leaving `counts` untouched) when none applies so the caller counts with scalar code.
#[inline]
pub(crate) fn accumulate_histogram_simd(bytes: &[u8], counts: &mut [u64; 256]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= HIST_SIMD_MIN_BYTES && x86::features().avx512_hist {
            let mut scratch = alloc::vec![0u8; x86_512::HIST_SCRATCH_BYTES];
            // SAFETY: Runtime CPUID verified the AVX-512, `GFNI` and `BITALG` sets.
            unsafe { x86_512::histogram_avx512(bytes, counts, &mut scratch) };
            return true;
        }
    }
    let _ = (bytes, counts);
    false
}

/// Shortest input for which the SIMD histogram beats the scalar one, including its scratch.
#[cfg(target_arch = "x86_64")]
const HIST_SIMD_MIN_BYTES: usize = 16 * 1024;

/// Struct-of-arrays encode table of one static byte-rANS model.
pub(crate) struct RansEncTables {
    pub(crate) x_max: [u32; 256],
    pub(crate) freq: [u32; 256],
    pub(crate) cumfreq: [u32; 256],
    pub(crate) recip: [u64; 256],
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

/// Writes `lut[src[i]]` into `dst[i]` and returns `true` if any written byte equals `0xFF`.
///
/// Encoders map absent symbols to `0xFF`, so the result flags a symbol missing from the tree.
#[inline]
pub(crate) fn map_bytes_lut(src: &[u8], lut: &[u8; 256], dst: &mut [u8]) -> bool {
    debug_assert!(dst.len() >= src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if x86::features().avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set.
            return unsafe { x86_512::map_bytes_lut_avx512(src, lut, dst) };
        }
    }
    let mut hit = 0u8;
    for (d, &s) in dst.iter_mut().zip(src) {
        let v = lut[usize::from(s)];
        hit |= u8::from(v == 0xFF);
        *d = v;
    }
    hit != 0
}

/// Packs `n` codes (`ranks[i] - base_rank`, each in `0..(1 << depth)`) into `ceil(n * depth / 8)` bytes.
pub(crate) fn pack_flat_codes(depth: u8, ranks: &[u8], base_rank: u8, dst: &mut Vec<u8>) {
    debug_assert!((2..=8).contains(&depth));
    debug_assert!(
        ranks
            .iter()
            .all(|&r| u16::from(r.wrapping_sub(base_rank)) < (1u16 << depth)),
        "pack_flat_codes rank out of range for depth={depth}, base_rank={base_rank}"
    );
    let len = ranks.len();
    let depth_usize = usize::from(depth);
    let start_len = dst.len();
    let nbytes = (len * depth_usize).div_ceil(8);
    dst.resize(start_len + nbytes, 0);
    let out = &mut dst[start_len..];
    if depth == 8 {
        // A depth-8 code is the byte itself.
        for (o, &r) in out.iter_mut().zip(ranks) {
            *o = r.wrapping_sub(base_rank);
        }
        return;
    }

    let mut done = 0usize;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if len >= 16 && depth <= 6 {
            // SAFETY: `cfg` guarantees NEON and all SIMD stores stay within `out[..nbytes]`.
            done = unsafe { neon::pack_flat_codes_neon(depth, ranks, base_rank, out) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if depth == 7 && len >= 64 && x86::features().avx512 {
            // SAFETY: Runtime CPUID verified the AVX-512 set and `out` holds every packed byte.
            done = unsafe { x86_512::pack_flat_d7_avx512(ranks, base_rank, out) };
        }
        if len >= 32 && depth <= 6 && x86::features().avx2 {
            // SAFETY: Runtime CPUID verified `avx2`.
            done = unsafe { x86::pack_flat_codes_avx2(depth, ranks, base_rank, out) };
        }
    }
    if done < len {
        pack_flat_codes_tail_scalar(depth, ranks, done, base_rank, out);
    }
}

#[cfg(test)]
#[inline]
pub(crate) fn pack_flat_codes_scalar(depth: u8, ranks: &[u8], base_rank: u8, dst: &mut Vec<u8>) {
    let depth_usize = usize::from(depth);
    let start_len = dst.len();
    let nbytes = (ranks.len() * depth_usize).div_ceil(8);
    dst.resize(start_len + nbytes, 0);
    pack_flat_codes_tail_scalar(depth, ranks, 0, base_rank, &mut dst[start_len..]);
}

#[inline]
fn pack_flat_codes_tail_scalar(
    depth: u8,
    ranks: &[u8],
    start: usize,
    base_rank: u8,
    out: &mut [u8],
) {
    let len = ranks.len();
    let depth_usize = usize::from(depth);
    let bit_pos = start * depth_usize;
    let mut byte_idx = bit_pos >> 3;
    let mut bits = bit_pos & 7;
    let mut acc = if bits > 0 {
        u64::from(out[byte_idx]) & ((1u64 << bits) - 1)
    } else {
        0u64
    };
    let code_mask = (1u64 << depth_usize) - 1;
    for &rank in &ranks[start..len] {
        let code = u64::from(rank.wrapping_sub(base_rank)) & code_mask;
        acc |= code << bits;
        bits += depth_usize;
        while bits >= 8 {
            out[byte_idx] = acc as u8;
            acc >>= 8;
            bits -= 8;
            byte_idx += 1;
        }
    }
    if bits > 0 {
        out[byte_idx] = acc as u8;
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

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;
#[cfg(target_arch = "x86_64")]
mod x86;
#[cfg(target_arch = "x86_64")]
mod x86_512;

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

/// Disables the AVX-512 kernels on this thread, so tests can run the AVX2 kernels too.
#[cfg(all(test, target_arch = "x86_64", feature = "std"))]
pub(crate) fn set_avx512_disabled_for_tests(disabled: bool) {
    x86::DISABLE_AVX512.with(|cell| cell.set(disabled));
}

/// Returns whether the SIMD values kernel masks its raw loads to the buffer, so callers need not
/// keep fields away from its end.
#[inline]
pub(crate) fn pow2_values_kernel_is_bounded() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        x86::features().avx512
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Returns whether [`reconstruct_pow2_values_prefix`] has a SIMD kernel on this CPU.
#[inline]
pub(crate) fn has_pow2_values_kernel() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        x86::features().avx2
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Reconstructs `Pow2-Bin` values for a prefix of `syms` with SIMD, returning `(done, bit_pos)`:
/// the number of values written to `out` and the bit position after them. The caller finishes
/// `syms[done..]` from `bit_pos` with the scalar reader.
///
/// Values are correct for symbols `< MAX_SYMS` with at most `57` raw bits; other symbols give
/// wrong values but stay memory safe.
///
/// # Safety
///
/// `out` must hold at least `syms.len()` values, and no symbol has more than `max_ebits` raw
/// bits. Unless [`pow2_values_kernel_is_bounded`] holds, every symbol that has raw bits must have
/// its raw field, at the offset that `bit_pos` plus the `raw_bits_of` sum of the symbols before it
/// gives, start at a bit offset `<= (raw.len() - 8) * 8`; symbols without raw bits load nothing.
#[inline]
pub(crate) unsafe fn reconstruct_pow2_values_prefix(
    max_ebits: u8,
    syms: &[u8],
    raw: &[u8],
    bit_pos: usize,
    out: &mut [u64],
) -> (usize, usize) {
    #[cfg(target_arch = "x86_64")]
    {
        let feats = x86::features();
        if feats.avx512 && max_ebits <= x86_512::NARROW_MAX_EBITS {
            // SAFETY: AVX-512 support was checked at runtime; the caller upholds the rest.
            let next =
                unsafe { x86_512::reconstruct_pow2_values_avx512_narrow(syms, raw, bit_pos, out) };
            return (syms.len() / 16 * 16, next);
        }
        if feats.avx512 {
            // SAFETY: AVX-512 support was checked at runtime; the caller upholds the rest.
            let next = unsafe { x86_512::reconstruct_pow2_values_avx512(syms, raw, bit_pos, out) };
            return (syms.len() / 8 * 8, next);
        }
        if feats.avx2 {
            // SAFETY: AVX2 support was checked at runtime; the caller upholds the rest.
            let next = unsafe { x86::reconstruct_pow2_values_avx2(syms, raw, bit_pos, out) };
            return (syms.len() / 4 * 4, next);
        }
    }
    let _ = (max_ebits, syms, raw, out);
    (0, bit_pos)
}

/// Rebuilds the `Pow2-Bin` values of all of `syms` into `dst` through `map_out` in one pass,
/// when this CPU has a kernel for raw fields of up to `max_ebits` bits. Returns the bit position
/// after the last field, or `None` without writing anything when there is no such kernel.
///
/// Values are correct when no symbol has more than `max_ebits` raw bits; otherwise they are wrong
/// but memory safe. Raw loads never leave `raw`.
#[inline]
pub(crate) fn decode_pow2_values_into<Out, F: Fn(u64) -> Out>(
    max_ebits: u8,
    syms: &[u8],
    raw: &[u8],
    bit_pos: usize,
    dst: &mut [MaybeUninit<Out>],
    map_out: F,
) -> Option<usize> {
    assert_eq!(syms.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if x86::features().avx512 && max_ebits <= x86_512::BYTE_MAX_EBITS {
            // SAFETY: AVX-512 support was checked at runtime and `dst` matches `syms`.
            return Some(unsafe {
                x86_512::decode_pow2_values_bytes(syms, raw, bit_pos, dst, map_out)
            });
        }
    }
    let _ = (max_ebits, syms, raw, bit_pos, dst, map_out);
    None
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

/// Sums the `Pow2-Bin` raw bit counts of `syms`, as [`crate::pow2_bin::sum_raw_bits`] does.
#[inline]
pub(crate) fn sum_pow2_raw_bits(syms: &[u8]) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if syms.len() >= 64 && x86::features().avx2 {
            // SAFETY: AVX2 support was checked at runtime.
            return unsafe { x86::sum_pow2_raw_bits_avx2(syms) };
        }
    }
    crate::pow2_bin::sum_raw_bits(syms)
}
