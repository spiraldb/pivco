// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Portable scalar wavelet-tree decode merge, flat-subtree pack/unpack, rank-partition, bit-pack,
//! popcount, and byte-LUT kernels adapted from Marcin Żukowski's Apache-2.0 `pivco-huffman`
//! (`src/prims/`):
//! - Bounded scalar bottom-up 2-way wavelet-tree merges (`merge_vec_vec`, `merge_cst_vec`,
//!   `merge_vec_cst`, `merge_cst_cst`, and in-place variants) that clamp child reads to slice
//!   lengths and return the exact consumed bit count.
//! - Flat-subtree LSB-first bit-packing (`pack_flat_codes`) and code-to-symbol unpacking
//!   (`unpack_flat_codes`) for depths `2..=8`.
//! - Top-down encoder rank partitioning (`partition_ranks_by_pivot`,
//!   `partition_ranks_for_children`), SWAR 64-byte `0/1` bit-packing (`pack_64_bytes01`),
//!   bitmap popcount (`popcount_bits`), and 256-entry byte LUT mapping (`map_bytes_lut`).

use alloc::vec::Vec;

/// Trailing readable slack bytes reserved behind child merge buffers for vector over-reads.
pub(crate) const MERGE_OVERREAD: usize = 64;

/// Bytes past `len` reserved in [`partition_ranks_by_pivot`]'s left and right outputs for vector
/// stores.
pub(crate) const PARTITION_SLACK: usize = 64;

#[repr(align(16))]
struct AlignedU8Table8([[u8; 8]; 256]);

/// Expands 1 byte (`8` bits) into `8` mask bytes (`0xFF` if bit is `1`, `0x00` if `0`).
static MERGE_BITS_TAB: AlignedU8Table8 = build_merge_bits_tab();

/// Precomputed byte popcount table (`0..=8`).
static POPCNT8: [u8; 256] = build_popcnt8();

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

/// Raw-pointer inner loop for bounded 2-way merge (`left` or `right` may alias `out`).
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
    // SAFETY: Caller upholds slice/pointer bounds; reads are clamped to `l_len` and `r_len`.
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
    merge_vec_vec_scalar(bm, k, left, right, out)
}

/// Portable scalar implementation of [`merge_vec_vec`].
#[inline]
fn merge_vec_vec_scalar(bm: &[u8], k: usize, left: &[u8], right: &[u8], out: &mut [u8]) -> usize {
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

/// Raw-pointer inner loop for bounded constant-plus-vector merge:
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
    // SAFETY: Caller upholds slice/pointer bounds; reads from `v_base` are clamped to `v_len`.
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
    merge_cst_vec_scalar(bm, k, cst0, vec_right, out)
}

/// Portable scalar implementation of [`merge_cst_vec`].
#[inline]
fn merge_cst_vec_scalar(bm: &[u8], k: usize, cst0: u8, vec_right: &[u8], out: &mut [u8]) -> usize {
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
    merge_vec_cst_scalar(bm, k, vec_left, cst1, out)
}

/// Portable scalar implementation of [`merge_vec_cst`].
#[inline]
fn merge_vec_cst_scalar(bm: &[u8], k: usize, vec_left: &[u8], cst1: u8, out: &mut [u8]) -> usize {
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

/// Top-down rank partition for encoder: splits `ranks` by `rank >= pivot_rank`, writing the
/// `ceil(ranks.len() / 8)`-byte bitmap into `bm_out`, left ranks (`< pivot_rank`) into `left_out`,
/// and right ranks (`>= pivot_rank`) into `right_out`. Returns `k_right`.
#[inline]
fn partition_ranks_by_pivot(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
) -> usize {
    partition_ranks_scalar(ranks, pivot_rank, bm_out, left_out, right_out)
}

/// Top-down rank partition for a node whose children may be leaves: ranks are written only to the
/// sides marked `keep_left`/`keep_right`, as a leaf never reads its ranks. Returns `k_right`, the
/// count of `1`-bits written to `bm_out`.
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
    if keep_left && keep_right {
        return partition_ranks_by_pivot(ranks, pivot_rank, bm_out, left_out, right_out);
    }
    match (keep_left, keep_right) {
        (true, true) => partition_ranks_sides_scalar::<true, true>(
            ranks, pivot_rank, bm_out, left_out, right_out,
        ),
        (true, false) => partition_ranks_sides_scalar::<true, false>(
            ranks, pivot_rank, bm_out, left_out, right_out,
        ),
        (false, true) => partition_ranks_sides_scalar::<false, true>(
            ranks, pivot_rank, bm_out, left_out, right_out,
        ),
        (false, false) => partition_ranks_sides_scalar::<false, false>(
            ranks, pivot_rank, bm_out, left_out, right_out,
        ),
    }
}

/// Portable scalar implementation of [`partition_ranks_by_pivot`].
#[inline]
fn partition_ranks_scalar(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
) -> usize {
    partition_ranks_sides_scalar::<true, true>(ranks, pivot_rank, bm_out, left_out, right_out)
}

#[inline]
fn partition_ranks_sides_scalar<const KEEP_LEFT: bool, const KEEP_RIGHT: bool>(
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
            if KEEP_RIGHT {
                right_out[rc] = rank;
            }
            rc += 1;
        } else if KEEP_LEFT {
            left_out[lc] = rank;
            lc += 1;
        }
    }
    rc
}

/// Adds the byte histogram of `_bytes` into `_counts` with a SIMD kernel, returning `false` (and
/// leaving `_counts` untouched) when no SIMD kernel applies so the caller counts with scalar code.
#[inline]
pub(crate) fn accumulate_histogram_simd(_bytes: &[u8], _counts: &mut [u64; 256]) -> bool {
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
    let mut hit = 0u8;
    for (d, &s) in out.iter_mut().zip(input) {
        let v = lut[usize::from(s)];
        hit |= u8::from(v == 0xFF);
        *d = v;
    }
    hit != 0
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
    if d == 8 {
        let start_len = dst.len();
        dst.resize(start_len + ranks.len(), 0);
        for (o, &r) in dst[start_len..].iter_mut().zip(ranks) {
            *o = r.wrapping_sub(base_rank);
        }
        return;
    }
    pack_flat_codes_scalar(d, ranks, base_rank, dst);
}

/// Portable scalar implementation of [`pack_flat_codes`].
#[inline]
fn pack_flat_codes_scalar(d: u8, ranks: &[u8], base_rank: u8, dst: &mut Vec<u8>) {
    assert!((2..=8).contains(&d), "invalid flat subtree depth {d}");
    let depth_usize = usize::from(d);
    let start_len = dst.len();
    let nbytes = (ranks.len() * depth_usize).div_ceil(8);
    dst.resize(start_len + nbytes, 0);
    pack_flat_codes_tail_scalar(d, ranks, 0, base_rank, &mut dst[start_len..]);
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

/// Packs 64 `0/1` bytes (each byte must be strictly `0` or `1`) into one `u64` bitmask using SWAR
/// multiplication.
#[inline]
pub(crate) fn pack_64_bytes01(bytes01: &[u8]) -> u64 {
    pack_64_bytes01_scalar(bytes01)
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

    pub(crate) fn partition_ranks_scalar(
        ranks: &[u8],
        pivot_rank: u8,
        bm_out: &mut [u8],
        left_out: &mut [u8],
        right_out: &mut [u8],
    ) -> usize {
        super::partition_ranks_scalar(ranks, pivot_rank, bm_out, left_out, right_out)
    }

    pub(crate) fn pack_flat_codes_scalar(d: u8, ranks: &[u8], base_rank: u8, dst: &mut Vec<u8>) {
        super::pack_flat_codes_scalar(d, ranks, base_rank, dst);
    }

    pub(crate) fn pack_64_bytes01_scalar(bytes01: &[u8]) -> u64 {
        super::pack_64_bytes01_scalar(bytes01)
    }
}
