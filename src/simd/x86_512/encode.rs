// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! AVX-512 encoder kernels: rank partitioning, byte LUT mapping, histograms, and bit popcounts.

use core::arch::x86_64::__m512i;
use core::arch::x86_64::_mm_cvtsi64_si128;
use core::arch::x86_64::_mm_loadu_si64;
use core::arch::x86_64::_mm_mask_storeu_epi8;
use core::arch::x86_64::_mm512_add_epi8;
use core::arch::x86_64::_mm512_add_epi16;
use core::arch::x86_64::_mm512_add_epi64;
use core::arch::x86_64::_mm512_and_si512;
use core::arch::x86_64::_mm512_cmpeq_epi8_mask;
use core::arch::x86_64::_mm512_cmpge_epu8_mask;
use core::arch::x86_64::_mm512_cmpneq_epi8_mask;
use core::arch::x86_64::_mm512_cvtepu8_epi64;
use core::arch::x86_64::_mm512_gf2p8affine_epi64_epi8;
use core::arch::x86_64::_mm512_loadu_si512;
use core::arch::x86_64::_mm512_mask_blend_epi8;
use core::arch::x86_64::_mm512_mask_compress_epi8;
use core::arch::x86_64::_mm512_mask_storeu_epi8;
use core::arch::x86_64::_mm512_maskz_loadu_epi8;
use core::arch::x86_64::_mm512_movepi8_mask;
use core::arch::x86_64::_mm512_permutex2var_epi8;
use core::arch::x86_64::_mm512_permutexvar_epi8;
use core::arch::x86_64::_mm512_popcnt_epi8;
use core::arch::x86_64::_mm512_popcnt_epi64;
use core::arch::x86_64::_mm512_reduce_add_epi64;
use core::arch::x86_64::_mm512_set1_epi8;
use core::arch::x86_64::_mm512_set1_epi16;
use core::arch::x86_64::_mm512_set1_epi64;
use core::arch::x86_64::_mm512_setzero_si512;
use core::arch::x86_64::_mm512_slli_epi16;
use core::arch::x86_64::_mm512_slli_epi64;
use core::arch::x86_64::_mm512_sllv_epi64;
use core::arch::x86_64::_mm512_srli_epi16;
use core::arch::x86_64::_mm512_storeu_si512;
use core::arch::x86_64::_mm512_ternarylogic_epi32;
use core::mem::MaybeUninit;

use super::low_mask;

/// Counts the one bits among the first `k` bits of `bm`, 512 bits per `VPOPCNTQ` step; the tail
/// load is masked to the bytes that hold bits below `k`.
///
/// # Safety
///
/// `bm` holds at least `k.div_ceil(8)` bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vpopcntdq,bmi2")]
pub(in crate::simd) unsafe fn popcount_bits_avx512(bm: &[u8], k: usize) -> usize {
    let full_bytes = k >> 3;
    let ptr = bm.as_ptr();
    let mut acc = _mm512_setzero_si512();
    let mut i = 0usize;
    while i + 64 <= full_bytes {
        // SAFETY: `i + 64 <= full_bytes <= bm.len()`.
        acc = _mm512_add_epi64(
            acc,
            _mm512_popcnt_epi64(unsafe { _mm512_loadu_si512(ptr.add(i).cast()) }),
        );
        i += 64;
    }
    if i < full_bytes {
        // SAFETY: the masked load reads `bm[i..full_bytes]`.
        let tail = unsafe { _mm512_maskz_loadu_epi8(low_mask(full_bytes - i), ptr.add(i).cast()) };
        acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(tail));
    }
    let mut total = _mm512_reduce_add_epi64(acc) as usize;
    let partial = k & 7;
    if partial != 0 {
        total += (bm[full_bytes] & ((1u8 << partial) - 1)).count_ones() as usize;
    }
    total
}

/// AVX-512 encoder partition: 64 ranks per step, compressing each kept side (`LEFT`/`RIGHT`) with
/// `VPCOMPRESSB` into a register and storing whole vectors. A leaf child never reads its ranks, so
/// its compress and store are skipped when its flag is `false`. Returns `k_right`.
///
/// # Safety
/// The CPU must support the AVX-512 set this module targets, `bm_out` must hold
/// `ranks.len().div_ceil(8)` bytes, and each written output (`left_out` when `LEFT`, `right_out`
/// when `RIGHT`) must hold `ranks.len() + 64` bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2,popcnt")]
pub(in crate::simd) unsafe fn partition_ranks_sides_avx512<const LEFT: bool, const RIGHT: bool>(
    ranks: &[u8],
    pivot_rank: u8,
    bm_out: &mut [u8],
    left_out: &mut [u8],
    right_out: &mut [u8],
) -> usize {
    let len = ranks.len();
    debug_assert!(bm_out.len() >= len.div_ceil(8));
    debug_assert!(!LEFT || left_out.len() >= len + 64);
    debug_assert!(!RIGHT || right_out.len() >= len + 64);
    let vpivot = _mm512_set1_epi8(pivot_rank as i8);
    let src = ranks.as_ptr();
    let l_dst = left_out.as_mut_ptr();
    let r_dst = right_out.as_mut_ptr();
    let bm = bm_out.as_mut_ptr();
    let mut lc = 0usize;
    let mut rc = 0usize;
    let mut idx = 0usize;
    while idx + 64 <= len {
        // SAFETY: `idx + 64 <= len` bounds the load and the 8-byte bitmap store; both outputs
        // have 64 bytes of slack past their counts.
        unsafe {
            let v = _mm512_loadu_si512(src.add(idx).cast());
            let m = _mm512_cmpge_epu8_mask(v, vpivot);
            core::ptr::write_unaligned(bm.add(idx >> 3).cast::<u64>(), m.to_le());
            if RIGHT {
                // `mask_compress(v, ...)` instead of `maskz_compress` avoids the Zen 4/5
                // false-dependency stall; lanes past `popcount` are overwritten by the next store.
                _mm512_storeu_si512(r_dst.add(rc).cast(), _mm512_mask_compress_epi8(v, m, v));
            }
            if LEFT {
                _mm512_storeu_si512(l_dst.add(lc).cast(), _mm512_mask_compress_epi8(v, !m, v));
            }
            let k = m.count_ones() as usize;
            rc += k;
            lc += 64 - k;
        }
        idx += 64;
    }
    if idx < len {
        let rem = len - idx;
        let live = low_mask(rem);
        // SAFETY: the masked load reads only `rem` bytes; the bitmap write covers the
        // `rem.div_ceil(8)` bytes left; both outputs keep 64 bytes of slack.
        unsafe {
            let v = _mm512_maskz_loadu_epi8(live, src.add(idx).cast());
            let m = _mm512_cmpge_epu8_mask(v, vpivot) & live;
            let bytes = m.to_le_bytes();
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), bm.add(idx >> 3), rem.div_ceil(8));
            if RIGHT {
                _mm512_storeu_si512(r_dst.add(rc).cast(), _mm512_mask_compress_epi8(v, m, v));
            }
            if LEFT {
                _mm512_storeu_si512(
                    l_dst.add(lc).cast(),
                    _mm512_mask_compress_epi8(v, !m & live, v),
                );
            }
            let k = m.count_ones() as usize;
            rc += k;
            lc += rem - k;
        }
    }
    debug_assert_eq!(lc + rc, len);
    rc
}

/// Maps 64 bytes per step through `B` 64-byte LUT rows (`B` in `{1, 2, 4}`).
/// When `CHECK_FF` is `true`, out-of-range lanes (`>= B * 64`) are forced to `0xFF` and
/// returns `true` iff any output byte is `0xFF`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi2")]
unsafe fn map_bytes_lut_lanes_avx512<const B: usize, const CHECK_FF: bool>(
    src: &[u8],
    lut: &[u8; 256],
    dst: &mut [u8],
) -> bool {
    debug_assert!(B == 1 || B == 2 || B == 4);
    let len = src.len();
    debug_assert!(dst.len() >= len);
    // SAFETY: `lut` is 256 bytes, read as up to four 64-byte vectors.
    let (t0, t1, t2, t3) = unsafe {
        let p = lut.as_ptr();
        let t0 = _mm512_loadu_si512(p.cast());
        let t1 = if B >= 2 {
            _mm512_loadu_si512(p.add(64).cast())
        } else {
            _mm512_setzero_si512()
        };
        let (t2, t3) = if B == 4 {
            (
                _mm512_loadu_si512(p.add(128).cast()),
                _mm512_loadu_si512(p.add(192).cast()),
            )
        } else {
            (_mm512_setzero_si512(), _mm512_setzero_si512())
        };
        (t0, t1, t2, t3)
    };
    let ff = _mm512_set1_epi8(-1);
    let c64 = _mm512_set1_epi8(64);
    macro_rules! lookup {
        ($v:expr) => {{
            let v = $v;
            if B == 1 {
                let mut r = _mm512_permutexvar_epi8(v, t0);
                if CHECK_FF {
                    r = _mm512_mask_blend_epi8(_mm512_cmpge_epu8_mask(v, c64), r, ff);
                }
                r
            } else if B == 2 {
                let mut r = _mm512_permutex2var_epi8(t0, v, t1);
                if CHECK_FF {
                    r = _mm512_mask_blend_epi8(_mm512_movepi8_mask(v), r, ff);
                }
                r
            } else {
                let lo = _mm512_permutex2var_epi8(t0, v, t1);
                let hi = _mm512_permutex2var_epi8(t2, v, t3);
                _mm512_mask_blend_epi8(_mm512_movepi8_mask(v), lo, hi)
            }
        }};
    }
    let mut hit = 0u64;
    let mut idx = 0usize;
    while idx + 64 <= len {
        // SAFETY: `idx + 64 <= len` for both `src` and `dst`.
        unsafe {
            let v = _mm512_loadu_si512(src.as_ptr().add(idx).cast());
            let r = lookup!(v);
            if CHECK_FF {
                hit |= _mm512_cmpeq_epi8_mask(r, ff);
            }
            _mm512_storeu_si512(dst.as_mut_ptr().add(idx).cast(), r);
        }
        idx += 64;
    }
    if idx < len {
        let live = low_mask(len - idx);
        // SAFETY: the masked load and store touch only the `live` bytes in bounds.
        unsafe {
            let v = _mm512_maskz_loadu_epi8(live, src.as_ptr().add(idx).cast());
            let r = lookup!(v);
            if CHECK_FF {
                hit |= _mm512_cmpeq_epi8_mask(r, ff) & live;
            }
            _mm512_mask_storeu_epi8(dst.as_mut_ptr().add(idx).cast(), live, r);
        }
    }
    CHECK_FF && hit != 0
}

/// Maps 64 bytes per step through a 256-entry table with two `VPERMI2B` lookups and a blend on
/// each byte's top bit. When `CHECK_FF` is `true`, returns `true` iff any output byte is `0xFF`.
///
/// # Safety
/// The CPU must support the AVX-512 set this module targets, and `dst` must hold `src.len()`
/// bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi2")]
pub(in crate::simd) unsafe fn map_bytes_lut_avx512<const CHECK_FF: bool>(
    src: &[u8],
    lut: &[u8; 256],
    dst: &mut [u8],
) -> bool {
    // SAFETY: Caller upholds target features and `dst.len() >= src.len()`.
    unsafe { map_bytes_lut_lanes_avx512::<4, CHECK_FF>(src, lut, dst) }
}

/// Bounded AVX-512 LUT map exploiting `max_sym < 64` (single `VPERMB`) or `max_sym < 128`
/// (single `VPERMI2B`). When `CHECK_FF` is `true`, bytes `> max_sym` are forced to `0xFF` and
/// returns `true` iff any output byte is `0xFF`.
///
/// # Safety
/// The CPU must support `AVX512F+BW+VL+VBMI` and `BMI2`, `dst` must hold `src.len()` bytes, and
/// when `CHECK_FF` is `true`, `lut[usize::from(max_sym) + 1..]` must all be `0xFF`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi2")]
pub(in crate::simd) unsafe fn map_bytes_lut_bounded_avx512<const CHECK_FF: bool>(
    src: &[u8],
    lut: &[u8; 256],
    max_sym: u8,
    dst: &mut [u8],
) -> bool {
    // SAFETY: Caller upholds target features, `dst.len() >= src.len()`, and `lut` bounds.
    unsafe {
        if max_sym < 64 {
            map_bytes_lut_lanes_avx512::<1, CHECK_FF>(src, lut, dst)
        } else if max_sym < 128 {
            map_bytes_lut_lanes_avx512::<2, CHECK_FF>(src, lut, dst)
        } else {
            map_bytes_lut_lanes_avx512::<4, CHECK_FF>(src, lut, dst)
        }
    }
}

/// Maps trusted original bytes and partitions both rank streams in one pass.
/// B is the number of 64-byte lookup rows (1/2/4); leaf sides skip rank writes.
///
/// # Safety
/// The caller checks AVX-512 F/BW/VL/VBMI/VBMI2, BMI2 and POPCNT. Inputs are
/// below B*64; B is 1/2/4. Both distinct outputs hold src.len()+64
/// writable bytes and the bitmap holds ceil(src.len()/8) writable bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2,popcnt")]
pub(in crate::simd) unsafe fn mapped_partition<
    const B: usize,
    const LEFT: bool,
    const RIGHT: bool,
>(
    src: &[u8],
    lut: &[u8; 256],
    pivot: u8,
    bm: &mut [u8],
    left: &mut [u8],
    right: &mut [u8],
) -> usize {
    debug_assert!(B == 1 || B == 2 || B == 4);
    debug_assert!(bm.len() >= src.len().div_ceil(8));
    debug_assert!(left.len() >= src.len() + 64 && right.len() >= src.len() + 64);
    let (t0, t1, t2, t3) = unsafe {
        (
            _mm512_loadu_si512(lut.as_ptr().cast()),
            _mm512_loadu_si512(lut.as_ptr().add(64).cast()),
            _mm512_loadu_si512(lut.as_ptr().add(128).cast()),
            _mm512_loadu_si512(lut.as_ptr().add(192).cast()),
        )
    };
    let vp = _mm512_set1_epi8(pivot as i8);
    let (mut i, mut lc, mut rc) = (0usize, 0usize, 0usize);
    macro_rules! mapped {
        ($v:expr) => {{
            let v = $v;
            if B == 1 {
                _mm512_permutexvar_epi8(v, t0)
            } else if B == 2 {
                _mm512_permutex2var_epi8(t0, v, t1)
            } else {
                _mm512_mask_blend_epi8(
                    _mm512_movepi8_mask(v),
                    _mm512_permutex2var_epi8(t0, v, t1),
                    _mm512_permutex2var_epi8(t2, v, t3),
                )
            }
        }};
    }
    macro_rules! emit {
        ($v:ident, $offset:expr) => {{
            let mask = _mm512_cmpge_epu8_mask($v, vp);
            unsafe {
                bm.as_mut_ptr()
                    .add(i / 8 + $offset / 8)
                    .cast::<u64>()
                    .write_unaligned(mask.to_le());
                if LEFT {
                    _mm512_storeu_si512(
                        left.as_mut_ptr().add(lc).cast(),
                        _mm512_mask_compress_epi8($v, !mask, $v),
                    );
                }
                if RIGHT {
                    _mm512_storeu_si512(
                        right.as_mut_ptr().add(rc).cast(),
                        _mm512_mask_compress_epi8($v, mask, $v),
                    );
                }
            }
            let count = mask.count_ones() as usize;
            lc += 64 - count;
            rc += count;
        }};
    }
    while i + 128 <= src.len() {
        // Both loads stay in this complete batch. Source and outputs are disjoint.
        let v0 = mapped!(unsafe { _mm512_loadu_si512(src.as_ptr().add(i).cast()) });
        let v1 = mapped!(unsafe { _mm512_loadu_si512(src.as_ptr().add(i + 64).cast()) });
        emit!(v0, 0);
        emit!(v1, 64);
        i += 128;
    }
    while i + 64 <= src.len() {
        let v = mapped!(unsafe { _mm512_loadu_si512(src.as_ptr().add(i).cast()) });
        emit!(v, 0);
        i += 64;
    }
    if i < src.len() {
        let rem = src.len() - i;
        let live = low_mask(rem);
        let v = mapped!(unsafe { _mm512_maskz_loadu_epi8(live, src.as_ptr().add(i).cast()) });
        let mask = _mm512_cmpge_epu8_mask(v, vp) & live;
        unsafe {
            _mm_mask_storeu_epi8(
                bm.as_mut_ptr().add(i / 8).cast(),
                (1u16 << rem.div_ceil(8)) - 1,
                _mm_cvtsi64_si128(mask as i64),
            );
            if LEFT {
                _mm512_storeu_si512(
                    left.as_mut_ptr().add(lc).cast(),
                    _mm512_mask_compress_epi8(v, !mask & live, v),
                );
            }
            if RIGHT {
                _mm512_storeu_si512(
                    right.as_mut_ptr().add(rc).cast(),
                    _mm512_mask_compress_epi8(v, mask, v),
                );
            }
        }
        let count = mask.count_ones() as usize;
        rc += count;
        lc += rem - count;
    }
    debug_assert_eq!(lc + rc, src.len());
    rc
}

/// Packs `src[i] == target_sym` into LSB-first bitmap `bm_out[..src.len().div_ceil(8)]`, clearing
/// trailing bits past `src.len()`, and returns the number of matching bytes.
///
/// # Safety
/// The CPU must support `AVX512F+BW`, `BMI2`, and `POPCNT`, and `bm_out.len() >= src.len().div_ceil(8)`.
#[target_feature(enable = "avx512f,avx512bw,bmi2,popcnt")]
pub(in crate::simd) unsafe fn pack_eq_bytes_avx512(
    src: &[u8],
    target_sym: u8,
    bm_out: &mut [u8],
) -> usize {
    let len = src.len();
    debug_assert!(bm_out.len() >= len.div_ceil(8));
    let vt = _mm512_set1_epi8(target_sym as i8);
    let sp = src.as_ptr();
    let bp = bm_out.as_mut_ptr();
    let mut idx = 0usize;
    let mut rc = 0usize;
    while idx + 64 <= len {
        // SAFETY: `idx + 64 <= len` bounds both the 64-byte load and the 8-byte bitmap store.
        unsafe {
            let v = _mm512_loadu_si512(sp.add(idx).cast());
            let m = _mm512_cmpeq_epi8_mask(v, vt);
            core::ptr::write_unaligned(bp.add(idx >> 3).cast::<u64>(), m.to_le());
            rc += m.count_ones() as usize;
        }
        idx += 64;
    }
    if idx < len {
        let rem = len - idx;
        let live = low_mask(rem);
        // SAFETY: Masked load reads only `rem` bytes; copy writes only `rem.div_ceil(8)` bytes.
        unsafe {
            let v = _mm512_maskz_loadu_epi8(live, sp.add(idx).cast());
            let m = _mm512_cmpeq_epi8_mask(v, vt) & live;
            let bytes = m.to_le_bytes();
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), bp.add(idx >> 3), rem.div_ceil(8));
            rc += m.count_ones() as usize;
        }
    }
    rc
}

/// Returns `true` iff every byte in `bytes` equals `expected`, scanning 64 bytes per AVX-512 step.
///
/// # Safety
/// The CPU must support `AVX512F+BW` and `BMI2`.
#[target_feature(enable = "avx512f,avx512bw,bmi2")]
pub(in crate::simd) unsafe fn all_bytes_eq_avx512(bytes: &[u8], expected: u8) -> bool {
    let ve = _mm512_set1_epi8(expected as i8);
    let ptr = bytes.as_ptr();
    let mut idx = 0usize;
    while idx + 64 <= bytes.len() {
        // SAFETY: `idx + 64 <= bytes.len()`.
        let v = unsafe { _mm512_loadu_si512(ptr.add(idx).cast()) };
        if _mm512_cmpneq_epi8_mask(v, ve) != 0 {
            return false;
        }
        idx += 64;
    }
    if idx < bytes.len() {
        let live = low_mask(bytes.len() - idx);
        // SAFETY: Masked load reads only `bytes[idx..]`.
        let v = unsafe { _mm512_maskz_loadu_epi8(live, ptr.add(idx).cast()) };
        if (_mm512_cmpneq_epi8_mask(v, ve) & live) != 0 {
            return false;
        }
    }
    true
}

/// Full adder over 512 one-bit counters: returns `(carry, sum)` of `x + y + z`.
#[inline]
#[target_feature(enable = "avx512f")]
fn full_add(x: __m512i, y: __m512i, z: __m512i) -> (__m512i, __m512i) {
    let sum = _mm512_ternarylogic_epi32::<0x96>(z, y, x);
    let carry = _mm512_ternarylogic_epi32::<0x8E>(sum, y, x);
    (carry, sum)
}

/// Bit-plane transpose order for [`hist_consume_bin`].
static HIST_TP: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = ((i % 8) * 8 + i / 8) as u8;
        i += 1;
    }
    t
};

#[inline]
#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn hist_load_one_hot(one: __m512i, p: *const u8, off: usize) -> __m512i {
    let raw = unsafe { _mm_loadu_si64(p.add(off)) };
    _mm512_sllv_epi64(one, _mm512_cvtepu8_epi64(raw))
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,gfni,avx512bitalg")]
fn hist_fold_plane(bitrev: __m512i, tp: __m512i, v: __m512i) -> __m512i {
    _mm512_popcnt_epi8(_mm512_gf2p8affine_epi64_epi8::<0>(
        bitrev,
        _mm512_permutexvar_epi8(tp, v),
    ))
}

/// Counts `n` six-bit morsels in `data` into 64 `u16` counters at `hist16`.
///
/// `data` must have `0..n` initialized and hold `n` rounded up to 64 bytes; this pads the tail
/// with `0xFF`, which shifts to zero and so counts nothing.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,gfni,avx512bitalg")]
unsafe fn hist_consume_bin(data: &mut [MaybeUninit<u8>], n: usize, hist16: &mut [u16]) {
    let tail = n & 63;
    let mut blocks = n.div_ceil(64);
    if tail != 0 {
        data[n..(n - tail) + 64].fill(MaybeUninit::new(0xFF));
    }
    let one = _mm512_set1_epi64(1);
    let tp = unsafe { _mm512_loadu_si512(HIST_TP.as_ptr().cast()) };
    let bitrev = _mm512_set1_epi64(0x8040_2010_0804_0201_u64 as i64);
    let mut h0 = _mm512_setzero_si512();
    let mut h1 = _mm512_setzero_si512();
    let mut w0 = _mm512_setzero_si512();
    let mut w1 = _mm512_setzero_si512();
    let mut w2 = _mm512_setzero_si512();
    let mut p = data.as_ptr().cast::<u8>();
    // SAFETY: `blocks * 64` bytes of `data` are initialized (`0..n` by caller, `n..blocks*64` above).
    unsafe {
        while blocks > 0 {
            let m = blocks.min(31);
            blocks -= m;
            let mut w = _mm512_setzero_si512();
            for _ in 0..m {
                let x0 = hist_load_one_hot(one, p, 0);
                let x1 = hist_load_one_hot(one, p, 8);
                let x2 = hist_load_one_hot(one, p, 16);
                let x3 = hist_load_one_hot(one, p, 24);
                let x4 = hist_load_one_hot(one, p, 32);
                let x5 = hist_load_one_hot(one, p, 40);
                let x6 = hist_load_one_hot(one, p, 48);
                let x7 = hist_load_one_hot(one, p, 56);
                p = p.add(64);
                let (x1, x2) = full_add(x0, x1, x2);
                let (x4, x5) = full_add(x3, x4, x5);
                let (x7, nw0) = full_add(x6, x7, w0);
                let (x5, nw0) = full_add(x2, x5, nw0);
                w0 = nw0;
                let (x4, x7) = full_add(x1, x4, x7);
                let (x5, nw1) = full_add(x7, x5, w1);
                w1 = nw1;
                let (w3, nw2) = full_add(x5, x4, w2);
                w2 = nw2;
                let w3 = _mm512_permutexvar_epi8(tp, w3);
                let w3 = _mm512_gf2p8affine_epi64_epi8::<0>(bitrev, w3);
                w = _mm512_add_epi8(w, _mm512_popcnt_epi8(w3));
            }
            h0 = _mm512_add_epi16(h0, _mm512_and_si512(w, _mm512_set1_epi16(0xFF)));
            h1 = _mm512_add_epi16(h1, _mm512_srli_epi16::<8>(w));
        }
        let w0 = hist_fold_plane(bitrev, tp, w0);
        let w1 = hist_fold_plane(bitrev, tp, w1);
        let w2 = hist_fold_plane(bitrev, tp, w2);
        let w = _mm512_add_epi8(
            _mm512_add_epi8(w0, _mm512_add_epi8(w1, w1)),
            _mm512_slli_epi64::<2>(w2),
        );
        let h0 = _mm512_add_epi16(
            _mm512_slli_epi16::<3>(h0),
            _mm512_and_si512(w, _mm512_set1_epi16(0xFF)),
        );
        let h1 = _mm512_add_epi16(_mm512_slli_epi16::<3>(h1), _mm512_srli_epi16::<8>(w));
        let hp = hist16.as_mut_ptr();
        _mm512_storeu_si512(
            hp.cast(),
            _mm512_add_epi16(h0, _mm512_loadu_si512(hp.cast())),
        );
        _mm512_storeu_si512(
            hp.add(32).cast(),
            _mm512_add_epi16(h1, _mm512_loadu_si512(hp.add(32).cast())),
        );
    }
}

/// Bytes per top-two-bit bin buffer in [`histogram_avx512`].
const HIST_BIN_BYTES: usize = 16 * 1024;

/// Scratch bytes [`histogram_avx512`] needs: four bin buffers.
const HIST_SCRATCH_BYTES: usize = 4 * HIST_BIN_BYTES;

/// Positional (bit-plane) byte histogram, adding into `counts`.
///
/// Port of Harold Aptroot's AVX-512 histogram (MIT License, Copyright (c) 2026 Harold Aptroot,
/// <https://gitlab.com/-/snippets/3745720>), as used by `pivco-huffman`'s
/// `histogram_chunk_avx512`. Bytes are split by their top two bits into four buffers with
/// `VPCOMPRESSB`, the low six bits become one-hot 64-bit lanes, and full-adder trees of
/// `VPTERNLOGD` count them 512 at a time.
///
/// # Safety
/// The CPU must support the AVX-512 set this module targets plus `GFNI` and `AVX512_BITALG`.
/// `scratch` must hold `HIST_SCRATCH_BYTES` bytes. Each initial count plus `bytes.len()`
/// must fit in `u64`; the caller handles saturating accumulation otherwise.
#[target_feature(
    enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,gfni,avx512bitalg,popcnt"
)]
unsafe fn histogram_avx512(bytes: &[u8], counts: &mut [u64; 256], scratch: &mut [MaybeUninit<u8>]) {
    let (blocks, tail) = bytes.as_chunks::<64>();
    // SAFETY: Each iterator item is a complete, readable 64-byte block.
    unsafe { histogram_blocks_avx512(blocks.iter(), counts, scratch) };
    for &b in tail {
        counts[usize::from(b)] += 1;
    }
}

#[inline]
#[target_feature(
    enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,avx512bitalg,gfni,popcnt"
)]
unsafe fn histogram_blocks_avx512<'a>(
    mut blocks: impl Iterator<Item = &'a [u8; 64]>,
    counts: &mut [u64; 256],
    scratch: &mut [MaybeUninit<u8>],
) {
    debug_assert!(scratch.len() >= 4 * HIST_BIN_BYTES);
    let (bins, _) = scratch.split_at_mut(4 * HIST_BIN_BYTES);
    let (b0, rest) = bins.split_at_mut(HIST_BIN_BYTES);
    let (b1, rest) = rest.split_at_mut(HIST_BIN_BYTES);
    let (b2, b3) = rest.split_at_mut(HIST_BIN_BYTES);
    let bufs = [b0, b1, b2, b3];
    let morsel = _mm512_set1_epi64(0x2010_0102_0408_0000);
    loop {
        let mut hist16 = [0u16; 256];
        let mut cnt = [0usize; 4];
        let mut consumed = false;
        // At most 65,472 bytes per round, so the 16-bit counters cannot overflow.
        for block in blocks.by_ref().take(1023) {
            consumed = true;
            // SAFETY: `block` holds 64 initialized bytes. Before each store the cursor
            // is below HIST_BIN_BYTES - 64, so the complete 64-byte store is in bounds.
            // Every store initializes all 64 bytes, including masked-off padding; after
            // advancing by popcount, the entire prefix through the new cursor is initialized.
            // Draining consumes only this prefix, initializes its rounded tail, and resets
            // the cursor. No load depends on the initial contents of scratch.
            unsafe {
                let data = _mm512_loadu_si512(block.as_ptr().cast());
                let bit7 = _mm512_movepi8_mask(data);
                let bit6 = _mm512_movepi8_mask(_mm512_add_epi8(data, data));
                let masks = [!(bit6 | bit7), bit6 & !bit7, bit7 & !bit6, bit7 & bit6];
                let d = _mm512_gf2p8affine_epi64_epi8::<0>(data, morsel);
                // Keep each bin's cursor in a register instead of indexing four scratch
                // descriptors and spilling the masks on every 64-byte block.
                macro_rules! bin {
                    ($b:literal) => {{
                        _mm512_storeu_si512(
                            bufs[$b].as_mut_ptr().add(cnt[$b]).cast(),
                            _mm512_mask_compress_epi8(d, masks[$b], d),
                        );
                        cnt[$b] += masks[$b].count_ones() as usize;
                        if cnt[$b] >= HIST_BIN_BYTES - 64 {
                            hist_consume_bin(bufs[$b], cnt[$b], &mut hist16[64 * $b..]);
                            cnt[$b] = 0;
                        }
                    }};
                }
                bin!(0);
                bin!(1);
                bin!(2);
                bin!(3);
            }
        }
        if !consumed {
            break;
        }
        for b in 0..4 {
            if cnt[b] != 0 {
                // SAFETY: Stores above initialized the entire live prefix. The buffer
                // holds its rounded tail, and the round contains fewer than 65,536 bytes.
                unsafe { hist_consume_bin(bufs[b], cnt[b], &mut hist16[64 * b..]) };
            }
        }
        // `hist16` holds each group of 64 counters as interleaved even and odd halves.
        for g in (0..256).step_by(64) {
            for j in 0..16 {
                let lo = hist16[g + 2 * j];
                let hi = hist16[g + 2 * j + 1];
                let lo2 = hist16[g + 32 + 2 * j];
                let hi2 = hist16[g + 32 + 2 * j + 1];
                counts[g + j] += u64::from(lo);
                counts[g + 16 + j] += u64::from(hi);
                counts[g + 32 + j] += u64::from(lo2);
                counts[g + 48 + j] += u64::from(hi2);
            }
        }
    }
}

/// Runs `f` with a `HIST_SCRATCH_BYTES` uninitialized buffer off the caller's stack.
/// On `std` builds, reuses a per-thread heap allocation to avoid per-call allocator overhead
/// without risking stack overflow on small thread stacks.
#[inline]
fn with_hist_scratch(f: impl FnOnce(&mut [MaybeUninit<u8>])) {
    #[cfg(feature = "std")]
    let mut f = Some(f);
    #[cfg(feature = "std")]
    {
        use alloc::boxed::Box;
        use core::cell::RefCell;
        std::thread_local! {
            static SCRATCH: RefCell<Box<[MaybeUninit<u8>]>> = RefCell::new(
                alloc::vec::Vec::with_capacity(HIST_SCRATCH_BYTES).into_boxed_slice(),
            );
        }
        let ran = SCRATCH
            .try_with(|cell| {
                if let Ok(mut buf) = cell.try_borrow_mut() {
                    if buf.len() < HIST_SCRATCH_BYTES {
                        let mut v = alloc::vec::Vec::with_capacity(HIST_SCRATCH_BYTES);
                        // SAFETY: `MaybeUninit<u8>` requires no initialization.
                        unsafe { v.set_len(HIST_SCRATCH_BYTES) };
                        *buf = v.into_boxed_slice();
                    }
                    if let Some(f) = f.take() {
                        f(&mut buf[..HIST_SCRATCH_BYTES]);
                    }
                    true
                } else {
                    false
                }
            })
            .unwrap_or(false);
        if ran {
            return;
        }
    }
    let mut scratch = alloc::vec::Vec::with_capacity(HIST_SCRATCH_BYTES);
    #[cfg(feature = "std")]
    if let Some(f) = f {
        f(&mut scratch.spare_capacity_mut()[..HIST_SCRATCH_BYTES]);
    }
    #[cfg(not(feature = "std"))]
    f(&mut scratch.spare_capacity_mut()[..HIST_SCRATCH_BYTES]);
}

/// Counts using a reusable heap scratch buffer, separate from scalar and AVX2 callers.
///
/// # Safety
/// The CPU feature and count-overflow requirements are those of [`histogram_avx512`].
#[inline(never)]
#[target_feature(
    enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,gfni,avx512bitalg,popcnt"
)]
unsafe fn histogram_stack_avx512(bytes: &[u8], counts: &mut [u64; 256]) {
    with_hist_scratch(|scratch| {
        // SAFETY: `with_hist_scratch` supplies `HIST_SCRATCH_BYTES` bytes; the bin writer
        // initializes every live prefix, and `hist_consume_bin` initializes rounded tails.
        unsafe { histogram_avx512(bytes, counts, scratch) };
    });
}

/// Counts verified constant suffixes before invoking the positional histogram.
///
/// # Safety
/// The declared CPU features must be available, and every count must have room
/// for `bytes.len()` additions without overflow.
#[inline(never)]
#[target_feature(
    enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,gfni,avx512bitalg,popcnt"
)]
pub(in crate::simd) unsafe fn histogram_tail_avx512(bytes: &[u8], counts: &mut [u64; 256]) {
    let Some(&last) = bytes.last() else {
        return;
    };
    let repeated = _mm512_set1_epi8(last as i8);
    let mut end = bytes.len();
    while end >= 64 {
        // SAFETY: `end - 64..end` is a complete initialized source vector.
        let block = unsafe { _mm512_loadu_si512(bytes.as_ptr().add(end - 64).cast()) };
        if _mm512_cmpeq_epi8_mask(block, repeated) != u64::MAX {
            break;
        }
        end -= 64;
    }
    if end == bytes.len() {
        // SAFETY: The original histogram has the same bounds and CPU requirements.
        unsafe { histogram_stack_avx512(bytes, counts) };
        return;
    }
    // The caller guarantees that no bin can overflow after adding bytes.len().
    counts[usize::from(last)] += (bytes.len() - end) as u64;
    let bytes = &bytes[..end];
    if bytes.len() < 1024 {
        for &b in bytes {
            counts[usize::from(b)] += 1;
        }
        return;
    }
    // SAFETY: The original histogram accepts every remaining prefix.
    unsafe { histogram_stack_avx512(bytes, counts) };
}

/// Finds the first symbol outside an alphabet with distinct low nibbles.
///
/// # Safety
/// CPU supports AVX-512 VBMI, and `table` exactly represents `seen_bits`.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
pub(in crate::simd) unsafe fn find_first_unseen_nibbles(
    bytes: &[u8],
    seen_bits: &[u8; 32],
    table: &[u8; 16],
) -> Option<usize> {
    use core::arch::x86_64::{_mm_loadu_si128, _mm512_broadcast_i32x4};
    // SAFETY: The lookup is initialized, and every full vector load stays in
    // bytes. A repeated 16-byte table makes VPERMB ignore the high nibble;
    // comparing the complete source byte rejects every non-member.
    unsafe {
        let lut = _mm512_broadcast_i32x4(_mm_loadu_si128(table.as_ptr().cast()));
        let mut idx = 0;
        while idx + 256 <= bytes.len() {
            macro_rules! known {
                ($off:literal) => {{
                    let v = _mm512_loadu_si512(bytes.as_ptr().add(idx + $off).cast());
                    _mm512_cmpeq_epi8_mask(_mm512_permutexvar_epi8(v, lut), v)
                }};
            }
            if known!(0) & known!(64) & known!(128) & known!(192) != u64::MAX {
                return bytes[idx..idx + 256]
                    .iter()
                    .position(|&b| seen_bits[usize::from(b >> 3)] & (1u8 << (b & 7)) == 0)
                    .map(|off| idx + off);
            }
            idx += 256;
        }
        while idx + 64 <= bytes.len() {
            let v = _mm512_loadu_si512(bytes.as_ptr().add(idx).cast());
            let missing = !_mm512_cmpeq_epi8_mask(_mm512_permutexvar_epi8(v, lut), v);
            if missing != 0 {
                return Some(idx + missing.trailing_zeros() as usize);
            }
            idx += 64;
        }
        bytes[idx..]
            .iter()
            .position(|&b| seen_bits[usize::from(b >> 3)] & (1u8 << (b & 7)) == 0)
            .map(|off| idx + off)
    }
}
