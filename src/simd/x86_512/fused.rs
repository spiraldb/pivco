// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Fused AVX-512 root merges.

use core::arch::x86_64::{
    __m512i, _mm_loadu_si128, _mm512_add_epi8, _mm512_broadcast_i32x4, _mm512_loadu_si512,
    _mm512_mask_expandloadu_epi8, _mm512_maskz_expand_epi8, _mm512_maskz_expandloadu_epi8,
    _mm512_multishift_epi64_epi8, _mm512_permutexvar_epi8, _mm512_set1_epi8, _mm512_storeu_si512,
    _pdep_u64,
};

use super::flat::FLAT_TABLES;

#[cfg(all(test, feature = "std"))]
std::thread_local! {
    pub(crate) static USED_FUSION: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

/// The left stream starts at the next nibble after the previous group, which
/// may be the high nibble of a byte. The same byte permutation works for both.
struct Flat4 {
    lut: __m512i,
    spread: __m512i,
    shifts: [__m512i; 2],
}

impl Flat4 {
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    fn new(symbols: &[u8; 256]) -> Self {
        let (spread, shifts) = &FLAT_TABLES[4];
        // SAFETY: Each table has 64 bytes and the alphabet has at least 16.
        unsafe {
            let shifts = _mm512_loadu_si512(shifts.as_ptr().cast());
            Self {
                lut: _mm512_broadcast_i32x4(_mm_loadu_si128(symbols.as_ptr().cast())),
                spread: _mm512_loadu_si512(spread.as_ptr().cast()),
                shifts: [shifts, _mm512_add_epi8(shifts, _mm512_set1_epi8(4))],
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    unsafe fn load(&self, packed: *const u8, pos: usize) -> __m512i {
        // SAFETY: Caller leaves 64 readable bytes after the packed stream.
        let raw = unsafe { _mm512_loadu_si512(packed.add(pos / 2).cast()) };
        let words = _mm512_permutexvar_epi8(self.spread, raw);
        let codes = _mm512_multishift_epi64_epi8(self.shifts[pos & 1], words);
        _mm512_permutexvar_epi8(codes, self.lut)
    }
}

/// The packed slice includes the rest of the block body for vector load slack.
/// Return the number of right slots. A mismatch leaves the output untouched.
pub(crate) fn merge_flat4(
    bitmap: &[u8],
    packed: &[u8],
    symbols: &[u8; 256],
    right: &[u8],
    out: &mut [u8],
) -> usize {
    assert!(crate::simd::x86::features().avx512);
    assert!(out.len().is_multiple_of(64) && bitmap.len() == out.len() / 8);
    assert!(right.len() <= out.len());
    assert!(packed.len() >= (out.len() - right.len()).div_ceil(2) + 64);
    let count = crate::simd::popcount_bits(bitmap, out.len());
    if count != right.len() {
        return count;
    }
    // SAFETY: The feature check covers all intrinsics. The bitmap consumes
    // exactly right.len() bytes and the remaining positions are packed codes.
    unsafe { merge_flat4_avx512(bitmap, packed, symbols, right, out) }
    count
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,popcnt")]
unsafe fn merge_flat4_avx512(
    bitmap: &[u8],
    packed: &[u8],
    symbols: &[u8; 256],
    right: &[u8],
    out: &mut [u8],
) {
    #[cfg(all(test, feature = "std"))]
    USED_FUSION.set(true);
    let left = Flat4::new(symbols);
    let mut consumed = 0;
    for (i, word) in bitmap.as_chunks::<8>().0.iter().enumerate() {
        let mask = u64::from_le_bytes(*word);
        let pos = i * 64;
        // SAFETY: Every set bit consumes one right byte and every clear
        // bit one left code. A word corresponds to 64 writable output bytes.
        unsafe {
            let values = left.load(packed.as_ptr(), pos - consumed);
            let a = _mm512_maskz_expand_epi8(!mask, values);
            let result = _mm512_mask_expandloadu_epi8(a, mask, right.as_ptr().add(consumed).cast());
            _mm512_storeu_si512(out.as_mut_ptr().add(pos).cast(), result);
        }
        consumed += mask.count_ones() as usize;
    }
}

/// Inner left child of a fused two-level merge. A leaf needs only its symbol and count.
#[derive(Clone, Copy)]
pub(crate) enum Middle<'a> {
    Symbols(&'a [u8]),
    Constant(u8, usize),
}

/// Merge C + (D + E) without writing the inner result. The child slice
/// includes the rest of the body to allow a word crossing a byte boundary.
pub(crate) fn merge_stacked(
    root: &[u8],
    child: &[u8],
    left: &[u8],
    middle: Middle<'_>,
    last: &[u8],
    out: &mut [u8],
) -> Result<(), (usize, usize)> {
    assert!(crate::simd::x86::features().avx512);
    assert!(out.len().is_multiple_of(64) && root.len() == out.len() / 8);
    let n = match middle {
        Middle::Symbols(bytes) => bytes.len(),
        Middle::Constant(_, len) => len,
    } + last.len();
    assert_eq!(out.len(), left.len() + n);
    assert!(child.len() >= n.div_ceil(8) + 16);
    for (bitmap, len, expected) in [(root, out.len(), n), (child, n, last.len())] {
        let actual = crate::simd::popcount_bits(bitmap, len);
        if actual != expected {
            return Err((actual, expected));
        }
    }
    // SAFETY: Feature check covers all intrinsics. Both counts match, all
    // output groups are complete, and the last child window is readable.
    unsafe {
        match middle {
            Middle::Symbols(bytes) => {
                merge_stacked_avx512::<false>(root, child, left, bytes, last, out, 0);
            }
            Middle::Constant(symbol, _) => {
                merge_stacked_avx512::<true>(root, child, left, &[], last, out, symbol);
            }
        }
    }
    Ok(())
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,bmi2,popcnt")]
unsafe fn merge_stacked_avx512<const CONSTANT: bool>(
    root: &[u8],
    child: &[u8],
    left: &[u8],
    middle: &[u8],
    last: &[u8],
    out: &mut [u8],
    symbol: u8,
) {
    #[cfg(all(test, feature = "std"))]
    USED_FUSION.set(true);
    let mut used = 0;
    let mut last_used = 0;
    for (i, word) in root.as_chunks::<8>().0.iter().enumerate() {
        let mask = u64::from_le_bytes(*word);
        // SAFETY: Each set root bit consumes one child bit. PDEP maps
        // exactly those bits to output lanes. Popcounts bound every cursor
        // by the corresponding slice length, including zero-mask loads.
        unsafe {
            let bits = child.as_ptr().add(used / 8).cast::<u128>().read_unaligned();
            let slots = _pdep_u64((bits >> (used % 8)) as u64, mask);
            let left_ptr = left.as_ptr().add(i * 64 - used).cast();
            // Leave the middle lanes prefilled when the subtree is a single
            // symbol. The last expand replaces exactly the selected lanes.
            let both = if CONSTANT {
                _mm512_mask_expandloadu_epi8(_mm512_set1_epi8(symbol as i8), !mask, left_ptr)
            } else {
                let first = _mm512_maskz_expandloadu_epi8(!mask, left_ptr);
                _mm512_mask_expandloadu_epi8(
                    first,
                    mask ^ slots,
                    middle.as_ptr().add(used - last_used).cast(),
                )
            };
            let merged =
                _mm512_mask_expandloadu_epi8(both, slots, last.as_ptr().add(last_used).cast());
            _mm512_storeu_si512(out.as_mut_ptr().add(i * 64).cast(), merged);
            last_used += slots.count_ones() as usize;
        }
        used += mask.count_ones() as usize;
    }
}
