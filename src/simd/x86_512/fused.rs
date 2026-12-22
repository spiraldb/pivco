// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Fused AVX-512 root merges.

use core::arch::x86_64::{
    __m512i, _mm_loadu_si128, _mm256_zeroupper, _mm512_add_epi8, _mm512_broadcast_i32x4,
    _mm512_loadu_si512, _mm512_mask_expandloadu_epi8, _mm512_maskz_expand_epi8,
    _mm512_multishift_epi64_epi8, _mm512_permutexvar_epi8, _mm512_set1_epi8, _mm512_storeu_si512,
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
    assert!(crate::simd::x86::features().avx512());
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

/// Merge C + (D + E) without writing the inner result. `streams` holds C,
/// D and E back to back and `child` starts at the inner bitmap.
///
/// Neither bitmap is counted first. A cursor moves at most one vector per
/// root word, so the slack required of `streams` and `child` keeps every
/// read in bounds for any bitmap. The counts are known after the merge.
/// A mismatch returns the actual and expected count and leaves garbage in `out`.
pub(crate) fn merge_stacked(
    root: &[u8],
    child: &[u8],
    streams: &[u8],
    right_len: usize,
    last_len: usize,
    out: &mut [u8],
) -> Result<(), (usize, usize)> {
    assert!(crate::simd::x86::features().avx512());
    assert!(out.len().is_multiple_of(64) && root.len() == out.len() / 8);
    assert!(last_len <= right_len && right_len <= out.len());
    assert!(streams.len() >= 2 * out.len() + 64);
    assert!(child.len() >= out.len() / 8 + 16);
    // SAFETY: The feature check covers every instruction. The asserts give
    // the stream and child slack that the kernel requires.
    let (right, last) =
        unsafe { merge_stacked_avx512(root, child, streams, right_len, last_len, out) };
    for (actual, expected) in [(right, right_len), (last, last_len)] {
        if actual != expected {
            return Err((actual, expected));
        }
    }
    Ok(())
}

/// One output vector per root word. The three masks come from two `KMOVQ`
/// and two mask operations, which stay off the port that `VPEXPANDB` needs.
/// LLVM moves the mask operations to general registers, costs a third
/// `KMOVQ`, and places the loop head freely. The loop is sensitive to that
/// placement, so the whole loop is assembly on a 64-byte boundary.
///
/// Returns the set bits of `root` and how many of them `child` gave to the
/// last stream.
///
/// # Safety
///
/// The CPU supports the declared features. `root` holds whole words and `out`
/// has 64 writable bytes per word. `streams` has `2 * out.len() + 64` readable
/// bytes and `child` has `out.len() / 8 + 16`. `last_len <= right_len <= out.len()`.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,bmi2,popcnt")]
unsafe fn merge_stacked_avx512(
    root: &[u8],
    child: &[u8],
    streams: &[u8],
    right_len: usize,
    last_len: usize,
    out: &mut [u8],
) -> (usize, usize) {
    #[cfg(all(test, feature = "std"))]
    USED_FUSION.set(true);
    let words = root.len() / 8;
    if words == 0 {
        return (0, 0);
    }
    let middle = out.len() - right_len;
    let last = out.len() - last_len;
    let used: usize;
    let last_end: *const u8;
    // SAFETY: Each word moves the left cursor by its clear bits, the last
    // cursor by at most its set bits and the middle cursor by the rest, so
    // no cursor passes `out.len()` bytes beyond its start, and no start is
    // beyond `out.len()`. A load reads at most 64 bytes. The child cursor
    // counts the set bits, at most `8 * root.len()`, and reads 16 bytes.
    unsafe {
        core::arch::asm!(
            ".p2align 6",
            "2:",
            "mov {mask}, qword ptr [{root}]",
            // The next 64 child bits start at bit `used`.
            "mov {hi}, {used}",
            "shr {hi}, 3",
            "mov {bits}, qword ptr [{child} + {hi}]",
            "mov {hi}, qword ptr [{child} + {hi} + 8]",
            "mov ecx, {used:e}",
            "and ecx, 7",
            "shrd {bits}, {hi}, cl",
            // Output lanes of the last stream, then of the other two.
            "pdep {bits}, {bits}, {mask}",
            "kmovq k1, {mask}",
            "kmovq k3, {bits}",
            "knotq k2, k1",
            "kxorq k1, k1, k3",
            "vpexpandb zmm0 {{k2}} {{z}}, zmmword ptr [{left}]",
            "vpexpandb zmm0 {{k1}}, zmmword ptr [{middle}]",
            "vpexpandb zmm0 {{k3}}, zmmword ptr [{last}]",
            "vmovdqu64 zmmword ptr [{out}], zmm0",
            "popcnt {mask}, {mask}",
            "popcnt {bits}, {bits}",
            "add {used}, {mask}",
            "add {last}, {bits}",
            "sub {middle}, {bits}",
            "add {middle}, {mask}",
            "sub {left}, {mask}",
            "add {left}, 64",
            "add {out}, 64",
            "add {root}, 8",
            "cmp {root}, {end}",
            "jne 2b",
            root = inout(reg) root.as_ptr() => _,
            end = in(reg) root.as_ptr().add(words * 8),
            child = in(reg) child.as_ptr(),
            left = inout(reg) streams.as_ptr() => _,
            middle = inout(reg) streams.as_ptr().add(middle) => _,
            last = inout(reg) streams.as_ptr().add(last) => last_end,
            out = inout(reg) out.as_mut_ptr() => _,
            used = inout(reg) 0usize => used,
            mask = out(reg) _,
            bits = out(reg) _,
            hi = out(reg) _,
            out("rcx") _,
            out("zmm0") _,
            out("k1") _,
            out("k2") _,
            out("k3") _,
            options(nostack),
        );
        // The compiler cannot see the vector register, so clear its upper half here.
        _mm256_zeroupper();
        (
            used,
            last_end.offset_from_unsigned(streams.as_ptr().add(last)),
        )
    }
}
