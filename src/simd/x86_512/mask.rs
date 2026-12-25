// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! AVX-512 masked-bitmap expansion and compression.

use core::arch::x86_64::__m512i;
use core::arch::x86_64::_mm_cvtsi128_si64;
use core::arch::x86_64::_mm_maskz_loadu_epi8;
use core::arch::x86_64::_mm512_add_epi8;
use core::arch::x86_64::_mm512_and_si512;
use core::arch::x86_64::_mm512_loadu_si512;
use core::arch::x86_64::_mm512_mask_expandloadu_epi8;
use core::arch::x86_64::_mm512_mask_storeu_epi8;
use core::arch::x86_64::_mm512_maskz_compress_epi8;
use core::arch::x86_64::_mm512_maskz_loadu_epi8;
use core::arch::x86_64::_mm512_permutexvar_epi8;
use core::arch::x86_64::_mm512_popcnt_epi8;
use core::arch::x86_64::_mm512_popcnt_epi64;
use core::arch::x86_64::_mm512_set1_epi8;
use core::arch::x86_64::_mm512_set1_epi64;
use core::arch::x86_64::_mm512_setr_epi64;
use core::arch::x86_64::_mm512_shuffle_epi8;
use core::arch::x86_64::_mm512_storeu_si512;
use core::mem::MaybeUninit;

use super::low_mask;

/// Expands `out` 64 bytes per step, where `step(select, src)` gives the bytes for one mask word
/// and may read as many literals from `src` as it selects. Returns whether `mask` selects exactly
/// `lits` and nothing past `out`; `out` is only complete if so.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi2,popcnt")]
fn expand_steps(
    mask: &[u8],
    lits: &[u8],
    out: &mut [MaybeUninit<u8>],
    mut step: impl FnMut(u64, *const u8) -> __m512i,
) -> bool {
    assert_eq!(mask.len(), out.len().div_ceil(8));
    let mut rest = lits;
    let (blocks, tail) = out.as_chunks_mut::<64>();
    // A tail of 57 bytes or more has a full mask word of its own.
    let (words, last) = mask.split_at(8 * blocks.len());
    for (word, dst) in words.as_chunks::<8>().0.iter().zip(blocks) {
        let select = u64::from_le_bytes(*word);
        let Some(after) = rest.get(select.count_ones() as usize..) else {
            return false;
        };
        // SAFETY: `dst` holds 64 bytes.
        unsafe { _mm512_storeu_si512(dst.as_mut_ptr().cast(), step(select, rest.as_ptr())) };
        rest = after;
    }
    if !tail.is_empty() {
        // SAFETY: the load reads only the bytes of `last`, at most 8.
        let word =
            unsafe { _mm_maskz_loadu_epi8(low_mask(last.len()) as u16, last.as_ptr().cast()) };
        let select = _mm_cvtsi128_si64(word) as u64;
        let within = low_mask(tail.len());
        if select & !within != 0 || select.count_ones() as usize != rest.len() {
            return false;
        }
        let bytes = step(select, rest.as_ptr());
        // SAFETY: the store writes only the bytes of `tail`.
        unsafe { _mm512_mask_storeu_epi8(tail.as_mut_ptr().cast(), within, bytes) };
        return true;
    }
    rest.is_empty()
}

/// Expands 64 bytes per `VPEXPANDB`. Returns whether `mask` matches `lits` and `out`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,bmi2,popcnt")]
pub(in crate::simd) fn expand_filled_avx512(
    mask: &[u8],
    lits: &[u8],
    fill: u8,
    out: &mut [MaybeUninit<u8>],
) -> bool {
    let fill = _mm512_set1_epi8(fill as i8);
    expand_steps(mask, lits, out, |select, src| {
        // SAFETY: the load reads only the literals that `select` takes.
        unsafe { _mm512_mask_expandloadu_epi8(fill, select, src.cast()) }
    })
}

/// Repeats the last literal over unselected bytes: counts the mask bits up to each byte, then
/// looks up 64 literals per `VPERMB`. Returns whether `mask` matches `lits` and `out`.
#[target_feature(
    enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512bitalg,avx512vpopcntdq,bmi2,popcnt"
)]
pub(in crate::simd) fn expand_repeated_ice(
    mask: &[u8],
    lits: &[u8],
    out: &mut [MaybeUninit<u8>],
) -> bool {
    const fn splat(byte: u8) -> i64 {
        i64::from_le_bytes([byte; 8])
    }
    // Byte `i` of a group copies mask byte `g` and keeps its bits `0..=i`.
    let own_group = _mm512_setr_epi64(
        splat(0),
        splat(1),
        splat(2),
        splat(3),
        splat(4),
        splat(5),
        splat(6),
        splat(7),
    );
    let up_to = _mm512_set1_epi64(i64::from_le_bytes([1, 3, 7, 15, 31, 63, 127, 255]));
    let groups_before = _mm512_setr_epi64(
        0,
        0xFF,
        0xFFFF,
        0xFF_FFFF,
        0xFFFF_FFFF,
        0xFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF,
        0xFF_FFFF_FFFF_FFFF,
    );
    // Copies the low byte of each 64-bit count over its group.
    let group_low = _mm512_setr_epi64(0, splat(8), 0, splat(8), 0, splat(8), 0, splat(8));
    // Position 0 is the literal before the step's, or 0 at the start, where the load skips it.
    let mut started = false;
    expand_steps(mask, lits, out, |select, src| {
        if select == u64::MAX {
            started = true;
            // SAFETY: `select` takes 64 literals.
            return unsafe { _mm512_loadu_si512(src.cast()) };
        }
        let word = _mm512_set1_epi64(select as i64);
        let within = _mm512_popcnt_epi8(_mm512_and_si512(
            _mm512_shuffle_epi8(word, own_group),
            up_to,
        ));
        let before = _mm512_popcnt_epi64(_mm512_and_si512(word, groups_before));
        let rank = _mm512_add_epi8(within, _mm512_shuffle_epi8(before, group_low));
        let count = select.count_ones() as usize;
        // SAFETY: the load reads the literals that `select` takes, and the one before them once
        // an earlier step has taken one.
        let window = unsafe {
            _mm512_maskz_loadu_epi8(
                low_mask(count + 1) & !u64::from(!started),
                src.wrapping_sub(1).cast(),
            )
        };
        started |= count != 0;
        _mm512_permutexvar_epi8(rank, window)
    })
}

/// Packs the selected bytes of each 64-byte chunk with `VPCOMPRESSB`.
///
/// # Safety
/// `mask` covers `src`, and `out` holds 64 bytes more than it selects.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,popcnt")]
pub(in crate::simd) unsafe fn compress_masked_avx512(
    mask: &[u8],
    src: &[u8],
    out: &mut [u8],
) -> (usize, usize) {
    let mut written = 0usize;
    let chunks = src.as_chunks::<64>().0;
    for (word, chunk) in mask.as_chunks::<8>().0.iter().zip(chunks) {
        let select = u64::from_le_bytes(*word);
        // SAFETY: `chunk` holds 64 bytes, and by the caller's contract `out` has 64 from `written`.
        unsafe {
            let bytes = _mm512_loadu_si512(chunk.as_ptr().cast());
            // A register compress and a full store: the store form is microcoded on Zen 4.
            let packed = _mm512_maskz_compress_epi8(select, bytes);
            _mm512_storeu_si512(out.as_mut_ptr().add(written).cast(), packed);
        }
        written += select.count_ones() as usize;
    }
    (64 * chunks.len(), written)
}
