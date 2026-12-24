// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! AVX-512 masked-bitmap expansion and compression.

use core::arch::x86_64::_mm512_loadu_si512;
use core::arch::x86_64::_mm512_mask_expandloadu_epi8;
use core::arch::x86_64::_mm512_mask_storeu_epi8;
use core::arch::x86_64::_mm512_maskz_compress_epi8;
use core::arch::x86_64::_mm512_set1_epi8;
use core::arch::x86_64::_mm512_storeu_si512;
use core::mem::MaybeUninit;

use super::low_mask;

/// Expands 64 bytes per `VPEXPANDB`, which reads only the literals it uses.
///
/// # Safety
/// `mask` holds one bit per byte of `out`, clear past its end, and selects `lits.len()` of them.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,bmi2,popcnt")]
pub(in crate::simd) unsafe fn expand_filled_avx512(
    mask: &[u8],
    lits: &[u8],
    fill: u8,
    out: &mut [MaybeUninit<u8>],
) {
    let fill = _mm512_set1_epi8(fill as i8);
    let mut src = lits.as_ptr();
    let (chunks, tail) = out.as_chunks_mut::<64>();
    // A tail of 57 bytes or more has a full mask word of its own.
    let (words, rest) = mask.split_at(8 * chunks.len());
    for (word, dst) in words.as_chunks::<8>().0.iter().zip(chunks) {
        let select = u64::from_le_bytes(*word);
        // SAFETY: the masks so far select at most `lits.len()` literals; `dst` holds 64 bytes.
        unsafe {
            let bytes = _mm512_mask_expandloadu_epi8(fill, select, src.cast());
            _mm512_storeu_si512(dst.as_mut_ptr().cast(), bytes);
            src = src.add(select.count_ones() as usize);
        }
    }
    if !tail.is_empty() {
        let mut select = [0u8; 8];
        select[..rest.len()].copy_from_slice(rest);
        // SAFETY: as above, and the store writes only the bytes of `tail`.
        unsafe {
            let bytes = _mm512_mask_expandloadu_epi8(fill, u64::from_le_bytes(select), src.cast());
            _mm512_mask_storeu_epi8(tail.as_mut_ptr().cast(), low_mask(tail.len()), bytes);
        }
    }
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
