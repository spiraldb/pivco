// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use core::arch::x86_64::{
    _mm512_cmpeq_epi8_mask, _mm512_loadu_si512, _mm512_maskz_compress_epi8,
    _mm512_maskz_loadu_epi8, _mm512_set1_epi8, _mm512_storeu_si512,
};

/// Partitions original bytes by equality with a leaf; emits only the other child.
/// `LEFT` says the non-leaf child is on the left, so the bitmap's set bits select the leaf.
///
/// # Safety
/// AVX-512 F/BW/VL/VBMI2 and POPCNT must be available. `bm` holds `src.len().div_ceil(8)`
/// bytes and `out` holds `src.len() + 64` writable bytes. Slice borrows keep ranges disjoint.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,popcnt")]
pub(crate) unsafe fn partition_leaf_child_avx512<const LEFT: bool>(
    src: &[u8],
    leaf: u8,
    bm: &mut [u8],
    out: &mut [u8],
) -> usize {
    let vleaf = _mm512_set1_epi8(i8::from_ne_bytes([leaf]));
    let (mut offset, mut child_count) = (0usize, 0usize);
    while offset + 64 <= src.len() {
        // SAFETY: Each complete input vector and eight-byte bitmap word are in bounds.
        // The child cursor never exceeds the input consumed, and out has 64 bytes of slack.
        unsafe {
            let values = _mm512_loadu_si512(src.as_ptr().add(offset).cast());
            let same_leaf = _mm512_cmpeq_epi8_mask(values, vleaf);
            let right_mask = if LEFT { same_leaf } else { !same_leaf };
            bm.as_mut_ptr()
                .add(offset / 8)
                .cast::<u64>()
                .write_unaligned(right_mask.to_le());
            let child_mask = if LEFT { !right_mask } else { right_mask };
            if child_mask != 0 {
                _mm512_storeu_si512(
                    out.as_mut_ptr().add(child_count).cast(),
                    _mm512_maskz_compress_epi8(child_mask, values),
                );
                child_count += child_mask.count_ones() as usize;
            }
        }
        offset += 64;
    }
    if offset < src.len() {
        let remaining = src.len() - offset;
        let live = u64::MAX >> (64 - remaining);
        // SAFETY: Only the remaining input bytes are loaded. The live mask also clears
        // padding bits in the bitmap. The final compress store stays inside out's slack.
        unsafe {
            let values = _mm512_maskz_loadu_epi8(live, src.as_ptr().add(offset).cast());
            let same_leaf = _mm512_cmpeq_epi8_mask(values, vleaf);
            let right_mask = (if LEFT { same_leaf } else { !same_leaf }) & live;
            let child_mask = if LEFT { !right_mask & live } else { right_mask };
            bm[offset / 8..src.len().div_ceil(8)]
                .copy_from_slice(&right_mask.to_le_bytes()[..remaining.div_ceil(8)]);
            if child_mask != 0 {
                _mm512_storeu_si512(
                    out.as_mut_ptr().add(child_count).cast(),
                    _mm512_maskz_compress_epi8(child_mask, values),
                );
                child_count += child_mask.count_ones() as usize;
            }
        }
    }
    // Every non-leaf byte contributed to the compacted prefix. Set bits select the
    // leaf when LEFT is true, so the final child length also gives the parent count.
    if LEFT {
        src.len() - child_count
    } else {
        child_count
    }
}
