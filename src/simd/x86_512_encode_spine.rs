// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

/// Produces the two existing binary bitmaps of a three-symbol leaf chain.
///
/// # Safety
/// The target features are available. `out` has at least twice `src.len().div_ceil(8)`
/// bytes, is disjoint from `src`, and every source symbol belongs to the supplied tree.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,bmi2,popcnt")]
pub(crate) unsafe fn encode_spine_bits_fast<const ROOT_RIGHT: bool>(
    src: &[u8],
    leaves: [u8; 2],
    out: &mut [u8],
    stride: usize,
) -> usize {
    use core::arch::x86_64::{
        _mm512_cmpeq_epi8_mask, _mm512_loadu_si512, _mm512_set1_epi8, _pext_u64,
    };
    let root = _mm512_set1_epi8(i8::from_ne_bytes([leaves[0]]));
    let child = _mm512_set1_epi8(i8::from_ne_bytes([leaves[1]]));
    let mut child_len = 0usize;
    let mut pending = 0u64;
    let mut used = 0usize;
    let mut emitted = 0usize;
    let mut at = 0usize;
    macro_rules! chunk {
        ($p:expr,$live:expr,$full:expr,$count:expr) => {{
            let a = $p;
            let root_eq = _mm512_cmpeq_epi8_mask(a, root) & $live;
            let root_bits = if ROOT_RIGHT { root_eq } else { $live ^ root_eq };
            if $full {
                // SAFETY: one complete source chunk produces eight in-bounds bitmap bytes.
                unsafe {
                    out.as_mut_ptr()
                        .add(at / 8)
                        .cast::<u64>()
                        .write_unaligned(root_bits.to_le());
                }
            } else {
                let bytes = root_bits.to_le_bytes();
                out[at / 8..at / 8 + $count.div_ceil(8)]
                    .copy_from_slice(&bytes[..$count.div_ceil(8)]);
            }
            let selected = $live ^ root_eq;
            if selected != 0 {
                let eq = _mm512_cmpeq_epi8_mask(a, child) & selected;
                let bits = _pext_u64(eq, selected);
                let n = selected.count_ones() as usize;
                child_len += n;
                // `used` is below 64 before appending a chunk. Only a full-word
                // flush needs the high carry, so keep the frequent path in one GPR.
                let prior_used = used;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "prior_used < 64 by invariant"
                )]
                let shift = prior_used as u32;
                pending |= bits.wrapping_shl(shift);
                used += n;
                if used >= 64 {
                    // SAFETY: emitted child bits never exceed consumed source positions, so
                    // this complete word fits in the second bitmap's `stride` bytes.
                    unsafe {
                        out.as_mut_ptr()
                            .add(stride + emitted)
                            .cast::<u64>()
                            .write_unaligned(pending.to_le());
                    }
                    pending = if prior_used == 0 {
                        0
                    } else {
                        bits >> (64 - prior_used)
                    };
                    used -= 64;
                    emitted += 8;
                }
            }
        }};
    }
    while at + 128 <= src.len() {
        // SAFETY: both full vectors are inside the source slice. Load both before
        // carrying either bitmap fragment through its scalar output state.
        let values0 = unsafe { _mm512_loadu_si512(src.as_ptr().add(at).cast()) };
        let values1 = unsafe { _mm512_loadu_si512(src.as_ptr().add(at + 64).cast()) };
        chunk!(values0, u64::MAX, true, 64usize);
        at += 64;
        chunk!(values1, u64::MAX, true, 64usize);
        at += 64;
    }
    if at + 64 <= src.len() {
        // SAFETY: one complete vector fits.
        let values = unsafe { _mm512_loadu_si512(src.as_ptr().add(at).cast()) };
        chunk!(values, u64::MAX, true, 64usize);
        at += 64;
    }
    if at < src.len() {
        let count = src.len() - at;
        let mut tail = [0u8; 64];
        tail[..count].copy_from_slice(&src[at..]);
        // SAFETY: the local tail is initialized in full.
        let values = unsafe { _mm512_loadu_si512(tail.as_ptr().cast()) };
        chunk!(values, u64::MAX >> (64 - count), false, count);
    }
    let bytes = pending.to_le_bytes();
    let n = used.div_ceil(8);
    let off = stride + emitted;
    out[off..off + n].copy_from_slice(&bytes[..n]);
    child_len
}
