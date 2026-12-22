// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
//! NEON bitmap comparisons and SVE2 bit extraction for three-symbol trees.

use core::arch::aarch64::uint8x16_t;
use core::arch::aarch64::uint64x2_t;
use core::arch::aarch64::vandq_u8;
use core::arch::aarch64::vceqq_u8;
use core::arch::aarch64::vcombine_u64;
use core::arch::aarch64::vcreate_u64;
use core::arch::aarch64::vdupq_n_u8;
use core::arch::aarch64::vgetq_lane_u64;
use core::arch::aarch64::vld1q_u8;
use core::arch::aarch64::vpaddq_u8;
use core::arch::aarch64::vreinterpretq_u64_u8;

pub(in crate::simd) fn encode_spine_available() -> bool {
    #[cfg(feature = "std")]
    {
        cfg!(target_endian = "little") && std::arch::is_aarch64_feature_detected!("sve2-bitperm")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(all(
            target_endian = "little",
            target_feature = "sve2-bitperm"
        ))
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn mask64(v: [uint8x16_t; 4], target: uint8x16_t, weights: uint8x16_t) -> u64 {
    let w0 = vandq_u8(vceqq_u8(v[0], target), weights);
    let w1 = vandq_u8(vceqq_u8(v[1], target), weights);
    let w2 = vandq_u8(vceqq_u8(v[2], target), weights);
    let w3 = vandq_u8(vceqq_u8(v[3], target), weights);
    let pairs = vpaddq_u8(vpaddq_u8(w0, w1), vpaddq_u8(w2, w3));
    vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(pairs, pairs)))
}

#[inline]
#[target_feature(enable = "sve2-bitperm")]
unsafe fn extract_bits(bits: u64, selected: u64) -> u64 {
    let result: uint64x2_t;
    // SAFETY: SVE2 bit permutation is enabled. BEXT acts independently on each
    // u64 lane, so the low lane is valid at every SVE vector length. No memory
    // is accessed and the register constraints cover the whole SVE registers.
    unsafe {
        core::arch::asm!(
            "bext z0.d, z0.d, z1.d",
            inout("v0") vcombine_u64(vcreate_u64(bits), vcreate_u64(0)) => result,
            in("v1") vcombine_u64(vcreate_u64(selected), vcreate_u64(0)),
            options(nomem, nostack, preserves_flags),
        );
    }
    vgetq_lane_u64::<0>(result)
}

/// Produces the two existing binary bitmaps of a three-symbol leaf chain.
///
/// # Safety
/// The target features are available. `out` has at least twice `src.len().div_ceil(8)`
/// bytes, is disjoint from `src`, and every source symbol belongs to the supplied tree.
#[target_feature(enable = "neon,sve2-bitperm")]
pub(in crate::simd) unsafe fn encode_spine_bits_sve2<const ROOT_RIGHT: bool>(
    src: &[u8],
    leaves: [u8; 2],
    out: &mut [u8],
) -> (usize, usize) {
    let stride = src.len().div_ceil(8);
    let root = vdupq_n_u8(leaves[0]);
    let child = vdupq_n_u8(leaves[1]);
    // SAFETY: The weights table contains 16 bytes.
    let weights = unsafe { vld1q_u8(super::BIT_WEIGHTS_16.as_ptr()) };
    let mut child_len = 0usize;
    let mut child_ones = 0usize;
    let mut pending = 0u64;
    let mut used = 0usize;
    let mut emitted = 0usize;
    let mut at = 0usize;
    macro_rules! chunk {
        ($p:expr,$live:expr,$full:expr,$count:expr) => {{
            let p = $p;
            // SAFETY: the caller supplies a full source chunk, or a zero-padded local tail.
            let vectors = unsafe {
                [
                    vld1q_u8(p),
                    vld1q_u8(p.add(16)),
                    vld1q_u8(p.add(32)),
                    vld1q_u8(p.add(48)),
                ]
            };
            let root_eq = mask64(vectors, root, weights) & $live;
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
                let eq = mask64(vectors, child, weights) & selected;
                // SAFETY: SVE2 bit permutation is enabled for this function.
                let bits = unsafe { extract_bits(eq, selected) };
                let n = selected.count_ones() as usize;
                child_len += n;
                child_ones += eq.count_ones() as usize;
                // `used` is below 64 before appending a chunk. Only a full-word
                // flush needs the high carry, so keep the frequent path in one GPR.
                let prior_used = used;
                pending |= bits.wrapping_shl(prior_used as u32);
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
    while at + 64 <= src.len() {
        // SAFETY: `at + 64 <= src.len()`.
        chunk!(unsafe { src.as_ptr().add(at) }, u64::MAX, true, 64usize);
        at += 64;
    }
    if at < src.len() {
        let count = src.len() - at;
        let mut tail = [0u8; 64];
        tail[..count].copy_from_slice(&src[at..]);
        chunk!(tail.as_ptr(), u64::MAX >> (64 - count), false, count);
    }
    let bytes = pending.to_le_bytes();
    let n = used.div_ceil(8);
    let off = stride + emitted;
    out[off..off + n].copy_from_slice(&bytes[..n]);
    (child_len, child_ones)
}
