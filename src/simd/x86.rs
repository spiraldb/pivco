// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! `x86_64` runtime-dispatched AVX2 + POPCNT SIMD decode kernels for `vortex-pivco`.

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use core::arch::x86_64::__m128i;
use core::arch::x86_64::__m256i;
use core::arch::x86_64::_mm_add_epi8;
use core::arch::x86_64::_mm_and_si128;
use core::arch::x86_64::_mm_andnot_si128;
use core::arch::x86_64::_mm_blendv_epi8;
use core::arch::x86_64::_mm_cmpeq_epi8;
use core::arch::x86_64::_mm_load_si128;
use core::arch::x86_64::_mm_loadl_epi64;
use core::arch::x86_64::_mm_loadu_si128;
use core::arch::x86_64::_mm_min_epu8;
use core::arch::x86_64::_mm_movemask_epi8;
use core::arch::x86_64::_mm_mullo_epi16;
use core::arch::x86_64::_mm_or_si128;
use core::arch::x86_64::_mm_packus_epi16;
use core::arch::x86_64::_mm_set1_epi8;
use core::arch::x86_64::_mm_set1_epi32;
use core::arch::x86_64::_mm_setr_epi8;
use core::arch::x86_64::_mm_setr_epi16;
use core::arch::x86_64::_mm_setr_epi32;
use core::arch::x86_64::_mm_setzero_si128;
use core::arch::x86_64::_mm_shuffle_epi8;
use core::arch::x86_64::_mm_slli_epi16;
use core::arch::x86_64::_mm_slli_si128;
use core::arch::x86_64::_mm_srli_epi16;
use core::arch::x86_64::_mm_srli_si128;
use core::arch::x86_64::_mm_srlv_epi32;
use core::arch::x86_64::_mm_storel_epi64;
use core::arch::x86_64::_mm_storeu_si128;
use core::arch::x86_64::_mm_sub_epi8;
use core::arch::x86_64::_mm_unpacklo_epi64;
use core::arch::x86_64::_mm_xor_si128;
use core::arch::x86_64::_mm256_add_epi8;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_andnot_si256;
use core::arch::x86_64::_mm256_blend_epi32;
use core::arch::x86_64::_mm256_blendv_epi8;
use core::arch::x86_64::_mm256_broadcastq_epi64;
use core::arch::x86_64::_mm256_broadcastsi128_si256;
use core::arch::x86_64::_mm256_castsi128_si256;
use core::arch::x86_64::_mm256_castsi256_si128;
use core::arch::x86_64::_mm256_cmpeq_epi8;
use core::arch::x86_64::_mm256_extracti128_si256;
use core::arch::x86_64::_mm256_inserti128_si256;
use core::arch::x86_64::_mm256_loadu_si256;
use core::arch::x86_64::_mm256_loadu2_m128i;
use core::arch::x86_64::_mm256_madd_epi16;
use core::arch::x86_64::_mm256_maddubs_epi16;
use core::arch::x86_64::_mm256_min_epu8;
use core::arch::x86_64::_mm256_movemask_epi8;
use core::arch::x86_64::_mm256_mullo_epi16;
use core::arch::x86_64::_mm256_or_si256;
use core::arch::x86_64::_mm256_packus_epi16;
use core::arch::x86_64::_mm256_permute2x128_si256;
use core::arch::x86_64::_mm256_permute4x64_epi64;
use core::arch::x86_64::_mm256_set1_epi8;
use core::arch::x86_64::_mm256_set1_epi16;
use core::arch::x86_64::_mm256_set1_epi32;
use core::arch::x86_64::_mm256_set1_epi64x;
use core::arch::x86_64::_mm256_setr_epi8;
use core::arch::x86_64::_mm256_setr_epi16;
use core::arch::x86_64::_mm256_setzero_ps;
use core::arch::x86_64::_mm256_setzero_si256;
use core::arch::x86_64::_mm256_shuffle_epi8;
use core::arch::x86_64::_mm256_slli_epi16;
use core::arch::x86_64::_mm256_srli_epi16;
use core::arch::x86_64::_mm256_srli_epi64;
use core::arch::x86_64::_mm256_storeu_si256;
use core::arch::x86_64::_mm256_sub_epi8;
use core::arch::x86_64::_mm256_unpackhi_epi8;
use core::arch::x86_64::_mm256_unpacklo_epi8;
use core::arch::x86_64::_mm256_xor_si256;
use core::arch::x86_64::_popcnt64;
#[cfg(feature = "std")]
use std::sync::LazyLock;

#[path = "x86_quad.rs"]
mod quad;
pub(super) use quad::part_quad_grouped_avx2;

use super::COMPRESS_LEFT_TAB;
use super::COMPRESS_RIGHT_TAB;
use super::MERGE_BITS_TAB;
use super::POPCNT8;
use super::X86_MERGE_SHUF0;
use super::X86_MERGE_SHUF1;
use super::merge_cst_cstcst_tail_scalar;
use super::merge_cst_side_tail_raw;
use super::merge_quad_tail_scalar;
use super::merge_vec_vec_tail_raw;
use super::unpack_flat_tail_scalar;
use core::mem::MaybeUninit;

/// # Safety
/// Both ranges hold `n` bytes, `dst <= src`, and AVX2 is available. Overlap is permitted.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn copy_left_avx2(src: *const u8, dst: *mut u8, n: usize) {
    // Load each group before storing it; later groups are above every preceding store.
    unsafe {
        let mut i = 0;
        while i + 128 <= n {
            let first = _mm256_loadu_si256(src.add(i).cast());
            let second = _mm256_loadu_si256(src.add(i + 32).cast());
            let third = _mm256_loadu_si256(src.add(i + 64).cast());
            let fourth = _mm256_loadu_si256(src.add(i + 96).cast());
            _mm256_storeu_si256(dst.add(i).cast(), first);
            _mm256_storeu_si256(dst.add(i + 32).cast(), second);
            _mm256_storeu_si256(dst.add(i + 64).cast(), third);
            _mm256_storeu_si256(dst.add(i + 96).cast(), fourth);
            i += 128;
        }
        while i + 32 <= n {
            let v = _mm256_loadu_si256(src.add(i).cast());
            _mm256_storeu_si256(dst.add(i).cast(), v);
            i += 32;
        }
        core::ptr::copy(src.add(i), dst.add(i), n - i);
    }
}

/// Allows LLVM to vectorize the integer output conversion with AVX2.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn map_into<In: Copy + Into<u64>, Out, F: Fn(u64) -> Out>(
    dst: &mut [MaybeUninit<Out>],
    src: &[In],
    map_out: F,
) {
    for (d, &s) in dst.iter_mut().zip(src) {
        d.write(map_out(s.into()));
    }
}

/// Indices that expand compact renormalization words to eight selected rANS lanes.
#[repr(align(32))]
struct Expand8([[i32; 8]; 256]);

static RANS_EXPAND8: Expand8 = {
    let mut table = [[0i32; 8]; 256];
    let mut mask = 0;
    while mask < 256 {
        let mut rank = 0;
        let mut lane = 0;
        while lane < 8 {
            if mask & (1 << lane) != 0 {
                table[mask][lane] = rank;
                rank += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    Expand8(table)
};

static RANS_COMPRESS_REVERSE8: Expand8 = {
    let mut table = [[0i32; 8]; 256];
    let mut mask = 0;
    while mask < 256 {
        let mut count = 0;
        let mut lane = 8;
        while lane > 0 {
            lane -= 1;
            if mask & (1 << lane) != 0 {
                table[mask][count] = lane;
                count += 1;
            }
        }
        mask += 1;
    }
    Expand8(table)
};

/// One eight-lane rANS encode step. The shared packed reciprocal implements exact division
/// as `mulhi(s + 1, recip32) >> p`, avoiding 64-bit multiplication on AVX2.
#[inline]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn rans_encode_step8_avx2(
    state: &mut __m256i,
    idx: __m256i,
    tables: &super::RansEncTables,
    out: *mut u16,
) -> usize {
    use core::arch::x86_64::{
        _mm_packus_epi32, _mm256_add_epi32, _mm256_castsi256_ps, _mm256_cmpgt_epi32,
        _mm256_i32gather_epi64, _mm256_movemask_ps, _mm256_mul_epu32, _mm256_mullo_epi32,
        _mm256_permutevar8x32_epi32, _mm256_setr_epi32, _mm256_slli_epi32, _mm256_srai_epi32,
        _mm256_srli_epi32, _mm256_srlv_epi32, _mm256_sub_epi32,
    };
    // SAFETY: Each byte index is 0..255; both gathers read four valid packed entries.
    let (a, b) = unsafe {
        (
            _mm256_i32gather_epi64::<8>(
                tables.neon_packed.as_ptr().cast(),
                _mm256_castsi256_si128(idx),
            ),
            _mm256_i32gather_epi64::<8>(
                tables.neon_packed.as_ptr().cast(),
                _mm256_extracti128_si256::<1>(idx),
            ),
        )
    };
    let even = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    let odd = _mm256_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7);
    let recip = _mm256_inserti128_si256::<1>(
        _mm256_castsi128_si256(_mm256_castsi256_si128(_mm256_permutevar8x32_epi32(a, even))),
        _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(b, even)),
    );
    let meta = _mm256_inserti128_si256::<1>(
        _mm256_castsi128_si256(_mm256_castsi256_si128(_mm256_permutevar8x32_epi32(a, odd))),
        _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(b, odd)),
    );
    let freq = _mm256_and_si256(meta, _mm256_set1_epi32(0xFFF));
    let cum = _mm256_and_si256(_mm256_srli_epi32::<12>(meta), _mm256_set1_epi32(0xFFF));
    let shift = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_srai_epi32::<24>(meta));
    let one = _mm256_set1_epi32(1);
    let sign = _mm256_set1_epi32(i32::MIN);
    let xmax = _mm256_slli_epi32::<20>(freq);
    let emit = _mm256_cmpgt_epi32(
        _mm256_xor_si256(*state, sign),
        _mm256_xor_si256(_mm256_sub_epi32(xmax, one), sign),
    );
    let mask = _mm256_movemask_ps(_mm256_castsi256_ps(emit)) as usize;
    // SAFETY: The mask is eight bits and `out` has eight words of trailing capacity.
    unsafe {
        let indices = _mm256_loadu_si256(RANS_COMPRESS_REVERSE8.0[mask].as_ptr().cast());
        let words = _mm256_and_si256(
            _mm256_permutevar8x32_epi32(*state, indices),
            _mm256_set1_epi32(65535),
        );
        _mm_storeu_si128(
            out.cast(),
            _mm_packus_epi32(
                _mm256_castsi256_si128(words),
                _mm256_extracti128_si256::<1>(words),
            ),
        );
    }
    let s = _mm256_blendv_epi8(*state, _mm256_srli_epi32::<16>(*state), emit);
    let inc = _mm256_add_epi32(s, one);
    let pe = _mm256_mul_epu32(inc, recip);
    let po = _mm256_mul_epu32(_mm256_srli_epi64::<32>(inc), _mm256_srli_epi64::<32>(recip));
    let hi = _mm256_blend_epi32::<0xAA>(_mm256_srli_epi64::<32>(pe), po);
    let q = _mm256_srlv_epi32(hi, shift);
    *state = _mm256_add_epi32(
        _mm256_add_epi32(s, cum),
        _mm256_mullo_epi32(q, _mm256_sub_epi32(_mm256_set1_epi32(2048), freq)),
    );
    mask.count_ones() as usize
}

/// Encodes the canonical stream in descending stripes and lane order using AVX2.
///
/// # Safety
/// `out` has room for `bm.len().div_ceil(32) * 32 + 8` words; `bm` is nonempty.
#[target_feature(enable = "avx2,popcnt")]
pub(super) unsafe fn encode_byte_rans_avx2(
    bm: &[u8],
    flip: u8,
    tail_mask: u8,
    tables: &super::RansEncTables,
    states: &mut [u32; 32],
    out: *mut u16,
) -> usize {
    use core::arch::x86_64::_mm256_cvtepu8_epi32;
    let n_stripes = bm.len().div_ceil(32);
    let mut tail = [0u8; 32];
    let last = (n_stripes - 1) * 32;
    for (dst, &b) in tail.iter_mut().zip(&bm[last..]) {
        *dst = b ^ flip;
    }
    tail[bm.len() - last - 1] &= tail_mask;
    let mut written = 0;
    let vflip = _mm_set1_epi8(flip as i8);
    // SAFETY: Every state load/store covers eight lanes, and each step has eight words
    // of capacity past the worst-case previous writes.
    unsafe {
        let mut s0 = _mm256_loadu_si256(states.as_ptr().cast());
        let mut s1 = _mm256_loadu_si256(states.as_ptr().add(8).cast());
        let mut s2 = _mm256_loadu_si256(states.as_ptr().add(16).cast());
        let mut s3 = _mm256_loadu_si256(states.as_ptr().add(24).cast());
        for stripe in (0..n_stripes).rev() {
            let src = if stripe == n_stripes - 1 {
                tail.as_ptr()
            } else {
                bm.as_ptr().add(stripe * 32)
            };
            let xor = if stripe == n_stripes - 1 {
                _mm_setzero_si128()
            } else {
                vflip
            };
            let i3 = _mm256_cvtepu8_epi32(_mm_xor_si128(_mm_loadl_epi64(src.add(24).cast()), xor));
            let i2 = _mm256_cvtepu8_epi32(_mm_xor_si128(_mm_loadl_epi64(src.add(16).cast()), xor));
            let i1 = _mm256_cvtepu8_epi32(_mm_xor_si128(_mm_loadl_epi64(src.add(8).cast()), xor));
            let i0 = _mm256_cvtepu8_epi32(_mm_xor_si128(_mm_loadl_epi64(src.cast()), xor));
            written += rans_encode_step8_avx2(&mut s3, i3, tables, out.add(written));
            written += rans_encode_step8_avx2(&mut s2, i2, tables, out.add(written));
            written += rans_encode_step8_avx2(&mut s1, i1, tables, out.add(written));
            written += rans_encode_step8_avx2(&mut s0, i0, tables, out.add(written));
        }
        _mm256_storeu_si256(states.as_mut_ptr().cast(), s0);
        _mm256_storeu_si256(states.as_mut_ptr().add(8).cast(), s1);
        _mm256_storeu_si256(states.as_mut_ptr().add(16).cast(), s2);
        _mm256_storeu_si256(states.as_mut_ptr().add(24).cast(), s3);
    }
    written
}

/// Decodes the canonical 32-lane rANS stream eight lanes at a time using only AVX2.
///
/// # Safety
/// `out` holds `nbytes` writable bytes. States, table, and words have the same invariants as
/// the scalar decoder; a truncated word stream returns `None` before reading past its end.
#[target_feature(enable = "avx2,popcnt")]
pub(super) unsafe fn decode_byte_rans_avx2(
    states: &mut [u32; 32],
    table: &[u32; 2048],
    words: &[[u8; 2]],
    xor_mask: u8,
    rans_l: u32,
    out: *mut u8,
    nbytes: usize,
) -> Option<usize> {
    use core::arch::x86_64::{
        _mm_packus_epi32, _mm256_add_epi32, _mm256_castsi256_ps, _mm256_cmpgt_epi32,
        _mm256_cvtepu16_epi32, _mm256_i32gather_epi32, _mm256_movemask_ps, _mm256_mullo_epi32,
        _mm256_permutevar8x32_epi32, _mm256_slli_epi32, _mm256_srli_epi32,
    };
    let mask11 = _mm256_set1_epi32(2047);
    let sign = _mm256_set1_epi32(i32::MIN);
    let limit = _mm256_xor_si256(_mm256_set1_epi32(rans_l as i32), sign);
    let flip = _mm_set1_epi8(xor_mask as i8);
    let mut word_pos = 0usize;
    let mut base = 0usize;
    // SAFETY: Each state vector covers eight of the 32 lanes.
    let (mut s0, mut s1, mut s2, mut s3) = unsafe {
        (
            _mm256_loadu_si256(states.as_ptr().cast()),
            _mm256_loadu_si256(states.as_ptr().add(8).cast()),
            _mm256_loadu_si256(states.as_ptr().add(16).cast()),
            _mm256_loadu_si256(states.as_ptr().add(24).cast()),
        )
    };
    // Four explicit steps keep states in registers rather than an indexed stack array.
    macro_rules! step {
        ($state:ident) => {{
            // SAFETY: All gather slots are masked to 0..2047; stores and word loads below
            // check their exact remaining lengths. Compact expansion indices are 0..7.
            unsafe {
                let slot = _mm256_i32gather_epi32::<4>(
                    table.as_ptr().cast(),
                    _mm256_and_si256($state, mask11),
                );
                let symbols = _mm256_and_si256(slot, _mm256_set1_epi32(255));
                let packed16 = _mm_packus_epi32(
                    _mm256_castsi256_si128(symbols),
                    _mm256_extracti128_si256::<1>(symbols),
                );
                let bytes = _mm_xor_si128(_mm_packus_epi16(packed16, packed16), flip);
                if base + 8 <= nbytes {
                    _mm_storel_epi64(out.add(base).cast(), bytes);
                } else if base < nbytes {
                    let mut tail = [0u8; 8];
                    _mm_storel_epi64(tail.as_mut_ptr().cast(), bytes);
                    core::ptr::copy_nonoverlapping(tail.as_ptr(), out.add(base), nbytes - base);
                }
                let next = _mm256_add_epi32(
                    _mm256_mullo_epi32(
                        _mm256_srli_epi32::<19>(slot),
                        _mm256_srli_epi32::<11>($state),
                    ),
                    _mm256_and_si256(_mm256_srli_epi32::<8>(slot), mask11),
                );
                let need = _mm256_cmpgt_epi32(limit, _mm256_xor_si256(next, sign));
                let mask = _mm256_movemask_ps(_mm256_castsi256_ps(need)) as usize;
                let count = mask.count_ones() as usize;
                if count > words.len() - word_pos {
                    return None;
                }
                $state = if mask == 0 {
                    next
                } else {
                    let fresh = if words.len() - word_pos >= 8 {
                        _mm_loadu_si128(words.as_ptr().add(word_pos).cast())
                    } else {
                        let mut tail = [0u16; 8];
                        for (dst, word) in tail.iter_mut().zip(&words[word_pos..word_pos + count]) {
                            *dst = u16::from_le_bytes(*word);
                        }
                        _mm_loadu_si128(tail.as_ptr().cast())
                    };
                    let indices = _mm256_loadu_si256(RANS_EXPAND8.0[mask].as_ptr().cast());
                    let expanded =
                        _mm256_permutevar8x32_epi32(_mm256_cvtepu16_epi32(fresh), indices);
                    _mm256_blendv_epi8(
                        next,
                        _mm256_or_si256(_mm256_slli_epi32::<16>(next), expanded),
                        need,
                    )
                };
                word_pos += count;
                base += 8;
            }
        }};
    }
    while base < nbytes {
        step!(s0);
        step!(s1);
        step!(s2);
        step!(s3);
    }
    // SAFETY: `states` holds four complete vectors.
    unsafe {
        _mm256_storeu_si256(states.as_mut_ptr().cast(), s0);
        _mm256_storeu_si256(states.as_mut_ptr().add(8).cast(), s1);
        _mm256_storeu_si256(states.as_mut_ptr().add(16).cast(), s2);
        _mm256_storeu_si256(states.as_mut_ptr().add(24).cast(), s3);
    }
    Some(word_pos)
}

/// AVX2 counterpart of the descending 0/1 slot-DP sweep. Small rows stay in one register;
/// larger rows load complete groups before storing, preserving the scalar update order.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dp_sweep_row_avx2(
    row: &mut [f32],
    prow: &mut [MaybeUninit<u8>],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    a_row: &[f32; 9],
    tc1: f32,
    dpt_parity: &[f32],
    dpt_stride: usize,
) {
    use core::arch::x86_64::{
        _CMP_GT_OQ, _CMP_LT_OQ, _mm_cvtsi128_si64, _mm_packus_epi32, _mm256_add_ps, _mm256_and_ps,
        _mm256_blendv_ps, _mm256_castps_si256, _mm256_castsi256_ps, _mm256_cmp_ps,
        _mm256_cmpgt_epi32, _mm256_cvtepu8_epi32, _mm256_loadu_ps, _mm256_maskload_ps,
        _mm256_maskstore_ps, _mm256_mul_ps, _mm256_permutevar8x32_epi32, _mm256_permutevar8x32_ps,
        _mm256_set1_ps, _mm256_setr_epi32, _mm256_storeu_ps, _mm256_sub_epi32,
    };
    debug_assert!(row.len() > jcap && prow.len() > jcap);
    let rp = row.as_mut_ptr();
    let pp = prow.as_mut_ptr().cast::<u8>();
    let iota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let vtc = _mm256_set1_ps(tc1);
    let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
    // SAFETY: All vector memory operations cover only complete in-bounds groups or lanes
    // selected by a mask. Each pass proceeds from high to low source indices.
    unsafe {
        if jcap < 8 {
            let live = _mm256_cmpgt_epi32(_mm256_set1_epi32((jcap + 1) as i32), iota);
            let mut values = _mm256_maskload_ps(rp, live);
            let mut paths = _mm256_setzero_si256();
            for &b in border {
                if b > bmax {
                    continue;
                }
                let step = 1usize << (b - 1);
                if step > jcap {
                    continue;
                }
                let sources = _mm256_cmpgt_epi32(_mm256_set1_epi32((jcap + 1 - step) as i32), iota);
                let dests = _mm256_and_si256(
                    live,
                    _mm256_cmpgt_epi32(iota, _mm256_set1_epi32(step as i32 - 1)),
                );
                let indices = _mm256_sub_epi32(iota, _mm256_set1_epi32(step as i32));
                let dp = _mm256_maskload_ps(dpt_parity.as_ptr().add(b * dpt_stride), sources);
                let cand = _mm256_add_ps(
                    _mm256_add_ps(values, _mm256_mul_ps(_mm256_set1_ps(a_row[b]), dp)),
                    vtc,
                );
                let src = _mm256_permutevar8x32_ps(values, indices);
                let cand = _mm256_permutevar8x32_ps(cand, indices);
                let take = _mm256_and_ps(
                    _mm256_and_ps(
                        _mm256_cmp_ps::<_CMP_LT_OQ>(cand, values),
                        _mm256_cmp_ps::<_CMP_GT_OQ>(src, neg_inf),
                    ),
                    _mm256_castsi256_ps(dests),
                );
                let psrc = _mm256_permutevar8x32_epi32(paths, indices);
                paths = _mm256_blendv_epi8(
                    paths,
                    _mm256_or_si256(psrc, _mm256_set1_epi32(1 << (b - 1))),
                    _mm256_castps_si256(take),
                );
                values = _mm256_blendv_ps(values, cand, take);
            }
            _mm256_maskstore_ps(rp, live, values);
            let words = _mm_packus_epi32(
                _mm256_castsi256_si128(paths),
                _mm256_extracti128_si256::<1>(paths),
            );
            let bytes = _mm_cvtsi128_si64(_mm_packus_epi16(words, words)) as u64;
            for i in 0..=jcap {
                *pp.add(i) = (bytes >> (8 * i)) as u8;
            }
            return;
        }
        // A medium row fits in two or four registers, avoiding shifted reloads and
        // repeated traceback packing on every chunk power.
        if jcap < 32 && dpt_stride > jcap {
            if jcap < 16 {
                dp_sweep_registers_avx2::<2>(
                    row, prow, jcap, border, bmax, a_row, tc1, dpt_parity, dpt_stride,
                );
            } else {
                dp_sweep_registers_avx2::<4>(
                    row, prow, jcap, border, bmax, a_row, tc1, dpt_parity, dpt_stride,
                );
            }
            return;
        }
        prow[..=jcap].fill(MaybeUninit::new(0));
        for &b in border {
            if b > bmax {
                continue;
            }
            let step = 1usize << (b - 1);
            if step > jcap {
                continue;
            }
            let dpb = dpt_parity.as_ptr().add(b * dpt_stride);
            let va = _mm256_set1_ps(a_row[b]);
            let vbit = _mm256_set1_epi32(1 << (b - 1));
            let mut end = jcap - step + 1;
            while end >= 8 {
                let start = end - 8;
                let src = _mm256_loadu_ps(rp.add(start));
                let dst = _mm256_loadu_ps(rp.add(start + step));
                let dp = _mm256_loadu_ps(dpb.add(start));
                let cand = _mm256_add_ps(_mm256_add_ps(src, _mm256_mul_ps(va, dp)), vtc);
                let take = _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_LT_OQ>(cand, dst),
                    _mm256_cmp_ps::<_CMP_GT_OQ>(src, neg_inf),
                );
                let psrc = _mm256_cvtepu8_epi32(_mm_loadl_epi64(pp.add(start).cast()));
                let pdst = _mm256_cvtepu8_epi32(_mm_loadl_epi64(pp.add(start + step).cast()));
                let paths = _mm256_blendv_epi8(
                    pdst,
                    _mm256_or_si256(psrc, vbit),
                    _mm256_castps_si256(take),
                );
                let words = _mm_packus_epi32(
                    _mm256_castsi256_si128(paths),
                    _mm256_extracti128_si256::<1>(paths),
                );
                _mm_storel_epi64(pp.add(start + step).cast(), _mm_packus_epi16(words, words));
                _mm256_storeu_ps(rp.add(start + step), _mm256_blendv_ps(dst, cand, take));
                end = start;
            }
            for j in (0..end).rev() {
                let src = *rp.add(j);
                if src.is_finite() {
                    let cand = (src + a_row[b] * *dpb.add(j)) + tc1;
                    if cand < *rp.add(j + step) {
                        *rp.add(j + step) = cand;
                        *pp.add(j + step) = *pp.add(j) | (1 << (b - 1));
                    }
                }
            }
        }
    }
}

/// Keep medium AVX2 DP rows and traceback paths in registers across chunk powers.
///
/// # Safety
/// AVX2 is available, N is 2 or 4, `8 <= jcap < 8 * N`, `stride > jcap`, and
/// the initialized slice bounds of `dp_sweep_row_avx2` hold.
#[inline]
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
unsafe fn dp_sweep_registers_avx2<const N: usize>(
    row: &mut [f32],
    prow: &mut [MaybeUninit<u8>],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    a_row: &[f32; 9],
    tc1: f32,
    dpt_parity: &[f32],
    dpt_stride: usize,
) {
    use core::arch::x86_64::{
        __m256, _CMP_GT_OQ, _CMP_LT_OQ, _mm_cvtsi128_si64, _mm_packus_epi16, _mm_packus_epi32,
        _mm256_add_epi32, _mm256_add_ps, _mm256_and_ps, _mm256_and_si256, _mm256_blendv_epi8,
        _mm256_blendv_ps, _mm256_castps_si256, _mm256_castsi256_ps, _mm256_castsi256_si128,
        _mm256_cmp_ps, _mm256_cmpgt_epi32, _mm256_extracti128_si256, _mm256_maskload_ps,
        _mm256_maskstore_ps, _mm256_mul_ps, _mm256_or_si256, _mm256_permutevar8x32_epi32,
        _mm256_permutevar8x32_ps, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setr_epi32,
        _mm256_setzero_ps, _mm256_setzero_si256, _mm256_sub_epi32,
    };
    let rp = row.as_mut_ptr();
    let pp = prow.as_mut_ptr().cast::<u8>();
    let iota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let vtc = _mm256_set1_ps(tc1);
    let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
    // SAFETY: Masked accesses cover only live row/path/DP lanes. Literal group indices
    // keep the state in registers; high-to-low updates preserve the descending 0/1 sweep.
    unsafe {
        let mut values: [__m256; N] = core::array::from_fn(|g| {
            let begin = 8 * g;
            if begin > jcap {
                _mm256_setzero_ps()
            } else {
                let live = _mm256_cmpgt_epi32(_mm256_set1_epi32((jcap + 1 - begin) as i32), iota);
                _mm256_maskload_ps(rp.add(begin), live)
            }
        });
        let mut paths = [_mm256_setzero_si256(); N];
        for &b in border {
            if b > bmax {
                continue;
            }
            let step = 1usize << (b - 1);
            if step > jcap {
                continue;
            }
            let ix = _mm256_sub_epi32(iota, _mm256_set1_epi32(step as i32));
            let from_prev = _mm256_cmpgt_epi32(_mm256_set1_epi32(step as i32), iota);
            macro_rules! group {
                ($g:literal,$prev:literal,$p2:literal) => {
                    if N > $g && 8 * $g <= jcap && 8 * $g + 7 >= step {
                        let live =
                            _mm256_cmpgt_epi32(_mm256_set1_epi32((jcap + 1 - 8 * $g) as i32), iota);
                        let mask = _mm256_and_si256(
                            live,
                            _mm256_cmpgt_epi32(
                                _mm256_add_epi32(iota, _mm256_set1_epi32(8 * $g)),
                                _mm256_set1_epi32(step as i32 - 1),
                            ),
                        );
                        let (src, psrc) = if step == 8 {
                            (values[$prev], paths[$prev])
                        } else if step == 16 {
                            (values[$p2], paths[$p2])
                        } else {
                            (
                                _mm256_blendv_ps(
                                    _mm256_permutevar8x32_ps(values[$g], ix),
                                    _mm256_permutevar8x32_ps(values[$prev], ix),
                                    _mm256_castsi256_ps(from_prev),
                                ),
                                _mm256_blendv_epi8(
                                    _mm256_permutevar8x32_epi32(paths[$g], ix),
                                    _mm256_permutevar8x32_epi32(paths[$prev], ix),
                                    from_prev,
                                ),
                            )
                        };
                        // `stride > jcap >= step` bounds the shifted base inside the DP
                        // plane; the mask selects only this b-row's live source columns.
                        let dp = _mm256_maskload_ps(
                            dpt_parity.as_ptr().add(b * dpt_stride + 8 * $g - step),
                            mask,
                        );
                        let cand = _mm256_add_ps(
                            _mm256_add_ps(src, _mm256_mul_ps(_mm256_set1_ps(a_row[b]), dp)),
                            vtc,
                        );
                        let take = _mm256_and_ps(
                            _mm256_castsi256_ps(mask),
                            _mm256_and_ps(
                                _mm256_cmp_ps::<_CMP_LT_OQ>(cand, values[$g]),
                                _mm256_cmp_ps::<_CMP_GT_OQ>(src, neg_inf),
                            ),
                        );
                        paths[$g] = _mm256_blendv_epi8(
                            paths[$g],
                            _mm256_or_si256(psrc, _mm256_set1_epi32(1 << (b - 1))),
                            _mm256_castps_si256(take),
                        );
                        values[$g] = _mm256_blendv_ps(values[$g], cand, take);
                    }
                };
            }
            group!(3, 2, 1);
            group!(2, 1, 0);
            group!(1, 0, 0);
            group!(0, 0, 0);
        }
        for g in 0..N {
            if 8 * g > jcap {
                break;
            }
            let live = _mm256_cmpgt_epi32(_mm256_set1_epi32((jcap + 1 - 8 * g) as i32), iota);
            _mm256_maskstore_ps(rp.add(8 * g), live, values[g]);
            let words = _mm_packus_epi32(
                _mm256_castsi256_si128(paths[g]),
                _mm256_extracti128_si256::<1>(paths[g]),
            );
            let bytes = _mm_cvtsi128_si64(_mm_packus_epi16(words, words)) as u64;
            for i in 0..(jcap + 1 - 8 * g).min(8) {
                *pp.add(8 * g + i) = (bytes >> (8 * i)) as u8;
            }
        }
    }
}

/// AVX2 gather-based doubling transition over triangular slot-DP rows. Full groups are
/// processed from high to low before a scalar residue, matching overlapping row updates.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dp_double_row_avx2(
    cost: &mut [MaybeUninit<f32>],
    row_off: &[u32],
    nrow_off: usize,
    jlo: usize,
    jhi2: usize,
    t0: usize,
    pp: usize,
    base_odd: usize,
    add_b0: &[f32],
) {
    use core::arch::x86_64::{
        _mm256_add_epi32, _mm256_add_ps, _mm256_castsi256_ps, _mm256_i32gather_ps,
        _mm256_mask_i32gather_ps, _mm256_setr_epi32, _mm256_slli_epi32, _mm256_storeu_ps,
        _mm256_sub_epi32,
    };
    let base = cost.as_mut_ptr().cast::<f32>();
    let iota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let one = _mm256_set1_epi32(1);
    let vpp = _mm256_set1_epi32(pp as i32);
    let first = jlo.max(usize::from(jlo == 0 && pp == 0 && base_odd == 1));
    let mut end = jhi2 + 1;
    // SAFETY: The dispatcher checks destination, row-offset, and extra-cost bounds, and the
    // caller guarantees that each source slot is initialized, as in the scalar transition.
    unsafe {
        while end.saturating_sub(first) >= 8 {
            let start = end - 8;
            let j = _mm256_add_epi32(_mm256_set1_epi32(start as i32), iota);
            let odd =
                _mm256_and_si256(_mm256_xor_si256(j, _mm256_set1_epi32(base_odd as i32)), one);
            let src_j = if pp == 0 { _mm256_sub_epi32(j, odd) } else { j };
            let ro = _mm256_loadu_si256(row_off.as_ptr().add(t0 + start).cast());
            let g = _mm256_i32gather_ps::<4>(base, _mm256_add_epi32(ro, src_j));
            let k = _mm256_add_epi32(_mm256_slli_epi32::<1>(j), vpp);
            let mask = _mm256_sub_epi32(_mm256_setzero_si256(), odd);
            let extra = _mm256_mask_i32gather_ps::<4>(
                _mm256_setzero_ps(),
                add_b0.as_ptr(),
                k,
                _mm256_castsi256_ps(mask),
            );
            _mm256_storeu_ps(base.add(nrow_off + start), _mm256_add_ps(g, extra));
            end = start;
        }
        for j in (first..end).rev() {
            let odd = (base_odd ^ j) & 1;
            let src_j = j - (1 - pp) * odd;
            let extra = if odd != 0 { add_b0[2 * j + pp] } else { 0.0 };
            *base.add(nrow_off + j) = *base.add(row_off[t0 + j] as usize + src_j) + extra;
        }
    }
    if first != jlo {
        cost[nrow_off] = MaybeUninit::new(f32::INFINITY);
    }
}

#[derive(Clone, Copy)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "one flag per runtime-detected feature set"
)]
pub(crate) struct X86Features {
    pub(crate) popcnt: bool,
    pub(crate) avx2: bool,
    /// BMI2 is present on a CPU where the PDEP kernel is enabled (Intel or AMD family >= 19h).
    pub(crate) fast_pdep: bool,
    /// The x86-64-v4 AVX-512 baseline (`F`, `BW`, `DQ`, `VL`) with v3 integer features.
    pub(crate) avx512_base: bool,
    /// `AVX-512` `F`, `BW`, `DQ`, `VL`, `VBMI` and `VBMI2`, plus `BMI2` and `POPCNT`: everything
    /// the kernels in `x86_512` use.
    pub(crate) avx512: bool,
    /// `avx512` plus `AVX512_VPOPCNTDQ`.
    pub(crate) avx512_vpopcnt: bool,
    /// `avx512` plus `GFNI` and `AVX512_BITALG`, for the positional histogram.
    pub(crate) avx512_hist: bool,
}

#[cfg(feature = "std")]
static X86_FEATURES: LazyLock<X86Features> = LazyLock::new(|| X86Features {
    popcnt: std::arch::is_x86_feature_detected!("popcnt"),
    fast_pdep: std::arch::is_x86_feature_detected!("bmi2") && fast_pdep_cpu(),
    avx2: std::arch::is_x86_feature_detected!("avx2"),
    avx512_base: std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("popcnt"),
    avx512: std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("avx512vbmi")
        && std::arch::is_x86_feature_detected!("avx512vbmi2")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("popcnt"),
    avx512_vpopcnt: std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("avx512vbmi")
        && std::arch::is_x86_feature_detected!("avx512vbmi2")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("avx512vpopcntdq")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("popcnt"),
    avx512_hist: std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("avx512vbmi")
        && std::arch::is_x86_feature_detected!("avx512vbmi2")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("gfni")
        && std::arch::is_x86_feature_detected!("avx512bitalg")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("popcnt"),
});

#[cfg(all(test, feature = "std"))]
std::thread_local! {
    /// Highest kernel level this thread may use, so tests can run the `AVX2` kernels on a machine
    /// that also has `AVX-512`. See [`super::KernelCap`].
    pub(crate) static KERNEL_CAP: core::cell::Cell<super::KernelCap> =
        const { core::cell::Cell::new(super::KernelCap::Native) };
}

#[inline]
pub(crate) fn features() -> X86Features {
    #[cfg(feature = "std")]
    {
        #[cfg(test)]
        match KERNEL_CAP.with(core::cell::Cell::get) {
            super::KernelCap::Native => {}
            super::KernelCap::V4 => {
                return cap_features(X86Features {
                    avx512: false,
                    avx512_vpopcnt: false,
                    avx512_hist: false,
                    ..*X86_FEATURES
                });
            }
            super::KernelCap::NoAvx512 => {
                return X86Features {
                    avx512_base: false,
                    avx512: false,
                    avx512_vpopcnt: false,
                    avx512_hist: false,
                    ..*X86_FEATURES
                };
            }
        }
        cap_features(*X86_FEATURES)
    }
    #[cfg(not(feature = "std"))]
    {
        cap_features(cpuid_features())
    }
}

/// Benchmark builds can restrict dispatch as well as code generation. A v3 binary running on
/// a newer CPU must not silently use its VBMI2/GFNI kernels when measuring the v3 baseline.
#[inline]
fn cap_features(features: X86Features) -> X86Features {
    #[cfg(any(pivco_kernel_cap = "x86-64-v3", pivco_kernel_cap = "x86-64-v4"))]
    {
        X86Features {
            avx512_base: features.avx512_base && !cfg!(pivco_kernel_cap = "x86-64-v3"),
            avx512: false,
            avx512_vpopcnt: false,
            avx512_hist: false,
            ..features
        }
    }
    #[cfg(not(any(pivco_kernel_cap = "x86-64-v3", pivco_kernel_cap = "x86-64-v4")))]
    {
        features
    }
}

/// 4-way unrolled `POPCNT` (`x86.h:68-105`).
#[target_feature(enable = "popcnt")]
pub(super) unsafe fn popcount_bits_x86(bm: &[u8], k: usize) -> usize {
    let full_bytes = k >> 3;
    let partial_bits = k & 7;
    let bm_ptr = bm.as_ptr();
    let mut pos = 0usize;
    let mut a0 = 0usize;
    let mut a1 = 0usize;
    let mut a2 = 0usize;
    let mut a3 = 0usize;

    while pos + 32 <= full_bytes {
        let v0 = unsafe { bm_ptr.add(pos).cast::<u64>().read_unaligned() };
        let v1 = unsafe { bm_ptr.add(pos + 8).cast::<u64>().read_unaligned() };
        let v2 = unsafe { bm_ptr.add(pos + 16).cast::<u64>().read_unaligned() };
        let v3 = unsafe { bm_ptr.add(pos + 24).cast::<u64>().read_unaligned() };
        a0 += _popcnt64(v0 as i64) as usize;
        a1 += _popcnt64(v1 as i64) as usize;
        a2 += _popcnt64(v2 as i64) as usize;
        a3 += _popcnt64(v3 as i64) as usize;
        pos += 32;
    }
    let mut sum = a0 + a1 + a2 + a3;
    while pos + 8 <= full_bytes {
        let word = unsafe { bm_ptr.add(pos).cast::<u64>().read_unaligned() };
        sum += _popcnt64(word as i64) as usize;
        pos += 8;
    }
    while pos < full_bytes {
        sum += usize::from(POPCNT8[usize::from(bm[pos])]);
        pos += 1;
    }
    if partial_bits > 0 {
        let mask = (1u8 << partial_bits) - 1;
        sum += usize::from(POPCNT8[usize::from(bm[full_bytes] & mask)]);
    }
    sum
}

/// AVX2 nibble lookup and SAD population count for complete bitmap bytes.
///
/// # Safety
/// AVX2 and POPCNT are available, and `bm` holds at least `ceil(k / 8)` initialized bytes.
#[target_feature(enable = "avx2,popcnt")]
pub(super) unsafe fn popcount_bits_avx2(bm: &[u8], k: usize) -> usize {
    use core::arch::x86_64::{
        _mm256_add_epi8, _mm256_add_epi64, _mm256_and_si256, _mm256_extract_epi64,
        _mm256_loadu_si256, _mm256_sad_epu8, _mm256_set1_epi8, _mm256_setr_epi8,
        _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_srli_epi16, _popcnt64,
    };
    let full_bytes = k >> 3;
    let partial_bits = k & 7;
    let bm_ptr = bm.as_ptr();
    let low_mask = _mm256_set1_epi8(0x0F);
    let lookup = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let zero = _mm256_setzero_si256();
    let mut total = _mm256_setzero_si256();
    let mut pos = 0usize;

    while pos + 64 <= full_bytes {
        // SAFETY: Complete vectors lie within the first k/8 initialized bytes.
        let v0 = unsafe { _mm256_loadu_si256(bm_ptr.add(pos).cast()) };
        let v1 = unsafe { _mm256_loadu_si256(bm_ptr.add(pos + 32).cast()) };
        let c0 = _mm256_add_epi8(
            _mm256_shuffle_epi8(lookup, _mm256_and_si256(v0, low_mask)),
            _mm256_shuffle_epi8(
                lookup,
                _mm256_and_si256(_mm256_srli_epi16::<4>(v0), low_mask),
            ),
        );
        let c1 = _mm256_add_epi8(
            _mm256_shuffle_epi8(lookup, _mm256_and_si256(v1, low_mask)),
            _mm256_shuffle_epi8(
                lookup,
                _mm256_and_si256(_mm256_srli_epi16::<4>(v1), low_mask),
            ),
        );
        total = _mm256_add_epi64(total, _mm256_sad_epu8(_mm256_add_epi8(c0, c1), zero));
        pos += 64;
    }

    let mut sum = (_mm256_extract_epi64::<0>(total)
        + _mm256_extract_epi64::<1>(total)
        + _mm256_extract_epi64::<2>(total)
        + _mm256_extract_epi64::<3>(total)) as usize;

    while pos + 8 <= full_bytes {
        // SAFETY: This complete word is inside the initialized input prefix.
        let word = unsafe { bm_ptr.add(pos).cast::<u64>().read_unaligned() };
        sum += _popcnt64(word as i64) as usize;
        pos += 8;
    }
    while pos < full_bytes {
        sum += usize::from(POPCNT8[usize::from(bm[pos])]);
        pos += 1;
    }
    if partial_bits > 0 {
        let mask = (1u8 << partial_bits) - 1;
        sum += usize::from(POPCNT8[usize::from(bm[full_bytes] & mask)]);
    }
    sum
}

/// 16B PSHUFB-complement + OR residue merge (`x86.h:200-217`).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn merge_vv_step16(dest: *mut u8, l_ptr: *const u8, r_ptr: *const u8, lo: usize, hi: usize) {
    let ones = _mm_set1_epi8(-1);
    let shuf0 = unsafe { _mm_load_si128(X86_MERGE_SHUF0.0[lo].as_ptr().cast()) };
    let shuf1 =
        _mm_slli_si128::<8>(unsafe { _mm_loadl_epi64(X86_MERGE_SHUF1.0[hi].as_ptr().cast()) });
    let merged = _mm_add_epi8(shuf0, shuf1);
    let vr = unsafe { _mm_loadu_si128(r_ptr.cast()) };
    let vl = unsafe { _mm_loadu_si128(l_ptr.cast()) };
    let rr = _mm_shuffle_epi8(vr, merged);
    let rl = _mm_shuffle_epi8(vl, _mm_xor_si128(merged, ones));
    unsafe { _mm_storeu_si128(dest.cast(), _mm_or_si128(rr, rl)) };
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_halves_256(s0: *const u8, s1: *const u8) -> __m256i {
    let lo = unsafe { _mm_loadu_si128(s0.cast()) };
    let hi = unsafe { _mm_loadu_si128(s1.cast()) };
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn build_shuf32_avx2(m0: usize, m1: usize, m2: usize, m3: usize) -> __m256i {
    let zeros = _mm256_setzero_si256();
    let shuf02 = unsafe {
        load_halves_256(
            X86_MERGE_SHUF0.0[m0].as_ptr(),
            X86_MERGE_SHUF0.0[m2].as_ptr(),
        )
    };
    let shuf1 =
        _mm256_broadcastq_epi64(unsafe { _mm_loadl_epi64(X86_MERGE_SHUF1.0[m1].as_ptr().cast()) });
    let shuf3 =
        _mm256_broadcastq_epi64(unsafe { _mm_loadl_epi64(X86_MERGE_SHUF1.0[m3].as_ptr().cast()) });
    let shuf_hi = _mm256_blend_epi32::<0xF0>(shuf1, shuf3);
    let shuf_hi_masked = _mm256_blend_epi32::<0xCC>(zeros, shuf_hi);
    _mm256_add_epi8(shuf02, shuf_hi_masked)
}

/// AVX2 PSHUFB-complement + OR merge, pipelined in up to eight 32-byte groups.
#[target_feature(enable = "avx2,popcnt")]
pub(super) unsafe fn merge_vec_vec_avx2(
    bm: &[u8],
    k: usize,
    l_base: *const u8,
    l_len: usize,
    r_base: *const u8,
    r_len: usize,
    out_ptr: *mut u8,
) -> usize {
    let ones = _mm256_set1_epi8(-1);
    let mut lc = 0usize;
    let mut rc = 0usize;
    let mut idx = 0usize;
    let bm_ptr = bm.as_ptr();

    // Prepare independent 32-output groups before storing the whole block. This overlaps
    // shuffle-table loads with preceding groups and preserves in-place merging.
    // Each group consumes at most 32 source bytes, and its two 16-byte loads end at
    // most 32 bytes past that group's cursor. The block guards bound even corrupt masks.
    macro_rules! group32 {
        ($g:literal) => {{
            let raw = bm_ptr
                .add(idx / 8 + 4 * $g)
                .cast::<u32>()
                .read_unaligned()
                .to_le();
            let mask = raw;
            let low = (mask & 0xffff).count_ones() as usize;
            let pop = mask.count_ones() as usize;
            let shuf = build_shuf32_avx2(
                (mask & 255) as usize,
                ((mask >> 8) & 255) as usize,
                ((mask >> 16) & 255) as usize,
                (mask >> 24) as usize,
            );
            let l = load_halves_256(l_base.add(lc), l_base.add(lc + 16 - low));
            let r = load_halves_256(r_base.add(rc), r_base.add(rc + low));
            let result = _mm256_or_si256(
                _mm256_shuffle_epi8(r, shuf),
                _mm256_shuffle_epi8(l, _mm256_xor_si256(shuf, ones)),
            );
            lc += 32 - pop;
            rc += pop;
            result
        }};
    }
    while idx + 256 <= k && lc + 256 <= l_len && rc + 256 <= r_len {
        // SAFETY: The guard covers the bitmap, output, and worst-case source reads.
        // All source loads finish before any possibly overlapping output store.
        unsafe {
            let out0 = group32!(0);
            let out1 = group32!(1);
            let out2 = group32!(2);
            let out3 = group32!(3);
            let out4 = group32!(4);
            let out5 = group32!(5);
            let out6 = group32!(6);
            let out7 = group32!(7);
            _mm256_storeu_si256(out_ptr.add(idx).cast(), out0);
            _mm256_storeu_si256(out_ptr.add(idx + 32).cast(), out1);
            _mm256_storeu_si256(out_ptr.add(idx + 64).cast(), out2);
            _mm256_storeu_si256(out_ptr.add(idx + 96).cast(), out3);
            _mm256_storeu_si256(out_ptr.add(idx + 128).cast(), out4);
            _mm256_storeu_si256(out_ptr.add(idx + 160).cast(), out5);
            _mm256_storeu_si256(out_ptr.add(idx + 192).cast(), out6);
            _mm256_storeu_si256(out_ptr.add(idx + 224).cast(), out7);
        }
        idx += 256;
    }
    while idx + 32 <= k {
        let mask = unsafe { bm_ptr.add(idx >> 3).cast::<u32>().read_unaligned() }.to_le();
        let lo_pop = _popcnt64(i64::from(mask & 0xFFFF)) as usize;
        if lc + (16 - lo_pop) + 16 > l_len || rc + lo_pop + 16 > r_len {
            break;
        }
        let m0 = (mask & 0xFF) as usize;
        let m1 = ((mask >> 8) & 0xFF) as usize;
        let m2 = ((mask >> 16) & 0xFF) as usize;
        let m3 = ((mask >> 24) & 0xFF) as usize;
        let vshuf = unsafe { build_shuf32_avx2(m0, m1, m2, m3) };
        let vr = unsafe { load_halves_256(r_base.add(rc), r_base.add(rc + lo_pop)) };
        let vl = unsafe { load_halves_256(l_base.add(lc), l_base.add(lc + 16 - lo_pop)) };
        let rr = _mm256_shuffle_epi8(vr, vshuf);
        let rl = _mm256_shuffle_epi8(vl, _mm256_xor_si256(vshuf, ones));
        unsafe { _mm256_storeu_si256(out_ptr.add(idx).cast(), _mm256_or_si256(rl, rr)) };
        let pop = _popcnt64(i64::from(mask)) as usize;
        rc += pop;
        lc += 32 - pop;
        idx += 32;
    }
    while idx + 16 <= k && lc + 16 <= l_len && rc + 16 <= r_len {
        let m16 = unsafe { bm_ptr.add(idx >> 3).cast::<u16>().read_unaligned() }.to_le() as usize;
        unsafe {
            merge_vv_step16(
                out_ptr.add(idx),
                l_base.add(lc),
                r_base.add(rc),
                m16 & 0xFF,
                m16 >> 8,
            );
        }
        let pop = _popcnt64(m16 as i64) as usize;
        rc += pop;
        lc += 16 - pop;
        idx += 16;
    }
    unsafe { merge_vec_vec_tail_raw(bm, idx, k, l_base, l_len, lc, r_base, r_len, rc, out_ptr) }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn merge_cv_step16(dest: *mut u8, vcst: __m128i, v_ptr: *const u8, lo: usize, hi: usize) {
    let ones = _mm_set1_epi8(-1);
    let shuf0 = unsafe { _mm_load_si128(X86_MERGE_SHUF0.0[lo].as_ptr().cast()) };
    let shuf1 =
        _mm_slli_si128::<8>(unsafe { _mm_loadl_epi64(X86_MERGE_SHUF1.0[hi].as_ptr().cast()) });
    let merged = _mm_add_epi8(shuf0, shuf1);
    let vv = unsafe { _mm_loadu_si128(v_ptr.cast()) };
    let rv = _mm_shuffle_epi8(vv, merged);
    let rc = _mm_shuffle_epi8(vcst, _mm_xor_si128(merged, ones));
    unsafe { _mm_storeu_si128(dest.cast(), _mm_or_si128(rv, rc)) };
}

/// Unified AVX2 constant-plus-vector merge (`INVERT = false` => `cst_vec`, `true` => `vec_cst`).
#[target_feature(enable = "avx2,popcnt")]
pub(super) unsafe fn merge_cst_side_avx2<const INVERT: bool>(
    bm: &[u8],
    k: usize,
    cst_sym: u8,
    v_base: *const u8,
    v_len: usize,
    out_ptr: *mut u8,
) -> usize {
    let ones = _mm256_set1_epi8(-1);
    let vcst256 = _mm256_set1_epi8(cst_sym as i8);
    let vcst128 = _mm_set1_epi8(cst_sym as i8);
    let mut vc = 0usize;
    let mut idx = 0usize;
    let bm_ptr = bm.as_ptr();

    // Prepare independent 32-output groups before storing the whole block. This overlaps
    // shuffle-table loads with preceding groups and preserves in-place merging.
    // Each group consumes at most 32 source bytes, and its two 16-byte loads end at
    // most 32 bytes past that group's cursor. The block guards bound even corrupt masks.
    macro_rules! group32 {
        ($g:literal) => {{
            let raw = bm_ptr
                .add(idx / 8 + 4 * $g)
                .cast::<u32>()
                .read_unaligned()
                .to_le();
            let mask = if INVERT { !raw } else { raw };
            let low = (mask & 0xffff).count_ones() as usize;
            let pop = mask.count_ones() as usize;
            let shuf = build_shuf32_avx2(
                (mask & 255) as usize,
                ((mask >> 8) & 255) as usize,
                ((mask >> 16) & 255) as usize,
                (mask >> 24) as usize,
            );
            let v = load_halves_256(v_base.add(vc), v_base.add(vc + low));
            let result = _mm256_or_si256(
                _mm256_shuffle_epi8(v, shuf),
                _mm256_shuffle_epi8(vcst256, _mm256_xor_si256(shuf, ones)),
            );
            vc += pop;
            result
        }};
    }
    while idx + 256 <= k && vc + 256 <= v_len {
        // SAFETY: The guard covers the bitmap, output, and worst-case source reads.
        // All source loads finish before any possibly overlapping output store.
        unsafe {
            let out0 = group32!(0);
            let out1 = group32!(1);
            let out2 = group32!(2);
            let out3 = group32!(3);
            let out4 = group32!(4);
            let out5 = group32!(5);
            let out6 = group32!(6);
            let out7 = group32!(7);
            _mm256_storeu_si256(out_ptr.add(idx).cast(), out0);
            _mm256_storeu_si256(out_ptr.add(idx + 32).cast(), out1);
            _mm256_storeu_si256(out_ptr.add(idx + 64).cast(), out2);
            _mm256_storeu_si256(out_ptr.add(idx + 96).cast(), out3);
            _mm256_storeu_si256(out_ptr.add(idx + 128).cast(), out4);
            _mm256_storeu_si256(out_ptr.add(idx + 160).cast(), out5);
            _mm256_storeu_si256(out_ptr.add(idx + 192).cast(), out6);
            _mm256_storeu_si256(out_ptr.add(idx + 224).cast(), out7);
        }
        idx += 256;
    }
    while idx + 32 <= k {
        let raw_mask = unsafe { bm_ptr.add(idx >> 3).cast::<u32>().read_unaligned() }.to_le();
        let mask = if INVERT { !raw_mask } else { raw_mask };
        let lo_pop = _popcnt64(i64::from(mask & 0xFFFF)) as usize;
        if vc + lo_pop + 16 > v_len {
            break;
        }
        let vshuf = unsafe {
            build_shuf32_avx2(
                (mask & 0xFF) as usize,
                ((mask >> 8) & 0xFF) as usize,
                ((mask >> 16) & 0xFF) as usize,
                ((mask >> 24) & 0xFF) as usize,
            )
        };
        let vv = unsafe { load_halves_256(v_base.add(vc), v_base.add(vc + lo_pop)) };
        let rv = _mm256_shuffle_epi8(vv, vshuf);
        let rc = _mm256_shuffle_epi8(vcst256, _mm256_xor_si256(vshuf, ones));
        unsafe { _mm256_storeu_si256(out_ptr.add(idx).cast(), _mm256_or_si256(rc, rv)) };
        vc += _popcnt64(i64::from(mask)) as usize;
        idx += 32;
    }
    while idx + 16 <= k && vc + 16 <= v_len {
        let raw_m16 = unsafe { bm_ptr.add(idx >> 3).cast::<u16>().read_unaligned() }.to_le();
        let m16 = usize::from(if INVERT { !raw_m16 } else { raw_m16 });
        unsafe {
            merge_cv_step16(
                out_ptr.add(idx),
                vcst128,
                v_base.add(vc),
                m16 & 0xFF,
                m16 >> 8,
            );
        }
        vc += _popcnt64(m16 as i64) as usize;
        idx += 16;
    }
    unsafe { merge_cst_side_tail_raw::<INVERT>(bm, idx, k, cst_sym, v_base, v_len, vc, out_ptr) }
}

/// Expands independent bitmap words into eight 32-byte groups per bulk iteration.
///
/// # Safety
/// AVX2 must be available; `bm` covers `k` bits and `out_ptr` holds `k` writable bytes.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn merge_cst_cst_avx2(
    bm: &[u8],
    k: usize,
    left_sym: u8,
    right_sym: u8,
    out_ptr: *mut u8,
) {
    let vleft = _mm256_set1_epi8(left_sym as i8);
    let vright = _mm256_set1_epi8(right_sym as i8);
    let shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bit_mask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128,
    );
    let bm_ptr = bm.as_ptr();
    let mut pos = 0usize;
    // Each bitmap byte is repeated across its eight output lanes.
    macro_rules! render {
        ($word:expr) => {{
            let m32 = $word;
            let bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(m32), shuf);
            let eq = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, bit_mask), bit_mask);
            _mm256_blendv_epi8(vleft, vright, eq)
        }};
    }
    // A 16-byte head aligns the bulk stores for the usual allocator alignment.
    // SAFETY: k >= 64 supplies four bitmap bytes and sixteen writable output bytes.
    if k >= 64 && (out_ptr as usize & 31) == 16 {
        let v = render!(unsafe { bm_ptr.cast::<u32>().read_unaligned() }.to_le() as i32);
        unsafe { _mm_storeu_si128(out_ptr.cast(), _mm256_castsi256_si128(v)) };
        pos = 16;
    }
    // Track bitmap bytes separately so all eight broadcasts have independent addresses.
    let mut bit_byte = pos / 8;
    macro_rules! word {
        ($group:literal) => {
            render!(
                unsafe {
                    bm_ptr
                        .add(bit_byte + 4 * $group)
                        .cast::<u32>()
                        .read_unaligned()
                }
                .to_le() as i32
            )
        };
    }
    // SAFETY: each bulk group consumes four bitmap bytes and writes 32 output bytes.
    while pos + 256 <= k {
        let v0 = word!(0);
        let v1 = word!(1);
        let v2 = word!(2);
        let v3 = word!(3);
        let v4 = word!(4);
        let v5 = word!(5);
        let v6 = word!(6);
        let v7 = word!(7);
        unsafe {
            _mm256_storeu_si256(out_ptr.add(pos).cast(), v0);
            _mm256_storeu_si256(out_ptr.add(pos + 32).cast(), v1);
            _mm256_storeu_si256(out_ptr.add(pos + 64).cast(), v2);
            _mm256_storeu_si256(out_ptr.add(pos + 96).cast(), v3);
            _mm256_storeu_si256(out_ptr.add(pos + 128).cast(), v4);
            _mm256_storeu_si256(out_ptr.add(pos + 160).cast(), v5);
            _mm256_storeu_si256(out_ptr.add(pos + 192).cast(), v6);
            _mm256_storeu_si256(out_ptr.add(pos + 224).cast(), v7);
        }
        pos += 256;
        bit_byte += 32;
    }
    // SAFETY: every complete remaining group fits both bitmap and output.
    while pos + 32 <= k {
        let v = word!(0);
        unsafe { _mm256_storeu_si256(out_ptr.add(pos).cast(), v) };
        pos += 32;
        bit_byte += 4;
    }
    // SAFETY: the two-byte tail bitmap and sixteen output bytes are in bounds.
    if pos + 16 <= k {
        let v = render!(i32::from(
            unsafe { bm_ptr.add(bit_byte).cast::<u16>().read_unaligned() }.to_le()
        ));
        unsafe { _mm_storeu_si128(out_ptr.add(pos).cast(), _mm256_castsi256_si128(v)) };
        pos += 16;
    }

    while pos < k {
        let mb = (bm[pos >> 3] >> (pos & 7)) & 1;
        unsafe { *out_ptr.add(pos) = if mb != 0 { right_sym } else { left_sym } };
        pos += 1;
    }
}

/// AVX2 `vpsrlvd` transpose D=2 flat unpack (`x86_flat.h:130-142`).
#[target_feature(enable = "avx2")]
pub(super) unsafe fn unpack_flat_d2_avx2(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out_ptr: *mut u8,
) {
    let c2s_vec = unsafe { _mm_loadl_epi64(c2s.as_ptr().cast()) };
    let shifts = _mm_setr_epi32(0, 2, 4, 6);
    let mask3 = _mm_set1_epi8(0x03);
    let transpose = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    let p_ptr = packed.as_ptr();
    let mut idx = 0usize;

    while idx + 16 <= len {
        let word = unsafe { p_ptr.add(idx >> 2).cast::<u32>().read_unaligned() }.to_le() as i32;
        let shifted = _mm_srlv_epi32(_mm_set1_epi32(word), shifts);
        let codes = _mm_and_si128(_mm_shuffle_epi8(shifted, transpose), mask3);
        unsafe { _mm_storeu_si128(out_ptr.add(idx).cast(), _mm_shuffle_epi8(c2s_vec, codes)) };
        idx += 16;
    }
    unsafe { unpack_flat_tail_scalar(2, idx, len, packed, c2s, out_ptr) };
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn unpack_flat_d4_avx2(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out_ptr: *mut u8,
) {
    let tab = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(c2s.as_ptr().cast()) });
    let m0f = _mm256_set1_epi8(0x0F);
    let p_ptr = packed.as_ptr();
    let mut idx = 0usize;

    while idx + 64 <= len {
        let vec = unsafe { _mm256_loadu_si256(p_ptr.add(idx >> 1).cast()) };
        let s_lo = _mm256_shuffle_epi8(tab, _mm256_and_si256(vec, m0f));
        let s_hi = _mm256_shuffle_epi8(tab, _mm256_and_si256(_mm256_srli_epi16::<4>(vec), m0f));
        let u_lo = _mm256_unpacklo_epi8(s_lo, s_hi);
        let u_hi = _mm256_unpackhi_epi8(s_lo, s_hi);
        unsafe {
            _mm256_storeu_si256(
                out_ptr.add(idx).cast(),
                _mm256_permute2x128_si256::<0x20>(u_lo, u_hi),
            );
            _mm256_storeu_si256(
                out_ptr.add(idx + 32).cast(),
                _mm256_permute2x128_si256::<0x31>(u_lo, u_hi),
            );
        }
        idx += 64;
    }
    unsafe { unpack_flat_tail_scalar(4, idx, len, packed, c2s, out_ptr) };
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn extract_16_codes_d3(vec: __m128i) -> __m128i {
    let shuf0 = _mm_setr_epi8(0, 1, 0, 1, 0, 1, 1, 2, 1, 2, 1, 2, 2, -128, 2, -128);
    let shuf1 = _mm_setr_epi8(3, 4, 3, 4, 3, 4, 4, 5, 4, 5, 4, 5, 5, -128, 5, -128);
    let mul = _mm_setr_epi16(
        1 << 13,
        1 << 10,
        1 << 7,
        1 << 12,
        1 << 9,
        1 << 6,
        1 << 11,
        1 << 8,
    );
    let lo = _mm_srli_epi16::<13>(_mm_mullo_epi16(_mm_shuffle_epi8(vec, shuf0), mul));
    let hi = _mm_srli_epi16::<13>(_mm_mullo_epi16(_mm_shuffle_epi8(vec, shuf1), mul));
    _mm_packus_epi16(lo, hi)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn extract_16_codes_d5(vec: __m128i) -> __m128i {
    let shuf0 = _mm_setr_epi8(0, 1, 0, 1, 1, 2, 1, 2, 2, 3, 3, 4, 3, 4, 4, -128);
    let shuf1 = _mm_setr_epi8(5, 6, 5, 6, 6, 7, 6, 7, 7, 8, 8, 9, 8, 9, 9, -128);
    let mul = _mm_setr_epi16(
        1 << 11,
        1 << 6,
        1 << 9,
        1 << 4,
        1 << 7,
        1 << 10,
        1 << 5,
        1 << 8,
    );
    let lo = _mm_srli_epi16::<11>(_mm_mullo_epi16(_mm_shuffle_epi8(vec, shuf0), mul));
    let hi = _mm_srli_epi16::<11>(_mm_mullo_epi16(_mm_shuffle_epi8(vec, shuf1), mul));
    _mm_packus_epi16(lo, hi)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn extract_16_codes_d6(vec: __m128i) -> __m128i {
    let shuf0 = _mm_setr_epi8(0, 1, 0, 1, 1, 2, 2, -128, 3, 4, 3, 4, 4, 5, 5, -128);
    let shuf1 = _mm_setr_epi8(6, 7, 6, 7, 7, 8, 8, -128, 9, 10, 9, 10, 10, 11, 11, -128);
    let mul = _mm_setr_epi16(
        1 << 10,
        1 << 4,
        1 << 6,
        1 << 8,
        1 << 10,
        1 << 4,
        1 << 6,
        1 << 8,
    );
    let lo = _mm_srli_epi16::<10>(_mm_mullo_epi16(_mm_shuffle_epi8(vec, shuf0), mul));
    let hi = _mm_srli_epi16::<10>(_mm_mullo_epi16(_mm_shuffle_epi8(vec, shuf1), mul));
    _mm_packus_epi16(lo, hi)
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn unpack_flat_d3_avx2(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out_ptr: *mut u8,
) {
    let tab = unsafe { _mm_loadu_si128(c2s.as_ptr().cast()) };
    let p_ptr = packed.as_ptr();
    let mut idx = 0usize;
    let mut byte_pos = 0usize;

    while idx + 16 <= len && byte_pos + 8 <= packed.len() {
        let vec = unsafe { _mm_loadl_epi64(p_ptr.add(byte_pos).cast()) };
        let codes = unsafe { extract_16_codes_d3(vec) };
        unsafe { _mm_storeu_si128(out_ptr.add(idx).cast(), _mm_shuffle_epi8(tab, codes)) };
        idx += 16;
        byte_pos += 6;
    }
    unsafe { unpack_flat_tail_scalar(3, idx, len, packed, c2s, out_ptr) };
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn unpack_flat_d5_avx2(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out_ptr: *mut u8,
) {
    let tab0 = unsafe { _mm_loadu_si128(c2s.as_ptr().cast()) };
    let tab1 = unsafe { _mm_loadu_si128(c2s.as_ptr().add(16).cast()) };
    let bit4 = _mm_set1_epi8(0x10);
    let bit7 = _mm_set1_epi8(i8::MIN);
    let p_ptr = packed.as_ptr();
    let mut idx = 0usize;
    let mut byte_pos = 0usize;

    while idx + 16 <= len && byte_pos + 16 <= packed.len() {
        let vec = unsafe { _mm_loadu_si128(p_ptr.add(byte_pos).cast()) };
        let codes = unsafe { extract_16_codes_d5(vec) };
        let hi_flag = _mm_slli_epi16::<3>(_mm_and_si128(codes, bit4));
        let idx0 = _mm_or_si128(codes, hi_flag);
        let idx1 = _mm_xor_si128(idx0, bit7);
        let syms = _mm_or_si128(_mm_shuffle_epi8(tab0, idx0), _mm_shuffle_epi8(tab1, idx1));
        unsafe { _mm_storeu_si128(out_ptr.add(idx).cast(), syms) };
        idx += 16;
        byte_pos += 10;
    }
    unsafe { unpack_flat_tail_scalar(5, idx, len, packed, c2s, out_ptr) };
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn unpack_flat_d6_avx2(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out_ptr: *mut u8,
) {
    let tab0 = unsafe { _mm_loadu_si128(c2s.as_ptr().cast()) };
    let tab1 = unsafe { _mm_loadu_si128(c2s.as_ptr().add(16).cast()) };
    let tab2 = unsafe { _mm_loadu_si128(c2s.as_ptr().add(32).cast()) };
    let tab3 = unsafe { _mm_loadu_si128(c2s.as_ptr().add(48).cast()) };
    let m0f = _mm_set1_epi8(0x0F);
    let m30 = _mm_set1_epi8(0x30);
    let bit7 = _mm_set1_epi8(i8::MIN);
    let q0 = _mm_setzero_si128();
    let q1 = _mm_set1_epi8(0x10);
    let q2 = _mm_set1_epi8(0x20);
    let q3 = _mm_set1_epi8(0x30);
    let p_ptr = packed.as_ptr();
    let mut idx = 0usize;
    let mut byte_pos = 0usize;

    while idx + 16 <= len && byte_pos + 16 <= packed.len() {
        let vec = unsafe { _mm_loadu_si128(p_ptr.add(byte_pos).cast()) };
        let codes = unsafe { extract_16_codes_d6(vec) };
        let lo4 = _mm_and_si128(codes, m0f);
        let qv = _mm_and_si128(codes, m30);
        let r0 = _mm_shuffle_epi8(
            tab0,
            _mm_or_si128(lo4, _mm_andnot_si128(_mm_cmpeq_epi8(qv, q0), bit7)),
        );
        let r1 = _mm_shuffle_epi8(
            tab1,
            _mm_or_si128(lo4, _mm_andnot_si128(_mm_cmpeq_epi8(qv, q1), bit7)),
        );
        let r2 = _mm_shuffle_epi8(
            tab2,
            _mm_or_si128(lo4, _mm_andnot_si128(_mm_cmpeq_epi8(qv, q2), bit7)),
        );
        let r3 = _mm_shuffle_epi8(
            tab3,
            _mm_or_si128(lo4, _mm_andnot_si128(_mm_cmpeq_epi8(qv, q3), bit7)),
        );
        let syms = _mm_or_si128(_mm_or_si128(r0, r1), _mm_or_si128(r2, r3));
        unsafe { _mm_storeu_si128(out_ptr.add(idx).cast(), syms) };
        idx += 16;
        byte_pos += 12;
    }
    unsafe { unpack_flat_tail_scalar(6, idx, len, packed, c2s, out_ptr) };
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn pack_64_bytes01_avx2(chunk64: &[u8]) -> u64 {
    let one = _mm256_set1_epi8(1);
    let ptr = chunk64.as_ptr();
    let v0 = unsafe { _mm256_loadu_si256(ptr.cast()) };
    let v1 = unsafe { _mm256_loadu_si256(ptr.add(32).cast()) };
    let m0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(v0, one), one)) as u32;
    let m1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(v1, one), one)) as u32;
    u64::from(m0) | (u64::from(m1) << 32)
}

/// Partition ranks, selecting the empty-side shortcut only for strongly sparse outputs.
/// Sampling chooses a loop implementation; every input rank is still compared exactly.
///
/// # Safety
/// AVX2 and POPCNT must be available. The input holds `len` ranks, `bm_out` holds `len.div_ceil(8)`
/// bytes, and each enabled output holds `len + 8` bytes. Only the left output may alias
/// the input, at the same starting address.
#[target_feature(enable = "avx2,popcnt")]
pub(super) unsafe fn partition_ranks_avx2<const EMIT_LEFT: bool, const EMIT_RIGHT: bool>(
    r_ptr: *const u8,
    len: usize,
    pivot_rank: u8,
    bm_out: &mut [u8],
    l_dst: *mut u8,
    r_dst: *mut u8,
) -> usize {
    // An unpredictable empty-chunk branch slows mixed data. Reject that loop after two
    // nonempty samples; otherwise allow one exceptional sample out of sixteen.
    if EMIT_LEFT != EMIT_RIGHT && len >= 2048 {
        let pivot = _mm_set1_epi8(pivot_rank as i8);
        let empty = if EMIT_LEFT { 0xFFFF } else { 0 };
        let mut misses = 0;
        for probe in 0..16 {
            let offset = ((len - 16) / 15) * probe;
            // SAFETY: `probe <= 15` implies `offset + 16 <= len`, before any output writes.
            let value = unsafe { _mm_loadu_si128(r_ptr.add(offset).cast()) };
            let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_min_epu8(value, pivot), pivot));
            if mask != empty {
                misses += 1;
                if misses > 1 {
                    return unsafe {
                        partition_ranks_avx2_inner::<EMIT_LEFT, EMIT_RIGHT, false>(
                            r_ptr, len, pivot_rank, bm_out, l_dst, r_dst,
                        )
                    };
                }
            }
        }
        return unsafe {
            partition_ranks_avx2_inner::<EMIT_LEFT, EMIT_RIGHT, true>(
                r_ptr, len, pivot_rank, bm_out, l_dst, r_dst,
            )
        };
    }
    unsafe {
        partition_ranks_avx2_inner::<EMIT_LEFT, EMIT_RIGHT, false>(
            r_ptr, len, pivot_rank, bm_out, l_dst, r_dst,
        )
    }
}
#[target_feature(enable = "avx2,popcnt")]
unsafe fn partition_ranks_avx2_inner<
    const EMIT_LEFT: bool,
    const EMIT_RIGHT: bool,
    const SKIP_EMPTY: bool,
>(
    r_ptr: *const u8,
    len: usize,
    pivot_rank: u8,
    bm_out: &mut [u8],
    l_dst: *mut u8,
    r_dst: *mut u8,
) -> usize {
    assert!(bm_out.len() >= len.div_ceil(8));
    let vpivot = _mm_set1_epi8(pivot_rank as i8);
    let mut lc = 0usize;
    let mut rc = 0usize;
    let mut idx = 0usize;

    if SKIP_EMPTY {
        let pivot256 = _mm256_set1_epi8(pivot_rank as i8);
        while idx + 64 <= len {
            // SAFETY: Both complete vectors are within the input and loaded before output.
            let (lo, hi) = unsafe {
                (
                    _mm256_loadu_si256(r_ptr.add(idx).cast()),
                    _mm256_loadu_si256(r_ptr.add(idx + 32).cast()),
                )
            };
            let m0 =
                _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_min_epu8(lo, pivot256), pivot256))
                    as u32;
            let m1 =
                _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_min_epu8(hi, pivot256), pivot256))
                    as u32;
            let mask = u64::from(m0) | (u64::from(m1) << 32);
            let empty = if EMIT_LEFT {
                mask == u64::MAX
            } else {
                mask == 0
            };
            if empty {
                // SAFETY: `idx + 64 <= len` and the upfront check bound all eight bitmap bytes.
                unsafe {
                    bm_out
                        .as_mut_ptr()
                        .add(idx / 8)
                        .cast::<u64>()
                        .write_unaligned(mask.to_le());
                }
                if EMIT_LEFT {
                    rc += 64;
                } else {
                    lc += 64;
                }
            } else {
                // Only enabled outputs may advance: a disabled output can be a dangling
                // empty-slice pointer. The ordinary loop handles every nonempty chunk exactly.
                let left = if EMIT_LEFT {
                    unsafe { l_dst.add(lc) }
                } else {
                    l_dst
                };
                let right = if EMIT_RIGHT {
                    unsafe { r_dst.add(rc) }
                } else {
                    r_dst
                };
                let k = unsafe {
                    partition_ranks_avx2_inner::<EMIT_LEFT, EMIT_RIGHT, false>(
                        r_ptr.add(idx),
                        64,
                        pivot_rank,
                        &mut bm_out[idx / 8..idx / 8 + 8],
                        left,
                        right,
                    )
                };
                rc += k;
                lc += 64 - k;
            }
            idx += 64;
        }
    }
    let bm_ptr = bm_out.as_mut_ptr();
    // One AVX2 shuffle packs both 16-byte lanes using the existing P16REV tables.
    // Each complete 32-byte input load precedes either child output. Each lane's
    // 16-byte store ends within the input consumed, preserving left in-place compaction.
    {
        let vpivot256 = _mm256_set1_epi8(pivot_rank as i8);
        let rev16 = _mm256_setr_epi8(
            15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8, 7,
            6, 5, 4, 3, 2, 1, 0,
        );
        // Load four complete inputs before writing either child. Independent masks
        // overlap the table-load latency; cursors retain their original stable order.
        macro_rules! store_group {
            ($values:ident, $mask:ident, $offset:expr, $left:expr, $right:expr) => {{
                let values = $values;
                let m = $mask;
                let idx = $offset;
                let lc = $left;
                let rc = $right;
                bm_out
                    .as_mut_ptr()
                    .add(idx / 8)
                    .cast::<u32>()
                    .write_unaligned(m.to_le());
                if EMIT_LEFT || EMIT_RIGHT {
                    let m0 = (m & 0xFF) as usize;
                    let m1 = ((m >> 8) & 0xFF) as usize;
                    let m2 = ((m >> 16) & 0xFF) as usize;
                    let m3 = (m >> 24) as usize;
                    let low = (m & 0xFFFF).count_ones() as usize;
                    let c0 = _mm_or_si128(
                        _mm_load_si128(P16REV_TABA.0[m0].as_ptr().cast()),
                        _mm_loadu_si128(
                            P16REV_TABB0.0[m1]
                                .as_ptr()
                                .add(m0.count_ones() as usize)
                                .cast(),
                        ),
                    );
                    let c1 = _mm_or_si128(
                        _mm_load_si128(P16REV_TABA.0[m2].as_ptr().cast()),
                        _mm_loadu_si128(
                            P16REV_TABB0.0[m3]
                                .as_ptr()
                                .add(m2.count_ones() as usize)
                                .cast(),
                        ),
                    );
                    let indices = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(c0), c1);
                    let packed = _mm256_shuffle_epi8(values, indices);
                    if EMIT_LEFT {
                        _mm_storeu_si128(l_dst.add(lc).cast(), _mm256_castsi256_si128(packed));
                        _mm_storeu_si128(
                            l_dst.add(lc + (16 - low)).cast(),
                            _mm256_extracti128_si256::<1>(packed),
                        );
                    }
                    if EMIT_RIGHT {
                        let rev = _mm256_shuffle_epi8(packed, rev16);
                        _mm_storeu_si128(r_dst.add(rc).cast(), _mm256_castsi256_si128(rev));
                        _mm_storeu_si128(
                            r_dst.add(rc + low).cast(),
                            _mm256_extracti128_si256::<1>(rev),
                        );
                    }
                }
            }};
        }
        while idx + 128 <= len {
            // SAFETY: All four vectors are in bounds and loaded before any possibly
            // aliasing left output store. Every store has the original eight-byte slack.
            unsafe {
                let values_0 = _mm256_loadu_si256(r_ptr.add(idx).cast());
                let values_1 = _mm256_loadu_si256(r_ptr.add(idx + 32).cast());
                let values_2 = _mm256_loadu_si256(r_ptr.add(idx + 64).cast());
                let values_3 = _mm256_loadu_si256(r_ptr.add(idx + 96).cast());
                let m_0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
                    _mm256_min_epu8(values_0, vpivot256),
                    vpivot256,
                )) as u32;
                let pc_0 = m_0.count_ones() as usize;
                let m_1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
                    _mm256_min_epu8(values_1, vpivot256),
                    vpivot256,
                )) as u32;
                let pc_1 = m_1.count_ones() as usize;
                let m_2 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
                    _mm256_min_epu8(values_2, vpivot256),
                    vpivot256,
                )) as u32;
                let pc_2 = m_2.count_ones() as usize;
                let m_3 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
                    _mm256_min_epu8(values_3, vpivot256),
                    vpivot256,
                )) as u32;
                let pc_3 = m_3.count_ones() as usize;
                store_group!(values_0, m_0, idx, lc, rc);
                rc += pc_0;
                lc += 32 - pc_0;
                store_group!(values_1, m_1, idx + 32, lc, rc);
                rc += pc_1;
                lc += 32 - pc_1;
                store_group!(values_2, m_2, idx + 64, lc, rc);
                rc += pc_2;
                lc += 32 - pc_2;
                store_group!(values_3, m_3, idx + 96, lc, rc);
                rc += pc_3;
                lc += 32 - pc_3;
            }
            idx += 128;
        }
        while idx + 32 <= len {
            unsafe {
                let values = _mm256_loadu_si256(r_ptr.add(idx).cast());
                let m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
                    _mm256_min_epu8(values, vpivot256),
                    vpivot256,
                )) as u32;
                bm_out
                    .as_mut_ptr()
                    .add(idx / 8)
                    .cast::<u32>()
                    .write_unaligned(m.to_le());
                let pc = m.count_ones() as usize;
                if EMIT_LEFT || EMIT_RIGHT {
                    let m0 = (m & 0xFF) as usize;
                    let m1 = ((m >> 8) & 0xFF) as usize;
                    let m2 = ((m >> 16) & 0xFF) as usize;
                    let m3 = (m >> 24) as usize;
                    let low = (m & 0xFFFF).count_ones() as usize;
                    let c0 = _mm_or_si128(
                        _mm_load_si128(P16REV_TABA.0[m0].as_ptr().cast()),
                        _mm_loadu_si128(
                            P16REV_TABB0.0[m1]
                                .as_ptr()
                                .add(m0.count_ones() as usize)
                                .cast(),
                        ),
                    );
                    let c1 = _mm_or_si128(
                        _mm_load_si128(P16REV_TABA.0[m2].as_ptr().cast()),
                        _mm_loadu_si128(
                            P16REV_TABB0.0[m3]
                                .as_ptr()
                                .add(m2.count_ones() as usize)
                                .cast(),
                        ),
                    );
                    let indices = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(c0), c1);
                    let packed = _mm256_shuffle_epi8(values, indices);
                    if EMIT_LEFT {
                        _mm_storeu_si128(l_dst.add(lc).cast(), _mm256_castsi256_si128(packed));
                        _mm_storeu_si128(
                            l_dst.add(lc + (16 - low)).cast(),
                            _mm256_extracti128_si256::<1>(packed),
                        );
                    }
                    if EMIT_RIGHT {
                        let rev = _mm256_shuffle_epi8(packed, rev16);
                        _mm_storeu_si128(r_dst.add(rc).cast(), _mm256_castsi256_si128(rev));
                        _mm_storeu_si128(
                            r_dst.add(rc + low).cast(),
                            _mm256_extracti128_si256::<1>(rev),
                        );
                    }
                }
                rc += pc;
                lc += 32 - pc;
            }
            idx += 32;
        }
    }
    while idx + 16 <= len {
        let vec = unsafe { _mm_loadu_si128(r_ptr.add(idx).cast()) };
        // Unsigned `vec >= vpivot` iff `min_epu8(vec, vpivot) == vpivot`.
        let cmp = _mm_cmpeq_epi8(_mm_min_epu8(vec, vpivot), vpivot);
        let m16 = _mm_movemask_epi8(cmp) as u32;
        let m0 = (m16 & 0xFF) as usize;
        let m1 = ((m16 >> 8) & 0xFF) as usize;
        // SAFETY: `idx + 16 <= len` and the upfront bitmap check bound this two-byte store.
        unsafe {
            bm_ptr
                .add(idx >> 3)
                .cast::<u16>()
                .write_unaligned((m16 as u16).to_le());
        };
        if SKIP_EMPTY && !EMIT_LEFT && EMIT_RIGHT && m16 == 0 {
            lc += 16;
            idx += 16;
            continue;
        }
        if SKIP_EMPTY && EMIT_LEFT && !EMIT_RIGHT && m16 == 0xFFFF {
            rc += 16;
            idx += 16;
            continue;
        }

        if EMIT_LEFT {
            let l_shuf0 = unsafe { _mm_loadl_epi64(COMPRESS_LEFT_TAB.0[m0].as_ptr().cast()) };
            unsafe { _mm_storel_epi64(l_dst.add(lc).cast(), _mm_shuffle_epi8(vec, l_shuf0)) };
        }
        if EMIT_RIGHT {
            let r_shuf0 = unsafe { _mm_loadl_epi64(COMPRESS_RIGHT_TAB.0[m0].as_ptr().cast()) };
            unsafe { _mm_storel_epi64(r_dst.add(rc).cast(), _mm_shuffle_epi8(vec, r_shuf0)) };
        }
        let pop0 = usize::from(POPCNT8[m0]);
        lc += 8 - pop0;
        rc += pop0;

        if EMIT_LEFT || EMIT_RIGHT {
            let vhi = _mm_srli_si128::<8>(vec);
            if EMIT_LEFT {
                let l_shuf1 = unsafe { _mm_loadl_epi64(COMPRESS_LEFT_TAB.0[m1].as_ptr().cast()) };
                unsafe { _mm_storel_epi64(l_dst.add(lc).cast(), _mm_shuffle_epi8(vhi, l_shuf1)) };
            }
            if EMIT_RIGHT {
                let r_shuf1 = unsafe { _mm_loadl_epi64(COMPRESS_RIGHT_TAB.0[m1].as_ptr().cast()) };
                unsafe { _mm_storel_epi64(r_dst.add(rc).cast(), _mm_shuffle_epi8(vhi, r_shuf1)) };
            }
        }
        let pop1 = usize::from(POPCNT8[m1]);
        lc += 8 - pop1;
        rc += pop1;

        idx += 16;
    }

    if idx < len {
        bm_out[idx >> 3..len.div_ceil(8)].fill(0);
        while idx < len {
            let rank = unsafe { *r_ptr.add(idx) };
            if rank >= pivot_rank {
                bm_out[idx >> 3] |= 1u8 << (idx & 7);
                if EMIT_RIGHT {
                    unsafe { *r_dst.add(rc) = rank };
                }
                rc += 1;
            } else {
                if EMIT_LEFT {
                    unsafe { *l_dst.add(lc) = rank };
                }
                lc += 1;
            }
            idx += 1;
        }
    }
    rc
}

/// AVX2 `vpmaddubsw` + `vpmaddwd` flat packer (`avx2_pack.h:60-93`).
#[target_feature(enable = "avx2")]
pub(super) unsafe fn pack_flat_codes_avx2(
    depth: u8,
    ranks: &[u8],
    base_rank: u8,
    out_ptr: *mut u8,
    total_bytes: usize,
) -> usize {
    let len = ranks.len();
    let r_ptr = ranks.as_ptr();
    let vbase = _mm256_set1_epi8(base_rank as i8);
    let vmask = _mm256_set1_epi8(((1u8 << depth) - 1) as i8);
    let mut idx = 0usize;

    match depth {
        2 | 3 | 5 | 6 | 7 => {
            let d_u32 = u32::from(depth);
            let d_usize = usize::from(depth);
            let c0 = _mm256_set1_epi16(((1i16 << d_u32) << 8) | 1);
            let c1 = _mm256_set1_epi32(((1i32 << (2 * d_u32)) << 16) | 1);
            let c3 = _mm256_set1_epi64x((1i64 << (4 * d_u32)) - 1);
            let compact = match depth {
                2 => _mm256_setr_epi8(
                    0, 1, 8, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 8, 9, -1, -1,
                    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                ),
                3 => _mm256_setr_epi8(
                    0, 1, 2, 8, 9, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 2, 8, 9, 10,
                    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                ),
                5 => _mm256_setr_epi8(
                    0, 1, 2, 3, 4, 8, 9, 10, 11, 12, -1, -1, -1, -1, -1, -1, 0, 1, 2, 3, 4, 8, 9,
                    10, 11, 12, -1, -1, -1, -1, -1, -1,
                ),
                6 => _mm256_setr_epi8(
                    0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, -1, -1, -1, -1, 0, 1, 2, 3, 4, 5, 8, 9,
                    10, 11, 12, 13, -1, -1, -1, -1,
                ),
                _ => _mm256_setr_epi8(
                    0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, -1, -1, 0, 1, 2, 3, 4, 5, 6, 8,
                    9, 10, 11, 12, 13, 14, -1, -1,
                ),
            };
            while idx + 32 <= len && ((idx * d_usize) >> 3) + 2 * d_usize + 16 <= total_bytes {
                let cb = _mm256_and_si256(
                    _mm256_sub_epi8(unsafe { _mm256_loadu_si256(r_ptr.add(idx).cast()) }, vbase),
                    vmask,
                );
                let mut val = _mm256_maddubs_epi16(c0, cb);
                val = _mm256_madd_epi16(val, c1);
                let shifted = match depth {
                    2 => _mm256_srli_epi64::<24>(val),
                    3 => _mm256_srli_epi64::<20>(val),
                    5 => _mm256_srli_epi64::<12>(val),
                    6 => _mm256_srli_epi64::<8>(val),
                    _ => _mm256_srli_epi64::<4>(val),
                };
                val = _mm256_or_si256(_mm256_and_si256(val, c3), _mm256_andnot_si256(c3, shifted));
                let out_y = _mm256_shuffle_epi8(val, compact);
                let outpos = (idx * d_usize) >> 3;
                unsafe {
                    _mm_storeu_si128(out_ptr.add(outpos).cast(), _mm256_castsi256_si128(out_y));
                    _mm_storeu_si128(
                        out_ptr.add(outpos + 2 * d_usize).cast(),
                        _mm256_extracti128_si256::<1>(out_y),
                    );
                }
                idx += 32;
            }
        }
        4 => {
            let c0 = _mm256_set1_epi16((16 << 8) | 1);
            let compact = _mm256_setr_epi8(
                0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1, 0, 2, 4, 6, 8, 10, 12,
                14, -1, -1, -1, -1, -1, -1, -1, -1,
            );
            while idx + 32 <= len {
                let cb = _mm256_and_si256(
                    _mm256_sub_epi8(unsafe { _mm256_loadu_si256(r_ptr.add(idx).cast()) }, vbase),
                    vmask,
                );
                let packed = _mm256_shuffle_epi8(_mm256_maddubs_epi16(c0, cb), compact);
                let outpos = idx >> 1;
                unsafe {
                    _mm_storel_epi64(out_ptr.add(outpos).cast(), _mm256_castsi256_si128(packed));
                    _mm_storel_epi64(
                        out_ptr.add(outpos + 8).cast(),
                        _mm256_extracti128_si256::<1>(packed),
                    );
                }
                idx += 32;
            }
        }
        _ => {}
    }
    idx
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn pair_128_to_256(lo: __m128i, hi: __m128i) -> __m256i {
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn map256_d5(v: __m256i, t0: __m256i, t1: __m256i) -> __m256i {
    _mm256_blendv_epi8(
        _mm256_shuffle_epi8(t0, v),
        _mm256_shuffle_epi8(t1, v),
        _mm256_slli_epi16::<3>(v),
    )
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn map256_d6(v: __m256i, t: &[__m256i; 4]) -> __m256i {
    let s3 = _mm256_slli_epi16::<3>(v);
    let lo = _mm256_blendv_epi8(
        _mm256_shuffle_epi8(t[0], v),
        _mm256_shuffle_epi8(t[1], v),
        s3,
    );
    let hi = _mm256_blendv_epi8(
        _mm256_shuffle_epi8(t[2], v),
        _mm256_shuffle_epi8(t[3], v),
        s3,
    );
    _mm256_blendv_epi8(lo, hi, _mm256_slli_epi16::<2>(v))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn map256_d7(v: __m256i, t: &[__m256i; 8]) -> __m256i {
    let s3 = _mm256_slli_epi16::<3>(v);
    let s2 = _mm256_slli_epi16::<2>(v);
    let q0 = _mm256_blendv_epi8(
        _mm256_blendv_epi8(
            _mm256_shuffle_epi8(t[0], v),
            _mm256_shuffle_epi8(t[1], v),
            s3,
        ),
        _mm256_blendv_epi8(
            _mm256_shuffle_epi8(t[2], v),
            _mm256_shuffle_epi8(t[3], v),
            s3,
        ),
        s2,
    );
    let q1 = _mm256_blendv_epi8(
        _mm256_blendv_epi8(
            _mm256_shuffle_epi8(t[4], v),
            _mm256_shuffle_epi8(t[5], v),
            s3,
        ),
        _mm256_blendv_epi8(
            _mm256_shuffle_epi8(t[6], v),
            _mm256_shuffle_epi8(t[7], v),
            s3,
        ),
        s2,
    );
    _mm256_blendv_epi8(q0, q1, _mm256_slli_epi16::<1>(v))
}

/// Fused AVX2 decode of 128-value (`16`-lane) vertical flat blocks (`d in 2..=7`).
///
/// Pairs consecutive 16-byte step vectors into 256-bit registers so `vpshufb` + `vpblendvb`
/// table lookups and 32-byte output stores run at full 32-lane width (`x86_vertical.h`).
///
/// # Safety
/// The CPU must support `AVX2`, `n_v` must be a multiple of `128`,
/// `packed.len() >= (n_v * d) >> 3`, and `dst` must be valid for `n_v` byte writes.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn vert_merge_avx2(
    d: u8,
    n_v: usize,
    packed: &[u8],
    c2s: &[u8; 256],
    dst: *mut u8,
) {
    let bm = packed.as_ptr();
    let cp = c2s.as_ptr();
    let blocks = n_v >> 7;

    match d {
        2 => {
            let t0 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.cast()) });
            let m03 = _mm256_set1_epi8(0x03);
            for b in 0..blocks {
                let r01 = unsafe { _mm256_loadu_si256(bm.add(b * 32).cast()) };
                let o = unsafe { dst.add(b << 7) };
                let s04 = _mm256_shuffle_epi8(t0, _mm256_and_si256(r01, m03));
                let s15 =
                    _mm256_shuffle_epi8(t0, _mm256_and_si256(_mm256_srli_epi16::<2>(r01), m03));
                let s26 =
                    _mm256_shuffle_epi8(t0, _mm256_and_si256(_mm256_srli_epi16::<4>(r01), m03));
                let s37 =
                    _mm256_shuffle_epi8(t0, _mm256_and_si256(_mm256_srli_epi16::<6>(r01), m03));
                unsafe {
                    _mm256_storeu_si256(o.cast(), _mm256_permute2x128_si256::<0x20>(s04, s15));
                    _mm256_storeu_si256(
                        o.add(32).cast(),
                        _mm256_permute2x128_si256::<0x20>(s26, s37),
                    );
                    _mm256_storeu_si256(
                        o.add(64).cast(),
                        _mm256_permute2x128_si256::<0x31>(s04, s15),
                    );
                    _mm256_storeu_si256(
                        o.add(96).cast(),
                        _mm256_permute2x128_si256::<0x31>(s26, s37),
                    );
                }
            }
        }
        3 => {
            let t0 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.cast()) });
            let m07 = _mm_set1_epi8(0x07);
            let m03 = _mm_set1_epi8(0x03);
            let m04 = _mm_set1_epi8(0x04);
            let m01 = _mm_set1_epi8(0x01);
            let m06 = _mm_set1_epi8(0x06);
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 48) };
                let o = unsafe { dst.add(b << 7) };
                let r0 = unsafe { _mm_loadu_si128(blk.cast()) };
                let r1 = unsafe { _mm_loadu_si128(blk.add(16).cast()) };
                let r2 = unsafe { _mm_loadu_si128(blk.add(32).cast()) };
                let c0 = _mm_and_si128(r0, m07);
                let c1 = _mm_and_si128(_mm_srli_epi16::<3>(r0), m07);
                let c2 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<6>(r0), m03),
                    _mm_and_si128(_mm_slli_epi16::<2>(r1), m04),
                );
                let c3 = _mm_and_si128(_mm_srli_epi16::<1>(r1), m07);
                let c4 = _mm_and_si128(_mm_srli_epi16::<4>(r1), m07);
                let c5 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<7>(r1), m01),
                    _mm_and_si128(_mm_slli_epi16::<1>(r2), m06),
                );
                let c6 = _mm_and_si128(_mm_srli_epi16::<2>(r2), m07);
                let c7 = _mm_and_si128(_mm_srli_epi16::<5>(r2), m07);
                unsafe {
                    _mm256_storeu_si256(o.cast(), _mm256_shuffle_epi8(t0, pair_128_to_256(c0, c1)));
                    _mm256_storeu_si256(
                        o.add(32).cast(),
                        _mm256_shuffle_epi8(t0, pair_128_to_256(c2, c3)),
                    );
                    _mm256_storeu_si256(
                        o.add(64).cast(),
                        _mm256_shuffle_epi8(t0, pair_128_to_256(c4, c5)),
                    );
                    _mm256_storeu_si256(
                        o.add(96).cast(),
                        _mm256_shuffle_epi8(t0, pair_128_to_256(c6, c7)),
                    );
                }
            }
        }
        4 => {
            let t0 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.cast()) });
            let m0f = _mm256_set1_epi8(0x0F);
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 64) };
                let o = unsafe { dst.add(b << 7) };
                let r01 = unsafe { _mm256_loadu_si256(blk.cast()) };
                let r23 = unsafe { _mm256_loadu_si256(blk.add(32).cast()) };
                let s02 = _mm256_shuffle_epi8(t0, _mm256_and_si256(r01, m0f));
                let s13 =
                    _mm256_shuffle_epi8(t0, _mm256_and_si256(_mm256_srli_epi16::<4>(r01), m0f));
                let s46 = _mm256_shuffle_epi8(t0, _mm256_and_si256(r23, m0f));
                let s57 =
                    _mm256_shuffle_epi8(t0, _mm256_and_si256(_mm256_srli_epi16::<4>(r23), m0f));
                unsafe {
                    _mm256_storeu_si256(o.cast(), _mm256_permute2x128_si256::<0x20>(s02, s13));
                    _mm256_storeu_si256(
                        o.add(32).cast(),
                        _mm256_permute2x128_si256::<0x31>(s02, s13),
                    );
                    _mm256_storeu_si256(
                        o.add(64).cast(),
                        _mm256_permute2x128_si256::<0x20>(s46, s57),
                    );
                    _mm256_storeu_si256(
                        o.add(96).cast(),
                        _mm256_permute2x128_si256::<0x31>(s46, s57),
                    );
                }
            }
        }
        5 => {
            let t0 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.cast()) });
            let t1 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.add(16).cast()) });
            let m1f = _mm_set1_epi8(0x1F);
            let m07 = _mm_set1_epi8(0x07);
            let m18 = _mm_set1_epi8(0x18);
            let m01 = _mm_set1_epi8(0x01);
            let m1e = _mm_set1_epi8(0x1E);
            let m0f = _mm_set1_epi8(0x0F);
            let m10 = _mm_set1_epi8(0x10);
            let m03 = _mm_set1_epi8(0x03);
            let m1c = _mm_set1_epi8(0x1C);
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 80) };
                let o = unsafe { dst.add(b << 7) };
                let r0 = unsafe { _mm_loadu_si128(blk.cast()) };
                let r1 = unsafe { _mm_loadu_si128(blk.add(16).cast()) };
                let r2 = unsafe { _mm_loadu_si128(blk.add(32).cast()) };
                let r3 = unsafe { _mm_loadu_si128(blk.add(48).cast()) };
                let r4 = unsafe { _mm_loadu_si128(blk.add(64).cast()) };
                let c0 = _mm_and_si128(r0, m1f);
                let c1 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<5>(r0), m07),
                    _mm_and_si128(_mm_slli_epi16::<3>(r1), m18),
                );
                let c2 = _mm_and_si128(_mm_srli_epi16::<2>(r1), m1f);
                let c3 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<7>(r1), m01),
                    _mm_and_si128(_mm_slli_epi16::<1>(r2), m1e),
                );
                let c4 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<4>(r2), m0f),
                    _mm_and_si128(_mm_slli_epi16::<4>(r3), m10),
                );
                let c5 = _mm_and_si128(_mm_srli_epi16::<1>(r3), m1f);
                let c6 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<6>(r3), m03),
                    _mm_and_si128(_mm_slli_epi16::<2>(r4), m1c),
                );
                let c7 = _mm_and_si128(_mm_srli_epi16::<3>(r4), m1f);
                unsafe {
                    _mm256_storeu_si256(o.cast(), map256_d5(pair_128_to_256(c0, c1), t0, t1));
                    _mm256_storeu_si256(
                        o.add(32).cast(),
                        map256_d5(pair_128_to_256(c2, c3), t0, t1),
                    );
                    _mm256_storeu_si256(
                        o.add(64).cast(),
                        map256_d5(pair_128_to_256(c4, c5), t0, t1),
                    );
                    _mm256_storeu_si256(
                        o.add(96).cast(),
                        map256_d5(pair_128_to_256(c6, c7), t0, t1),
                    );
                }
            }
        }
        6 => {
            let t = [
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.cast()) }),
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.add(16).cast()) }),
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.add(32).cast()) }),
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.add(48).cast()) }),
            ];
            let m3f = _mm_set1_epi8(0x3F);
            let m03 = _mm_set1_epi8(0x03);
            let m3c = _mm_set1_epi8(0x3C);
            let m0f = _mm_set1_epi8(0x0F);
            let m30 = _mm_set1_epi8(0x30);
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 96) };
                let o = unsafe { dst.add(b << 7) };
                let r0 = unsafe { _mm_loadu_si128(blk.cast()) };
                let r1 = unsafe { _mm_loadu_si128(blk.add(16).cast()) };
                let r2 = unsafe { _mm_loadu_si128(blk.add(32).cast()) };
                let r3 = unsafe { _mm_loadu_si128(blk.add(48).cast()) };
                let r4 = unsafe { _mm_loadu_si128(blk.add(64).cast()) };
                let r5 = unsafe { _mm_loadu_si128(blk.add(80).cast()) };
                let c0 = _mm_and_si128(r0, m3f);
                let c1 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<6>(r0), m03),
                    _mm_and_si128(_mm_slli_epi16::<2>(r1), m3c),
                );
                let c2 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<4>(r1), m0f),
                    _mm_and_si128(_mm_slli_epi16::<4>(r2), m30),
                );
                let c3 = _mm_and_si128(_mm_srli_epi16::<2>(r2), m3f);
                let c4 = _mm_and_si128(r3, m3f);
                let c5 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<6>(r3), m03),
                    _mm_and_si128(_mm_slli_epi16::<2>(r4), m3c),
                );
                let c6 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<4>(r4), m0f),
                    _mm_and_si128(_mm_slli_epi16::<4>(r5), m30),
                );
                let c7 = _mm_and_si128(_mm_srli_epi16::<2>(r5), m3f);
                unsafe {
                    _mm256_storeu_si256(o.cast(), map256_d6(pair_128_to_256(c0, c1), &t));
                    _mm256_storeu_si256(o.add(32).cast(), map256_d6(pair_128_to_256(c2, c3), &t));
                    _mm256_storeu_si256(o.add(64).cast(), map256_d6(pair_128_to_256(c4, c5), &t));
                    _mm256_storeu_si256(o.add(96).cast(), map256_d6(pair_128_to_256(c6, c7), &t));
                }
            }
        }
        _ => {
            let t = [
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.cast()) }),
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.add(16).cast()) }),
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.add(32).cast()) }),
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.add(48).cast()) }),
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.add(64).cast()) }),
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.add(80).cast()) }),
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.add(96).cast()) }),
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.add(112).cast()) }),
            ];
            let m7f = _mm_set1_epi8(0x7F);
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 112) };
                let o = unsafe { dst.add(b << 7) };
                let r0 = unsafe { _mm_loadu_si128(blk.cast()) };
                let r1 = unsafe { _mm_loadu_si128(blk.add(16).cast()) };
                let r2 = unsafe { _mm_loadu_si128(blk.add(32).cast()) };
                let r3 = unsafe { _mm_loadu_si128(blk.add(48).cast()) };
                let r4 = unsafe { _mm_loadu_si128(blk.add(64).cast()) };
                let r5 = unsafe { _mm_loadu_si128(blk.add(80).cast()) };
                let r6 = unsafe { _mm_loadu_si128(blk.add(96).cast()) };
                let c0 = _mm_and_si128(r0, m7f);
                let c1 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<7>(r0), _mm_set1_epi8(0x01)),
                    _mm_and_si128(_mm_slli_epi16::<1>(r1), _mm_set1_epi8(0x7E)),
                );
                let c2 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<6>(r1), _mm_set1_epi8(0x03)),
                    _mm_and_si128(_mm_slli_epi16::<2>(r2), _mm_set1_epi8(0x7C)),
                );
                let c3 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<5>(r2), _mm_set1_epi8(0x07)),
                    _mm_and_si128(_mm_slli_epi16::<3>(r3), _mm_set1_epi8(0x78)),
                );
                let c4 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<4>(r3), _mm_set1_epi8(0x0F)),
                    _mm_and_si128(_mm_slli_epi16::<4>(r4), _mm_set1_epi8(0x70)),
                );
                let c5 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<3>(r4), _mm_set1_epi8(0x1F)),
                    _mm_and_si128(_mm_slli_epi16::<5>(r5), _mm_set1_epi8(0x60)),
                );
                let c6 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<2>(r5), _mm_set1_epi8(0x3F)),
                    _mm_and_si128(_mm_slli_epi16::<6>(r6), _mm_set1_epi8(0x40)),
                );
                let c7 = _mm_and_si128(_mm_srli_epi16::<1>(r6), m7f);
                unsafe {
                    _mm256_storeu_si256(o.cast(), map256_d7(pair_128_to_256(c0, c1), &t));
                    _mm256_storeu_si256(o.add(32).cast(), map256_d7(pair_128_to_256(c2, c3), &t));
                    _mm256_storeu_si256(o.add(64).cast(), map256_d7(pair_128_to_256(c4, c5), &t));
                    _mm256_storeu_si256(o.add(96).cast(), map256_d7(pair_128_to_256(c6, c7), &t));
                }
            }
        }
    }
}

/// Fused AVX2 decode of 512-value (`64`-lane) vertical flat blocks (`d in 2..=7`), processing
/// two 32-lane half-rows per block (`vert512_merge_ymm` in `x86_vertical.h:700-1200`).
///
/// # Safety
/// The CPU must support `AVX2`, `n_v` must be a multiple of `512`,
/// `packed.len() >= (n_v * d) >> 3`, and `dst` must be valid for `n_v` byte writes.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn vert512_merge_avx2(
    d: u8,
    n_v: usize,
    packed: &[u8],
    c2s: &[u8; 256],
    dst: *mut u8,
) {
    let bm = packed.as_ptr();
    let cp = c2s.as_ptr();
    let blocks = n_v >> 9;

    match d {
        2 => {
            let t0 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.cast()) });
            let m03 = _mm256_set1_epi8(0x03);
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 128) };
                let o = unsafe { dst.add(b << 9) };
                for h in 0..2usize {
                    let bh = unsafe { blk.add(32 * h) };
                    let oh = unsafe { o.add(32 * h) };
                    let r0 = unsafe { _mm256_loadu_si256(bh.cast()) };
                    let r1 = unsafe { _mm256_loadu_si256(bh.add(64).cast()) };
                    unsafe {
                        _mm256_storeu_si256(
                            oh.cast(),
                            _mm256_shuffle_epi8(t0, _mm256_and_si256(r0, m03)),
                        );
                        _mm256_storeu_si256(
                            oh.add(64).cast(),
                            _mm256_shuffle_epi8(
                                t0,
                                _mm256_and_si256(_mm256_srli_epi16::<2>(r0), m03),
                            ),
                        );
                        _mm256_storeu_si256(
                            oh.add(128).cast(),
                            _mm256_shuffle_epi8(
                                t0,
                                _mm256_and_si256(_mm256_srli_epi16::<4>(r0), m03),
                            ),
                        );
                        _mm256_storeu_si256(
                            oh.add(192).cast(),
                            _mm256_shuffle_epi8(
                                t0,
                                _mm256_and_si256(_mm256_srli_epi16::<6>(r0), m03),
                            ),
                        );
                        _mm256_storeu_si256(
                            oh.add(256).cast(),
                            _mm256_shuffle_epi8(t0, _mm256_and_si256(r1, m03)),
                        );
                        _mm256_storeu_si256(
                            oh.add(320).cast(),
                            _mm256_shuffle_epi8(
                                t0,
                                _mm256_and_si256(_mm256_srli_epi16::<2>(r1), m03),
                            ),
                        );
                        _mm256_storeu_si256(
                            oh.add(384).cast(),
                            _mm256_shuffle_epi8(
                                t0,
                                _mm256_and_si256(_mm256_srli_epi16::<4>(r1), m03),
                            ),
                        );
                        _mm256_storeu_si256(
                            oh.add(448).cast(),
                            _mm256_shuffle_epi8(
                                t0,
                                _mm256_and_si256(_mm256_srli_epi16::<6>(r1), m03),
                            ),
                        );
                    }
                }
            }
        }
        3 => {
            let t0 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.cast()) });
            let m07 = _mm256_set1_epi8(0x07);
            let m03 = _mm256_set1_epi8(0x03);
            let m04 = _mm256_set1_epi8(0x04);
            let m01 = _mm256_set1_epi8(0x01);
            let m06 = _mm256_set1_epi8(0x06);
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 192) };
                let o = unsafe { dst.add(b << 9) };
                for h in 0..2usize {
                    let bh = unsafe { blk.add(32 * h) };
                    let oh = unsafe { o.add(32 * h) };
                    let r0 = unsafe { _mm256_loadu_si256(bh.cast()) };
                    let r1 = unsafe { _mm256_loadu_si256(bh.add(64).cast()) };
                    let r2 = unsafe { _mm256_loadu_si256(bh.add(128).cast()) };
                    let v2 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<6>(r0), m03),
                        _mm256_and_si256(_mm256_slli_epi16::<2>(r1), m04),
                    );
                    let v5 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<7>(r1), m01),
                        _mm256_and_si256(_mm256_slli_epi16::<1>(r2), m06),
                    );
                    unsafe {
                        _mm256_storeu_si256(
                            oh.cast(),
                            _mm256_shuffle_epi8(t0, _mm256_and_si256(r0, m07)),
                        );
                        _mm256_storeu_si256(
                            oh.add(64).cast(),
                            _mm256_shuffle_epi8(
                                t0,
                                _mm256_and_si256(_mm256_srli_epi16::<3>(r0), m07),
                            ),
                        );
                        _mm256_storeu_si256(oh.add(128).cast(), _mm256_shuffle_epi8(t0, v2));
                        _mm256_storeu_si256(
                            oh.add(192).cast(),
                            _mm256_shuffle_epi8(
                                t0,
                                _mm256_and_si256(_mm256_srli_epi16::<1>(r1), m07),
                            ),
                        );
                        _mm256_storeu_si256(
                            oh.add(256).cast(),
                            _mm256_shuffle_epi8(
                                t0,
                                _mm256_and_si256(_mm256_srli_epi16::<4>(r1), m07),
                            ),
                        );
                        _mm256_storeu_si256(oh.add(320).cast(), _mm256_shuffle_epi8(t0, v5));
                        _mm256_storeu_si256(
                            oh.add(384).cast(),
                            _mm256_shuffle_epi8(
                                t0,
                                _mm256_and_si256(_mm256_srli_epi16::<2>(r2), m07),
                            ),
                        );
                        _mm256_storeu_si256(
                            oh.add(448).cast(),
                            _mm256_shuffle_epi8(
                                t0,
                                _mm256_and_si256(_mm256_srli_epi16::<5>(r2), m07),
                            ),
                        );
                    }
                }
            }
        }
        4 => {
            let t0 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.cast()) });
            let m0f = _mm256_set1_epi8(0x0F);
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 256) };
                let o = unsafe { dst.add(b << 9) };
                for h in 0..2usize {
                    let bh = unsafe { blk.add(32 * h) };
                    let oh = unsafe { o.add(32 * h) };
                    let r0 = unsafe { _mm256_loadu_si256(bh.cast()) };
                    let r1 = unsafe { _mm256_loadu_si256(bh.add(64).cast()) };
                    let r2 = unsafe { _mm256_loadu_si256(bh.add(128).cast()) };
                    let r3 = unsafe { _mm256_loadu_si256(bh.add(192).cast()) };
                    unsafe {
                        _mm256_storeu_si256(
                            oh.cast(),
                            _mm256_shuffle_epi8(t0, _mm256_and_si256(r0, m0f)),
                        );
                        _mm256_storeu_si256(
                            oh.add(64).cast(),
                            _mm256_shuffle_epi8(
                                t0,
                                _mm256_and_si256(_mm256_srli_epi16::<4>(r0), m0f),
                            ),
                        );
                        _mm256_storeu_si256(
                            oh.add(128).cast(),
                            _mm256_shuffle_epi8(t0, _mm256_and_si256(r1, m0f)),
                        );
                        _mm256_storeu_si256(
                            oh.add(192).cast(),
                            _mm256_shuffle_epi8(
                                t0,
                                _mm256_and_si256(_mm256_srli_epi16::<4>(r1), m0f),
                            ),
                        );
                        _mm256_storeu_si256(
                            oh.add(256).cast(),
                            _mm256_shuffle_epi8(t0, _mm256_and_si256(r2, m0f)),
                        );
                        _mm256_storeu_si256(
                            oh.add(320).cast(),
                            _mm256_shuffle_epi8(
                                t0,
                                _mm256_and_si256(_mm256_srli_epi16::<4>(r2), m0f),
                            ),
                        );
                        _mm256_storeu_si256(
                            oh.add(384).cast(),
                            _mm256_shuffle_epi8(t0, _mm256_and_si256(r3, m0f)),
                        );
                        _mm256_storeu_si256(
                            oh.add(448).cast(),
                            _mm256_shuffle_epi8(
                                t0,
                                _mm256_and_si256(_mm256_srli_epi16::<4>(r3), m0f),
                            ),
                        );
                    }
                }
            }
        }
        5 => {
            let t0 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.cast()) });
            let t1 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.add(16).cast()) });
            let m1f = _mm256_set1_epi8(0x1F);
            let m07 = _mm256_set1_epi8(0x07);
            let m18 = _mm256_set1_epi8(0x18);
            let m01 = _mm256_set1_epi8(0x01);
            let m1e = _mm256_set1_epi8(0x1E);
            let m0f = _mm256_set1_epi8(0x0F);
            let m10 = _mm256_set1_epi8(0x10);
            let m03 = _mm256_set1_epi8(0x03);
            let m1c = _mm256_set1_epi8(0x1C);
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 320) };
                let o = unsafe { dst.add(b << 9) };
                for h in 0..2usize {
                    let bh = unsafe { blk.add(32 * h) };
                    let oh = unsafe { o.add(32 * h) };
                    let r0 = unsafe { _mm256_loadu_si256(bh.cast()) };
                    let r1 = unsafe { _mm256_loadu_si256(bh.add(64).cast()) };
                    let r2 = unsafe { _mm256_loadu_si256(bh.add(128).cast()) };
                    let r3 = unsafe { _mm256_loadu_si256(bh.add(192).cast()) };
                    let r4 = unsafe { _mm256_loadu_si256(bh.add(256).cast()) };
                    let v0 = _mm256_and_si256(r0, m1f);
                    let v1 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<5>(r0), m07),
                        _mm256_and_si256(_mm256_slli_epi16::<3>(r1), m18),
                    );
                    let v2 = _mm256_and_si256(_mm256_srli_epi16::<2>(r1), m1f);
                    let v3 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<7>(r1), m01),
                        _mm256_and_si256(_mm256_slli_epi16::<1>(r2), m1e),
                    );
                    let v4 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(r2), m0f),
                        _mm256_and_si256(_mm256_slli_epi16::<4>(r3), m10),
                    );
                    let v5 = _mm256_and_si256(_mm256_srli_epi16::<1>(r3), m1f);
                    let v6 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<6>(r3), m03),
                        _mm256_and_si256(_mm256_slli_epi16::<2>(r4), m1c),
                    );
                    let v7 = _mm256_and_si256(_mm256_srli_epi16::<3>(r4), m1f);
                    unsafe {
                        _mm256_storeu_si256(oh.cast(), map256_d5(v0, t0, t1));
                        _mm256_storeu_si256(oh.add(64).cast(), map256_d5(v1, t0, t1));
                        _mm256_storeu_si256(oh.add(128).cast(), map256_d5(v2, t0, t1));
                        _mm256_storeu_si256(oh.add(192).cast(), map256_d5(v3, t0, t1));
                        _mm256_storeu_si256(oh.add(256).cast(), map256_d5(v4, t0, t1));
                        _mm256_storeu_si256(oh.add(320).cast(), map256_d5(v5, t0, t1));
                        _mm256_storeu_si256(oh.add(384).cast(), map256_d5(v6, t0, t1));
                        _mm256_storeu_si256(oh.add(448).cast(), map256_d5(v7, t0, t1));
                    }
                }
            }
        }
        6 => {
            let t = [
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.cast()) }),
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.add(16).cast()) }),
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.add(32).cast()) }),
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.add(48).cast()) }),
            ];
            let m3f = _mm256_set1_epi8(0x3F);
            let m03 = _mm256_set1_epi8(0x03);
            let m3c = _mm256_set1_epi8(0x3C);
            let m0f = _mm256_set1_epi8(0x0F);
            let m30 = _mm256_set1_epi8(0x30);
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 384) };
                let o = unsafe { dst.add(b << 9) };
                for h in 0..2usize {
                    let bh = unsafe { blk.add(32 * h) };
                    let oh = unsafe { o.add(32 * h) };
                    let r0 = unsafe { _mm256_loadu_si256(bh.cast()) };
                    let r1 = unsafe { _mm256_loadu_si256(bh.add(64).cast()) };
                    let r2 = unsafe { _mm256_loadu_si256(bh.add(128).cast()) };
                    let r3 = unsafe { _mm256_loadu_si256(bh.add(192).cast()) };
                    let r4 = unsafe { _mm256_loadu_si256(bh.add(256).cast()) };
                    let r5 = unsafe { _mm256_loadu_si256(bh.add(320).cast()) };
                    let v0 = _mm256_and_si256(r0, m3f);
                    let v1 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<6>(r0), m03),
                        _mm256_and_si256(_mm256_slli_epi16::<2>(r1), m3c),
                    );
                    let v2 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(r1), m0f),
                        _mm256_and_si256(_mm256_slli_epi16::<4>(r2), m30),
                    );
                    let v3 = _mm256_and_si256(_mm256_srli_epi16::<2>(r2), m3f);
                    let v4 = _mm256_and_si256(r3, m3f);
                    let v5 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<6>(r3), m03),
                        _mm256_and_si256(_mm256_slli_epi16::<2>(r4), m3c),
                    );
                    let v6 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(r4), m0f),
                        _mm256_and_si256(_mm256_slli_epi16::<4>(r5), m30),
                    );
                    let v7 = _mm256_and_si256(_mm256_srli_epi16::<2>(r5), m3f);
                    unsafe {
                        _mm256_storeu_si256(oh.cast(), map256_d6(v0, &t));
                        _mm256_storeu_si256(oh.add(64).cast(), map256_d6(v1, &t));
                        _mm256_storeu_si256(oh.add(128).cast(), map256_d6(v2, &t));
                        _mm256_storeu_si256(oh.add(192).cast(), map256_d6(v3, &t));
                        _mm256_storeu_si256(oh.add(256).cast(), map256_d6(v4, &t));
                        _mm256_storeu_si256(oh.add(320).cast(), map256_d6(v5, &t));
                        _mm256_storeu_si256(oh.add(384).cast(), map256_d6(v6, &t));
                        _mm256_storeu_si256(oh.add(448).cast(), map256_d6(v7, &t));
                    }
                }
            }
        }
        _ => {
            let t = [
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.cast()) }),
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.add(16).cast()) }),
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.add(32).cast()) }),
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.add(48).cast()) }),
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.add(64).cast()) }),
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.add(80).cast()) }),
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.add(96).cast()) }),
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(cp.add(112).cast()) }),
            ];
            let m7f = _mm256_set1_epi8(0x7F);
            for b in 0..blocks {
                let blk = unsafe { bm.add(b * 448) };
                let o = unsafe { dst.add(b << 9) };
                for h in 0..2usize {
                    let bh = unsafe { blk.add(32 * h) };
                    let oh = unsafe { o.add(32 * h) };
                    let r0 = unsafe { _mm256_loadu_si256(bh.cast()) };
                    let r1 = unsafe { _mm256_loadu_si256(bh.add(64).cast()) };
                    let r2 = unsafe { _mm256_loadu_si256(bh.add(128).cast()) };
                    let r3 = unsafe { _mm256_loadu_si256(bh.add(192).cast()) };
                    let r4 = unsafe { _mm256_loadu_si256(bh.add(256).cast()) };
                    let r5 = unsafe { _mm256_loadu_si256(bh.add(320).cast()) };
                    let r6 = unsafe { _mm256_loadu_si256(bh.add(384).cast()) };
                    let v0 = _mm256_and_si256(r0, m7f);
                    let v1 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<7>(r0), _mm256_set1_epi8(0x01)),
                        _mm256_and_si256(_mm256_slli_epi16::<1>(r1), _mm256_set1_epi8(0x7E)),
                    );
                    let v2 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<6>(r1), _mm256_set1_epi8(0x03)),
                        _mm256_and_si256(_mm256_slli_epi16::<2>(r2), _mm256_set1_epi8(0x7C)),
                    );
                    let v3 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<5>(r2), _mm256_set1_epi8(0x07)),
                        _mm256_and_si256(_mm256_slli_epi16::<3>(r3), _mm256_set1_epi8(0x78)),
                    );
                    let v4 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(r3), _mm256_set1_epi8(0x0F)),
                        _mm256_and_si256(_mm256_slli_epi16::<4>(r4), _mm256_set1_epi8(0x70)),
                    );
                    let v5 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<3>(r4), _mm256_set1_epi8(0x1F)),
                        _mm256_and_si256(_mm256_slli_epi16::<5>(r5), _mm256_set1_epi8(0x60)),
                    );
                    let v6 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<2>(r5), _mm256_set1_epi8(0x3F)),
                        _mm256_and_si256(_mm256_slli_epi16::<6>(r6), _mm256_set1_epi8(0x40)),
                    );
                    let v7 = _mm256_and_si256(_mm256_srli_epi16::<1>(r6), m7f);
                    unsafe {
                        _mm256_storeu_si256(oh.cast(), map256_d7(v0, &t));
                        _mm256_storeu_si256(oh.add(64).cast(), map256_d7(v1, &t));
                        _mm256_storeu_si256(oh.add(128).cast(), map256_d7(v2, &t));
                        _mm256_storeu_si256(oh.add(192).cast(), map256_d7(v3, &t));
                        _mm256_storeu_si256(oh.add(256).cast(), map256_d7(v4, &t));
                        _mm256_storeu_si256(oh.add(320).cast(), map256_d7(v5, &t));
                        _mm256_storeu_si256(oh.add(384).cast(), map256_d7(v6, &t));
                        _mm256_storeu_si256(oh.add(448).cast(), map256_d7(v7, &t));
                    }
                }
            }
        }
    }
}

/// Packs `ranks.len()` (`128`-multiple) codes into 16-lane vertical flat blocks without reading or
/// pre-zeroing `out` (`vert_pack_x86v` in `x86_vertical.h:146-208`).
///
/// # Safety
/// The CPU must support `AVX2`, `ranks.len()` must be a multiple of `128`, every
/// `ranks[i].wrapping_sub(base_rank)` must be `< (1 << d)`, and `out` must be valid for writes of
/// `(ranks.len() * d) >> 3` bytes.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn vert_pack_avx2(d: u8, ranks: &[u8], base_rank: u8, out: *mut u8) {
    let rp = ranks.as_ptr();
    let blocks = ranks.len() >> 7;
    let base128 = _mm_set1_epi8(base_rank as i8);
    let base256 = _mm256_set1_epi8(base_rank as i8);

    match d {
        2 => {
            for b in 0..blocks {
                let r = unsafe { rp.add(b << 7) };
                let blk = unsafe { out.add(b * 32) };
                let v04 = _mm256_sub_epi8(unsafe { load_halves_256(r, r.add(64)) }, base256);
                let v15 =
                    _mm256_sub_epi8(unsafe { load_halves_256(r.add(16), r.add(80)) }, base256);
                let v26 =
                    _mm256_sub_epi8(unsafe { load_halves_256(r.add(32), r.add(96)) }, base256);
                let v37 =
                    _mm256_sub_epi8(unsafe { load_halves_256(r.add(48), r.add(112)) }, base256);
                let c01 = _mm256_or_si256(
                    _mm256_or_si256(v04, _mm256_slli_epi16::<2>(v15)),
                    _mm256_or_si256(_mm256_slli_epi16::<4>(v26), _mm256_slli_epi16::<6>(v37)),
                );
                unsafe { _mm256_storeu_si256(blk.cast(), c01) };
            }
        }
        3 => {
            let mc0 = _mm_set1_epi8(0xC0u8 as i8);
            let m3f = _mm_set1_epi8(0x3F);
            let m80 = _mm_set1_epi8(0x80u8 as i8);
            let m7f = _mm_set1_epi8(0x7F);
            for b in 0..blocks {
                let r = unsafe { rp.add(b << 7) };
                let blk = unsafe { out.add(b * 48) };
                let v0 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.cast()) }, base128);
                let v1 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(16).cast()) }, base128);
                let v2 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(32).cast()) }, base128);
                let v3 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(48).cast()) }, base128);
                let v4 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(64).cast()) }, base128);
                let v5 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(80).cast()) }, base128);
                let v6 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(96).cast()) }, base128);
                let v7 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(112).cast()) }, base128);
                let c0 = _mm_or_si128(
                    _mm_or_si128(v0, _mm_slli_epi16::<3>(v1)),
                    _mm_and_si128(_mm_slli_epi16::<6>(v2), mc0),
                );
                let c1 = _mm_or_si128(
                    _mm_or_si128(
                        _mm_and_si128(_mm_srli_epi16::<2>(v2), m3f),
                        _mm_slli_epi16::<1>(v3),
                    ),
                    _mm_or_si128(
                        _mm_slli_epi16::<4>(v4),
                        _mm_and_si128(_mm_slli_epi16::<7>(v5), m80),
                    ),
                );
                let c2 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<1>(v5), m7f),
                    _mm_or_si128(_mm_slli_epi16::<2>(v6), _mm_slli_epi16::<5>(v7)),
                );
                unsafe {
                    _mm_storeu_si128(blk.cast(), c0);
                    _mm_storeu_si128(blk.add(16).cast(), c1);
                    _mm_storeu_si128(blk.add(32).cast(), c2);
                }
            }
        }
        4 => {
            for b in 0..blocks {
                let r = unsafe { rp.add(b << 7) };
                let blk = unsafe { out.add(b * 64) };
                let v02 = _mm256_sub_epi8(unsafe { load_halves_256(r, r.add(32)) }, base256);
                let v13 =
                    _mm256_sub_epi8(unsafe { load_halves_256(r.add(16), r.add(48)) }, base256);
                let v46 =
                    _mm256_sub_epi8(unsafe { load_halves_256(r.add(64), r.add(96)) }, base256);
                let v57 =
                    _mm256_sub_epi8(unsafe { load_halves_256(r.add(80), r.add(112)) }, base256);
                unsafe {
                    _mm256_storeu_si256(
                        blk.cast(),
                        _mm256_or_si256(v02, _mm256_slli_epi16::<4>(v13)),
                    );
                    _mm256_storeu_si256(
                        blk.add(32).cast(),
                        _mm256_or_si256(v46, _mm256_slli_epi16::<4>(v57)),
                    );
                }
            }
        }
        5 => {
            let me0 = _mm_set1_epi8(0xE0u8 as i8);
            let m1f = _mm_set1_epi8(0x1F);
            let m80 = _mm_set1_epi8(0x80u8 as i8);
            let m7f = _mm_set1_epi8(0x7F);
            let mf0 = _mm_set1_epi8(0xF0u8 as i8);
            let m0f = _mm_set1_epi8(0x0F);
            let mc0 = _mm_set1_epi8(0xC0u8 as i8);
            let m3f = _mm_set1_epi8(0x3F);
            for b in 0..blocks {
                let r = unsafe { rp.add(b << 7) };
                let blk = unsafe { out.add(b * 80) };
                let v0 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.cast()) }, base128);
                let v1 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(16).cast()) }, base128);
                let v2 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(32).cast()) }, base128);
                let v3 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(48).cast()) }, base128);
                let v4 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(64).cast()) }, base128);
                let v5 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(80).cast()) }, base128);
                let v6 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(96).cast()) }, base128);
                let v7 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(112).cast()) }, base128);
                let c0 = _mm_or_si128(v0, _mm_and_si128(_mm_slli_epi16::<5>(v1), me0));
                let c1 = _mm_or_si128(
                    _mm_or_si128(
                        _mm_and_si128(_mm_srli_epi16::<3>(v1), m1f),
                        _mm_slli_epi16::<2>(v2),
                    ),
                    _mm_and_si128(_mm_slli_epi16::<7>(v3), m80),
                );
                let c2 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<1>(v3), m7f),
                    _mm_and_si128(_mm_slli_epi16::<4>(v4), mf0),
                );
                let c3 = _mm_or_si128(
                    _mm_or_si128(
                        _mm_and_si128(_mm_srli_epi16::<4>(v4), m0f),
                        _mm_slli_epi16::<1>(v5),
                    ),
                    _mm_and_si128(_mm_slli_epi16::<6>(v6), mc0),
                );
                let c4 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<2>(v6), m3f),
                    _mm_slli_epi16::<3>(v7),
                );
                unsafe {
                    _mm_storeu_si128(blk.cast(), c0);
                    _mm_storeu_si128(blk.add(16).cast(), c1);
                    _mm_storeu_si128(blk.add(32).cast(), c2);
                    _mm_storeu_si128(blk.add(48).cast(), c3);
                    _mm_storeu_si128(blk.add(64).cast(), c4);
                }
            }
        }
        6 => {
            let mc0 = _mm_set1_epi8(0xC0u8 as i8);
            let m3f = _mm_set1_epi8(0x3F);
            let mf0 = _mm_set1_epi8(0xF0u8 as i8);
            let m0f = _mm_set1_epi8(0x0F);
            for b in 0..blocks {
                let r = unsafe { rp.add(b << 7) };
                let blk = unsafe { out.add(b * 96) };
                let v0 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.cast()) }, base128);
                let v1 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(16).cast()) }, base128);
                let v2 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(32).cast()) }, base128);
                let v3 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(48).cast()) }, base128);
                let v4 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(64).cast()) }, base128);
                let v5 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(80).cast()) }, base128);
                let v6 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(96).cast()) }, base128);
                let v7 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(112).cast()) }, base128);
                let c0 = _mm_or_si128(v0, _mm_and_si128(_mm_slli_epi16::<6>(v1), mc0));
                let c1 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<2>(v1), m3f),
                    _mm_and_si128(_mm_slli_epi16::<4>(v2), mf0),
                );
                let c2 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<4>(v2), m0f),
                    _mm_slli_epi16::<2>(v3),
                );
                let c3 = _mm_or_si128(v4, _mm_and_si128(_mm_slli_epi16::<6>(v5), mc0));
                let c4 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<2>(v5), m3f),
                    _mm_and_si128(_mm_slli_epi16::<4>(v6), mf0),
                );
                let c5 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<4>(v6), m0f),
                    _mm_slli_epi16::<2>(v7),
                );
                unsafe {
                    _mm_storeu_si128(blk.cast(), c0);
                    _mm_storeu_si128(blk.add(16).cast(), c1);
                    _mm_storeu_si128(blk.add(32).cast(), c2);
                    _mm_storeu_si128(blk.add(48).cast(), c3);
                    _mm_storeu_si128(blk.add(64).cast(), c4);
                    _mm_storeu_si128(blk.add(80).cast(), c5);
                }
            }
        }
        _ => {
            for b in 0..blocks {
                let r = unsafe { rp.add(b << 7) };
                let blk = unsafe { out.add(b * 112) };
                let v0 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.cast()) }, base128);
                let v1 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(16).cast()) }, base128);
                let v2 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(32).cast()) }, base128);
                let v3 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(48).cast()) }, base128);
                let v4 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(64).cast()) }, base128);
                let v5 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(80).cast()) }, base128);
                let v6 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(96).cast()) }, base128);
                let v7 = _mm_sub_epi8(unsafe { _mm_loadu_si128(r.add(112).cast()) }, base128);
                let c0 = _mm_or_si128(
                    v0,
                    _mm_and_si128(_mm_slli_epi16::<7>(v1), _mm_set1_epi8(0x80u8 as i8)),
                );
                let c1 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<1>(v1), _mm_set1_epi8(0x7F)),
                    _mm_and_si128(_mm_slli_epi16::<6>(v2), _mm_set1_epi8(0xC0u8 as i8)),
                );
                let c2 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<2>(v2), _mm_set1_epi8(0x3F)),
                    _mm_and_si128(_mm_slli_epi16::<5>(v3), _mm_set1_epi8(0xE0u8 as i8)),
                );
                let c3 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<3>(v3), _mm_set1_epi8(0x1F)),
                    _mm_and_si128(_mm_slli_epi16::<4>(v4), _mm_set1_epi8(0xF0u8 as i8)),
                );
                let c4 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<4>(v4), _mm_set1_epi8(0x0F)),
                    _mm_and_si128(_mm_slli_epi16::<3>(v5), _mm_set1_epi8(0xF8u8 as i8)),
                );
                let c5 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<5>(v5), _mm_set1_epi8(0x07)),
                    _mm_and_si128(_mm_slli_epi16::<2>(v6), _mm_set1_epi8(0xFCu8 as i8)),
                );
                let c6 = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<6>(v6), _mm_set1_epi8(0x03)),
                    _mm_slli_epi16::<1>(v7),
                );
                unsafe {
                    _mm_storeu_si128(blk.cast(), c0);
                    _mm_storeu_si128(blk.add(16).cast(), c1);
                    _mm_storeu_si128(blk.add(32).cast(), c2);
                    _mm_storeu_si128(blk.add(48).cast(), c3);
                    _mm_storeu_si128(blk.add(64).cast(), c4);
                    _mm_storeu_si128(blk.add(80).cast(), c5);
                    _mm_storeu_si128(blk.add(96).cast(), c6);
                }
            }
        }
    }
}

/// Packs `ranks.len()` (`512`-multiple) codes into 64-lane vertical flat blocks via two 32-lane
/// half-rows per block without reading or pre-zeroing `out` (`vert512_pack_ymm_intel` in
/// `x86_vertical.h:1202-1456`).
///
/// # Safety
/// The CPU must support `AVX2`, `ranks.len()` must be a multiple of `512`, every
/// `ranks[i].wrapping_sub(base_rank)` must be `< (1 << d)`, and `out` must be valid for writes of
/// `(ranks.len() * d) >> 3` bytes.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn vert512_pack_avx2(d: u8, ranks: &[u8], base_rank: u8, out: *mut u8) {
    let basev = _mm256_set1_epi8(base_rank as i8);
    let rp = ranks.as_ptr();
    let blocks = ranks.len() >> 9;

    match d {
        2 => {
            for b in 0..blocks {
                let blk = unsafe { out.add(b * 128) };
                let r = unsafe { rp.add(b << 9) };
                for h in 0..2usize {
                    let bh = unsafe { blk.add(32 * h) };
                    let rh = unsafe { r.add(32 * h) };
                    let v0 = _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.cast()) }, basev);
                    let v1 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(64).cast()) }, basev);
                    let v2 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(128).cast()) }, basev);
                    let v3 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(192).cast()) }, basev);
                    let v4 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(256).cast()) }, basev);
                    let v5 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(320).cast()) }, basev);
                    let v6 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(384).cast()) }, basev);
                    let v7 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(448).cast()) }, basev);
                    let c0 = _mm256_or_si256(
                        _mm256_or_si256(v0, _mm256_slli_epi16::<2>(v1)),
                        _mm256_or_si256(_mm256_slli_epi16::<4>(v2), _mm256_slli_epi16::<6>(v3)),
                    );
                    let c1 = _mm256_or_si256(
                        _mm256_or_si256(v4, _mm256_slli_epi16::<2>(v5)),
                        _mm256_or_si256(_mm256_slli_epi16::<4>(v6), _mm256_slli_epi16::<6>(v7)),
                    );
                    unsafe {
                        _mm256_storeu_si256(bh.cast(), c0);
                        _mm256_storeu_si256(bh.add(64).cast(), c1);
                    }
                }
            }
        }
        3 => {
            let mc0 = _mm256_set1_epi8(0xC0u8 as i8);
            let m3f = _mm256_set1_epi8(0x3F);
            let m80 = _mm256_set1_epi8(0x80u8 as i8);
            let m7f = _mm256_set1_epi8(0x7F);
            for b in 0..blocks {
                let blk = unsafe { out.add(b * 192) };
                let r = unsafe { rp.add(b << 9) };
                for h in 0..2usize {
                    let bh = unsafe { blk.add(32 * h) };
                    let rh = unsafe { r.add(32 * h) };
                    let v0 = _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.cast()) }, basev);
                    let v1 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(64).cast()) }, basev);
                    let v2 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(128).cast()) }, basev);
                    let v3 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(192).cast()) }, basev);
                    let v4 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(256).cast()) }, basev);
                    let v5 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(320).cast()) }, basev);
                    let v6 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(384).cast()) }, basev);
                    let v7 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(448).cast()) }, basev);
                    let c0 = _mm256_or_si256(
                        _mm256_or_si256(v0, _mm256_slli_epi16::<3>(v1)),
                        _mm256_and_si256(_mm256_slli_epi16::<6>(v2), mc0),
                    );
                    let c1 = _mm256_or_si256(
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<2>(v2), m3f),
                            _mm256_slli_epi16::<1>(v3),
                        ),
                        _mm256_or_si256(
                            _mm256_slli_epi16::<4>(v4),
                            _mm256_and_si256(_mm256_slli_epi16::<7>(v5), m80),
                        ),
                    );
                    let c2 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<1>(v5), m7f),
                        _mm256_or_si256(_mm256_slli_epi16::<2>(v6), _mm256_slli_epi16::<5>(v7)),
                    );
                    unsafe {
                        _mm256_storeu_si256(bh.cast(), c0);
                        _mm256_storeu_si256(bh.add(64).cast(), c1);
                        _mm256_storeu_si256(bh.add(128).cast(), c2);
                    }
                }
            }
        }
        4 => {
            for b in 0..blocks {
                let blk = unsafe { out.add(b * 256) };
                let r = unsafe { rp.add(b << 9) };
                for h in 0..2usize {
                    let bh = unsafe { blk.add(32 * h) };
                    let rh = unsafe { r.add(32 * h) };
                    let v0 = _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.cast()) }, basev);
                    let v1 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(64).cast()) }, basev);
                    let v2 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(128).cast()) }, basev);
                    let v3 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(192).cast()) }, basev);
                    let v4 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(256).cast()) }, basev);
                    let v5 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(320).cast()) }, basev);
                    let v6 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(384).cast()) }, basev);
                    let v7 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(448).cast()) }, basev);
                    unsafe {
                        _mm256_storeu_si256(
                            bh.cast(),
                            _mm256_or_si256(v0, _mm256_slli_epi16::<4>(v1)),
                        );
                        _mm256_storeu_si256(
                            bh.add(64).cast(),
                            _mm256_or_si256(v2, _mm256_slli_epi16::<4>(v3)),
                        );
                        _mm256_storeu_si256(
                            bh.add(128).cast(),
                            _mm256_or_si256(v4, _mm256_slli_epi16::<4>(v5)),
                        );
                        _mm256_storeu_si256(
                            bh.add(192).cast(),
                            _mm256_or_si256(v6, _mm256_slli_epi16::<4>(v7)),
                        );
                    }
                }
            }
        }
        5 => {
            let me0 = _mm256_set1_epi8(0xE0u8 as i8);
            let m1f = _mm256_set1_epi8(0x1F);
            let m80 = _mm256_set1_epi8(0x80u8 as i8);
            let m7f = _mm256_set1_epi8(0x7F);
            let mf0 = _mm256_set1_epi8(0xF0u8 as i8);
            let m0f = _mm256_set1_epi8(0x0F);
            let mc0 = _mm256_set1_epi8(0xC0u8 as i8);
            let m3f = _mm256_set1_epi8(0x3F);
            for b in 0..blocks {
                let blk = unsafe { out.add(b * 320) };
                let r = unsafe { rp.add(b << 9) };
                for h in 0..2usize {
                    let bh = unsafe { blk.add(32 * h) };
                    let rh = unsafe { r.add(32 * h) };
                    let v0 = _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.cast()) }, basev);
                    let v1 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(64).cast()) }, basev);
                    let v2 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(128).cast()) }, basev);
                    let v3 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(192).cast()) }, basev);
                    let v4 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(256).cast()) }, basev);
                    let v5 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(320).cast()) }, basev);
                    let v6 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(384).cast()) }, basev);
                    let v7 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(448).cast()) }, basev);
                    let c0 = _mm256_or_si256(v0, _mm256_and_si256(_mm256_slli_epi16::<5>(v1), me0));
                    let c1 = _mm256_or_si256(
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<3>(v1), m1f),
                            _mm256_slli_epi16::<2>(v2),
                        ),
                        _mm256_and_si256(_mm256_slli_epi16::<7>(v3), m80),
                    );
                    let c2 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<1>(v3), m7f),
                        _mm256_and_si256(_mm256_slli_epi16::<4>(v4), mf0),
                    );
                    let c3 = _mm256_or_si256(
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(v4), m0f),
                            _mm256_slli_epi16::<1>(v5),
                        ),
                        _mm256_and_si256(_mm256_slli_epi16::<6>(v6), mc0),
                    );
                    let c4 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<2>(v6), m3f),
                        _mm256_slli_epi16::<3>(v7),
                    );
                    unsafe {
                        _mm256_storeu_si256(bh.cast(), c0);
                        _mm256_storeu_si256(bh.add(64).cast(), c1);
                        _mm256_storeu_si256(bh.add(128).cast(), c2);
                        _mm256_storeu_si256(bh.add(192).cast(), c3);
                        _mm256_storeu_si256(bh.add(256).cast(), c4);
                    }
                }
            }
        }
        6 => {
            let mc0 = _mm256_set1_epi8(0xC0u8 as i8);
            let m3f = _mm256_set1_epi8(0x3F);
            let mf0 = _mm256_set1_epi8(0xF0u8 as i8);
            let m0f = _mm256_set1_epi8(0x0F);
            for b in 0..blocks {
                let blk = unsafe { out.add(b * 384) };
                let r = unsafe { rp.add(b << 9) };
                for h in 0..2usize {
                    let bh = unsafe { blk.add(32 * h) };
                    let rh = unsafe { r.add(32 * h) };
                    let v0 = _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.cast()) }, basev);
                    let v1 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(64).cast()) }, basev);
                    let v2 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(128).cast()) }, basev);
                    let v3 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(192).cast()) }, basev);
                    let v4 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(256).cast()) }, basev);
                    let v5 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(320).cast()) }, basev);
                    let v6 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(384).cast()) }, basev);
                    let v7 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(448).cast()) }, basev);
                    let c0 = _mm256_or_si256(v0, _mm256_and_si256(_mm256_slli_epi16::<6>(v1), mc0));
                    let c1 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<2>(v1), m3f),
                        _mm256_and_si256(_mm256_slli_epi16::<4>(v2), mf0),
                    );
                    let c2 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(v2), m0f),
                        _mm256_slli_epi16::<2>(v3),
                    );
                    let c3 = _mm256_or_si256(v4, _mm256_and_si256(_mm256_slli_epi16::<6>(v5), mc0));
                    let c4 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<2>(v5), m3f),
                        _mm256_and_si256(_mm256_slli_epi16::<4>(v6), mf0),
                    );
                    let c5 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(v6), m0f),
                        _mm256_slli_epi16::<2>(v7),
                    );
                    unsafe {
                        _mm256_storeu_si256(bh.cast(), c0);
                        _mm256_storeu_si256(bh.add(64).cast(), c1);
                        _mm256_storeu_si256(bh.add(128).cast(), c2);
                        _mm256_storeu_si256(bh.add(192).cast(), c3);
                        _mm256_storeu_si256(bh.add(256).cast(), c4);
                        _mm256_storeu_si256(bh.add(320).cast(), c5);
                    }
                }
            }
        }
        _ => {
            for b in 0..blocks {
                let blk = unsafe { out.add(b * 448) };
                let r = unsafe { rp.add(b << 9) };
                for h in 0..2usize {
                    let bh = unsafe { blk.add(32 * h) };
                    let rh = unsafe { r.add(32 * h) };
                    let v0 = _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.cast()) }, basev);
                    let v1 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(64).cast()) }, basev);
                    let v2 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(128).cast()) }, basev);
                    let v3 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(192).cast()) }, basev);
                    let v4 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(256).cast()) }, basev);
                    let v5 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(320).cast()) }, basev);
                    let v6 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(384).cast()) }, basev);
                    let v7 =
                        _mm256_sub_epi8(unsafe { _mm256_loadu_si256(rh.add(448).cast()) }, basev);
                    let c0 = _mm256_or_si256(
                        v0,
                        _mm256_and_si256(
                            _mm256_slli_epi16::<7>(v1),
                            _mm256_set1_epi8(0x80u8 as i8),
                        ),
                    );
                    let c1 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<1>(v1), _mm256_set1_epi8(0x7F)),
                        _mm256_and_si256(
                            _mm256_slli_epi16::<6>(v2),
                            _mm256_set1_epi8(0xC0u8 as i8),
                        ),
                    );
                    let c2 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<2>(v2), _mm256_set1_epi8(0x3F)),
                        _mm256_and_si256(
                            _mm256_slli_epi16::<5>(v3),
                            _mm256_set1_epi8(0xE0u8 as i8),
                        ),
                    );
                    let c3 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<3>(v3), _mm256_set1_epi8(0x1F)),
                        _mm256_and_si256(
                            _mm256_slli_epi16::<4>(v4),
                            _mm256_set1_epi8(0xF0u8 as i8),
                        ),
                    );
                    let c4 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(v4), _mm256_set1_epi8(0x0F)),
                        _mm256_and_si256(
                            _mm256_slli_epi16::<3>(v5),
                            _mm256_set1_epi8(0xF8u8 as i8),
                        ),
                    );
                    let c5 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<5>(v5), _mm256_set1_epi8(0x07)),
                        _mm256_and_si256(
                            _mm256_slli_epi16::<2>(v6),
                            _mm256_set1_epi8(0xFCu8 as i8),
                        ),
                    );
                    let c6 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<6>(v6), _mm256_set1_epi8(0x03)),
                        _mm256_slli_epi16::<1>(v7),
                    );
                    unsafe {
                        _mm256_storeu_si256(bh.cast(), c0);
                        _mm256_storeu_si256(bh.add(64).cast(), c1);
                        _mm256_storeu_si256(bh.add(128).cast(), c2);
                        _mm256_storeu_si256(bh.add(192).cast(), c3);
                        _mm256_storeu_si256(bh.add(256).cast(), c4);
                        _mm256_storeu_si256(bh.add(320).cast(), c5);
                        _mm256_storeu_si256(bh.add(384).cast(), c6);
                    }
                }
            }
        }
    }
}

/// Counts up to four distinct probe symbols in 192-byte samples with AVX2 equality masks.
/// Returns `false` without changing `counts` if a sampled byte is outside the probe alphabet.
///
/// # Safety
/// Each `offset + 192 <= bytes.len()` and `1 <= symbols.len() <= 4`; symbols are distinct.
#[target_feature(enable = "avx2,popcnt")]
pub(super) unsafe fn histogram_sampled_small_avx2(
    bytes: &[u8],
    offsets: &[usize],
    symbols: &[u8],
    counts: &mut [u64; 256],
) -> bool {
    let mut values = [_mm256_setzero_si256(); 4];
    for (v, &s) in values.iter_mut().zip(symbols) {
        *v = _mm256_set1_epi8(s as i8);
    }
    let mut totals = [0u64; 4];
    for &off in offsets {
        for i in (0..192).step_by(32) {
            // SAFETY: The caller guarantees the complete 192-byte sample.
            let v = unsafe { _mm256_loadu_si256(bytes.as_ptr().add(off + i).cast()) };
            let mut seen = 0u32;
            for s in 0..symbols.len() {
                let mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, values[s])) as u32;
                seen |= mask;
                totals[s] += u64::from(mask.count_ones());
            }
            if seen != u32::MAX {
                return false;
            }
        }
    }
    counts.fill(0);
    for (&s, &n) in symbols.iter().zip(&totals) {
        counts[usize::from(s)] = n;
    }
    true
}

/// Detects the kernels' feature sets with `CPUID` and `XGETBV`, for `no_std` builds where
/// `is_x86_feature_detected!` is unavailable. The result is cached after the first call.
#[cfg(not(feature = "std"))]
#[inline]
fn cpuid_features() -> X86Features {
    use core::sync::atomic::AtomicUsize;
    use core::sync::atomic::Ordering;

    static BITS: AtomicUsize = AtomicUsize::new(0);
    let mut bits = BITS.load(Ordering::Relaxed);
    if bits == 0 {
        bits = detect_bits() | 1;
        BITS.store(bits, Ordering::Relaxed);
    }
    let has = |b: usize| bits & b != 0;
    X86Features {
        popcnt: has(POPCNT),
        fast_pdep: has(FAST_PDEP),
        avx2: has(AVX2),
        avx512_base: has(AVX512_BASE),
        avx512: has(AVX512),
        avx512_vpopcnt: has(AVX512) && has(VPOPCNT),
        avx512_hist: has(AVX512) && has(HIST),
    }
}

#[cfg(not(feature = "std"))]
const POPCNT: usize = 1 << 1;
#[cfg(not(feature = "std"))]
const AVX2: usize = 1 << 2;
#[cfg(not(feature = "std"))]
const AVX512: usize = 1 << 3;
#[cfg(not(feature = "std"))]
const VPOPCNT: usize = 1 << 4;
#[cfg(not(feature = "std"))]
const HIST: usize = 1 << 5;
#[cfg(not(feature = "std"))]
const AVX512_BASE: usize = 1 << 6;
#[cfg(not(feature = "std"))]
const FAST_PDEP: usize = 1 << 7;

/// Reads `CPUID` leaves 1 and 7 and, when the OS enables `XSAVE`, the register state it saves
/// (`XCR0`): a vector extension is usable only if the OS saves its registers.
#[cfg(not(feature = "std"))]
#[cold]
#[inline(never)]
fn detect_bits() -> usize {
    use core::arch::x86_64::__cpuid_count;
    use core::arch::x86_64::CpuidResult;

    // `__cpuid_count` is safe from Rust 1.94 on, but unsafe at the crate's MSRV.
    #[allow(unused_unsafe, reason = "`__cpuid_count` is unsafe before Rust 1.94")]
    // SAFETY: every x86_64 CPU implements `CPUID`.
    let cpuid = |leaf: u32, sub_leaf: u32| unsafe { __cpuid_count(leaf, sub_leaf) };
    let bit = |reg: u32, n: u32| reg >> n & 1 != 0;
    let root = cpuid(0, 0);
    let max_leaf = root.eax;
    let leaf1 = cpuid(1, 0);
    let leaf7 = if max_leaf >= 7 {
        cpuid(7, 0)
    } else {
        CpuidResult {
            eax: 0,
            ebx: 0,
            ecx: 0,
            edx: 0,
        }
    };
    let xcr0 = if bit(leaf1.ecx, 27) {
        // SAFETY: CPUID.1:ECX.OSXSAVE[bit 27] says the OS enabled `XGETBV`.
        unsafe { xgetbv0() }
    } else {
        0
    };
    let os_avx = xcr0 & 0b110 == 0b110;
    let os_avx512 = os_avx && xcr0 & 0b1110_0000 == 0b1110_0000;

    let popcnt = bit(leaf1.ecx, 23);
    let avx2 = os_avx && bit(leaf1.ecx, 28) && bit(leaf7.ebx, 5);
    let bmi2 = bit(leaf7.ebx, 8);
    let avx512_base = os_avx512
        && avx2
        && popcnt
        && bmi2
        && bit(leaf7.ebx, 16) // avx512f
        && bit(leaf7.ebx, 17) // avx512dq
        && bit(leaf7.ebx, 30) // avx512bw
        && bit(leaf7.ebx, 31); // avx512vl
    let avx512 = avx512_base
        && bit(leaf7.ecx, 1) // avx512vbmi
        && bit(leaf7.ecx, 6); // avx512vbmi2
    let mut bits = 0;
    if bmi2 && pdep_cpu_policy([root.ebx, root.edx, root.ecx], leaf1.eax) {
        bits |= FAST_PDEP;
    }
    if popcnt {
        bits |= POPCNT;
    }
    if avx2 {
        bits |= AVX2;
    }
    if avx512 {
        bits |= AVX512;
    }
    if avx512_base {
        bits |= AVX512_BASE;
    }
    if bit(leaf7.ecx, 14) {
        bits |= VPOPCNT;
    }
    if bit(leaf7.ecx, 8) && bit(leaf7.ecx, 12) {
        bits |= HIST; // gfni and avx512bitalg
    }
    bits
}

/// # Safety
/// The OS must have enabled `XGETBV` (`CPUID.1:ECX.OSXSAVE`).
#[cfg(not(feature = "std"))]
#[target_feature(enable = "xsave")]
unsafe fn xgetbv0() -> u64 {
    // SAFETY: the caller checked OSXSAVE.
    unsafe { core::arch::x86_64::_xgetbv(0) }
}

/// Broadcasts the 16-byte rows of a `K * 16`-entry table to both 128-bit lanes, for
/// [`lut_avx2`].
#[inline]
#[target_feature(enable = "avx2")]
fn lut_rows_avx2<const K: usize>(table: &[u8]) -> [__m256i; K] {
    core::array::from_fn(|k| {
        let row: &[u8; 16] = table[16 * k..16 * k + 16]
            .try_into()
            .unwrap_or_else(|_| unreachable!("a 16-byte row"));
        // SAFETY: `row` is 16 readable bytes.
        _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(row.as_ptr().cast()) })
    })
}

/// Looks up every byte of `idx` in a `K * 16`-entry table (`K` is 8 or 16): a `VPSHUFB` per
/// 16-entry row on the low four bits, then a tree of `VPBLENDVB` on bits 4 and up. Bytes of
/// `idx` must be below `K * 16`.
#[inline]
#[target_feature(enable = "avx2")]
fn lut_avx2<const K: usize>(rows: &[__m256i; K], idx: __m256i) -> __m256i {
    debug_assert!(K == 8 || K == 16);
    let lo = _mm256_and_si256(idx, _mm256_set1_epi8(0x0F));
    let mut v: [__m256i; K] = core::array::from_fn(|k| _mm256_shuffle_epi8(rows[k], lo));
    // `VPBLENDVB` selects on each byte's top bit, so shift bit `b` of each byte up to bit 7.
    // A 16-bit shift is fine: the bits that cross from the low byte land below bit 7.
    let mut width = K;
    let mut shift = 3;
    while width > 1 {
        let sel = match shift {
            3 => _mm256_slli_epi16::<3>(idx),
            2 => _mm256_slli_epi16::<2>(idx),
            1 => _mm256_slli_epi16::<1>(idx),
            _ => idx,
        };
        for i in 0..width / 2 {
            v[i] = _mm256_blendv_epi8(v[2 * i], v[2 * i + 1], sel);
        }
        width /= 2;
        shift -= 1;
    }
    v[0]
}

/// Maps 32 bytes per step through a 256-entry table. When `CHECK_FF` is `true`, returns `true`
/// iff any output byte is `0xFF`.
///
/// # Safety
/// The CPU must support AVX2, and `dst` must hold `src.len()` bytes.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn map_bytes_lut_avx2<const CHECK_FF: bool>(
    src: &[u8],
    lut: &[u8; 256],
    dst: &mut [u8],
) -> bool {
    let len = src.len();
    debug_assert!(dst.len() >= len);
    let rows = lut_rows_avx2::<16>(lut);
    let ff = _mm256_set1_epi8(-1);
    let mut hit = _mm256_setzero_si256();
    let mut idx = 0usize;
    while idx + 32 <= len {
        // SAFETY: `idx + 32 <= len` for both `src` and `dst`.
        unsafe {
            let v = _mm256_loadu_si256(src.as_ptr().add(idx).cast());
            let r = lut_avx2(&rows, v);
            if CHECK_FF {
                hit = _mm256_or_si256(hit, _mm256_cmpeq_epi8(r, ff));
            }
            _mm256_storeu_si256(dst.as_mut_ptr().add(idx).cast(), r);
        }
        idx += 32;
    }
    let mut tail = 0u8;
    for (d, &s) in dst[idx..len].iter_mut().zip(&src[idx..]) {
        let v = lut[usize::from(s)];
        if CHECK_FF {
            tail |= u8::from(v == 0xFF);
        }
        *d = v;
    }
    CHECK_FF && (_mm256_movemask_epi8(hit) != 0 || tail != 0)
}

/// Bounded AVX2 LUT map exploiting `max_sym < 16`, `< 32`, `< 64`, or `< 128`.
/// When `CHECK_FF` is `true`, bytes `> max_sym` map to `0xFF` and returns `true` iff any output
/// byte is `0xFF`.
///
/// # Safety
/// The CPU must support AVX2, `dst` must hold `src.len()` bytes, and when `CHECK_FF` is `true`,
/// `lut[usize::from(max_sym) + 1..]` must all be `0xFF`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn map_bytes_lut_bounded_avx2<const CHECK_FF: bool>(
    src: &[u8],
    lut: &[u8; 256],
    max_sym: u8,
    dst: &mut [u8],
) -> bool {
    let len = src.len();
    debug_assert!(dst.len() >= len);
    if max_sym >= 128 {
        // SAFETY: Same preconditions as `map_bytes_lut_avx2`.
        return unsafe { map_bytes_lut_avx2::<CHECK_FF>(src, lut, dst) };
    }
    let zero = _mm256_setzero_si256();
    let ff = _mm256_set1_epi8(-1);
    let mut hit = _mm256_setzero_si256();
    let mut idx = 0usize;
    if max_sym < 16 {
        // SAFETY: `lut` has 256 bytes.
        let t0 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lut.as_ptr().cast()) });
        let hi_mask = _mm256_set1_epi8(0xF0u8 as i8);
        while idx + 32 <= len {
            // SAFETY: `idx + 32 <= len`.
            unsafe {
                let v = _mm256_loadu_si256(src.as_ptr().add(idx).cast());
                let mut r = _mm256_shuffle_epi8(t0, v);
                if CHECK_FF {
                    let in_range = _mm256_cmpeq_epi8(_mm256_and_si256(v, hi_mask), zero);
                    r = _mm256_blendv_epi8(ff, r, in_range);
                    hit = _mm256_or_si256(hit, _mm256_cmpeq_epi8(r, ff));
                }
                _mm256_storeu_si256(dst.as_mut_ptr().add(idx).cast(), r);
            }
            idx += 32;
        }
    } else if max_sym < 32 {
        // SAFETY: `lut` has 256 bytes.
        let t0 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lut.as_ptr().cast()) });
        let t1 =
            _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lut.as_ptr().add(16).cast()) });
        let hi_mask = _mm256_set1_epi8(0xE0u8 as i8);
        while idx + 32 <= len {
            // SAFETY: `idx + 32 <= len`.
            unsafe {
                let v = _mm256_loadu_si256(src.as_ptr().add(idx).cast());
                let mut r = map256_d5(v, t0, t1);
                if CHECK_FF {
                    let in_range = _mm256_cmpeq_epi8(_mm256_and_si256(v, hi_mask), zero);
                    r = _mm256_blendv_epi8(ff, r, in_range);
                    hit = _mm256_or_si256(hit, _mm256_cmpeq_epi8(r, ff));
                }
                _mm256_storeu_si256(dst.as_mut_ptr().add(idx).cast(), r);
            }
            idx += 32;
        }
    } else if max_sym < 64 {
        // SAFETY: `lut` has 256 bytes.
        let t = [
            _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lut.as_ptr().cast()) }),
            _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lut.as_ptr().add(16).cast()) }),
            _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lut.as_ptr().add(32).cast()) }),
            _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lut.as_ptr().add(48).cast()) }),
        ];
        let hi_mask = _mm256_set1_epi8(0xC0u8 as i8);
        while idx + 32 <= len {
            // SAFETY: `idx + 32 <= len`.
            unsafe {
                let v = _mm256_loadu_si256(src.as_ptr().add(idx).cast());
                let mut r = map256_d6(v, &t);
                if CHECK_FF {
                    let in_range = _mm256_cmpeq_epi8(_mm256_and_si256(v, hi_mask), zero);
                    r = _mm256_blendv_epi8(ff, r, in_range);
                    hit = _mm256_or_si256(hit, _mm256_cmpeq_epi8(r, ff));
                }
                _mm256_storeu_si256(dst.as_mut_ptr().add(idx).cast(), r);
            }
            idx += 32;
        }
    } else {
        let rows = lut_rows_avx2::<8>(lut);
        while idx + 32 <= len {
            // SAFETY: `idx + 32 <= len`.
            unsafe {
                let v = _mm256_loadu_si256(src.as_ptr().add(idx).cast());
                let mut r = lut_avx2(&rows, v);
                if CHECK_FF {
                    r = _mm256_blendv_epi8(r, ff, v);
                    hit = _mm256_or_si256(hit, _mm256_cmpeq_epi8(r, ff));
                }
                _mm256_storeu_si256(dst.as_mut_ptr().add(idx).cast(), r);
            }
            idx += 32;
        }
    }
    let mut tail = 0u8;
    for (d, &s) in dst[idx..len].iter_mut().zip(&src[idx..]) {
        let v = lut[usize::from(s)];
        if CHECK_FF {
            tail |= u8::from(v == 0xFF);
        }
        *d = v;
    }
    CHECK_FF && (_mm256_movemask_epi8(hit) != 0 || tail != 0)
}

/// Unpacks `len` 7-bit codes (LSB first) through `c2s`, 32 per step: two groups of 7 bytes per
/// 256-bit register become eight 16-bit lanes each, a `VPMULLW` by a power of two moves each
/// code to its lane's high byte, and a 128-entry lookup maps the codes.
///
/// # Safety
/// The CPU must support AVX2, `out.len() >= len` and `packed` must hold `ceil(7 * len / 8)`
/// bytes.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn unpack_flat_d7_avx2(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 256],
    out: &mut [u8],
) {
    debug_assert!(out.len() >= len);
    let rows = lut_rows_avx2::<8>(c2s);
    // Code `j` of a 7-byte group starts at bit `7 * j`: in byte `7 * j / 8`, at offset
    // `o = 7 * j % 8`. Pair that byte with the next one, and multiply by `2^(8 - o)` to put the
    // code's bits at the top of the 16-bit lane.
    let pairs = _mm256_setr_epi8(
        0, 1, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 0, 1, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6,
        6, 7,
    );
    let mul = _mm256_setr_epi16(256, 2, 4, 8, 16, 32, 64, 128, 256, 2, 4, 8, 16, 32, 64, 128);
    let m7f = _mm256_set1_epi8(0x7F);
    let p = packed.as_ptr();
    let mut idx = 0usize;
    let mut byte = 0usize;
    // Each step reads 16 bytes from `byte + 21`.
    while idx + 32 <= len && byte + 37 <= packed.len() {
        // SAFETY: `byte + 37 <= packed.len()` and `idx + 32 <= len <= out.len()`.
        unsafe {
            let a = _mm256_loadu2_m128i(p.add(byte + 7).cast(), p.add(byte).cast());
            let b = _mm256_loadu2_m128i(p.add(byte + 21).cast(), p.add(byte + 14).cast());
            let a = _mm256_srli_epi16::<8>(_mm256_mullo_epi16(_mm256_shuffle_epi8(a, pairs), mul));
            let b = _mm256_srli_epi16::<8>(_mm256_mullo_epi16(_mm256_shuffle_epi8(b, pairs), mul));
            // Lanes hold groups 0 and 2, then 1 and 3: put them back in order.
            let codes = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(a, b));
            let syms = lut_avx2(&rows, _mm256_and_si256(codes, m7f));
            _mm256_storeu_si256(out.as_mut_ptr().add(idx).cast(), syms);
        }
        idx += 32;
        byte += 28;
    }
    for (i, o) in out[idx..len].iter_mut().enumerate() {
        let bit = (idx + i) * 7;
        let b = bit >> 3;
        let lo = u16::from(packed[b]);
        let hi = packed.get(b + 1).map_or(0, |&x| u16::from(x));
        *o = c2s[usize::from(((lo | (hi << 8)) >> (bit & 7)) & 0x7F)];
    }
}

/// Packs `src[i] == target_sym` into LSB-first bitmap `bm_out[..src.len().div_ceil(8)]`, clearing
/// trailing bits past `src.len()`, and returns the number of matching bytes.
///
/// # Safety
/// The CPU must support `AVX2` and `bm_out.len() >= src.len().div_ceil(8)`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn pack_eq_bytes_avx2(src: &[u8], target_sym: u8, bm_out: &mut [u8]) -> usize {
    let len = src.len();
    let nbytes = len.div_ceil(8);
    debug_assert!(bm_out.len() >= nbytes);
    let vt = _mm256_set1_epi8(target_sym as i8);
    let sp = src.as_ptr();
    let bp = bm_out.as_mut_ptr();
    let mut idx = 0usize;
    let mut rc = 0usize;
    while idx + 32 <= len {
        // SAFETY: `idx + 32 <= len` bounds both the 32-byte load and the 4-byte bitmap store.
        unsafe {
            let v = _mm256_loadu_si256(sp.add(idx).cast());
            let m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vt)) as u32;
            core::ptr::write_unaligned(bp.add(idx >> 3).cast::<u32>(), m.to_le());
            rc += m.count_ones() as usize;
        }
        idx += 32;
    }
    if idx < len {
        bm_out[idx >> 3..nbytes].fill(0);
        while idx < len {
            if src[idx] == target_sym {
                bm_out[idx >> 3] |= 1u8 << (idx & 7);
                rc += 1;
            }
            idx += 1;
        }
    }
    rc
}

/// Direct packed predicate result from two AVX2 byte compares.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn byte_predicate_mask64_avx2<const LT: bool>(src: &[u8], target: u8) -> u64 {
    use core::arch::x86_64::_mm256_cmpgt_epi8;
    let vt = _mm256_set1_epi8(target as i8);
    let bias = _mm256_set1_epi8(i8::MIN);
    let mut mask = 0u64;
    for i in 0..2 {
        // SAFETY: Caller provides 64 bytes; each iteration reads 32 of them.
        let v = unsafe { _mm256_loadu_si256(src.as_ptr().add(i * 32).cast()) };
        let cmp = if LT {
            _mm256_cmpgt_epi8(_mm256_xor_si256(vt, bias), _mm256_xor_si256(v, bias))
        } else {
            _mm256_cmpeq_epi8(v, vt)
        };
        mask |= u64::from(_mm256_movemask_epi8(cmp) as u32) << (32 * i);
    }
    mask
}

/// Packs complete groups without repeating feature detection or function calls per word.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn byte_predicate_words_avx2<const LT: bool>(
    src: &[u8],
    target: u8,
    invert: bool,
    out: &mut [MaybeUninit<u8>],
) {
    let xor = if invert { !0u64 } else { 0 };
    let mut idx = 0;
    while idx + 64 <= src.len() {
        // SAFETY: Caller guarantees output space for every complete input group.
        unsafe {
            let mask = byte_predicate_mask64_avx2::<LT>(&src[idx..idx + 64], target) ^ xor;
            out.as_mut_ptr()
                .add(idx / 8)
                .cast::<u64>()
                .write_unaligned(mask.to_le());
        }
        idx += 64;
    }
}

/// 4-way unrolled `POPCNT` for 2-bitplane `quad_counts` (256 elements per iteration).
///
/// # Safety
/// The CPU must support `POPCNT`, and `plane0` / `plane1` must hold at least `k.div_ceil(8)` bytes.
#[target_feature(enable = "popcnt")]
pub(super) unsafe fn quad_counts_x86(plane0: &[u8], plane1: &[u8], k: usize) -> [usize; 4] {
    let full_bytes = k >> 3;
    let partial_bits = k & 7;
    let p0 = plane0.as_ptr();
    let p1 = plane1.as_ptr();
    let mut pos = 0usize;
    let mut s_p0 = 0usize;
    let mut s_p1 = 0usize;
    let mut s_3 = 0usize;

    while pos + 32 <= full_bytes {
        // SAFETY: `pos + 32 <= full_bytes <= plane0.len(), plane1.len()`.
        unsafe {
            for off in [0usize, 8, 16, 24] {
                let w0 = p0.add(pos + off).cast::<u64>().read_unaligned();
                let w1 = p1.add(pos + off).cast::<u64>().read_unaligned();
                s_p0 += _popcnt64(w0 as i64) as usize;
                s_p1 += _popcnt64(w1 as i64) as usize;
                s_3 += _popcnt64((w0 & w1) as i64) as usize;
            }
        }
        pos += 32;
    }
    while pos + 8 <= full_bytes {
        // SAFETY: `pos + 8 <= full_bytes`.
        unsafe {
            let w0 = p0.add(pos).cast::<u64>().read_unaligned();
            let w1 = p1.add(pos).cast::<u64>().read_unaligned();
            s_p0 += _popcnt64(w0 as i64) as usize;
            s_p1 += _popcnt64(w1 as i64) as usize;
            s_3 += _popcnt64((w0 & w1) as i64) as usize;
        }
        pos += 8;
    }
    while pos < full_bytes {
        let b0 = plane0[pos];
        let b1 = plane1[pos];
        s_p0 += usize::from(POPCNT8[usize::from(b0)]);
        s_p1 += usize::from(POPCNT8[usize::from(b1)]);
        s_3 += usize::from(POPCNT8[usize::from(b0 & b1)]);
        pos += 1;
    }
    if partial_bits > 0 {
        let mask = (1u8 << partial_bits) - 1;
        let b0 = plane0[full_bytes] & mask;
        let b1 = plane1[full_bytes] & mask;
        s_p0 += usize::from(POPCNT8[usize::from(b0)]);
        s_p1 += usize::from(POPCNT8[usize::from(b1)]);
        s_3 += usize::from(POPCNT8[usize::from(b0 & b1)]);
    }
    let c3 = s_3;
    let c2 = s_p0 - s_3;
    let c1 = s_p1 - s_3;
    let c0 = k - (s_p0 + s_p1 - s_3);
    [c0, c1, c2, c3]
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn expand_bits16_sse(m16: u16) -> __m128i {
    // SAFETY: `MERGE_BITS_TAB` has 256 8-byte rows.
    let lo = unsafe { _mm_loadl_epi64(MERGE_BITS_TAB.0[usize::from(m16 & 0xFF)].as_ptr().cast()) };
    let hi = unsafe { _mm_loadl_epi64(MERGE_BITS_TAB.0[usize::from(m16 >> 8)].as_ptr().cast()) };
    _mm_unpacklo_epi64(lo, hi)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn build_shuf16_sse(lo: usize, hi: usize) -> __m128i {
    // SAFETY: `X86_MERGE_SHUF0` and `X86_MERGE_SHUF1` have 256 rows.
    let shuf0 = unsafe { _mm_load_si128(X86_MERGE_SHUF0.0[lo].as_ptr().cast()) };
    let shuf1 =
        _mm_slli_si128::<8>(unsafe { _mm_loadl_epi64(X86_MERGE_SHUF1.0[hi].as_ptr().cast()) });
    _mm_add_epi8(shuf0, shuf1)
}

/// 16B/step AVX2 4-way (`RawQuad`) bottom-up merge using `PSHUFB` + `VPBLENDVB`.
///
/// # Safety
/// Same bounds and raw-pointer provenance invariants as `merge_quad_raw`.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,popcnt")]
pub(super) unsafe fn merge_quad_avx2(
    plane0: &[u8],
    plane1: &[u8],
    k: usize,
    vec_mask: u8,
    leaf_c2s: [u8; 4],
    streams: [*const u8; 4],
    caps: [usize; 4],
    out_ptr: *mut u8,
) -> [usize; 4] {
    macro_rules! run {
        ($mask:literal) => {{
            // SAFETY: Each arm forwards the caller's bounds and its exact vector mask.
            unsafe {
                merge_quad_avx2_inner::<$mask>(
                    plane0, plane1, k, vec_mask, leaf_c2s, streams, caps, out_ptr,
                )
            }
        }};
    }
    if k >= 256 && matches!(vec_mask, 5 | 6 | 9 | 10) {
        // This shape has one active stream and one constant leaf in each parent half.
        return unsafe {
            merge_quad_pair_avx2(
                plane0, plane1, k, vec_mask, leaf_c2s, streams, caps, out_ptr,
            )
        };
    }
    match vec_mask {
        0 => run!(0),
        1 => run!(1),
        2 => run!(2),
        4 => run!(4),
        8 => run!(8),
        _ => run!(255),
    }
}

/// Merge one vector child per parent half with one constant-leaf blend.
/// Only the two active cursors and plane0 total need running population counts.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,popcnt")]
#[inline(never)]
unsafe fn merge_quad_pair_avx2(
    plane0: &[u8],
    plane1: &[u8],
    k: usize,
    vec_mask: u8,
    leaf_c2s: [u8; 4],
    streams: [*const u8; 4],
    caps: [usize; 4],
    out_ptr: *mut u8,
) -> [usize; 4] {
    let left = (vec_mask & 3).trailing_zeros() as usize;
    let right = (vec_mask & 0b1100).trailing_zeros() as usize;
    let mut lc = 0usize;
    let mut rc = 0usize;
    let mut ones_a = 0usize;
    let mut idx = 0usize;

    let flip_l = if left & 1 == 0 { u32::MAX } else { 0 };
    let flip_r = if right & 1 == 0 { u32::MAX } else { 0 };
    let left_leaf = _mm256_set1_epi8(leaf_c2s[left ^ 1] as i8);
    let right_leaf = _mm256_set1_epi8(leaf_c2s[right ^ 1] as i8);
    let select_byte = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let select_bit = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128,
    );
    macro_rules! expanded {
        ($bits:expr) => {{
            let x = _mm256_shuffle_epi8(_mm256_set1_epi32($bits as i32), select_byte);
            _mm256_cmpeq_epi8(_mm256_and_si256(x, select_bit), select_bit)
        }};
    }
    macro_rules! group {
        ($g:literal) => {{
            let a = plane0
                .as_ptr()
                .add(idx / 8 + 4 * $g)
                .cast::<u32>()
                .read_unaligned()
                .to_le();
            let b = plane1
                .as_ptr()
                .add(idx / 8 + 4 * $g)
                .cast::<u32>()
                .read_unaligned()
                .to_le();
            let ml = !a & (b ^ flip_l);
            let mr = a & (b ^ flip_r);
            let leaf_mask = !(ml | mr);
            let low_l = (ml & 65535).count_ones() as usize;
            let low_r = (mr & 65535).count_ones() as usize;
            let vl = load_halves_256(streams[left].add(lc), streams[left].add(lc + low_l));
            let vr = load_halves_256(streams[right].add(rc), streams[right].add(rc + low_r));
            let sl = build_shuf32_avx2(
                (ml & 255) as usize,
                ((ml >> 8) & 255) as usize,
                ((ml >> 16) & 255) as usize,
                (ml >> 24) as usize,
            );
            let sr = build_shuf32_avx2(
                (mr & 255) as usize,
                ((mr >> 8) & 255) as usize,
                ((mr >> 16) & 255) as usize,
                (mr >> 24) as usize,
            );
            let base = _mm256_and_si256(
                _mm256_blendv_epi8(left_leaf, right_leaf, expanded!(a)),
                expanded!(leaf_mask),
            );
            let result = _mm256_or_si256(
                base,
                _mm256_or_si256(_mm256_shuffle_epi8(vl, sl), _mm256_shuffle_epi8(vr, sr)),
            );
            lc += ml.count_ones() as usize;
            rc += mr.count_ones() as usize;
            ones_a += a.count_ones() as usize;
            result
        }};
    }
    while idx + 64 <= k && lc + 64 <= caps[left] && rc + 64 <= caps[right] {
        // Bound both complete source-load groups and finish every load before either store.
        unsafe {
            let a = group!(0);
            let b = group!(1);
            _mm256_storeu_si256(out_ptr.add(idx).cast(), a);
            _mm256_storeu_si256(out_ptr.add(idx + 32).cast(), b);
        }
        idx += 64;
    }

    let mut counts = [0usize; 4];
    counts[left] = lc;
    counts[right] = rc;
    counts[left ^ 1] = idx - ones_a - lc;
    counts[right ^ 1] = ones_a - rc;
    if idx < k {
        let mut tail_streams = streams;
        let mut tail_caps = caps;
        for q in [left, right] {
            // The paired guard bounds all consumed source prefixes.
            tail_streams[q] = unsafe { streams[q].add(counts[q]) };
            tail_caps[q] -= counts[q];
        }
        // Continue with the unchanged capacity-clamped generic kernel.
        let tail = unsafe {
            merge_quad_avx2_inner::<255>(
                &plane0[idx / 8..],
                &plane1[idx / 8..],
                k - idx,
                vec_mask,
                leaf_c2s,
                tail_streams,
                tail_caps,
                out_ptr.add(idx),
            )
        };
        for q in 0..4 {
            counts[q] += tail[q];
        }
    }
    counts
}

/// Specialize the common zero- or one-vector cases so leaf streams need no bounds or loads.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,popcnt")]
#[inline(never)]
unsafe fn merge_quad_avx2_inner<const MASK: u8>(
    plane0: &[u8],
    plane1: &[u8],
    k: usize,
    vec_mask: u8,
    leaf_c2s: [u8; 4],
    streams: [*const u8; 4],
    caps: [usize; 4],
    out_ptr: *mut u8,
) -> [usize; 4] {
    let vec_mask = if MASK == 255 { vec_mask } else { MASK };
    let p0 = plane0.as_ptr();
    let p1 = plane1.as_ptr();
    let v0_active = (vec_mask & 1) != 0;
    let v1_active = (vec_mask & 2) != 0;
    let v2_active = (vec_mask & 4) != 0;
    let v3_active = (vec_mask & 8) != 0;
    let vl = [
        _mm_set1_epi8(if v0_active { 0 } else { leaf_c2s[0] as i8 }),
        _mm_set1_epi8(if v1_active { 0 } else { leaf_c2s[1] as i8 }),
        _mm_set1_epi8(if v2_active { 0 } else { leaf_c2s[2] as i8 }),
        _mm_set1_epi8(if v3_active { 0 } else { leaf_c2s[3] as i8 }),
    ];
    let mut counts = [0usize; 4];
    let mut idx = 0usize;

    let vl32 = [
        _mm256_set1_epi8(if v0_active { 0 } else { leaf_c2s[0] as i8 }),
        _mm256_set1_epi8(if v1_active { 0 } else { leaf_c2s[1] as i8 }),
        _mm256_set1_epi8(if v2_active { 0 } else { leaf_c2s[2] as i8 }),
        _mm256_set1_epi8(if v3_active { 0 } else { leaf_c2s[3] as i8 }),
    ];
    let select_byte = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let select_bit = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128,
    );

    // Two groups overlap control-table and child loads. Finish all source reads
    // before either store so an active child may share the output allocation.
    if matches!(MASK, 1 | 2 | 4 | 8) {
        const GROUPS: usize = 2;
        let active = MASK.trailing_zeros() as usize;
        // Leaf quadrants need final counts, not running stream cursors.
        let mut ones_a = 0usize;
        let mut ones_b = 0usize;
        macro_rules! group {
            ($g:literal) => {{
                let a = p0
                    .add((idx >> 3) + $g * 4)
                    .cast::<u32>()
                    .read_unaligned()
                    .to_le();
                let b = p1
                    .add((idx >> 3) + $g * 4)
                    .cast::<u32>()
                    .read_unaligned()
                    .to_le();
                let masks = [!a & !b, !a & b, a & !b, a & b];
                let low = (masks[active] & 0xffff).count_ones() as usize;
                let b0 = _mm256_shuffle_epi8(_mm256_set1_epi32(a as i32), select_byte);
                let b1 = _mm256_shuffle_epi8(_mm256_set1_epi32(b as i32), select_byte);
                let b0 = _mm256_cmpeq_epi8(_mm256_and_si256(b0, select_bit), select_bit);
                let b1 = _mm256_cmpeq_epi8(_mm256_and_si256(b1, select_bit), select_bit);
                let base = _mm256_blendv_epi8(
                    _mm256_blendv_epi8(vl32[0], vl32[1], b1),
                    _mm256_blendv_epi8(vl32[2], vl32[3], b1),
                    b0,
                );
                let v = load_halves_256(
                    streams[active].add(counts[active]),
                    streams[active].add(counts[active] + low),
                );
                let mask = masks[active];
                let shuf = build_shuf32_avx2(
                    (mask & 255) as usize,
                    ((mask >> 8) & 255) as usize,
                    ((mask >> 16) & 255) as usize,
                    (mask >> 24) as usize,
                );
                let result = _mm256_or_si256(base, _mm256_shuffle_epi8(v, shuf));
                counts[active] += masks[active].count_ones() as usize;
                ones_a += a.count_ones() as usize;
                ones_b += b.count_ones() as usize;
                result
            }};
        }
        while idx + GROUPS * 32 <= k && counts[active] + GROUPS * 32 <= caps[active] {
            unsafe {
                let a = group!(0);
                let b = group!(1);

                _mm256_storeu_si256(out_ptr.add(idx).cast(), a);
                _mm256_storeu_si256(out_ptr.add(idx + 32).cast(), b);
            }
            idx += GROUPS * 32;
        }
        // Recover all quadrant counts before the bounded short/tail loops.
        // The grouped sum also stays nonnegative when both planes contain ones.
        let both = match active {
            0 => counts[active] + ones_a + ones_b - idx,
            1 => ones_b - counts[active],
            2 => ones_a - counts[active],
            _ => counts[active],
        };
        let first = ones_b - both;
        let second = ones_a - both;
        counts = [idx - (first + second + both), first, second, both];
    }
    while idx + 32 <= k {
        // SAFETY: Each plane contains four bytes for these 32 output positions.
        let m0 = unsafe { p0.add(idx >> 3).cast::<u32>().read_unaligned() }.to_le();
        let m1 = unsafe { p1.add(idx >> 3).cast::<u32>().read_unaligned() }.to_le();
        let mq = [!m0 & !m1, !m0 & m1, m0 & !m1, m0 & m1];
        let mut lo_pop = [0usize; 4];
        let mut bounded = true;
        for q in 0..4 {
            if (vec_mask & (1 << q)) != 0 {
                lo_pop[q] = (mq[q] & 0xFFFF).count_ones() as usize;
                bounded &= counts[q] + lo_pop[q] + 16 <= caps[q];
            }
        }
        if !bounded {
            break;
        }
        let mut acc = if vec_mask == 0x0F {
            _mm256_setzero_si256()
        } else {
            let b0 = _mm256_shuffle_epi8(_mm256_set1_epi32(m0 as i32), select_byte);
            let b1 = _mm256_shuffle_epi8(_mm256_set1_epi32(m1 as i32), select_byte);
            let b0 = _mm256_cmpeq_epi8(_mm256_and_si256(b0, select_bit), select_bit);
            let b1 = _mm256_cmpeq_epi8(_mm256_and_si256(b1, select_bit), select_bit);
            _mm256_blendv_epi8(
                _mm256_blendv_epi8(vl32[0], vl32[1], b1),
                _mm256_blendv_epi8(vl32[2], vl32[3], b1),
                b0,
            )
        };
        for q in 0..4 {
            if (vec_mask & (1 << q)) != 0 {
                // SAFETY: The guard above bounds both 16-byte loads. Each half consumes
                // its own compact prefix, preserving in-place merge ordering.
                unsafe {
                    let v = load_halves_256(
                        streams[q].add(counts[q]),
                        streams[q].add(counts[q] + lo_pop[q]),
                    );
                    let shuf = build_shuf32_avx2(
                        (mq[q] & 0xFF) as usize,
                        ((mq[q] >> 8) & 0xFF) as usize,
                        ((mq[q] >> 16) & 0xFF) as usize,
                        (mq[q] >> 24) as usize,
                    );
                    acc = _mm256_or_si256(acc, _mm256_shuffle_epi8(v, shuf));
                }
            }
            counts[q] += mq[q].count_ones() as usize;
        }
        // SAFETY: The loop bounds this complete 32-byte output store.
        unsafe { _mm256_storeu_si256(out_ptr.add(idx).cast(), acc) };
        idx += 32;
    }

    while idx + 16 <= k {
        if (v0_active && counts[0] + 16 > caps[0])
            || (v1_active && counts[1] + 16 > caps[1])
            || (v2_active && counts[2] + 16 > caps[2])
            || (v3_active && counts[3] + 16 > caps[3])
        {
            break;
        }
        // SAFETY: `idx + 16 <= k` bounds 2-byte plane reads and 16-byte output store; each active
        // stream has at least 16 bytes remaining.
        unsafe {
            let m0 = p0.add(idx >> 3).cast::<u16>().read_unaligned().to_le();
            let m1 = p1.add(idx >> 3).cast::<u16>().read_unaligned().to_le();
            let mq = [!m0 & !m1, !m0 & m1, m0 & !m1, m0 & m1];
            let mut acc = if vec_mask == 0x0F {
                _mm_setzero_si128()
            } else {
                let b0 = expand_bits16_sse(m0);
                let b1 = expand_bits16_sse(m1);
                let v01 = _mm_blendv_epi8(vl[0], vl[1], b1);
                let v23 = _mm_blendv_epi8(vl[2], vl[3], b1);
                _mm_blendv_epi8(v01, v23, b0)
            };
            if v0_active {
                let shuf = build_shuf16_sse(usize::from(mq[0] & 0xFF), usize::from(mq[0] >> 8));
                let v = _mm_loadu_si128(streams[0].add(counts[0]).cast());
                acc = _mm_or_si128(acc, _mm_shuffle_epi8(v, shuf));
            }
            if v1_active {
                let shuf = build_shuf16_sse(usize::from(mq[1] & 0xFF), usize::from(mq[1] >> 8));
                let v = _mm_loadu_si128(streams[1].add(counts[1]).cast());
                acc = _mm_or_si128(acc, _mm_shuffle_epi8(v, shuf));
            }
            if v2_active {
                let shuf = build_shuf16_sse(usize::from(mq[2] & 0xFF), usize::from(mq[2] >> 8));
                let v = _mm_loadu_si128(streams[2].add(counts[2]).cast());
                acc = _mm_or_si128(acc, _mm_shuffle_epi8(v, shuf));
            }
            if v3_active {
                let shuf = build_shuf16_sse(usize::from(mq[3] & 0xFF), usize::from(mq[3] >> 8));
                let v = _mm_loadu_si128(streams[3].add(counts[3]).cast());
                acc = _mm_or_si128(acc, _mm_shuffle_epi8(v, shuf));
            }
            _mm_storeu_si128(out_ptr.add(idx).cast(), acc);
            counts[0] += _popcnt64(i64::from(mq[0])) as usize;
            counts[1] += _popcnt64(i64::from(mq[1])) as usize;
            counts[2] += _popcnt64(i64::from(mq[2])) as usize;
            counts[3] += _popcnt64(i64::from(mq[3])) as usize;
        }
        idx += 16;
    }

    // SAFETY: Caller guarantees valid pointer/slice bounds; tail clamps within `caps[q]`.
    unsafe {
        merge_quad_tail_scalar(
            plane0, plane1, idx, k, vec_mask, leaf_c2s, streams, caps, counts, out_ptr,
        )
    }
}

/// 16B/step AVX2 1-pass 4-way (`RawQuad`) partition using `COMPRESS_RIGHT_TAB`.
///
/// # Safety
/// The CPU must support `AVX2`, `plane0_out`/`plane1_out` must hold `ranks.len().div_ceil(8)`
/// bytes, and each active `out_ptrs[q]` must hold `ranks.len() + PARTITION_SLACK` writable bytes.
#[expect(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn part_quad_avx2(
    ranks: &[u8],
    piv_l: u8,
    piv_p: u8,
    piv_r: u8,
    plane0_out: &mut [u8],
    plane1_out: &mut [u8],
    emit_mask: u8,
    out_ptrs: [*mut u8; 4],
) -> [usize; 4] {
    let len = ranks.len();
    let nbytes = len.div_ceil(8);
    debug_assert!(plane0_out.len() >= nbytes && plane1_out.len() >= nbytes);
    let rp = ranks.as_ptr();
    let p0 = plane0_out.as_mut_ptr();
    let p1 = plane1_out.as_mut_ptr();
    let vpiv_l = _mm_set1_epi8(piv_l as i8);
    let vpiv_p = _mm_set1_epi8(piv_p as i8);
    let vpiv_r = _mm_set1_epi8(piv_r as i8);
    let mut counts = [0usize; 4];
    let mut idx = 0usize;

    while idx + 16 <= len {
        // SAFETY: `idx + 16 <= len` bounds loads and 2-byte plane stores; each active output has
        // at least 8 bytes of slack past `len`.
        unsafe {
            let vec = _mm_loadu_si128(rp.add(idx).cast());
            let cmp0 = _mm_cmpeq_epi8(_mm_min_epu8(vec, vpiv_p), vpiv_p);
            let vpiv1 = _mm_blendv_epi8(vpiv_l, vpiv_r, cmp0);
            let cmp1 = _mm_cmpeq_epi8(_mm_min_epu8(vec, vpiv1), vpiv1);
            let m0 = _mm_movemask_epi8(cmp0) as u16;
            let m1 = _mm_movemask_epi8(cmp1) as u16;
            core::ptr::write_unaligned(p0.add(idx >> 3).cast::<u16>(), m0.to_le());
            core::ptr::write_unaligned(p1.add(idx >> 3).cast::<u16>(), m1.to_le());

            let m0_lo = usize::from(m0 & 0xFF);
            let m1_lo = usize::from(m1 & 0xFF);
            let quad_lo = [
                (!m0_lo & !m1_lo) & 0xFF,
                (!m0_lo & m1_lo) & 0xFF,
                (m0_lo & !m1_lo) & 0xFF,
                (m0_lo & m1_lo) & 0xFF,
            ];
            for q in 0..4 {
                if ((emit_mask >> q) & 1) != 0 {
                    let shuf = _mm_loadl_epi64(COMPRESS_RIGHT_TAB.0[quad_lo[q]].as_ptr().cast());
                    _mm_storel_epi64(
                        out_ptrs[q].add(counts[q]).cast(),
                        _mm_shuffle_epi8(vec, shuf),
                    );
                }
                counts[q] += usize::from(POPCNT8[quad_lo[q]]);
            }

            let vhi = _mm_srli_si128::<8>(vec);
            let m0_hi = usize::from(m0 >> 8);
            let m1_hi = usize::from(m1 >> 8);
            let quad_hi = [
                (!m0_hi & !m1_hi) & 0xFF,
                (!m0_hi & m1_hi) & 0xFF,
                (m0_hi & !m1_hi) & 0xFF,
                (m0_hi & m1_hi) & 0xFF,
            ];
            for q in 0..4 {
                if ((emit_mask >> q) & 1) != 0 {
                    let shuf = _mm_loadl_epi64(COMPRESS_RIGHT_TAB.0[quad_hi[q]].as_ptr().cast());
                    _mm_storel_epi64(
                        out_ptrs[q].add(counts[q]).cast(),
                        _mm_shuffle_epi8(vhi, shuf),
                    );
                }
                counts[q] += usize::from(POPCNT8[quad_hi[q]]);
            }
        }
        idx += 16;
    }

    if idx < len {
        plane0_out[idx >> 3..nbytes].fill(0);
        plane1_out[idx >> 3..nbytes].fill(0);
        while idx < len {
            let r = ranks[idx];
            let b0 = u8::from(r >= piv_p);
            let b1 = if b0 != 0 {
                u8::from(r >= piv_r)
            } else {
                u8::from(r >= piv_l)
            };
            let bit = 1u8 << (idx & 7);
            if b0 != 0 {
                plane0_out[idx >> 3] |= bit;
            }
            if b1 != 0 {
                plane1_out[idx >> 3] |= bit;
            }
            let q = usize::from((b0 << 1) | b1);
            let c = counts[q];
            counts[q] = c + 1;
            if ((emit_mask >> q) & 1) != 0 {
                // SAFETY: `c < len` and `out_ptrs[q]` holds `len + PARTITION_SLACK`.
                unsafe { *out_ptrs[q].add(c) = r };
            }
            idx += 1;
        }
    }
    counts
}

/// 16B/step AVX2 fused 2-level 3-leaf merge (`merge_cst_cstcst`).
///
/// # Safety
/// `bm_p.len() * 8 >= k` and `out_ptr` is valid for `k` byte writes.
#[target_feature(enable = "avx2,popcnt")]
pub(super) unsafe fn merge_cst_cstcst_avx2<const INVERT: bool>(
    bm_p: &[u8],
    bm_c: &[u8],
    k: usize,
    cst_sym: u8,
    s1: u8,
    s2: u8,
    out_ptr: *mut u8,
) -> usize {
    let ones = _mm_set1_epi8(-1);
    let vcst = _mm_set1_epi8(cst_sym as i8);
    let vs1 = _mm_set1_epi8(s1 as i8);
    let vs2 = _mm_set1_epi8(s2 as i8);
    let bp = bm_p.as_ptr();
    let bc = bm_c.as_ptr();
    let c_len = bm_c.len();
    let mut c_bit = 0usize;
    let mut idx = 0usize;

    while idx + 16 <= k && (c_bit >> 3) + 3 <= c_len {
        // SAFETY: `idx + 16 <= k` bounds 2-byte `bm_p` read and 16-byte store; `(c_bit >> 3) + 3 <= c_len`
        // bounds the 3-byte `bm_c` read.
        unsafe {
            let raw = bp.add(idx >> 3).cast::<u16>().read_unaligned().to_le();
            let m_child = if INVERT { !raw } else { raw };
            let nc = _popcnt64(i64::from(m_child)) as usize;
            let byte_off = c_bit >> 3;
            let w = u32::from(*bc.add(byte_off))
                | (u32::from(*bc.add(byte_off + 1)) << 8)
                | (u32::from(*bc.add(byte_off + 2)) << 16);
            let bits_c = (w >> (c_bit & 7)) as u16;
            let c_mask = expand_bits16_sse(bits_c);
            let c_syms = _mm_blendv_epi8(vs1, vs2, c_mask);
            let shuf = build_shuf16_sse(usize::from(m_child & 0xFF), usize::from(m_child >> 8));
            let rv = _mm_shuffle_epi8(c_syms, shuf);
            let rc = _mm_shuffle_epi8(vcst, _mm_xor_si128(shuf, ones));
            _mm_storeu_si128(out_ptr.add(idx).cast(), _mm_or_si128(rv, rc));
            c_bit += nc;
        }
        idx += 16;
    }

    // SAFETY: Caller guarantees `bm_p` and `out_ptr` bounds; tail clamps `bm_c` reads.
    unsafe {
        merge_cst_cstcst_tail_scalar::<INVERT>(bm_p, bm_c, idx, k, c_bit, cst_sym, s1, s2, out_ptr)
    }
}

/// Counts `[w == 0, w == 1, w == 2, w == 3, w == 8]` where `w = (b ^ flip).count_ones()` across
/// `bytes`, 32 bytes per AVX2 `VPSHUFB` nibble-popcount step.
///
/// # Safety
/// The CPU must support `AVX2`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn count_pop01238_bytes_avx2(bytes: &[u8], flip: u8) -> [usize; 5] {
    let vflip = _mm256_set1_epi8(flip as i8);
    let lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let m0f = _mm256_set1_epi8(0x0F);
    let c0 = _mm256_setzero_si256();
    let c1 = _mm256_set1_epi8(1);
    let c2 = _mm256_set1_epi8(2);
    let c3 = _mm256_set1_epi8(3);
    let c8 = _mm256_set1_epi8(8);
    let mut totals = [0usize; 5];
    let mut idx = 0usize;
    let ptr = bytes.as_ptr();
    while idx + 32 <= bytes.len() {
        // SAFETY: `idx + 32 <= bytes.len()`.
        let v = _mm256_xor_si256(unsafe { _mm256_loadu_si256(ptr.add(idx).cast()) }, vflip);
        let lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(v, m0f));
        let hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16::<4>(v), m0f));
        let p = _mm256_add_epi8(lo, hi);
        totals[0] += (_mm256_movemask_epi8(_mm256_cmpeq_epi8(p, c0)) as u32).count_ones() as usize;
        totals[1] += (_mm256_movemask_epi8(_mm256_cmpeq_epi8(p, c1)) as u32).count_ones() as usize;
        totals[2] += (_mm256_movemask_epi8(_mm256_cmpeq_epi8(p, c2)) as u32).count_ones() as usize;
        totals[3] += (_mm256_movemask_epi8(_mm256_cmpeq_epi8(p, c3)) as u32).count_ones() as usize;
        totals[4] += (_mm256_movemask_epi8(_mm256_cmpeq_epi8(p, c8)) as u32).count_ones() as usize;
        idx += 32;
    }
    for &b in &bytes[idx..] {
        match POPCNT8[usize::from(b ^ flip)] {
            0 => totals[0] += 1,
            1 => totals[1] += 1,
            2 => totals[2] += 1,
            3 => totals[3] += 1,
            8 => totals[4] += 1,
            _ => {}
        }
    }
    totals
}

/// Returns `true` iff every byte in `bytes` equals `expected`, scanning 32 bytes per AVX2 step.
///
/// # Safety
/// The CPU must support `AVX2`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn all_bytes_eq_avx2(bytes: &[u8], expected: u8) -> bool {
    let ve = _mm256_set1_epi8(expected as i8);
    let ptr = bytes.as_ptr();
    let mut idx = 0usize;
    while idx + 32 <= bytes.len() {
        // SAFETY: `idx + 32 <= bytes.len()`.
        let v = unsafe { _mm256_loadu_si256(ptr.add(idx).cast()) };
        if _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, ve)) != -1 {
            return false;
        }
        idx += 32;
    }
    bytes[idx..].iter().all(|&b| b == expected)
}

/// Scans `bytes` 32 bytes per AVX2 step against the 256-bit `unseen_bm`, updating `counts` for
/// any unseen symbol hit and stopping early once `unseen_hits > max_unseen`.
///
/// # Safety
/// The CPU must support `AVX2`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn patch_unseen_counts_avx2(
    bytes: &[u8],
    unseen_bm: &[u8; 32],
    counts: &mut [u64; 256],
    max_unseen: usize,
) -> usize {
    // SAFETY: `unseen_bm` is 32 bytes.
    let bm_lo = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(unseen_bm.as_ptr().cast()) });
    let bm_hi =
        _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(unseen_bm.as_ptr().add(16).cast()) });
    let bit_tbl = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128,
    );
    let m0f = _mm256_set1_epi8(0x0F);
    let m07 = _mm256_set1_epi8(0x07);
    let zero = _mm256_setzero_si256();
    let ptr = bytes.as_ptr();
    let mut idx = 0usize;
    let mut unseen_hits = 0usize;

    while idx + 32 <= bytes.len() {
        // SAFETY: `idx + 32 <= bytes.len()`.
        let v = unsafe { _mm256_loadu_si256(ptr.add(idx).cast()) };
        let byte_idx = _mm256_and_si256(_mm256_srli_epi16::<3>(v), m0f);
        let lo_byte = _mm256_shuffle_epi8(bm_lo, byte_idx);
        let hi_byte = _mm256_shuffle_epi8(bm_hi, byte_idx);
        let bm_byte = _mm256_blendv_epi8(lo_byte, hi_byte, v);
        let bit_val = _mm256_shuffle_epi8(bit_tbl, _mm256_and_si256(v, m07));
        let is_zero = _mm256_cmpeq_epi8(_mm256_and_si256(bm_byte, bit_val), zero);
        let mut hit = !(_mm256_movemask_epi8(is_zero) as u32);
        while hit != 0 {
            let tz = hit.trailing_zeros() as usize;
            counts[usize::from(bytes[idx + tz])] += 1;
            unseen_hits += 1;
            if unseen_hits > max_unseen {
                return unseen_hits;
            }
            hit &= hit - 1;
        }
        idx += 32;
    }

    for &b in &bytes[idx..] {
        if (unseen_bm[usize::from(b) >> 3] >> (b & 7)) & 1 != 0 {
            counts[usize::from(b)] += 1;
            unseen_hits += 1;
            if unseen_hits > max_unseen {
                return unseen_hits;
            }
        }
    }
    unseen_hits
}

/// Reverses `words_rev` (`u16` words) and writes them in little-endian byte order to `dst_bytes`,
/// 16 words (32 bytes) per AVX2 step.
///
/// # Safety
/// The CPU must support `AVX2` and `dst_bytes` must be valid for `words_rev.len() * 2` writes.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn reverse_copy_u16_le_avx2(words_rev: &[u16], dst_bytes: *mut u8) {
    let shuf = _mm256_setr_epi8(
        14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9, 6, 7,
        4, 5, 2, 3, 0, 1,
    );
    let mut rem = words_rev.len();
    let mut out = dst_bytes;
    while rem >= 16 {
        rem -= 16;
        // SAFETY: `rem + 16 <= words_rev.len()` and `out` has at least 32 bytes left.
        unsafe {
            let v = _mm256_loadu_si256(words_rev.as_ptr().add(rem).cast());
            let s = _mm256_shuffle_epi8(v, shuf);
            let r = _mm256_permute2x128_si256::<0x01>(s, s);
            _mm256_storeu_si256(out.cast(), r);
            out = out.add(32);
        }
    }
    for &word in words_rev[..rem].iter().rev() {
        let le = word.to_le_bytes();
        // SAFETY: `out` has 2 bytes left per remaining word.
        unsafe {
            *out = le[0];
            *out.add(1) = le[1];
            out = out.add(2);
        }
    }
}

/// # Safety
/// The target features are available and `known.len()` is in `1..=4`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn patch_unseen_small_avx2(
    bytes: &[u8],
    known: &[u8],
    counts: &mut [u64; 256],
    max_unseen: usize,
) -> usize {
    macro_rules! run {
        ($n:literal) => {
            unsafe { patch_unseen_small_avx2_inner::<$n>(bytes, known, counts, max_unseen) }
        };
    }
    // SAFETY: This function's feature and known-alphabet preconditions also hold for the
    // const-specialized implementation selected here.
    match known.len() {
        1 => run!(1),
        2 => run!(2),
        3 => run!(3),
        4 => run!(4),
        _ => unreachable!(),
    }
}
#[target_feature(enable = "avx2")]
unsafe fn patch_unseen_small_avx2_inner<const N: usize>(
    bytes: &[u8],
    known: &[u8],
    counts: &mut [u64; 256],
    max_unseen: usize,
) -> usize {
    let values: [__m256i; N] = core::array::from_fn(|i| _mm256_set1_epi8(known[i] as i8));
    let mut idx = 0;
    let mut unseen_hits = 0;
    while idx + 32 <= bytes.len() {
        // SAFETY: The loop reads a complete vector strictly within `bytes`.
        let values_in = unsafe { _mm256_loadu_si256(bytes.as_ptr().add(idx).cast()) };
        let mut seen = _mm256_setzero_si256();
        for &value in &values {
            seen = _mm256_or_si256(seen, _mm256_cmpeq_epi8(values_in, value));
        }
        // Keep the original alphabet fixed even after patching an unseen symbol. Enumerate
        // hits in input order so the cap stops at precisely the scalar scan's occurrence.
        let mut hit = !(_mm256_movemask_epi8(seen) as u32);
        while hit != 0 {
            let pos = hit.trailing_zeros() as usize;
            counts[usize::from(bytes[idx + pos])] += 1;
            unseen_hits += 1;
            if unseen_hits > max_unseen {
                return unseen_hits;
            }
            hit &= hit - 1;
        }
        idx += 32;
    }
    for &byte in &bytes[idx..] {
        if !known.contains(&byte) {
            counts[usize::from(byte)] += 1;
            unseen_hits += 1;
            if unseen_hits > max_unseen {
                return unseen_hits;
            }
        }
    }
    unseen_hits
}

/// Three-leaf merge using one BMI2 deposit and two table-free AVX2 masks per 32 outputs.
/// Missing child bits are zero, matching the scalar corrupt-input fallback.
///
/// # Safety
/// AVX2, BMI2 and POPCNT are available, `bm_p` covers `k` bits, and `out_ptr` holds `k` bytes.
#[target_feature(enable = "avx2,bmi2,popcnt")]
pub(super) unsafe fn merge_cst_cstcst_pdep_avx2<const INVERT: bool>(
    bm_p: &[u8],
    bm_c: &[u8],
    k: usize,
    cst_sym: u8,
    s1: u8,
    s2: u8,
    out_ptr: *mut u8,
) -> usize {
    use core::arch::x86_64::_pdep_u64;
    let vcst = _mm256_set1_epi8(cst_sym as i8);
    let vs1 = _mm256_set1_epi8(s1 as i8);
    let vs2 = _mm256_set1_epi8(s2 as i8);
    let shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bitmask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128,
    );
    let mut idx = 0;
    let mut c_bit = 0;
    while idx + 32 <= k {
        // SAFETY: A complete 32-output chunk has four readable parent bitmap bytes.
        let raw = unsafe { bm_p.as_ptr().add(idx / 8).cast::<u32>().read_unaligned() }.to_le();
        let mask = if INVERT { !raw } else { raw };
        let nc = mask.count_ones() as usize;
        let byte_off = c_bit / 8;
        let shift = c_bit & 7;
        let word = if byte_off + 5 <= bm_c.len() {
            // SAFETY: This branch has all five bytes needed for up to 32 unaligned child bits.
            unsafe {
                u64::from(
                    bm_c.as_ptr()
                        .add(byte_off)
                        .cast::<u32>()
                        .read_unaligned()
                        .to_le(),
                ) | (u64::from(bm_c[byte_off + 4]) << 32)
            }
        } else {
            let mut w = 0;
            for i in 0..5.min(bm_c.len().saturating_sub(byte_off)) {
                w |= u64::from(bm_c[byte_off + i]) << (i * 8);
            }
            w
        };
        // Deposit child selections into the parent slots, then expand both masks in parallel
        // without the shuffle-control and bit-expansion table loads of the 16-byte kernel.
        let child = _pdep_u64(word >> shift, u64::from(mask)) as u32;
        let p = _mm256_shuffle_epi8(_mm256_set1_epi32(mask as i32), shuf);
        let c = _mm256_shuffle_epi8(_mm256_set1_epi32(child as i32), shuf);
        let p = _mm256_cmpeq_epi8(_mm256_and_si256(p, bitmask), bitmask);
        let c = _mm256_cmpeq_epi8(_mm256_and_si256(c, bitmask), bitmask);
        let childsym = _mm256_blendv_epi8(vs1, vs2, c);
        let output = _mm256_blendv_epi8(vcst, childsym, p);
        // SAFETY: `idx + 32 <= k`, with no store beyond the exact output length.
        unsafe { _mm256_storeu_si256(out_ptr.add(idx).cast(), output) };
        c_bit += nc;
        idx += 32;
    }
    // SAFETY: The original bitmap/output bounds still hold for the remaining fewer than 32 bytes.
    unsafe {
        merge_cst_cstcst_tail_scalar::<INVERT>(bm_p, bm_c, idx, k, c_bit, cst_sym, s1, s2, out_ptr)
    }
}

// Older AMD BMI2 implementations have expensive PDEP. Keep the existing shuffle kernel there
// and on unknown vendors; the wider kernel is enabled for Intel and AMD Zen 3 or newer.
// LLVM's Znver2/Znver3 scheduling models and Intel's optimization manual document this split.
fn pdep_cpu_policy(vendor: [u32; 3], signature: u32) -> bool {
    const INTEL: [u32; 3] = [0x756e_6547, 0x4965_6e69, 0x6c65_746e];
    const AMD: [u32; 3] = [0x6874_7541, 0x6974_6e65, 0x444d_4163];
    if vendor == INTEL {
        return true;
    }
    let base = (signature >> 8) & 15;
    let family = base
        + if base == 15 {
            (signature >> 20) & 255
        } else {
            0
        };
    vendor == AMD && family >= 0x19
}
#[cfg(feature = "std")]
fn fast_pdep_cpu() -> bool {
    use core::arch::x86_64::__cpuid_count;
    #[allow(unused_unsafe, reason = "CPUID is unsafe at the crate's MSRV")]
    // SAFETY: Every x86-64 CPU provides these CPUID leaves.
    let (root, leaf1) = unsafe { (__cpuid_count(0, 0), __cpuid_count(1, 0)) };
    pdep_cpu_policy([root.ebx, root.edx, root.ecx], leaf1.eax)
}
#[cfg(test)]
#[test]
fn pdep_cpu_policy_keeps_older_amd_and_unknown_vendors_on_shuffles() {
    let intel = [0x756e_6547, 0x4965_6e69, 0x6c65_746e];
    let amd = [0x6874_7541, 0x6974_6e65, 0x444d_4163];
    assert!(pdep_cpu_policy(intel, 6 << 8));
    for family in [0x15u32, 0x17, 0x18, 0x19, 0x1a] {
        let signature = 0xf00 | ((family - 0xf) << 20);
        assert_eq!(pdep_cpu_policy(amd, signature), family >= 0x19);
    }
    assert!(!pdep_cpu_policy([0, 0, 0], 0x00a0_0f00));
}

/// Left ranks ascend at the start; right ranks descend at the end of each 16-rank group.
#[repr(align(16))]
struct AlignedTab16([[u8; 16]; 256]);

#[repr(align(32))]
// Every shifted 16-byte load starts at 0..=8 and ends before byte 24 of its 32-byte row.
struct AlignedTab32([[u8; 32]; 256]);

const fn build_p16rev_taba() -> AlignedTab16 {
    let mut tab = [[0u8; 16]; 256];
    let mut m0 = 0usize;
    while m0 < 256 {
        let mut lp = 0usize;
        let mut rp = 15usize;
        let mut k = 0usize;
        while k < 8 {
            if ((m0 >> k) & 1) != 0 {
                tab[m0][rp] = k as u8;
                rp = rp.wrapping_sub(1);
            } else {
                tab[m0][lp] = k as u8;
                lp += 1;
            }
            k += 1;
        }
        m0 += 1;
    }
    AlignedTab16(tab)
}

const fn build_p16rev_tabb0() -> AlignedTab32 {
    let mut tab = [[0u8; 32]; 256];
    let mut m1 = 0usize;
    while m1 < 256 {
        let mut lp = 8usize;
        let mut rp = 15usize;
        let mut k = 0usize;
        while k < 8 {
            if ((m1 >> k) & 1) != 0 {
                tab[m1][rp] = (8 + k) as u8;
                rp = rp.wrapping_sub(1);
            } else {
                tab[m1][lp] = (8 + k) as u8;
                lp += 1;
            }
            k += 1;
        }
        m1 += 1;
    }
    AlignedTab32(tab)
}

static P16REV_TABA: AlignedTab16 = build_p16rev_taba();
static P16REV_TABB0: AlignedTab32 = build_p16rev_tabb0();

#[path = "x86_leaf.rs"]
mod leaf;
pub(super) use leaf::partition_leaf_child_avx2;

/// Counts byte-valued booleans exactly, rejecting any byte greater than one.
/// # Safety
/// CPU supports target features. Loads remain strictly inside the input slice.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn count_zero_one_bytes_avx2(bytes: &[u8]) -> Option<usize> {
    use core::arch::x86_64::{
        _mm256_add_epi64, _mm256_and_si256, _mm256_loadu_si256, _mm256_sad_epu8, _mm256_set1_epi8,
        _mm256_setzero_si256, _mm256_storeu_si256, _mm256_testz_si256,
    };
    let zero = _mm256_setzero_si256();
    let mut sum = zero;
    let high_bits = _mm256_set1_epi8(-2);
    let mut offset = 0usize;
    while offset + 32 <= bytes.len() {
        // SAFETY: this complete vector is inside bytes.
        let v = unsafe { _mm256_loadu_si256(bytes.as_ptr().add(offset).cast()) };
        let invalid = _mm256_and_si256(v, high_bits);
        if _mm256_testz_si256(invalid, invalid) == 0 {
            return None;
        }
        sum = _mm256_add_epi64(sum, _mm256_sad_epu8(v, zero));
        offset += 32;
    }
    let mut lanes = [0u64; 4];
    // SAFETY: lanes holds exactly one complete vector of output bytes.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sum) };
    let mut ones = lanes.into_iter().sum::<u64>() as usize;
    for &byte in &bytes[offset..] {
        if byte > 1 {
            return None;
        }
        ones += usize::from(byte);
    }
    Some(ones)
}

/// Verifies a constant input with four bounded vectors per bulk iteration.
/// # Safety
/// CPU supports the target features. All loads remain inside `bytes`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn all_equal_avx2(bytes: &[u8], symbol: u8) -> bool {
    use core::arch::x86_64::{
        _mm256_loadu_si256, _mm256_or_si256, _mm256_set1_epi8, _mm256_testz_si256, _mm256_xor_si256,
    };
    let value = _mm256_set1_epi8(symbol as i8);
    let mut at = 0usize;
    while at + 128 <= bytes.len() {
        // SAFETY: all four vectors are inside the slice.
        let diff = unsafe {
            let a = _mm256_loadu_si256(bytes.as_ptr().add(at).cast());
            let b = _mm256_loadu_si256(bytes.as_ptr().add(at + 32).cast());
            let c = _mm256_loadu_si256(bytes.as_ptr().add(at + 64).cast());
            let d = _mm256_loadu_si256(bytes.as_ptr().add(at + 96).cast());
            _mm256_or_si256(
                _mm256_or_si256(_mm256_xor_si256(a, value), _mm256_xor_si256(b, value)),
                _mm256_or_si256(_mm256_xor_si256(c, value), _mm256_xor_si256(d, value)),
            )
        };
        if _mm256_testz_si256(diff, diff) == 0 {
            return false;
        }
        at += 128;
    }
    while at + 32 <= bytes.len() {
        // SAFETY: the complete vector is inside the slice.
        let diff = _mm256_xor_si256(
            unsafe { _mm256_loadu_si256(bytes.as_ptr().add(at).cast()) },
            value,
        );
        if _mm256_testz_si256(diff, diff) == 0 {
            return false;
        }
        at += 32;
    }
    bytes[at..].iter().all(|&b| b == symbol)
}

/// Applies a byte XOR while copying into a disjoint, sufficiently large uninitialized slice.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn copy_xor_bytes_avx2(
    src: &[u8],
    xor: u8,
    out: &mut [core::mem::MaybeUninit<u8>],
) {
    let mask = _mm256_set1_epi8(xor as i8);
    let mut i = 0usize;
    let sp = src.as_ptr();
    let dp = out.as_mut_ptr().cast::<u8>();
    macro_rules! group {
        ($offset:literal) => {{
            let value = _mm256_loadu_si256(sp.add(i + $offset).cast());
            _mm256_storeu_si256(dp.add(i + $offset).cast(), _mm256_xor_si256(value, mask));
        }};
    }
    while i + 128 <= src.len() {
        // SAFETY: The guard bounds all four loads and stores; caller supplies disjoint slices.
        unsafe {
            group!(0);
            group!(32);
            group!(64);
            group!(96);
        }
        i += 128;
    }
    while i + 32 <= src.len() {
        // SAFETY: The guard bounds this complete vector read and write.
        unsafe {
            group!(0);
        }
        i += 32;
    }
    let word_mask = u64::from_ne_bytes([xor; 8]);
    while i + 8 <= src.len() {
        // SAFETY: Read/write one complete word, with no alignment requirement.
        unsafe {
            dp.add(i)
                .cast::<u64>()
                .write_unaligned(sp.add(i).cast::<u64>().read_unaligned() ^ word_mask);
        }
        i += 8;
    }
    while i < src.len() {
        // SAFETY: Read/write exactly the remaining byte in bounds.
        unsafe {
            dp.add(i).write(sp.add(i).read() ^ xor);
        }
        i += 1;
    }
}

/// # Safety
/// AVX2 is available, shift is 1..63, and src is initialized with length divisible by 8.
/// The output is disjoint with at least `src.len()` writable bytes. Carry holds shift low bits.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn copy_shift_words_avx2(
    src: &[u8],
    invert: bool,
    shift: u32,
    carry: u64,
    out: &mut [core::mem::MaybeUninit<u8>],
) -> u64 {
    use core::arch::x86_64::{
        _mm_cvtsi128_si64, _mm256_permute4x64_epi64, _mm256_set1_epi64x, _mm256_sllv_epi64,
        _mm256_srlv_epi64,
    };
    let sl = _mm256_set1_epi64x(i64::from(shift));
    let sr = _mm256_set1_epi64x(i64::from(64 - shift));
    let xor = _mm256_set1_epi8(if invert { -1 } else { 0 });
    let mut previous = _mm256_set1_epi64x(carry as i64);
    let mut at = 0usize;
    while at + 32 <= src.len() {
        // SAFETY: Complete initialized input and writable output vectors fit the loop guard.
        unsafe {
            let word = _mm256_xor_si256(_mm256_loadu_si256(src.as_ptr().add(at).cast()), xor);
            let high = _mm256_srlv_epi64(word, sr);
            let prev = _mm256_blend_epi32::<3>(_mm256_permute4x64_epi64::<0x90>(high), previous);
            let result = _mm256_or_si256(_mm256_sllv_epi64(word, sl), prev);
            _mm256_storeu_si256(out.as_mut_ptr().add(at).cast(), result);
            previous = _mm256_permute4x64_epi64::<0xFF>(high);
        }
        at += 32;
    }
    let mut carry = _mm_cvtsi128_si64(_mm256_castsi256_si128(previous)) as u64;
    let xor = if invert { u64::MAX } else { 0 };
    while at < src.len() {
        // SAFETY: The remaining input is an exact number of complete words, and output fits.
        unsafe {
            let word = src.as_ptr().add(at).cast::<u64>().read_unaligned().to_le() ^ xor;
            out.as_mut_ptr()
                .add(at)
                .cast::<u64>()
                .write_unaligned((carry | (word << shift)).to_le());
            carry = word >> (64 - shift);
        }
        at += 8;
    }
    carry
}

include!("x86_encode_spine.rs");

#[cfg(test)]
mod popcount_tests {
    use super::*;

    #[test]
    fn test_avx2_popcount_exact_sources_and_dirty_tails() {
        let f = features();
        if !(f.avx2 && f.popcnt) {
            return;
        }
        let run = || {
            let mut state = 0x8a5c_d789_635d_2dff_u64;
            for k in (0usize..=1025).chain([
                2047, 2048, 2049, 4095, 4096, 4097, 8191, 8192, 8193, 16383, 16384, 16385, 32767,
                32768, 32769, 65535, 65536, 65537, 131_071, 131_072, 131_073, 1_048_575, 1_048_576,
            ]) {
                for off in [1usize, 15, 63] {
                    for pattern in 0..3 {
                        let mut data = alloc::vec![0u8;off+k.div_ceil(8)].into_boxed_slice();
                        for b in &mut data {
                            state ^= state << 13;
                            state ^= state >> 7;
                            state ^= state << 17;
                            *b = match pattern {
                                0 => 0,
                                1 => 255,
                                _ => state as u8,
                            };
                        }
                        let bm = &data[off..];
                        let expected = (0..k).filter(|i| bm[i / 8] >> (i % 8) & 1 != 0).count();
                        // Every source is physically exact at its end; unused tail bits stay dirty.
                        assert_eq!(
                            unsafe { popcount_bits_avx2(bm, k) },
                            expected,
                            "nibble k={k} off={off} pattern={pattern}"
                        );
                        assert_eq!(
                            crate::simd::popcount_bits(bm, k),
                            expected,
                            "dispatch k={k} off={off} pattern={pattern}"
                        );
                    }
                }
            }
        };
        run();
        #[cfg(feature = "std")]
        {
            crate::simd::set_kernel_cap(crate::simd::KernelCap::V4);
            run();
            crate::simd::set_kernel_cap(crate::simd::KernelCap::NoAvx512);
            run();
            crate::simd::set_kernel_cap(crate::simd::KernelCap::Native);
        }
    }
}
