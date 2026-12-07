// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
use super::{BitWriter, encode_pow2_bin};
use super::{MAX_SYMS, Prebinned};
use crate::error::{Result, pivco_ensure};
use alloc::vec;
use alloc::vec::Vec;
use core::arch::x86_64::{
    _mm256_cmpeq_epi16, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_or_si256,
    _mm256_packs_epi16, _mm256_permute4x64_epi64, _mm256_set1_epi16, _mm256_testz_si256,
    _mm512_loadu_si512, _mm512_or_si512, _mm512_set1_epi16, _mm512_test_epi64_mask,
};

// Sampling chooses a method, never a frequency estimate or wire symbol table.
pub(super) fn sample_mode(values: &[u16]) -> Option<u8> {
    if values.len() < 64 {
        return None;
    }
    let f = crate::simd::x86::features();
    if !f.avx2 {
        return None;
    }
    // Four disjoint histogram stripes avoid a long dependency chain when the
    // candidate repeats. Each stripe sees 16 values in each of four windows:
    // at most 64 increments, so its u8 counters cannot overflow. Only the sum
    // needs u16. These samples choose an algorithm, never encoded frequencies.
    let mut stripes = [[0u8; 32]; 4];
    let span = values.len() - 64;
    for start in [0, span, span / 3, span - span / 3] {
        for quad in values[start..start + 64].as_chunks::<4>().0 {
            for lane in 0..4 {
                let value = quad[lane];
                if value < 32 {
                    stripes[lane][value as usize] += 1;
                }
            }
        }
    }
    let mut best = 0u16;
    let mut modal = 0;
    for symbol in 0..32 {
        let count = u16::from(stripes[0][symbol])
            + u16::from(stripes[1][symbol])
            + u16::from(stripes[2][symbol])
            + u16::from(stripes[3][symbol]);
        if count > best {
            best = count;
            modal = symbol as u8;
        }
    }
    (best >= 192).then_some(modal)
}

pub(super) fn stage(
    values: &[u16],
    modal: u8,
    signed: bool,
    block_values: usize,
) -> Result<Prebinned> {
    let mut symbols = vec![modal; values.len()];
    let mut writer = BitWriter::with_capacity(0);
    let mut starts = Vec::with_capacity(values.len().div_ceil(block_values) + 1);
    let mut stripes = [[0u64; MAX_SYMS]; 4];
    let mut matches = 0u64;
    let f = crate::simd::x86::features();
    for (block, out) in values
        .chunks(block_values)
        .zip(symbols.chunks_mut(block_values))
    {
        starts.push(writer.words.len());
        // SAFETY: Runtime flags prove ISA; full groups read initialized values and
        // symbol slots are initialized above. Scalar fallback handles any tail.
        unsafe {
            if f.avx512_base {
                stage_native(
                    block,
                    modal,
                    signed,
                    out,
                    &mut writer,
                    &mut stripes,
                    &mut matches,
                )?;
            } else if f.avx2 {
                stage_avx2(
                    block,
                    modal,
                    signed,
                    out,
                    &mut writer,
                    &mut stripes,
                    &mut matches,
                )?;
            } else {
                stage_tail(
                    block,
                    modal,
                    signed,
                    out,
                    &mut writer,
                    &mut stripes,
                    &mut matches,
                )?;
            }
        }
        writer.finish_word_aligned();
    }
    starts.push(writer.words.len());
    let mut counts = [0; MAX_SYMS];
    for (i, n) in counts.iter_mut().enumerate() {
        *n = stripes[0][i] + stripes[1][i] + stripes[2][i] + stripes[3][i];
    }
    counts[usize::from(modal)] += matches;
    Ok(Prebinned {
        symbols,
        raw_words: writer.words,
        raw_starts: starts,
        counts,
    })
}
#[inline]
fn stage_one(
    value: u16,
    signed: bool,
    out: &mut u8,
    writer: &mut BitWriter,
    counts: &mut [u64; MAX_SYMS],
) -> Result<()> {
    pivco_ensure!(
        !signed || i16::try_from(value).is_ok(),
        "Pivco::encode requires non-negative integer values; wrap negative arrays with ZigZag"
    );
    let (sym, width, raw) = encode_pow2_bin(u64::from(value));
    *out = sym;
    counts[usize::from(sym)] += 1;
    if width != 0 {
        writer.write(raw, width);
    }
    Ok(())
}
fn stage_tail(
    values: &[u16],
    modal: u8,
    signed: bool,
    out: &mut [u8],
    writer: &mut BitWriter,
    stripes: &mut [[u64; MAX_SYMS]; 4],
    matches: &mut u64,
) -> Result<()> {
    for (i, (&v, dst)) in values.iter().zip(out).enumerate() {
        if v == u16::from(modal) {
            *matches += 1;
        } else {
            stage_one(v, signed, dst, writer, &mut stripes[i & 3])?;
        }
    }
    Ok(())
}
// Dense exception groups avoid per-bit extraction. The all-small quad case
// also avoids Pow2 classification and raw-width branches for each value.
fn stage_dense(
    values: &[u16],
    signed: bool,
    out: &mut [u8],
    writer: &mut BitWriter,
    stripes: &mut [[u64; MAX_SYMS]; 4],
) -> Result<()> {
    let (groups, tail) = values.as_chunks::<4>();
    let (outputs, remainder) = out[..values.len()].as_chunks_mut::<4>();
    for (q, dst) in groups.iter().zip(outputs) {
        let a = q[0];
        let b = q[1];
        let c = q[2];
        let d = q[3];
        if (a | b | c | d) < 32 {
            dst.copy_from_slice(&[a as u8, b as u8, c as u8, d as u8]);
            stripes[0][a as usize] += 1;
            stripes[1][b as usize] += 1;
            stripes[2][c as usize] += 1;
            stripes[3][d as usize] += 1;
        } else {
            for i in 0..4 {
                stage_one(q[i], signed, &mut dst[i], writer, &mut stripes[i])?;
            }
        }
    }
    for (i, (&v, dst)) in tail.iter().zip(remainder).enumerate() {
        stage_one(v, signed, dst, writer, &mut stripes[i])?;
    }
    Ok(())
}
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn stage_native(
    values: &[u16],
    modal: u8,
    signed: bool,
    out: &mut [u8],
    writer: &mut BitWriter,
    stripes: &mut [[u64; MAX_SYMS]; 4],
    matches: &mut u64,
) -> Result<()> {
    unsafe {
        let mode = _mm512_set1_epi16(i16::from(modal));
        let (groups, rest) = values.as_chunks::<64>();
        let (outputs, remainder) = out[..values.len()].as_chunks_mut::<64>();
        let mut zero_misses = if modal == 0 { 0u8 } else { 2 };
        for (q, dst) in groups.iter().zip(outputs) {
            // All-zero groups need no per-lane mask extraction. Disable this
            // speculative shortcut after two misses per block; dense exception
            // data then uses the original kernel without repeated OR reduction.
            if zero_misses < 2 {
                let x0 = _mm512_loadu_si512(q.as_ptr().cast());
                let x1 = _mm512_loadu_si512(q.as_ptr().add(32).cast());
                let all = _mm512_or_si512(x0, x1);
                if _mm512_test_epi64_mask(all, all) == 0 {
                    *matches += 64;
                    continue;
                }
                zero_misses += 1;
            }
            let mut mask: u64;
            // SAFETY: Runtime dispatch and the enclosing target-feature guard
            // require AVX512F/BW/DQ/VL. q holds64initialized u16values:
            // 128bytes, exactly covered by 264-byte memory operands.
            // KUNPCK puts its first input in the highhalf, preserving ascending
            // lane order through pairwise concatenation. Only registers change;
            // no stack or memory writes occur and integer flags are preserved.
            core::arch::asm!(
                "vpcmpneqw {a}, {mode}, zmmword ptr [{ptr}]",
                "vpcmpneqw {b}, {mode}, zmmword ptr [{ptr} + 64]",
                "kunpckdq {a}, {b}, {a}",
                "kmovq {mask}, {a}",
                ptr = in(reg) q.as_ptr(), mode = in(zmm_reg) mode,
                a = out(kreg) _, b = out(kreg) _,
                mask = lateout(reg) mask,
                options(pure, readonly, nostack, preserves_flags),
            );
            *matches += 64 - u64::from(mask.count_ones());
            if mask == u64::MAX {
                stage_dense(q, signed, dst, writer, stripes)?;
                continue;
            }
            while mask != 0 {
                let i = mask.trailing_zeros() as usize;
                stage_one(q[i], signed, &mut dst[i], writer, &mut stripes[i & 3])?;
                mask &= mask - 1;
            }
        }
        stage_tail(rest, modal, signed, remainder, writer, stripes, matches)
    }
}
#[target_feature(enable = "avx2")]
unsafe fn stage_avx2(
    values: &[u16],
    modal: u8,
    signed: bool,
    out: &mut [u8],
    writer: &mut BitWriter,
    stripes: &mut [[u64; MAX_SYMS]; 4],
    matches: &mut u64,
) -> Result<()> {
    unsafe {
        let mode = _mm256_set1_epi16(i16::from(modal));
        let (groups, rest) = values.as_chunks::<32>();
        let (outputs, remainder) = out[..values.len()].as_chunks_mut::<32>();
        let mut zero_misses = if modal == 0 { 0u8 } else { 2 };
        for (q, dst) in groups.iter().zip(outputs) {
            // All-zero groups need no per-lane mask extraction. Disable this
            // speculative shortcut after two misses per block; dense exception
            // data then uses the original kernel without repeated OR reduction.
            if zero_misses < 2 {
                let x0 = _mm256_loadu_si256(q.as_ptr().cast());
                let x1 = _mm256_loadu_si256(q.as_ptr().add(16).cast());
                let all = _mm256_or_si256(x0, x1);
                if _mm256_testz_si256(all, all) != 0 {
                    *matches += 32;
                    continue;
                }
                zero_misses += 1;
            }
            let x0 = _mm256_loadu_si256(q.as_ptr().cast());
            let x1 = _mm256_loadu_si256(q.as_ptr().add(16).cast());
            let equal0 = _mm256_cmpeq_epi16(x0, mode);
            let equal1 = _mm256_cmpeq_epi16(x1, mode);
            // Compare lanes are zero or -1, so signed saturation preserves them.
            // Packing yields byte groups [0..8, 16..24, 8..16, 24..32].
            // Permute the middle 64-bit groups before extracting one ordered mask.
            let packed = _mm256_packs_epi16(equal0, equal1);
            let ordered = _mm256_permute4x64_epi64::<0xd8>(packed);
            let mut mask = !(_mm256_movemask_epi8(ordered) as u32);
            *matches += 32 - u64::from(mask.count_ones());
            if mask == u32::MAX {
                stage_dense(q, signed, dst, writer, stripes)?;
                continue;
            }
            while mask != 0 {
                let i = mask.trailing_zeros() as usize;
                stage_one(q[i], signed, &mut dst[i], writer, &mut stripes[i & 3])?;
                mask &= mask - 1;
            }
        }
        stage_tail(rest, modal, signed, remainder, writer, stripes, matches)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;
    #[test]
    fn modal_u16_stage_matches_scalar_words_counts_and_signs() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for n in [0, 1, 7, 31, 32, 33, 63, 64, 65, 1024, 8193] {
            for modal in [0u8, 7, 16, 31] {
                for pattern in 0..6 {
                    let values: Vec<u16> = (0..n)
                        .map(|i| {
                            state ^= state << 13;
                            state ^= state >> 7;
                            state ^= state << 17;
                            match pattern {
                                0 => u16::from(modal),
                                1 => {
                                    if i % 17 == 0 {
                                        state as u16
                                    } else {
                                        u16::from(modal)
                                    }
                                }
                                2 => state as u16,
                                4 => ((i / 64) % 32) as u16,
                                5 => (state & 31) as u16,
                                _ => {
                                    if i + 1 == n {
                                        u16::MAX
                                    } else {
                                        u16::from(modal)
                                    }
                                }
                            }
                        })
                        .collect();
                    for block in [1, 31, 32, 63, 64, 65, 1024] {
                        let reference: Vec<u128> = values.iter().copied().map(u128::from).collect();
                        let expected = super::super::prebin_unsigned(&reference, block);
                        let actual = stage(&values, modal, false, block).unwrap();
                        assert_eq!(actual.symbols, expected.symbols);
                        assert_eq!(actual.raw_words, expected.raw_words);
                        assert_eq!(actual.raw_starts, expected.raw_starts);
                        assert_eq!(actual.counts, expected.counts);
                    }
                    let mut positive: Vec<u16> =
                        values.iter().map(|&v| v & i16::MAX as u16).collect();
                    assert!(stage(&positive, modal, true, 64).is_ok());
                    if n != 0 {
                        positive[n - 1] = u16::MAX;
                        assert!(stage(&positive, modal, true, 64).is_err());
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod selection_tests {
    use super::*;
    #[test]
    fn distant_modal16_windows_reject_false_prefixes_and_keep_sparse_exceptions() {
        if !crate::simd::x86::features().avx2 {
            return;
        }
        for n in [64usize, 65, 32768, 262_144] {
            for modal in [0u16, 7, 16, 31] {
                let mut values = vec![modal; n];
                assert_eq!(sample_mode(&values), Some(modal as u8));
                for i in (0..n).step_by(17) {
                    values[i] = u16::MAX;
                }
                assert_eq!(sample_mode(&values), Some(modal as u8));
            }
        }
        for n in [32768usize, 262_144] {
            for prefix in [64usize, 256] {
                let mut values = vec![u16::MAX; n];
                values[..prefix].fill(0);
                assert_eq!(sample_mode(&values), None);
            }
            let values: Vec<u16> = (0..n).map(|i| ((i / 64) % 32) as u16).collect();
            assert_eq!(sample_mode(&values), None);
            let mut negative = vec![0i16; n];
            negative[n - 1] = -1;
            assert!(
                super::super::encode_primitive_slice(
                    &negative,
                    true,
                    super::super::Validity::AllValid,
                    crate::PivcoOptions::pha()
                )
                .is_err()
            );
        }
    }
}

#[cfg(test)]
mod public_wire_tests {
    use super::*;
    use crate::{PivcoOptions, Validity, encode_primitive_slice};
    fn same<T>(values: &[T], signed: bool, opts: PivcoOptions)
    where
        T: Copy + num_traits::AsPrimitive<i64> + num_traits::AsPrimitive<u64>,
    {
        let bits = vec![255u8; (values.len() + 5).div_ceil(8)];
        let a = encode_primitive_slice(values, signed, Validity::AllValid, opts).unwrap();
        let b = encode_primitive_slice(
            values,
            signed,
            Validity::Bitmask {
                bytes: &bits,
                bit_offset: 5,
            },
            opts,
        )
        .unwrap();
        assert_eq!(a.tree.to_bytes(), b.tree.to_bytes());
        assert_eq!(a.block_headers, b.block_headers);
        assert_eq!(a.tree_payload, b.tree_payload);
        assert_eq!(a.raw_bits, b.raw_bits);
        assert_eq!(
            (a.block_shift, a.last_block_len, a.features),
            (b.block_shift, b.last_block_len, b.features)
        );
    }
    #[test]
    fn modal_u16_public_wire_preserves_full_range_sign_and_validity() {
        for n in [32768usize, 32769] {
            let mut input = vec![0u16; n];
            input[0] = u16::MAX;
            input[n - 1] = 32768;
            let mut signed: Vec<i16> = input.iter().map(|&v| (v & 32767) as i16).collect();
            for opts in [
                PivcoOptions::ph(),
                PivcoOptions::pha(),
                PivcoOptions::op_pha(),
            ] {
                same(&input, false, opts);
                same(&input, true, opts);
                same(&signed, true, opts);
                signed[n - 1] = -1;
                same(&signed, false, opts);
                assert!(encode_primitive_slice(&signed, true, Validity::AllValid, opts).is_err());
                signed[n - 1] = 0;
            }
        }
    }
}

#[cfg(test)]
mod combined_selection_tests {
    use super::*;
    #[test]
    fn combined_modal16_windows_accept_unrepresentative_prefix() {
        if !crate::simd::x86::features().avx2 {
            return;
        }
        for n in [32768usize, 262_144] {
            for modal in [0u16, 7, 21, 31] {
                let mut values = vec![modal; n];
                values[..16].fill(u16::MAX);
                assert_eq!(sample_mode(&values), Some(modal as u8));
                for (i, value) in values.iter_mut().enumerate() {
                    *value = if i % 4 == 0 { u16::MAX } else { modal };
                }
                assert_eq!(sample_mode(&values), Some(modal as u8));
                values[..64].fill(0);
                values[64..].fill(u16::MAX);
                assert_eq!(sample_mode(&values), None);
            }
        }
    }
}

#[cfg(test)]
mod mask_order_tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;
    #[test]
    fn native16_exception_masks_match_independent_every_lane_oracle() {
        for modal in [0u16, 7, 31] {
            for position in 0..64 {
                let mut values = vec![modal; 64];
                values[position] = 32 + position as u16;
                let reference: Vec<u128> = values.iter().copied().map(u128::from).collect();
                let expected = super::super::prebin_unsigned(&reference, 64);
                let actual = stage(&values, modal as u8, false, 64).unwrap();
                assert_eq!(actual.symbols, expected.symbols);
                assert_eq!(actual.raw_words, expected.raw_words);
                assert_eq!(actual.raw_starts, expected.raw_starts);
                assert_eq!(actual.counts, expected.counts);
            }
        }
    }
}

#[cfg(test)]
mod avx2_pack_order_tests {
    use super::*;

    #[test]
    fn avx2_packed16_every_lane_matches_independent_staging_oracle() {
        if !crate::simd::x86::features().avx2 {
            return;
        }
        for modal in [0u8, 7, 31] {
            for position in 0..32 {
                let mut values = [u16::from(modal); 65];
                values[position] = 32 + position as u16;
                values[32 + (31 - position)] = 32768 + position as u16;
                values[64] = u16::MAX;
                let reference: Vec<u128> = values.iter().copied().map(u128::from).collect();
                let expected = super::super::prebin_unsigned(&reference, 65);
                let mut symbols = vec![modal; values.len()];
                let mut writer = BitWriter::with_capacity(0);
                let mut stripes = [[0u64; MAX_SYMS]; 4];
                let mut matches = 0;
                // SAFETY: Runtime check above proves AVX2. Both complete groups
                // and the scalar tail have initialized inputs and output slots.
                unsafe {
                    stage_avx2(
                        &values,
                        modal,
                        false,
                        &mut symbols,
                        &mut writer,
                        &mut stripes,
                        &mut matches,
                    )
                    .unwrap();
                }
                writer.finish_word_aligned();
                let mut counts = [0; MAX_SYMS];
                for (symbol, count) in counts.iter_mut().enumerate() {
                    *count = stripes.iter().map(|stripe| stripe[symbol]).sum();
                }
                counts[usize::from(modal)] += matches;
                assert_eq!(symbols, expected.symbols);
                assert_eq!(writer.words, expected.raw_words);
                assert_eq!(counts, expected.counts);
            }
        }
    }
}
