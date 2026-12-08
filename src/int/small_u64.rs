// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
use super::{BitWriter, MAX_SYMBOLS, encode_pow2_bin};
use core::arch::x86_64::{
    _mm256_castsi256_pd, _mm256_cmpeq_epi64, _mm256_loadu_si256, _mm256_movemask_pd,
    _mm256_or_si256, _mm256_set1_epi64x, _mm256_testz_si256, _mm512_cmpeq_epu64_mask,
    _mm512_loadu_si512, _mm512_or_si512, _mm512_set1_epi64, _mm512_test_epi64_mask,
};

pub(super) fn populate(
    values: &[u64],
    modal: u8,
    ranks: &[u8; MAX_SYMBOLS],
    out: &mut [u8],
    writer: &mut BitWriter,
) {
    assert!(modal < 32 && out.len() >= values.len());
    out[..values.len()].fill(ranks[usize::from(modal)]);
    let f = crate::simd::x86::features();
    // SAFETY: Runtime flags prove each ISA. Each kernel reads only full groups;
    // exception masks contain exactly initialized in-bounds lanes. Tails are scalar.
    unsafe {
        if f.avx512_base {
            native(values, modal, ranks, out, writer);
        } else if f.avx2 {
            avx2(values, modal, ranks, out, writer);
        } else {
            tail(values, modal, ranks, out, writer);
        }
    }
}
#[inline]
fn one(value: u64, rank: &mut u8, ranks: &[u8; MAX_SYMBOLS], writer: &mut BitWriter) {
    let (sym, width, raw) = encode_pow2_bin(value);
    *rank = ranks[usize::from(sym)];
    if width != 0 {
        writer.write(raw, width);
    }
}
fn tail(
    values: &[u64],
    modal: u8,
    ranks: &[u8; MAX_SYMBOLS],
    out: &mut [u8],
    writer: &mut BitWriter,
) {
    for (&v, dst) in values.iter().zip(out) {
        if v != u64::from(modal) {
            one(v, dst, ranks, writer);
        }
    }
}
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn native(
    values: &[u64],
    modal: u8,
    ranks: &[u8; MAX_SYMBOLS],
    out: &mut [u8],
    writer: &mut BitWriter,
) {
    unsafe {
        let mode = _mm512_set1_epi64(i64::from(modal));
        let (groups, rest) = values.as_chunks::<64>();
        let (outputs, remainder) = out[..values.len()].as_chunks_mut::<64>();
        for (q, dst) in groups.iter().zip(outputs) {
            let mut mask = 0u64;
            for i in 0..8 {
                let x = _mm512_loadu_si512(q.as_ptr().add(i * 8).cast());
                mask |= u64::from(!_mm512_cmpeq_epu64_mask(x, mode)) << (i * 8);
            }
            while mask != 0 {
                let i = mask.trailing_zeros() as usize;
                one(q[i], &mut dst[i], ranks, writer);
                mask &= mask - 1;
            }
        }
        tail(rest, modal, ranks, remainder, writer);
    }
}
#[target_feature(enable = "avx2")]
unsafe fn avx2(
    values: &[u64],
    modal: u8,
    ranks: &[u8; MAX_SYMBOLS],
    out: &mut [u8],
    writer: &mut BitWriter,
) {
    unsafe {
        let mode = _mm256_set1_epi64x(i64::from(modal));
        let (groups, rest) = values.as_chunks::<32>();
        let (outputs, remainder) = out[..values.len()].as_chunks_mut::<32>();
        for (q, dst) in groups.iter().zip(outputs) {
            let mut mask = 0u32;
            for i in 0..8 {
                let x = _mm256_loadu_si256(q.as_ptr().add(i * 4).cast());
                let equal = _mm256_cmpeq_epi64(x, mode);
                mask |= ((!_mm256_movemask_pd(_mm256_castsi256_pd(equal))) as u32 & 15) << (i * 4);
            }
            while mask != 0 {
                let i = mask.trailing_zeros() as usize;
                one(q[i], &mut dst[i], ranks, writer);
                mask &= mask - 1;
            }
        }
        tail(rest, modal, ranks, remainder, writer);
    }
}

use super::{MAX_SYMS, Prebinned};
use crate::error::{Result, pivco_ensure};
use alloc::vec;
use alloc::vec::Vec;

// Sampling chooses a method, never a frequency estimate or wire symbol table.
pub(super) fn sample_mode(values: &[u64]) -> Option<u8> {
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
    values: &[u64],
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
    value: u64,
    signed: bool,
    out: &mut u8,
    writer: &mut BitWriter,
    counts: &mut [u64; MAX_SYMS],
) -> Result<()> {
    pivco_ensure!(
        !signed || i64::try_from(value).is_ok(),
        "Pivco::encode requires non-negative integer values; wrap negative arrays with ZigZag"
    );
    let (sym, width, raw) = encode_pow2_bin(value);
    *out = sym;
    counts[usize::from(sym)] += 1;
    if width != 0 {
        writer.write(raw, width);
    }
    Ok(())
}
fn stage_tail(
    values: &[u64],
    modal: u8,
    signed: bool,
    out: &mut [u8],
    writer: &mut BitWriter,
    stripes: &mut [[u64; MAX_SYMS]; 4],
    matches: &mut u64,
) -> Result<()> {
    for (i, (&v, dst)) in values.iter().zip(out).enumerate() {
        if v == u64::from(modal) {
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
    values: &[u64],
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
    values: &[u64],
    modal: u8,
    signed: bool,
    out: &mut [u8],
    writer: &mut BitWriter,
    stripes: &mut [[u64; MAX_SYMS]; 4],
    matches: &mut u64,
) -> Result<()> {
    unsafe {
        let mode = _mm512_set1_epi64(i64::from(modal));
        let (groups, rest) = values.as_chunks::<64>();
        let (outputs, remainder) = out[..values.len()].as_chunks_mut::<64>();
        let mut zero_misses = if modal == 0 { 0u8 } else { 2 };
        for (q, dst) in groups.iter().zip(outputs) {
            // All-zero groups need no per-lane mask extraction. Disable this
            // speculative shortcut after two misses per block; dense exception
            // data then uses the original kernel without repeated OR reduction.
            if zero_misses < 2 {
                let x0 = _mm512_loadu_si512(q.as_ptr().add(0).cast());
                let x1 = _mm512_loadu_si512(q.as_ptr().add(8).cast());
                let x2 = _mm512_loadu_si512(q.as_ptr().add(16).cast());
                let x3 = _mm512_loadu_si512(q.as_ptr().add(24).cast());
                let x4 = _mm512_loadu_si512(q.as_ptr().add(32).cast());
                let x5 = _mm512_loadu_si512(q.as_ptr().add(40).cast());
                let x6 = _mm512_loadu_si512(q.as_ptr().add(48).cast());
                let x7 = _mm512_loadu_si512(q.as_ptr().add(56).cast());
                let p0 = _mm512_or_si512(x0, x1);
                let p1 = _mm512_or_si512(x2, x3);
                let p2 = _mm512_or_si512(x4, x5);
                let p3 = _mm512_or_si512(x6, x7);
                let left = _mm512_or_si512(p0, p1);
                let right = _mm512_or_si512(p2, p3);
                let all = _mm512_or_si512(left, right);
                if _mm512_test_epi64_mask(all, all) == 0 {
                    *matches += 64;
                    continue;
                }
                zero_misses += 1;
            }
            let mut mask: u64;
            // SAFETY: The enclosing runtime-guarded kernel enables AVX512F/BW/DQ/VL.
            // q is an initialized 64-u64 group: eight 64-byte memory operands at
            // offsets 0..448 stay exactly inside it. Comparisons produce eight
            // ascending lane bits each. KUNPCK places its first source in the
            // high half, so pair/group concatenation preserves element order.
            // Only output registers change; these instructions preserve flags
            // and do not touch the stack or write memory. KMOVQ writes all64bits.
            core::arch::asm!(
                "vpcmpneqq {a}, {mode}, zmmword ptr [{ptr}]",
                "vpcmpneqq {b}, {mode}, zmmword ptr [{ptr} + 64]",
                "kunpckbw {a}, {b}, {a}",
                "vpcmpneqq {b}, {mode}, zmmword ptr [{ptr} + 128]",
                "vpcmpneqq {c}, {mode}, zmmword ptr [{ptr} + 192]",
                "kunpckbw {b}, {c}, {b}",
                "kunpckwd {a}, {b}, {a}",
                "vpcmpneqq {b}, {mode}, zmmword ptr [{ptr} + 256]",
                "vpcmpneqq {c}, {mode}, zmmword ptr [{ptr} + 320]",
                "kunpckbw {b}, {c}, {b}",
                "vpcmpneqq {c}, {mode}, zmmword ptr [{ptr} + 384]",
                "vpcmpneqq {d}, {mode}, zmmword ptr [{ptr} + 448]",
                "kunpckbw {c}, {d}, {c}",
                "kunpckwd {b}, {c}, {b}",
                "kunpckdq {a}, {b}, {a}",
                "kmovq {mask}, {a}",
                ptr = in(reg) q.as_ptr(),
                mode = in(zmm_reg) mode,
                a = out(kreg) _, b = out(kreg) _,
                c = out(kreg) _, d = out(kreg) _,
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
    values: &[u64],
    modal: u8,
    signed: bool,
    out: &mut [u8],
    writer: &mut BitWriter,
    stripes: &mut [[u64; MAX_SYMS]; 4],
    matches: &mut u64,
) -> Result<()> {
    unsafe {
        let mode = _mm256_set1_epi64x(i64::from(modal));
        let (groups, rest) = values.as_chunks::<32>();
        let (outputs, remainder) = out[..values.len()].as_chunks_mut::<32>();
        let mut zero_misses = if modal == 0 { 0u8 } else { 2 };
        for (q, dst) in groups.iter().zip(outputs) {
            // All-zero groups need no per-lane mask extraction. Disable this
            // speculative shortcut after two misses per block; dense exception
            // data then uses the original kernel without repeated OR reduction.
            if zero_misses < 2 {
                let x0 = _mm256_loadu_si256(q.as_ptr().add(0).cast());
                let x1 = _mm256_loadu_si256(q.as_ptr().add(4).cast());
                let x2 = _mm256_loadu_si256(q.as_ptr().add(8).cast());
                let x3 = _mm256_loadu_si256(q.as_ptr().add(12).cast());
                let x4 = _mm256_loadu_si256(q.as_ptr().add(16).cast());
                let x5 = _mm256_loadu_si256(q.as_ptr().add(20).cast());
                let x6 = _mm256_loadu_si256(q.as_ptr().add(24).cast());
                let x7 = _mm256_loadu_si256(q.as_ptr().add(28).cast());
                let p0 = _mm256_or_si256(x0, x1);
                let p1 = _mm256_or_si256(x2, x3);
                let p2 = _mm256_or_si256(x4, x5);
                let p3 = _mm256_or_si256(x6, x7);
                let left = _mm256_or_si256(p0, p1);
                let right = _mm256_or_si256(p2, p3);
                let all = _mm256_or_si256(left, right);
                if _mm256_testz_si256(all, all) != 0 {
                    *matches += 32;
                    continue;
                }
                zero_misses += 1;
            }
            let mut mask = 0u32;
            for i in 0..8 {
                let x = _mm256_loadu_si256(q.as_ptr().add(i * 4).cast());
                let equal = _mm256_cmpeq_epi64(x, mode);
                mask |= ((!_mm256_movemask_pd(_mm256_castsi256_pd(equal))) as u32 & 15) << (i * 4);
            }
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
    use alloc::vec;
    use alloc::vec::Vec;
    #[test]
    fn modal_u64_simd_ranks_and_raw_match_scalar() {
        let ranks = core::array::from_fn(|i| ((i * 37 + 19) % 150) as u8);
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for n in [0, 1, 7, 8, 31, 32, 33, 63, 64, 65, 1024, 8193] {
            for modal in [0u8, 7, 16, 31] {
                for pattern in 0..4 {
                    let values: Vec<u64> = (0..n)
                        .map(|i| {
                            state ^= state << 13;
                            state ^= state >> 7;
                            state ^= state << 17;
                            match pattern {
                                0 => u64::from(modal),
                                1 => {
                                    if i % 17 == 0 {
                                        state
                                    } else {
                                        u64::from(modal)
                                    }
                                }
                                2 => state,
                                _ => {
                                    if i + 1 == n {
                                        u64::MAX
                                    } else {
                                        u64::from(modal)
                                    }
                                }
                            }
                        })
                        .collect();
                    let mut expected = vec![0; n];
                    let mut a = BitWriter::with_capacity(n);
                    for (&v, dst) in values.iter().zip(&mut expected) {
                        one(v, dst, &ranks, &mut a);
                    }
                    a.finish_word_aligned();
                    for kind in [0, 1, 2] {
                        let f = crate::simd::x86::features();
                        if (kind == 1 && !f.avx2) || (kind == 2 && !f.avx512_base) {
                            continue;
                        }
                        let mut out = vec![0xcd; n + 2];
                        out[1..=n].fill(ranks[usize::from(modal)]);
                        let mut b = BitWriter::with_capacity(n);
                        match kind {
                            0 => populate(&values, modal, &ranks, &mut out[1..=n], &mut b),
                            1 => unsafe { avx2(&values, modal, &ranks, &mut out[1..=n], &mut b) },
                            _ => unsafe { native(&values, modal, &ranks, &mut out[1..=n], &mut b) },
                        }
                        b.finish_word_aligned();
                        assert_eq!(&out[1..=n], expected);
                        assert_eq!(out[0], 0xcd);
                        assert_eq!(out[n + 1], 0xcd);
                        assert_eq!(a.words, b.words);
                    }
                }
            }
        }
    }
    #[test]
    fn modal_u64_stage_matches_scalar_words_counts_and_signs() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for n in [0, 1, 7, 31, 32, 33, 63, 64, 65, 1024, 8193] {
            for modal in [0u8, 7, 16, 31] {
                for pattern in 0..6 {
                    let values: Vec<u64> = (0..n)
                        .map(|i| {
                            state ^= state << 13;
                            state ^= state >> 7;
                            state ^= state << 17;
                            match pattern {
                                0 => u64::from(modal),
                                1 => {
                                    if i % 17 == 0 {
                                        state
                                    } else {
                                        u64::from(modal)
                                    }
                                }
                                2 => state,
                                4 => ((i / 64) % 32) as u64,
                                5 => state & 31,
                                _ => {
                                    if i + 1 == n {
                                        u64::MAX
                                    } else {
                                        u64::from(modal)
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
                    let mut positive: Vec<u64> =
                        values.iter().map(|&v| v & i64::MAX as u64).collect();
                    assert!(stage(&positive, modal, true, 64).is_ok());
                    if n != 0 {
                        positive[n - 1] = u64::MAX;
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
    fn distant_modal_windows_reject_false_prefixes_and_keep_sparse_exceptions() {
        if !crate::simd::x86::features().avx2 {
            return;
        }
        for n in [64usize, 65, 32768, 262_144] {
            for modal in [0u64, 7, 16, 31] {
                let mut values = vec![modal; n];
                assert_eq!(sample_mode(&values), Some(modal as u8));
                for i in (0..n).step_by(17) {
                    values[i] = u64::MAX;
                }
                assert_eq!(sample_mode(&values), Some(modal as u8));
            }
        }
        for n in [32768usize, 262_144] {
            for prefix in [64usize, 256] {
                let mut values = vec![u64::MAX; n];
                values[..prefix].fill(0);
                assert_eq!(sample_mode(&values), None);
            }
            let values: Vec<u64> = (0..n).map(|i| ((i / 64) % 32) as u64).collect();
            assert_eq!(sample_mode(&values), None);
            let mut negative = vec![0i64; n];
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
mod combined_selection_tests {
    use super::*;
    #[test]
    fn combined_modal64_windows_accept_unrepresentative_prefix() {
        if !crate::simd::x86::features().avx2 {
            return;
        }
        for n in [32768usize, 262_144] {
            for modal in [0u64, 7, 21, 31] {
                let mut values = vec![modal; n];
                values[..16].fill(u64::MAX);
                assert_eq!(sample_mode(&values), Some(modal as u8));
                for (i, value) in values.iter_mut().enumerate() {
                    *value = if i % 4 == 0 { u64::MAX } else { modal };
                }
                assert_eq!(sample_mode(&values), Some(modal as u8));
                values[..64].fill(0);
                values[64..].fill(u64::MAX);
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
    fn native64_exception_masks_match_independent_every_lane_oracle() {
        for modal in [0u64, 7, 31] {
            for position in 0..64 {
                let mut values = vec![modal; 64];
                values[position] = 32 + position as u64;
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
