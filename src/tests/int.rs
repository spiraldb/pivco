// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

use super::with_each_simd_level;
use crate::BlockReader;
use crate::DecodeWorkspace;
use crate::IntTree;
use crate::MAX_SYMS;
use crate::PivcoOptions;
use crate::PivcoTree;
use crate::RankPredicate;
use crate::Result;
use crate::Validity;
use crate::bitmap_rans::compute_bernoulli_freqs;
use crate::encode_primitive_slice;
use crate::estimate_compressed_bits;
use crate::wire::BitmapMarker;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::MaybeUninit;
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;

fn decode_all_u64(reader: &BlockReader<'_>) -> Result<Vec<u64>> {
    let mut ws = DecodeWorkspace::for_tree(reader.tree, reader.block_values());
    let mut out = vec![MaybeUninit::<u64>::uninit(); reader.len];
    let bv = reader.block_values();
    let offset = usize::from(reader.offset);
    let total_end = offset + reader.len;
    let mut dst_pos = 0usize;
    for block_idx in 0..reader.num_blocks() {
        let block_abs_start = block_idx * bv;
        let in_block_start = if block_idx == 0 { offset } else { 0 };
        let in_block_end = (total_end - block_abs_start).min(bv);
        let n = in_block_end - in_block_start;
        reader.decode_range_into(
            block_idx,
            in_block_start,
            in_block_end,
            &mut ws,
            &mut out[dst_pos..dst_pos + n],
            |u| u,
        )?;
        dst_pos += n;
    }
    // SAFETY: every element of `out[..reader.len]` was initialized by `decode_range_into`.
    Ok(out
        .into_iter()
        .map(|v| unsafe { v.assume_init() })
        .collect())
}

#[test]
fn test_integer_decode_rejects_bad_ranges_and_output_lengths() -> Result<()> {
    let input: Vec<u64> = (0..1024).map(|i| (i * 47 + 1234) as u64).collect();
    let enc = encode_primitive_slice(&input, false, Validity::AllValid, PivcoOptions::ph())?;
    let headers = headers_to_le_bytes(&enc.block_headers);
    let raw = raw_words_to_le_bytes(&enc.raw_bits);
    let reader = BlockReader::try_new(
        &enc.tree,
        enc.features.bits(),
        &headers,
        &enc.tree_payload,
        &raw,
        0,
        0,
        enc.block_shift,
        0,
        input.len(),
        enc.last_block_len,
    )?;
    with_each_simd_level(|| {
        let mut ws = DecodeWorkspace::for_tree(&enc.tree, reader.block_values());
        for (block, start, end, len) in [
            (0, 5, 4, 0),
            (0, 0, 10, 9),
            (0, 0, 10, 11),
            (0, 1024, 1025, 1),
            (reader.num_blocks(), 0, 1, 1),
        ] {
            let mut out = vec![MaybeUninit::<u64>::uninit(); len];
            assert!(
                reader
                    .decode_range_into(block, start, end, &mut ws, &mut out, |u| u)
                    .is_err()
            );
        }
        let mut out = vec![MaybeUninit::<u64>::uninit(); 70];
        reader.decode_range_into(0, 3, 73, &mut ws, &mut out, |u| u)?;
        for (got, &want) in out.iter().zip(&input[3..73]) {
            // SAFETY: Successful decode initialized every element of the exact output range.
            assert_eq!(unsafe { got.assume_init() }, want);
        }
        Ok(())
    })
}

fn headers_to_le_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn raw_words_to_le_bytes(words: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 8);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

#[test]
fn test_estimate_compressed_bits_tracks_modes_and_validates_inputs() -> Result<()> {
    let mut skewed = [0u64; MAX_SYMS];
    skewed[0] = 14_700;
    skewed[1] = 1_300;
    skewed[2] = 384;
    let total = 16_384usize;

    let (bits_ph, _) = estimate_compressed_bits(&skewed, total, 4_096, PivcoOptions::ph())?;
    let (bits_pha, _) = estimate_compressed_bits(&skewed, total, 4_096, PivcoOptions::pha())?;
    let (bits_op, is_op) = estimate_compressed_bits(&skewed, total, 4_096, PivcoOptions::op_pha())?;
    assert!(is_op);
    assert!(
        bits_pha < bits_ph,
        "PHA ({bits_pha}) should estimate fewer bits than PH ({bits_ph}) on 90% skewed stream"
    );
    assert!(bits_op > 0);

    // Cross-check estimator against real `encode_primitive_slice` payload sizes.
    let mut rng = StdRng::seed_from_u64(7);
    let real_vals: Vec<u64> = (0..total)
        .map(|_| {
            let u = rng.random_range(0..1000u32);
            if u < 850 {
                0u64
            } else if u < 970 {
                1
            } else if u < 995 {
                2
            } else {
                rng.random_range(3..1_024)
            }
        })
        .collect();
    let mut real_counts = [0u64; MAX_SYMS];
    for &v in &real_vals {
        let (sym, _) = crate::int::pow2_bin::pow2_sym_and_ebits(v);
        real_counts[sym] += 1;
    }
    for opts in [PivcoOptions::ph(), PivcoOptions::pha()] {
        let (est_bits, _) = estimate_compressed_bits(&real_counts, total, 4_096, opts)?;
        let encoded = encode_primitive_slice(&real_vals, false, Validity::AllValid, opts)?;
        let actual_payload_bits = (encoded.tree_payload.len() + encoded.raw_bits.len() * 8) * 8;
        let diff = est_bits.abs_diff(actual_payload_bits);
        assert!(
            diff * 100 <= actual_payload_bits * 15,
            "estimate ({est_bits} bits) diverged from actual payload ({actual_payload_bits} bits) for {opts:?}"
        );
    }

    let (bits_with_nulls, _) =
        estimate_compressed_bits(&skewed, total + 1_000, 4_096, PivcoOptions::pha())?;
    assert!(bits_with_nulls >= bits_pha);

    assert_eq!(
        estimate_compressed_bits(&[0u64; MAX_SYMS], 0, 4_096, PivcoOptions::pha())?,
        (0, true)
    );
    assert!(estimate_compressed_bits(&skewed, total, 0, PivcoOptions::pha()).is_err());
    assert!(estimate_compressed_bits(&skewed, total - 1, 4_096, PivcoOptions::pha()).is_err());
    Ok(())
}

#[test]
fn test_codec_roundtrip_nullable_point_access_and_spine_compare() -> Result<()> {
    with_each_simd_level(codec_roundtrip_nullable_point_access_and_spine_compare)
}

fn codec_roundtrip_nullable_point_access_and_spine_compare() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0xC0DE_C001);
    let len = 5_000usize;
    let values: Vec<u64> = (0..len)
        .map(|i| match i % 10 {
            0..=5 => 0,
            6..=7 => 1,
            8 => 2,
            _ => rng.random_range(3..5_000),
        })
        .collect();

    // Build an offset validity bitmask with a mix of set and unset runs.
    let bit_offset = 5usize;
    let mut mask_bytes = vec![0u8; (bit_offset + len).div_ceil(8)];
    let mut is_valid = vec![false; len];
    for (i, valid_slot) in is_valid.iter_mut().enumerate() {
        let valid = i % 7 != 0;
        *valid_slot = valid;
        if valid {
            let abs = bit_offset + i;
            mask_bytes[abs >> 3] |= 1u8 << (abs & 7);
        }
    }

    for opts in [
        PivcoOptions::ph(),
        PivcoOptions::pha(),
        PivcoOptions::op_pha(),
    ] {
        let enc = encode_primitive_slice(
            &values,
            false,
            Validity::Bitmask {
                bytes: &mask_bytes,
                bit_offset,
            },
            opts,
        )?;
        let headers = headers_to_le_bytes(&enc.block_headers);
        let raw_bytes = raw_words_to_le_bytes(&enc.raw_bits);
        let reader = BlockReader {
            tree: &enc.tree,
            headers_bytes: &headers,
            tree_payload: &enc.tree_payload,
            raw_bits: &raw_bytes,
            tree_base_offset: 0,
            raw_base_word_offset: 0,
            block_shift: enc.block_shift,
            offset: 0,
            len,
            last_block_len: enc.last_block_len,
        };
        let decoded = decode_all_u64(&reader)?;
        let bv = reader.block_values();

        for i in 0..len {
            if is_valid[i] {
                assert_eq!(decoded[i], values[i], "decode mismatch at {i} for {opts:?}");
            }
            if i % 97 == 0 {
                let pt = reader.decode_value_at(i / bv, i % bv)?;
                assert_eq!(pt, decoded[i], "scalar_at mismatch at {i} for {opts:?}");
            }
        }

        // Verify spine predicate pushdown for `== 0`.
        let rank0 = enc.tree.sym_to_rank()[0];
        let eq0_bits = reader.evaluate_spine_predicate(RankPredicate::Eq(rank0), false)?;
        for (i, &dec) in decoded.iter().enumerate() {
            let bit = (eq0_bits[i >> 3] >> (i & 7)) & 1 != 0;
            assert_eq!(bit, dec == 0, "spine Eq(0) mismatch at {i} for {opts:?}");
        }

        // The reusable variant writes the same bits on sliced views through one workspace and
        // one output buffer.
        let mut ws = DecodeWorkspace::empty();
        let mut bits = vec![0xA5u8; len.div_ceil(8)];
        for (offset, slice_len) in [
            (0, len),
            (3, 1_000),
            (bv - 5, (2 * bv + 7).min(len - bv + 5)),
        ] {
            let sliced = BlockReader {
                offset: u16::try_from(offset).unwrap_or_else(|_| unreachable!()),
                len: slice_len,
                // The slice's final block is a full block unless it is the encoding's last.
                last_block_len: if (offset + slice_len).div_ceil(bv) == len.div_ceil(bv) {
                    enc.last_block_len
                } else {
                    u16::try_from(bv).unwrap_or_else(|_| unreachable!())
                },
                ..reader
            };
            for negate in [false, true] {
                let pred = RankPredicate::Eq(rank0);
                sliced.evaluate_spine_predicate_into(pred, negate, &mut ws, &mut bits)?;
                let out = &bits[..slice_len.div_ceil(8)];
                assert_eq!(out, sliced.evaluate_spine_predicate(pred, negate)?);
                for i in 0..slice_len {
                    let bit = (out[i >> 3] >> (i & 7)) & 1 != 0;
                    assert_eq!(bit, (decoded[offset + i] == 0) ^ negate, "slice at {i}");
                }
            }
        }

        let mut reparsed = IntTree::new(PivcoTree::single_symbol(0));
        reparsed.parse_into(&enc.tree.to_bytes())?;
        assert_eq!(reparsed, enc.tree);
    }
    Ok(())
}

/// Small fixed input whose encodings are pinned byte for byte below.
const GOLDEN_VALUES: [u64; 14] = [2, 4, 2, 4, 3, 7, 6, 0, 5, 1, 5, 1, 8, 1];

fn reader_for<'a>(
    enc: &'a crate::EncodedPivcoBuffers,
    headers: &'a [u8],
    payload: &'a [u8],
) -> BlockReader<'a> {
    BlockReader {
        tree: &enc.tree,
        headers_bytes: headers,
        tree_payload: payload,
        raw_bits: &[],
        tree_base_offset: 0,
        raw_base_word_offset: 0,
        block_shift: enc.block_shift,
        offset: 0,
        len: GOLDEN_VALUES.len(),
        last_block_len: enc.last_block_len,
    }
}

/// Options, tree bytes, block headers and payload of one pinned encoding.
type GoldenCase = (PivcoOptions, &'static [u8], [u32; 2], &'static [u8]);

/// Pins the integer wire format. If this fails, the change breaks existing data: keep the old
/// bytes decodable and add a new wire ID or feature bit instead of updating the expectations.
#[test]
fn test_wire_format_golden_bytes() -> Result<()> {
    let cases: [GoldenCase; 2] = [
        (
            PivcoOptions::ph().with_block_shift(10),
            &[
                0x01, 0x02, 0x02, 0x04, 0x05, 0x08, 0x01, 0x00, 0x01, 0x02, 0x00, 0x03, 0x06, 0x07,
            ],
            [0, 16],
            &[
                0x06, 0x00, 0x00, 0x07, 0x00, 0x00, 0x04, 0x00, 0xf0, 0x2a, 0x44, 0x3a, 0x0f, 0x2d,
                0x00, 0x00,
            ],
        ),
        (
            PivcoOptions::op_pha().with_block_shift(10),
            &[
                0x01, 0x02, 0x00, 0x01, 0x02, 0x03, 0x01, 0x01, 0x00, 0x04, 0x00, 0x05, 0x01, 0x00,
                0x06, 0x01, 0x00, 0x07, 0x00, 0x08,
            ],
            [0, 24],
            &[
                0x0b, 0x00, 0x00, 0x07, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x6a, 0x15, 0x3a, 0x15, 0x4c, 0x0c, 0x05, 0x02,
            ],
        ),
    ];
    for (opts, tree, headers, payload) in cases {
        let enc = encode_primitive_slice(&GOLDEN_VALUES, false, Validity::AllValid, opts)?;
        assert_eq!(enc.features, crate::FormatFeatures::NONE, "{opts:?}");
        assert_eq!(enc.tree.to_bytes(), tree, "tree bytes for {opts:?}");
        assert_eq!(enc.block_headers, headers, "block headers for {opts:?}");
        assert_eq!(enc.tree_payload, payload, "payload for {opts:?}");
        assert_eq!(enc.raw_bits, [] as [u64; 0]);

        // The pinned bytes decode on their own, without the encoder's in-memory tree.
        let decoded_tree = crate::IntTree::from_bytes(tree)?;
        let headers = headers_to_le_bytes(&headers);
        let mut reader = reader_for(&enc, &headers, payload);
        reader.tree = &decoded_tree;
        assert_eq!(decode_all_u64(&reader)?, GOLDEN_VALUES);
    }
    Ok(())
}

#[test]
fn test_pow2_raw_bits_formula_and_simd_sum_match_table() -> Result<()> {
    for sym in 0..MAX_SYMS {
        assert_eq!(
            crate::int::pow2_bin::raw_bits_of(sym as u8),
            crate::EBITS_TABLE[sym],
            "sym={sym}"
        );
    }
    // The SIMD sum must equal the scalar formula for every byte value, not just valid symbols.
    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0x5EB1_7500);
        for n in [
            0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 2_050, 8_192,
        ] {
            let syms: Vec<u8> = (0..n).map(|_| rng.random()).collect();
            assert_eq!(
                crate::int::simd::sum_pow2_raw_bits(&syms),
                crate::int::pow2_bin::sum_raw_bits(&syms),
                "n={n}"
            );
        }
        Ok(())
    })
}

#[test]
fn test_simd_pow2_values_match_scalar() -> Result<()> {
    with_each_simd_level(|| {
        simd_pow2_values_match_scalar();
        Ok(())
    })
}

fn simd_pow2_values_match_scalar() {
    let mut rng = StdRng::seed_from_u64(0x9_0002_B175);
    // Symbols `0..140` cover every raw width up to 57 bits; `0..86` up to 30 (`u32` kernel);
    // `0..76` up to 25 (`AVX-512` narrow); `0..56` up to 15 (byte-offset one-pass kernel).
    for (max_ebits, sym_end) in [(57u8, 140u8), (30, 86), (25, 76), (15, 56)] {
        for n in [
            0usize, 1, 3, 4, 5, 7, 8, 9, 31, 32, 33, 63, 64, 65, 255, 256, 257,
        ] {
            for start_bit in [0usize, 1, 7, 8, 63] {
                let syms: Vec<u8> = (0..n).map(|_| rng.random_range(0..sym_end)).collect();
                let bits = start_bit + crate::int::pow2_bin::sum_raw_bits(&syms);
                // Pad so every raw field starts at least 8 bytes before the end.
                let raw: Vec<u8> = (0..bits.div_ceil(8) + 8).map(|_| rng.random()).collect();

                let mut expected = vec![0u64; n];
                let mut bit_pos = start_bit;
                for (value, &s) in expected.iter_mut().zip(&syms) {
                    let eb = crate::EBITS_TABLE[usize::from(s)];
                    let byte = bit_pos >> 3;
                    let word = u64::from_le_bytes(raw[byte..byte + 8].try_into().unwrap());
                    let mask = (1u64 << eb) - 1;
                    *value = crate::int::pow2_bin::BASE_TABLE[usize::from(s)]
                        | ((word >> (bit_pos & 7)) & mask);
                    bit_pos += usize::from(eb);
                }

                let mut actual = vec![0u64; n];
                // SAFETY: symbols have at most `max_ebits` raw bits, `actual` holds `n` values, and
                // `raw` has 8 bytes of padding past the last field.
                let (done, end_bit) = unsafe {
                    crate::int::simd::reconstruct_pow2_values_prefix(
                        max_ebits,
                        &syms,
                        &raw,
                        start_bit,
                        &mut actual,
                    )
                };
                assert!(done <= n);
                assert_eq!(
                    actual[..done],
                    expected[..done],
                    "n={n} start_bit={start_bit}"
                );
                let expected_end = start_bit + crate::int::pow2_bin::sum_raw_bits(&syms[..done]);
                assert_eq!(end_bit, expected_end, "n={n} start_bit={start_bit}");
                if crate::int::simd::has_pow2_values_kernel() {
                    assert!(n - done < 16, "n={n} done={done}");
                }

                // The one-pass kernel writes every value through `map_out` and needs no padding.
                let unpadded = &raw[..bits.div_ceil(8)];
                let mut wide = vec![MaybeUninit::<u64>::uninit(); n];
                let mut narrow = vec![MaybeUninit::<u16>::uninit(); n];
                let wide_end = crate::int::simd::decode_pow2_values_into(
                    max_ebits,
                    &syms,
                    unpadded,
                    start_bit,
                    &mut wide,
                    |u| u,
                );
                let narrow_end = crate::int::simd::decode_pow2_values_into(
                    max_ebits,
                    &syms,
                    unpadded,
                    start_bit,
                    &mut narrow,
                    |u| u as u16,
                );
                assert_eq!(wide_end, narrow_end);
                if let Some(end) = wide_end {
                    assert_eq!(end, bits, "n={n} start_bit={start_bit}");
                    // SAFETY: the kernel wrote all `n` values.
                    let wide: Vec<u64> = wide.iter().map(|v| unsafe { v.assume_init() }).collect();
                    // SAFETY: as above.
                    let narrow: Vec<u16> =
                        narrow.iter().map(|v| unsafe { v.assume_init() }).collect();
                    assert_eq!(wide, expected, "n={n} start_bit={start_bit}");
                    let expected_narrow: Vec<u16> = expected.iter().map(|&v| v as u16).collect();
                    assert_eq!(narrow, expected_narrow, "n={n} start_bit={start_bit}");
                }
            }
        }
    }
}

/// Decodes sub-ranges that start and end mid-block, so the SIMD value path runs with a nonzero
/// starting bit offset and hands raw fields in each block's last 8 bytes to the scalar reader.
#[test]
fn test_decode_ranges_with_raw_bits() -> Result<()> {
    with_each_simd_level(decode_ranges_with_raw_bits)
}

fn decode_ranges_with_raw_bits() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x0DEC_0DE5);
    for (bits, block_shift) in [(16u32, 10u8), (31, 10), (56, 12), (63, 10)] {
        let len = 3_000usize;
        let values: Vec<u64> = (0..len)
            .map(|i| {
                // Runs of small values put several fields at the same offset near block ends.
                if i % 50 < 10 {
                    rng.random_range(0..32)
                } else {
                    rng.random_range(0..(1u64 << bits))
                }
            })
            .collect();
        let enc = encode_primitive_slice(
            &values,
            false,
            Validity::AllValid,
            PivcoOptions::pha().with_block_shift(block_shift),
        )?;
        let headers = headers_to_le_bytes(&enc.block_headers);
        let raw_bytes = raw_words_to_le_bytes(&enc.raw_bits);
        let reader = BlockReader {
            tree: &enc.tree,
            headers_bytes: &headers,
            tree_payload: &enc.tree_payload,
            raw_bits: &raw_bytes,
            tree_base_offset: 0,
            raw_base_word_offset: 0,
            block_shift: enc.block_shift,
            offset: 0,
            len,
            last_block_len: enc.last_block_len,
        };
        let mut ws = DecodeWorkspace::for_tree(&enc.tree, reader.block_values());
        for block_idx in 0..reader.num_blocks() {
            let block_len = reader.block_len(block_idx);
            let block_start = block_idx * reader.block_values();
            for (start, end) in [
                (0, block_len),
                (1, block_len),
                (0, block_len - 3),
                (5, 6),
                (7, 300),
            ] {
                let end = end.min(block_len);
                let mut out = vec![MaybeUninit::<u64>::uninit(); end - start];
                reader.decode_range_into(block_idx, start, end, &mut ws, &mut out, |u| u)?;
                // SAFETY: `decode_range_into` initialized every element.
                let out: Vec<u64> = out
                    .into_iter()
                    .map(|v| unsafe { v.assume_init() })
                    .collect();
                assert_eq!(
                    out,
                    values[block_start + start..block_start + end],
                    "bits={bits} block={block_idx} range={start}..{end}"
                );
            }
        }
    }
    Ok(())
}

/// Blocks where only a few values have raw bits: every field sits near the end of a short raw
/// buffer, which used to send almost the whole block to the scalar reader. Decodes into `u16` to
/// cover narrowing output.
#[test]
fn test_decode_rare_raw_bits_into_narrow_output() -> Result<()> {
    with_each_simd_level(decode_rare_raw_bits_into_narrow_output)
}

fn decode_rare_raw_bits_into_narrow_output() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x5A7E_B175);
    let len = 10_000usize;
    let values: Vec<u64> = (0..len)
        .map(|i| {
            if i % 997 == 0 {
                rng.random_range(32..60_000)
            } else {
                rng.random_range(0..4)
            }
        })
        .collect();
    let enc = encode_primitive_slice(&values, false, Validity::AllValid, PivcoOptions::pha())?;
    let headers = headers_to_le_bytes(&enc.block_headers);
    let raw_bytes = raw_words_to_le_bytes(&enc.raw_bits);
    let reader = BlockReader {
        tree: &enc.tree,
        headers_bytes: &headers,
        tree_payload: &enc.tree_payload,
        raw_bits: &raw_bytes,
        tree_base_offset: 0,
        raw_base_word_offset: 0,
        block_shift: enc.block_shift,
        offset: 0,
        len,
        last_block_len: enc.last_block_len,
    };
    let mut ws = DecodeWorkspace::for_tree(&enc.tree, reader.block_values());
    let mut out = vec![MaybeUninit::<u16>::uninit(); len];
    let mut pos = 0usize;
    for block_idx in 0..reader.num_blocks() {
        let n = reader.block_len(block_idx);
        reader.decode_range_into(block_idx, 0, n, &mut ws, &mut out[pos..pos + n], |u| {
            u as u16
        })?;
        pos += n;
    }
    // SAFETY: `decode_range_into` initialized every element.
    let out: Vec<u64> = out
        .into_iter()
        .map(|v| u64::from(unsafe { v.assume_init() }))
        .collect();
    assert_eq!(out, values);
    Ok(())
}

/// Every unlisted bitmap marker is reserved, and block decode rejects it.
#[test]
fn test_int_decode_rejects_reserved_bitmap_markers() -> Result<()> {
    // The root bitmap marker follows the block's `hdr_len: u16`; swap in reserved markers.
    let enc = encode_primitive_slice(
        &GOLDEN_VALUES,
        false,
        Validity::AllValid,
        PivcoOptions::ph().with_block_shift(10),
    )?;
    let headers = headers_to_le_bytes(&enc.block_headers);
    assert_eq!(enc.tree_payload[2], BitmapMarker::Raw.to_byte());
    for marker in [0x05u8, 0x10, 0x7F, 0x90, 0xA0, 0xB0, 0xFF] {
        let mut payload = enc.tree_payload.clone();
        payload[2] = marker;
        assert!(
            decode_all_u64(&reader_for(&enc, &headers, &payload)).is_err(),
            "bitmap marker {marker:#x}"
        );
    }
    Ok(())
}

fn fnv1a_128(bytes: &[u8]) -> u128 {
    let mut hash: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
    for &b in bytes {
        hash ^= u128::from(b);
        hash = hash.wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013b);
    }
    hash
}

#[test]
fn test_bernoulli_rans_tables_and_pinned_wire_bytes() -> Result<()> {
    const PINNED: [(u128, [u16; 4]); 16] = [
        (0x91d9_fa87_5923_30cb_b4cc_b39b_046d_c53d, [1779, 2, 1, 1]),
        (0xa7a1_cafc_913e_de26_ec8c_409f_f035_ac31, [1567, 29, 1, 1]),
        (0x582e_232d_e7eb_198f_f475_a3aa_9571_9ae4, [1379, 52, 1, 1]),
        (0x451f_14cf_22d0_d122_7ad6_4716_ee2e_7dbd, [1214, 73, 1, 1]),
        (0xd55c_229b_df34_4d0b_2706_8576_72ca_8f2f, [1063, 85, 1, 1]),
        (0x3f3e_b281_9d79_297b_eb45_c92f_cb65_17be, [927, 92, 1, 1]),
        (0x4c20_73fa_e00d_953c_0577_35a5_b508_7324, [808, 96, 1, 1]),
        (0xb785_5b15_4cc3_8970_83ed_ed82_5c27_d119, [702, 98, 1, 1]),
        (0xbea1_a964_4f30_bbbd_976b_e0cf_08fe_eddd, [608, 99, 1, 1]),
        (0x5648_cd72_d9df_a6d1_f72a_6e3e_6aab_7f77, [525, 96, 1, 1]),
        (0x4fbf_4d7b_1f77_74ec_973b_e434_c60c_1bae, [452, 93, 1, 1]),
        (0x3509_bf57_9813_da99_1ef0_ed5c_9815_52ea, [389, 89, 1, 1]),
        (0xcc3b_ad7d_c514_978e_66f8_9514_0de3_270a, [333, 85, 1, 1]),
        (0x6692_93c5_0712_d20d_da7f_42fb_fcfc_5d1c, [284, 79, 2, 1]),
        (0x8767_17d6_92ab_f4eb_514d_a378_a0c5_d9cd, [241, 74, 2, 1]),
        (0xdb06_a16e_14ab_542f_4bb8_7237_e2cf_8161, [205, 68, 2, 1]),
    ];

    for (table_idx, &(expected_hash, expected_samples)) in PINNED.iter().enumerate() {
        let freqs = compute_bernoulli_freqs((table_idx + 1) as u64);
        assert_eq!(freqs.iter().map(|&f| u32::from(f)).sum::<u32>(), 2048);
        let mut le_bytes = [0u8; 512];
        for (i, &f) in freqs.iter().enumerate() {
            le_bytes[i * 2..i * 2 + 2].copy_from_slice(&f.to_le_bytes());
        }
        assert_eq!(fnv1a_128(&le_bytes), expected_hash);
        assert_eq!(
            [freqs[0x00], freqs[0x01], freqs[0x0F], freqs[0xFF]],
            expected_samples
        );
    }

    let raw_vals: Vec<u32> = (0..128u32).map(|i| i & 1).collect();
    let mut all_const_vals = vec![0u32; 1024];
    all_const_vals.extend(core::iter::repeat_n(1u32, 1024));
    let mut sparse_one_vals = vec![0u32; 2048];
    for idx in [17usize, 503, 1029, 2001] {
        sparse_one_vals[idx] = 1;
    }
    let mut sparse_zero_vals = vec![1u32; 2048];
    for idx in [19usize, 509, 1031, 2003] {
        sparse_zero_vals[idx] = 0;
    }
    let mut rng = StdRng::seed_from_u64(0x91A5_0001);
    let rans_vals: Vec<u32> = (0..4096)
        .map(|_| u32::from(rng.random_range(0..100u32) < 10))
        .collect();

    let cases = [
        (
            "raw",
            raw_vals,
            10u8,
            BitmapMarker::Raw.to_byte(),
            8usize,
            0x9c9b_b7d2_9465_995b_e47d_da30_756f_9b19u128,
            20usize,
            0xd6ba_c055_1bb1_7467_f43a_16de_aa57_cc2cu128,
        ),
        (
            "all_zero_one",
            all_const_vals,
            10,
            BitmapMarker::AllZero.to_byte(),
            12,
            0x0770_fc1a_976d_2f23_958e_3fae_44c4_b191,
            8,
            0x463e_645f_0e65_9956_a33f_ff5e_6d02_b956,
        ),
        (
            "sparse_one",
            sparse_one_vals,
            11,
            BitmapMarker::SparseOnes.to_byte(),
            8,
            0x9cb9_86a6_c465_995b_e47d_da39_a0cf_60dd,
            16,
            0xd39a_5dec_ade7_943e_f927_245f_8be3_cbe1,
        ),
        (
            "sparse_zero",
            sparse_zero_vals,
            11,
            BitmapMarker::SparseZeros.to_byte(),
            8,
            0x9cb9_86a6_c465_995b_e47d_da39_a0cf_60dd,
            16,
            0x9bd5_96ff_7772_1bdc_9711_ea18_d20a_dbca,
        ),
        (
            "static_rans",
            rans_vals,
            12,
            0x86,
            8,
            0x9da7_f8bd_7965_995b_e47d_da82_f9f0_a1ba,
            368,
            0xcd7f_19fc_38a3_c020_8581_dc07_a01b_1392,
        ),
    ];

    for (name, vals, shift, marker, hdr_len, hdr_hash, pay_len, pay_hash) in cases {
        let enc = encode_primitive_slice(
            &vals,
            false,
            Validity::AllValid,
            PivcoOptions::pha().with_block_shift(shift),
        )?;
        let headers = headers_to_le_bytes(&enc.block_headers);
        let raw_bytes = raw_words_to_le_bytes(&enc.raw_bits);
        let payload = &enc.tree_payload;
        // Each block starts with `hdr_len: u16`, then the root's marker in `node_headers`.
        assert_eq!(payload[2], marker, "{name}: marker mismatch");
        if name == "all_zero_one" {
            assert_eq!(payload[6], BitmapMarker::AllOne.to_byte());
        }
        assert_eq!(headers.len(), hdr_len, "{name}: header len");
        assert_eq!(fnv1a_128(&headers), hdr_hash, "{name}: header hash");
        assert_eq!(payload.len(), pay_len, "{name}: payload len");
        assert_eq!(fnv1a_128(payload), pay_hash, "{name}: payload hash");
        let reader = BlockReader {
            tree: &enc.tree,
            headers_bytes: &headers,
            tree_payload: payload,
            raw_bits: &raw_bytes,
            tree_base_offset: 0,
            raw_base_word_offset: 0,
            block_shift: enc.block_shift,
            offset: 0,
            len: vals.len(),
            last_block_len: enc.last_block_len,
        };
        let decoded: Vec<u32> = decode_all_u64(&reader)?
            .into_iter()
            .map(|u| u as u32)
            .collect();
        assert_eq!(decoded, vals, "{name}: roundtrip mismatch");
    }
    Ok(())
}

#[test]
fn test_block_reader_try_new_and_validate_block_headers() -> Result<()> {
    // 1. Valid multi-block stream with extra bits (`has_extra_bits == true`).
    let vals: Vec<u64> = (0..2_500u64)
        .map(|i| if i % 10 == 0 { 1000 + i } else { i % 16 })
        .collect();
    let enc = encode_primitive_slice(
        &vals,
        false,
        Validity::AllValid,
        PivcoOptions::pha().with_block_shift(10),
    )?;
    assert!(enc.tree.has_extra_bits());
    let headers = headers_to_le_bytes(&enc.block_headers);
    let raw_bytes = raw_words_to_le_bytes(&enc.raw_bits);

    // Valid full view.
    let reader = BlockReader::try_new(
        &enc.tree,
        enc.features.bits(),
        &headers,
        &enc.tree_payload,
        &raw_bytes,
        0,
        0,
        enc.block_shift,
        0,
        vals.len(),
        enc.last_block_len,
    )?;
    assert_eq!(decode_all_u64(&reader)?, vals);

    // Valid sliced view starting at an in-block offset within block 0.
    let sliced = BlockReader::try_new(
        &enc.tree,
        0,
        &headers,
        &enc.tree_payload,
        &raw_bytes,
        0,
        0,
        enc.block_shift,
        17,
        vals.len() - 17,
        enc.last_block_len,
    )?;
    assert_eq!(decode_all_u64(&sliced)?, &vals[17..]);

    // Rejects byte-only SEGMENT_TREES (bit 0) and reserved bits.
    for bad_feat in [1u64, 2, u64::MAX] {
        assert!(
            BlockReader::try_new(
                &enc.tree,
                bad_feat,
                &headers,
                &enc.tree_payload,
                &raw_bytes,
                0,
                0,
                enc.block_shift,
                0,
                vals.len(),
                enc.last_block_len,
            )
            .is_err(),
            "features {bad_feat:#x}"
        );
    }

    // Rejects invalid `block_shift`.
    for bad_shift in [0u8, 9, 14, 255] {
        assert!(
            BlockReader::try_new(
                &enc.tree,
                0,
                &headers,
                &enc.tree_payload,
                &raw_bytes,
                0,
                0,
                bad_shift,
                0,
                vals.len(),
                enc.last_block_len,
            )
            .is_err(),
            "block_shift {bad_shift}"
        );
    }

    // Rejects `offset >= block_values`.
    assert!(
        BlockReader::try_new(
            &enc.tree,
            0,
            &headers,
            &enc.tree_payload,
            &raw_bytes,
            0,
            0,
            enc.block_shift,
            1024,
            10,
            enc.last_block_len,
        )
        .is_err()
    );

    // Rejects `last_block_len == 0` or `> block_values`, or `offset + len` past `last_block_len`.
    for bad_last in [0u16, 1025] {
        assert!(
            BlockReader::try_new(
                &enc.tree,
                0,
                &headers,
                &enc.tree_payload,
                &raw_bytes,
                0,
                0,
                enc.block_shift,
                0,
                vals.len(),
                bad_last,
            )
            .is_err(),
            "last_block_len {bad_last}"
        );
    }
    assert!(
        BlockReader::try_new(
            &enc.tree,
            0,
            &headers,
            &enc.tree_payload,
            &raw_bytes,
            0,
            0,
            enc.block_shift,
            1,
            vals.len(),
            enc.last_block_len,
        )
        .is_err()
    );

    // Rejects unaligned `raw_bits_len` (`% 8 != 0`) when `has_extra_bits == true`.
    let mut unaligned_raw = raw_bytes.clone();
    unaligned_raw.push(0);
    assert!(
        crate::validate_block_headers(
            &headers,
            enc.tree_payload.len(),
            unaligned_raw.len(),
            0,
            0,
            3,
            true,
        )
        .is_err()
    );
    assert!(
        BlockReader::try_new(
            &enc.tree,
            0,
            &headers,
            &enc.tree_payload,
            &unaligned_raw,
            0,
            0,
            enc.block_shift,
            0,
            vals.len(),
            enc.last_block_len,
        )
        .is_err()
    );

    // Rejects `expected_blocks` overflow in `validate_block_headers`.
    assert!(
        crate::validate_block_headers(
            &headers,
            enc.tree_payload.len(),
            raw_bytes.len(),
            0,
            0,
            usize::MAX,
            true
        )
        .is_err()
    );

    // 2. Empty stream valid and invalid cases.
    let empty_enc =
        encode_primitive_slice::<u64>(&[], false, Validity::AllValid, PivcoOptions::pha())?;
    let empty_reader = BlockReader::try_new(
        &empty_enc.tree,
        0,
        &[],
        &[],
        &[],
        0,
        0,
        empty_enc.block_shift,
        0,
        0,
        0,
    )?;
    assert_eq!(decode_all_u64(&empty_reader)?, Vec::<u64>::new());
    assert!(
        BlockReader::try_new(
            &empty_enc.tree,
            0,
            &[],
            &[],
            &[],
            0,
            0,
            empty_enc.block_shift,
            1,
            0,
            0,
        )
        .is_err()
    );
    assert!(
        BlockReader::try_new(
            &empty_enc.tree,
            0,
            &[],
            &[],
            &[],
            0,
            0,
            empty_enc.block_shift,
            0,
            0,
            1,
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn test_int_decode_rejects_oversized_last_block_len() -> Result<()> {
    let mut values = vec![0u64; 256];
    values[7] = 1;
    let enc = encode_primitive_slice(
        &values,
        false,
        Validity::AllValid,
        PivcoOptions::pha().with_block_shift(10),
    )?;
    let headers = headers_to_le_bytes(&enc.block_headers);
    let raw_bytes = raw_words_to_le_bytes(&enc.raw_bits);
    let reader = BlockReader {
        tree: &enc.tree,
        headers_bytes: &headers,
        tree_payload: &enc.tree_payload,
        raw_bits: &raw_bytes,
        tree_base_offset: 0,
        raw_base_word_offset: 0,
        block_shift: enc.block_shift,
        offset: 0,
        len: 1,
        last_block_len: (crate::MAX_BYTE_BLOCK_SIZE + 1) as u16,
    };
    let mut ws = DecodeWorkspace::empty();
    let mut out = [MaybeUninit::<u64>::uninit(); 1];
    assert!(
        reader
            .decode_range_into(0, 0, 1, &mut ws, &mut out, |u| u)
            .is_err()
    );
    Ok(())
}

#[test]
fn test_root_only_int_spine_predicate_unaligned_slices_and_inverted_tails() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x1E75_B175);
    let bv = 1024usize;
    let tail_len = 71usize; // non-word-aligned and non-byte-aligned
    let mut values = Vec::with_capacity(bv * 6 + tail_len);

    // Block 0: AllZero (all 0).
    values.extend(core::iter::repeat_n(0u64, bv));
    // Block 1: AllOne (no 0).
    for i in 0..bv {
        values.push(1 + (i % 6) as u64);
    }
    // Block 2: SparseOnes (almost all 0).
    for i in 0..bv {
        values.push(if i % 53 == 7 { 3 } else { 0 });
    }
    // Block 3: SparseZeros (almost all non-zero).
    for i in 0..bv {
        values.push(if i % 59 == 11 { 0 } else { 1 + (i % 5) as u64 });
    }
    // Block 4: Raw (~50/50 mix).
    for _ in 0..bv {
        values.push(if rng.random::<bool>() {
            0
        } else {
            rng.random_range(1..=7)
        });
    }
    // Block 5: rANS-friendly biased mix (~85% 0).
    for _ in 0..bv {
        values.push(if rng.random_ratio(85, 100) {
            0
        } else {
            rng.random_range(1..=7)
        });
    }
    // Block 6: Partial tail block.
    for i in 0..tail_len {
        values.push(if i % 3 == 0 { 0 } else { 1 + (i % 6) as u64 });
    }
    let len = values.len();

    for opts in [
        PivcoOptions::pha().with_block_shift(10),
        PivcoOptions::ph().with_block_shift(10),
        PivcoOptions::op_pha().with_block_shift(10),
    ] {
        let enc = encode_primitive_slice(&values, false, Validity::AllValid, opts)?;
        let rank0 = enc.tree.sym_to_rank()[0];
        let pred = RankPredicate::Eq(rank0);
        // Confirm the root-only direct-bits path is actually taken.
        assert!(
            crate::codec::root_only_decision(enc.tree.tree(), pred).is_some(),
            "expected root-only decision for {opts:?}"
        );

        let headers = headers_to_le_bytes(&enc.block_headers);
        let raw_bytes = raw_words_to_le_bytes(&enc.raw_bits);
        let reader = BlockReader {
            tree: &enc.tree,
            headers_bytes: &headers,
            tree_payload: &enc.tree_payload,
            raw_bits: &raw_bytes,
            tree_base_offset: 0,
            raw_base_word_offset: 0,
            block_shift: enc.block_shift,
            offset: 0,
            len,
            last_block_len: enc.last_block_len,
        };
        let mut ws = DecodeWorkspace::empty();
        let mut buf = vec![0xFFu8; len.div_ceil(8)];

        // Test aligned start + partial-word tail, and non-word-aligned offsets that leave
        // `acc_bits != 0` across every subsequent full interior block.
        for (offset, slice_len) in [
            (0usize, len),
            (0, bv + 13),
            (1, len - 1),
            (7, len - 11),
            (8, len - 15),
            (63, len - 64),
            (bv - 1, 3 * bv + 19),
        ] {
            let sliced = BlockReader {
                offset: u16::try_from(offset).unwrap_or_else(|_| unreachable!()),
                len: slice_len,
                last_block_len: if (offset + slice_len).div_ceil(bv) == len.div_ceil(bv) {
                    enc.last_block_len
                } else {
                    u16::try_from(bv).unwrap_or_else(|_| unreachable!())
                },
                ..reader
            };
            for negate in [false, true] {
                let mut expected = vec![0u8; slice_len.div_ceil(8)];
                for i in 0..slice_len {
                    if (values[offset + i] == 0) ^ negate {
                        expected[i >> 3] |= 1u8 << (i & 7);
                    }
                }
                let got = sliced.evaluate_spine_predicate(pred, negate)?;
                assert_eq!(
                    got, expected,
                    "evaluate_spine_predicate mismatch for offset={offset} slice_len={slice_len} negate={negate} {opts:?}"
                );
                let out_len = slice_len.div_ceil(8);
                buf[..out_len].fill(0xFF);
                sliced.evaluate_spine_predicate_into(pred, negate, &mut ws, &mut buf[..out_len])?;
                assert_eq!(
                    &buf[..out_len],
                    expected.as_slice(),
                    "evaluate_spine_predicate_into mismatch for offset={offset} slice_len={slice_len} negate={negate} {opts:?}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_int_shallow_fast_modes_and_cached_tree() -> Result<()> {
    let chunk1: Vec<u64> = (0..3000)
        .map(|i| match i % 11 {
            0 => 0,
            1..=4 => (i % 7) as u64,
            5..=8 => 100 + (i * 13 % 500) as u64,
            _ => 50_000 + (i * 37 % 10_000) as u64,
        })
        .collect();
    let chunk2: Vec<u64> = (0..2500)
        .map(|i| match i % 9 {
            0 => 1,
            1..=4 => (i % 5) as u64,
            _ => 120 + (i * 7 % 400) as u64,
        })
        .collect();
    // Chunk3 introduces a huge value whose Pow2-Bin symbol is absent from chunk1's tree.
    let mut chunk3 = chunk2.clone();
    chunk3[1234] = 1u64 << 45;

    for effort in [
        crate::JointEffort::default(),
        crate::JointEffort::Shallow(crate::ShallowDepth::D3),
        crate::JointEffort::Shallow(crate::ShallowDepth::D2),
        crate::JointEffort::Shallow(crate::ShallowDepth::D1),
        crate::JointEffort::Shallow(crate::ShallowDepth::D0),
    ] {
        let opts = PivcoOptions::ph().with_joint_effort(effort);
        let mut cached: Option<IntTree> = None;

        // First chunk: cache miss -> fits tree and populates `cached`.
        let (enc1, hit1) = crate::encode_primitive_slice_with_cached_tree(
            &chunk1,
            false,
            Validity::AllValid,
            &mut cached,
            opts,
        )?;
        assert!(!hit1, "effort={effort:?} first call must miss");
        assert!(cached.is_some());
        let tree1_bytes = cached.as_ref().unwrap().tree().to_bytes();

        // Decode & verify chunk1.
        let headers1 = headers_to_le_bytes(&enc1.block_headers);
        let raw1 = raw_words_to_le_bytes(&enc1.raw_bits);
        let r1 = BlockReader::try_new(
            &enc1.tree,
            enc1.features.bits(),
            &headers1,
            &enc1.tree_payload,
            &raw1,
            0,
            0,
            enc1.block_shift,
            0,
            chunk1.len(),
            enc1.last_block_len,
        )?;
        assert_eq!(decode_all_u64(&r1)?, chunk1, "effort={effort:?} chunk1");

        // Second chunk: all symbols present -> cache HIT (tree bytes unchanged).
        let (enc2, hit2) = crate::encode_primitive_slice_with_cached_tree(
            &chunk2,
            false,
            Validity::AllValid,
            &mut cached,
            opts,
        )?;
        assert!(hit2, "effort={effort:?} should hit cached tree on chunk2");
        assert_eq!(
            enc2.tree.tree().to_bytes(),
            tree1_bytes,
            "effort={effort:?} should keep cached tree bytes on chunk2"
        );
        let headers2 = headers_to_le_bytes(&enc2.block_headers);
        let raw2 = raw_words_to_le_bytes(&enc2.raw_bits);
        let r2 = BlockReader::try_new(
            &enc2.tree,
            enc2.features.bits(),
            &headers2,
            &enc2.tree_payload,
            &raw2,
            0,
            0,
            enc2.block_shift,
            0,
            chunk2.len(),
            enc2.last_block_len,
        )?;
        assert_eq!(decode_all_u64(&r2)?, chunk2, "effort={effort:?} chunk2");

        // Third chunk: unseen symbol -> refits and updates `cached`.
        let (enc3, hit3) = crate::encode_primitive_slice_with_cached_tree(
            &chunk3,
            false,
            Validity::AllValid,
            &mut cached,
            opts,
        )?;
        assert!(!hit3, "effort={effort:?} should miss on unseen symbol");
        assert_ne!(
            enc3.tree.tree().to_bytes(),
            tree1_bytes,
            "effort={effort:?} should refit tree on unseen symbol in chunk3"
        );
        assert_eq!(
            cached.as_ref().unwrap().tree().to_bytes(),
            enc3.tree.tree().to_bytes()
        );
        let headers3 = headers_to_le_bytes(&enc3.block_headers);
        let raw3 = raw_words_to_le_bytes(&enc3.raw_bits);
        let r3 = BlockReader::try_new(
            &enc3.tree,
            enc3.features.bits(),
            &headers3,
            &enc3.tree_payload,
            &raw3,
            0,
            0,
            enc3.block_shift,
            0,
            chunk3.len(),
            enc3.last_block_len,
        )?;
        assert_eq!(decode_all_u64(&r3)?, chunk3, "effort={effort:?} chunk3");
    }

    // Signed negative rejection on cached-tree path.
    let pos: Vec<i64> = (0..1200).map(|i| (i % 64) as i64).collect();
    let mut neg = pos.clone();
    neg[777] = -5;
    let mut cached: Option<IntTree> = None;
    let _ = crate::encode_primitive_slice_with_cached_tree(
        &pos,
        true,
        Validity::AllValid,
        &mut cached,
        PivcoOptions::ph().with_joint_effort(crate::JointEffort::Shallow(crate::ShallowDepth::D3)),
    )?;
    assert!(
        crate::encode_primitive_slice_with_cached_tree(
            &neg,
            true,
            Validity::AllValid,
            &mut cached,
            PivcoOptions::ph()
                .with_joint_effort(crate::JointEffort::Shallow(crate::ShallowDepth::D3)),
        )
        .is_err()
    );

    // OrderPreserving option must not reuse a non-ordered cached Huffman tree.
    let (enc_op, hit_op) = crate::encode_primitive_slice_with_cached_tree(
        &pos,
        true,
        Validity::AllValid,
        &mut cached,
        PivcoOptions::op_pha(),
    )?;
    assert!(!hit_op);
    assert!(enc_op.tree.tree().is_order_preserving());

    // All-set Validity::Bitmask on values >= 32 should still hit the cached tree.
    let big_vals: Vec<u64> = (0..1200).map(|i| 1000 + (i as u64)).collect();
    let all_ones = vec![0xFFu8; big_vals.len().div_ceil(8)];
    let bm = Validity::Bitmask {
        bytes: &all_ones,
        bit_offset: 0,
    };
    let mut big_cache: Option<IntTree> = None;
    let (_, h1) = crate::encode_primitive_slice_with_cached_tree(
        &big_vals,
        false,
        bm,
        &mut big_cache,
        PivcoOptions::ph(),
    )?;
    let (_, h2) = crate::encode_primitive_slice_with_cached_tree(
        &big_vals,
        false,
        bm,
        &mut big_cache,
        PivcoOptions::ph(),
    )?;
    assert!(!h1);
    assert!(
        h2,
        "all-set bitmask should hit cached tree without < 32 fill symbol"
    );

    // Empty slice reports `reused = false`.
    let mut empty_cache: Option<IntTree> = None;
    let (_, hit_empty) = crate::encode_primitive_slice_with_cached_tree::<u64>(
        &[],
        false,
        Validity::AllValid,
        &mut empty_cache,
        PivcoOptions::ph(),
    )?;
    assert!(!hit_empty);
    Ok(())
}
