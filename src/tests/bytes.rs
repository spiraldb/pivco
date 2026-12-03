// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

use super::with_each_simd_level;
use crate::PivcoTree;
use crate::PivcoTreeMode;
use crate::Result;
use alloc::vec;
use alloc::vec::Vec;
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;

#[test]
fn test_byte_codec_all_256_symbols_and_predicates() -> Result<()> {
    // Exercise every single byte value `0..=255` across multiple blocks (including rank 255).
    let mut input = Vec::with_capacity(40_000);
    for i in 0..40_000usize {
        if i % 5 == 0 {
            input.push(255);
        } else if i % 7 == 0 {
            input.push(0);
        } else {
            input.push((i.wrapping_mul(37).wrapping_add(13) & 0xFF) as u8);
        }
    }

    for opts in [
        crate::ByteOptions::ph().with_block_size(4_096),
        crate::ByteOptions::pha().with_block_size(16_384),
        crate::ByteOptions::op_pha().with_block_size(crate::MAX_BYTE_BLOCK_SIZE),
    ] {
        let encoded = crate::EncodedBytes::encode(&input, opts)?;
        assert_eq!(encoded.tree().rank_to_sym().len(), crate::MAX_SYMBOLS);
        assert_eq!(encoded.len(), input.len());

        // Round-trip through binary container.
        let wire = encoded.to_bytes()?;
        let reloaded = crate::EncodedBytes::from_bytes(&wire)?;
        assert_eq!(reloaded, encoded);
        assert_eq!(reloaded.decode()?, input);

        // Point access across block boundaries.
        for idx in [
            0,
            1,
            4_095,
            4_096,
            16_383,
            16_384,
            32_767,
            32_768,
            input.len() - 1,
        ] {
            assert_eq!(reloaded.get(idx)?, input[idx], "get({idx}) mismatch");
        }

        // Cross-block range decode.
        assert_eq!(reloaded.decode_range(4_090, 16_390)?, &input[4_090..16_390]);
        assert_eq!(reloaded.decode_range(100, 100)?, Vec::<u8>::new());

        // Equality pushdown works in every mode, including for symbol 255 and symbol 0.
        for target in [0u8, 127, 255] {
            let eq_mask = reloaded.evaluate_predicate(crate::BytePredicate::Eq(target))?;
            let ne_mask = reloaded.evaluate_predicate(crate::BytePredicate::NotEq(target))?;
            for (i, &b) in input.iter().enumerate() {
                let eq_bit = (eq_mask[i >> 3] >> (i & 7)) & 1 != 0;
                let ne_bit = (ne_mask[i >> 3] >> (i & 7)) & 1 != 0;
                assert_eq!(eq_bit, b == target);
                assert_eq!(ne_bit, b != target);
            }
        }

        // Range pushdown works in OrderPreserving mode, and rejects non-OP trees cleanly.
        if reloaded.tree().is_order_preserving() {
            for target in [0u8, 1, 128, 254, 255] {
                for pred in [
                    crate::BytePredicate::Lt(target),
                    crate::BytePredicate::Lte(target),
                    crate::BytePredicate::Gt(target),
                    crate::BytePredicate::Gte(target),
                ] {
                    let mask = reloaded.evaluate_predicate(pred)?;
                    for (i, &b) in input.iter().enumerate() {
                        let bit = (mask[i >> 3] >> (i & 7)) & 1 != 0;
                        let expected = match pred {
                            crate::BytePredicate::Lt(v) => b < v,
                            crate::BytePredicate::Lte(v) => b <= v,
                            crate::BytePredicate::Gt(v) => b > v,
                            crate::BytePredicate::Gte(v) => b >= v,
                            crate::BytePredicate::Eq(_) | crate::BytePredicate::NotEq(_) => {
                                unreachable!()
                            }
                        };
                        assert_eq!(bit, expected, "pred {pred:?} mismatch at {i}");
                    }
                }
            }
        } else {
            assert!(
                reloaded
                    .evaluate_predicate(crate::BytePredicate::Lt(128))
                    .is_err()
            );
        }
    }

    // Verify `from_code_lens` reconstructs the exact same Huffman tree from `code_lens()`.
    let counts = crate::histogram(&input);
    let tree = PivcoTree::from_histogram(&counts, PivcoTreeMode::Huffman, true);
    let lens = tree.code_lens();
    let rebuilt = PivcoTree::from_code_lens(&lens, true)?;
    assert_eq!(rebuilt, tree);
    Ok(())
}

#[test]
fn test_compress_bytes_into_any_offset_roundtrips() -> Result<()> {
    // The container is written in place after the header, tree and offsets, so PHA's aligned
    // sparse and rANS bitmaps must align to the block, not to the output buffer.
    let mut rng = StdRng::seed_from_u64(0x0069_6e70_6c61_6365);
    let input: Vec<u8> = (0..100_000)
        .map(|i| match rng.random_range(0..100) {
            0 => rng.random(),
            1..=3 => b'x',
            _ => b"ab"[i % 2],
        })
        .collect();
    let mut encoder = crate::ByteEncoder::new();
    for prefix in 0..4 {
        for opts in [crate::ByteOptions::ph(), crate::ByteOptions::pha()] {
            let mut out = vec![0xA5u8; prefix];
            encoder.compress_into(&input, opts, &mut out)?;
            assert_eq!(&out[..prefix], &vec![0xA5u8; prefix][..]);
            assert_eq!(crate::decompress_bytes(&out[prefix..])?, input);
            assert_eq!(out[prefix..], crate::compress_bytes(&input, opts)?[..]);
        }
    }
    Ok(())
}

#[test]
fn test_decompress_bytes_into_matches_input_around_block_edges() -> Result<()> {
    // Blocks decode in place except when fewer than `MERGE_OVERREAD` bytes follow them, so
    // cover last blocks shorter, equal to and longer than the overread slack.
    let mut rng = StdRng::seed_from_u64(0x7a65_726f_636f_7079);
    let block_size = 1024;
    let mut decoder = crate::ByteDecoder::new();
    for len in [
        1,
        63,
        64,
        65,
        1024,
        1024 + 63,
        1024 + 64,
        3 * 1024 - 1,
        3 * 1024 + 200,
    ] {
        let input: Vec<u8> = (0..len).map(|_| rng.random_range(0..40u8) * 3).collect();
        for opts in [crate::ByteOptions::ph(), crate::ByteOptions::pha()] {
            let compressed = crate::compress_bytes(&input, opts.with_block_size(block_size))?;
            assert_eq!(crate::decompressed_len(&compressed)?, len);
            let mut out = vec![0xEEu8; len + 100];
            assert_eq!(decoder.decompress_into(&compressed, &mut out)?, len);
            assert_eq!(&out[..len], &input[..]);
            assert!(
                out[len..].iter().all(|&b| b == 0xEE),
                "wrote past the decoded length"
            );
            assert!(
                decoder
                    .decompress_into(&compressed, &mut out[..len - 1])
                    .is_err()
            );
            assert_eq!(crate::decompress_bytes(&compressed)?, input);
        }
    }
    Ok(())
}

#[test]
fn test_byte_codec_skewed_text_and_edge_cases() -> Result<()> {
    // 1. Empty, 1-byte, and constant streams.
    for sample in [vec![], vec![0xAB], vec![0x42; 10_000]] {
        let compressed = crate::compress_bytes(&sample, crate::ByteOptions::pha())?;
        assert_eq!(crate::decompress_bytes(&compressed)?, sample);
    }

    // 2. Heavily skewed `proba80`-like stream: PHA must break the 1-bit/symbol Huffman floor.
    let mut rng = StdRng::seed_from_u64(0x5049_5643_4F5F_4259);
    let mut skewed = Vec::with_capacity(32_768);
    for _ in 0..32_768 {
        let r: u32 = rng.random_range(0..100);
        if r < 85 {
            skewed.push(b'a');
        } else if r < 95 {
            skewed.push(b'b');
        } else {
            skewed.push(b'c' + (r % 5) as u8);
        }
    }
    let ph = crate::EncodedBytes::encode(&skewed, crate::ByteOptions::ph())?;
    let pha = crate::EncodedBytes::encode(&skewed, crate::ByteOptions::pha())?;
    assert_eq!(ph.decode()?, skewed);
    assert_eq!(pha.decode()?, skewed);
    assert!(
        pha.compressed_bytes() < ph.compressed_bytes(),
        "expected PHA ({}) < PH ({}) on skewed bytes",
        pha.compressed_bytes(),
        ph.compressed_bytes()
    );
    // PHA breaks 1.0 bit/byte (4,096 bytes for 32,768 symbols).
    assert!(pha.compressed_bytes() < skewed.len() / 8);

    // 3. Reusable ByteEncoder / ByteDecoder across multiple blocks of prose text.
    let prose =
        b"The quick brown fox jumps over the lazy dog. PIVCO-Huffman wavelet trees!\n".repeat(500);
    let counts = crate::histogram(&prose);
    let tree = PivcoTree::from_histogram(&counts, PivcoTreeMode::Huffman, true);
    let mut encoder = crate::ByteEncoder::new();
    let mut decoder = crate::ByteDecoder::for_tree(&tree, 4_096);
    let mut wire = Vec::new();
    let mut out = vec![0u8; 4_096];
    for chunk in prose.chunks(4_096) {
        wire.clear();
        encoder.encode_block(&tree, chunk, true, &mut wire)?;
        decoder.decode_block(&tree, &wire, chunk.len(), &mut out[..chunk.len()])?;
        assert_eq!(&out[..chunk.len()], chunk);
        assert_eq!(
            crate::decode_symbol_at(&tree, &wire, chunk.len(), 0)?,
            chunk[0]
        );
        assert_eq!(
            crate::decode_symbol_at(&tree, &wire, chunk.len(), chunk.len() - 1)?,
            chunk[chunk.len() - 1]
        );
    }

    // 4. Error handling: missing symbol in tree, invalid container bytes, estimator sanity.
    let small_tree = PivcoTree::single_symbol(b'x');
    wire.clear();
    assert!(
        encoder
            .encode_block(&small_tree, b"xy", true, &mut wire)
            .is_err()
    );
    assert!(crate::decompress_bytes(b"BAD!").is_err());
    let (est_bits, is_op) = crate::estimate_byte_compressed_bits(
        &counts,
        prose.len(),
        4_096,
        crate::ByteOptions::op_pha(),
    )?;
    assert!(is_op);
    assert!(est_bits > 0 && est_bits < prose.len() * 8);
    Ok(())
}

/// Block decode must round-trip every bitmap kind and tree shape, and must reject or tolerate
/// any corrupted payload without panicking.
#[test]
fn test_block_decode_roundtrips_and_survives_corruption() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x504C_414E);
    let mut samples: Vec<Vec<u8>> = Vec::new();
    // Uniform bytes (raw bitmaps, flat subtrees), a skewed alphabet (all-one/all-zero and sparse
    // bitmaps), long runs (rANS bitmaps), and odd lengths.
    samples.push((0..4_096).map(|_| rng.random::<u8>()).collect());
    samples.push(
        (0..4_096)
            .map(|_| match rng.random_range(0..1_000u32) {
                0..=979 => b'a',
                980..=995 => b'b',
                r => b'c' + (r % 4) as u8,
            })
            .collect(),
    );
    let mut runs = Vec::with_capacity(4_096);
    while runs.len() < 4_096 {
        let sym = rng.random_range(0..12u8);
        let len = rng.random_range(1..200usize);
        runs.extend(core::iter::repeat_n(sym, len));
    }
    runs.truncate(4_096);
    samples.push(runs);
    samples.push((0..1_001).map(|_| rng.random_range(0..3u8) * 7).collect());
    samples.push(vec![9]);

    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0xC0_22_09_7E);
        let modes = [PivcoTreeMode::Huffman, PivcoTreeMode::OrderPreserving];
        for (sample, mode) in samples.iter().flat_map(|s| modes.map(|m| (s, m))) {
            let tree = PivcoTree::from_histogram(&crate::histogram(sample), mode, true);
            let mut wire = Vec::new();
            crate::ByteEncoder::new().encode_block(&tree, sample, true, &mut wire)?;
            let mut decoder = crate::ByteDecoder::for_tree(&tree, sample.len());
            assert_eq!(
                decoder.decode_block_slice(&tree, &wire, sample.len())?,
                &sample[..]
            );

            for _ in 0..if wire.is_empty() { 0 } else { 200 } {
                let mut bad = wire.clone();
                match rng.random_range(0..3u32) {
                    0 => bad.truncate(rng.random_range(0..wire.len())),
                    1 => {
                        let at = rng.random_range(0..bad.len());
                        bad[at] ^= 1 << rng.random_range(0..8u32);
                    }
                    _ => {
                        let at = rng.random_range(0..bad.len());
                        bad[at] = rng.random();
                    }
                }
                // Either an error or some decoded block; never a panic or an out-of-bounds read.
                let _ = decoder.decode_block_slice(&tree, &bad, sample.len());
            }
            // The decoder still works after rejecting corrupt blocks.
            assert_eq!(
                decoder.decode_block_slice(&tree, &wire, sample.len())?,
                &sample[..]
            );
        }
        Ok(())
    })
}

/// Input whose 4-block segments have unrelated byte distributions, so most get a tree of their
/// own: text, a run of one byte, uniform noise, digits, then text again.
fn segmented_input(block_size: usize) -> Vec<u8> {
    let mut rng = StdRng::seed_from_u64(0x7365_676d);
    let seg = 4 * block_size;
    let mut input = Vec::new();
    input.extend((0..seg).map(|_| b"etaoin shrdlu"[rng.random_range(0..13)]));
    input.extend(core::iter::repeat_n(0u8, seg));
    input.extend((0..seg).map(|_| rng.random::<u8>()));
    input.extend((0..seg).map(|_| b'0' + rng.random_range(0..10u8)));
    input.extend((0..seg + 333).map(|_| b"etaoin shrdlu"[rng.random_range(0..13)]));
    input
}

#[test]
fn test_segment_trees_roundtrip_through_every_api() -> Result<()> {
    use crate::ByteOptions;
    use crate::BytePredicate;
    use crate::EncodedBytes;

    let block_size = 1024;
    let input = segmented_input(block_size);
    for opts in [ByteOptions::ph(), ByteOptions::pha()] {
        let opts = opts.with_block_size(block_size).with_segment_blocks(4);
        let enc = EncodedBytes::encode(&input, opts)?;
        assert!(enc.trees().len() > 2, "{} trees", enc.trees().len());

        let wire = crate::compress_bytes(&input, opts)?;
        assert_eq!(wire, enc.to_bytes()?);
        assert_eq!(crate::decompress_bytes(&wire)?, input);
        let enc = EncodedBytes::from_bytes(&wire)?;
        assert_eq!(enc.decode()?, input);

        // One decoder across a segmented stream, a single-tree stream and back.
        let single = crate::compress_bytes(&input, opts.with_segment_blocks(0))?;
        assert!(
            single.len() > wire.len(),
            "{} <= {}",
            single.len(),
            wire.len()
        );
        let mut decoder = crate::ByteDecoder::new();
        let mut out = vec![0u8; input.len()];
        for w in [&wire, &single, &wire] {
            assert_eq!(decoder.decompress_into(w, &mut out)?, input.len());
            assert_eq!(out, input);
        }

        for (start, end) in [
            (0, 1),
            (4000, 4200),
            (3 * 4096 - 7, 4 * 4096 + 9),
            (0, input.len()),
        ] {
            assert_eq!(enc.decode_range(start, end)?, input[start..end]);
        }
        for i in (0..input.len()).step_by(97) {
            assert_eq!(enc.get(i)?, input[i], "index {i}");
        }

        let ordered = enc.trees().iter().all(PivcoTree::is_order_preserving);
        let mut preds = vec![BytePredicate::Eq(0), BytePredicate::NotEq(b'e')];
        if ordered {
            preds.extend([BytePredicate::Lt(b'5'), BytePredicate::Gte(b'a')]);
        }
        for pred in preds {
            let bits = enc.evaluate_predicate(pred)?;
            let want: Vec<u8> = input
                .chunks(8)
                .map(|c| {
                    c.iter().enumerate().fold(0u8, |acc, (i, &b)| {
                        let hit = match pred {
                            BytePredicate::Eq(v) => b == v,
                            BytePredicate::NotEq(v) => b != v,
                            BytePredicate::Lt(v) => b < v,
                            BytePredicate::Gte(v) => b >= v,
                            _ => unreachable!(),
                        };
                        acc | (u8::from(hit) << i)
                    })
                })
                .collect();
            assert_eq!(bits, want, "{pred:?}");
        }
    }
    Ok(())
}

#[test]
fn test_segment_trees_reject_bad_tree_indices() -> Result<()> {
    let block_size = 1024;
    let input = segmented_input(block_size);
    let opts = crate::ByteOptions::ph()
        .with_block_size(block_size)
        .with_segment_blocks(4);
    let enc = crate::EncodedBytes::encode(&input, opts)?;
    let wire = enc.to_bytes()?;
    let num_trees = enc.trees().len();
    let num_blocks = enc.num_blocks();

    // The block tree indices sit just before the offsets.
    let offsets_start = wire.len() - enc.payload().len() - 4 * (num_blocks + 1);
    let last_index = offsets_start - 2;
    let mut bad = wire.clone();
    bad[last_index..offsets_start].copy_from_slice(&(num_trees as u16).to_le_bytes());
    assert!(crate::decompress_bytes(&bad).is_err());
    assert!(crate::EncodedBytes::from_bytes(&bad).is_err());

    // Without the feature bit, the tree section reads as offsets and fails validation.
    let mut bad = wire.clone();
    bad[5] = 0;
    assert!(crate::decompress_bytes(&bad).is_err());

    for cut in [crate::ContainerHeader::BYTES + 1, offsets_start - 1] {
        assert!(crate::decompress_bytes(&wire[..cut]).is_err(), "cut {cut}");
    }
    Ok(())
}

/// The byte container rejects feature bits it does not support.
#[test]
fn test_byte_container_rejects_reserved_features() -> Result<()> {
    let mut container = crate::compress_bytes(b"coconut papaya", crate::ByteOptions::ph())?;
    assert_eq!(crate::decompress_bytes(&container)?, b"coconut papaya");
    for flags in [0x01u8, 0x80] {
        container[5] = flags;
        assert!(
            crate::decompress_bytes(&container).is_err(),
            "container features {flags:#x}"
        );
    }
    Ok(())
}

#[test]
fn test_decompress_rejects_lengths_the_container_cannot_hold() -> Result<()> {
    // A header claiming 2^62 bytes, with a single-leaf tree and no block offsets: an 20-byte
    // input must be rejected before anything that size is allocated.
    let header = crate::ContainerHeader {
        features: crate::FormatFeatures::NONE,
        block_size: 32_768,
        len: 1 << 62,
        tree_len: 2,
    };
    let mut bytes = header.to_bytes()?.to_vec();
    bytes.extend_from_slice(&[0x00, 0x07]);
    assert!(crate::decompressed_len(&bytes).is_err());
    assert!(crate::decompress_bytes(&bytes).is_err());

    // With 1-byte blocks, a length of `u64::MAX` is `u64::MAX` blocks, one more offset than
    // `usize` counts: the offset count must not wrap to an empty table.
    let mut wrap = bytes.clone();
    wrap[6..8].copy_from_slice(&1u16.to_le_bytes());
    wrap[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(crate::decompressed_len(&wrap).is_err());
    assert!(crate::decompress_bytes(&wrap).is_err());

    // The same claim backed by a block offset table is accepted, at most 32,768 bytes per offset.
    let mut ok = bytes[..crate::ContainerHeader::BYTES].to_vec();
    ok[8..16].copy_from_slice(&(2 * 32_768u64 + 5).to_le_bytes());
    ok.extend_from_slice(&[0x00, 0x07]);
    ok.extend_from_slice(&[0u8; 4 * 4]);
    assert_eq!(crate::decompressed_len(&ok)?, 2 * 32_768 + 5);
    assert_eq!(crate::decompress_bytes(&ok)?, vec![7u8; 2 * 32_768 + 5]);
    Ok(())
}
