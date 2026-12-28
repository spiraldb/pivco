// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

use core::mem::MaybeUninit;

use super::with_each_simd_level;
use crate::ByteBlock;
use crate::ByteDecoder;
use crate::ByteEncoder;
use crate::ByteOptions;
use crate::BytePredicate;
use crate::EncodedBytes;
use crate::PivcoTree;
use crate::PivcoTreeMode;
use crate::Result;
use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;

fn block<'a>(headers: &'a [u8], body: &'a [u8]) -> ByteBlock<'a> {
    ByteBlock { headers, body }
}

fn assert_ph_block(tree: &PivcoTree, input: &[u8], expected: ByteBlock<'_>) -> Result<()> {
    let mut headers = Vec::new();
    let mut body = Vec::new();
    ByteEncoder::new().encode_block(tree, input, false, &mut headers, &mut body)?;
    assert_eq!(headers, expected.headers);
    assert_eq!(body, expected.body);
    assert_eq!(
        ByteDecoder::new().decode_block_slice(tree, expected, input.len())?,
        input
    );
    Ok(())
}

/// Exact container bytes for the examples in EXAMPLES.md.
#[test]
fn golden_containers() -> Result<()> {
    let opts = ByteOptions::ph().with_block_size(32_768);
    let raw = EncodedBytes::encode(b"abac", opts)?;
    assert_eq!(raw.tree().to_bytes(), [1, 0, b'a', 1, 0, b'b', 0, b'c']);
    assert_ph_block(raw.tree(), b"abac", block(&[0, 2, 0, 0], &[0x0a, 2, 0, 0]))?;
    assert_eq!(raw.bodies(), b"abac");
    assert!(raw.block_offsets().eq([(0, 0), (0, 0x8000_0004)]));

    let repeated = b"abac".repeat(8);
    let cases: &[(&[u8], &[u8])] = &[
        (
            b"abac",
            &[
                b'P', b'V', b'C', b'O', 1, 0, 0, 128, // version 1, 32 KiB blocks
                4, 0, 0, 0, 0, 0, 0, 0, // input length
                0, 0, 0, 0, 8, 0, 0, 0, // features, tree length, reserved
                1, 0, b'a', 1, 0, b'b', 0, b'c', // tree
                0, 0, 0, 0, 0, 0, 0, 0, // start
                0, 0, 0, 0, 4, 0, 0, 128, // end, raw flag
                b'a', b'b', b'a', b'c',
            ],
        ),
        (
            &repeated,
            &[
                b'P', b'V', b'C', b'O', 1, 0, 0, 128, // version 1, 32 KiB blocks
                32, 0, 0, 0, 0, 0, 0, 0, // input length
                0, 0, 0, 0, 8, 0, 0, 0, // features, tree length, reserved
                1, 0, b'a', 1, 0, b'b', 0, b'c', // tree
                0, 0, 0, 0, 0, 0, 0, 0, // start
                4, 0, 0, 0, 8, 0, 0, 0, // end
                0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0, 0, // two bitmaps and padding
                0, 16, 0, 0, // node headers
            ],
        ),
        (
            b"",
            &[
                b'P', b'V', b'C', b'O', 1, 0, 0, 128, // version 1, 32 KiB blocks
                0, 0, 0, 0, 0, 0, 0, 0, // input length
                0, 0, 0, 0, 2, 0, 0, 0, // features, tree length, reserved
                0, 0, // single leaf, no directory
            ],
        ),
    ];
    for &(input, wire) in cases {
        assert_eq!(crate::compress_bytes(input, opts)?, wire);
        let encoded = EncodedBytes::from_bytes(wire)?;
        assert_eq!(encoded.serialized_len(), wire.len());
        assert_eq!(encoded.to_bytes()?, wire);
        assert_eq!(crate::decompress_bytes(wire)?, input);
        for (i, &b) in input.iter().enumerate() {
            assert_eq!(encoded.get(i)?, b);
        }
    }
    assert_eq!(crate::compress_bytes(b"", ByteOptions::ph())?.len(), 26);
    Ok(())
}

#[test]
fn golden_balanced_and_flat_blocks() -> Result<()> {
    let balanced = EncodedBytes::encode(b"abcd", ByteOptions::ph().with_allow_flat(false))?;
    assert_eq!(
        balanced.tree().to_bytes(),
        [1, 1, 0, b'a', 0, b'b', 1, 0, b'c', 0, b'd']
    );
    assert_ph_block(
        balanced.tree(),
        b"abcd",
        block(&[0, 2, 0, 0, 0], &[0x0c, 2, 2, 0]),
    )?;

    let flat = EncodedBytes::encode(b"abcd", ByteOptions::ph())?;
    assert_eq!(flat.tree().to_bytes(), [2, b'a', b'b', b'c', b'd']);
    assert_ph_block(flat.tree(), b"abcd", block(&[], &[0xe4, 0, 0, 0]))?;
    for encoded in [balanced, flat] {
        assert_eq!(encoded.bodies(), b"abcd");
        assert_eq!(encoded.decode()?, b"abcd");
        for (i, &b) in b"abcd".iter().enumerate() {
            assert_eq!(encoded.get(i)?, b);
        }
    }
    Ok(())
}

#[test]
fn golden_raw_and_header_only_blocks() -> Result<()> {
    let opts = ByteOptions::ph().with_block_size(4);
    let input = b"abacbcbcaaaa";
    let encoded = EncodedBytes::encode(input, opts)?;
    assert_eq!(encoded.tree().to_bytes(), [1, 0, b'a', 1, 0, b'b', 0, b'c']);
    assert_ph_block(encoded.tree(), b"bcbc", block(&[2, 0], &[0x0a, 0, 0, 0]))?;
    assert_ph_block(encoded.tree(), b"aaaa", block(&[1], &[]))?;

    // Only the final block beats four raw bytes. Its one header byte follows both raw bodies.
    assert!(
        encoded
            .block_offsets()
            .eq([(0, 0), (0, 0x8000_0004), (0, 0x8000_0008), (1, 8)])
    );
    assert_eq!(encoded.bodies(), b"abacbcbc");
    assert_eq!(encoded.headers(), &[1]);
    let wire = crate::compress_bytes(input, opts)?;
    assert_eq!(wire.len(), 73);
    assert_eq!(encoded.serialized_len(), wire.len());
    assert_eq!(wire, encoded.to_bytes()?);
    assert_eq!(crate::decompress_bytes(&wire)?, input);
    for (i, &b) in input.iter().enumerate() {
        assert_eq!(encoded.get(i)?, b);
    }
    Ok(())
}

#[test]
fn raw_selection_compares_padded_bodies_plus_exact_headers() -> Result<()> {
    // A five-byte block needs eight bytes when stored raw. The compressed form
    // costs four body bytes plus one unpadded header byte.
    let encoded = EncodedBytes::encode(b"ababa", ByteOptions::ph())?;
    assert_eq!(encoded.compressed_bytes(), 5);
    assert!(encoded.block_offsets().eq([(0, 0), (1, 4)]));
    assert_eq!(encoded.decode()?, b"ababa");
    Ok(())
}

#[test]
fn golden_sparse_masked_and_rans_blocks_miri() -> Result<()> {
    let mut sparse = vec![b'a'; 128];
    sparse[64] = b'b';
    let every_20th = |n: usize| -> Vec<u8> {
        (0..n)
            .map(|i| if i % 20 == 7 { b'b' } else { b'a' })
            .collect()
    };
    for (input, ph_bytes) in [
        (sparse, 17),
        (every_20th(2048), 257),
        (every_20th(8192), 1025),
    ] {
        let encoded = EncodedBytes::encode(&input, ByteOptions::pha())?;
        assert_eq!(encoded.tree().to_bytes(), [1, 0, b'a', 0, b'b']);
        let ph = EncodedBytes::encode(&input, ByteOptions::ph())?;
        assert_eq!(ph.compressed_bytes(), ph_bytes);
        let data = encoded.as_view().block(0);
        if input.len() == 128 {
            assert_eq!(data.headers, [3, 1, 0]);
            assert_eq!(data.body, [64, 0, 0, 0]);
            assert_eq!(encoded.headers(), data.headers);
            assert_eq!(encoded.bodies(), data.body);
        } else if input.len() == 2048 {
            // 103 of the 256 bitmap bytes hold a one, so 32 mask bytes and those 103.
            assert_eq!(data.headers, [0x05, 103, 0]);
            assert_eq!(data.body.len(), 136);
            assert_eq!(&data.body[..4], &[0x29, 0xa5, 0x94, 0x52]);
            assert_eq!(&data.body[32..36], &[0x80, 0x08, 0x80, 0x08]);
        } else {
            // 396 = 0x018c
            assert_eq!(data.headers, [0x83, 0x8c, 0x01]);
            assert_eq!(data.body.len(), 396);
            assert_eq!(encoded.compressed_bytes(), 399);
            assert_eq!(
                &data.body[..8],
                &[0x6e, 0x8f, 0x29, 0x0d, 0xfe, 0x01, 0x51, 0x0d]
            );
            assert_eq!(&data.body[124..128], &[0xfe, 0x01, 0x51, 0x0d]);
            assert_eq!(&data.body[128..132], &[0x75, 0xe7, 0x75, 0xe7]);
            assert_eq!(&data.body[392..], &[0x5a, 0x5a, 0x78, 0x17]);
        }
        assert_eq!(encoded.decode()?, input);
        for i in super::sizes(0..input.len(), &[0, 64, 127]) {
            assert_eq!(encoded.get(i)?, input[i]);
        }
    }
    Ok(())
}

#[test]
fn test_byte_codec_all_256_symbols_and_predicates() -> Result<()> {
    // Exercise every single byte value `0..=255` across multiple blocks (including rank 255)
    // and up to MAX_BYTE_BLOCK_SIZE (32,768).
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
        ByteOptions::ph().with_block_size(4_096),
        ByteOptions::pha().with_block_size(4_096),
        ByteOptions::pha()
            .with_allow_flat(false)
            .with_block_size(16_384),
        ByteOptions::op_ph().with_block_size(crate::MAX_BYTE_BLOCK_SIZE),
        ByteOptions::op_pha()
            .with_allow_flat(false)
            .with_block_size(crate::MAX_BYTE_BLOCK_SIZE),
    ] {
        let encoded = EncodedBytes::encode(&input, opts)?;
        assert_eq!(encoded.tree().rank_to_sym().len(), crate::MAX_SYMBOLS);
        assert_eq!(encoded.len(), input.len());

        // Round-trip through binary container.
        let wire = encoded.to_bytes()?;
        let reloaded = EncodedBytes::from_bytes(&wire)?;
        assert_eq!(reloaded, encoded);
        assert_eq!(reloaded.decode()?, input);

        // Point access across block boundaries (including 32,768-byte blocks!).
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
            let eq_mask = reloaded.evaluate_predicate(BytePredicate::Eq(target))?;
            let ne_mask = reloaded.evaluate_predicate(BytePredicate::NotEq(target))?;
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
                    BytePredicate::Lt(target),
                    BytePredicate::Lte(target),
                    BytePredicate::Gt(target),
                    BytePredicate::Gte(target),
                ] {
                    let mask = reloaded.evaluate_predicate(pred)?;
                    for (i, &b) in input.iter().enumerate() {
                        let bit = (mask[i >> 3] >> (i & 7)) & 1 != 0;
                        let expected = match pred {
                            BytePredicate::Lt(v) => b < v,
                            BytePredicate::Lte(v) => b <= v,
                            BytePredicate::Gt(v) => b > v,
                            BytePredicate::Gte(v) => b >= v,
                            BytePredicate::Eq(_) | BytePredicate::NotEq(_) => unreachable!(),
                        };
                        assert_eq!(bit, expected, "pred {pred:?} mismatch at {i}");
                    }
                }
            }
        } else {
            assert!(reloaded.evaluate_predicate(BytePredicate::Lt(128)).is_err());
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
#[expect(clippy::similar_names)]
fn test_reusable_encoder_decoder_and_estimator() -> Result<()> {
    // 1. Empty, 1-byte, and constant streams.
    for sample in [vec![], vec![0xAB], vec![0x42; 10_000]] {
        let compressed = crate::compress_bytes(&sample, ByteOptions::ph())?;
        assert_eq!(crate::decompress_bytes(&compressed)?, sample);
    }

    // 2. Reusable ByteEncoder / ByteDecoder across multiple blocks of prose text.
    let prose =
        b"The quick brown fox jumps over the lazy dog. PIVCO-Huffman wavelet trees!\n".repeat(500);
    let counts = crate::histogram(&prose);
    let tree = PivcoTree::from_histogram(&counts, PivcoTreeMode::Huffman, true);
    let mut encoder = ByteEncoder::new();
    let mut decoder = ByteDecoder::for_tree(&tree, 4_096);
    let mut headers = Vec::new();
    let mut body = Vec::new();
    let mut out = vec![0u8; 4_096];
    for chunk in prose.chunks(4_096) {
        for pha in [false, true] {
            let (h, b) = (headers.len(), body.len());
            encoder.encode_block(&tree, chunk, pha, &mut headers, &mut body)?;
            let data = block(&headers[h..], &body[b..]);
            assert_eq!(data.body.len() % 4, 0);
            decoder.decode_block(&tree, data, chunk.len(), &mut out[..chunk.len()])?;
            assert_eq!(&out[..chunk.len()], chunk);
            for pos in [0, chunk.len() - 1] {
                assert_eq!(
                    crate::decode_symbol_at(&tree, data, chunk.len(), pos)?,
                    chunk[pos]
                );
            }
        }
    }

    let small_tree = PivcoTree::single_symbol(b'x');
    let before = (headers.len(), body.len());
    assert!(
        encoder
            .encode_block(&small_tree, b"xy", true, &mut headers, &mut body)
            .is_err()
    );
    assert_eq!((headers.len(), body.len()), before);
    assert!(crate::decompress_bytes(b"BAD!").is_err());
    let (est_ph_bits, is_op) =
        crate::estimate_byte_compressed_bits(&counts, prose.len(), 4_096, ByteOptions::op_ph())?;
    let (est_pha_bits, is_op_pha) =
        crate::estimate_byte_compressed_bits(&counts, prose.len(), 4_096, ByteOptions::op_pha())?;
    assert!(is_op && is_op_pha);
    assert!(est_pha_bits <= est_ph_bits);
    assert!(est_ph_bits > 0 && est_ph_bits < prose.len() * 8);
    Ok(())
}

#[test]
fn test_noncanonical_raw_constant_bitmaps_and_strict_rejections() -> Result<()> {
    let tree = PivcoTree::from_bytes(&[1, 0, b'a', 1, 0, b'b', 0, b'c'])?;
    let mut decoder = ByteDecoder::for_tree(&tree, 4);

    // A constant root may still use a raw bitmap, provided its popcount matches n_right.
    let zero = block(&[0, 0, 0], &[0; 4]);
    let one = block(&[0, 4, 0, 0], &[0x0f, 0x0a, 0, 0]);
    for (data, expected) in [(zero, b"aaaa"), (one, b"bcbc")] {
        assert_eq!(decoder.decode_block_slice(&tree, data, 4)?, expected);
        for (pos, &b) in expected.iter().enumerate() {
            assert_eq!(crate::decode_symbol_at(&tree, data, 4, pos)?, b);
        }
    }
    let bad_zero = block(zero.headers, &[2, 0, 0, 0]);
    let bad_one = block(one.headers, &[7, 0x0a, 0, 0]);
    assert!(decoder.decode_block_slice(&tree, bad_zero, 4).is_err());
    assert!(crate::decode_symbol_at(&tree, bad_zero, 4, 1).is_err());
    assert!(decoder.decode_block_slice(&tree, bad_one, 4).is_err());

    let abac = block(&[0, 2, 0, 0], &[0x0a, 2, 0, 0]);
    for bad in [
        block(&abac.headers[..3], abac.body),
        block(&[0, 2, 0, 0, 0], abac.body),
        block(abac.headers, &[0x0a, 2, 1, 0]),
        block(abac.headers, &[0x0a, 2, 0, 1]),
        block(abac.headers, &[0x0a, 2, 0, 0, 0, 0, 0, 0]),
        block(abac.headers, &[0x0e, 2, 0, 0]),
    ] {
        assert!(decoder.decode_block_slice(&tree, bad, 4).is_err());
    }

    let balanced = PivcoTree::from_bytes(&[1, 1, 0, b'a', 0, b'b', 1, 0, b'c', 0, b'd'])?;
    // Exercise both merge directions with a root popcount inconsistent with n_right.
    for bad in [
        block(&[0, 2, 0, 0, 0], &[0x0e, 2, 2, 0]),
        block(&[0, 3, 0, 0, 0], &[1, 2, 2, 0]),
    ] {
        assert!(decoder.decode_block_slice(&balanced, bad, 4).is_err());
    }

    // Reserved markers and malformed sparse or rANS headers.
    for marker in [3, 4, 5, 0x7f, 0x83, 0x96] {
        let headers = [marker, 2, 0, 0];
        let bad = block(&headers, abac.body);
        assert!(
            decoder.decode_block_slice(&tree, bad, 4).is_err(),
            "marker {marker:#04x}"
        );
        assert!(
            crate::decode_symbol_at(&tree, bad, 4, 0).is_err(),
            "marker {marker:#04x}"
        );
    }
    Ok(())
}

#[test]
fn flat_and_leaf_blocks_reject_headers_and_bad_padding() -> Result<()> {
    let mut decoder = ByteDecoder::new();
    let flat = PivcoTree::from_bytes(&[2, b'a', b'b', b'c', b'd'])?;
    let leaf = PivcoTree::single_symbol(b'z');
    assert_eq!(
        decoder.decode_block_slice(&leaf, block(&[], &[]), 4)?,
        b"zzzz"
    );
    assert!(
        decoder
            .decode_block(&leaf, block(&[1], &[]), 0, &mut [])
            .is_err()
    );
    for (tree, bad) in [
        (&flat, block(&[], &[0xe4])),
        (&flat, block(&[0], &[0xe4, 0, 0, 0])),
        (&flat, block(&[], &[0xe4, 1, 0, 0])),
        (&flat, block(&[], &[0xe4, 0, 0x80, 0])),
        (&flat, block(&[], &[0xe4, 0, 0, 0, 0])),
        (&leaf, block(&[0], &[])),
        (&leaf, block(&[], &[1])),
        (&leaf, block(&[], &[0; 4])),
    ] {
        assert!(decoder.decode_block_slice(tree, bad, 4).is_err());
        assert!(crate::decode_symbol_at(tree, bad, 4, 0).is_err());
    }
    Ok(())
}

/// Fuzz all prefix truncations and 2,000+ random byte mutations across `decompress_bytes`,
/// `decode_block_slice`, `get` (`decode_symbol_at`), and `evaluate_predicate` across `OP-PH`,
/// `PHA`, and `OP-PHA` containers and blocks with zero panics.
#[test]
fn test_fuzz_2000_mutations_and_prefix_truncations_zero_panics() -> Result<()> {
    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0x504C_414E_2026);
        // Skewed 4,200-byte input over multiple symbols so `pha()` and `op_pha()` emit a mix of
        // `SparseOnes`, `SparseZeros`, `Rans`, `Raw`, and constant node bitmaps inside `2,048`B blocks.
        let input: Vec<u8> = (0..4_200usize)
            .map(|i| {
                if i == 777 {
                    b'z'
                } else if i % 23 == 5 {
                    b'b' + (i % 4) as u8
                } else if i % 211 == 13 {
                    rng.random::<u8>()
                } else {
                    b'a'
                }
            })
            .collect();

        let block_len = 2_048usize;
        for opts in [
            ByteOptions::op_ph()
                .with_allow_flat(false)
                .with_block_size(block_len),
            ByteOptions::pha()
                .with_allow_flat(false)
                .with_block_size(block_len),
            ByteOptions::op_pha()
                .with_allow_flat(false)
                .with_block_size(block_len),
        ] {
            let container = crate::compress_bytes(&input, opts)?;
            let enc = EncodedBytes::from_bytes(&container)?;
            assert_eq!(enc.decode()?, input);

            let block_tree = enc.block_tree(0);
            let data = enc.as_view().block(0);
            let mut decoder = ByteDecoder::for_tree(block_tree, block_len);

            for cut in 0..container.len() {
                assert!(
                    crate::decompress_bytes(&container[..cut]).is_err(),
                    "truncated container at {cut}/{} unexpectedly succeeded",
                    container.len()
                );
            }
            // Truncate each stream independently, including cuts within the body padding.
            let headers = (0..data.headers.len()).map(|cut| block(&data.headers[..cut], data.body));
            let bodies = (0..data.body.len()).map(|cut| block(data.headers, &data.body[..cut]));
            for truncated in headers.chain(bodies) {
                let _ = decoder.decode_block_slice(block_tree, truncated, block_len);
                let _ = crate::decode_symbol_at(block_tree, truncated, block_len, 0);
            }

            let mut bytes = [data.body, data.headers].concat();
            // Alternate header and body mutations so short headers get equal coverage.
            for iter in 0..2_000usize {
                let mut bad_container = container.clone();
                let num_flips = rng.random_range(1..=3usize);
                for _ in 0..num_flips {
                    let idx = rng.random_range(0..bad_container.len());
                    bad_container[idx] = rng.random();
                }
                let _ = crate::decompress_bytes(&bad_container);
                if let Ok(bad_enc) = EncodedBytes::from_bytes(&bad_container) {
                    let _ = bad_enc.decode();
                    if !bad_enc.is_empty() {
                        let pos = iter % bad_enc.len();
                        let _ = bad_enc.get(pos);
                        let _ = bad_enc.evaluate_predicate(BytePredicate::Eq(b'a'));
                        if bad_enc.trees().iter().all(PivcoTree::is_order_preserving) {
                            let _ = bad_enc.evaluate_predicate(BytePredicate::Lt(b'm'));
                            let _ = bad_enc.evaluate_predicate(BytePredicate::Gte(b'c'));
                        }
                    }
                }

                let span = if iter % 2 == 0 {
                    data.body.len()..bytes.len()
                } else {
                    0..data.body.len()
                };
                if span.is_empty() {
                    continue;
                }
                let at = rng.random_range(span);
                let bit = 1u8 << rng.random_range(0..8u32);
                bytes[at] ^= bit;
                let (body, headers) = bytes.split_at(data.body.len());
                let bad = block(headers, body);
                let _ = decoder.decode_block_slice(block_tree, bad, block_len);
                let _ = crate::decode_symbol_at(block_tree, bad, block_len, iter % block_len);
                bytes[at] ^= bit;
            }

            // Decoder remains completely usable after rejecting corrupt inputs.
            assert_eq!(
                decoder.decode_block_slice(block_tree, data, block_len)?,
                &input[..block_len]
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
    let block_size = 1024;
    let input = segmented_input(block_size);
    for opts in [
        ByteOptions::ph(),
        ByteOptions::pha(),
        ByteOptions::op_ph(),
        ByteOptions::op_pha(),
    ] {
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
        let mut decoder = ByteDecoder::new();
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
            out.fill(0xA5);
            enc.decode_range_into(start, end, &mut decoder, &mut out)?;
            assert_eq!(out[..end - start], input[start..end]);
        }
        for i in (0..input.len()).step_by(97) {
            assert_eq!(enc.get(i)?, input[i], "index {i}");
        }

        let ordered = enc.trees().iter().all(PivcoTree::is_order_preserving);
        let mut preds = vec![BytePredicate::Eq(0), BytePredicate::NotEq(b'e')];
        if ordered {
            preds.extend([BytePredicate::Lt(b'5'), BytePredicate::Gte(b'a')]);
        }
        let mut ws = crate::DecodeWorkspace::for_tree(enc.tree(), 0);
        let mut reused = vec![0u8; input.len().div_ceil(8) + 3];
        for pred in preds {
            let bits = enc.evaluate_predicate(pred)?;
            reused.fill(0xA5);
            enc.evaluate_predicate_into(pred, &mut ws, &mut reused)?;
            assert_eq!(reused[..bits.len()], bits, "{pred:?} into a reused buffer");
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
    let opts = ByteOptions::ph()
        .with_block_size(block_size)
        .with_segment_blocks(4);
    let enc = EncodedBytes::encode(&input, opts)?;
    let wire = enc.to_bytes()?;
    let num_trees = enc.trees().len();
    let num_blocks = enc.num_blocks();

    // Walk past the trees to locate the block tree indices (which precede any `offsets_pad`).
    let header = crate::ContainerHeader::parse(&wire)?;
    let mut pos = crate::ContainerHeader::BYTES + usize::from(header.tree_len);
    let extra_trees = usize::from(u16::from_le_bytes([wire[pos], wire[pos + 1]]));
    pos += 2;
    for _ in 0..extra_trees {
        let extra_len = usize::from(u16::from_le_bytes([wire[pos], wire[pos + 1]]));
        pos += 2 + extra_len;
    }
    let idx_end = pos + 2 * num_blocks;
    let offsets_start = wire.len() - enc.compressed_bytes() - 8 * (num_blocks + 1);
    assert_eq!((idx_end + 3) & !3, offsets_start);

    let last_index = idx_end - 2;
    let mut bad = wire.clone();
    bad[last_index..idx_end].copy_from_slice(&(num_trees as u16).to_le_bytes());
    let err = crate::decompress_bytes(&bad).unwrap_err();
    assert!(
        err.to_string().contains("names tree"),
        "expected invalid tree index error, got: {err}"
    );
    let err = EncodedBytes::from_bytes(&bad).unwrap_err();
    assert!(
        err.to_string().contains("names tree"),
        "expected invalid tree index error, got: {err}"
    );

    // Without the feature bit, the tree section reads as offsets and fails validation.
    let mut bad = wire.clone();
    bad[16..20].copy_from_slice(&0u32.to_le_bytes());
    assert!(crate::decompress_bytes(&bad).is_err());

    for cut in [crate::ContainerHeader::BYTES + 1, offsets_start - 1] {
        assert!(crate::decompress_bytes(&wire[..cut]).is_err(), "cut {cut}");
    }
    Ok(())
}

#[test]
fn byte_container_rejects_unknown_versions_and_reserved_features() -> Result<()> {
    let mut container = crate::compress_bytes(b"coconut papaya", ByteOptions::ph())?;
    assert_eq!(crate::decompress_bytes(&container)?, b"coconut papaya");
    for version in 0..=u8::MAX {
        if version != crate::FormatVersion::V1.to_byte() {
            container[4] = version;
            assert!(
                crate::decompress_bytes(&container).is_err(),
                "version {version}"
            );
        }
    }
    container[4] = crate::FormatVersion::V1.to_byte();

    // Only bit 0 (segment trees) is assigned.
    for bit in 1..32 {
        let flags = 1u32 << bit;
        container[16..20].copy_from_slice(&flags.to_le_bytes());
        assert!(
            crate::decompress_bytes(&container).is_err(),
            "container features {flags:#x}"
        );
    }
    Ok(())
}

#[test]
fn test_byte_container_alignment_and_nonzero_offsets_pad_rejection() -> Result<()> {
    // `b"abcd"` has a 5-byte flat(2) tree (`24 + 5 = 29`), requiring 3 zero pad bytes before
    // `block_offsets` at offset 32.
    let wire = crate::compress_bytes(b"abcd", ByteOptions::ph())?;
    assert_eq!(wire.len() % 4, 0);
    let pad_start = crate::ContainerHeader::BYTES + 5;
    assert_eq!(pad_start, 29);
    assert_eq!(&wire[pad_start..32], &[0, 0, 0]);
    for i in pad_start..32 {
        let mut bad = wire.clone();
        bad[i] = 1;
        assert!(
            crate::decompress_bytes(&bad).is_err(),
            "non-zero offsets_pad byte at {i}"
        );
    }
    Ok(())
}

#[test]
fn test_decompress_rejects_lengths_the_container_cannot_hold() -> Result<()> {
    // Header claiming 2^62 bytes with a single-leaf tree and no block offsets: must fail before
    // allocating anything that size.
    let header = crate::ContainerHeader {
        version: crate::FormatVersion::V1,
        features: crate::FormatFeatures::NONE,
        block_size: 32_768,
        len: 1 << 62,
        tree_len: 2,
    };
    let mut bytes = header.to_bytes()?.to_vec();
    // 24-byte header + 2-byte single-leaf tree + 2 zero pad bytes to 4-byte-align `block_offsets`.
    bytes.extend_from_slice(&[0x00, 0x07, 0x00, 0x00]);
    for err in [
        crate::decompressed_len(&bytes).unwrap_err(),
        crate::decompress_bytes(&bytes).unwrap_err(),
        EncodedBytes::from_bytes(&bytes).unwrap_err(),
    ] {
        assert!(
            err.to_string().contains("block_offsets"),
            "expected block_offsets error, got: {err}"
        );
    }

    // With one-byte blocks, both the sentinel count and the byte size of the
    // paired directory can overflow independently.
    let mut wrap = bytes.clone();
    wrap[6..8].copy_from_slice(&1u16.to_le_bytes());
    for len in [usize::MAX, usize::MAX / 8] {
        wrap[8..16].copy_from_slice(&(len as u64).to_le_bytes());
        for err in [
            crate::decompressed_len(&wrap).unwrap_err(),
            crate::decompress_bytes(&wrap).unwrap_err(),
            EncodedBytes::from_bytes(&wrap).unwrap_err(),
        ] {
            assert!(
                err.to_string().contains("directory length overflow"),
                "{err}"
            );
        }
    }

    // A claim backed by valid monotonic 4-byte-aligned block offsets and a single-leaf tree decodes.
    // `24 + 2 = 26`, so 2 zero pad bytes align `block_offsets` to offset 28.
    let mut ok = bytes;
    ok[8..16].copy_from_slice(&(2 * 32_768u64 + 5).to_le_bytes());
    ok.extend_from_slice(&[0u8; 4 * 8]);
    assert_eq!(crate::decompressed_len(&ok)?, 2 * 32_768 + 5);
    assert_eq!(crate::decompress_bytes(&ok)?, vec![7u8; 2 * 32_768 + 5]);
    Ok(())
}

#[test]
fn test_decompress_validates_unused_segment_trees_and_huge_estimator_counts() -> Result<()> {
    // 1. Unreferenced extra tree containing a reserved opcode (`0xFF`) must be rejected by
    //    `decompress_bytes` and `decompress_bytes_into`, matching `EncodedBytes::from_bytes`,
    //    both when `len > 0` (block 0 uses tree 0) and when `len == 0`.
    let header_nonempty = crate::ContainerHeader {
        version: crate::FormatVersion::V1,
        features: crate::FormatFeatures::SEGMENT_TREES,
        block_size: 32_768,
        len: 4,
        tree_len: 2,
    };
    let mut bad_seg = header_nonempty.to_bytes()?.to_vec();
    bad_seg.extend_from_slice(&[0x00, b'a']); // first tree: leaf 'a'
    bad_seg.extend_from_slice(&1u16.to_le_bytes()); // 1 extra tree
    bad_seg.extend_from_slice(&1u16.to_le_bytes()); // extra tree len = 1
    bad_seg.push(0xFF); // reserved opcode in unreferenced extra tree!
    bad_seg.extend_from_slice(&0u16.to_le_bytes()); // block 0 -> tree 0 (offset 33)
    bad_seg.extend_from_slice(&[0u8; 3]); // 3 zero pad bytes to 4-byte-align `block_offsets` (36)
    bad_seg.extend_from_slice(&[0u8; 16]); // Two (0, 0) entries for a single-leaf block.
    let mut out = [0u8; 4];
    for err in [
        EncodedBytes::from_bytes(&bad_seg).unwrap_err(),
        crate::decompress_bytes(&bad_seg).unwrap_err(),
        crate::decompress_bytes_into(&bad_seg, &mut out).unwrap_err(),
    ] {
        assert!(
            err.to_string().contains("opcode"),
            "expected invalid tree opcode error, got: {err}"
        );
    }

    let header_empty = crate::ContainerHeader {
        version: crate::FormatVersion::V1,
        features: crate::FormatFeatures::SEGMENT_TREES,
        block_size: 32_768,
        len: 0,
        tree_len: 2,
    };
    let mut bad_empty_seg = header_empty.to_bytes()?.to_vec();
    bad_empty_seg.extend_from_slice(&[0x00, 0x00]);
    bad_empty_seg.extend_from_slice(&1u16.to_le_bytes());
    bad_empty_seg.extend_from_slice(&1u16.to_le_bytes());
    bad_empty_seg.push(0x09); // reserved opcode
    assert!(EncodedBytes::from_bytes(&bad_empty_seg).is_err());
    assert!(crate::decompress_bytes(&bad_empty_seg).is_err());

    // Even with a syntactically valid extra tree (or no extra bytes), `len == 0` with
    // `SEGMENT_TREES` must be rejected so empty containers always end at `24 + tree_len`.
    let mut empty_seg_valid_tree = header_empty.to_bytes()?.to_vec();
    empty_seg_valid_tree.extend_from_slice(&[0x00, 0x00]);
    empty_seg_valid_tree.extend_from_slice(&1u16.to_le_bytes());
    empty_seg_valid_tree.extend_from_slice(&2u16.to_le_bytes());
    empty_seg_valid_tree.extend_from_slice(&[0x00, b'a']);
    assert!(EncodedBytes::from_bytes(&empty_seg_valid_tree).is_err());
    assert!(crate::decompress_bytes(&empty_seg_valid_tree).is_err());

    let mut empty_seg_bare = header_empty.to_bytes()?.to_vec();
    empty_seg_bare.extend_from_slice(&[0x00, 0x00]);
    assert!(EncodedBytes::from_bytes(&empty_seg_bare).is_err());
    assert!(crate::decompress_bytes(&empty_seg_bare).is_err());

    // 2. `estimate_byte_compressed_bits` handles `u64::MAX` histogram counts without overflowing
    //    or wrapping `u128 -> usize`, whether `total_len <= block_len` or `total_len > block_len`.
    let mut huge = [0u64; crate::MAX_SYMBOLS];
    huge[0] = u64::MAX;
    huge[1] = 1u64 << 63;
    huge[2] = 1u64 << 63;
    let (bits, is_op) =
        crate::estimate_byte_compressed_bits(&huge, 4096, 4096, ByteOptions::op_ph())?;
    assert!(is_op);
    // ~50% root split (4,096 bits) + ~50% right-child split (2,048 bits) + headers (~48 bits).
    assert!(
        (6_000..=6_300).contains(&bits),
        "unexpected bit estimate {bits}"
    );

    let mut near_max = [0u64; crate::MAX_SYMBOLS];
    near_max[0] = u64::MAX - 10;
    near_max[1] = 3;
    near_max[2] = 2;
    let (bits_skew, _) =
        crate::estimate_byte_compressed_bits(&near_max, 4096, 4096, ByteOptions::op_ph())?;
    assert!((4_096..=4_200).contains(&bits_skew));

    let flat_huge = [u64::MAX; crate::MAX_SYMBOLS];
    let (bits_flat, _) =
        crate::estimate_byte_compressed_bits(&flat_huge, 4096, 4096, ByteOptions::ph())?;
    assert_eq!(bits_flat, 4096 * 8);

    // 3. Small-block segment planning (`seg_len <= 93` and `94 <= seg_len < 4096`) round-trips.
    let small = segmented_input(32);
    for bs in [16usize, 64] {
        let opts = ByteOptions::ph().with_block_size(bs).with_segment_blocks(2);
        let wire = crate::compress_bytes(&small, opts)?;
        assert_eq!(crate::decompress_bytes(&wire)?, small);
    }
    Ok(())
}

#[test]
fn test_unaligned_blocks_packed_bits_and_into_bounds_miri() -> Result<()> {
    // Non-byte/non-word-aligned `block_size` (`7` and `13`) with segments mixing constant (`'a'`)
    // and multi-symbol blocks so `PackedBits::push_const` and `push_bytes01` cross block boundaries
    // at every `acc_bits != 0` residue (`0..64`).
    let mut data = vec![b'a'; 21];
    data.extend((0..165usize).map(|i| b"bcdef"[i * 7 % 5]));
    data.extend(core::iter::repeat_n(b'z', 19));

    for bs in [7usize, 13] {
        for opts in [
            ByteOptions::ph().with_block_size(bs).with_segment_blocks(3),
            ByteOptions::op_ph()
                .with_block_size(bs)
                .with_segment_blocks(3),
        ] {
            let enc = EncodedBytes::encode(&data, opts)?;
            let mut ws = crate::DecodeWorkspace::for_tree(enc.tree(), bs);
            let out_bytes = data.len().div_ceil(8);
            for pred in [
                BytePredicate::Eq(b'a'),
                BytePredicate::NotEq(b'a'),
                BytePredicate::Eq(b'c'),
                BytePredicate::NotEq(b'x'), // absent symbol -> all Const(true)
            ] {
                let expected = enc.evaluate_predicate(pred)?;
                let mut buf = vec![0xAAu8; out_bytes + 5];
                enc.evaluate_predicate_into(pred, &mut ws, &mut buf)?;
                assert_eq!(&buf[..out_bytes], &expected[..]);
                assert_eq!(&buf[out_bytes..], &[0xAAu8; 5]);
                // Trailing bits above `data.len()` must be cleared to 0.
                let rem = data.len() & 7;
                if rem != 0 {
                    assert_eq!(buf[out_bytes - 1] >> rem, 0);
                }
            }
            if opts.tree_mode == PivcoTreeMode::OrderPreserving {
                let expected_lt = enc.evaluate_predicate(BytePredicate::Lt(b'd'))?;
                let mut buf = vec![0xFFu8; out_bytes];
                enc.evaluate_predicate_into(BytePredicate::Lt(b'd'), &mut ws, &mut buf)?;
                assert_eq!(buf, expected_lt);
            } else {
                let mut buf = vec![0u8; out_bytes];
                assert!(
                    enc.evaluate_predicate_into(BytePredicate::Lt(b'd'), &mut ws, &mut buf)
                        .is_err()
                );
            }

            // Short predicate output buffer is rejected without panicking.
            let mut short = vec![0u8; out_bytes - 1];
            assert!(
                enc.evaluate_predicate_into(BytePredicate::Eq(b'a'), &mut ws, &mut short)
                    .is_err()
            );

            // `decode_range_into`: unaligned spans, empty spans, short output, and OOB ranges.
            let mut dec = ByteDecoder::new();
            let mut range_buf = vec![0xEEu8; 50];
            enc.decode_range_into(5, 48, &mut dec, &mut range_buf)?;
            assert_eq!(&range_buf[..43], &data[5..48]);
            assert_eq!(&range_buf[43..], &[0xEEu8; 7]);
            enc.decode_range_into(0, 0, &mut dec, &mut [])?;
            enc.decode_range_into(data.len(), data.len(), &mut dec, &mut [])?;
            assert!(
                enc.decode_range_into(0, 10, &mut dec, &mut [0u8; 9])
                    .is_err()
            );
            assert!(
                enc.decode_range_into(10, 9, &mut dec, &mut range_buf)
                    .is_err()
            );
            assert!(
                enc.decode_range_into(0, data.len() + 1, &mut dec, &mut vec![0u8; data.len() + 1])
                    .is_err()
            );
        }
    }

    // Empty container `evaluate_predicate_into` and `decode_range_into`.
    let empty_ph = EncodedBytes::encode(&[], ByteOptions::ph())?;
    let mut ws = crate::DecodeWorkspace::for_tree(empty_ph.tree(), 1);
    empty_ph.evaluate_predicate_into(BytePredicate::Eq(0), &mut ws, &mut [])?;
    let mut dec = ByteDecoder::new();
    empty_ph.decode_range_into(0, 0, &mut dec, &mut [])?;
    Ok(())
}

#[test]
fn test_flat8_identity_vs_permuted_and_direct_decode_block() -> Result<()> {
    // 1. Identity `Flat(8)`: all 256 symbols with uniform counts -> `0x08` with `0..=255`.
    let uniform_counts = [100u64; 256];
    let id_tree = PivcoTree::from_histogram(&uniform_counts, PivcoTreeMode::Huffman, true);
    assert!(id_tree.is_identity_flat8);
    assert!(id_tree.has_all_256);

    // 2. Permuted `Flat(8)`: wire opcode `0x08` followed by reversed symbol table `255..=0`.
    let mut perm_tree_bytes = Vec::with_capacity(257);
    perm_tree_bytes.push(crate::TreeOpcode::Flat { depth: 8 }.to_byte());
    perm_tree_bytes.extend((0..=255u8).rev());
    let perm_tree = PivcoTree::from_bytes(&perm_tree_bytes)?;
    assert!(!perm_tree.is_identity_flat8);
    assert!(perm_tree.has_all_256);
    assert_eq!(perm_tree.rank_of(255), Some(0));
    assert_eq!(perm_tree.rank_of(0), Some(255));

    let mut enc = ByteEncoder::new();
    let mut dec = ByteDecoder::new();
    for len in [1usize, 17, 64, 257, 4_096, 16_384] {
        let pad = len.next_multiple_of(4) - len;
        let input: Vec<u8> = (0..len)
            .map(|i| (i.wrapping_mul(131).wrapping_add(7) & 0xFF) as u8)
            .collect();

        let permuted: Vec<u8> = input.iter().map(|&b| 255 - b).collect();
        for (tree, expected) in [(&id_tree, &input), (&perm_tree, &permuted)] {
            let mut headers = Vec::new();
            let mut body = Vec::new();
            enc.encode_block(tree, &input, false, &mut headers, &mut body)?;
            assert_eq!(headers.as_slice(), b"");
            assert_eq!(body.len(), len + pad);
            assert_eq!(&body[..len], expected);
            assert!(body[len..].iter().all(|&b| b == 0));
            let mut out = vec![0xaa; len];
            dec.decode_block(tree, block(&headers, &body), len, &mut out)?;
            assert_eq!(out, input);
            for i in len..body.len() {
                body[i] = 0x80;
                let bad = block(&[], &body);
                assert!(dec.decode_block(tree, bad, len, &mut out).is_err());
                assert!(dec.decode_block_slice(tree, bad, len).is_err());
                body[i] = 0;
            }
            body.extend_from_slice(&[0; 4]);
            assert!(
                dec.decode_block(tree, block(&[], &body), len, &mut out)
                    .is_err()
            );
        }
    }
    Ok(())
}

#[test]
fn exact_decode_checks_root_popcount() -> Result<()> {
    let mut enc = ByteEncoder::new();
    let mut dec = ByteDecoder::new();
    let tree_abac = PivcoTree::from_bytes(&[1, 0, b'a', 1, 0, b'b', 0, b'c'])?;
    let headers = &[0, 2, 0, 0];
    let mut exact4 = [0u8; 4];
    let bad = block(headers, &[0x0e, 2, 0, 0]);
    assert!(dec.decode_block(&tree_abac, bad, 4, &mut exact4).is_err());
    let good = block(headers, &[0x0a, 2, 0, 0]);
    dec.decode_block(&tree_abac, good, 4, &mut exact4)?;
    assert_eq!(&exact4, b"abac");

    let bal_tree = PivcoTree::from_bytes(&[
        0x01, 0x01, 0x00, b'a', 0x00, b'b', 0x01, 0x00, b'c', 0x00, b'd',
    ])?;
    for skew_right in [false, true] {
        let input: Vec<u8> = (0..137usize)
            .map(|i| {
                if skew_right == (i % 5 == 0) {
                    b"ab"[i % 2]
                } else {
                    b"cd"[i % 2]
                }
            })
            .collect();
        let mut headers = Vec::new();
        let mut body = Vec::new();
        enc.encode_block(&bal_tree, &input, false, &mut headers, &mut body)?;
        let mut out = vec![0xee; input.len()];
        dec.decode_block(&bal_tree, block(&headers, &body), input.len(), &mut out)?;
        assert_eq!(out, input);

        headers[1] ^= 1; // Low byte of the root's n_right.
        assert!(
            dec.decode_block(&bal_tree, block(&headers, &body), input.len(), &mut out)
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn test_packed_bits_push_packed_bits_alignment_and_inverted_tails() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0xB175_A119);
    for &prefix_len in &[0usize, 1, 7, 8, 9, 31, 63, 64, 65] {
        for &n in &[0usize, 1, 5, 7, 8, 9, 63, 64, 65, 127, 128, 131] {
            let prefix_bits: Vec<u8> = (0..prefix_len)
                .map(|_| u8::from(rng.random::<bool>()))
                .collect();
            let payload_bits: Vec<u8> = (0..n).map(|_| u8::from(rng.random::<bool>())).collect();
            let mut bm = vec![0u8; n.div_ceil(8)];
            for (i, &b) in payload_bits.iter().enumerate() {
                if b != 0 {
                    bm[i >> 3] |= 1u8 << (i & 7);
                }
            }
            // Deliberately dirty unused high bits in the final byte of `bm` to verify masking.
            if (n & 7) != 0 {
                let last = bm.len() - 1;
                bm[last] |= !((1u8 << (n & 7)) - 1);
            }

            for invert in [false, true] {
                let total_bits = prefix_len + n;
                let out_bytes = total_bits.div_ceil(8);
                let mut out = vec![0xA5u8; out_bytes];
                let uninit = unsafe {
                    &mut *(core::ptr::from_mut(out.as_mut_slice()) as *mut [MaybeUninit<u8>])
                };
                let mut bits = crate::bytes::PackedBits::new(uninit);
                bits.push_bytes01(crate::simd::level(), &prefix_bits, false);
                bits.push_packed_bits(&bm, n, invert);
                bits.finish()?;

                let mut expected = vec![0u8; out_bytes];
                for (i, &b) in prefix_bits.iter().enumerate() {
                    if b != 0 {
                        expected[i >> 3] |= 1u8 << (i & 7);
                    }
                }
                for (i, &b) in payload_bits.iter().enumerate() {
                    if (b != 0) ^ invert {
                        let pos = prefix_len + i;
                        expected[pos >> 3] |= 1u8 << (pos & 7);
                    }
                }
                assert_eq!(
                    out, expected,
                    "push_packed_bits mismatch for prefix_len={prefix_len} n={n} invert={invert}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_encode_with_tree_rejects_missing_symbols() -> Result<()> {
    // 1. SingleLeaf tree: rejects any byte != sym across single- and multi-block inputs.
    let single = PivcoTree::single_symbol(b'a');
    for opts in [
        ByteOptions::ph().with_block_size(32),
        ByteOptions::pha().with_block_size(32),
    ] {
        let mut bad_small = vec![b'a'; 8];
        bad_small[3] = b'b';
        assert!(EncodedBytes::encode_with_tree(&bad_small, single.clone(), opts).is_err());

        let mut bad_multi = vec![b'a'; 100];
        bad_multi[80] = b'z';
        assert!(EncodedBytes::encode_with_tree(&bad_multi, single.clone(), opts).is_err());

        let ok = vec![b'a'; 100];
        assert_eq!(
            EncodedBytes::encode_with_tree(&ok, single.clone(), opts)?.decode()?,
            ok
        );
    }

    // 2. 2-leaf Internal tree: must not take the trusted 2-leaf fast path when caller-supplied.
    let two_leaf = PivcoTree::from_bytes(&[0x01, 0x00, b'a', 0x00, b'b'])?;
    for opts in [
        ByteOptions::ph().with_block_size(64),
        ByteOptions::pha().with_block_size(64),
    ] {
        let mut bad = vec![b'a'; 128];
        bad[10] = b'b';
        bad[99] = b'c';
        assert!(EncodedBytes::encode_with_tree(&bad, two_leaf.clone(), opts).is_err());

        let ok: Vec<u8> = (0..128)
            .map(|i| if i % 3 == 0 { b'b' } else { b'a' })
            .collect();
        assert_eq!(
            EncodedBytes::encode_with_tree(&ok, two_leaf.clone(), opts)?.decode()?,
            ok
        );
    }

    // 3. Flat(2..=7) trees: reject any byte outside the 2^depth alphabet.
    for depth in 2u8..=7 {
        let card = 1usize << depth;
        let mut counts = [0u64; crate::MAX_SYMBOLS];
        for i in 0..card {
            counts[(i * 3 + 5) % 256] = 100;
        }
        let flat_tree = PivcoTree::from_histogram(&counts, PivcoTreeMode::Huffman, true);
        assert_eq!(flat_tree.flat_node_count(), 1);
        assert_eq!(flat_tree.flat_leaf_count(), card);

        let present = 5u8;
        let absent = (0u8..=255)
            .find(|&s| flat_tree.rank_of(s).is_none())
            .ok_or_else(|| crate::error::pivco_err!("no absent byte for depth {depth}"))?;

        let mut bad = vec![present; 128];
        bad[77] = absent;
        assert!(
            EncodedBytes::encode_with_tree(
                &bad,
                flat_tree.clone(),
                ByteOptions::ph().with_block_size(64)
            )
            .is_err(),
            "Flat({depth}) accepted missing symbol {absent:#04x}"
        );

        let ok = vec![present; 128];
        assert_eq!(
            EncodedBytes::encode_with_tree(&ok, flat_tree, ByteOptions::ph().with_block_size(64))?
                .decode()?,
            ok
        );
    }

    // 4. General Internal tree (both small raw-fallback-sized and multi-block inputs).
    let general = PivcoTree::from_bytes(&[0x01, 0x00, b'a', 0x01, 0x00, b'b', 0x00, b'c'])?;
    for opts in [
        ByteOptions::ph().with_block_size(64),
        ByteOptions::pha().with_block_size(64),
    ] {
        assert!(EncodedBytes::encode_with_tree(b"abxd", general.clone(), opts).is_err());

        let mut bad_multi: Vec<u8> = (0..200).map(|i| b"abc"[i % 3]).collect();
        bad_multi[150] = b'd';
        assert!(EncodedBytes::encode_with_tree(&bad_multi, general.clone(), opts).is_err());

        let ok: Vec<u8> = (0..200).map(|i| b"abc"[i % 3]).collect();
        assert_eq!(
            EncodedBytes::encode_with_tree(&ok, general.clone(), opts)?.decode()?,
            ok
        );
    }
    Ok(())
}

#[test]
fn trusted_ph_leaf_pair_matches_checked_encoder() -> Result<()> {
    let tree = PivcoTree::from_bytes(&[1, 0, 7, 0, 241])?;
    for n in [1usize, 7, 8, 9, 31, 32, 33, 255, 1024, 32767, 32768] {
        let mut input = vec![7; n];
        for step in [0, 1, 3] {
            if step > 0 {
                for (i, sym) in input.iter_mut().enumerate() {
                    *sym = if i % step == 0 { 241 } else { 7 };
                }
            }
            let mut headers = vec![0x53; 1];
            let mut body = vec![0xa7; 3];
            let (mut expected_headers, mut expected_body) = (headers.clone(), body.clone());
            ByteEncoder::new().encode_block(
                &tree,
                &input,
                false,
                &mut expected_headers,
                &mut expected_body,
            )?;
            crate::codec::encode_two_leaf_block_trusted(
                crate::simd::level(),
                &input,
                241,
                false,
                &mut [],
                &mut Vec::new(),
                &mut headers,
                &mut body,
            )?;
            assert_eq!(headers, expected_headers);
            assert_eq!(body, expected_body);
        }
    }
    Ok(())
}

#[test]
fn test_direct_three_symbol_spine_wire_parity_miri() -> Result<()> {
    let alphabet = [7u8, 79, 240];
    let mut cases = Vec::new();
    for dominant in 0..3 {
        let mut hist = [0u64; 256];
        for i in 0..3 {
            hist[usize::from(alphabet[(i + dominant) % 3])] = (1u64 << (6 * i)) << 32;
        }
        for mode in [PivcoTreeMode::Huffman, PivcoTreeMode::OrderPreserving] {
            cases.push(PivcoTree::from_histogram(&hist, mode, false));
        }
    }
    with_each_simd_level(|| {
        let lvl = crate::simd::level();
        if !crate::simd::encode_spine_available(lvl) {
            // Fallback reuses a single bitmap plane. Declining the fast path must
            // leave its length and contents alone.
            let mut bm = vec![0xa7; 8];
            assert!(!crate::codec::encode_block_symbols_spine(
                lvl,
                &cases[0],
                &[alphabet[0]; 64],
                false,
                &mut bm,
                &mut Vec::new(),
                &mut Vec::new(),
                &mut Vec::new(),
            )?);
            assert_eq!(bm, [0xa7; 8]);
            return Ok(());
        }
        for tree in &cases {
            for n in super::sizes(
                [
                    1usize, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255,
                    256, 257, 511, 512, 513, 1023, 1024, 1025, 8191, 16384, 32767, 32768,
                ],
                &[1, 64, 300],
            ) {
                for pattern in super::sizes(0..6, &[5]) {
                    for alignment in super::sizes([0usize, 1, 15, 31], &[0]) {
                        let mut backing = vec![0xA7u8; alignment + n];
                        for (i, b) in backing[alignment..].iter_mut().enumerate() {
                            let rank = match pattern {
                                0..=2 => pattern,
                                3 => i % 3,
                                4 => {
                                    if i % 257 < 3 {
                                        i % 257
                                    } else {
                                        0
                                    }
                                }
                                _ => ((i * 37) ^ (i / 7)) % 3,
                            };
                            *b = alphabet[rank];
                        }
                        let input = &backing[alignment..];
                        for pha in [false, true] {
                            let mut headers = vec![0x53; 3];
                            let mut body = vec![0xa7; 15];
                            let (mut expected_headers, mut expected_body) =
                                (headers.clone(), body.clone());
                            ByteEncoder::new().encode_block(
                                tree,
                                input,
                                pha,
                                &mut expected_headers,
                                &mut expected_body,
                            )?;
                            let plane_bytes = 2 * n.div_ceil(8);
                            let mut bm = vec![0xA7u8; plane_bytes + 31];
                            let mut rans = Vec::new();
                            assert!(crate::codec::encode_block_symbols_spine(
                                crate::simd::level(),
                                tree,
                                input,
                                pha,
                                &mut bm,
                                &mut rans,
                                &mut headers,
                                &mut body,
                            )?);
                            assert_eq!(&bm[plane_bytes..], &[0xA7u8; 31]);
                            assert_eq!(
                                (headers, body),
                                (expected_headers, expected_body),
                                "n={n} pattern={pattern} alignment={alignment} pha={pha}"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    })
}

#[test]
fn test_fast_sampled_segments_and_rare_symbols() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x4641_5354_4259_5445);
    let mut data: Vec<u8> = (0..600_003)
        .map(|i| {
            if i % 11 < 9 {
                (i / 131_072) as u8
            } else {
                rng.random_range(0..48)
            }
        })
        .collect();
    // Rare symbols between sampled stripes and across a segment transition must be covered.
    for symbol in 0..=255u8 {
        data[131_001 + usize::from(symbol) * 67] = symbol;
    }
    for len in [262_144, data.len()] {
        for pha in [false, true] {
            let opts = ByteOptions::fast().with_pha(pha);
            let encoded = crate::compress_bytes(&data[..len], opts)?;
            let mut decoded = vec![0; len];
            assert_eq!(crate::decompress_bytes_into(&encoded, &mut decoded)?, len);
            assert_eq!(decoded, data[..len]);
        }
    }
    Ok(())
}

#[test]
fn binary_segments_match_a_single_global_tree() -> Result<()> {
    for pair in [[0, 1], [57, 57], [13, 253]] {
        let input: Vec<_> = (0..35_017).map(|i| pair[(i / 9_000) % 2]).collect();
        for opts in [
            ByteOptions::ph(),
            ByteOptions::pha(),
            ByteOptions::op_pha(),
            ByteOptions::fast(),
        ] {
            for sampled in [false, true] {
                let opts = opts.with_block_size(1024).with_sampled_histograms(sampled);
                let global = crate::compress_bytes(&input, opts.with_segment_blocks(0))?;
                for blocks in [2, 4, 9] {
                    let bytes = crate::compress_bytes(&input, opts.with_segment_blocks(blocks))?;
                    assert_eq!(bytes, global);
                    assert_eq!(crate::decompress_bytes(&bytes)?, input);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn constant_blocks_require_a_single_route_to_a_leaf() -> Result<()> {
    let opts = ByteOptions::ph().with_block_size(64).with_segment_blocks(0);
    // The one-byte marker is sufficient only if the selected child is a leaf.
    for (tree, sym, wrong) in [
        ([1, 0, b'a', 1, 0, b'b', 0, b'c'], b'a', 2),
        ([1, 1, 0, b'a', 0, b'b', 0, b'c'], b'c', 1),
    ] {
        let input = [sym; 64];
        let enc = EncodedBytes::encode_with_tree(&input, PivcoTree::from_bytes(&tree)?, opts)?;
        let wire = enc.to_bytes()?;
        assert_eq!(enc.decode()?, input);
        assert_eq!(crate::decompress_bytes(&wire)?, input);
        assert!(enc.block_offsets().eq([(0, 0), (1, 0)]));
        let marker = wire.len() - 1;
        for byte in [wrong, 0xff] {
            let mut bad = wire.clone();
            bad[marker] = byte;
            assert!(crate::decompress_bytes(&bad).is_err());
        }

        // Keep the directory valid so the decoder sees the extra header.
        let mut extra = wire;
        extra[marker - 8] = 2;
        extra.push(1);
        let malformed = EncodedBytes::from_bytes(&extra)?;
        assert!(malformed.decode().is_err());
        assert!(crate::decompress_bytes(&extra).is_err());
    }
    Ok(())
}

#[test]
fn exact_output_preserves_guards_and_handles_short_final_blocks() -> Result<()> {
    let tree = PivcoTree::from_bytes(&[1, 1, 0, 0, 0, 1, 1, 0, 2, 0, 3])?;
    with_each_simd_level(|| {
        for tail in [1, 7, 31, 63, 64, 65, 1024] {
            let data: Vec<_> = (0..1024 + tail)
                .map(|i| ((i * 3 + i / 5) % 4) as u8)
                .collect();
            let encoded = EncodedBytes::encode_with_tree(
                &data,
                tree.clone(),
                ByteOptions::ph().with_block_size(1024),
            )?;
            let wire = encoded.to_bytes()?;
            let mut out = vec![0xa5; data.len() + 2];
            crate::decompress_bytes_into(&wire, &mut out[1..=data.len()])?;
            assert_eq!(&out[1..=data.len()], &data);
            assert_eq!((out[0], out[data.len() + 1]), (0xa5, 0xa5));
        }
        Ok(())
    })
}

#[cfg(target_arch = "x86_64")]
#[test]
fn exact_constant_merges_need_no_workspace() -> Result<()> {
    with_each_simd_level(|| {
        // Put the constant on each side and make the last vector load run
        // out of input long before the end of the bitmap.
        for wire in [[1, 0, 0, 1, 0, 1, 0, 2], [1, 1, 0, 1, 0, 2, 0, 0]] {
            let tree = PivcoTree::from_bytes(&wire)?;
            for count in [1, 7, 8, 15, 16, 17, 63, 64, 65] {
                let mut data = vec![0; 32_767];
                for i in 0..count {
                    data[i * 37] = 1 + (i % 2) as u8;
                }
                let encoded = EncodedBytes::encode_with_tree(
                    &data,
                    tree.clone(),
                    ByteOptions::ph().with_block_size(data.len()),
                )?;
                let mut ws = crate::DecodeWorkspace::empty();
                let mut out = vec![0xa5; data.len() + 2];
                encoded
                    .as_view()
                    .decode_into_with_workspace(&mut ws, &mut out[1..=data.len()])?;
                assert_eq!(&out[1..=data.len()], &data);
                assert_eq!((out[0], out[data.len() + 1]), (0xa5, 0xa5));
                assert_eq!(ws.allocated_bytes(), 0);
            }
        }
        Ok(())
    })
}

#[test]
fn exact_output_shares_scratch_between_children() -> Result<()> {
    let tree = PivcoTree::from_bytes(&[1, 1, 0, 0, 0, 1, 1, 0, 2, 0, 3])?;
    with_each_simd_level(|| {
        // A block one past a cache-line boundary needs the most rounding.
        for len in [1025, 16_385, 32_768] {
            let input: Vec<_> = (0..len).map(|i| (i % 4) as u8).collect();
            let encoded = EncodedBytes::encode_with_tree(
                &input,
                tree.clone(),
                ByteOptions::ph().with_block_size(len),
            )?;
            let mut ws = crate::DecodeWorkspace::empty();
            let mut out = vec![0; len];
            encoded
                .as_view()
                .decode_into_with_workspace(&mut ws, &mut out)?;
            assert_eq!(out, input);
            assert!(ws.scratch.len() >= 2 * len);
            assert_eq!(ws.allocated_bytes(), ws.scratch.len());
        }
        Ok(())
    })
}

#[test]
fn workspace_alignment_uses_existing_prefix() {
    let mut storage = [0u8; 64 + 64 + 512];
    for offset in 0..64 {
        let buf = &mut storage[offset..offset + 64 + 512];
        let symbols = crate::codec::aligned_symbols(buf, 64);
        assert_eq!(symbols.as_ptr().align_offset(64), 0);
        assert!(symbols.len() >= 512);
    }
}

#[test]
fn vertical_flat_tiles_and_tails() -> Result<()> {
    with_each_simd_level(|| {
        let opts = ByteOptions::pha().with_block_size(1024);
        for (d, tile) in [(2u8, 256), (3, 512), (4, 128), (5, 512), (6, 256), (7, 512)] {
            let mut meta = vec![d];
            // Distinct odd symbols exercise the lookup, including ranks above 63.
            meta.extend((0..1u8 << d).map(|rank| rank * 2 + 1));
            let horizontal = PivcoTree::from_bytes(&meta)?;
            meta[0] |= 0x10;
            let tree = PivcoTree::from_bytes(&meta)?;
            assert_eq!(tree.to_bytes(), meta);
            for n in [tile - 1, tile, tile + 1, 2 * tile - 1, 1024 + tile + 3] {
                let x: Vec<u8> = (0..n)
                    .map(|i| meta[1 + (i * 71 + i / 17) % (1 << d)])
                    .collect();
                let h = EncodedBytes::encode_with_tree(&x, horizontal.clone(), opts)?;
                let v = EncodedBytes::encode_with_tree(&x, tree.clone(), opts)?;
                assert_eq!(h.block_offsets_le(), v.block_offsets_le());
                if n < tile {
                    assert_eq!(h.headers(), v.headers());
                    assert_eq!(h.bodies(), v.bodies());
                }
                let wire = v.to_bytes()?;
                let parsed = EncodedBytes::from_bytes(&wire)?;
                assert_eq!(parsed.tree().to_bytes(), meta);
                assert_eq!(parsed.decode()?, x);
                assert_eq!(crate::decompress_bytes(&wire)?, x);
                for (i, &symbol) in x.iter().enumerate() {
                    assert_eq!(parsed.get(i)?, symbol);
                }
                for pred in [BytePredicate::Eq(1), BytePredicate::Lt(3)] {
                    assert_eq!(
                        parsed.evaluate_predicate(pred)?,
                        h.evaluate_predicate(pred)?
                    );
                }
            }
        }
        Ok(())
    })
}

#[test]
fn vertical_three_bit_wire_order() -> Result<()> {
    // Lane 0 stores 1,2,3,4,5,6,7,0 in three bytes. Lane 63 stores only a 7.
    let tree = PivcoTree::from_bytes(&[0x13, 0, 1, 2, 3, 4, 5, 6, 7])?;
    let mut input = [0u8; 515];
    for row in 0..7 {
        input[row * 64] = (row + 1) as u8;
    }
    input[63] = 7;
    input[512..].copy_from_slice(&[1, 2, 7]);
    let mut expected = [0u8; 196];
    expected[0] = 0xd1;
    expected[63] = 7;
    expected[64] = 0x58;
    expected[128] = 0x1f;
    expected[192..194].copy_from_slice(&[0xd1, 1]);
    let encoded = EncodedBytes::encode_with_tree(&input, tree, ByteOptions::ph())?;
    assert_eq!(encoded.headers(), []);
    assert_eq!(encoded.bodies(), expected);
    assert_eq!(encoded.decode()?, input);
    Ok(())
}

#[test]
fn vertical_pack_appends_tiles_at_a_nonzero_rank() {
    let mut rng = StdRng::seed_from_u64(3);
    for (depth, rows) in [(2, 4), (3, 8), (4, 2), (5, 8), (6, 4), (7, 8)] {
        let base = u8::MAX - ((1 << depth) - 1);
        let tile = rows * 64;
        let ranks: Vec<u8> = (0..2 * tile + 13)
            .map(|_| rng.random_range(base..=255))
            .collect();
        let mut actual = vec![0xa5; 3];
        let mut expected = actual.clone();
        let mut tiles = ranks.chunks_exact(tile);
        for values in tiles.by_ref() {
            // Build each lane as one little-endian word, then interleave its bytes.
            let start = expected.len();
            let size = rows * usize::from(depth) / 8;
            expected.resize(start + size * 64, 0);
            for lane in 0..64 {
                let word = values[lane..]
                    .iter()
                    .step_by(64)
                    .rev()
                    .fold(0_u64, |word, &rank| word << depth | u64::from(rank - base));
                for (row, &byte) in word.to_le_bytes()[..size].iter().enumerate() {
                    expected[start + row * 64 + lane] = byte;
                }
            }
        }
        crate::simd::test_only::pack_flat_codes_scalar(
            depth,
            tiles.remainder(),
            base,
            &mut expected,
        );
        crate::vertical::pack_flat_codes(
            crate::simd::level(),
            true,
            depth,
            &ranks,
            base,
            &mut actual,
        );
        assert_eq!(actual, expected, "depth {depth}");
    }
}

#[test]
fn tree_cache_uses_resolved_fitting_options() -> Result<()> {
    let input = b"abracadabra".repeat(1024);
    let mut encoder = ByteEncoder::new();
    let mut cache = crate::TreeCache::new();
    let mut wire = Vec::new();
    let opts = ByteOptions::ph().with_block_size(0).with_max_depth(0);
    let resolved = opts
        .with_block_size(crate::DEFAULT_BYTE_BLOCK_SIZE)
        .with_max_depth(crate::tree::MAX_TREE_DEPTH);
    for (options, hit) in [
        (opts, false),
        (resolved, true),
        (
            resolved
                .with_segment_blocks(1)
                .with_sampled_histograms(true),
            true,
        ),
        (resolved.with_block_size(4096), false),
        (resolved, false),
        (resolved.with_pha(true), false),
        (
            resolved
                .with_pha(true)
                .with_joint_effort(crate::JointEffort::Fast),
            false,
        ),
    ] {
        wire.clear();
        assert_eq!(
            encoder.compress_with_tree_cache_into(&input, &mut cache, options, &mut wire)?,
            hit
        );
        assert_eq!(crate::decompress_bytes(&wire)?, input);
    }
    Ok(())
}

#[test]
fn tree_cache_ignores_effort_when_joint_fitting_is_disabled() -> Result<()> {
    let input = b"abracadabra".repeat(1024);
    let mut encoder = ByteEncoder::new();
    for opts in [
        ByteOptions::op_ph(),
        ByteOptions::ph().with_allow_flat(false),
    ] {
        let mut cache = crate::TreeCache::new();
        let mut first = Vec::new();
        let mut second = Vec::new();
        assert!(!encoder.compress_with_tree_cache_into(&input, &mut cache, opts, &mut first)?);
        let fast = opts.with_joint_effort(crate::JointEffort::Fast);
        assert!(encoder.compress_with_tree_cache_into(&input, &mut cache, fast, &mut second)?);
        assert_eq!(second, first);
    }
    Ok(())
}

#[test]
fn tree_cache_refits_like_a_cold_cache_when_effort_matters() -> Result<()> {
    // Plain and Fast fit different trees to this histogram.
    let input: Vec<_> = [1, 10, 4, 14, 8, 2, 12, 6, 16]
        .into_iter()
        .enumerate()
        .flat_map(|(sym, count)| core::iter::repeat_n(sym as u8, count * 16))
        .collect();
    let mut encoder = ByteEncoder::new();
    let mut cache = crate::TreeCache::new();
    let mut plain = Vec::new();
    let mut warm = Vec::new();
    let mut cold = Vec::new();
    let opts = ByteOptions::ph();
    let fast = opts.with_joint_effort(crate::JointEffort::Fast);
    encoder.compress_with_tree_cache_into(&input, &mut cache, opts, &mut plain)?;
    assert!(!encoder.compress_with_tree_cache_into(&input, &mut cache, fast, &mut warm)?);
    encoder.compress_with_tree_cache_into(&input, &mut crate::TreeCache::new(), fast, &mut cold)?;
    assert_eq!(warm, cold);
    assert_ne!(plain, cold);
    Ok(())
}

#[test]
fn automatic_vertical_layout_respects_tile_budget() -> Result<()> {
    // The right subtree receives half the rows. Its eight equally frequent
    // symbols form a three-bit flat node.
    let input: Vec<u8> = (0..8192)
        .map(|i| {
            if i % 2 == 0 {
                0
            } else {
                1 + ((i / 2) % 8) as u8
            }
        })
        .collect();
    let opts = ByteOptions::pha().with_segment_blocks(0);
    let large = EncodedBytes::encode(&input, opts.with_block_size(4096))?;
    let small = EncodedBytes::encode(&input, opts.with_block_size(2048))?;
    assert_eq!(large.tree().code_lens(), small.tree().code_lens());
    assert_eq!(large.tree().to_bytes()[3], 0x13);
    assert_eq!(small.tree().to_bytes()[3], 3);
    with_each_simd_level(|| {
        assert_eq!(crate::decompress_bytes(&large.to_bytes()?)?, input);
        assert_eq!(crate::decompress_bytes(&small.to_bytes()?)?, input);
        Ok(())
    })?;
    let fixed = PivcoTree::from_bytes(&small.tree().to_bytes())?;
    let forced = EncodedBytes::encode_with_tree(&input, fixed, opts.with_block_size(4096))?;
    assert_eq!(forced.tree(), small.tree());
    assert_eq!(large.serialized_len(), forced.serialized_len());
    assert_eq!(large.block_offsets_le(), forced.block_offsets_le());
    assert_eq!(large.headers(), forced.headers());
    for b in 0..large.num_blocks() {
        assert_ne!(
            large.as_view().block(b).body,
            forced.as_view().block(b).body,
            "identical vertical and horizontal payloads in block {b}"
        );
    }
    assert_eq!(forced.decode()?, input);

    // Give the second segment a disjoint alphabet so it needs a local tree.
    let mut segments = input.clone();
    segments.extend(input.iter().map(|s| s + 16));
    let segmented =
        EncodedBytes::encode(&segments, opts.with_block_size(4096).with_segment_blocks(2))?;
    assert!(segmented.trees().len() > 1);
    assert!(
        segmented.trees()[1..]
            .iter()
            .any(|tree| tree == large.tree())
    );
    assert_eq!(segmented.decode()?, segments);

    // Equal encoded lengths cannot tell the cache that the tile budget changed.
    let mut encoder = ByteEncoder::new();
    let mut cache = crate::TreeCache::new();
    for (size, expected) in [(4096, &large), (2048, &small), (4096, &large)] {
        let mut wire = Vec::new();
        let opts = opts.with_block_size(size);
        assert!(!encoder.compress_with_tree_cache_into(&input, &mut cache, opts, &mut wire)?);
        assert_eq!(EncodedBytes::from_bytes(&wire)?.tree(), expected.tree());
        wire.clear();
        assert!(encoder.compress_with_tree_cache_into(&input, &mut cache, opts, &mut wire)?);
    }
    Ok(())
}

#[test]
fn vertical_layout_requires_both_full_tiles_and_projected_traffic() -> Result<()> {
    // Two Flat3 children, one nested. A short final block must not be
    // extrapolated to the configured block size.
    let mut wire = vec![1, 3];
    wire.extend(0..8);
    wire.extend([1, 3]);
    wire.extend(8..16);
    wire.extend([0, 16]);
    for (block_size, expected) in [(8192, 0x13), (4096, 3)] {
        let mut tree = PivcoTree::from_bytes(&wire)?;
        let mut counts = [0; 256];
        counts[..16].fill(256);
        counts[0] -= 1;
        counts[16] = 2;
        // 2,047 values on the left and 2,048 of 4,097 on the right.
        tree.choose_layouts(&counts, block_size);
        let mut wanted = wire.clone();
        wanted[11] = expected;
        assert_eq!(tree.to_bytes(), wanted);
    }
    Ok(())
}

#[test]
fn flat_root_stays_horizontal() -> Result<()> {
    let wire = [3, 0, 1, 2, 3, 4, 5, 6, 7];
    let mut tree = PivcoTree::from_bytes(&wire)?;
    let mut counts = [0; 256];
    counts[..8].fill(512);
    tree.choose_layouts(&counts, 8192);
    assert_eq!(tree.to_bytes(), wire);
    Ok(())
}

#[test]
fn vertical_layout_uses_four_tiles_at_each_eligible_width() -> Result<()> {
    for (depth, threshold) in [(3u8, 2048), (4, 512), (5, 2048), (6, 1024), (7, 2048)] {
        // A single leaf takes half the block. The other half reaches a flat
        // child with a nonzero base rank.
        let mut wire = vec![1, 0, 0, depth];
        wire.extend(1..=1u8 << depth);
        let mut counts = [0; 256];
        counts[0] = threshold as u64;
        counts[1..=1 << depth].fill((threshold >> depth) as u64);
        for (block_size, opcode) in [(2 * threshold - 1, depth), (2 * threshold, 0x10 | depth)] {
            let mut tree = PivcoTree::from_bytes(&wire)?;
            tree.choose_layouts(&counts, block_size);
            let mut expected = wire.clone();
            expected[3] = opcode;
            assert_eq!(tree.to_bytes(), expected);
        }
    }
    Ok(())
}

#[test]
fn two_bit_child_stays_horizontal_even_with_full_tiles() -> Result<()> {
    let wire = [1, 0, 0, 2, 1, 2, 3, 4];
    let mut tree = PivcoTree::from_bytes(&wire)?;
    let mut counts = [0; 256];
    counts[..5].fill(2048);
    tree.choose_layouts(&counts, 8192);
    assert_eq!(tree.to_bytes(), wire);
    Ok(())
}

#[test]
fn preserve_packed_nibbles_for_fused_root_merge() -> Result<()> {
    let mut wire = vec![1, 4];
    wire.extend(0..16);
    wire.push(4);
    wire.extend(16..32);
    let mut counts = [0; 256];
    counts[..32].fill(512);
    for (block_size, left) in [(8192, 0x14), (16_384, 4)] {
        let mut tree = PivcoTree::from_bytes(&wire)?;
        tree.choose_layouts(&counts, block_size);
        let mut expected = wire.clone();
        expected[1] = left;
        expected[18] = 0x14;
        assert_eq!(tree.to_bytes(), expected);
    }
    Ok(())
}

#[test]
fn mixed_horizontal_and_vertical_children() -> Result<()> {
    // The two children have equal depth and different packing. The right child
    // starts at a nonzero rank and receives a partial tile after a full one.
    let meta = [1, 2, 0, 1, 2, 3, 0x12, 4, 5, 6, 7];
    let tree = PivcoTree::from_bytes(&meta)?;
    assert_eq!(tree.to_bytes(), meta);
    let x: Vec<u8> = (0..1031).map(|i| (i % 8) as u8).collect();
    let v = EncodedBytes::encode_with_tree(&x, tree, ByteOptions::ph())?;
    let wire = v.to_bytes()?;
    assert_eq!(crate::decompress_bytes(&wire)?, x);
    assert!(crate::inspect::inspect_bytes(&wire).error.is_none());
    let pred = v.evaluate_predicate(BytePredicate::Eq(5))?;
    for (i, &symbol) in x.iter().enumerate() {
        assert_eq!(v.get(i)?, symbol);
        assert_eq!(pred[i / 8] >> (i % 8) & 1, u8::from(symbol == 5));
    }
    assert!(PivcoTree::from_bytes(&meta[..meta.len() - 1]).is_err());
    assert!(PivcoTree::from_bytes(&[0x12, 1, 2, 3, 1]).is_err());
    Ok(())
}

fn check_root_merge(
    tree: &PivcoTree,
    input: &[u8],
    headers: &[u8],
    body: &[u8],
    masks: &[usize],
    can_fuse: bool,
) -> Result<()> {
    with_each_simd_level(|| {
        let mut decoder = ByteDecoder::new();
        #[cfg(feature = "std")]
        crate::simd::test_only::take_used_fusion();
        let check_dispatch = || {
            #[cfg(not(feature = "std"))]
            let _ = can_fuse;
            #[cfg(feature = "std")]
            assert_eq!(
                crate::simd::test_only::take_used_fusion(),
                crate::simd::fused_root_available(crate::simd::level()) && can_fuse
            );
        };
        assert_eq!(
            decoder.decode_block_slice(tree, block(headers, body), input.len())?,
            input
        );
        check_dispatch();

        // Force an unaligned caller buffer with a full guard vector on either side.
        let mut storage = vec![0xa5; input.len() + 192];
        let start = 65 + storage.as_ptr().align_offset(64);
        let end = start + input.len();
        let mut check_exact = |decoder: &mut ByteDecoder, payload: &[u8]| {
            let out = &mut storage[start..end];
            let result = decoder.decode_block(tree, block(headers, payload), input.len(), out);
            if result.is_ok() {
                assert_eq!(out, input);
            }
            assert!(storage[..start].iter().all(|&b| b == 0xa5));
            assert!(storage[end..].iter().all(|&b| b == 0xa5));
            result
        };
        check_exact(&mut decoder, body)?;
        check_dispatch();
        for &offset in masks {
            let mut corrupt = body.to_vec();
            corrupt[offset] ^= 1;
            assert!(
                decoder
                    .decode_block_slice(tree, block(headers, &corrupt), input.len())
                    .is_err()
            );
            assert!(check_exact(&mut decoder, &corrupt).is_err());
        }
        Ok(())
    })
}

#[test]
fn flat4_root_merge_checks_counts_and_odd_nibble_offsets() -> Result<()> {
    for (flat4, flat3) in [(4, 3), (0x14, 0x13)] {
        let mut wire = vec![1, flat4];
        wire.extend(0..16);
        wire.push(flat3);
        wire.extend(16..24);
        let tree = PivcoTree::from_bytes(&wire)?;
        // The first word consumes 51 left codes. The next starts at a high nibble.
        let input: Vec<_> = (0..16_384)
            .map(|i| (if i % 5 == 0 { 16 + i % 8 } else { i % 16 }) as u8)
            .collect();
        let mut headers = Vec::new();
        let mut body = Vec::new();
        ByteEncoder::new().encode_block(&tree, &input, false, &mut headers, &mut body)?;
        assert_eq!(headers[0], 0);
        check_root_merge(&tree, &input, &headers, &body, &[0], flat4 == 4)?;
    }
    Ok(())
}

#[test]
#[expect(clippy::similar_names)]
fn stacked_merge_checks_both_bitmap_counts() -> Result<()> {
    // Flat3 + (Flat3 + (Flat2 + Flat2)).
    // The fused merge takes a right share from three eighths to three quarters.
    for (flat3, flat2, right_fifths, can_fuse) in [
        (3, 2, 1, false),
        (3, 2, 2, true),
        (3, 2, 3, true),
        (0x13, 0x12, 3, true),
        (3, 2, 4, false),
    ] {
        let mut wire = vec![1, flat3];
        wire.extend(0..8);
        wire.extend([1, flat3]);
        wire.extend(16..24);
        wire.extend([1, flat2]);
        wire.extend(24..28);
        wire.push(flat2);
        wire.extend(28..32);
        let tree = PivcoTree::from_bytes(&wire)?;
        let mut rng = StdRng::seed_from_u64(142);
        let mut input: Vec<u8> = (0..32_768)
            .map(|_| {
                if rng.random_ratio(right_fifths, 5) {
                    rng.random_range(16..32)
                } else {
                    rng.random_range(0..8)
                }
            })
            .collect();
        // Include complete words from one side and an unaligned final child word.
        input[..64].fill(0);
        input[64..128].fill(16);
        input[128..192].fill(31);
        let mut headers = Vec::new();
        let mut body = Vec::new();
        ByteEncoder::new().encode_block(&tree, &input, false, &mut headers, &mut body)?;
        assert_eq!((headers[0], headers[3]), (0, 0));
        let n_right = usize::from(u16::from_le_bytes([headers[1], headers[2]]));
        let child = input.len() / 8 + ((input.len() - n_right) * 3).div_ceil(8);
        check_root_merge(&tree, &input, &headers, &body, &[0, child], can_fuse)?;
        // A saturated or empty bitmap drives the merge cursors as far as they can go.
        for (start, end) in [(0, input.len() / 8), (child, child + n_right / 8)] {
            for fill in [0x00, 0xff] {
                let mut corrupt = body.clone();
                corrupt[start..end].fill(fill);
                with_each_simd_level(|| {
                    let mut decoder = ByteDecoder::new();
                    let decoded =
                        decoder.decode_block_slice(&tree, block(&headers, &corrupt), input.len());
                    assert!(decoded.is_err());
                    Ok(())
                })?;
            }
        }
    }
    Ok(())
}

/// Writers targeting version 1 record it, and every read path accepts it: containers through
/// the header, independent buffers through `BytesView::version`.
#[test]
fn format_version_round_trips_through_every_writer() -> Result<()> {
    let v1 = crate::FormatVersion::V1;
    let input: Vec<u8> = (0..40_000u32).map(|i| (i * 7 % 13) as u8).collect();
    let vertical = PivcoTree::from_bytes(&[
        0x01, 0x00, 0xF0, 0x14, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    ])?;
    let opts = ByteOptions::pha()
        .with_block_size(4_096)
        .with_segment_blocks(2)
        .with_version(v1);
    for encoded in [
        EncodedBytes::encode(&input, opts)?,
        EncodedBytes::encode(&[], opts)?,
        EncodedBytes::encode_with_tree(&input, vertical, opts)?,
    ] {
        assert_eq!(encoded.version(), v1);
        assert!(encoded.as_view().version() <= v1);
        let container = encoded.to_bytes()?;
        assert_eq!(container[4], v1.to_byte());
        assert_eq!(crate::ContainerHeader::parse(&container)?.version, v1);
        assert_eq!(EncodedBytes::from_bytes(&container)?, encoded);
    }
    let container = crate::compress_bytes(&input, opts)?;
    assert_eq!(container[4], v1.to_byte());
    assert_eq!(crate::decompress_bytes(&container)?, input);
    Ok(())
}

/// Every SIMD level writes the same container, so the wire format never depends on the CPU.
#[test]
fn every_simd_level_writes_the_same_bytes() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x1e7e1);
    let mut inputs: Vec<Vec<u8>> = vec![
        vec![],
        vec![7; 5000],
        (0..=255).cycle().take(70_000).collect(),
    ];
    for (len, alphabet) in [(1000, 2), (40_000, 3), (70_000, 12), (100_000, 256)] {
        // Include every symbol, then skew the rest toward short codes.
        let mut input: Vec<u8> = (0..alphabet).map(|symbol| symbol as u8).collect();
        input.resize_with(len, || {
            (rng.random_range(0..alphabet) * rng.random_range(0..alphabet) / (alphabet - 1)) as u8
        });
        inputs.push(input);
    }
    let presets = [
        ByteOptions::ph(),
        ByteOptions::pha(),
        ByteOptions::fast(),
        ByteOptions::op_ph(),
        ByteOptions::op_pha(),
        ByteOptions::pha().with_joint_effort(crate::JointEffort::Exact),
    ];
    let mut want = Vec::new();
    for input in &inputs {
        for &opts in &presets {
            want.push(crate::compress_bytes(input, opts)?);
        }
    }
    with_each_simd_level(|| {
        let mut want = want.iter();
        for input in &inputs {
            for &opts in &presets {
                let got = crate::compress_bytes(input, opts)?;
                assert_eq!(Some(&got), want.next(), "len={} {opts:?}", input.len());
                assert_eq!(&crate::decompress_bytes(&got)?, input);
            }
        }
        Ok(())
    })
}
