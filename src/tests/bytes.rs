// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

use core::mem::MaybeUninit;

use super::with_each_simd_level;
use crate::ByteDecoder;
use crate::ByteEncoder;
use crate::ByteOptions;
use crate::BytePredicate;
use crate::EncodedBytes;
use crate::PivcoTree;
use crate::PivcoTreeMode;
use crate::Result;
use crate::codec::MAX_BM_BYTES;
use crate::codec::prefix_weight_sum;
use crate::tree::NodeWeights;
use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;

#[test]
fn test_examples_md_golden_hex_vectors() -> Result<()> {
    // 1. EXAMPLES.md: `b"abac"` wavelet block payload (12 B) via `ByteEncoder::encode_block`,
    //    and container with `RAW_BLOCK_BIT` bypass (`4 B < 12 B` -> 44-byte container).
    let opts_32k = ByteOptions::ph().with_block_size(32_768);
    let enc_abac = EncodedBytes::encode(b"abac", opts_32k)?;
    assert_eq!(
        enc_abac.tree().to_bytes(),
        [0x01, 0x00, 0x61, 0x01, 0x00, 0x62, 0x00, 0x63]
    );
    let expected_abac_block: [u8; 12] = [
        0x04, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x0a, 0x02, 0x00, 0x00,
    ];
    let mut enc = ByteEncoder::new();
    let mut abac_block = Vec::new();
    enc.encode_block(enc_abac.tree(), b"abac", false, &mut abac_block)?;
    assert_eq!(abac_block, expected_abac_block);
    assert_eq!(enc_abac.payload(), b"abac");
    assert!(enc_abac.block_offsets().eq([0, 4 | (1u32 << 31)]));

    let container_abac = crate::compress_bytes(b"abac", opts_32k)?;
    let expected_abac_container: [u8; 44] = [
        // header (24 B): PVCO v1, reserved = 0, block_size = 32768, len = 4, features = 0, tree_len = 8, reserved = 0
        0x50, 0x56, 0x43, 0x4f, 0x01, 0x00, 0x00, 0x80, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00,
        0x00, // tree (8 B, already 4B aligned)
        0x01, 0x00, 0x61, 0x01, 0x00, 0x62, 0x00,
        0x63, // block offsets [0, 4 | RAW_BLOCK_BIT] (8 B, at offset 32)
        0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00,
        0x80, // block 0 raw payload (4 B, at offset 40)
        0x61, 0x62, 0x61, 0x63,
    ];
    assert_eq!(container_abac, expected_abac_container);
    assert_eq!(crate::decompress_bytes(&container_abac)?, b"abac");
    for (i, &b) in b"abac".iter().enumerate() {
        assert_eq!(enc_abac.get(i)?, b);
    }

    // 2. EXAMPLES.md: `b"abcd"` balanced tree (`allow_flat = false`) vs flat tree (`allow_flat = true`).
    let opts_no_flat = ByteOptions {
        allow_flat: false,
        ..ByteOptions::ph()
    };
    let enc_abcd_bal = EncodedBytes::encode(b"abcd", opts_no_flat)?;
    assert_eq!(
        enc_abcd_bal.tree().to_bytes(),
        [
            0x01, 0x01, 0x00, 0x61, 0x00, 0x62, 0x01, 0x00, 0x63, 0x00, 0x64
        ]
    );
    let mut abcd_bal_block = Vec::new();
    enc.encode_block(enc_abcd_bal.tree(), b"abcd", false, &mut abcd_bal_block)?;
    assert_eq!(
        abcd_bal_block,
        &[
            0x05, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x02, 0x02, 0x00
        ]
    );
    for (i, &b) in b"abcd".iter().enumerate() {
        assert_eq!(enc_abcd_bal.get(i)?, b);
    }
    assert_eq!(enc_abcd_bal.decode()?, b"abcd");

    let enc_abcd_flat = EncodedBytes::encode(b"abcd", ByteOptions::ph())?;
    assert_eq!(
        enc_abcd_flat.tree().to_bytes(),
        [0x02, 0x61, 0x62, 0x63, 0x64]
    );
    let mut abcd_flat_block = Vec::new();
    enc.encode_block(enc_abcd_flat.tree(), b"abcd", false, &mut abcd_flat_block)?;
    assert_eq!(abcd_flat_block, &[0xe4, 0x00, 0x00, 0x00]);
    assert_eq!(enc_abcd_flat.payload(), b"abcd");
    for (i, &b) in b"abcd".iter().enumerate() {
        assert_eq!(enc_abcd_flat.get(i)?, b);
    }
    assert_eq!(enc_abcd_flat.decode()?, b"abcd");

    // 3. EXAMPLES.md: `b"abacbcbcaaaa"` with `block_size = 4`: all three 4-byte blocks bypass to
    //    raw (`4 B <= 12 B / 8 B / 4 B`), while `encode_block` produces the exact wavelet payloads.
    let opts_b4 = ByteOptions::ph().with_block_size(4);
    let enc_multi = EncodedBytes::encode(b"abacbcbcaaaa", opts_b4)?;
    assert_eq!(
        enc_multi.tree().to_bytes(),
        [0x01, 0x00, 0x61, 0x01, 0x00, 0x62, 0x00, 0x63]
    );
    assert!(enc_multi.block_offsets().eq([
        0,
        0x04 | (1u32 << 31),
        0x08 | (1u32 << 31),
        0x0c | (1u32 << 31),
    ]));
    assert_eq!(enc_multi.payload(), b"abacbcbcaaaa");

    let mut b1_block = Vec::new();
    enc.encode_block(enc_multi.tree(), b"bcbc", false, &mut b1_block)?;
    assert_eq!(b1_block, &[0x02, 0x00, 0x02, 0x00, 0x0a, 0x00, 0x00, 0x00]);
    let mut b2_block = Vec::new();
    enc.encode_block(enc_multi.tree(), b"aaaa", false, &mut b2_block)?;
    assert_eq!(b2_block, &[0x01, 0x00, 0x01, 0x00]);

    let wire_multi = crate::compress_bytes(b"abacbcbcaaaa", opts_b4)?;
    assert_eq!(wire_multi.len(), 60);
    assert_eq!(wire_multi, enc_multi.to_bytes()?);
    assert_eq!(crate::decompress_bytes(&wire_multi)?, b"abacbcbcaaaa");
    for (i, &b) in b"abacbcbcaaaa".iter().enumerate() {
        assert_eq!(enc_multi.get(i)?, b);
    }

    // 4. EXAMPLES.md: `b""` empty container = exact 26 bytes.
    let empty_wire = crate::compress_bytes(b"", opts_32k)?;
    assert_eq!(empty_wire.len(), 26);
    assert_eq!(
        empty_wire,
        [
            0x50, 0x56, 0x43, 0x4f, 0x01, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00,
        ]
    );
    assert_eq!(crate::decompress_bytes(&empty_wire)?, b"");
    assert_eq!(crate::compress_bytes(b"", ByteOptions::ph())?.len(), 26);

    // 5. EXAMPLES.md: Sparse ones (`0x03`) — 128 `'a'`s with a single `'b'` at index 64 under
    //    `ByteOptions::pha()` builds tree `01 00 61 00 62` and writes exact 12-byte payload
    //    `03 00 03 01 00 00 00 00 40 00 00 00` (vs 20 bytes raw).
    let mut sparse_input = vec![b'a'; 128];
    sparse_input[64] = b'b';
    let enc_sparse = EncodedBytes::encode(&sparse_input, ByteOptions::pha())?;
    assert_eq!(enc_sparse.tree().to_bytes(), [0x01, 0x00, 0x61, 0x00, 0x62]);
    assert_eq!(
        enc_sparse.payload(),
        &[
            0x03, 0x00, 0x03, 0x01, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00
        ]
    );
    assert_eq!(
        EncodedBytes::encode(&sparse_input, ByteOptions::ph())?
            .payload()
            .len(),
        20
    );
    assert_eq!(enc_sparse.decode()?, sparse_input);
    for (i, &b) in sparse_input.iter().enumerate() {
        assert_eq!(enc_sparse.get(i)?, b);
    }

    // 6. EXAMPLES.md: rANS (`0x83`) — 2,048 bytes where `i % 20 == 7` is `'b'` and `'a'` otherwise
    //    (`103` ones out of `2,048` bits) under `ByteOptions::pha()` builds tree `01 00 61 00 62`
    //    and writes exact 188-byte payload (`hdr_len = 3`, marker `0x83`, `coded_len = 180`).
    let rans_input: Vec<u8> = (0..2_048)
        .map(|i| if i % 20 == 7 { b'b' } else { b'a' })
        .collect();
    let enc_rans = EncodedBytes::encode(&rans_input, ByteOptions::pha())?;
    assert_eq!(enc_rans.tree().to_bytes(), [0x01, 0x00, 0x61, 0x00, 0x62]);
    assert_eq!(
        EncodedBytes::encode(&rans_input, ByteOptions::ph())?
            .payload()
            .len(),
        260
    );
    let rp = enc_rans.payload();
    assert_eq!(rp.len(), 188);
    assert_eq!(&rp[0..8], &[0x03, 0x00, 0x83, 0xb4, 0x00, 0x00, 0x00, 0x00]);
    assert_eq!(
        &rp[8..16],
        &[0x3c, 0x37, 0x02, 0x00, 0xae, 0x4c, 0x26, 0x00]
    );
    assert_eq!(&rp[132..136], &[0xae, 0x4c, 0x26, 0x00]);
    assert_eq!(&rp[136..140], &[0x85, 0x54, 0x85, 0x54]);
    assert_eq!(&rp[184..188], &[0x78, 0x17, 0x5a, 0x5a]);
    assert_eq!(enc_rans.decode()?, rans_input);
    for (i, &b) in rans_input.iter().enumerate() {
        assert_eq!(enc_rans.get(i)?, b);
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
fn test_raw_block_predicates_all_thresholds_and_unaligned_blocks() -> Result<()> {
    let input: Vec<u8> = (0..785).map(|i| (i % 256) as u8).collect();
    for block_size in [127, 129] {
        let encoded =
            EncodedBytes::encode(&input, ByteOptions::op_ph().with_block_size(block_size))?;
        with_each_simd_level(|| {
            for value in 0..=u8::MAX {
                for pred in [
                    BytePredicate::Eq(value),
                    BytePredicate::NotEq(value),
                    BytePredicate::Lt(value),
                    BytePredicate::Lte(value),
                    BytePredicate::Gt(value),
                    BytePredicate::Gte(value),
                ] {
                    let mut expected = vec![0u8; input.len().div_ceil(8)];
                    for (i, &v) in input.iter().enumerate() {
                        let hit = match pred {
                            BytePredicate::Eq(x) => v == x,
                            BytePredicate::NotEq(x) => v != x,
                            BytePredicate::Lt(x) => v < x,
                            BytePredicate::Lte(x) => v <= x,
                            BytePredicate::Gt(x) => v > x,
                            BytePredicate::Gte(x) => v >= x,
                        };
                        expected[i / 8] |= u8::from(hit) << (i % 8);
                    }
                    assert_eq!(
                        encoded.evaluate_predicate(pred)?,
                        expected,
                        "block_size={block_size} pred={pred:?}"
                    );
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
fn test_compress_bytes_into_any_offset_roundtrips() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x0069_6e70_6c61_6365);
    let input: Vec<u8> = (0..100_000)
        .map(|i| match rng.random_range(0..100) {
            0 => rng.random(),
            1..=3 => b'x',
            _ => b"ab"[i % 2],
        })
        .collect();
    let mut encoder = ByteEncoder::new();
    for prefix in 0..4 {
        for opts in [
            ByteOptions::ph(),
            ByteOptions::pha(),
            ByteOptions::op_ph(),
            ByteOptions::op_pha(),
        ] {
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
    let mut rng = StdRng::seed_from_u64(0x7a65_726f_636f_7079);
    let block_size = 1024;
    let mut decoder = ByteDecoder::new();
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
        for opts in [
            ByteOptions::ph(),
            ByteOptions::pha(),
            ByteOptions::op_ph(),
            ByteOptions::op_pha(),
        ] {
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
    let mut wire = Vec::new();
    let mut out = vec![0u8; 4_096];
    for chunk in prose.chunks(4_096) {
        for pha in [false, true] {
            wire.clear();
            encoder.encode_block(&tree, chunk, pha, &mut wire)?;
            assert_eq!(wire.len() % 4, 0);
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
    }

    // 3. Error handling: missing symbol in tree, invalid container bytes, estimator sanity.
    let small_tree = PivcoTree::single_symbol(b'x');
    wire.clear();
    assert!(
        encoder
            .encode_block(&small_tree, b"xy", true, &mut wire)
            .is_err()
    );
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
fn test_prefix_weight_sum_matches_exact_across_tree_shapes() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x5052_4546_4958);
    let mut per_sym = [0u8; 256];
    for (i, slot) in per_sym.iter_mut().enumerate() {
        // Mix groups of uniform weights (0, 4, 5) with varied weights so both uniform-subtree
        // shortcuts and full subtree traversals + skips run.
        *slot = match i {
            0..=31 => 0,
            32..=63 => 4,
            64..=127 => 5,
            _ => ((i * 7 + 3) % 61) as u8,
        };
    }

    let uniform_data: Vec<u8> = (0..513).map(|_| rng.random::<u8>()).collect();
    let skewed_data: Vec<u8> = (0..513)
        .map(|i| match i % 16 {
            0..=9 => 10,
            10..=13 => 40 + (i % 8) as u8,
            _ => 130 + (i % 50) as u8,
        })
        .collect();
    let single_data = vec![42u8; 128];

    let mut scratch = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
    for sample in [&uniform_data, &skewed_data, &single_data] {
        for mode in [PivcoTreeMode::Huffman, PivcoTreeMode::OrderPreserving] {
            for allow_flat in [false, true] {
                for pha in [false, true] {
                    let tree =
                        PivcoTree::from_histogram(&crate::histogram(sample), mode, allow_flat);
                    let weights = NodeWeights::new(&tree, &per_sym);
                    let mut wire = Vec::new();
                    ByteEncoder::new().encode_block(&tree, sample, pha, &mut wire)?;

                    let mut running = 0usize;
                    assert_eq!(
                        prefix_weight_sum(
                            &tree,
                            &weights,
                            sample.len(),
                            0,
                            None,
                            &wire,
                            &mut scratch
                        )?,
                        0
                    );
                    for (i, &sym) in sample.iter().enumerate() {
                        running += usize::from(per_sym[usize::from(sym)]);
                        if i < 16 || i % 19 == 0 || i + 1 == sample.len() {
                            let got = prefix_weight_sum(
                                &tree,
                                &weights,
                                sample.len(),
                                i + 1,
                                None,
                                &wire,
                                &mut scratch,
                            )?;
                            assert_eq!(
                                got,
                                running,
                                "mode={mode:?} flat={allow_flat} pha={pha} p={}",
                                i + 1
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn test_noncanonical_raw_constant_bitmaps_and_strict_rejections() -> Result<()> {
    // Tree for `abac`: 01 00 61 01 00 62 00 63 (`!both_leaves` at root, `both_leaves` at right).
    let tree = PivcoTree::from_bytes(&[0x01, 0x00, b'a', 0x01, 0x00, b'b', 0x00, b'c'])?;
    let mut decoder = ByteDecoder::for_tree(&tree, 4);

    // 1. FORMAT.md:165: `Raw` root with `n_right = 0` and all-zero bitmap `0x00` is accepted.
    // hdr_len = 3 (`00 00 00` = Raw, n_right = 0), 3 zero header pad bytes to b0 = 8,
    // body = `00` + 3 zero pad bytes = 12 bytes.
    let raw_all_zero = [
        0x03u8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ];
    assert_eq!(
        decoder.decode_block_slice(&tree, &raw_all_zero, 4)?,
        b"aaaa"
    );
    for pos in 0..4 {
        assert_eq!(crate::decode_symbol_at(&tree, &raw_all_zero, 4, pos)?, b'a');
    }
    // Mutate bitmap to `0x02` (1 one bit != `n_right = 0`) -> must reject!
    let mut bad_zero = raw_all_zero;
    bad_zero[8] = 0x02;
    assert!(decoder.decode_block_slice(&tree, &bad_zero, 4).is_err());
    assert!(crate::decode_symbol_at(&tree, &bad_zero, 4, 1).is_err());

    // 2. FORMAT.md:165: `Raw` root with `n_right = 4` and all-one bitmap `0x0f`, plus right Raw `0x0a`.
    // hdr_len = 4 (`00 04 00 00`), 2 zero header pad bytes to b0 = 8, body `0f 0a` + 2 zero pad bytes.
    let raw_all_one = [
        0x04u8, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x0f, 0x0a, 0x00, 0x00,
    ];
    assert_eq!(decoder.decode_block_slice(&tree, &raw_all_one, 4)?, b"bcbc");
    for (pos, &b) in b"bcbc".iter().enumerate() {
        assert_eq!(crate::decode_symbol_at(&tree, &raw_all_one, 4, pos)?, b);
    }
    let mut bad_one = raw_all_one;
    bad_one[8] = 0x07; // 3 ones != n_right = 4
    assert!(decoder.decode_block_slice(&tree, &bad_one, 4).is_err());

    // 3. Non-zero header pad bytes, non-zero body pad bytes, and >= 4 trailing pad bytes must fail.
    let valid_abac: [u8; 12] = [
        0x04, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x0a, 0x02, 0x00, 0x00,
    ];
    for pad_idx in [6usize, 7, 10, 11] {
        let mut bad = valid_abac;
        bad[pad_idx] = 0x01;
        assert!(
            decoder.decode_block_slice(&tree, &bad, 4).is_err(),
            "pad_idx={pad_idx}"
        );
        if pad_idx < 8 {
            assert!(crate::decode_symbol_at(&tree, &bad, 4, 0).is_err());
        }
    }
    let mut extra_tail = valid_abac.to_vec();
    extra_tail.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);
    assert!(decoder.decode_block_slice(&tree, &extra_tail, 4).is_err());

    // Flat root non-zero trailing pad byte and >= 4 trailing bytes must fail.
    let flat_tree = PivcoTree::from_bytes(&[0x02, b'a', b'b', b'c', b'd'])?;
    assert!(
        decoder
            .decode_block_slice(&flat_tree, &[0xe4, 0x01, 0x00, 0x00], 4)
            .is_err()
    );
    assert!(crate::decode_symbol_at(&flat_tree, &[0xe4, 0x00, 0x80, 0x00], 4, 0).is_err());
    assert!(
        decoder
            .decode_block_slice(&flat_tree, &[0xe4, 0x00, 0x00, 0x00, 0x00], 4)
            .is_err()
    );

    // SingleLeaf root non-zero pad byte and >= 4 trailing bytes must fail.
    let leaf_tree = PivcoTree::single_symbol(b'z');
    assert_eq!(decoder.decode_block_slice(&leaf_tree, &[], 4)?, b"zzzz");
    assert!(decoder.decode_block_slice(&leaf_tree, &[0x01], 4).is_err());
    assert!(crate::decode_symbol_at(&leaf_tree, &[0x01], 4, 0).is_err());
    assert!(
        decoder
            .decode_block_slice(&leaf_tree, &[0x00, 0x00, 0x00, 0x00], 4)
            .is_err()
    );

    // 4. Popcount vs `n_right` mismatch across CstVec, VecCst, VecVecLeft, and VecVecRight!
    let mut bad_pop = valid_abac;
    bad_pop[8] = 0x0e; // 3 ones != n_right = 2 (CstVec)
    assert!(decoder.decode_block_slice(&tree, &bad_pop, 4).is_err());

    let bal_tree = PivcoTree::from_bytes(&[
        0x01, 0x01, 0x00, b'a', 0x00, b'b', 0x01, 0x00, b'c', 0x00, b'd',
    ])?;
    let mut bad_vv_left = [
        0x05u8, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x0e, 0x02, 0x02, 0x00,
    ];
    assert!(
        decoder
            .decode_block_slice(&bal_tree, &bad_vv_left, 4)
            .is_err()
    );
    // VecVecRight (`k_left = 1 < k_right = 3`): claim n_right = 3, put 1 one bit in bitmap.
    bad_vv_left[3] = 0x03;
    bad_vv_left[8] = 0x01;
    assert!(
        decoder
            .decode_block_slice(&bal_tree, &bad_vv_left, 4)
            .is_err()
    );

    // 5. Reserved markers (`0x05`, `0x7f`, `0x96`) and invalid `Sparse*` / `Rans` headers on a
    //    4-item raw frame (`count * 64 > 4` or truncated `coded_len`) must reject!
    for marker in [0x03u8, 0x04, 0x05, 0x7f, 0x83, 0x96] {
        let mut bad_marker = valid_abac;
        bad_marker[2] = marker;
        assert!(
            decoder.decode_block_slice(&tree, &bad_marker, 4).is_err(),
            "marker {marker:#04x}"
        );
        assert!(
            crate::decode_symbol_at(&tree, &bad_marker, 4, 0).is_err(),
            "marker {marker:#04x}"
        );
    }
    Ok(())
}

/// Fuzz all prefix truncations and 2,000+ random byte mutations across `decompress_bytes`,
/// `decode_block_slice`, `get` (`decode_symbol_at`), and `evaluate_predicate` across `PH`, `PHA`,
/// and `OP-PHA` containers and blocks with zero panics.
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

            let block_tree = enc.block_tree(0).clone();
            let block_wire = enc.as_view().block_payload(0).to_vec();
            let mut decoder = ByteDecoder::for_tree(&block_tree, block_len);

            // 1. Every single prefix truncation of the container and of block 0 must fail cleanly
            // without panicking.
            for cut in 0..container.len() {
                assert!(
                    crate::decompress_bytes(&container[..cut]).is_err(),
                    "truncated container at {cut}/{} unexpectedly succeeded",
                    container.len()
                );
            }
            for cut in 0..block_wire.len().saturating_sub(3) {
                let _ = decoder.decode_block_slice(&block_tree, &block_wire[..cut], block_len);
                let _ = crate::decode_symbol_at(&block_tree, &block_wire[..cut], block_len, 0);
            }

            // 2. 2,000 random mutations across container + block APIs: never panic!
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

                let mut bad_block = block_wire.clone();
                let at = rng.random_range(0..bad_block.len());
                bad_block[at] ^= 1u8 << rng.random_range(0..8u32);
                let _ = decoder.decode_block_slice(&block_tree, &bad_block, block_len);
                let _ =
                    crate::decode_symbol_at(&block_tree, &bad_block, block_len, iter % block_len);
            }

            // Decoder remains completely usable after rejecting corrupt inputs.
            assert_eq!(
                decoder.decode_block_slice(&block_tree, &block_wire, block_len)?,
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
    let offsets_start = wire.len() - enc.payload().len() - 4 * (num_blocks + 1);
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

/// The byte container rejects feature bits it does not support.
#[test]
fn test_byte_container_rejects_reserved_features() -> Result<()> {
    let mut container = crate::compress_bytes(b"coconut papaya", ByteOptions::ph())?;
    assert_eq!(crate::decompress_bytes(&container)?, b"coconut papaya");
    // Bit 0 is `SEGMENT_TREES`; every other bit in `features: u32` (bytes 16..20) is reserved.
    for flags in [0x02u32, 0x40, 0x80, 1 << 8, 1 << 31] {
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

    // With 1-byte blocks, `len = u64::MAX` has `usize::MAX` blocks on 64-bit, one more offset
    // than `usize` counts: `num_blocks + 1` must not wrap to 0.
    let mut wrap = bytes.clone();
    wrap[6..8].copy_from_slice(&1u16.to_le_bytes());
    wrap[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    for err in [
        crate::decompressed_len(&wrap).unwrap_err(),
        crate::decompress_bytes(&wrap).unwrap_err(),
        EncodedBytes::from_bytes(&wrap).unwrap_err(),
    ] {
        assert!(
            err.to_string().contains("block_offsets"),
            "expected block_offsets overflow error, got: {err}"
        );
    }

    // A claim backed by valid monotonic 4-byte-aligned block offsets and a single-leaf tree decodes.
    // `24 + 2 = 26`, so 2 zero pad bytes align `block_offsets` to offset 28.
    let mut ok = bytes[..crate::ContainerHeader::BYTES].to_vec();
    ok[8..16].copy_from_slice(&(2 * 32_768u64 + 5).to_le_bytes());
    ok.extend_from_slice(&[0x00, 0x07, 0x00, 0x00]);
    ok.extend_from_slice(&[0u8; 4 * 4]);
    assert_eq!(crate::decompressed_len(&ok)?, 2 * 32_768 + 5);
    assert_eq!(crate::decompress_bytes(&ok)?, vec![7u8; 2 * 32_768 + 5]);
    Ok(())
}

#[test]
fn test_raw_blocks_validate_all_tree_metadata() -> Result<()> {
    let (valid, bad) = super::tree::unused_metadata_cases();
    let make_wire =
        |trees: &[&[u8]], tree_index: u16, block_size: u16| -> Result<(Vec<u8>, Vec<u8>)> {
            let input: Vec<u8> = (0..usize::from(block_size) - 3).map(|i| i as u8).collect();
            let header = crate::ContainerHeader {
                features: if trees.len() == 1 {
                    crate::FormatFeatures::NONE
                } else {
                    crate::FormatFeatures::SEGMENT_TREES
                },
                block_size,
                len: input.len() as u64,
                tree_len: trees[0].len() as u16,
            };
            let mut wire = header.to_bytes()?.to_vec();
            wire.extend_from_slice(trees[0]);
            if trees.len() > 1 {
                wire.extend_from_slice(&((trees.len() - 1) as u16).to_le_bytes());
                for tree in &trees[1..] {
                    wire.extend_from_slice(&(tree.len() as u16).to_le_bytes());
                    wire.extend_from_slice(tree);
                }
                wire.extend_from_slice(&tree_index.to_le_bytes());
            }
            wire.resize((wire.len() + 3) & !3, 0);
            wire.extend_from_slice(&0u32.to_le_bytes());
            let padded = input.len().next_multiple_of(4);
            wire.extend_from_slice(&((1u32 << 31) | padded as u32).to_le_bytes());
            wire.extend_from_slice(&input);
            wire.resize(wire.len() + padded - input.len(), 0);
            Ok((wire, input))
        };
    let compressed_input = vec![b'Q'; 4096];
    let compressed = crate::compress_bytes(&compressed_input, ByteOptions::ph())?;
    let mut decoder = ByteDecoder::new();
    let mut out = vec![0; crate::MAX_BYTE_BLOCK_SIZE];
    let mut check = |wire: &[u8], expected: Option<&[u8]>| -> Result<()> {
        if let Some(input) = expected {
            assert_eq!(EncodedBytes::from_bytes(wire)?.decode()?, input);
            assert_eq!(crate::decompress_bytes(wire)?, input);
            assert_eq!(crate::decompress_bytes_into(wire, &mut out)?, input.len());
            assert_eq!(&out[..input.len()], input);
            assert_eq!(decoder.decompress_into(wire, &mut out)?, input.len());
            assert_eq!(&out[..input.len()], input);
        } else {
            assert!(EncodedBytes::from_bytes(wire).is_err());
            assert!(crate::decompress_bytes(wire).is_err());
            assert!(crate::decompress_bytes_into(wire, &mut out).is_err());
            assert!(decoder.decompress_into(wire, &mut out).is_err());
        }
        // Reusing the decoder after raw-only or failed validation must still compile the
        // next compressed file's tree rather than reuse stale private metadata.
        assert_eq!(
            decoder.decompress_into(&compressed, &mut out)?,
            compressed_input.len()
        );
        assert_eq!(&out[..compressed_input.len()], &compressed_input);
        Ok(())
    };
    for block_size in [32, 32_768] {
        for tree in &valid {
            let (wire, input) = make_wire(&[tree], 0, block_size)?;
            check(&wire, Some(&input))?;
        }
        for tree in &bad {
            let (wire, _) = make_wire(&[tree], 0, block_size)?;
            check(&wire, None)?;
            for index in [0, 1] {
                let (wire, _) = make_wire(&[&valid[0], tree], index, block_size)?;
                check(&wire, None)?;
            }
        }
        let mut many = vec![valid[0].as_slice(); 67];
        let (wire, input) = make_wire(&many, 66, block_size)?;
        check(&wire, Some(&input))?;
        many[65] = &[255];
        let (wire, _) = make_wire(&many, 0, block_size)?;
        check(&wire, None)?;
    }
    Ok(())
}

#[test]
fn test_decompress_validates_unused_segment_trees_and_huge_estimator_counts() -> Result<()> {
    // 1. Unreferenced extra tree containing a reserved opcode (`0xFF`) must be rejected by
    //    `decompress_bytes` and `decompress_bytes_into`, matching `EncodedBytes::from_bytes`,
    //    both when `len > 0` (block 0 uses tree 0) and when `len == 0`.
    let header_nonempty = crate::ContainerHeader {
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
    bad_seg.extend_from_slice(&[0u8; 8]); // offsets [0, 0] for single-leaf block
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

    let mut valid_trees_in_empty_seg = header_empty.to_bytes()?.to_vec();
    valid_trees_in_empty_seg.extend_from_slice(&[0x00, 0x00, 1, 0, 2, 0, 0x00, 0x01]);
    assert!(EncodedBytes::from_bytes(&valid_trees_in_empty_seg).is_err());
    assert!(crate::decompress_bytes(&valid_trees_in_empty_seg).is_err());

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
fn test_unaligned_blocks_packed_bits_and_into_bounds() -> Result<()> {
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

    // Empty container `evaluate_predicate_into` and `decode_range_into` (including non-OP rejection).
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
    for s in (0..=255u8).rev() {
        perm_tree_bytes.push(s);
    }
    let perm_tree = PivcoTree::from_bytes(&perm_tree_bytes)?;
    assert!(!perm_tree.is_identity_flat8);
    assert!(perm_tree.has_all_256);
    assert_eq!(perm_tree.rank_of(255), Some(0));
    assert_eq!(perm_tree.rank_of(0), Some(255));

    let mut enc = ByteEncoder::new();
    let mut dec = ByteDecoder::new();
    for len in [1usize, 17, 64, 257, 4_096, 16_384] {
        let pad = (4 - (len & 3)) & 3;
        let input: Vec<u8> = (0..len)
            .map(|i| (i.wrapping_mul(131).wrapping_add(7) & 0xFF) as u8)
            .collect();

        // Identity Flat(8): encoded block bytes are verbatim `input` + 0..3 zero pad bytes.
        let mut id_wire = Vec::new();
        enc.encode_block(&id_tree, &input, false, &mut id_wire)?;
        assert_eq!(id_wire.len(), len + pad);
        assert_eq!(&id_wire[..len], &input[..]);
        assert!(id_wire[len..].iter().all(|&b| b == 0));
        let mut id_out = vec![0xAAu8; len];
        dec.decode_block(&id_tree, &id_wire, len, &mut id_out)?;
        assert_eq!(id_out, input);

        // Permuted Flat(8): encoded block bytes are `255 - b` + 0..3 zero pad bytes.
        let mut perm_wire = Vec::new();
        enc.encode_block(&perm_tree, &input, false, &mut perm_wire)?;
        let expected_perm: Vec<u8> = input.iter().map(|&b| 255 - b).collect();
        assert_eq!(perm_wire.len(), len + pad);
        assert_eq!(&perm_wire[..len], &expected_perm[..]);
        assert!(perm_wire[len..].iter().all(|&b| b == 0));
        let mut perm_out = vec![0x55u8; len];
        dec.decode_block(&perm_tree, &perm_wire, len, &mut perm_out)?;
        assert_eq!(perm_out, input);

        // Verify zero-pad enforcement on Flat(8) fast paths (`decode_block` and `decode_block_slice`).
        if pad > 0 {
            let mut bad_id = id_wire.clone();
            bad_id[len] = 1;
            assert!(
                dec.decode_block(&id_tree, &bad_id, len, &mut id_out)
                    .is_err()
            );
            assert!(dec.decode_block_slice(&id_tree, &bad_id, len).is_err());

            let mut bad_perm = perm_wire.clone();
            bad_perm[len + pad - 1] = 0x80;
            assert!(
                dec.decode_block(&perm_tree, &bad_perm, len, &mut perm_out)
                    .is_err()
            );
            assert!(dec.decode_block_slice(&perm_tree, &bad_perm, len).is_err());
        }
        let mut extra_id = id_wire;
        extra_id.extend_from_slice(&[0, 0, 0, 0]);
        assert!(
            dec.decode_block(&id_tree, &extra_id, len, &mut id_out)
                .is_err()
        );
    }

    // 3. Direct single-block exact decode across CstCst, CstVec, VecCst, VecVecLeft, VecVecRight,
    //    and corrupt root `n_right` popcount rejection in `ByteDecoder::decode_block`.
    let tree_abac = PivcoTree::from_bytes(&[0x01, 0x00, b'a', 0x01, 0x00, b'b', 0x00, b'c'])?;
    let mut bad_abac: [u8; 12] = [
        0x04, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x0e, 0x02, 0x00, 0x00,
    ];
    let mut exact4 = [0u8; 4];
    assert!(
        dec.decode_block(&tree_abac, &bad_abac, 4, &mut exact4)
            .is_err()
    );
    bad_abac[8] = 0x0a;
    dec.decode_block(&tree_abac, &bad_abac, 4, &mut exact4)?;
    assert_eq!(&exact4, b"abac");

    let bal_tree = PivcoTree::from_bytes(&[
        0x01, 0x01, 0x00, b'a', 0x00, b'b', 0x01, 0x00, b'c', 0x00, b'd',
    ])?;
    for skew_right in [false, true] {
        let block: Vec<u8> = (0..137usize)
            .map(|i| {
                if skew_right {
                    if i % 5 == 0 {
                        b"ab"[i % 2]
                    } else {
                        b"cd"[i % 2]
                    }
                } else if i % 5 == 0 {
                    b"cd"[i % 2]
                } else {
                    b"ab"[i % 2]
                }
            })
            .collect();
        let mut wire = Vec::new();
        enc.encode_block(&bal_tree, &block, false, &mut wire)?;
        let mut out_exact = vec![0xEEu8; block.len()];
        dec.decode_block(&bal_tree, &wire, block.len(), &mut out_exact)?;
        assert_eq!(out_exact, block);

        // Corrupt root `n_right` byte in `wire[3..5]` -> `run_plan_exact` must reject!
        let mut bad_wire = wire.clone();
        bad_wire[3] ^= 1;
        assert!(
            dec.decode_block(&bal_tree, &bad_wire, block.len(), &mut out_exact)
                .is_err()
        );
    }
    Ok(())
}

/// Verifies that every decoder path (`decompress_bytes_into`, `ByteDecoder::decode_block`,
/// `decode_symbol_at`, and `evaluate_predicate`) rejects blocks whose raw or rANS bitmap popcount
/// disagrees with `node_headers`'s `n_right` across all four merge shapes (`CstVec`, `VecCst`,
/// `VecVecLeft`, `VecVecRight`) and every SIMD kernel cap, without reading out of bounds even
/// when the bitmap flips all bits (`0x00` or `0xFF`).
#[test]
fn test_corrupt_bitmap_popcount_rejected_across_all_merges_and_kernels() -> Result<()> {
    // 1. `(Leaf, Node)` -> `CstVec`: `01 00 'a' 01 00 'b' 00 'c'`
    let cst_vec_tree = PivcoTree::from_bytes(&[0x01, 0x00, b'a', 0x01, 0x00, b'b', 0x00, b'c'])?;
    // 2. `(Node, Leaf)` -> `VecCst`: `01 01 00 'a' 00 'b' 00 'c'`
    let vec_cst_tree = PivcoTree::from_bytes(&[0x01, 0x01, 0x00, b'a', 0x00, b'b', 0x00, b'c'])?;
    // 3. `(Node, Node)` -> `VecVecLeft` (`k_left >= k_right`) and `VecVecRight` (`k_left < k_right`)
    let vec_vec_tree = PivcoTree::from_bytes(&[
        0x01, 0x01, 0x00, b'a', 0x00, b'b', 0x01, 0x00, b'c', 0x00, b'd',
    ])?;

    let n = 515usize;
    let left_heavy: Vec<u8> = (0..n)
        .map(|i| match i % 5 {
            0 | 1 => b'a',
            2 => b'b',
            3 => b'c',
            _ => b'd',
        })
        .collect();
    let right_heavy: Vec<u8> = (0..n)
        .map(|i| match i % 5 {
            0 => b'a',
            1 => b'b',
            2 | 3 => b'c',
            _ => b'd',
        })
        .collect();
    let three_sym: Vec<u8> = (0..n)
        .map(|i| match i % 4 {
            0 | 1 => b'a',
            2 => b'b',
            _ => b'c',
        })
        .collect();

    // Also include a skewed input so rANS root bitmaps are exercised alongside raw bitmaps.
    let skewed_three: Vec<u8> = (0..2048)
        .map(|i| {
            if i % 20 == 7 {
                b'b'
            } else if i % 20 == 13 {
                b'c'
            } else {
                b'a'
            }
        })
        .collect();

    for (tree, single_block, multi_block) in [
        (
            &cst_vec_tree,
            &three_sym[..],
            [three_sym.as_slice(), three_sym.as_slice()].concat(),
        ),
        (
            &vec_cst_tree,
            &three_sym[..],
            [three_sym.as_slice(), three_sym.as_slice()].concat(),
        ),
        (
            &vec_vec_tree,
            &left_heavy[..],
            [left_heavy.as_slice(), left_heavy.as_slice()].concat(),
        ),
        (
            &vec_vec_tree,
            &right_heavy[..],
            [right_heavy.as_slice(), right_heavy.as_slice()].concat(),
        ),
        (
            &cst_vec_tree,
            &skewed_three[..],
            [skewed_three.as_slice(), skewed_three.as_slice()].concat(),
        ),
    ] {
        for pha in [false, true] {
            let mut enc = crate::ByteEncoder::new();
            let mut valid_wire = Vec::new();
            enc.encode_block(tree, single_block, pha, &mut valid_wire)?;

            let hdr_len = usize::from(u16::from_le_bytes([valid_wire[0], valid_wire[1]]));
            let b0 = (2 + hdr_len + 3) & !3;

            let opts = if pha {
                crate::ByteOptions::pha()
            } else {
                crate::ByteOptions::ph()
            }
            .with_block_size(single_block.len());
            let valid_container =
                crate::EncodedBytes::encode_with_tree(&multi_block, tree.clone(), opts)?
                    .to_bytes()?;

            // Corrupt 1: alter `n_right` in `node_headers` (`valid_wire[3..5]`) by +1 or -1 while
            // keeping `body` (whether `Raw` or valid `Rans`!) completely valid, so ONLY the
            // popcount vs `n_right` check can catch the lie.
            let orig_nr = u16::from_le_bytes([valid_wire[3], valid_wire[4]]);
            let bad_nr = if usize::from(orig_nr) < single_block.len() {
                orig_nr + 1
            } else {
                orig_nr - 1
            };
            let mut lying_hdr_wire = valid_wire.clone();
            lying_hdr_wire[3..5].copy_from_slice(&bad_nr.to_le_bytes());

            // Corrupt 2 & 3 (for Raw root bitmaps): flip 1 bit (`^= 0x01`, changing popcount by
            // +/-1), and overwrite the entire root bitmap in `body` with `0x00` (all zeros) or
            // `0xFF` (all ones) while `n_right` in `node_headers` is unchanged — exercising
            // out-of-bounds cursor clamping on hostile inputs!
            let root_bm_bytes = single_block.len().div_ceil(8);
            let is_raw_root = valid_wire[2] == crate::BitmapMarker::Raw.to_byte();

            crate::tests::with_each_simd_level(|| {
                let mut dec = crate::ByteDecoder::new();
                let mut exact_out = vec![0u8; single_block.len()];
                assert!(
                    dec.decode_block(tree, &lying_hdr_wire, single_block.len(), &mut exact_out)
                        .is_err()
                );
                assert!(
                    dec.decode_block_slice(tree, &lying_hdr_wire, single_block.len())
                        .is_err()
                );
                // Point access (`decode_symbol_at`) only ranks `0..pos` to stay O(depth) without
                // scanning the full bitmap; verify it never panics or reads out of bounds on a
                // lying `n_right`.
                let _ = crate::decode_symbol_at(tree, &lying_hdr_wire, single_block.len(), 0);

                // Also corrupt `n_right` of block 0 inside the 2-block container so
                // `decode_block_symbols_into` (padded `out`) and `evaluate_predicate` reject it!
                let pay_off = valid_container.len() - 2 * valid_wire.len();
                let mut lying_cont = valid_container.clone();
                lying_cont[pay_off + 3..pay_off + 5].copy_from_slice(&bad_nr.to_le_bytes());
                let mut cont_out = vec![0u8; multi_block.len()];
                assert!(dec.decompress_into(&lying_cont, &mut cont_out).is_err());
                let parsed_lying = crate::EncodedBytes::from_bytes(&lying_cont)?;
                assert!(
                    parsed_lying
                        .evaluate_predicate(crate::BytePredicate::Eq(b'c'))
                        .is_err()
                );

                if is_raw_root {
                    let mut one_bit = valid_wire.clone();
                    one_bit[b0] ^= 0x01;
                    assert!(
                        dec.decode_block(tree, &one_bit, single_block.len(), &mut exact_out)
                            .is_err()
                    );
                    assert!(
                        dec.decode_block_slice(tree, &one_bit, single_block.len())
                            .is_err()
                    );

                    if single_block.len() & 7 != 0 {
                        let mut dirty_tail = valid_wire.clone();
                        dirty_tail[b0 + root_bm_bytes - 1] |= 0x80;
                        assert!(
                            dec.decode_block(tree, &dirty_tail, single_block.len(), &mut exact_out)
                                .is_err()
                        );
                        assert!(
                            dec.decode_block_slice(tree, &dirty_tail, single_block.len())
                                .is_err()
                        );
                        assert!(
                            crate::decode_symbol_at(tree, &dirty_tail, single_block.len(), 0)
                                .is_err()
                        );
                        let mut dirty_cont = valid_container.clone();
                        dirty_cont[pay_off + b0 + root_bm_bytes - 1] |= 0x80;
                        assert!(crate::decompress_bytes(&dirty_cont).is_err());
                        assert!(dec.decompress_into(&dirty_cont, &mut cont_out).is_err());
                        let parsed_dirty = crate::EncodedBytes::from_bytes(&dirty_cont)?;
                        assert!(parsed_dirty.decode().is_err());
                        assert!(
                            parsed_dirty
                                .evaluate_predicate(crate::BytePredicate::Eq(b'c'))
                                .is_err()
                        );
                    }

                    for fill in [0x00u8, 0xFFu8] {
                        let mut hostile = valid_wire.clone();
                        hostile[b0..b0 + root_bm_bytes].fill(fill);
                        if single_block.len() & 7 != 0 {
                            hostile[b0 + root_bm_bytes - 1] &=
                                (1u8 << (single_block.len() & 7)) - 1;
                        }
                        assert!(
                            dec.decode_block(tree, &hostile, single_block.len(), &mut exact_out)
                                .is_err()
                        );
                        assert!(
                            dec.decode_block_slice(tree, &hostile, single_block.len())
                                .is_err()
                        );
                        // Point access does not popcount the full bitmap; verify it stays memory-safe.
                        let _ = crate::decode_symbol_at(tree, &hostile, single_block.len(), 0);

                        let mut bad_cont = valid_container.clone();
                        bad_cont[pay_off + b0..pay_off + b0 + root_bm_bytes]
                            .copy_from_slice(&hostile[b0..b0 + root_bm_bytes]);
                        assert!(dec.decompress_into(&bad_cont, &mut cont_out).is_err());
                        let parsed = crate::EncodedBytes::from_bytes(&bad_cont)?;
                        assert!(
                            parsed
                                .evaluate_predicate(crate::BytePredicate::Eq(b'c'))
                                .is_err()
                        );
                    }
                }
                Ok(())
            })?;
        }
    }
    Ok(())
}

#[test]
fn test_vertical_flat_subtrees_point_access_and_spine_across_all_depths() -> Result<()> {
    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0x5645_5254);
        // Exercise both Flat-root (`2..=7`) and Internal-with-Flat-child across `n512 + n128 + nat`.
        for depth in 2u8..=7 {
            let k = 1usize << depth;
            let mut tree_bytes = Vec::with_capacity(1 + k);
            tree_bytes.push(crate::TreeOpcode::Flat { depth }.to_byte());
            for i in 0..k {
                tree_bytes.push(((i * 3 + 17) & 0xFF) as u8);
            }
            let flat_tree = PivcoTree::from_bytes(&tree_bytes)?;
            let syms = flat_tree.rank_to_sym().to_vec();

            for len in [63usize, 128, 260, 512, 645, 1_190] {
                let input: Vec<u8> = (0..len).map(|_| syms[rng.random_range(0..k)]).collect();
                let enc = crate::EncodedBytes::encode_with_tree(
                    &input,
                    flat_tree.clone(),
                    crate::ByteOptions::ph().with_block_size(2_048),
                )?;
                assert_eq!(enc.decode()?, input, "depth={depth}, len={len}");
                for pos in [
                    0,
                    1,
                    len / 2,
                    len.saturating_sub(1),
                    127.min(len - 1),
                    511.min(len - 1),
                    512.min(len - 1),
                    640.min(len - 1),
                ] {
                    assert_eq!(
                        enc.get(pos)?,
                        input[pos],
                        "point access mismatch depth={depth}, len={len}, pos={pos}"
                    );
                }
                let target = syms[k / 2];
                let mask = enc.evaluate_predicate(crate::BytePredicate::Eq(target))?;
                for (i, &b) in input.iter().enumerate() {
                    let bit = (mask[i >> 3] >> (i & 7)) & 1 != 0;
                    assert_eq!(
                        bit,
                        b == target,
                        "pred Eq mismatch depth={depth}, len={len}, i={i}"
                    );
                }
            }
        }
        Ok(())
    })
}

#[test]
fn test_near_raw_blocks_bypass_without_losing_compressible_neighbors() -> Result<()> {
    with_each_simd_level(|| {
        // This valid canonical tree saves a little on a nearly uniform block, and much more
        // on its neighbor. Exercise the raw choice across an unaligned final block as well.
        let mut lens = [8; 256];
        lens[0] = 7;
        lens[254] = 9;
        lens[255] = 9;
        let tree = PivcoTree::from_code_lens(&lens, true)?;
        let block_len = 32_768;
        let make_block = |period: usize| {
            (0..block_len)
                .map(|i| if i % period == 0 { 0 } else { i as u8 })
                .collect::<Vec<_>>()
        };
        let near = make_block(8);
        let strong = make_block(4);
        let input = [&near[..], &strong[..], &near[..block_len - 3]].concat();
        let mut encoder = crate::ByteEncoder::new();
        let mut uncut_payload_len = 0;
        for (index, chunk) in input.chunks(block_len).enumerate() {
            let mut coded = Vec::new();
            encoder.encode_block(&tree, chunk, false, &mut coded)?;
            let raw_len = chunk.len().next_multiple_of(4);
            assert!(coded.len() < raw_len);
            if index == 1 {
                assert!(raw_len - coded.len() > raw_len / 64);
            } else {
                assert!(raw_len - coded.len() < raw_len / 64);
            }
            uncut_payload_len += coded.len();
        }
        let encoded = crate::EncodedBytes::encode_with_tree(
            &input,
            tree,
            ByteOptions::ph().with_block_size(block_len),
        )?;
        let view = encoded.as_view();
        assert!(view.block_is_raw(0));
        assert!(!view.block_is_raw(1));
        assert!(view.block_is_raw(2));
        assert!(encoded.payload().len() * 63 <= uncut_payload_len * 64);
        let wire = encoded.to_bytes()?;
        assert_eq!(crate::decompress_bytes(&wire)?, input);
        assert_eq!(crate::EncodedBytes::from_bytes(&wire)?.decode()?, input);
        let start = block_len - 17;
        let end = 2 * block_len + 19;
        assert_eq!(view.decode_range(start, end)?, input[start..end]);
        for position in [0, block_len - 1, block_len, 2 * block_len, input.len() - 1] {
            assert_eq!(view.get(position)?, input[position]);
        }
        let zeros = view.evaluate_predicate(crate::BytePredicate::Eq(0))?;
        for (i, &value) in input.iter().enumerate() {
            assert_eq!((zeros[i / 8] >> (i % 8)) & 1 != 0, value == 0);
        }
        Ok(())
    })
}

#[test]
fn test_raw_block_bypass_and_validation() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x5241_5742);
    // 1. Pure incompressible stream with an unaligned tail (`3 * 2048 + 333` bytes).
    let random_input: Vec<u8> = (0..6_477).map(|_| rng.random::<u8>()).collect();
    // 2. Mixed stream within a single segment: compressible block, random block, compressible tail.
    let mut mixed = Vec::with_capacity(5_001);
    mixed.extend((0..2_048).map(|i| if i % 4 == 0 { b'x' } else { b'a' }));
    mixed.extend((0..2_048).map(|_| rng.random::<u8>()));
    mixed.extend((0..905).map(|i| b'0' + (i % 4) as u8));

    for input in [&random_input, &mixed] {
        for opts in [
            crate::ByteOptions::ph().with_block_size(2_048),
            crate::ByteOptions::op_pha().with_block_size(2_048),
        ] {
            let wire = crate::compress_bytes(input, opts)?;
            let enc = crate::EncodedBytes::encode(input, opts)?;
            assert_eq!(enc.to_bytes()?, wire);
            assert_eq!(crate::decompress_bytes(&wire)?, *input);

            let mut into_buf = vec![0xAAu8; input.len()];
            assert_eq!(
                crate::decompress_bytes_into(&wire, &mut into_buf)?,
                input.len()
            );
            assert_eq!(into_buf, *input);

            let reloaded = crate::EncodedBytes::from_bytes(&wire)?;
            assert_eq!(reloaded, enc);
            assert_eq!(reloaded.decode()?, *input);
            assert_eq!(reloaded.decode_range(2_040, 4_105)?, &input[2_040..4_105]);

            for pos in [0, 1, 2_047, 2_048, 4_095, 4_096, input.len() - 1] {
                assert_eq!(reloaded.get(pos)?, input[pos], "get({pos}) mismatch");
            }

            for target in [0u8, b'a', 128, 255] {
                let eq = reloaded.evaluate_predicate(crate::BytePredicate::Eq(target))?;
                let ne = reloaded.evaluate_predicate(crate::BytePredicate::NotEq(target))?;
                for (i, &b) in input.iter().enumerate() {
                    assert_eq!(((eq[i >> 3] >> (i & 7)) & 1) != 0, b == target);
                    assert_eq!(((ne[i >> 3] >> (i & 7)) & 1) != 0, b != target);
                }
                if reloaded.tree().is_order_preserving() {
                    for (pred, check) in [
                        (
                            crate::BytePredicate::Lt(target),
                            (|b: u8, t: u8| b < t) as fn(u8, u8) -> bool,
                        ),
                        (crate::BytePredicate::Lte(target), |b, t| b <= t),
                        (crate::BytePredicate::Gt(target), |b, t| b > t),
                        (crate::BytePredicate::Gte(target), |b, t| b >= t),
                    ] {
                        let m = reloaded.evaluate_predicate(pred)?;
                        for (i, &b) in input.iter().enumerate() {
                            assert_eq!(((m[i >> 3] >> (i & 7)) & 1) != 0, check(b, target));
                        }
                    }
                }
            }
        }
    }

    // 3. Reject corrupted raw-block offset flags, lengths, and non-zero trailing pad bytes.
    let opts = crate::ByteOptions::ph().with_block_size(2_048);
    let good = crate::compress_bytes(&random_input, opts)?;
    let hdr = crate::ContainerHeader::parse(&good)?;
    let offsets_pos = crate::ContainerHeader::BYTES + usize::from(hdr.tree_len);

    // Setting `RAW_BLOCK_BIT` on `offsets[0]` must fail.
    let mut bad_off0 = good.clone();
    bad_off0[offsets_pos + 3] |= 0x80;
    assert!(crate::decompress_bytes(&bad_off0).is_err());
    assert!(crate::EncodedBytes::from_bytes(&bad_off0).is_err());

    // Non-zero pad byte in the 3-byte-padded final raw block (`6477 % 4 == 1`, so 3 pad bytes).
    let mut bad_pad = good.clone();
    let last = bad_pad.len() - 1;
    bad_pad[last] = 1;
    assert!(crate::decompress_bytes(&bad_pad).is_err());
    assert!(crate::EncodedBytes::from_bytes(&bad_pad).is_err());

    // Shrinking a raw block's span by 4 bytes while keeping `RAW_BLOCK_BIT` must fail.
    let mut bad_span = good.clone();
    let num_blocks = random_input.len().div_ceil(2_048);
    let last_entry_pos = offsets_pos + 4 * num_blocks;
    let prev_entry = u32::from_le_bytes(
        bad_span[last_entry_pos..last_entry_pos + 4]
            .try_into()
            .unwrap_or([0; 4]),
    );
    let shrunk = ((prev_entry & 0x7FFF_FFFF) - 4) | 0x8000_0000;
    bad_span[last_entry_pos..last_entry_pos + 4].copy_from_slice(&shrunk.to_le_bytes());
    bad_span.truncate(bad_span.len() - 4);
    assert!(crate::decompress_bytes(&bad_span).is_err());
    assert!(crate::EncodedBytes::from_bytes(&bad_span).is_err());

    Ok(())
}

#[test]
fn test_default_128kib_segments_and_segment0_tree_isolation() -> Result<()> {
    assert_eq!(
        crate::bytes::DEFAULT_SEGMENT_BLOCKS * crate::DEFAULT_BYTE_BLOCK_SIZE,
        131_072
    );

    // 128 KiB of skewed ASCII text followed by 384 KiB of uniform random bytes (`mozilla`-like):
    // Segment 0 must get a fast narrow-alphabet tree rather than a polluted 256-symbol tree.
    let mut rng = StdRng::seed_from_u64(0x4D4F_5A49);
    let mut data = Vec::with_capacity(512 * 1024);
    for _ in 0..(128 * 1024) {
        data.push(b"etaoin shrdlu\n"[rng.random_range(0..14)]);
    }
    for _ in 0..(384 * 1024) {
        data.push(rng.random::<u8>());
    }

    let enc = crate::EncodedBytes::encode(&data, crate::ByteOptions::ph())?;
    assert!(enc.trees().len() >= 2);
    assert_eq!(enc.trees()[0].rank_to_sym().len(), 14);
    assert_eq!(enc.decode()?, data);
    Ok(())
}

#[test]
fn test_fused_3leaf_cst_cstcst_and_cstcst_leaf_roundtrip() -> Result<()> {
    // Construct explicit `(Leaf(10), CstCst(20, 30))` and `(CstCst(10, 20), Leaf(30))` trees,
    // plus nested trees containing both, and verify round-trip across Raw, AllZero/AllOne,
    // Sparse, and rANS child bitmaps at boundary and odd lengths under all SIMD levels.
    let tree_right = PivcoTree::from_bytes(&[0x01, 0x00, 10, 0x01, 0x00, 20, 0x00, 30])?;
    let tree_left = PivcoTree::from_bytes(&[0x01, 0x01, 0x00, 10, 0x00, 20, 0x00, 30])?;
    let tree_nested = PivcoTree::from_bytes(&[
        0x01, // root Internal
        0x01, 0x00, 10, 0x01, 0x00, 20, 0x00, 30, // left: (Leaf(10), CstCst(20, 30))
        0x01, 0x01, 0x00, 40, 0x00, 50, 0x00, 60, // right: (CstCst(40, 50), Leaf(60))
    ])?;

    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0x33_4C_45_41_46);
        let mut enc = crate::ByteEncoder::new();
        let mut dec = crate::ByteDecoder::new();

        for tree in [&tree_right, &tree_left] {
            for &len in &[1usize, 7, 8, 15, 16, 63, 64, 127, 128, 255, 513, 2048, 2500] {
                // Balanced (Raw), child-uniform (AllZero/AllOne), child-skewed (Sparse/Rans).
                for dist in 0..4 {
                    let input: Vec<u8> = (0..len)
                        .map(|i| match dist {
                            0 => [10u8, 20, 30][rng.random_range(0..3)],
                            1 => {
                                if i % 2 == 0 {
                                    10
                                } else {
                                    20
                                }
                            }
                            2 => {
                                if i % 2 == 0 {
                                    20
                                } else {
                                    30
                                }
                            }
                            _ => {
                                let r = rng.random_range(0..100);
                                if r < 50 {
                                    10
                                } else if r < 97 {
                                    20
                                } else {
                                    30
                                }
                            }
                        })
                        .collect();
                    for pha in [false, true] {
                        let mut wire = Vec::new();
                        enc.encode_block(tree, &input, pha, &mut wire)?;
                        let mut out = vec![0xCCu8; len];
                        dec.decode_block(tree, &wire, len, &mut out)?;
                        assert_eq!(out, input, "len={len} dist={dist} pha={pha}");
                        assert_eq!(dec.decode_block_slice(tree, &wire, len)?, &input[..]);
                    }
                }
            }
        }

        // Verify corrupt parent popcount / dirty tail bits are rejected on fused 3-leaf paths too.
        // With `len = 130`, `tree_right` child has `86` bits (`86 % 8 == 6`) and `tree_left` child
        // has `87` bits (`87 % 8 == 7`), so `0x80` on the last child byte is a dirty tail bit on both!
        let sample: Vec<u8> = (0..130).map(|i| [10u8, 20, 30][i % 3]).collect();
        for tree in [&tree_right, &tree_left] {
            let mut wire = Vec::new();
            enc.encode_block(tree, &sample, false, &mut wire)?;
            // Flip bit 0 of parent raw bitmap in `body` (corrupting parent popcount vs `n_right`).
            let hdr_len = usize::from(u16::from_le_bytes([wire[0], wire[1]]));
            let b0 = (2 + hdr_len + 3) & !3;
            let mut bad_pop = wire.clone();
            bad_pop[b0] ^= 1;
            let mut out = vec![0u8; sample.len()];
            assert!(
                dec.decode_block(tree, &bad_pop, sample.len(), &mut out)
                    .is_err()
            );
            assert!(
                dec.decode_block_slice(tree, &bad_pop, sample.len())
                    .is_err()
            );
            // Dirty unused high bit of child raw bitmap in `body`.
            let parent_bytes = sample.len().div_ceil(8);
            let mut bad_child_tail = wire.clone();
            let last_child = b0 + parent_bytes + (87usize).div_ceil(8) - 1;
            bad_child_tail[last_child] |= 0x80;
            assert!(
                dec.decode_block(tree, &bad_child_tail, sample.len(), &mut out)
                    .is_err()
            );
            assert!(
                dec.decode_block_slice(tree, &bad_child_tail, sample.len())
                    .is_err()
            );
        }

        // Multi-block container round-trip with nested 3-leaf subtrees on both sides.
        let syms = [10u8, 20, 30, 40, 50, 60];
        let nested_in: Vec<u8> = (0..6_000)
            .map(|_| syms[rng.random_range(0..syms.len())])
            .collect();
        for pha in [false, true] {
            let opts = if pha {
                crate::ByteOptions::pha()
            } else {
                crate::ByteOptions::ph()
            }
            .with_block_size(1_500);
            let eb = crate::EncodedBytes::encode_with_tree(&nested_in, tree_nested.clone(), opts)?;
            let container = eb.to_bytes()?;
            let mut out = vec![0u8; nested_in.len()];
            crate::decompress_bytes_into(&container, &mut out)?;
            assert_eq!(out, nested_in);
        }
        Ok(())
    })
}

#[test]
fn test_sampled_segments_unseen_symbols_and_direct_dst_header_shifts() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x5A4D_B10C);

    // 1. Near-constant 262 KiB input (`SingleLeaf` sample) with singleton rare bytes injected in
    //    late blocks outside the sampled windows, tested at unaligned `out` entry offsets `0..=3`.
    let mut near_const = vec![b'x'; 262_144];
    near_const[77_777] = 0x00;
    near_const[211_111] = 0xFF;

    // 2. Multi-segment 300 KiB ASCII input (`max_sym < 128`) with rare high bytes (`0xFE`, `0x80`)
    //    and a localized >1/256 burst in Segment 1 triggering exact segment fallback.
    let mut ascii_plus: Vec<u8> = (0..300_000)
        .map(|_| b"etaoin shrdlu cmfwyp\n"[rng.random_range(0..21)])
        .collect();
    ascii_plus[51_333] = 0xFE;
    ascii_plus[99_991] = 0x80;
    for b in &mut ascii_plus[180_000..181_200] {
        *b = 0xD5;
    }

    // 3. Skewed `both_leaves` block exercising `actual_b0 > b0_pred` (`SparseOnes` / `Rans` on a
    //    2-leaf root or child adds `+2` header bytes over `Raw`) and `actual_b0 < b0_pred`
    //    (`AllZero` / `AllOne` drops `-2` header bytes vs `Raw`), at every `out` alignment `0..4`.
    let mut hdr_shift_data = Vec::with_capacity(65_536);
    // Block 0 (16 KiB): 3 symbols `{1, 2, 3}` where `{2, 3}` is `both_leaves` and `3` occurs 5 times (`SparseOnes` -> `actual_b0 > b0_pred`).
    for i in 0..16_384usize {
        let sym = if i < 5 {
            3u8
        } else if i % 2 == 0 {
            1u8
        } else {
            2u8
        };
        hdr_shift_data.push(sym);
    }
    // Block 1 (16 KiB): only symbol `1` (`AllZero` at internal nodes -> `actual_b0 < b0_pred`).
    hdr_shift_data.extend(core::iter::repeat_n(1u8, 16_384));
    // Block 2..4 (32 KiB): balanced `{1, 2, 3, 4}` (`Raw` -> `actual_b0 == b0_pred`).
    for i in 0..32_768usize {
        hdr_shift_data.push(((i % 4) + 1) as u8);
    }

    super::with_each_simd_level(|| {
        for input in [&near_const, &ascii_plus, &hdr_shift_data] {
            for opts in [crate::ByteOptions::ph(), crate::ByteOptions::pha()]
                .into_iter()
                .flat_map(|opts| [opts, opts.with_sampled_histograms(true)])
            {
                for prefix_len in 0..4usize {
                    let prefix = vec![0xA5u8; prefix_len];
                    let mut out = prefix.clone();
                    crate::compress_bytes_into(input, opts, &mut out)?;
                    assert_eq!(&out[..prefix_len], &prefix[..]);
                    let decoded = crate::decompress_bytes(&out[prefix_len..])?;
                    assert_eq!(decoded, *input);
                }
                let eb = crate::EncodedBytes::encode(input, opts)?;
                assert_eq!(eb.decode()?, *input);
            }
        }
        Ok(())
    })
}

#[test]
fn test_raw_quad_all_shapes_point_access_predicates_and_corruptions() -> Result<()> {
    let mut c4 = [0u64; 256];
    for (s, w) in [(10u8, 260), (20, 250), (30, 250), (40, 240)] {
        c4[usize::from(s)] = w;
    }
    let tree_0vec = PivcoTree::from_histogram(&c4, PivcoTreeMode::OrderPreserving, false);

    let mut c5 = [0u64; 256];
    for (s, w) in [(10u8, 250), (20, 250), (30, 250), (40, 130), (50, 120)] {
        c5[usize::from(s)] = w;
    }
    let tree_1vec = PivcoTree::from_histogram(&c5, PivcoTreeMode::OrderPreserving, false);

    // Shape B (`2` non-leaf, 1 in L and 1 in R): weights `[125, 125, 250, 250, 125, 125]`
    // -> code lengths `[3, 3, 2, 2, 3, 3]` -> L = (Node(2), Leaf), R = (Leaf, Node(2))!
    let mut c6 = [0u64; 256];
    for (s, w) in [
        (10u8, 125),
        (20, 125),
        (30, 250),
        (40, 250),
        (50, 125),
        (60, 125),
    ] {
        c6[usize::from(s)] = w;
    }
    let tree_2vec = PivcoTree::from_histogram(&c6, PivcoTreeMode::OrderPreserving, false);

    // 8-symbol height-3 non-flat tree (`4` non-leaf grandchildren at root) for hand-crafted `vec_mask = 0x0F`.
    let mut c8 = [0u64; 256];
    for s in [10u8, 20, 30, 40, 50, 60, 70, 80] {
        c8[usize::from(s)] = 125;
    }
    let tree_4vec = PivcoTree::from_histogram(&c8, PivcoTreeMode::OrderPreserving, false);

    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0x0505_4444);
        let mut enc = crate::ByteEncoder::new();
        let mut dec = crate::ByteDecoder::new();

        for (tree, syms) in [
            (&tree_0vec, &[10u8, 20, 30, 40][..]),
            (&tree_1vec, &[10u8, 20, 30, 40, 50][..]),
            (&tree_2vec, &[10u8, 20, 30, 40, 50, 60][..]),
        ] {
            for len in [128usize, 129, 135, 191, 256, 515, 2_053] {
                let input: Vec<u8> = (0..len)
                    .map(|i| {
                        if i < syms.len() {
                            syms[i]
                        } else {
                            syms[rng.random_range(0..syms.len())]
                        }
                    })
                    .collect();
                for pha in [false, true] {
                    let mut wire = Vec::new();
                    enc.encode_block(tree, &input, pha, &mut wire)?;
                    if !pha {
                        assert_eq!(
                            wire[2],
                            crate::wire::BitmapMarker::RawQuad.to_byte(),
                            "expected RawQuad root marker for len={len} syms={}",
                            syms.len()
                        );
                    }
                    let mut out = vec![0xAAu8; len];
                    dec.decode_block(tree, &wire, len, &mut out)?;
                    assert_eq!(out, input);
                    assert_eq!(dec.decode_block_slice(tree, &wire, len)?, &input[..]);

                    // Full container + point access + range decode + order-preserving predicates!
                    let mut opts = if pha {
                        crate::ByteOptions::op_pha()
                    } else {
                        crate::ByteOptions::ph()
                    }
                    .with_block_size(256);
                    opts.allow_flat = false;
                    let eb = crate::EncodedBytes::encode_with_tree(&input, tree.clone(), opts)?;
                    assert_eq!(eb.decode()?, input);
                    for idx in [0usize, 1, len / 2, len - 1] {
                        assert_eq!(eb.get(idx)?, input[idx]);
                    }
                    let mid = len / 3;
                    assert_eq!(eb.decode_range(mid, len - 1)?, &input[mid..len - 1]);
                    if eb.tree().is_order_preserving() {
                        for &target in syms {
                            for pred in [
                                crate::BytePredicate::Eq(target),
                                crate::BytePredicate::NotEq(target),
                                crate::BytePredicate::Lt(target),
                                crate::BytePredicate::Lte(target),
                                crate::BytePredicate::Gt(target),
                                crate::BytePredicate::Gte(target),
                            ] {
                                let mask = eb.evaluate_predicate(pred)?;
                                for (i, &b) in input.iter().enumerate() {
                                    let bit = (mask[i >> 3] >> (i & 7)) & 1 != 0;
                                    let exp = match pred {
                                        crate::BytePredicate::Eq(v) => b == v,
                                        crate::BytePredicate::NotEq(v) => b != v,
                                        crate::BytePredicate::Lt(v) => b < v,
                                        crate::BytePredicate::Lte(v) => b <= v,
                                        crate::BytePredicate::Gt(v) => b > v,
                                        crate::BytePredicate::Gte(v) => b >= v,
                                    };
                                    assert_eq!(bit, exp, "pred {pred:?} at {i}");
                                }
                            }
                        }
                    }
                }
            }
        }

        // Hand-craft a valid `RawQuad` (`0x05`) root block on `tree_4vec` (`vec_mask == 0x0F`,
        // all 4 grandchildren `Internal(Leaf, Leaf)`), plus corruptions!
        let syms8 = [10u8, 20, 30, 40, 50, 60, 70, 80];
        let n = 263usize; // non-byte-aligned (`263 % 8 == 7`) to test tail-bit validation on both planes!
        let input8: Vec<u8> = (0..n).map(|i| syms8[(i * 7 + 3) & 7]).collect();
        let nbytes = n.div_ceil(8);
        let mut p0 = vec![0u8; nbytes];
        let mut p1 = vec![0u8; nbytes];
        let mut q_streams: [Vec<u8>; 4] = Default::default();
        for (i, &sym) in input8.iter().enumerate() {
            let r = tree_4vec.sym_to_rank[usize::from(sym)];
            let q = usize::from(r >> 1);
            if (q & 2) != 0 {
                p0[i >> 3] |= 1u8 << (i & 7);
            }
            if (q & 1) != 0 {
                p1[i >> 3] |= 1u8 << (i & 7);
            }
            q_streams[q].push(r & 1);
        }
        let mut hdr = Vec::new();
        let mut body = Vec::new();
        hdr.push(crate::wire::BitmapMarker::RawQuad.to_byte());
        hdr.extend_from_slice(&(q_streams[1].len() as u16).to_le_bytes());
        hdr.extend_from_slice(&(q_streams[2].len() as u16).to_le_bytes());
        hdr.extend_from_slice(&(q_streams[3].len() as u16).to_le_bytes());
        body.extend_from_slice(&p0);
        body.extend_from_slice(&p1);
        for q in 0..4 {
            hdr.push(crate::wire::BitmapMarker::Raw.to_byte());
            let mut cbm = vec![0u8; q_streams[q].len().div_ceil(8)];
            for (j, &bit) in q_streams[q].iter().enumerate() {
                cbm[j >> 3] |= bit << (j & 7);
            }
            body.extend_from_slice(&cbm);
        }
        let mut quad4_wire = Vec::new();
        quad4_wire.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
        quad4_wire.extend_from_slice(&hdr);
        while !quad4_wire.len().is_multiple_of(4) {
            quad4_wire.push(0);
        }
        let b0 = quad4_wire.len();
        quad4_wire.extend_from_slice(&body);
        while !quad4_wire.len().is_multiple_of(4) {
            quad4_wire.push(0);
        }

        let mut out8 = vec![0u8; n];
        dec.decode_block(&tree_4vec, &quad4_wire, n, &mut out8)?;
        assert_eq!(out8, input8);
        assert_eq!(
            dec.decode_block_slice(&tree_4vec, &quad4_wire, n)?,
            &input8[..]
        );

        // Hostile / corrupt `RawQuad` mutations must ALL return `Err`, never panic or misdecode:
        let mut bad_sum = quad4_wire.clone();
        bad_sum[3..5].copy_from_slice(&(n as u16).to_le_bytes());
        assert!(
            dec.decode_block(&tree_4vec, &bad_sum, n, &mut out8)
                .is_err()
        );
        assert!(dec.decode_block_slice(&tree_4vec, &bad_sum, n).is_err());

        let mut bad_p0 = quad4_wire.clone();
        bad_p0[b0] ^= 1;
        assert!(dec.decode_block(&tree_4vec, &bad_p0, n, &mut out8).is_err());
        assert!(dec.decode_block_slice(&tree_4vec, &bad_p0, n).is_err());

        let mut bad_p1 = quad4_wire.clone();
        bad_p1[b0 + nbytes] ^= 1;
        assert!(dec.decode_block(&tree_4vec, &bad_p1, n, &mut out8).is_err());
        assert!(dec.decode_block_slice(&tree_4vec, &bad_p1, n).is_err());

        let mut dirty_p0 = quad4_wire.clone();
        dirty_p0[b0 + nbytes - 1] |= 0x80;
        assert!(
            dec.decode_block(&tree_4vec, &dirty_p0, n, &mut out8)
                .is_err()
        );
        assert!(dec.decode_block_slice(&tree_4vec, &dirty_p0, n).is_err());

        let mut dirty_p1 = quad4_wire.clone();
        dirty_p1[b0 + 2 * nbytes - 1] |= 0x80;
        assert!(
            dec.decode_block(&tree_4vec, &dirty_p1, n, &mut out8)
                .is_err()
        );
        assert!(dec.decode_block_slice(&tree_4vec, &dirty_p1, n).is_err());

        let mut c2_hist = [0u64; 256];
        c2_hist[1] = 100;
        c2_hist[2] = 100;
        let leaf_root_tree = PivcoTree::from_histogram(&c2_hist, PivcoTreeMode::Huffman, false);
        assert!(
            dec.decode_block(&leaf_root_tree, &quad4_wire, n, &mut out8)
                .is_err()
        );
        assert!(
            dec.decode_block_slice(&leaf_root_tree, &quad4_wire, n)
                .is_err()
        );

        Ok(())
    })
}

#[test]
fn test_large_raw_only_metadata_compaction() -> Result<()> {
    let mut small = Vec::new();
    for value in 0u8..200 {
        small.extend(core::iter::repeat_n(value, 1 + usize::from(value % 3)));
    }
    small.push(73);
    let mut segmented = Vec::new();
    for segment in 0u8..64 {
        for _ in 0..512 {
            segmented.extend_from_slice(&[segment * 3, segment * 3 + 1, segment * 3 + 2]);
        }
    }
    segmented.pop(); // Final block has two bytes and two padding bytes.
    let mut canonical_segmented = Vec::new();
    for segment in 0u8..128 {
        for _ in 0..512 {
            canonical_segmented.extend_from_slice(&[segment * 2, segment * 2 + 1, segment * 2]);
        }
    }
    canonical_segmented.pop();
    for (input, block_size, segment_blocks, canonical) in [
        (&small, 1, 0, false),
        (&small, 3, 0, false),
        (&segmented, 3, 512, false),
        (&canonical_segmented, 3, 512, true),
    ] {
        for pha in [false, true] {
            let opts = ByteOptions::ph()
                .with_tree_mode(PivcoTreeMode::OrderPreserving)
                .with_block_size(block_size)
                .with_segment_blocks(segment_blocks)
                .with_pha(pha);
            let mut counts = [0u64; 256];
            for &value in input {
                counts[usize::from(value)] += 1;
            }
            let supplied = PivcoTree::from_histogram(&counts, PivcoTreeMode::OrderPreserving, true);
            if canonical {
                assert_eq!(supplied.serialized_len(), 129);
            } else {
                assert!(supplied.serialized_len() > 129);
            }
            let custom = EncodedBytes::encode_with_tree(input, supplied.clone(), opts)?;
            assert_eq!(custom.tree().to_bytes(), supplied.to_bytes());
            assert!(
                custom
                    .block_offsets()
                    .skip(1)
                    .all(|offset| offset & (1 << 31) != 0)
            );
            let owned = EncodedBytes::encode(input, opts)?;
            let wire = crate::compress_bytes(input, opts)?;
            assert_eq!(owned.to_bytes()?, wire);
            assert_eq!(owned.tree().to_bytes(), [0, input[0]]);
            assert_eq!(owned.block_trees_le(), [] as [u8; 0]);
            let header = crate::ContainerHeader::parse(&wire)?;
            assert_eq!(header.tree_len, 2);
            assert_eq!(header.features, crate::FormatFeatures::NONE);
            assert_eq!(owned.payload(), custom.payload());
            assert_eq!(owned.block_offsets_le(), custom.block_offsets_le());
            assert!(wire.len() < custom.to_bytes()?.len());
            assert_eq!(crate::decompress_bytes(&wire)?, *input);
            let mut output = vec![0u8; input.len()];
            crate::decompress_bytes_into(&wire, &mut output)?;
            assert_eq!(output, *input);
            let mut decoder = ByteDecoder::new();
            decoder.decompress_into(&wire, &mut output)?;
            assert_eq!(output, *input);
            let loaded = EncodedBytes::from_bytes(&wire)?;
            assert_eq!(loaded.decode()?, *input);
            assert_eq!(
                loaded.decode_range(1, input.len() - 1)?,
                input[1..input.len() - 1]
            );
            for index in [0, 1, input.len() / 2, input.len() - 1] {
                assert_eq!(loaded.get(index)?, input[index]);
            }
            for target in [0u8, 73, 199, 255] {
                for (pred, check) in [
                    (
                        BytePredicate::Eq(target),
                        (|b: u8, t: u8| b == t) as fn(u8, u8) -> bool,
                    ),
                    (BytePredicate::NotEq(target), |b, t| b != t),
                    (BytePredicate::Lt(target), |b, t| b < t),
                    (BytePredicate::Lte(target), |b, t| b <= t),
                    (BytePredicate::Gt(target), |b, t| b > t),
                    (BytePredicate::Gte(target), |b, t| b >= t),
                ] {
                    let bits = loaded.evaluate_predicate(pred)?;
                    for (i, &value) in input.iter().enumerate() {
                        assert_eq!((bits[i / 8] >> (i % 8)) & 1 != 0, check(value, target));
                    }
                }
            }
            let mut appended = vec![0xA7; 13];
            let mut encoder = ByteEncoder::new();
            encoder.compress_into(input, opts, &mut appended)?;
            assert_eq!(&appended[..13], &[0xA7; 13]);
            assert_eq!(&appended[13..], wire);
            appended.truncate(13);
            encoder.compress_into(b"QQQQQQQQ", opts, &mut appended)?;
            assert_eq!(crate::decompress_bytes(&appended[13..])?, b"QQQQQQQQ");
        }
    }
    Ok(())
}

#[test]
fn test_sparse_constant_majority_with_vector_child() -> crate::Result<()> {
    with_each_simd_level(|| {
        for (wire, majority) in [
            (&[1, 0, 0, 1, 0, 1, 0, 2][..], 0u8),
            (&[1, 1, 0, 1, 0, 2, 0, 0][..], 0),
            (&[1, 0, 0, 2, 1, 2, 3, 4][..], 0),
            (&[1, 2, 1, 2, 3, 4, 0, 0][..], 0),
            (&[1, 0, 99, 1, 0, 0, 1, 0, 1, 0, 2][..], 0),
        ] {
            let tree = crate::PivcoTree::from_bytes(wire)?;
            let nested = wire.len() > 8;
            for n in [128usize, 129, 512, 32768, 32769] {
                for minor in [2usize, 3, 7, 32, 64, 65] {
                    for colors in [1usize, 2] {
                        let mut input = alloc::vec![majority;n];
                        if nested {
                            for i in (0..n).step_by(4) {
                                input[i] = 99;
                            }
                        }
                        for i in 0..minor {
                            input[i * (n - 1) / (minor - 1)] = 1 + (i % colors) as u8;
                        }
                        let encoded = crate::EncodedBytes::encode_with_tree(
                            &input,
                            tree.clone(),
                            crate::ByteOptions::pha(),
                        )?;
                        assert_eq!(encoded.decode()?, input);
                        let mut guarded = alloc::vec![0xA5;n+2];
                        encoded.decode_into(&mut guarded[1..=n])?;
                        assert_eq!(&guarded[1..=n], &input);
                        assert_eq!(guarded[0], 0xA5);
                        assert_eq!(guarded[n + 1], 0xA5);
                        if n == 512 && minor == 2 && colors == 2 && !nested {
                            let mut block = Vec::new();
                            ByteEncoder::new().encode_block(&tree, &input, true, &mut block)?;
                            assert!(matches!(block[2], 3 | 4));
                            let header = usize::from(u16::from_le_bytes([block[0], block[1]]));
                            let body = (2 + header + 3) & !3;
                            for mutation in 0..3 {
                                let mut bad = block.clone();
                                match mutation {
                                    0 => bad[body..body + 2]
                                        .copy_from_slice(&(n as u16).to_le_bytes()),
                                    1 => bad.copy_within(body..body + 2, body + 2),
                                    _ => {
                                        bad.swap(body, body + 2);
                                        bad.swap(body + 1, body + 3);
                                    }
                                }
                                guarded.fill(0xA5);
                                assert!(
                                    crate::ByteDecoder::new()
                                        .decode_block(&tree, &bad, n, &mut guarded[1..=n])
                                        .is_err()
                                );
                                assert!(guarded.iter().all(|&b| b == 0xA5));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    })
}

#[test]
fn test_leaf_child_compaction_matches_scalar_and_wire() -> crate::Result<()> {
    super::with_each_simd_level(|| {
        let mut exercised = false;
        for high in [15usize, 63, 255] {
            for alphabet in [3usize, 5, 9] {
                let syms: Vec<u8> = (0..alphabet)
                    .map(|i| (i * high / (alphabet - 1)) as u8)
                    .collect();
                for dominant in [0, alphabet - 1] {
                    let mut counts = [0u64; 256];
                    for &s in &syms {
                        counts[usize::from(s)] = 1;
                    }
                    counts[usize::from(syms[dominant])] = 1_000_000;
                    for flat in [false, true] {
                        let tree = crate::PivcoTree::from_histogram(
                            &counts,
                            crate::PivcoTreeMode::OrderPreserving,
                            flat,
                        );
                        let crate::tree::PivcoNode::Internal {
                            pivot_rank,
                            left_child,
                            right_child,
                            ..
                        } = tree.nodes[0]
                        else {
                            panic!("expected root split")
                        };
                        let left = match (left_child, right_child) {
                            (crate::tree::ChildSpec::Node(_), crate::tree::ChildSpec::Leaf(_)) => {
                                true
                            }
                            (crate::tree::ChildSpec::Leaf(_), crate::tree::ChildSpec::Node(_)) => {
                                false
                            }
                            _ => panic!("expected one live child"),
                        };
                        for n in [
                            1usize, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 257,
                            511, 512, 1023, 2048, 8191, 32768,
                        ] {
                            let src: Vec<u8> = (0..n)
                                .map(|i| {
                                    syms[if (i / 64) % 3 == 0 {
                                        dominant
                                    } else {
                                        (i * 7 + i / 3) % alphabet
                                    }]
                                })
                                .collect();
                            let leaf = if left {
                                match right_child {
                                    crate::tree::ChildSpec::Leaf(s) => s,
                                    crate::tree::ChildSpec::Node(_) => unreachable!(),
                                }
                            } else {
                                match left_child {
                                    crate::tree::ChildSpec::Leaf(s) => s,
                                    crate::tree::ChildSpec::Node(_) => unreachable!(),
                                }
                            };
                            let mut bm = vec![0x5E; n.div_ceil(8) + 16];
                            let mut ranks = vec![0xCD; n + crate::simd::PARTITION_SLACK + 16];
                            let mut expected_bm = vec![0u8; n.div_ceil(8)];
                            let mut child = Vec::new();
                            let mut right = 0;
                            for (i, &b) in src.iter().enumerate() {
                                let rank = tree.sym_to_rank[usize::from(b)];
                                let r = rank >= pivot_rank;
                                right += usize::from(r);
                                expected_bm[i / 8] |= u8::from(r) << (i & 7);
                                if r != left {
                                    child.push(b);
                                }
                            }
                            let got = crate::simd::partition_leaf_child(
                                &src,
                                leaf,
                                &mut bm[..n.div_ceil(8)],
                                &mut ranks[..n + crate::simd::PARTITION_SLACK],
                                left,
                            );
                            if let Some(k) = got {
                                exercised = true;
                                assert_eq!(k, right);
                                assert_eq!(&bm[..n.div_ceil(8)], &expected_bm);
                                assert_eq!(&ranks[..child.len()], &child);
                            } else {
                                assert!(bm.iter().all(|&b| b == 0x5E));
                                assert!(ranks.iter().all(|&b| b == 0xCD));
                            }
                            assert!(bm[n.div_ceil(8)..].iter().all(|&b| b == 0x5E));
                            assert!(
                                ranks[n + crate::simd::PARTITION_SLACK..]
                                    .iter()
                                    .all(|&b| b == 0xCD)
                            );
                            for pha in [false, true] {
                                let mut reference = vec![0xA5, 0xC3, 0x73];
                                crate::ByteEncoder::new().encode_block(
                                    &tree,
                                    &src,
                                    pha,
                                    &mut reference,
                                )?;
                                let mut out = vec![0xA5, 0xC3, 0x73];
                                let mut scratch = vec![0; n + crate::simd::PARTITION_SLACK];
                                let mut alt = vec![0; 2 * (n + crate::simd::PARTITION_SLACK)];
                                let mut bitmap = vec![0; 2 * n.div_ceil(8)];
                                let mut rans = Vec::new();
                                let mut hdr = Vec::new();
                                let fused = crate::codec::encode_block_symbols_one_child(
                                    &tree,
                                    &src,
                                    &mut scratch,
                                    pha,
                                    &mut bitmap,
                                    &mut rans,
                                    &mut alt,
                                    &mut hdr,
                                    &mut out,
                                )?;
                                if fused {
                                    assert_eq!(
                                        out, reference,
                                        "n={n} alphabet={alphabet} high={high} dominant={dominant} flat={flat} pha={pha}"
                                    );
                                } else {
                                    assert_eq!(out, vec![0xA5, 0xC3, 0x73]);
                                }
                            }
                        }
                    }
                }
            }
        }
        #[cfg(all(target_arch = "x86_64", feature = "std"))]
        if crate::simd::test_only::has_avx2() {
            assert!(exercised);
        }
        let _ = exercised;
        Ok(())
    })
}

#[test]
fn test_leaf_child_nonextreme_huffman_and_full_alphabet() -> crate::Result<()> {
    super::with_each_simd_level(|| {
        for full_alphabet in [false, true] {
            for flat in [false, true] {
                let mut counts = [0u64; 256];
                if full_alphabet {
                    counts.fill(1);
                } else {
                    counts[0] = 1;
                    counts[128] = 1;
                    counts[255] = 1;
                }
                counts[128] = 1_000_000;
                let tree =
                    crate::PivcoTree::from_histogram(&counts, crate::PivcoTreeMode::Huffman, flat);
                let crate::tree::PivcoNode::Internal {
                    left_child,
                    right_child,
                    ..
                } = tree.nodes[0]
                else {
                    panic!("expected split")
                };
                assert!(matches!(
                    (left_child, right_child),
                    (
                        crate::tree::ChildSpec::Leaf(128),
                        crate::tree::ChildSpec::Node(_)
                    ) | (
                        crate::tree::ChildSpec::Node(_),
                        crate::tree::ChildSpec::Leaf(128)
                    )
                ));
                for n in [1usize, 31, 32, 33, 63, 64, 65, 257, 32768] {
                    let input: Vec<u8> = (0..n)
                        .map(|i| {
                            if i % 17 != 0 {
                                128
                            } else if full_alphabet {
                                (i / 17) as u8
                            } else if i % 2 == 0 {
                                0
                            } else {
                                255
                            }
                        })
                        .collect();
                    for pha in [false, true] {
                        let mut reference = vec![0xA5, 0xC3, 0x73];
                        crate::ByteEncoder::new().encode_block(
                            &tree,
                            &input,
                            pha,
                            &mut reference,
                        )?;
                        let mut out = vec![0xA5, 0xC3, 0x73];
                        let mut scratch = vec![0; n + crate::simd::PARTITION_SLACK];
                        let mut alt = vec![0; 2 * (n + crate::simd::PARTITION_SLACK)];
                        let mut bitmap = vec![0; 2 * n.div_ceil(8)];
                        let mut rans = Vec::new();
                        let mut hdr = Vec::new();
                        let fused = crate::codec::encode_block_symbols_one_child(
                            &tree,
                            &input,
                            &mut scratch,
                            pha,
                            &mut bitmap,
                            &mut rans,
                            &mut alt,
                            &mut hdr,
                            &mut out,
                        )?;
                        if fused {
                            assert_eq!(
                                out, reference,
                                "full={full_alphabet} flat={flat} n={n} pha={pha}"
                            );
                        } else {
                            assert_eq!(out, vec![0xA5, 0xC3, 0x73]);
                        }
                    }
                }
            }
        }
        Ok(())
    })
}

#[test]
fn test_packed_bits_bulk_append_and_guards() -> Result<()> {
    use core::mem::MaybeUninit;

    for prefix in 0usize..64 {
        for (boolean_len, packed_len) in [
            (0usize, 0usize),
            (0, 4097),
            (1, 65),
            (64, 128),
            (65, 127),
            (127, 256),
            (128, 1025),
            (257, 4097),
        ] {
            let boolean_bytes: Vec<u8> = (0..boolean_len)
                .map(|i| u8::from((i * 13 + i / 7 + prefix).is_multiple_of(4)))
                .collect();
            let packed_bits: Vec<bool> = (0..packed_len)
                .map(|i| (i * 37 + i / 11 + prefix) & 7 < 3)
                .collect();
            for source_offset in [0usize, 1, 31] {
                let mut packed = vec![0xA5u8; source_offset + packed_len.div_ceil(8)];
                packed[source_offset..].fill(0);
                for (i, &bit) in packed_bits.iter().enumerate() {
                    packed[source_offset + i / 8] |= u8::from(bit) << (i & 7);
                }
                if packed_len & 7 != 0 {
                    // Set unused source bits to exercise the final accumulator mask.
                    let last = packed.len() - 1;
                    packed[last] |= !((1u8 << (packed_len & 7)) - 1);
                }
                for negate in [false, true] {
                    for invert in [false, true] {
                        let prefix_value = prefix & 1 == 0;
                        let logical: Vec<bool> = core::iter::repeat_n(prefix_value, prefix)
                            .chain(boolean_bytes.iter().map(|&v| (v != 0) ^ negate))
                            .chain(packed_bits.iter().map(|&v| v ^ invert))
                            .collect();
                        let expected: Vec<u8> = logical
                            .chunks(8)
                            .map(|bits| {
                                bits.iter()
                                    .enumerate()
                                    .fold(0, |acc, (i, &bit)| acc | (u8::from(bit) << i))
                            })
                            .collect();
                        for output_offset in [1usize, 15, 63] {
                            super::with_each_simd_level(|| {
                                let mut guarded = vec![
                                    MaybeUninit::new(0xCDu8);
                                    output_offset + expected.len() + 17
                                ];
                                guarded[output_offset..output_offset + expected.len()]
                                    .fill(MaybeUninit::uninit());
                                let mut writer = crate::bytes::PackedBits::new(
                                    &mut guarded[output_offset..output_offset + expected.len()],
                                );
                                writer.push_const(prefix, prefix_value);
                                writer.push_bytes01(&boolean_bytes, negate);
                                writer.push_packed_bits(
                                    &packed[source_offset..],
                                    packed_len,
                                    invert,
                                );
                                writer.finish()?;
                                // Success must initialize the entire packed output, including tails.
                                let actual: Vec<u8> = guarded
                                    [output_offset..output_offset + expected.len()]
                                    .iter()
                                    .map(|&v| unsafe { v.assume_init() })
                                    .collect();
                                assert_eq!(
                                    actual, expected,
                                    "prefix={prefix} lengths={boolean_len}/{packed_len} xor={negate}/{invert}"
                                );
                                assert!(
                                    guarded[..output_offset]
                                        .iter()
                                        .chain(&guarded[output_offset + expected.len()..])
                                        .all(|&v| unsafe { v.assume_init() } == 0xCD)
                                );
                                Ok(())
                            })?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn test_predicate_scratch_all_thresholds_on_skewed_trees() -> Result<()> {
    for sigma in [17usize, 65, 256] {
        let input: Vec<u8> = (0..4_099usize)
            .map(|i| {
                if i % 11 == 0 {
                    ((i / 11) % sigma) as u8
                } else {
                    (i & 3) as u8
                }
            })
            .collect();
        for flat in [false, true] {
            for opts in [
                ByteOptions::ph(),
                ByteOptions::pha(),
                ByteOptions::op_ph(),
                ByteOptions::op_pha(),
            ] {
                let opts = opts.with_allow_flat(flat).with_block_size(1_025);
                // Keep constructor weights above the u32 dispatch threshold so
                // this codec oracle also runs under instrumented-std MSAN.
                let counts = crate::histogram(&input).map(|count| count << 32);
                let tree = PivcoTree::from_histogram_with_effort(
                    &counts,
                    opts.tree_mode,
                    flat,
                    opts.joint_effort,
                    opts.pha_enabled,
                    opts.block_size,
                );
                let encoded = EncodedBytes::encode_with_tree(&input, tree, opts)?;
                for target in 0..=u8::MAX {
                    for pred in [BytePredicate::Eq(target), BytePredicate::Lt(target)] {
                        if matches!(pred, BytePredicate::Lt(_))
                            && !encoded.tree().is_order_preserving()
                        {
                            continue;
                        }
                        let expected: Vec<u8> = input
                            .chunks(8)
                            .map(|chunk| {
                                chunk.iter().enumerate().fold(0, |acc, (i, &v)| {
                                    acc | (u8::from(match pred {
                                        BytePredicate::Eq(t) => v == t,
                                        BytePredicate::Lt(t) => v < t,
                                        _ => unreachable!(),
                                    }) << i)
                                })
                            })
                            .collect();
                        assert_eq!(
                            encoded.evaluate_predicate(pred)?,
                            expected,
                            "sigma={sigma}, flat={flat}, target={target}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn test_fused_flat_root_depths_match_and_reject_absent_symbols() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0xF1A7_B007);
    for depth in 2u8..=7 {
        let cardinality = 1usize << depth;
        let mut counts = [0u64; crate::MAX_SYMBOLS];
        for i in 0..cardinality {
            let sym = (i * 3 + 7) % 256;
            counts[sym] = 1_000;
        }
        let tree = PivcoTree::from_histogram(&counts, PivcoTreeMode::Huffman, true);
        assert_eq!(tree.flat_node_count(), 1);
        assert_eq!(tree.flat_leaf_count(), cardinality);

        let alphabet: Vec<u8> = (0..cardinality)
            .map(|i| ((i * 3 + 7) % 256) as u8)
            .collect();
        let absent = (0u8..=255)
            .find(|s| !alphabet.contains(s))
            .ok_or_else(|| crate::error::pivco_err!("no absent byte"))?;

        for &n in &[31usize, 32, 33, 63, 64, 65, 127, 128, 259] {
            let block: Vec<u8> = (0..n)
                .map(|_| alphabet[rng.random_range(0..cardinality)])
                .collect();
            let mut enc = ByteEncoder::new();
            let mut wire = Vec::new();
            enc.encode_block(&tree, &block, false, &mut wire)?;
            assert_eq!(wire.len() % 4, 0, "depth={depth} n={n}");

            let mut dec = ByteDecoder::new();
            let mut out = vec![0u8; n];
            dec.decode_block(&tree, &wire, n, &mut out)?;
            assert_eq!(out, block, "depth={depth} n={n}");

            let mut bad = block;
            bad[n - 1] = absent;
            let mut bad_wire = Vec::new();
            assert!(
                enc.encode_block(&tree, &bad, false, &mut bad_wire).is_err(),
                "absent symbol should fail for depth={depth} n={n}"
            );
            assert!(
                bad_wire.is_empty(),
                "failed encode must not leave trailing bytes"
            );
        }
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
                bits.push_bytes01(&prefix_bits, false);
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
fn test_root_only_byte_predicate_unaligned_blocks_and_inverted_tails() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0xD1EC_7B17);
    let pack_pred = |data: &[u8], pred: BytePredicate| -> Vec<u8> {
        let mut out = vec![0u8; data.len().div_ceil(8)];
        for (i, &b) in data.iter().enumerate() {
            let hit = match pred {
                BytePredicate::Eq(v) => b == v,
                BytePredicate::NotEq(v) => b != v,
                BytePredicate::Lt(v) => b < v,
                BytePredicate::Lte(v) => b <= v,
                BytePredicate::Gt(v) => b > v,
                BytePredicate::Gte(v) => b >= v,
            };
            if hit {
                out[i >> 3] |= 1u8 << (i & 7);
            }
        }
        out
    };

    // Build blocks exercising AllZero, AllOne, SparseOnes, SparseZeros, Raw, and rANS on a
    // skewed alphabet where `0` is a root-only leaf (rank 0, pivot_rank == 1).
    let make_data = |block_size: usize, tail_len: usize, rng: &mut StdRng| -> Vec<u8> {
        let mut data = Vec::with_capacity(block_size * 6 + tail_len);
        // Block 0: AllZero (all hot symbol 0).
        data.extend(core::iter::repeat_n(0u8, block_size));
        // Block 1: AllOne (no hot symbol 0).
        for i in 0..block_size {
            data.push(1 + (i % 5) as u8);
        }
        // Block 2: SparseOnes (almost all 0, a few non-zero).
        for i in 0..block_size {
            data.push(if i % 37 == 3 { 2 } else { 0 });
        }
        // Block 3: SparseZeros (almost all non-zero, a few 0).
        for i in 0..block_size {
            data.push(if i % 41 == 5 { 0 } else { 1 + (i % 4) as u8 });
        }
        // Block 4: Raw (~50/50 random mix).
        for _ in 0..block_size {
            data.push(if rng.random::<bool>() {
                0
            } else {
                rng.random_range(1..=6)
            });
        }
        // Block 5: rANS-friendly biased mix (~85% hot symbol 0).
        for _ in 0..block_size {
            data.push(if rng.random_ratio(85, 100) {
                0
            } else {
                rng.random_range(1..=6)
            });
        }
        // Final partial block with non-word-aligned, non-byte-aligned length.
        for i in 0..tail_len {
            data.push(if i % 3 == 0 { 0 } else { 1 + (i % 5) as u8 });
        }
        data
    };

    for &(block_size, tail_len) in &[(67usize, 13usize), (131, 61), (256, 71), (512, 5)] {
        let data = make_data(block_size, tail_len, &mut rng);
        for opts in [
            ByteOptions::pha().with_block_size(block_size),
            ByteOptions::ph().with_block_size(block_size),
            ByteOptions::op_pha().with_block_size(block_size),
        ] {
            let enc = EncodedBytes::encode(&data, opts)?;
            let mut ws = crate::DecodeWorkspace::empty();
            let mut buf = vec![0xFFu8; data.len().div_ceil(8)];
            let mut preds = vec![BytePredicate::Eq(0), BytePredicate::NotEq(0)];
            if enc.tree().is_order_preserving() {
                preds.extend([
                    BytePredicate::Lt(1),
                    BytePredicate::Gte(1),
                    BytePredicate::Lte(0),
                    BytePredicate::Gt(0),
                ]);
            }
            for pred in preds {
                let expected = pack_pred(&data, pred);
                let got = enc.evaluate_predicate(pred)?;
                assert_eq!(
                    got, expected,
                    "evaluate_predicate mismatch for block_size={block_size} tail_len={tail_len} {opts:?} {pred:?}"
                );
                buf.fill(0xFF);
                enc.evaluate_predicate_into(pred, &mut ws, &mut buf)?;
                assert_eq!(
                    buf, expected,
                    "evaluate_predicate_into mismatch for block_size={block_size} tail_len={tail_len} {opts:?} {pred:?}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_shallow_fast_modes_and_reusable_tree_fallback() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x5475_7262);
    let mut enc = ByteEncoder::new();
    let mut dec = ByteDecoder::new();
    let mut wire = Vec::new();
    let mut back = Vec::new();

    // 1. Shallow fixed-split modes (`Shallow(D0..=D3)`) roundtrip across skewed, ASCII,
    //    256-symbol, and constant inputs and respect their depth caps.
    let ascii: Vec<u8> = (0..40_000)
        .map(|i| match i % 10 {
            0..=3 => b' ',
            4..=6 => b'e',
            _ => b'a' + (rng.random_range(0..26u8)),
        })
        .collect();
    let all256: Vec<u8> = (0..40_000).map(|i| (i % 256) as u8).collect();
    let constant = vec![0x42u8; 20_000];

    for (effort, max_int_depth) in [
        (crate::JointEffort::Shallow(crate::ShallowDepth::D3), 3u8),
        (crate::JointEffort::Shallow(crate::ShallowDepth::D2), 2u8),
        (crate::JointEffort::Shallow(crate::ShallowDepth::D1), 1u8),
        (crate::JointEffort::Shallow(crate::ShallowDepth::D0), 0u8),
    ] {
        let mut opts = ByteOptions::ph();
        opts.joint_effort = effort;
        for input in [&ascii, &all256, &constant] {
            wire.clear();
            enc.compress_into(input, opts, &mut wire)?;
            back.resize(input.len(), 0);
            dec.decompress_into(&wire, &mut back)?;
            assert_eq!(back, *input, "roundtrip failed for {effort:?}");
            let tree = ByteEncoder::fit_tree(input, opts, false)?;
            assert!(
                tree.max_internal_depth() <= max_int_depth,
                "{effort:?} depth {} > {max_int_depth}",
                tree.max_internal_depth()
            );
        }
    }

    // 2. Reusable-tree API: strict rejection + clean truncation, fallback, cached-tree expansion,
    //    and `cover_all_256 = true` 100% hit rate.
    let opts = ByteOptions::ph();
    let chunk0: Vec<u8> = (0..20_000)
        .map(|_| b'a' + rng.random_range(0..12u8))
        .collect();
    let mut chunk1 = chunk0.clone();
    chunk1[15_000] = 0xFE; // unseen byte not present in chunk0

    let strict_tree = ByteEncoder::fit_tree(&chunk0, opts, false)?;
    wire.clear();
    wire.extend_from_slice(b"PRE");
    assert!(
        enc.compress_with_tree_into(&chunk1, &strict_tree, opts, &mut wire)
            .is_err()
    );
    assert_eq!(wire, b"PRE", "failed compress_with_tree_into must truncate");

    wire.clear();
    let reused0 =
        enc.compress_with_tree_or_fallback_into(&chunk0, &strict_tree, opts, &mut wire)?;
    assert!(reused0);
    back.resize(chunk0.len(), 0);
    dec.decompress_into(&wire, &mut back)?;
    assert_eq!(back, chunk0);

    wire.clear();
    let reused1 =
        enc.compress_with_tree_or_fallback_into(&chunk1, &strict_tree, opts, &mut wire)?;
    assert!(!reused1, "unseen byte must trigger fallback");
    back.resize(chunk1.len(), 0);
    dec.decompress_into(&wire, &mut back)?;
    assert_eq!(back, chunk1);

    // Cached tree expands on chunk1 miss so chunk2 (also containing 0xFE) hits.
    let mut cached = strict_tree;
    wire.clear();
    assert!(!enc.compress_with_cached_tree_into(&chunk1, &mut cached, opts, &mut wire)?);
    wire.clear();
    assert!(enc.compress_with_cached_tree_into(&chunk1, &mut cached, opts, &mut wire)?);
    back.resize(chunk1.len(), 0);
    dec.decompress_into(&wire, &mut back)?;
    assert_eq!(back, chunk1);

    // `cover_all_256 = true` reuses chunk0's tree on chunk1 with zero fallback.
    let full_tree = ByteEncoder::fit_tree(&chunk0, opts, true)?;
    wire.clear();
    assert!(enc.compress_with_tree_or_fallback_into(&chunk1, &full_tree, opts, &mut wire)?);
    back.resize(chunk1.len(), 0);
    dec.decompress_into(&wire, &mut back)?;
    assert_eq!(back, chunk1);

    // 3. Adaptive `TreeCache`: switches across alternating regimes without rebuilding once warm,
    //    expands in-place on rare new symbols, and roundtrips losslessly.
    let reg_a: Vec<u8> = (0..32_768)
        .map(|_| b'a' + rng.random_range(0..8u8))
        .collect();
    let reg_b: Vec<u8> = (0..32_768)
        .map(|_| b'0' + rng.random_range(0..4u8))
        .collect();
    let mut reg_a_plus = reg_a.clone();
    reg_a_plus[20_000] = b'z'; // 1 rare new symbol in regime A

    let mut cache = crate::TreeCache::new();
    assert!(cache.is_empty());
    // Cold start on A -> miss (builds tree 0)
    wire.clear();
    assert!(!enc.compress_with_tree_cache_into(&reg_a, &mut cache, opts, &mut wire)?);
    assert_eq!(cache.len(), 1);
    // Same regime A -> hit
    wire.clear();
    assert!(enc.compress_with_tree_cache_into(&reg_a, &mut cache, opts, &mut wire)?);
    // Rare new symbol in A -> expands A in place (still 1 entry)
    wire.clear();
    assert!(!enc.compress_with_tree_cache_into(&reg_a_plus, &mut cache, opts, &mut wire)?);
    assert_eq!(cache.len(), 1);
    // Regime B -> new entry (2 entries)
    wire.clear();
    assert!(!enc.compress_with_tree_cache_into(&reg_b, &mut cache, opts, &mut wire)?);
    assert_eq!(cache.len(), 2);
    // Switching back to A_plus -> cache hit (no rebuild!)
    wire.clear();
    assert!(enc.compress_with_tree_cache_into(&reg_a_plus, &mut cache, opts, &mut wire)?);
    back.resize(reg_a_plus.len(), 0);
    dec.decompress_into(&wire, &mut back)?;
    assert_eq!(back, reg_a_plus);
    // Switching back to B -> cache hit (no rebuild!)
    wire.clear();
    assert!(enc.compress_with_tree_cache_into(&reg_b, &mut cache, opts, &mut wire)?);
    back.resize(reg_b.len(), 0);
    dec.decompress_into(&wire, &mut back)?;
    assert_eq!(back, reg_b);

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
