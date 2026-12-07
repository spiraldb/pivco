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
fn shallow_efforts_cover_alphabets_segments_and_tails() -> Result<()> {
    for (effort, depth_cap) in [
        (crate::JointEffort::Shallow(crate::ShallowDepth::D3), 3),
        (crate::JointEffort::Shallow(crate::ShallowDepth::D2), 2),
        (crate::JointEffort::Shallow(crate::ShallowDepth::D1), 1),
        (crate::JointEffort::Shallow(crate::ShallowDepth::D0), 0),
    ] {
        for sigma in [2usize, 3, 4, 7, 8, 15, 31, 63, 127, 129, 255, 256] {
            let mut input: Vec<u8> = (0..4097)
                .map(|i| {
                    if i % 4 == 0 {
                        ((i / 4) % (sigma - 1)) as u8
                    } else {
                        0
                    }
                })
                .collect();
            input[4096] = (sigma - 1) as u8;
            let counts = crate::tree::histogram(&input);
            for pha in [false, true] {
                let tree = PivcoTree::from_histogram_with_options(
                    &counts,
                    PivcoTreeMode::Huffman,
                    true,
                    11,
                    effort,
                    pha,
                    1024,
                )?;
                // A binary alphabet uses the format's two-leaf internal root; Flat(1) does
                // not exist. All other flat roots have no internal nodes.
                let cap = if sigma == 2 { 1 } else { depth_cap };
                assert!(
                    tree.max_internal_depth() <= cap,
                    "{effort:?} sigma={sigma} depth={} cap={cap}",
                    tree.max_internal_depth()
                );
                assert_eq!(
                    PivcoTree::from_bytes(&tree.to_bytes())?.to_bytes(),
                    tree.to_bytes()
                );
                let opts = ByteOptions::ph()
                    .with_pha(pha)
                    .with_joint_effort(effort)
                    .with_block_size(1024)
                    .with_segment_blocks(2);
                for len in [1, 7, 8, 9, 31, 32, 33, 1023, 1024, 1025, 4097] {
                    let wire = crate::compress_bytes(&input[..len], opts)?;
                    assert_eq!(
                        crate::decompress_bytes(&wire)?,
                        input[..len],
                        "{effort:?} sigma={sigma} pha={pha} len={len}"
                    );
                }
            }
        }
    }
    Ok(())
}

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

    // 1b. EXAMPLES.md: `b"abac".repeat(8)` (32 B) compressed container (56 B: 16 B wavelet block).
    let abac8 = b"abac".repeat(8);
    let container_abac8 = crate::compress_bytes(&abac8, opts_32k)?;
    let expected_abac8_container: [u8; 56] = [
        // header (24 B): PVCO v1, reserved = 0, block_size = 32768, len = 32, features = 0, tree_len = 8, reserved = 0
        0x50, 0x56, 0x43, 0x4f, 0x01, 0x00, 0x00, 0x80, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, // tree (8 B)
        0x01, 0x00, 0x61, 0x01, 0x00, 0x62, 0x00,
        0x63, // block offsets [0, 16] (8 B, at offset 32)
        0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00,
        0x00, // block 0 wavelet payload (16 B, at offset 40)
        0x04, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0x00,
        0x00,
    ];
    assert_eq!(container_abac8, expected_abac8_container);
    assert_eq!(crate::decompress_bytes(&container_abac8)?, abac8);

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
fn test_encoder_scratch_swaps_preserve_pending_right_subtrees() -> Result<()> {
    // Disabling flat nodes forces recursive partitioning on both sides at every level.
    let balanced = PivcoTree::from_code_lens(&[8; 256], false)?;
    let mut lens = [0; 256];
    lens[..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
    lens[8] = 8;
    let right_spine = PivcoTree::from_code_lens(&lens, false)?;
    with_each_simd_level(|| {
        let mut encoder = ByteEncoder::with_capacity(1);
        let mut decoder = ByteDecoder::new();
        let mut rng = StdRng::seed_from_u64(0x005C_A7C4);
        for (tree, alphabet) in [(&balanced, 256u16), (&right_spine, 9)] {
            for len in (1..=257).chain([511, 1023, 4096, 32768]) {
                for skewed in [false, true] {
                    let input: Vec<u8> = (0..len)
                        .map(|i| {
                            let sym: u8 = if skewed && i % 37 != 0 {
                                (alphabet - 1) as u8
                            } else {
                                rng.random()
                            };
                            (u16::from(sym) % alphabet) as u8
                        })
                        .collect();
                    for pha in [false, true] {
                        let mut wire = vec![0xA7; 3];
                        encoder.encode_block(tree, &input, pha, &mut wire)?;
                        assert_eq!(&wire[..3], &[0xA7; 3]);
                        assert_eq!(decoder.decode_block_slice(tree, &wire[3..], len)?, input);
                    }
                }
            }
        }
        Ok(())
    })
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
            // without panicking (strided under Miri to stay within CI time budgets).
            let container_step = if cfg!(miri) {
                (container.len() / 16).max(1)
            } else {
                1
            };
            for cut in (0..container.len()).step_by(container_step) {
                assert!(
                    crate::decompress_bytes(&container[..cut]).is_err(),
                    "truncated container at {cut}/{} unexpectedly succeeded",
                    container.len()
                );
            }
            let block_cut_end = block_wire.len().saturating_sub(3);
            let block_step = if cfg!(miri) {
                (block_cut_end / 16).max(1)
            } else {
                1
            };
            for cut in (0..block_cut_end).step_by(block_step) {
                let _ = decoder.decode_block_slice(&block_tree, &block_wire[..cut], block_len);
                let _ = crate::decode_symbol_at(&block_tree, &block_wire[..cut], block_len, 0);
            }

            // 2. 2,000 random mutations across container + block APIs: never panic!
            let fuzz_iters = if cfg!(miri) { 20usize } else { 2_000usize };
            for iter in 0..fuzz_iters {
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
fn test_sampled_histogram_rare_symbols_segments_and_thresholds() -> Result<()> {
    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0x5a_9e_1e);
        for len in [32_767, 32_768, 65_535, 65_536, 262_157] {
            let mut data: Vec<u8> = (0..len).map(|_| rng.random_range(0..5)).collect();
            // Outliers between sample regions must still be represented in the tree.
            for (offset, symbol) in [(211, 255), (5001, 193), (len - 207, 71)] {
                data[offset] = symbol;
            }
            for opts in [
                ByteOptions::ph(),
                ByteOptions::pha(),
                ByteOptions::op_ph(),
                ByteOptions::op_pha(),
            ] {
                for segments in [0, 8] {
                    let opts = opts.with_segment_blocks(segments);
                    for sampling in [
                        crate::HistogramSampling::Conservative,
                        crate::HistogramSampling::Balanced,
                        crate::HistogramSampling::Fast,
                    ] {
                        let selected = opts.with_histogram_sampling(sampling);
                        let sampled = crate::compress_bytes(&data, selected)?;
                        assert_eq!(crate::decompress_bytes(&sampled)?, data);
                        assert_eq!(
                            crate::compress_bytes(&data, selected.with_sample_histogram(false))?,
                            crate::compress_bytes(&data, opts)?
                        );
                        if len < 32_768 {
                            assert_eq!(sampled, crate::compress_bytes(&data, opts)?);
                        }
                        if sampling == crate::HistogramSampling::Conservative {
                            assert_eq!(
                                sampled,
                                crate::compress_bytes(&data, opts.with_sample_histogram(true))?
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
        let mut enc = ByteEncoder::new();
        let mut dec = ByteDecoder::new();

        for tree in [&tree_right, &tree_left] {
            for &len in &[1usize, 7, 8, 15, 16, 63, 64, 127, 128, 255, 513, 2048, 2500] {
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
        let sample: Vec<u8> = (0..130).map(|i| [10u8, 20, 30][i % 3]).collect();
        for tree in [&tree_right, &tree_left] {
            let mut wire = Vec::new();
            enc.encode_block(tree, &sample, false, &mut wire)?;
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
                ByteOptions::pha()
            } else {
                ByteOptions::ph()
            }
            .with_block_size(1_500);
            let eb = EncodedBytes::encode_with_tree(&nested_in, tree_nested.clone(), opts)?;
            let container = eb.to_bytes()?;
            let mut out = vec![0u8; nested_in.len()];
            crate::decompress_bytes_into(&container, &mut out)?;
            assert_eq!(out, nested_in);
        }
        Ok(())
    })
}

#[test]
fn test_raw_container_validation_padding_and_reuse() -> Result<()> {
    fn fixture(bs: usize, trees: &[Vec<u8>], ids: &[u16], mixed: bool) -> (Vec<u8>, Vec<u8>) {
        let len = if ids.is_empty() {
            0
        } else {
            (ids.len() - 1) * bs + bs.saturating_sub(1).max(1)
        };
        let header = crate::ContainerHeader {
            features: if trees.len() == 1 {
                crate::FormatFeatures::NONE
            } else {
                crate::FormatFeatures::SEGMENT_TREES
            },
            block_size: bs as u16,
            len: len as u64,
            tree_len: trees[0].len() as u16,
        };
        let mut wire = header.to_bytes().unwrap().to_vec();
        wire.extend_from_slice(&trees[0]);
        if trees.len() > 1 {
            wire.extend_from_slice(&((trees.len() - 1) as u16).to_le_bytes());
            for tree in &trees[1..] {
                wire.extend_from_slice(&(tree.len() as u16).to_le_bytes());
                wire.extend_from_slice(tree);
            }
            for &id in ids {
                wire.extend_from_slice(&id.to_le_bytes());
            }
        }
        if ids.is_empty() {
            return (wire, vec![]);
        }
        wire.resize(wire.len().next_multiple_of(4), 0);
        let mut payload = vec![];
        let mut expected = vec![];
        wire.extend_from_slice(&0u32.to_le_bytes());
        for (b, &id) in ids.iter().enumerate() {
            let n = (len - b * bs).min(bs);
            let raw = !(mixed && b % 2 == 1);
            if raw {
                for i in 0..n {
                    let v = (i as u8).wrapping_mul(13);
                    payload.push(v);
                    expected.push(v);
                }
                payload.resize(payload.len().next_multiple_of(4), 0);
            } else {
                expected.resize(expected.len() + n, trees[usize::from(id)][1]);
            }
            wire.extend_from_slice(
                &((payload.len() as u32) | if raw { 1 << 31 } else { 0 }).to_le_bytes(),
            );
        }
        wire.extend_from_slice(&payload);
        (wire, expected)
    }
    let mut decoder = ByteDecoder::new();
    for bs in [
        1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 16_384, 16_385, 32_768, 32_767,
    ] {
        for trees in [vec![vec![0, 7]], (0..70u8).map(|x| vec![0, x]).collect()] {
            let ids: Vec<u16> = if trees.len() == 1 {
                vec![0; 4]
            } else {
                vec![1, 2, 65, 1]
            };
            for mixed in [false, true] {
                let (wire, expected) = fixture(bs, &trees, &ids, mixed);
                assert_eq!(EncodedBytes::from_bytes(&wire)?.decode()?, expected);
                let mut out = vec![0; expected.len() + 3];
                assert_eq!(
                    crate::decompress_bytes_into(&wire, &mut out)?,
                    expected.len()
                );
                assert_eq!(&out[..expected.len()], expected);
                assert_eq!(decoder.decompress_into(&wire, &mut out)?, expected.len());
                assert_eq!(&out[..expected.len()], expected);
                // The fixture's final block has bs-1 bytes (one byte when bs == 1).
                if !mixed && !bs.saturating_sub(1).max(1).is_multiple_of(4) {
                    let mut bad = wire.clone();
                    let last = bad.len() - 1;
                    bad[last] = 1;
                    assert!(crate::decompress_bytes(&bad).is_err());
                }
            }
        }
    }
    let mut deep = vec![1; 12];
    deep.extend_from_slice(&[0, 0]);
    for s in 1..=12 {
        deep.extend_from_slice(&[0, s]);
    }
    let bad_trees = [
        vec![],
        vec![0],
        vec![9],
        vec![1, 0, 1, 0, 1],
        vec![2, 0, 1, 2],
        vec![0, 7, 0],
        deep,
    ];
    for bad in bad_trees {
        for target in [0, 1, 69] {
            let mut trees: Vec<_> = (0..70u8).map(|x| vec![0, x]).collect();
            trees[target] = bad.clone();
            for mixed in [false, true] {
                let (wire, expected) = fixture(17, &trees, &[1, 2, 1], mixed);
                assert!(EncodedBytes::from_bytes(&wire).is_err());
                let mut out = vec![0; expected.len()];
                assert!(crate::decompress_bytes_into(&wire, &mut out).is_err());
                assert!(decoder.decompress_into(&wire, &mut out).is_err());
            }
        }
        let (wire, _) = fixture(16, &[bad], &[], false);
        assert!(crate::decompress_bytes(&wire).is_err());
    }
    let (valid, expected) = fixture(17, &[vec![0, 7]], &[0, 0, 0], false);
    let mut out = vec![0; expected.len()];
    decoder.decompress_into(&valid, &mut out)?;
    assert_eq!(out, expected);
    let (mixed, expected) = fixture(17, &[vec![0, 7]], &[0, 0, 0], true);
    let mut out = vec![0; expected.len()];
    decoder.decompress_into(&mixed, &mut out)?;
    assert_eq!(out, expected);
    Ok(())
}

#[test]
fn adaptive_block_size_keeps_segment_trees_and_public_readers() -> Result<()> {
    let segment = 131_072usize;
    let mut input: Vec<u8> = (0..segment).map(|i| i as u8).collect();
    input.extend(core::iter::repeat_n(0, segment));
    input.extend((0..segment).map(|i| i as u8));
    input.extend(core::iter::repeat_n(7, 8193));
    for opts in [
        ByteOptions::ph(),
        ByteOptions::pha(),
        ByteOptions::op_ph(),
        ByteOptions::op_pha(),
    ] {
        let opts = opts
            .with_joint_effort(crate::JointEffort::FastDecode)
            .with_block_size(32768)
            .with_segment_blocks(4);
        let before = EncodedBytes::encode(&input, opts)?;
        let adaptive = opts.with_adaptive_block_size(true);
        let after = EncodedBytes::encode(&input, adaptive)?;
        assert_eq!(before.block_size(), 32768);
        let expected_size = if opts.pha_enabled && opts.tree_mode == PivcoTreeMode::Huffman {
            8192
        } else {
            32768
        };
        assert_eq!(after.block_size(), expected_size);
        assert_eq!(before.trees(), after.trees());
        assert_eq!(after.decode()?, input);
        let wire = after.to_bytes()?;
        assert_eq!(crate::compress_bytes(&input, adaptive)?, wire);
        let mut reused = ByteEncoder::new();
        let mut prefixed = vec![0xA5; 3];
        reused.compress_into(&input, adaptive, &mut prefixed)?;
        assert_eq!(&prefixed[..3], &[0xA5; 3]);
        assert_eq!(&prefixed[3..], wire);
        assert_eq!(crate::decompress_bytes(&wire)?, input);
        let parsed = EncodedBytes::from_bytes(&wire)?;
        for index in [
            0,
            8191,
            8192,
            segment - 1,
            segment,
            2 * segment - 1,
            2 * segment,
            3 * segment,
            input.len() - 1,
        ] {
            assert_eq!(parsed.get(index)?, input[index]);
        }
        let factor = before.block_size() / after.block_size();
        for b in 0..after.num_blocks() {
            let old = before.block_trees_le();
            let new = after.block_trees_le();
            if !old.is_empty() {
                assert_eq!(
                    &old[2 * (b / factor)..2 * (b / factor) + 2],
                    &new[2 * b..2 * b + 2]
                );
            }
        }
        let supplied = EncodedBytes::encode_with_tree(&input, before.tree().clone(), adaptive)?;
        assert_eq!(supplied.block_size(), 32768);
        assert_eq!(supplied.decode()?, input);
    }
    for effort in [
        crate::JointEffort::Plain,
        crate::JointEffort::Coarse,
        crate::JointEffort::Auto,
        crate::JointEffort::Exact,
        crate::JointEffort::Fast,
    ] {
        let fixed = ByteOptions::pha()
            .with_joint_effort(effort)
            .with_block_size(32768);
        assert_eq!(
            crate::compress_bytes(&input, fixed)?,
            crate::compress_bytes(&input, fixed.with_adaptive_block_size(true))?
        );
    }
    for bs in [8192, 16384, 24576, 32767, 32768] {
        let opts = ByteOptions::pha()
            .with_joint_effort(crate::JointEffort::FastDecode)
            .with_block_size(bs)
            .with_adaptive_block_size(true);
        for bytes in [&[][..], &input[..segment], &input[segment..2 * segment]] {
            let fixed = crate::compress_bytes(bytes, opts.with_adaptive_block_size(false))?;
            assert_eq!(crate::compress_bytes(bytes, opts)?, fixed);
        }
        let encoded = EncodedBytes::encode(&input, opts)?;
        assert_eq!(encoded.decode()?, input);
        if bs == 32767 || bs == 8192 {
            assert_eq!(encoded.block_size(), bs);
        }
    }
    Ok(())
}

#[test]
fn automatic_raw_streams_compact_metadata_without_changing_payload() -> Result<()> {
    with_each_simd_level(|| {
        for (len, block_size, segments) in [
            (256, 13, 0),
            (32_768, 32_768, 4),
            (131_072, 32_768, 4),
            (262_157, 8192, 4),
        ] {
            let input: Vec<u8> = (0..len).map(|i| i as u8).collect();
            let supplied = PivcoTree::from_histogram(&[1; 256], PivcoTreeMode::Huffman, true);
            for opts in [
                ByteOptions::ph(),
                ByteOptions::pha(),
                ByteOptions::op_ph(),
                ByteOptions::op_pha(),
            ] {
                let opts = opts
                    .with_block_size(block_size)
                    .with_segment_blocks(segments);
                for sample in [false, true] {
                    let opts = opts
                        .with_sample_histogram(sample)
                        .with_adaptive_block_size(true);
                    let before = EncodedBytes::encode_with_tree(&input, supplied.clone(), opts)?;
                    assert_eq!(before.tree(), &supplied);
                    let enc = EncodedBytes::encode(&input, opts)?;
                    assert_eq!(enc.tree().to_bytes(), [0, 0]);
                    assert_eq!(enc.trees().len(), 1);
                    assert_eq!(enc.block_trees_le(), &[0u8; 0]);
                    assert_eq!(enc.block_offsets_le(), before.block_offsets_le());
                    assert_eq!(enc.payload(), before.payload());
                    assert_eq!(enc.to_bytes()?.len() + 256, before.to_bytes()?.len());
                    let wire = crate::compress_bytes(&input, opts)?;
                    assert_eq!(wire, enc.to_bytes()?);
                    assert_eq!(crate::decompress_bytes(&wire)?, input);
                    let loaded = EncodedBytes::from_bytes(&wire)?;
                    let mut decoder = ByteDecoder::new();
                    let mut out = vec![0xa5; len + 3];
                    assert_eq!(decoder.decompress_into(&wire, &mut out)?, len);
                    assert_eq!(&out[..len], &input);
                    assert_eq!(&out[len..], &[0xa5; 3]);
                    for i in [0, block_size.min(len - 1), len / 2, len - 1] {
                        assert_eq!(loaded.get(i)?, input[i]);
                        let start = i.saturating_sub(3);
                        let end = (i + 7).min(len);
                        assert_eq!(loaded.decode_range(start, end)?, input[start..end]);
                    }
                    let mut ws = crate::DecodeWorkspace::for_tree(enc.tree(), 0);
                    for pred in [
                        BytePredicate::Eq(0),
                        BytePredicate::NotEq(1),
                        BytePredicate::Lt(128),
                        BytePredicate::Lte(0),
                        BytePredicate::Gt(254),
                        BytePredicate::Gte(255),
                    ] {
                        let bits = loaded.evaluate_predicate(pred)?;
                        let mut reused = vec![0xa5; bits.len() + 3];
                        loaded.evaluate_predicate_into(pred, &mut ws, &mut reused)?;
                        assert_eq!(&reused[..bits.len()], &bits);
                        assert_eq!(&reused[bits.len()..], &[0xa5; 3]);
                        for (i, &byte) in input.iter().enumerate() {
                            let hit = match pred {
                                BytePredicate::Eq(x) => byte == x,
                                BytePredicate::NotEq(x) => byte != x,
                                BytePredicate::Lt(x) => byte < x,
                                BytePredicate::Lte(x) => byte <= x,
                                BytePredicate::Gt(x) => byte > x,
                                BytePredicate::Gte(x) => byte >= x,
                            };
                            assert_eq!((bits[i / 8] >> (i % 8)) & 1, u8::from(hit));
                        }
                    }
                    // Even unused placeholder metadata must still be validated.
                    let mut bad = wire;
                    bad[crate::ContainerHeader::BYTES] = 0xff;
                    assert!(EncodedBytes::from_bytes(&bad).is_err());
                    assert!(decoder.decompress_into(&bad, &mut out).is_err());
                }
            }
        }
        Ok(())
    })
}

#[test]
fn raw_tree_compaction_preserves_nonraw_and_explicit_trees() -> Result<()> {
    let opts = ByteOptions::pha();
    let constant = vec![7u8; 262_144];
    let enc = EncodedBytes::encode(&constant, opts)?;
    assert_eq!(enc.tree().to_bytes(), [0, 7]);
    assert!(enc.block_offsets().all(|x| x & (1 << 31) == 0));
    let mut mixed: Vec<u8> = (0..131_072).map(|i| i as u8).collect();
    mixed.extend_from_slice(&constant[..131_072]);
    let enc = EncodedBytes::encode(&mixed, opts)?;
    assert_ne!(enc.tree().to_bytes(), [0, 0]);
    assert_eq!(enc.decode()?, mixed);
    assert!(enc.as_view().block_is_raw(0));
    assert!(!enc.as_view().block_is_raw(4));
    assert_eq!(
        crate::decompress_bytes(&crate::compress_bytes(&[], opts)?)?,
        [0u8; 0]
    );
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
