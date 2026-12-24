// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

use alloc::vec;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;

use super::with_each_simd_level;
use crate::BitmapMarker;
use crate::ByteBlock;
use crate::ByteDecoder;
use crate::ByteEncoder;
use crate::ByteOptions;
use crate::BytePredicate;
use crate::EncodedBytes;
use crate::PivcoTree;
use crate::Result;
use crate::bitmap_rans::BM_PROB_SCALE;
use crate::bitmap_rans::BM_RANS_STATE_BYTES;
use crate::bitmap_rans::compute_bernoulli_freqs;
use crate::bitmap_rans::decode_static_byte_rans;
use crate::bitmap_rans::encode_static_byte_rans_into;
use crate::bitmap_rans::encode_static_byte_rans_scalar_into;
use crate::bitmap_rans::write_split_node_bitmap;

/// Encodes `bm` (`len` bits) as a byte-rANS payload: initial states, then words in read order.
fn byte_rans_payload(bm: &[u8], len: usize, xor_flip: bool, table_idx: usize) -> Vec<u8> {
    let mut words_rev = Vec::new();
    let states = encode_static_byte_rans_into(
        crate::simd::level(),
        bm,
        len,
        xor_flip,
        table_idx,
        &mut words_rev,
    );
    let mut payload: Vec<u8> = states.iter().flat_map(|s| s.to_le_bytes()).collect();
    payload.extend(words_rev.iter().rev().flat_map(|w| w.to_le_bytes()));
    payload
}

#[test]
fn test_static_bernoulli_table_invariants() {
    for p_num in 1u64..=16 {
        let freqs = compute_bernoulli_freqs(p_num);
        let (_, model_freqs, _) = crate::bitmap_rans::static_enc_model(p_num as usize - 1);
        assert_eq!(model_freqs, freqs.map(u32::from));
        let sum: u32 = freqs.iter().map(|&f| u32::from(f)).sum();
        assert_eq!(sum, BM_PROB_SCALE, "p_num={p_num}");
        assert!(freqs.iter().all(|&f| f >= 1), "p_num={p_num}");
        // 0x00 has 0 ones and 0xFF has 8 ones; since p_num <= 16 < 32, f(0x00) > f(0xFF).
        assert!(freqs[0x00] > freqs[0xFF], "p_num={p_num}");
    }
}

#[test]
fn test_byte_rans_decode_matches_across_simd_levels() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0xB17E_2A45);
    for (len, minor_pct, table_idx, xor_flip) in [
        (8usize, 10u32, 5usize, false),
        (257, 20, 12, true),
        (1000, 3, 1, false),
        (4096, 10, 6, false),
        (4096, 30, 15, true),
        (4093, 1, 0, false),
    ] {
        let bits: Vec<bool> = (0..len)
            .map(|_| (rng.random_range(0..100u32) < minor_pct) != xor_flip)
            .collect();
        let mut bm = vec![0u8; len.div_ceil(8)];
        for (i, _) in bits.iter().enumerate().filter(|&(_, &b)| b) {
            bm[i >> 3] |= 1 << (i & 7);
        }
        let payload = byte_rans_payload(&bm, len, xor_flip, table_idx);
        let truncated = &payload[..payload.len() - 2];
        let mut corrupt = payload.clone();
        let mid = usize::midpoint(payload.len(), 128).min(payload.len() - 1);
        corrupt[mid] ^= 0x5A;

        let decode = |payload: &[u8]| -> Result<Vec<u8>> {
            let mut out = vec![MaybeUninit::uninit(); bm.len()];
            Ok(decode_static_byte_rans(
                crate::simd::level(),
                payload,
                len,
                xor_flip,
                table_idx,
                &mut out,
            )?
            .to_vec())
        };
        let simd = (
            decode(&payload)?,
            decode(truncated).ok(),
            decode(&corrupt).ok(),
        );
        assert_eq!(simd.0, bm, "len={len}");
        assert!(simd.1.is_none(), "len={len}: truncated stream decoded");
        with_each_simd_level(|| {
            let level = (
                decode(&payload)?,
                decode(truncated).ok(),
                decode(&corrupt).ok(),
            );
            assert_eq!(level, simd, "len={len}");
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
fn byte_rans_short_word_tail_checks_every_consumed_word() -> Result<()> {
    // Two rare symbols in the same lane force one word. Follow them with
    // several stripes of zeroes and a partial output stripe, so vector loads
    // keep running even after all real words have been consumed.
    for count in 0..=32 {
        let mut bitmap = [0u8; 32 * 6 + 7];
        bitmap[..count].fill(0xff);
        bitmap[32..32 + count].fill(0xff);
        let len = bitmap.len() * 8;
        let payload = byte_rans_payload(&bitmap, len, false, 0);
        assert_eq!(payload.len(), BM_RANS_STATE_BYTES + count * 2);
        with_each_simd_level(|| {
            let lvl = crate::simd::level();
            let mut out = [MaybeUninit::uninit(); 32 * 6 + 7];
            assert_eq!(
                decode_static_byte_rans(lvl, &payload, len, false, 0, &mut out)?,
                bitmap
            );
            if count != 0 {
                let short = &payload[..payload.len() - 2];
                assert!(decode_static_byte_rans(lvl, short, len, false, 0, &mut out).is_err());
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
fn test_byte_rans_encode_is_identical_at_every_simd_level_miri() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x7261_6e73);
    let mut cases = Vec::new();
    for len in super::sizes(
        [
            0usize, 1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 255, 256, 257, 511, 512, 1000, 4096, 32_768,
        ],
        &[9, 2500],
    ) {
        for density in [2u32, 10, 30] {
            let nbytes = len.div_ceil(8);
            let bm: Vec<u8> = (0..nbytes)
                .map(|_| {
                    (0..8).fold(0u8, |b, i| {
                        b | (u8::from(rng.random_range(0..100) < density) << i)
                    })
                })
                .collect();
            for xor_flip in [false, true] {
                for table_idx in [0usize, 5, 15] {
                    cases.push((bm.clone(), len, xor_flip, table_idx));
                }
            }
        }
    }
    let scalar: Vec<_> = cases
        .iter()
        .map(|(bm, len, xor_flip, table_idx)| {
            let mut words = Vec::new();
            let states =
                encode_static_byte_rans_scalar_into(bm, *len, *xor_flip, *table_idx, &mut words);
            (states, words)
        })
        .collect();
    // The encoder must actually emit words for the comparison to cover renormalization.
    assert!(scalar.iter().any(|(_, words)| words.len() > 64));

    with_each_simd_level(|| {
        for ((bm, len, xor_flip, table_idx), expected) in cases.iter().zip(&scalar) {
            let mut words = Vec::new();
            let states = encode_static_byte_rans_into(
                crate::simd::level(),
                bm,
                *len,
                *xor_flip,
                *table_idx,
                &mut words,
            );
            assert_eq!(
                (states, words),
                *expected,
                "SIMD and scalar byte-rANS encoders differ for len={len} xor_flip={xor_flip} table={table_idx}"
            );
        }
        Ok(())
    })
}

#[test]
fn test_byte_rans_all_16_tables_and_xor_flip_bit_exact() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x321A_4E55);
    for table_idx in 0..16usize {
        for xor_flip in [false, true] {
            for len in [8usize, 255, 256, 257, 512, 1_024, 4_096] {
                let nbytes = len.div_ceil(8);
                let mut bm = vec![0u8; nbytes];
                // Mix dense bursts (forcing multi-word renormalization), zero runs, and random bits.
                for (bi, slot) in bm.iter_mut().enumerate() {
                    let raw = if bi % 19 == 0 {
                        0xFFu8
                    } else if bi % 5 == 0 {
                        0x00u8
                    } else {
                        (0..8).fold(0u8, |acc, bit| {
                            acc | (u8::from(rng.random_range(0..100u32) < 12) << bit)
                        })
                    };
                    *slot = if xor_flip { !raw } else { raw };
                }
                let rem = len & 7;
                if rem != 0 {
                    bm[nbytes - 1] &= (1u8 << rem) - 1;
                }

                let payload = byte_rans_payload(&bm, len, xor_flip, table_idx);
                with_each_simd_level(|| {
                    let mut out = vec![MaybeUninit::uninit(); nbytes];
                    let decoded = decode_static_byte_rans(
                        crate::simd::level(),
                        &payload,
                        len,
                        xor_flip,
                        table_idx,
                        &mut out,
                    )?
                    .to_vec();
                    assert_eq!(
                        decoded, bm,
                        "mismatch for table={table_idx}, xor_flip={xor_flip}, len={len}"
                    );
                    Ok(())
                })?;
            }
        }
    }
    Ok(())
}

/// Clustered minority bits (whole `0xFF` bytes at ~10% density) cost far fewer bits under a
/// low-density table than under the table matching the bit density. The encoder must pick a table
/// no worse than the density-matched one.
#[test]
fn test_rans_table_choice_beats_density_table_on_clustered_bits() -> Result<()> {
    let len = 4096usize;
    let mut rng = StdRng::seed_from_u64(0x91A5_0002);
    let bm: Vec<u8> = (0..len / 8)
        .map(|_| {
            if rng.random_range(0..10u32) == 0 {
                0xFF
            } else {
                0
            }
        })
        .collect();
    let k_right: usize = bm.iter().map(|b| b.count_ones() as usize).sum();

    let mut words = Vec::new();
    let mut hdr = Vec::new();
    let mut body = Vec::new();
    write_split_node_bitmap(
        crate::simd::level(),
        &bm,
        len,
        k_right,
        0,
        true,
        true,
        &mut words,
        &mut hdr,
        &mut body,
        0,
    )?;
    let BitmapMarker::Rans { table, .. } = BitmapMarker::from_byte(hdr[0])? else {
        panic!("expected a rANS bitmap");
    };
    let chosen = usize::from(table);

    let density_idx = ((k_right * 128 + len) / (2 * len))
        .saturating_sub(1)
        .min(15);
    let mut chosen_words = Vec::new();
    encode_static_byte_rans_into(
        crate::simd::level(),
        &bm,
        len,
        false,
        chosen,
        &mut chosen_words,
    );
    let mut density_words = Vec::new();
    encode_static_byte_rans_into(
        crate::simd::level(),
        &bm,
        len,
        false,
        density_idx,
        &mut density_words,
    );
    assert_ne!(chosen, density_idx);
    assert!(
        chosen_words.len() < density_words.len(),
        "chosen table {chosen} ({} words) should beat density table {density_idx} ({} words)",
        chosen_words.len(),
        density_words.len()
    );
    Ok(())
}

/// Exercise sparse and rANS bitmaps at root and below it, including both flip directions,
/// relative alignment, subtree skipping and rejection of malformed streams.
#[test]
fn test_pha_block_alignment_and_rejections() -> Result<()> {
    // Root with two leaf pairs, (a, b) and (c, d).
    let tree = PivcoTree::from_bytes(&[
        0x01, 0x01, 0x00, b'a', 0x00, b'b', 0x01, 0x00, b'c', 0x00, b'd',
    ])?;

    let mut enc = ByteEncoder::new();
    let mut dec = ByteDecoder::for_tree(&tree, 4_096);

    // Case A: Root `SparseOnes` (`!both_leaves`, `n = 2048`, `k_right = 5`), Left `Rans` (`flip = true`,
    // mostly `'b'` with ~6% `'a'`), Right `Raw` (`5` items -> `1` byte).
    let mut block_a = Vec::with_capacity(2_048);
    for i in 0..2_048usize {
        if matches!(i, 17 | 400 | 999 | 1500 | 2040) {
            block_a.push(if i % 2 == 0 { b'c' } else { b'd' });
        } else if i % 17 == 3 {
            block_a.push(b'a');
        } else {
            block_a.push(b'b');
        }
    }
    let mut headers_a = Vec::new();
    let mut body_a = Vec::new();
    enc.encode_block(&tree, &block_a, true, &mut headers_a, &mut body_a)?;
    // The root's right count also determines its sparse count.
    assert_eq!(headers_a[0], BitmapMarker::SparseOnes.to_byte());
    assert_eq!(&headers_a[1..3], &5u16.to_le_bytes());
    assert!(matches!(
        BitmapMarker::from_byte(headers_a[3])?,
        BitmapMarker::Rans { flip: true, .. }
    ));

    // Case B: rANS root, then SparseZeros and SparseOnes leaf pairs.
    let mut block_b = Vec::with_capacity(2_200);
    let mut left_seen = 0usize;
    let mut right_seen = 0usize;
    for i in 0..2_200usize {
        if i % 12 == 5 {
            block_b.push(if right_seen == 77 { b'd' } else { b'c' });
            right_seen += 1;
        } else {
            block_b.push(if matches!(left_seen, 13 | 1900) {
                b'a'
            } else {
                b'b'
            });
            left_seen += 1;
        }
    }
    let mut headers_b = Vec::new();
    let mut body_b = Vec::new();
    enc.encode_block(&tree, &block_b, true, &mut headers_b, &mut body_b)?;
    assert!(matches!(
        BitmapMarker::from_byte(headers_b[0])?,
        BitmapMarker::Rans { flip: false, .. }
    ));

    // Case C: the raw root occupies 451 bytes. The left child adds one pad byte and
    // one sparse index, then the right child needs two pad bytes for its rANS states.
    let mut block_c = Vec::with_capacity(3_608);
    let mut l_cnt = 0usize;
    let mut r_cnt = 0usize;
    for i in 0..3_608usize {
        if (i % 2 == 0 && r_cnt < 1_808) || l_cnt >= 1_800 {
            block_c.push(if r_cnt % 19 == 4 { b'd' } else { b'c' });
            r_cnt += 1;
        } else {
            block_c.push(if l_cnt == 777 { b'b' } else { b'a' });
            l_cnt += 1;
        }
    }
    assert_eq!(l_cnt, 1_800);
    assert_eq!(r_cnt, 1_808);
    let mut headers_c = Vec::new();
    let mut body_c = Vec::new();
    enc.encode_block(&tree, &block_c, true, &mut headers_c, &mut body_c)?;
    assert_eq!(headers_c.len(), 9);
    assert_eq!(headers_c[0], BitmapMarker::Raw.to_byte());
    assert_eq!(headers_c[3], BitmapMarker::SparseOnes.to_byte());
    assert!(matches!(
        BitmapMarker::from_byte(headers_c[6])?,
        BitmapMarker::Rans { flip: false, .. }
    ));
    assert_eq!(body_c[451], 0);
    assert_eq!(&body_c[454..456], &[0, 0]);

    for (block, headers, body) in [
        (&block_a, &headers_a, &body_a),
        (&block_b, &headers_b, &body_b),
        (&block_c, &headers_c, &body_c),
    ] {
        // Appending to an unaligned buffer must leave both the prefix and encoded bytes intact.
        assert!(body.len().is_multiple_of(4));
        for offset in 1..=3 {
            let mut h = vec![0xDD; 4 - offset];
            let mut b = vec![0xCC; offset];
            enc.encode_block(&tree, block, true, &mut h, &mut b)?;
            assert!(h[..4 - offset].iter().all(|&v| v == 0xDD));
            assert!(b[..offset].iter().all(|&v| v == 0xCC));
            assert_eq!(&h[4 - offset..], headers);
            assert_eq!(&b[offset..], body);
        }
        let wire = ByteBlock { headers, body };
        let mut exact = vec![0u8; block.len()];
        dec.decode_block(&tree, wire, block.len(), &mut exact)?;
        assert_eq!(&exact, block);
        assert_eq!(
            dec.decode_block_slice(&tree, wire, block.len())?,
            &block[..]
        );

        for (pos, &expected_sym) in block.iter().enumerate() {
            if pos < 8 || pos % 131 == 0 || pos + 1 == block.len() {
                let sym = crate::decode_symbol_at(&tree, wire, block.len(), pos)?;
                assert_eq!(sym, expected_sym, "pos={pos}");
            }
        }

        let enc_container =
            EncodedBytes::encode_with_tree(block, tree.clone(), ByteOptions::op_pha())?;
        // Each nested pair has its own dense bitmap in inspection, even
        // when ordinary decoding places its sparse exceptions directly.
        let layout = crate::inspect::inspect_bytes(&enc_container.to_bytes()?);
        assert!(layout.error.is_none());
        for (node, left, right) in [(1, b'a', b'b'), (2, b'c', b'd')] {
            let pair = layout.blocks[0]
                .bitmaps
                .iter()
                .find(|bm| bm.node == node)
                .unwrap();
            let values = block.iter().filter(|&&b| b == left || b == right);
            for (i, &b) in values.enumerate() {
                assert_eq!((pair.bits[i / 8] >> (i % 8)) & 1, u8::from(b == right));
            }
        }

        // Predicate pushdown (including Range `Lt`/`Gte` since `'a' < 'b' < 'c' < 'd'` is OP!).
        for pred in [
            BytePredicate::Eq(b'a'),
            BytePredicate::Eq(b'd'),
            BytePredicate::Lt(b'c'),
            BytePredicate::Gte(b'b'),
        ] {
            let mask = enc_container.evaluate_predicate(pred)?;
            for (i, &b) in block.iter().enumerate() {
                let got = ((mask[i >> 3] >> (i & 7)) & 1) != 0;
                let want = match pred {
                    BytePredicate::Eq(v) => b == v,
                    BytePredicate::Lt(v) => b < v,
                    BytePredicate::Gte(v) => b >= v,
                    _ => unreachable!(),
                };
                assert_eq!(got, want, "pred {pred:?} at {i}");
            }
        }
    }

    // Skipping the left subtree to reach the right child must still validate all pad bytes.
    let right_pos_in_c = block_c.iter().position(|&b| b >= b'c').unwrap();
    for bad_pad_off in [451, 454, 455] {
        let mut bad_body = body_c.clone();
        bad_body[bad_pad_off] = 0x80;
        let bad = ByteBlock {
            headers: &headers_c,
            body: &bad_body,
        };
        assert!(dec.decode_block_slice(&tree, bad, block_c.len()).is_err());
        assert!(crate::decode_symbol_at(&tree, bad, block_c.len(), right_pos_in_c).is_err());
    }

    // This index fits in the full block but falls just outside the left pair.
    body_c[452..454].copy_from_slice(&(l_cnt as u16).to_le_bytes());
    let bad_pair = ByteBlock {
        headers: &headers_c,
        body: &body_c,
    };
    assert!(
        dec.decode_block_slice(&tree, bad_pair, block_c.len())
            .is_err()
    );

    // Corrupt the right count of the rANS root.
    headers_b[1] ^= 1;
    let bad_nr = ByteBlock {
        headers: &headers_b,
        body: &body_b,
    };
    assert!(
        dec.decode_block_slice(&tree, bad_nr, block_b.len())
            .is_err()
    );
    assert!(crate::decode_symbol_at(&tree, bad_nr, block_b.len(), 0).is_err());

    let two_sym_tree = PivcoTree::from_bytes(&[1, 0, b'a', 0, b'b'])?;
    let sparse_headers = [BitmapMarker::SparseOnes.to_byte(), 2, 0];
    let valid = ByteBlock {
        headers: &sparse_headers,
        body: &[10, 0, 20, 0],
    };
    assert_eq!(
        dec.decode_block_slice(&two_sym_tree, valid, 128)?.len(),
        128
    );
    // Duplicate and out-of-bounds indices.
    for body in [[10, 0, 10, 0], [10, 0, 128, 0]] {
        let bad = ByteBlock {
            headers: &sparse_headers,
            body: &body,
        };
        assert!(dec.decode_block_slice(&two_sym_tree, bad, 128).is_err());
        assert!(crate::decode_symbol_at(&two_sym_tree, bad, 128, 0).is_err());
    }

    // Zero minority counts are invalid, whether explicit at leaf pairs or inferred
    // from an internal node's right count.
    for (marker, right) in [
        (BitmapMarker::SparseOnes, 0),
        (BitmapMarker::SparseZeros, 128),
    ] {
        for (test_tree, count) in [(&two_sym_tree, 0), (&tree, right)] {
            let bad = ByteBlock {
                headers: &[marker.to_byte(), count, 0],
                body: &[],
            };
            assert!(dec.decode_block_slice(test_tree, bad, 128).is_err());
            assert!(crate::decode_symbol_at(test_tree, bad, 128, 0).is_err());
        }
    }

    Ok(())
}

#[test]
fn sparse_leaf_pairs_keep_dense_inspection_and_validate_indices() -> Result<()> {
    let tree = PivcoTree::from_bytes(&[1, 0, 7, 0, 241])?;
    for (common, rare, marker) in [
        (7, 241, BitmapMarker::SparseOnes),
        (241, 7, BitmapMarker::SparseZeros),
    ] {
        for len in [128, 513, 32767] {
            let mut input = vec![common; len];
            input[len - 1] = rare;
            let opts = ByteOptions::op_pha().with_block_size(len);
            let enc = EncodedBytes::encode_with_tree(&input, tree.clone(), opts)?;
            let encoded = enc.as_view().block(0);
            assert_eq!(encoded.headers[0], marker.to_byte());
            assert_eq!(enc.decode()?, input);
            let layout = crate::inspect::inspect_bytes(&enc.to_bytes()?);
            assert!(layout.error.is_none());
            assert_eq!(layout.blocks[0].symbols, input);
            let bits = &layout.blocks[0].bitmaps[0].bits;
            for (i, &b) in input.iter().enumerate() {
                assert_eq!((bits[i / 8] >> (i % 8)) & 1, u8::from(b == 241));
            }
            let mut body = encoded.body.to_vec();
            body[..2].copy_from_slice(&(len as u16).to_le_bytes());
            let corrupt = ByteBlock {
                headers: encoded.headers,
                body: &body,
            };
            assert!(
                ByteDecoder::new()
                    .decode_block_slice(&tree, corrupt, len)
                    .is_err()
            );
        }
    }
    Ok(())
}

#[test]
fn sparse_one_vector_merges_validate_positions_on_both_sides() -> Result<()> {
    with_each_simd_level(|| {
        // The child itself needs a two-vector merge. Exercise both orders of
        // the children, including adjacent exceptions at the output boundaries.
        for leaf_left in [false, true] {
            let child = [1, 1, 0, 1, 0, 2, 1, 0, 3, 0, 4];
            let leaf = [0, 0];
            let mut wire = vec![1];
            if leaf_left {
                wire.extend(leaf);
                wire.extend(child);
            } else {
                wire.extend(child);
                wire.extend(leaf);
            }
            let tree = PivcoTree::from_bytes(&wire)?;
            for (len, count) in [(1025, 4), (32768, 512)] {
                for common_leaf in [false, true] {
                    let mut input = vec![0; len];
                    let mut rank = 0;
                    for (i, sym) in input.iter_mut().enumerate() {
                        // Interior exceptions force several overlapping moves
                        // in addition to the adjacent exceptions at both ends.
                        let rare = i < count / 2 - 1
                            || i > len - count / 2
                            || i == len / 3
                            || i == 2 * len / 3;
                        if rare == common_leaf {
                            *sym = 1 + rank % 4;
                            rank = (rank + 1) % 4;
                        }
                    }
                    let mut hdr = Vec::new();
                    let mut body = Vec::new();
                    ByteEncoder::new().encode_block(&tree, &input, true, &mut hdr, &mut body)?;
                    let marker = if leaf_left == common_leaf {
                        BitmapMarker::SparseOnes
                    } else {
                        BitmapMarker::SparseZeros
                    };
                    assert_eq!(hdr[0], marker.to_byte());
                    let mut dec = ByteDecoder::new();
                    let mut out = vec![0x55; len + 2];
                    let block = ByteBlock {
                        headers: &hdr,
                        body: &body,
                    };
                    assert_eq!(dec.decode_block_slice(&tree, block, len)?, input);
                    dec.decode_block(&tree, block, len, &mut out[1..=len])?;
                    assert_eq!(&out[1..=len], input);
                    // Decreasing final index after several successful moves,
                    // duplicate, too few positions left and out of range.
                    for (slot, bad) in [(count - 1, 0), (1, 0), (1, len - 1), (1, len)] {
                        let mut body = body.clone();
                        body[2 * slot..2 * slot + 2].copy_from_slice(&(bad as u16).to_le_bytes());
                        let block = ByteBlock {
                            headers: &hdr,
                            body: &body,
                        };
                        assert!(dec.decode_block_slice(&tree, block, len).is_err());
                        assert!(
                            dec.decode_block(&tree, block, len, &mut out[1..=len])
                                .is_err()
                        );
                    }
                    assert_eq!((out[0], out[len + 1]), (0x55, 0x55));
                }
            }
        }
        Ok(())
    })
}
