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
use crate::ByteDecoder;
use crate::ByteEncoder;
use crate::ByteOptions;
use crate::BytePredicate;
use crate::EncodedBytes;
use crate::PivcoTree;
use crate::Result;
use crate::bitmap_rans::BM_PROB_SCALE;
use crate::bitmap_rans::compute_bernoulli_freqs;
use crate::bitmap_rans::decode_static_byte_rans;
use crate::bitmap_rans::encode_static_byte_rans_into;
use crate::bitmap_rans::encode_static_byte_rans_scalar_into;
use crate::bitmap_rans::write_node_bitmap;
use crate::codec::MAX_BM_BYTES;
use crate::codec::decode_symbol_at_inner;
use crate::codec::prefix_weight_sum;
use crate::tree::NodeWeights;

/// Encodes `bm` (`len` bits) as a byte-rANS payload: initial states, then words in read order.
fn byte_rans_payload(bm: &[u8], len: usize, xor_flip: bool, table_idx: usize) -> Vec<u8> {
    let mut words_rev = Vec::new();
    let states = encode_static_byte_rans_into(bm, len, xor_flip, table_idx, &mut words_rev);
    let mut payload: Vec<u8> = states.iter().flat_map(|s| s.to_le_bytes()).collect();
    payload.extend(words_rev.iter().rev().flat_map(|w| w.to_le_bytes()));
    payload
}

#[test]
fn test_sparse_three_leaf_direct_plan_and_corruption() -> Result<()> {
    with_each_simd_level(|| {
        let mut dec = ByteDecoder::new();
        for (len, count) in [(16_384usize, 129usize), (32_768, 511)] {
            for invert in [false, true] {
                let tree_bytes = if invert {
                    [1, 1, 0, 20, 0, 30, 0, 10]
                } else {
                    [1, 0, 10, 1, 0, 20, 0, 30]
                };
                let tree = PivcoTree::from_bytes(&tree_bytes)?;
                let container = |wire: &[u8]| -> Result<Vec<u8>> {
                    let header = crate::ContainerHeader {
                        features: crate::FormatFeatures::NONE,
                        block_size: len as u16,
                        len: len as u64,
                        tree_len: tree_bytes.len() as u16,
                    };
                    let mut bytes = header.to_bytes()?.to_vec();
                    bytes.extend_from_slice(&tree_bytes);
                    bytes.extend_from_slice(&0u32.to_le_bytes());
                    bytes.extend_from_slice(&(wire.len() as u32).to_le_bytes());
                    bytes.extend_from_slice(wire);
                    Ok(bytes)
                };
                for marker in [
                    BitmapMarker::Raw,
                    BitmapMarker::AllZero,
                    BitmapMarker::AllOne,
                    BitmapMarker::SparseOnes,
                    BitmapMarker::SparseZeros,
                    BitmapMarker::Rans {
                        flip: false,
                        table: 15,
                    },
                    BitmapMarker::Rans {
                        flip: true,
                        table: 15,
                    },
                ] {
                    let parent = if invert {
                        BitmapMarker::SparseZeros
                    } else {
                        BitmapMarker::SparseOnes
                    };
                    let nr = if invert { len - count } else { count };
                    let mut hdr = vec![parent.to_byte()];
                    hdr.extend_from_slice(&(nr as u16).to_le_bytes());
                    hdr.push(marker.to_byte());
                    let positions: Vec<usize> = (0..count).map(|i| i * len / count + 1).collect();
                    let mut body: Vec<u8> = positions
                        .iter()
                        .flat_map(|&i| (i as u16).to_le_bytes())
                        .collect();
                    let mut bits = vec![0u8; count.div_ceil(8)];
                    let mut expected = vec![10; len];
                    for (i, &pos) in positions.iter().enumerate() {
                        let one = match marker {
                            BitmapMarker::AllZero => false,
                            BitmapMarker::AllOne => true,
                            BitmapMarker::SparseOnes => i == 3 || i == count - 2,
                            BitmapMarker::SparseZeros => i != 3 && i != count - 2,
                            _ => i % 3 == 1,
                        };
                        bits[i / 8] |= u8::from(one) << (i % 8);
                        expected[pos] = if one { 30 } else { 20 };
                    }
                    let mut child_start = body.len();
                    match marker {
                        BitmapMarker::Raw => body.extend_from_slice(&bits),
                        BitmapMarker::AllZero | BitmapMarker::AllOne => {}
                        BitmapMarker::SparseOnes | BitmapMarker::SparseZeros => {
                            hdr.extend_from_slice(&2u16.to_le_bytes());
                            body.extend_from_slice(&3u16.to_le_bytes());
                            body.extend_from_slice(&((count - 2) as u16).to_le_bytes());
                        }
                        BitmapMarker::Rans { flip, table } => {
                            let payload = byte_rans_payload(&bits, count, flip, usize::from(table));
                            hdr.extend_from_slice(&(payload.len() as u16).to_le_bytes());
                            body.resize((body.len() + 3) & !3, 0);
                            child_start = body.len();
                            body.extend_from_slice(&payload);
                        }
                    }
                    let child_end = body.len();
                    let mut wire = (hdr.len() as u16).to_le_bytes().to_vec();
                    wire.extend_from_slice(&hdr);
                    wire.resize((wire.len() + 3) & !3, 0);
                    let b0 = wire.len();
                    wire.extend_from_slice(&body);
                    wire.resize((wire.len() + 3) & !3, 0);
                    let mut out = vec![0xA5; len + 6];
                    dec.decode_block(&tree, &wire, len, &mut out[3..3 + len])?;
                    assert_eq!(&out[3..3 + len], &expected);
                    assert_eq!(dec.decode_block_slice(&tree, &wire, len)?, &expected);
                    crate::decompress_bytes_into(&container(&wire)?, &mut out[3..3 + len])?;
                    assert_eq!(&out[3..3 + len], &expected);
                    assert_eq!(&out[..3], &[0xA5; 3]);
                    assert_eq!(&out[3 + len..], &[0xA5; 3]);

                    let mut bads = Vec::new();
                    let mut duplicate = wire.clone();
                    duplicate[b0 + 2..b0 + 4].copy_from_slice(&(positions[0] as u16).to_le_bytes());
                    bads.push(duplicate);
                    let mut oob = wire.clone();
                    oob[b0..b0 + 2].copy_from_slice(&(len as u16).to_le_bytes());
                    bads.push(oob);
                    bads.push(wire[..b0 + 2 * count - 1].to_vec());
                    if child_end > child_start {
                        bads.push(wire[..b0 + child_end - 1].to_vec());
                        let mut corrupt = wire.clone();
                        match marker {
                            BitmapMarker::Raw => corrupt[b0 + child_end - 1] |= 0x80,
                            BitmapMarker::SparseOnes | BitmapMarker::SparseZeros => {
                                corrupt[b0 + child_start + 2..b0 + child_start + 4]
                                    .copy_from_slice(&3u16.to_le_bytes());
                            }
                            BitmapMarker::Rans { .. } => corrupt[b0 + 2 * count] = 1,
                            _ => unreachable!(),
                        }
                        bads.push(corrupt);
                    }
                    for bad in bads {
                        assert!(
                            dec.decode_block(&tree, &bad, len, &mut out[3..3 + len])
                                .is_err()
                        );
                        assert!(dec.decode_block_slice(&tree, &bad, len).is_err());
                        assert!(
                            crate::decompress_bytes_into(&container(&bad)?, &mut out[3..3 + len])
                                .is_err()
                        );
                        assert_eq!(&out[..3], &[0xA5; 3]);
                        assert_eq!(&out[3 + len..], &[0xA5; 3]);
                    }
                }
            }
        }
        // Exercise the same operation below a nontrivial root, in both ping-pong arenas.
        let nested =
            PivcoTree::from_bytes(&[1, 1, 0, 10, 1, 0, 20, 0, 30, 1, 1, 0, 40, 0, 50, 0, 60])?;
        let input: Vec<u8> = (0..32_768)
            .map(|i| match i % 256 {
                0 => {
                    if i % 512 == 0 {
                        20
                    } else {
                        30
                    }
                }
                1 => {
                    if i % 512 == 1 {
                        40
                    } else {
                        50
                    }
                }
                _ => {
                    if i % 2 == 0 {
                        10
                    } else {
                        60
                    }
                }
            })
            .collect();
        for block_size in [16_384, 32_768] {
            let encoded = EncodedBytes::encode_with_tree(
                &input,
                nested.clone(),
                ByteOptions::pha().with_block_size(block_size),
            )?;
            assert_eq!(crate::decompress_bytes(&encoded.to_bytes()?)?, input);
            assert_eq!(encoded.decode()?, input);
        }
        Ok(())
    })
}

#[test]
fn test_static_bernoulli_table_invariants() {
    for p_num in 1u64..=16 {
        let freqs = compute_bernoulli_freqs(p_num);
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
        let mut truncated = payload.clone();
        truncated.truncate(payload.len() - 2);
        let mut corrupt = payload.clone();
        let mid = usize::midpoint(payload.len(), 128).min(payload.len() - 1);
        corrupt[mid] ^= 0x5A;

        let decode = |payload: &[u8]| -> Result<Vec<u8>> {
            let mut out = vec![MaybeUninit::uninit(); bm.len()];
            Ok(decode_static_byte_rans(payload, len, xor_flip, table_idx, &mut out)?.to_vec())
        };
        let simd = (
            decode(&payload)?,
            decode(&truncated).ok(),
            decode(&corrupt).ok(),
        );
        assert_eq!(simd.0, bm, "len={len}");
        assert!(simd.1.is_none(), "len={len}: truncated stream decoded");
        with_each_simd_level(|| {
            let level = (
                decode(&payload)?,
                decode(&truncated).ok(),
                decode(&corrupt).ok(),
            );
            assert_eq!(level, simd, "len={len}");
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
fn test_byte_rans_encode_is_identical_at_every_simd_level() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x7261_6e73);
    let mut cases = Vec::new();
    for len in [
        0usize, 1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 255, 256, 257, 511, 512, 1000, 4096, 32_768,
    ] {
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
            let states = encode_static_byte_rans_into(bm, *len, *xor_flip, *table_idx, &mut words);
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
                    let decoded =
                        decode_static_byte_rans(&payload, len, xor_flip, table_idx, &mut out)?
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
    write_node_bitmap(
        &bm, len, k_right, 0, true, true, &mut words, &mut hdr, &mut body, 0,
    );
    let BitmapMarker::Rans { table, .. } = BitmapMarker::from_byte(hdr[0])? else {
        panic!("expected a rANS bitmap");
    };
    let chosen = usize::from(table);

    let density_idx = ((k_right * 128 + len) / (2 * len))
        .saturating_sub(1)
        .min(15);
    let mut chosen_words = Vec::new();
    encode_static_byte_rans_into(&bm, len, false, chosen, &mut chosen_words);
    let mut density_words = Vec::new();
    encode_static_byte_rans_into(&bm, len, false, density_idx, &mut density_words);
    assert_ne!(chosen, density_idx);
    assert!(
        chosen_words.len() < density_words.len(),
        "chosen table {chosen} ({} words) should beat density table {density_idx} ({} words)",
        chosen_words.len(),
        density_words.len()
    );
    Ok(())
}

/// Exercises Inside-Block Split `SparseOnes`, `SparseZeros`, and `Rans` (`flip = false` and
/// `flip = true`) across `both_leaves` and `!both_leaves`, body alignment pads (`1`..`3` bytes),
/// `skip_subtree`, `RootBmCache` + `prefix_weight_sum`, `evaluate_predicate`, and strict corrupt
/// pad/count/index/state rejections.
#[test]
fn test_inside_block_split_pha_framing_alignment_and_rejections() -> Result<()> {
    // 4-symbol balanced tree: root(Internal(Leaf('a'), Leaf('b')), Internal(Leaf('c'), Leaf('d'))).
    // Root has `!both_leaves`, left child ('a','b') has `both_leaves`, right child ('c','d') has `both_leaves`.
    let tree = PivcoTree::from_bytes(&[
        0x01, 0x01, 0x00, b'a', 0x00, b'b', 0x01, 0x00, b'c', 0x00, b'd',
    ])?;

    let mut per_sym = [0u8; 256];
    per_sym[usize::from(b'a')] = 1;
    per_sym[usize::from(b'b')] = 3;
    per_sym[usize::from(b'c')] = 7;
    per_sym[usize::from(b'd')] = 11;
    let weights = NodeWeights::new(&tree, &per_sym);

    // 1. Construct a block where:
    //    - Root (`n = 2_056`, `!both_leaves`): `10` values go right (`SparseOnes` at `!both_leaves`!
    //      Notice NO second `u16` in `node_headers`!) and `2_046` values go left!
    //      Wait: also test when root is `Raw` of odd byte length (`21` bytes = `168` values)
    //      followed by `SparseZeros` on left (`140` values, `1` zero -> `b = 21`, `pad = 1`!)
    //      and `Rans` on right (`1,600` values -> `pad = (4 - (b & 3)) & 3`!).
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
    let mut wire_a = Vec::new();
    enc.encode_block(&tree, &block_a, true, &mut wire_a)?;
    // Root marker must be `SparseOnes` (`0x03`), `n_right = 5` (`05 00`), followed immediately by
    // Left's `Rans` marker (`0xC0..=0xCF`, `flip = true`) with NO second `u16` count for root!
    assert_eq!(wire_a[2], BitmapMarker::SparseOnes.to_byte());
    assert_eq!(&wire_a[3..5], &5u16.to_le_bytes());
    assert!(matches!(
        BitmapMarker::from_byte(wire_a[5])?,
        BitmapMarker::Rans { flip: true, .. }
    ));

    // Case B: Root `Rans` (`!both_leaves`, `n = 2_200`, ~8% right -> `176` right, `2,024` left),
    // Left `SparseZeros` (`2,024` items, mostly `'b'` with `2` `'a'`s), Right `SparseOnes` (`176`
    // items, mostly `'c'` with `1` `'d'`). Also exercises `RootBmCache` on a `!both_leaves` root!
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
    let mut wire_b = Vec::new();
    enc.encode_block(&tree, &block_b, true, &mut wire_b)?;
    assert!(matches!(
        BitmapMarker::from_byte(wire_b[2])?,
        BitmapMarker::Rans { flip: false, .. }
    ));

    // Case C: Odd-byte `Raw` at root (`n = 3_608` -> `451` raw bytes, `b = 451`, `451 & 1 == 1`!),
    // Left (`n_left = 1_800`) is `SparseOnes` (`1` `'b'` -> forces 1 zero pad byte at `b = 451`,
    // advancing `b` to `452 + 2 = 454`, where `454 & 3 == 2`!), and Right (`n_right = 1_808`) is
    // `Rans` (forces `2` zero pad bytes at `b = 454..456`!).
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
    let mut wire_c = Vec::new();
    enc.encode_block(&tree, &block_c, true, &mut wire_c)?;
    // Verify exact header layout of `wire_c`:
    // hdr[0] = Raw (0x00), hdr[1..3] = 1808, hdr[3] = SparseOnes (0x03), hdr[4..6] = 1,
    // hdr[6] = Rans (0x83), hdr[7..9] = coded_len -> hdr_len = 9, b0 = (2 + 9 + 3) & !3 = 12!
    let hdr_len_c = usize::from(u16::from_le_bytes([wire_c[0], wire_c[1]]));
    assert_eq!(hdr_len_c, 9);
    assert_eq!(wire_c[2], BitmapMarker::Raw.to_byte());
    assert_eq!(wire_c[2 + 3], BitmapMarker::SparseOnes.to_byte());
    assert!(matches!(
        BitmapMarker::from_byte(wire_c[2 + 6])?,
        BitmapMarker::Rans { flip: false, .. }
    ));
    let b0_c = (2 + hdr_len_c + 3) & !3;
    assert_eq!(b0_c, 12);
    let sparse_pad_off = b0_c + 451;
    let rans_pad_off0 = b0_c + 454;
    let rans_pad_off1 = b0_c + 455;
    assert_eq!(wire_c[sparse_pad_off], 0x00);
    assert_eq!(wire_c[rans_pad_off0], 0x00);
    assert_eq!(wire_c[rans_pad_off1], 0x00);

    // Verify all 3 blocks across decode_block, decode_block_slice, decode_symbol_at (+ RootBmCache
    // + prefix_weight_sum), and EncodedBytes::evaluate_predicate!
    let mut bm_scratch = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
    let mut root_cache = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
    for (block, wire) in [
        (&block_a, &wire_a),
        (&block_b, &wire_b),
        (&block_c, &wire_c),
    ] {
        let mut exact = vec![0u8; block.len()];
        dec.decode_block(&tree, wire, block.len(), &mut exact)?;
        assert_eq!(&exact, block);
        assert_eq!(
            dec.decode_block_slice(&tree, wire, block.len())?,
            &block[..]
        );

        // Test `decode_symbol_at_inner` with `RootBmCache` + `prefix_weight_sum`!
        let mut running = 0usize;
        for (pos, &expected_sym) in block.iter().enumerate() {
            running += usize::from(per_sym[usize::from(expected_sym)]);
            if pos < 8 || pos % 131 == 0 || pos + 1 == block.len() {
                let mut after_hcur = 0usize;
                let mut after_bcur = 0usize;
                let mut cached_nr = 0usize;
                let (sym, did_cache) = decode_symbol_at_inner(
                    &tree,
                    wire,
                    block.len(),
                    pos,
                    &mut bm_scratch,
                    Some((
                        &mut root_cache,
                        &mut after_hcur,
                        &mut after_bcur,
                        &mut cached_nr,
                    )),
                )?;
                assert_eq!(sym, expected_sym, "pos={pos}");
                let cached_arg = did_cache.then(|| {
                    let nbytes = block.len().div_ceil(8);
                    // SAFETY: `did_cache == true` guarantees `root_cache[..nbytes]` was initialized.
                    let slice = unsafe {
                        core::slice::from_raw_parts(root_cache.as_ptr().cast::<u8>(), nbytes)
                    };
                    (slice, after_hcur, after_bcur, cached_nr)
                });
                let sum_cached = prefix_weight_sum(
                    &tree,
                    &weights,
                    block.len(),
                    pos + 1,
                    cached_arg,
                    wire,
                    &mut bm_scratch,
                )?;
                let sum_fresh = prefix_weight_sum(
                    &tree,
                    &weights,
                    block.len(),
                    pos + 1,
                    None,
                    wire,
                    &mut bm_scratch,
                )?;
                assert_eq!(sum_cached, running, "cached prefix sum at {}", pos + 1);
                assert_eq!(sum_fresh, running, "fresh prefix sum at {}", pos + 1);
            }
        }

        // Predicate pushdown (including Range `Lt`/`Gte` since `'a' < 'b' < 'c' < 'd'` is OP!).
        let enc_container =
            EncodedBytes::encode_with_tree(block, tree.clone(), ByteOptions::op_pha())?;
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

    // 2. Non-zero alignment pad bytes in `body` (`Sparse*` 1-byte pad AND `Rans` 2-byte pad)
    //    MUST be rejected by `decode_block`, `decode_symbol_at` (including when skipping the left
    //    `SparseOnes` subtree to reach a right `'c'`/`'d'`!), `prefix_weight_sum`, and spine eval!
    let right_pos_in_c = block_c.iter().position(|&b| b >= b'c').unwrap();
    for bad_pad_off in [sparse_pad_off, rans_pad_off0, rans_pad_off1] {
        let mut bad = wire_c.clone();
        bad[bad_pad_off] = 0x80;
        assert!(dec.decode_block_slice(&tree, &bad, block_c.len()).is_err());
        assert!(crate::decode_symbol_at(&tree, &bad, block_c.len(), right_pos_in_c).is_err());
        assert!(
            prefix_weight_sum(
                &tree,
                &weights,
                block_c.len(),
                block_c.len(),
                None,
                &bad,
                &mut bm_scratch
            )
            .is_err()
        );
    }

    // 3. Corrupt `!both_leaves` `n_right` on a `Rans` root (`wire_b[3..5]`) must be rejected!
    let mut bad_nr = wire_b.clone();
    bad_nr[3] ^= 1;
    assert!(
        dec.decode_block_slice(&tree, &bad_nr, block_b.len())
            .is_err()
    );
    assert!(crate::decode_symbol_at(&tree, &bad_nr, block_b.len(), 0).is_err());

    // 4. Corrupt `SparseOnes` duplicate / out-of-bounds indices must be rejected!
    let two_sym_tree = PivcoTree::from_bytes(&[0x01, 0x00, b'a', 0x00, b'b'])?;
    // Valid 2-entry SparseOnes for n = 128 (`2 * 64 <= 128`): positions [10, 20].
    let valid_sparse2 = [
        0x03u8, 0x00, 0x03, 0x02, 0x00, 0x00, 0x00, 0x00, 10, 0, 20, 0,
    ];
    assert_eq!(
        dec.decode_block_slice(&two_sym_tree, &valid_sparse2, 128)?
            .len(),
        128
    );
    // Duplicate [10, 10] -> reject!
    let mut dup_sparse = valid_sparse2;
    dup_sparse[10] = 10;
    assert!(
        dec.decode_block_slice(&two_sym_tree, &dup_sparse, 128)
            .is_err()
    );
    assert!(crate::decode_symbol_at(&two_sym_tree, &dup_sparse, 128, 0).is_err());
    // Out-of-bounds [10, 128] -> reject!
    let mut oob_sparse = valid_sparse2;
    oob_sparse[10] = 128;
    assert!(
        dec.decode_block_slice(&two_sym_tree, &oob_sparse, 128)
            .is_err()
    );
    assert!(crate::decode_symbol_at(&two_sym_tree, &oob_sparse, 128, 0).is_err());

    // 5. Non-canonical `SparseOnes` / `SparseZeros` with `count == 0` must be rejected!
    for marker in [
        BitmapMarker::SparseOnes.to_byte(),
        BitmapMarker::SparseZeros.to_byte(),
    ] {
        let zero_sparse_both_leaves = [0x03u8, 0x00, marker, 0x00, 0x00, 0x00, 0x00, 0x00];
        assert!(
            dec.decode_block_slice(&two_sym_tree, &zero_sparse_both_leaves, 128)
                .is_err()
        );
        assert!(crate::decode_symbol_at(&two_sym_tree, &zero_sparse_both_leaves, 128, 0).is_err());
    }
    // `!both_leaves` root with `SparseOnes` (`n_right = 0` => `count = 0`) and `SparseZeros`
    // (`n_right = 128` => `count = 0`) must also be rejected.
    let zero_sparse_ones_root = [
        0x03u8,
        0x00,
        BitmapMarker::SparseOnes.to_byte(),
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
    ];
    assert!(
        dec.decode_block_slice(&tree, &zero_sparse_ones_root, 128)
            .is_err()
    );
    assert!(crate::decode_symbol_at(&tree, &zero_sparse_ones_root, 128, 0).is_err());
    let zero_sparse_zeros_root = [
        0x03u8,
        0x00,
        BitmapMarker::SparseZeros.to_byte(),
        128,
        0x00,
        0x00,
        0x00,
        0x00,
    ];
    assert!(
        dec.decode_block_slice(&tree, &zero_sparse_zeros_root, 128)
            .is_err()
    );
    assert!(crate::decode_symbol_at(&tree, &zero_sparse_zeros_root, 128, 0).is_err());

    Ok(())
}

#[test]
fn test_fused_rans_merge_bounds_tails_and_aliases() -> Result<()> {
    fn check<const INVERT: bool>(bm: &[u8], len: usize, flip: bool, table: usize) -> Result<()> {
        let payload = byte_rans_payload(bm, len, flip, table);
        let merge = crate::bitmap_rans::RansMerge {
            payload: &payload,
            len,
            flip,
            table,
            constant: 199,
        };
        let count = (0..len)
            .filter(|&i| (bm[i / 8] >> (i % 8) & 1 != 0) ^ INVERT)
            .count();
        let values: Vec<u8> = (0..count).map(|i| (i * 17 + 31) as u8).collect();
        for readable in [0, count / 2, count, count + 300] {
            let mut input = values.clone();
            input.resize(readable, 73);
            let mut index = 0;
            let expected: Vec<u8> = (0..len)
                .map(|i| {
                    if (bm[i / 8] >> (i % 8) & 1 != 0) ^ INVERT {
                        let value = input.get(index).copied().unwrap_or(0);
                        index += 1;
                        value
                    } else {
                        199
                    }
                })
                .collect();
            let mut out = vec![211; len + 31];
            assert_eq!(
                merge.write_output::<INVERT>(&input, &mut out[..len])?,
                count
            );
            assert_eq!(&out[..len], expected);
            assert!(out[len..].iter().all(|&b| b == 211));
        }
        let dst = 13;
        let src = dst + len - count;
        let mut arena = vec![211; dst + len + 32];
        arena[src..src + count].copy_from_slice(&values);
        let mut expected = vec![0; len];
        merge.write_output::<INVERT>(&values, &mut expected)?;
        assert_eq!(merge.in_arena::<INVERT>(dst, src, &mut arena)?, count);
        assert_eq!(&arena[dst..dst + len], expected);
        assert!(
            arena[..dst]
                .iter()
                .chain(arena[dst + len..].iter())
                .all(|&b| b == 211)
        );
        // Both decoders must reject truncated states/words, trailing words and invalid states.
        let mut corruptions = vec![
            payload[..127].to_vec(),
            payload[..payload.len() - 1].to_vec(),
        ];
        let mut trailing = payload.clone();
        trailing.extend([0, 0]);
        corruptions.push(trailing);
        let mut bad_state = payload.clone();
        bad_state[..4].fill(0);
        corruptions.push(bad_state);
        if payload.len() > 128 {
            corruptions.push(payload[..payload.len() - 2].to_vec());
        }
        for bad in corruptions {
            let mut scratch = vec![MaybeUninit::uninit(); len.div_ceil(8)];
            assert!(decode_static_byte_rans(&bad, len, flip, table, &mut scratch).is_err());
            let corrupt = crate::bitmap_rans::RansMerge {
                payload: &bad,
                ..merge
            };
            assert!(
                corrupt
                    .write_output::<INVERT>(&values, &mut expected)
                    .is_err()
            );
        }
        Ok(())
    }
    with_each_simd_level(|| {
        for table in [0, 7, 15] {
            for flip in [false, true] {
                for len in [0usize, 1, 7, 8, 63, 255, 256, 257, 511, 1025, 8191, 32768] {
                    for dense in [false, true] {
                        let bm: Vec<u8> = (0..len.div_ceil(8))
                            .map(|i| {
                                if dense {
                                    (i * 37 + 13) as u8
                                } else {
                                    u8::from(i % 17 == 0)
                                }
                            })
                            .collect();
                        check::<false>(&bm, len, flip, table)?;
                        check::<true>(&bm, len, flip, table)?;
                    }
                }
            }
        }
        Ok(())
    })
}

#[test]
fn test_fused_rans_plan_root_and_nested() -> Result<()> {
    with_each_simd_level(|| {
        for tree_bytes in [
            vec![1, 0, 10, 1, 0, 20, 1, 0, 30, 0, 40],
            vec![1, 1, 1, 0, 30, 0, 40, 0, 20, 0, 10],
            vec![1, 1, 0, 10, 1, 0, 20, 1, 0, 30, 0, 40, 0, 50],
        ] {
            let tree = PivcoTree::from_bytes(&tree_bytes)?;
            for len in [4095, 4096, 32768] {
                let input: Vec<u8> = (0..len)
                    .map(|i| {
                        if tree_bytes.len() > 11 && i % 5 == 0 {
                            50
                        } else {
                            match i % 37 {
                                0 => 20,
                                1 => 30,
                                2 => 40,
                                _ => 10,
                            }
                        }
                    })
                    .collect();
                let encoded =
                    EncodedBytes::encode_with_tree(&input, tree.clone(), ByteOptions::pha())?;
                let wire = encoded.to_bytes()?;
                assert_eq!(encoded.decode()?, input);
                assert_eq!(crate::decompress_bytes(&wire)?, input);
                let mut encoder = ByteEncoder::new();
                let mut block = vec![];
                encoder.encode_block(&tree, &input, true, &mut block)?;
                let mut decoder = ByteDecoder::new();
                let mut output = vec![0; len];
                decoder.decode_block(&tree, &block, len, &mut output)?;
                assert_eq!(output, input);
                assert_eq!(decoder.decode_block_slice(&tree, &block, len)?, input);
                // Corrupt each rANS framing count in the root case without touching payloads.
                if tree_bytes.len() == 11 {
                    assert!(matches!(
                        BitmapMarker::from_byte(block[2])?,
                        BitmapMarker::Rans { .. }
                    ));
                    let nr = u16::from_le_bytes([block[3], block[4]]);
                    block[3..5].copy_from_slice(&(nr + 1).to_le_bytes());
                    assert!(
                        decoder
                            .decode_block(&tree, &block, len, &mut output)
                            .is_err()
                    );
                }
            }
        }
        Ok(())
    })
}
