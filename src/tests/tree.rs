// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

use crate::PivcoTree;
use crate::PivcoTreeMode;
use crate::Result;
use alloc::vec;
use alloc::vec::Vec;
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;

#[test]
fn test_tree_wire_roundtrip_and_validation() -> Result<()> {
    let mut counts = [0u64; 256];
    for (s, slot) in counts.iter_mut().enumerate().take(64) {
        *slot = ((s + 1) * 17) as u64;
    }
    for mode in [PivcoTreeMode::Huffman, PivcoTreeMode::OrderPreserving] {
        for allow_flat in [false, true] {
            let tree = PivcoTree::from_histogram(&counts, mode, allow_flat);
            let bytes = tree.to_bytes();
            let decoded = PivcoTree::from_bytes(&bytes)?;
            assert_eq!(tree.rank_to_sym, decoded.rank_to_sym);
            assert_eq!(tree.is_order_preserving(), decoded.is_order_preserving());
            assert_eq!(bytes, decoded.to_bytes());
        }
    }

    // Invalid wire trees must fail cleanly.
    for bad in [
        vec![],
        vec![0x00],                   // truncated leaf
        vec![0x01, 0x00, 1, 0x00, 1], // duplicate symbol
        vec![0x09],                   // reserved opcode
        vec![0x00, 0, 0x00],          // trailing byte
    ] {
        assert!(
            PivcoTree::from_bytes(&bad).is_err(),
            "expected err for {bad:?}"
        );
    }
    // Bounded deserialization rejects symbols at or above the bound, while general
    // byte-alphabet deserialization accepts 0..=255.
    assert!(PivcoTree::from_bytes_bounded(&[0x00, 150], 150).is_err());
    assert_eq!(PivcoTree::from_bytes(&[0x00, 255])?.rank_to_sym(), &[255]);
    Ok(())
}

#[test]
fn test_histogram_matches_naive_counts() {
    let mut rng = StdRng::seed_from_u64(0x6869_7374);
    let uniform: Vec<u8> = (0..200_003).map(|_| rng.random()).collect();
    let skewed: Vec<u8> = (0..150_000)
        .map(|_| {
            if rng.random_range(0..10) == 0 {
                rng.random()
            } else {
                0xC3
            }
        })
        .collect();
    // One symbol filling more than a bin buffer and more than a `u16` round.
    let constant = vec![0x7Fu8; 300_000];
    for (name, input) in [
        ("uniform", &uniform),
        ("skewed", &skewed),
        ("constant", &constant),
    ] {
        for len in [0, 63, 16_384, 65_472, 65_536 + 17, input.len()] {
            let bytes = &input[..len];
            let mut naive = [0u64; 256];
            for &b in bytes {
                naive[usize::from(b)] += 1;
            }
            assert_eq!(crate::histogram(bytes), naive, "{name} len {len}");
        }
    }
}

/// Every unlisted tree opcode is reserved, and the tree parser rejects it.
#[test]
fn test_tree_rejects_reserved_opcodes() {
    for opcode in [0x09u8, 0x40, 0x7F, 0x80, 0xFF] {
        assert!(
            PivcoTree::from_bytes(&[opcode, 0, 0, 0, 0, 0, 0, 0]).is_err(),
            "tree opcode {opcode:#x}"
        );
    }
}

/// Counts near `u64::MAX` must neither overflow the order-preserving split sums nor collide in
/// the packed `(weight << 8) | symbol` sort keys.
#[test]
fn test_tree_handles_huge_counts() -> Result<()> {
    let mut saturated = [1u64; 256];
    saturated[0] = u64::MAX;
    saturated[255] = u64::MAX;
    let mut past_packing = [0u64; 256];
    past_packing[3] = 1 << 56;
    past_packing[7] = (1 << 56) + 1;
    past_packing[9] = 5;
    for counts in [saturated, past_packing] {
        for mode in [PivcoTreeMode::Huffman, PivcoTreeMode::OrderPreserving] {
            let tree = PivcoTree::from_histogram(&counts, mode, true);
            let lens = tree.code_lens();
            for (sym, (&len, &count)) in lens.iter().zip(&counts).enumerate() {
                assert_eq!(len > 0, count > 0, "symbol {sym} in {mode:?}");
            }
            let decoded = PivcoTree::from_bytes(&tree.to_bytes())?;
            assert_eq!(tree.rank_to_sym, decoded.rank_to_sym);
            if mode == PivcoTreeMode::Huffman {
                let heaviest = (0..256).max_by_key(|&s| counts[s]).unwrap();
                let shortest = lens.iter().filter(|&&l| l > 0).min().unwrap();
                assert_eq!(lens[heaviest], *shortest, "{mode:?}");
            }
        }
    }
    Ok(())
}

#[test]
fn test_code_lens_rejects_long_lone_symbol() -> Result<()> {
    let mut lens = [0u8; 256];
    lens[42] = 7;
    assert!(PivcoTree::from_code_lens(&lens, true).is_err());
    lens[42] = 1;
    assert_eq!(PivcoTree::from_code_lens(&lens, true)?.code_lens(), lens);
    Ok(())
}
