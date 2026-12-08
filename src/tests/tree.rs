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
fn full_capacity_order_preserving_tree_has_forced_depths() -> Result<()> {
    for depth in 2..=8u8 {
        let n = 1usize << depth;
        let mut counts = [0u64; 256];
        for i in 0..n {
            // Sparse symbols and extreme, unequal weights cannot change the unique shape.
            counts[i * (256 / n)] = match i % 4 {
                0 => 1,
                1 => u64::MAX,
                2 => 1 << (i % 63),
                _ => 17,
            };
        }
        for flat in [false, true] {
            let tree = PivcoTree::from_histogram_with_max_depth(
                &counts,
                PivcoTreeMode::OrderPreserving,
                flat,
                depth,
            )?;
            for (count, len) in counts.iter().zip(tree.code_lens()) {
                assert_eq!(len, if *count == 0 { 0 } else { depth });
            }
            assert_eq!(PivcoTree::from_bytes(&tree.to_bytes())?, tree);
        }
    }
    Ok(())
}

pub(super) fn unused_metadata_cases() -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let mut uniform = vec![0x0A];
    uniform.extend_from_slice(&[0x88; 128]);
    let mut varied = uniform.clone();
    varied[1] = 0x87;
    varied[128] = 0x99;
    let mut flat8 = vec![8];
    flat8.extend((0..256usize).map(|i| (i * 73 + 19) as u8));
    let mut deepest = Vec::new();
    for symbol in 0..crate::tree::MAX_TREE_DEPTH {
        deepest.extend_from_slice(&[1, 0, symbol]);
    }
    deepest.extend_from_slice(&[0, crate::tree::MAX_TREE_DEPTH]);
    let mut flat_boundary = Vec::new();
    for symbol in 0..9 {
        flat_boundary.extend_from_slice(&[1, 0, symbol]);
    }
    flat_boundary.extend_from_slice(&[2, 200, 201, 202, 203]);
    let valid = vec![
        vec![0, 17],
        vec![1, 0, 17, 0, 99],
        vec![2, 17, 9, 3, 200],
        flat8,
        uniform.clone(),
        varied,
        deepest.clone(),
        flat_boundary.clone(),
        PivcoTree::from_histogram(&[1; 256], PivcoTreeMode::Huffman, false).to_bytes(),
    ];
    let mut too_many = vec![1, 8];
    too_many.extend(0..=255);
    too_many.extend_from_slice(&[2, 0, 1, 2, 3]);
    let mut nested_nibbles = vec![1, 0, 55];
    nested_nibbles.extend_from_slice(&uniform);
    let mut too_deep = vec![1, 0, 254];
    too_deep.extend_from_slice(&deepest);
    let mut flat_too_deep = vec![1, 0, 254];
    flat_too_deep.extend_from_slice(&flat_boundary);
    let mut bad = vec![
        vec![],
        vec![0],
        vec![0, 17, 0],
        vec![1, 0, 17],
        vec![9],
        vec![255],
        vec![1, 0, 17, 0, 17],
        vec![2, 0, 1, 2, 2],
        vec![1, 0, 7, 2, 7, 8, 9, 10],
        too_many,
        nested_nibbles,
        too_deep,
        flat_too_deep,
    ];
    for value in [0x87, 0x89, 0x8F] {
        let mut bytes = uniform.clone();
        bytes[1] = value;
        bad.push(bytes);
    }
    let mut empty = vec![0x0A; 129];
    empty[1..].fill(0);
    bad.push(empty.clone());
    empty[1] = 1;
    bad.push(empty);
    bad.push(uniform[..128].to_vec());
    uniform.push(0);
    bad.push(uniform);
    (valid, bad)
}

#[test]
fn test_unused_tree_validation_matches_full_parser() {
    let mut scratch = PivcoTree::placeholder();
    let mut check = |bytes: &[u8]| {
        assert_eq!(
            scratch.validate_unused_for_decode(bytes).is_ok(),
            PivcoTree::from_bytes(bytes).is_ok(),
            "validation differs for {} bytes: {:?}",
            bytes.len(),
            &bytes[..bytes.len().min(16)],
        );
    };
    let (valid, bad) = unused_metadata_cases();
    for bytes in &valid {
        assert!(PivcoTree::from_bytes(bytes).is_ok());
        check(bytes);
        for end in 0..bytes.len() {
            check(&bytes[..end]);
        }
    }
    for bytes in &bad {
        assert!(PivcoTree::from_bytes(bytes).is_err());
        check(bytes);
    }
    let mut rng = StdRng::seed_from_u64(0x71EE_C0DE);
    for _ in 0..2_048 {
        let mut bytes = valid[rng.random_range(0..valid.len())].clone();
        for _ in 0..rng.random_range(1..=4) {
            let index = rng.random_range(0..bytes.len());
            bytes[index] = rng.random();
        }
        check(&bytes);
    }
}

#[test]
fn test_stratified_histogram_preserves_samples_and_run_guard() -> Result<()> {
    super::with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0x57A7_1F1E);
        let mut saw_narrow_mixed = false;
        let mut saw_wide_mixed = false;
        for len in [32_768usize, 32_769, 65_535, 65_536, 131_071] {
            for alphabet in [1usize, 2, 4, 5, 8, 9, 16, 256] {
                let mut data: Vec<u8> = (0..len)
                    .map(|_| (rng.random_range(0..alphabet) as u8).wrapping_mul(85))
                    .collect();
                for correlated in [false, true] {
                    if correlated {
                        // Long enough runs remain visible despite the sampler's jitter.
                        for block in data.as_chunks_mut::<128>().0 {
                            block[..64].fill(0);
                        }
                    }
                    let slices = if len >= 65_536 { 128 } else { 64 };
                    let bucket = len / slices;
                    let room = bucket - 192;
                    let offsets: Vec<usize> = (0usize..slices)
                        .map(|s| {
                            if s == slices - 1 {
                                len - 192
                            } else {
                                s * bucket
                                    + ((s.wrapping_mul(0x9E37_79B9) >> 16) & 0xFFFF) * room / 65_536
                            }
                        })
                        .collect();
                    let eq_pairs = offsets
                        .iter()
                        .step_by(slices / 8)
                        .flat_map(|&off| data[off..off + 192].as_chunks::<16>().0.iter())
                        .filter(|pair| pair[..8] == pair[8..])
                        .count();
                    let probe_alphabet = offsets
                        .iter()
                        .step_by(slices / 8)
                        .flat_map(|&off| data[off..off + 192].iter().copied())
                        .fold([false; 256], |mut seen, byte| {
                            seen[usize::from(byte)] = true;
                            seen
                        })
                        .iter()
                        .filter(|&&seen| seen)
                        .count();
                    let mixed = (9..78).contains(&eq_pairs);
                    saw_narrow_mixed |= mixed && probe_alphabet <= 4;
                    saw_wide_mixed |= mixed && probe_alphabet > 4;
                    let mut expected = [0u64; 256];
                    for off in offsets {
                        for &b in &data[off..off + 192] {
                            expected[usize::from(b)] += 1;
                        }
                    }
                    let sample_len = (192 * slices) as u64;
                    for n in &mut expected {
                        if *n != 0 {
                            *n = ((*n * len as u64 + sample_len / 2) / sample_len).max(1);
                        }
                    }
                    for writer in [false, true] {
                        let mut got = [17u64; 256];
                        let active = if writer {
                            crate::tree::sample_histogram_stratified_for_writer(&data, &mut got)
                        } else {
                            crate::tree::sample_histogram_stratified(&data, &mut got)
                        };
                        if mixed && (!writer || probe_alphabet > 4) {
                            assert_eq!(active, None);
                            assert_eq!(got, [17u64; 256]);
                        } else {
                            assert_eq!(
                                got, expected,
                                "len={len} alphabet={alphabet} writer={writer}"
                            );
                            assert_eq!(active, Some(expected.iter().filter(|&&n| n != 0).count()));
                        }
                    }
                }
            }
        }
        assert!(saw_narrow_mixed && saw_wide_mixed);
        Ok(())
    })
}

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
    for opcode in [0x09u8, 0x0B, 0x40, 0x7F, 0x80, 0xFF] {
        assert!(
            PivcoTree::from_bytes(&[opcode, 0, 0, 0, 0, 0, 0, 0]).is_err(),
            "tree opcode {opcode:#x}"
        );
    }
}

/// Counts near `u64::MAX` must neither overflow the order-preserving DP sums nor collide in
/// leaf sort keys.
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

pub(super) fn verify_kraft_and_depth(
    tree: &PivcoTree,
    counts: &[u64; crate::MAX_SYMBOLS],
    max_syms: usize,
    max_depth: u8,
) -> Result<()> {
    let lens = tree.code_lens();
    let mut max_len = 0u8;
    let mut n_coded = 0usize;
    for (sym, &len) in lens.iter().enumerate() {
        if counts[sym] > 0 {
            assert!(
                (1..=max_depth).contains(&len),
                "active symbol {sym} has invalid code length {len} (max {max_depth})"
            );
        }
        if len > 0 {
            assert!(
                sym < max_syms,
                "coded symbol {sym} exceeds max_syms {max_syms}"
            );
            assert!(len <= max_depth);
            max_len = max_len.max(len);
            n_coded += 1;
        }
    }
    if n_coded >= 2 {
        let scale = 1u64 << max_len;
        let kraft: u64 = lens
            .iter()
            .filter(|&&l| l > 0)
            .map(|&l| 1u64 << (max_len - l))
            .sum();
        assert_eq!(kraft, scale, "Kraft sum mismatch");
    }
    let wire = tree.to_bytes();
    let decoded = PivcoTree::from_bytes_bounded(&wire, max_syms)?;
    assert_eq!(decoded, *tree);
    if n_coded >= 2 {
        let from_lens = PivcoTree::from_code_lens(&lens, true)?;
        let rebuilt_sum: u64 = from_lens
            .code_lens()
            .iter()
            .filter(|&&l| l > 0)
            .map(|&l| 1u64 << (max_len - l))
            .sum();
        assert_eq!(rebuilt_sum, 1u64 << max_len);
    }
    Ok(())
}

fn weighted_path_len(tree: &PivcoTree, counts: &[u64; crate::MAX_SYMBOLS]) -> u128 {
    let lens = tree.code_lens();
    counts
        .iter()
        .enumerate()
        .filter(|&(_, &w)| w > 0)
        .map(|(sym, &w)| u128::from(w) * u128::from(lens[sym]))
        .sum()
}

/// Reference `O(n^3 * D)` brute-force height-limited alphabetic DP (no Knuth-Yao pruning)
/// used to verify exact optimality of `OrderPreserving` tree construction.
fn reference_limited_alphabetic_cost(active: &[(u8, u64)], max_depth: u8) -> u128 {
    let n = active.len();
    if n <= 1 {
        return 0;
    }
    let mut prefix = vec![0u128; n + 1];
    for (i, &(_, w)) in active.iter().enumerate() {
        prefix[i + 1] = prefix[i] + u128::from(w.max(1));
    }
    let mut prev = vec![u128::MAX / 4; n * n];
    for i in 0..n {
        prev[i * n + i] = 0;
    }
    for _ in 1..=max_depth {
        let mut curr = vec![u128::MAX / 4; n * n];
        for i in 0..n {
            curr[i * n + i] = 0;
        }
        for len in 2..=n {
            for i in 0..=(n - len) {
                let j = i + len - 1;
                let w_ij = prefix[j + 1] - prefix[i];
                let mut best = u128::MAX / 4;
                for k in i..j {
                    let cand = prev[i * n + k].saturating_add(prev[(k + 1) * n + j]);
                    if cand < best {
                        best = cand;
                    }
                }
                if best < u128::MAX / 8 {
                    curr[i * n + j] = w_ij + best;
                }
            }
        }
        prev = curr;
    }
    prev[n - 1]
}

fn greedy_alphabetic_cost(active_sorted: &[(u8, u64)], depth: u8, max_depth: u8) -> u128 {
    let n = active_sorted.len();
    if n <= 1 {
        return u128::from(active_sorted.first().map_or(0, |&(_, w)| w)) * u128::from(depth.max(1));
    }
    if n == 2 {
        return (u128::from(active_sorted[0].1) + u128::from(active_sorted[1].1))
            * u128::from(depth + 1);
    }
    let remaining_child_depth = max_depth.saturating_sub(depth + 1);
    let max_child_leaves = 1usize << remaining_child_depth;
    let min_split = n.saturating_sub(max_child_leaves).max(1);
    let max_split = max_child_leaves.min(n - 1);

    let total: u128 = active_sorted.iter().map(|&(_, w)| u128::from(w)).sum();
    let half = total / 2;
    let mut cum: u128 = active_sorted[..min_split - 1]
        .iter()
        .map(|&(_, w)| u128::from(w))
        .sum();
    let mut best_split = min_split;
    let mut best_diff = u128::MAX;
    for split in min_split..=max_split {
        cum += u128::from(active_sorted[split - 1].1);
        let diff = cum.abs_diff(half);
        if diff < best_diff {
            best_diff = diff;
            best_split = split;
        }
    }
    greedy_alphabetic_cost(&active_sorted[..best_split], depth + 1, max_depth)
        + greedy_alphabetic_cost(&active_sorted[best_split..], depth + 1, max_depth)
}

#[test]
fn test_order_preserving_dp_matches_exact_bruteforce_and_max_depth() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x0A1B_2C3D);

    for &(n, skewed, max_depth) in &[
        (2usize, false, 11u8),
        (4, true, 2),
        (5, true, 11),
        (12, false, 6),
        (24, true, 9),
        (40, true, 9),
        (48, false, 11),
    ] {
        let mut counts = [0u64; crate::MAX_SYMBOLS];
        for i in 0..n {
            let sym = (i * 5) % crate::MAX_SYMBOLS;
            counts[sym] = if skewed {
                1u64 << rng.random_range(0..20u32)
            } else {
                rng.random_range(1..10_000)
            };
        }
        let active: Vec<(u8, u64)> = (0..crate::MAX_SYMBOLS)
            .filter(|&s| counts[s] > 0)
            .map(|s| (s as u8, counts[s]))
            .collect();
        let eff_d = max_depth.max(crate::tree::min_depth_for_leaves(active.len()));

        let tree = PivcoTree::from_histogram_with_max_depth(
            &counts,
            PivcoTreeMode::OrderPreserving,
            true,
            max_depth,
        )?;
        assert!(tree.is_order_preserving());
        verify_kraft_and_depth(&tree, &counts, crate::MAX_SYMBOLS, eff_d)?;
        assert_eq!(
            weighted_path_len(&tree, &counts),
            reference_limited_alphabetic_cost(&active, eff_d)
        );

        let huf = PivcoTree::from_histogram_with_options(
            &counts,
            PivcoTreeMode::Huffman,
            true,
            max_depth,
            crate::JointEffort::Auto,
            true,
            crate::DEFAULT_BYTE_BLOCK_SIZE,
        )?;
        verify_kraft_and_depth(&huf, &counts, crate::MAX_SYMBOLS, eff_d)?;
    }

    // Adversarial Fibonacci weights across max_depth = 8, 9, 11 (forces Stage 2 height-limited DP).
    let mut fib = [0u64; crate::MAX_SYMBOLS];
    let mut a = 1u64;
    let mut b = 1u64;
    for slot in &mut fib[..45] {
        *slot = a;
        let next = a.saturating_add(b);
        a = b;
        b = next;
    }
    let active_fib: Vec<(u8, u64)> = (0..45).map(|s| (s as u8, fib[s])).collect();
    for md in [8u8, 9, 11] {
        let tree_fib = PivcoTree::from_histogram_with_max_depth(
            &fib,
            PivcoTreeMode::OrderPreserving,
            true,
            md,
        )?;
        assert!(tree_fib.is_order_preserving());
        verify_kraft_and_depth(&tree_fib, &fib, crate::MAX_SYMBOLS, md)?;
        assert_eq!(
            weighted_path_len(&tree_fib, &fib),
            reference_limited_alphabetic_cost(&active_fib, md)
        );
    }

    // Extreme u64::MAX weights (exercises the u128 overflow-safe DP path).
    let mut huge = [0u64; crate::MAX_SYMBOLS];
    for i in 0..20 {
        huge[i * 10] = u64::MAX / (1u64 << i.min(18));
    }
    let active_huge: Vec<(u8, u64)> = (0..crate::MAX_SYMBOLS)
        .filter(|&s| huge[s] > 0)
        .map(|s| (s as u8, huge[s]))
        .collect();
    let tree_huge = PivcoTree::from_histogram(&huge, PivcoTreeMode::OrderPreserving, true);
    assert!(tree_huge.is_order_preserving());
    verify_kraft_and_depth(&tree_huge, &huge, crate::MAX_SYMBOLS, crate::MAX_CODE_LEN)?;
    assert_eq!(
        weighted_path_len(&tree_huge, &huge),
        reference_limited_alphabetic_cost(&active_huge, crate::MAX_CODE_LEN)
    );

    assert!(
        PivcoTree::from_histogram_with_max_depth(&fib, PivcoTreeMode::Huffman, true, 0).is_err()
    );
    assert!(
        PivcoTree::from_histogram_with_max_depth(&fib, PivcoTreeMode::Huffman, true, 12).is_err()
    );
    Ok(())
}

#[test]
fn test_order_preserving_dp_beats_greedy_and_max_depth_options_roundtrip() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x5EED_CAFE);
    let mut strictly_better = 0usize;

    for &n in &[16usize, 64, 150, 256] {
        let mut h_log = [0u64; crate::MAX_SYMBOLS];
        for slot in h_log.iter_mut().take(n) {
            *slot = 1u64 << rng.random_range(0..24u32);
        }
        let active: Vec<(u8, u64)> = (0..n).map(|s| (s as u8, h_log[s])).collect();
        for md in [9u8, crate::MAX_CODE_LEN] {
            let eff_d = md.max(crate::tree::min_depth_for_leaves(n));
            let opt_tree = PivcoTree::from_histogram_with_max_depth(
                &h_log,
                PivcoTreeMode::OrderPreserving,
                true,
                md,
            )?;
            assert!(opt_tree.is_order_preserving());
            verify_kraft_and_depth(&opt_tree, &h_log, crate::MAX_SYMBOLS, eff_d)?;
            let opt_cost = weighted_path_len(&opt_tree, &h_log);
            let greedy_cost = greedy_alphabetic_cost(&active, 0, eff_d);
            assert!(opt_cost <= greedy_cost);
            if opt_cost < greedy_cost {
                strictly_better += 1;
            }
        }
    }
    assert!(strictly_better > 0);

    // End-to-end ByteOptions (including multi-segment streams) with max_depth.
    let mut segmented = b"The quick brown fox jumps over the lazy dog!\n".repeat(400);
    segmented.extend((0..16_384u32).map(|i| (0x80 + (i % 40)) as u8));
    for opts in [
        crate::ByteOptions::ph()
            .with_block_size(1_024)
            .with_segment_blocks(2)
            .with_max_depth(9),
        crate::ByteOptions::op_ph()
            .with_block_size(1_024)
            .with_segment_blocks(2)
            .with_max_depth(8),
    ] {
        let compressed = crate::compress_bytes(&segmented, opts)?;
        assert_eq!(crate::decompress_bytes(&compressed)?, segmented);
        let enc = crate::EncodedBytes::encode(&segmented, opts)?;
        for tree in enc.trees() {
            assert!(tree.code_lens().iter().all(|&d| d <= opts.max_depth.max(8)));
        }
    }
    assert!(
        crate::compress_bytes(&segmented, crate::ByteOptions::ph().with_max_depth(12)).is_err()
    );
    Ok(())
}

#[test]
fn test_joint_shape_kraft_bounds_and_flatter_trees() -> Result<()> {
    use crate::ByteOptions;
    use crate::BytePredicate;
    use crate::DEFAULT_BYTE_BLOCK_SIZE;
    use crate::JointEffort;
    use crate::MAX_CODE_LEN;
    use crate::MAX_SYMBOLS;

    // 1. Realistic English-like ASCII prose distribution (~66 active symbols).
    let mut prose = [0u64; MAX_SYMBOLS];
    let letter_freqs: &[(u8, u64)] = &[
        (b' ', 11500),
        (b'e', 7500),
        (b't', 5400),
        (b'a', 4900),
        (b'o', 4500),
        (b'i', 4200),
        (b'n', 4100),
        (b's', 3800),
        (b'h', 3600),
        (b'r', 3500),
        (b'd', 2500),
        (b'l', 2400),
        (b'c', 1700),
        (b'u', 1650),
        (b'm', 1450),
        (b'w', 1400),
        (b'f', 1350),
        (b'g', 1200),
        (b'y', 1150),
        (b'p', 1100),
        (b'b', 900),
        (b'v', 600),
        (b'k', 450),
        (b'j', 120),
        (b'x', 110),
        (b'q', 80),
        (b'z', 60),
        (b'.', 800),
        (b',', 900),
        (b'\n', 700),
    ];
    for &(sym, f) in letter_freqs {
        prose[usize::from(sym)] = f;
    }
    for (i, sym) in (b'A'..=b'Z').chain(b'0'..=b'9').enumerate() {
        prose[usize::from(sym)] = 250u64.saturating_sub((i as u64) * 5).max(15);
    }

    let plain_prose = PivcoTree::from_histogram(&prose, PivcoTreeMode::Huffman, true);
    verify_kraft_and_depth(&plain_prose, &prose, MAX_SYMBOLS, MAX_CODE_LEN)?;

    assert_eq!(JointEffort::default(), JointEffort::Fast);
    let mut improved_prose = false;
    for effort in [
        JointEffort::Fast,
        JointEffort::Coarse,
        JointEffort::Auto,
        JointEffort::Exact,
    ] {
        for pha in [false, true] {
            let shaped = PivcoTree::from_histogram_with_effort(
                &prose,
                PivcoTreeMode::Huffman,
                true,
                effort,
                pha,
                DEFAULT_BYTE_BLOCK_SIZE,
            );
            verify_kraft_and_depth(&shaped, &prose, MAX_SYMBOLS, MAX_CODE_LEN)?;
            if shaped.internal_node_count() < plain_prose.internal_node_count()
                || shaped.flat_leaf_count() > plain_prose.flat_leaf_count()
            {
                improved_prose = true;
            }
        }
    }
    assert!(
        improved_prose,
        "expected joint shape optimizer to reduce internal nodes or increase flat coverage on prose"
    );

    // 2. Near-uniform 256-symbol distribution: joint optimizer collapses slight noise into Flat(8).
    let mut near_flat256 = [1000u64; MAX_SYMBOLS];
    near_flat256[0] = 1005;
    near_flat256[255] = 995;
    for effort in [JointEffort::Fast, JointEffort::Auto] {
        let shaped_256 = PivcoTree::from_histogram_with_effort(
            &near_flat256,
            PivcoTreeMode::Huffman,
            true,
            effort,
            false,
            DEFAULT_BYTE_BLOCK_SIZE,
        );
        verify_kraft_and_depth(&shaped_256, &near_flat256, MAX_SYMBOLS, MAX_CODE_LEN)?;
        assert_eq!(shaped_256.flat_leaf_count(), 256);
        assert_eq!(shaped_256.internal_node_count(), 0);
    }

    // 3. Full 256-symbol skewed distribution (exercises `sigma > MAX_STACK_DP_SIGMA` on Exact).
    let mut all256 = [0u64; MAX_SYMBOLS];
    for (i, slot) in all256.iter_mut().enumerate() {
        *slot = (100_000u64 / ((i as u64) + 1)).max(1);
    }
    for effort in [
        JointEffort::Fast,
        JointEffort::Coarse,
        JointEffort::Auto,
        JointEffort::Exact,
    ] {
        let tree = PivcoTree::from_histogram_with_effort(
            &all256,
            PivcoTreeMode::Huffman,
            true,
            effort,
            false,
            DEFAULT_BYTE_BLOCK_SIZE,
        );
        verify_kraft_and_depth(&tree, &all256, MAX_SYMBOLS, MAX_CODE_LEN)?;
    }

    // 5. End-to-end ByteOptions (including multi-segment containers) with JointEffort.
    let mut mixed = b"The quick brown fox jumps over the lazy dog! \
        PIVCO-Huffman wavelet trees support joint code-length/shape optimization.\n"
        .repeat(200);
    mixed.extend((0..16_384u32).map(|i| (0x80 + (i % 48)) as u8));
    let mixed_counts = crate::histogram(&mixed);

    for opts in [
        ByteOptions::ph()
            .with_block_size(1_024)
            .with_segment_blocks(2)
            .with_joint_effort(JointEffort::Auto),
        ByteOptions::pha()
            .with_block_size(1_024)
            .with_segment_blocks(2)
            .with_joint_effort(JointEffort::Auto),
        ByteOptions::ph()
            .with_block_size(1_024)
            .with_segment_blocks(2)
            .with_joint_effort(JointEffort::Exact)
            .with_max_depth(9),
        ByteOptions::op_ph()
            .with_joint_effort(JointEffort::Auto)
            .with_max_depth(9),
    ] {
        let compressed = crate::compress_bytes(&mixed, opts)?;
        let mut decoded = vec![0u8; mixed.len()];
        assert_eq!(
            crate::decompress_bytes_into(&compressed, &mut decoded)?,
            mixed.len()
        );
        assert_eq!(decoded, mixed);

        let enc = crate::EncodedBytes::encode(&mixed, opts)?;
        let (est_bits, is_op) =
            crate::estimate_byte_compressed_bits(&mixed_counts, mixed.len(), 16_384, opts)?;
        assert_eq!(is_op, enc.tree().is_order_preserving());
        assert!(est_bits > 0);
        if is_op {
            let mask = enc.evaluate_predicate(BytePredicate::Lt(b'm'))?;
            for (i, &b) in mixed.iter().enumerate() {
                let bit = (mask[i >> 3] >> (i & 7)) & 1 != 0;
                assert_eq!(bit, b < b'm');
            }
        }
    }

    Ok(())
}

#[test]
fn test_joint_optimize_lengths_edge_cases_and_huge_counts() -> Result<()> {
    use crate::DEFAULT_BYTE_BLOCK_SIZE;
    use crate::JointEffort;
    use crate::MAX_CODE_LEN;
    use crate::MAX_SYMBOLS;
    use crate::joint_optimize_lengths;

    let mut single_counts = [0u64; MAX_SYMBOLS];
    single_counts[0] = 100;
    let sentinel_lens = [3u8; MAX_SYMBOLS];
    let mut lens = sentinel_lens;
    assert!(!joint_optimize_lengths(
        &single_counts,
        &mut lens,
        JointEffort::Auto,
        false,
        DEFAULT_BYTE_BLOCK_SIZE,
        MAX_SYMBOLS,
    ));
    assert_eq!(lens, sentinel_lens);

    let mut over_counts = [0u64; MAX_SYMBOLS];
    for c in &mut over_counts[..8] {
        *c = 500;
    }
    let mut over_lens = [0u8; MAX_SYMBOLS];
    over_lens[..4].fill(1);
    over_lens[4..8].fill(3);
    let over_saved = over_lens;
    assert!(!joint_optimize_lengths(
        &over_counts,
        &mut over_lens,
        JointEffort::Exact,
        false,
        DEFAULT_BYTE_BLOCK_SIZE,
        MAX_SYMBOLS,
    ));
    assert_eq!(over_lens, over_saved);

    let mut lens8 = over_saved;
    assert!(!crate::joint::joint_optimize_lengths_bounded(
        &over_counts,
        &mut lens8,
        JointEffort::Exact,
        false,
        DEFAULT_BYTE_BLOCK_SIZE,
        MAX_SYMBOLS,
        2,
    ));
    assert_eq!(lens8, over_saved);

    let mut huge_prose = [0u64; MAX_SYMBOLS];
    for (i, slot) in huge_prose[..40].iter_mut().enumerate() {
        *slot = (1u64 << 52) / ((i as u64) + 1);
    }
    let tree = PivcoTree::from_histogram_with_effort(
        &huge_prose,
        PivcoTreeMode::Huffman,
        true,
        JointEffort::Exact,
        false,
        DEFAULT_BYTE_BLOCK_SIZE,
    );
    verify_kraft_and_depth(&tree, &huge_prose, MAX_SYMBOLS, MAX_CODE_LEN)?;
    assert!(tree.code_lens()[0] < tree.code_lens()[39]);

    Ok(())
}

#[test]
fn test_zero_alloc_pivco_tree_roundtrips_all_modes() -> Result<()> {
    use super::with_each_simd_level;
    use crate::JointEffort;

    let mut rng = StdRng::seed_from_u64(0x72EE_0A11);
    for n_syms in [1usize, 2, 3, 4, 16, 63, 64, 65, 128, 150, 255, 256] {
        let mut counts = [0u64; 256];
        for i in 0..n_syms {
            let sym = (i * 199 + 11) & 0xFF;
            counts[sym] = rng.random_range(1..50_000);
        }
        for allow_flat in [false, true] {
            for mode in [PivcoTreeMode::Huffman, PivcoTreeMode::OrderPreserving] {
                let tree = PivcoTree::from_histogram(&counts, mode, allow_flat);
                let wire = tree.to_bytes();
                assert_eq!(wire.len(), tree.serialized_len());
                let parsed = PivcoTree::from_bytes(&wire)?;
                assert_eq!(
                    tree, parsed,
                    "n_syms={n_syms}, mode={mode:?}, flat={allow_flat}"
                );
                let mut into_tree = PivcoTree::single_symbol(0);
                into_tree.parse_into(&wire, 256)?;
                assert_eq!(tree, into_tree);

                for sym in 0..=255u8 {
                    if counts[usize::from(sym)] > 0 {
                        assert!(tree.rank_of(sym).is_some());
                    } else {
                        assert_eq!(tree.rank_of(sym), None);
                        assert_eq!(tree.sym_to_rank()[usize::from(sym)], 0xFF);
                    }
                }
            }
        }
        for effort in [
            JointEffort::Fast,
            JointEffort::Coarse,
            JointEffort::Auto,
            JointEffort::Exact,
        ] {
            let simd_tree = PivcoTree::from_histogram_with_effort(
                &counts,
                PivcoTreeMode::Huffman,
                true,
                effort,
                true,
                crate::DEFAULT_BYTE_BLOCK_SIZE,
            );
            let parsed = PivcoTree::from_bytes(&simd_tree.to_bytes())?;
            assert_eq!(simd_tree, parsed, "n_syms={n_syms}, effort={effort:?}");
            with_each_simd_level(|| {
                let t = PivcoTree::from_histogram_with_effort(
                    &counts,
                    PivcoTreeMode::Huffman,
                    true,
                    effort,
                    true,
                    crate::DEFAULT_BYTE_BLOCK_SIZE,
                );
                assert_eq!(
                    t.code_lens(),
                    simd_tree.code_lens(),
                    "n_syms={n_syms}, effort={effort:?}"
                );
                Ok(())
            })?;
        }
    }
    Ok(())
}

/// The `AVX-512` slot-DP row sweep picks the same code lengths as the scalar sweep, bit for bit,
/// on every alphabet size and effort tier.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[test]
fn test_joint_lengths_match_scalar_dp_sweep() {
    use rand::Rng;
    use rand::SeedableRng;

    use crate::JointEffort;
    use crate::MAX_SYMBOLS;
    use crate::joint_optimize_lengths;

    if !crate::simd::test_only::has_avx512() {
        return;
    }
    let mut rng = rand::rngs::StdRng::seed_from_u64(7);
    for sigma in [
        2usize, 3, 7, 16, 33, 64, 65, 80, 81, 100, 128, 129, 200, 256,
    ] {
        for _ in 0..4 {
            let mut counts = [0u64; MAX_SYMBOLS];
            let skew = rng.random_range(0.5f64..3.0);
            for (i, c) in counts.iter_mut().take(sigma).enumerate() {
                *c = 1
                    + (rng.random_range(1.0f64..1000.0) * 1e5 / ((i + 1) as f64).powf(skew)) as u64;
            }
            let lens = crate::tree::huffman_code_lens(
                &counts,
                crate::MAX_CODE_LEN,
                JointEffort::Plain,
                false,
                32_768,
            );
            for effort in [JointEffort::Coarse, JointEffort::Auto, JointEffort::Exact] {
                for pha in [false, true] {
                    let run = |disabled: bool| {
                        crate::simd::test_only::set_avx512_disabled(disabled);
                        let mut l = lens;
                        let adopted = joint_optimize_lengths(
                            &counts,
                            &mut l,
                            effort,
                            pha,
                            32_768,
                            MAX_SYMBOLS,
                        );
                        crate::simd::test_only::set_avx512_disabled(false);
                        (adopted, l)
                    };
                    assert_eq!(run(false), run(true), "sigma={sigma} {effort:?} pha={pha}");
                }
            }
        }
    }
}

/// The x86 slot-DP kernels must give the scalar loops' rows bit for bit, including on
/// non-finite costs, so that `JointEffort` lengths never depend on the CPU.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[test]
fn test_dp_kernels_match_scalar_bits() -> Result<()> {
    if !crate::simd::test_only::has_avx2() {
        return Ok(());
    }
    super::with_each_simd_level(|| {
        dp_kernels_match_scalar_bits();
        Ok(())
    })
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
fn dp_kernels_match_scalar_bits() {
    use core::mem::MaybeUninit;

    use rand::Rng;
    use rand::SeedableRng;

    let mut rng = rand::rngs::StdRng::seed_from_u64(0x5eed);
    let value = |rng: &mut rand::rngs::StdRng| -> f32 {
        match rng.random_range(0..20) {
            0 => f32::INFINITY,
            1 => f32::NEG_INFINITY,
            2 => f32::NAN,
            _ => rng.random_range(-1e3f32..1e6),
        }
    };

    // 0/1 row sweep, against the scalar loop in `solve_slot_dp_inner`.
    for case in 0..1_000 {
        // Cover every register-group boundary, including the memory fallback at 127/128.
        let jcap = if case < 140 {
            case
        } else {
            rng.random_range(0..140usize)
        };
        let bmax = rng.random_range(1..=8usize);
        let stride = jcap + 1 + rng.random_range(0..8usize);
        let mut border: Vec<usize> = (1..=8).collect();
        for i in (1..border.len()).rev() {
            border.swap(i, rng.random_range(0..=i));
        }
        let mut a_row = [0.0f32; 9];
        for a in &mut a_row[1..=bmax] {
            *a = rng.random_range(0.0..64.0f32);
        }
        let tc1 = rng.random_range(0.0..64.0f32);
        let dpt: Vec<f32> = (0..9 * stride)
            .map(|_| rng.random_range(0.0..1e4f32))
            .collect();
        let row0: Vec<f32> = (0..=jcap).map(|_| value(&mut rng)).collect();

        let mut want = row0.clone();
        let mut want_p = vec![0u8; jcap + 1];
        for &b in &border {
            if b > bmax || jcap < 1 << (b - 1) {
                continue;
            }
            let jstep = 1usize << (b - 1);
            let a = a_row[b];
            let bit = 1u8 << (b - 1);
            for j in (0..=jcap - jstep).rev() {
                let v = want[j];
                if !v.is_finite() {
                    continue;
                }
                let cand = v + a * dpt[b * stride + j] + tc1;
                if cand < want[j + jstep] {
                    want[j + jstep] = cand;
                    want_p[j + jstep] = want_p[j] | bit;
                }
            }
        }

        let mut got = row0.clone();
        let mut got_p = vec![MaybeUninit::new(0xffu8); jcap + 1];
        assert!(crate::simd::dp_sweep_row_simd(
            &mut got, &mut got_p, jcap, &border, bmax, &a_row, tc1, &dpt, stride,
        ));
        let got_p: Vec<u8> = got_p.iter().map(|p| unsafe { p.assume_init() }).collect();
        assert_eq!(
            got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "sweep row, jcap {jcap}"
        );
        assert_eq!(got_p, want_p, "sweep prow, jcap {jcap}");
    }

    // Doubling transition, against the scalar loop in `solve_slot_dp_inner`.
    for _ in 0..1_000 {
        let w = rng.random_range(1..140usize);
        let tp = rng.random_range(0..300usize);
        let pp = rng.random_range(0..=1usize);
        let base_odd = rng.random_range(0..=1usize);
        let t0 = rng.random_range(0..=tp);
        let jhi2 = rng.random_range(0..w);
        let jlo = rng.random_range(0..=jhi2);
        let rows = tp.max(t0 + jhi2) + 1;
        let row_off: Vec<u32> = (0..rows).map(|r| (r * w) as u32).collect();
        let cost0: Vec<f32> = (0..rows * w).map(|_| value(&mut rng)).collect();
        let add_b0: Vec<f32> = (0..=2 * jhi2 + pp)
            .map(|_| rng.random_range(0.0..1e4f32))
            .collect();
        let nrow_off = row_off[tp] as usize;

        let mut want = cost0.clone();
        let sub = 1 - pp;
        let j_start = usize::from(jlo == 0 && pp == 0 && base_odd == 1);
        for jp2 in (jlo.max(j_start)..=jhi2).rev() {
            let odd = (base_odd ^ jp2) & 1;
            let src_j = jp2 - (odd & sub);
            let base_v = want[row_off[t0 + jp2] as usize + src_j];
            let extra = if odd != 0 { add_b0[2 * jp2 + pp] } else { 0.0 };
            want[nrow_off + jp2] = base_v + extra;
        }
        if j_start == 1 && jlo == 0 {
            want[nrow_off] = f32::INFINITY;
        }

        let mut got: Vec<MaybeUninit<f32>> = cost0.iter().copied().map(MaybeUninit::new).collect();
        assert!(crate::simd::dp_double_row_simd(
            &mut got, &row_off, nrow_off, jlo, jhi2, t0, pp, base_odd, &add_b0,
        ));
        let got: Vec<u32> = got
            .iter()
            .map(|x| unsafe { x.assume_init() }.to_bits())
            .collect();
        assert_eq!(
            got,
            want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "doubling row, w {w} tp {tp} jlo {jlo} jhi2 {jhi2}"
        );
    }
}

#[test]
fn test_parse_for_decode_into_matches_full_parse_and_rejects_invalid() -> Result<()> {
    let mut id_counts = [1u64; crate::MAX_SYMBOLS];
    let id_tree = PivcoTree::from_histogram(&id_counts, PivcoTreeMode::OrderPreserving, true);
    assert!(id_tree.is_identity_flat8);

    id_counts[0] = 10_000;
    let skewed_tree = PivcoTree::from_histogram(&id_counts, PivcoTreeMode::Huffman, true);
    let preorder_tree = PivcoTree::from_histogram(&id_counts, PivcoTreeMode::Huffman, false);
    let single_tree = PivcoTree::single_symbol(42);

    let mut dec_tree = PivcoTree::single_symbol(0);
    for full in [
        &id_tree,
        &skewed_tree,
        &preorder_tree,
        &single_tree,
        &id_tree,
    ] {
        let bytes = full.to_bytes();
        dec_tree.parse_for_decode_into(&bytes)?;
        assert_eq!(dec_tree.nodes, full.nodes);
        assert_eq!(dec_tree.rank_to_sym(), full.rank_to_sym());
        assert_eq!(dec_tree.max_internal_depth(), full.max_internal_depth());
        assert_eq!(dec_tree.has_all_256, full.has_all_256);
        assert_eq!(dec_tree.is_identity_flat8, full.is_identity_flat8);
    }
    // Also verify `parse_into` (`FULL = true`) after `parse_for_decode_into` (`FULL = false`) on `[0x88; 128]`.
    dec_tree.parse_into(&id_tree.to_bytes(), crate::MAX_SYMBOLS)?;
    assert_eq!(dec_tree, id_tree);

    // Reject empty, trailing bytes, reserved opcodes, duplicate leaf, and duplicate flat symbol.
    for bad in [
        &[][..],
        &[0x00, 0x01, 0x00][..],
        &[0x09][..],
        &[0x0B][..],
        &[0x01, 0x00, b'x', 0x00, b'x'][..],
        &[0x02, b'a', b'b', b'a', b'd'][..],
    ] {
        assert!(
            dec_tree.parse_for_decode_into(bad).is_err(),
            "accepted {bad:?}"
        );
    }
    Ok(())
}

#[test]
fn test_canonical_nibbles_wire_format_and_rejections() -> Result<()> {
    // 1. Uniform 256-symbol identity `Flat(8)` serializes as `0x0A` + `[0x88; 128]` (129 B vs 257 B).
    let uniform = [10u64; crate::MAX_SYMBOLS];
    let flat8 = PivcoTree::from_histogram(&uniform, PivcoTreeMode::Huffman, true);
    let flat8_wire = flat8.to_bytes();
    assert_eq!(flat8_wire.len(), 129);
    assert_eq!(flat8_wire[0], crate::TreeOpcode::CanonicalNibbles.to_byte());
    assert_eq!(&flat8_wire[1..], &[0x88u8; 128]);
    assert_eq!(PivcoTree::from_bytes(&flat8_wire)?, flat8);

    // Reusing `parse_into` across `[0x88; 128]` <-> skewed <-> `[0x88; 128]` exercises the identity fast path.
    let mut wide_counts = [0u64; crate::MAX_SYMBOLS];
    for (s, slot) in wide_counts.iter_mut().enumerate().take(200) {
        *slot = ((s + 1) * 13) as u64;
    }
    let wide = PivcoTree::from_histogram(&wide_counts, PivcoTreeMode::Huffman, true);
    let wide_wire = wide.to_bytes();
    assert_eq!(wide_wire.len(), 129);
    assert_eq!(wide_wire[0], 0x0A);

    let mut reused = PivcoTree::single_symbol(0);
    reused.parse_into(&flat8_wire, crate::MAX_SYMBOLS)?;
    assert_eq!(reused, flat8);
    reused.parse_into(&flat8_wire, crate::MAX_SYMBOLS)?;
    assert_eq!(reused, flat8);
    reused.parse_into(&wide_wire, crate::MAX_SYMBOLS)?;
    assert_eq!(reused, wide);
    reused.parse_into(&flat8_wire, crate::MAX_SYMBOLS)?;
    assert_eq!(reused, flat8);

    // Small alphabets where pre-order is shorter than 129 B keep pre-order encoding.
    let mut small_counts = [0u64; crate::MAX_SYMBOLS];
    small_counts[..8].fill(10);
    let small = PivcoTree::from_histogram(&small_counts, PivcoTreeMode::Huffman, true);
    assert_eq!(small.to_bytes().len(), 9);
    assert_eq!(small.to_bytes()[0], 0x03);

    // Explicit `0x08` pre-order Flat(8) remains valid and preserves exact `to_bytes` roundtrip.
    let mut explicit_flat8 = vec![0x08u8];
    explicit_flat8.extend(0u8..=255);
    let parsed_explicit = PivcoTree::from_bytes(&explicit_flat8)?;
    assert!(parsed_explicit.is_identity_flat8);
    assert_eq!(parsed_explicit.to_bytes(), explicit_flat8);

    // Rejections: truncated, trailing byte, nibble > 11, < 2 active symbols, bad Kraft sum,
    // out-of-bounds symbol for `from_bytes_bounded`, and non-root `0x0A`.
    assert!(PivcoTree::from_bytes(&flat8_wire[..128]).is_err());
    let mut trailing = flat8_wire.clone();
    trailing.push(0);
    assert!(PivcoTree::from_bytes(&trailing).is_err());

    let mut bad_nibble = vec![0x0Au8; 129];
    bad_nibble[1..].fill(0);
    bad_nibble[1] = 0x1C; // sym 0 = 12 (> 11), sym 1 = 1
    assert!(PivcoTree::from_bytes(&bad_nibble).is_err());

    let mut zero_syms = vec![0u8; 129];
    zero_syms[0] = 0x0A;
    assert!(PivcoTree::from_bytes(&zero_syms).is_err());

    let mut one_sym = zero_syms.clone();
    one_sym[1] = 0x01; // lone symbol with length 1
    assert!(PivcoTree::from_bytes(&one_sym).is_err());

    let mut bad_kraft = zero_syms.clone();
    bad_kraft[1] = 0x21; // len[0]=1, len[1]=2 -> Kraft 3/4 != 1
    assert!(PivcoTree::from_bytes(&bad_kraft).is_err());

    assert!(PivcoTree::from_bytes_bounded(&flat8_wire, 150).is_err());
    let mut bounded_ok = zero_syms;
    bounded_ok[1] = 0x11; // sym 0 and sym 1 at length 1
    assert!(PivcoTree::from_bytes_bounded(&bounded_ok, 150).is_ok());
    assert!(PivcoTree::from_bytes_bounded(&bounded_ok, 1).is_err());

    // `0x0A` inside an `Internal` child must fail.
    let mut nested = vec![0x01, 0x00, 0x00];
    nested.extend_from_slice(&bounded_ok);
    assert!(PivcoTree::from_bytes(&nested).is_err());
    Ok(())
}

#[test]
fn test_radix_sort_and_kraft_clamping_match_reference_sort() -> Result<()> {
    use core::cmp::Reverse;

    fn reference_huffman_lens(counts: &[u64; 256], max_depth: u8) -> [u8; 256] {
        let mut active: Vec<(u8, u64)> = counts
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c > 0)
            .map(|(s, &c)| (s as u8, c.max(1)))
            .collect();
        let mut out = [0u8; 256];
        if active.is_empty() {
            out[0] = 1;
            return out;
        }
        if active.len() == 1 {
            out[usize::from(active[0].0)] = 1;
            return out;
        }
        let eff_max = max_depth.max(crate::tree::min_depth_for_leaves(active.len()));
        active.sort_unstable_by_key(|&(sym, w)| (w, sym));
        let n = active.len();
        let mut nfreq = vec![0u64; n * 2];
        let mut parent = vec![0usize; n * 2];
        for i in 0..n {
            nfreq[i] = active[i].1;
        }
        let (mut lh, mut ih, mut ni) = (0usize, n, n);
        for _ in 0..(n - 1) {
            let a = if lh < n && (ih == ni || nfreq[lh] <= nfreq[ih]) {
                let x = lh;
                lh += 1;
                x
            } else {
                let x = ih;
                ih += 1;
                x
            };
            let b = if lh < n && (ih == ni || nfreq[lh] <= nfreq[ih]) {
                let x = lh;
                lh += 1;
                x
            } else {
                let x = ih;
                ih += 1;
                x
            };
            nfreq[ni] = nfreq[a].saturating_add(nfreq[b]);
            parent[a] = ni;
            parent[b] = ni;
            ni += 1;
        }
        let root = ni - 1;
        let mut depth = vec![0u8; n * 2];
        for i in (0..root).rev() {
            depth[i] = depth[parent[i]] + 1;
        }
        let mut sym_lens: Vec<(u8, u8, u64)> = (0..n)
            .map(|i| (active[i].0, depth[i].max(1), active[i].1))
            .collect();
        if sym_lens.iter().any(|&(_, l, _)| l > eff_max) {
            let scale = 1i64 << eff_max;
            let mut kraft = 0i64;
            for e in &mut sym_lens {
                e.1 = e.1.min(eff_max);
                kraft += 1i64 << (eff_max - e.1);
            }
            if kraft > scale {
                sym_lens.sort_unstable_by_key(|&(sym, _, w)| (w, Reverse(sym)));
                while kraft > scale {
                    for e in &mut sym_lens {
                        if kraft <= scale {
                            break;
                        }
                        if e.1 < eff_max {
                            let old_w = 1i64 << (eff_max - e.1);
                            e.1 += 1;
                            kraft -= old_w - (1i64 << (eff_max - e.1));
                        }
                    }
                }
            }
            if kraft < scale {
                sym_lens.sort_unstable_by_key(|&(sym, _, w)| (Reverse(w), sym));
                let mut changed = true;
                while kraft < scale && changed {
                    changed = false;
                    for e in &mut sym_lens {
                        if e.1 > 1 {
                            let d = 1i64 << (eff_max - e.1);
                            if kraft + d <= scale {
                                e.1 -= 1;
                                kraft += d;
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
        for (sym, len, _) in sym_lens {
            out[usize::from(sym)] = len;
        }
        out
    }

    let mut rng = StdRng::seed_from_u64(0x5241_4458);
    // Test across insertion-sort (`<= 40`) and radix-sort (`> 40`) sizes, heavy weight ties,
    // clamping (`max_depth = 8..=11`), and extreme `u64::MAX` weights (`>= 2^56`).
    for n_syms in [2usize, 17, 40, 41, 64, 129, 200, 256] {
        for tie_heavy in [false, true] {
            let mut counts = [0u64; 256];
            for i in 0..n_syms {
                let sym = (i * 173 + 29) & 0xFF;
                counts[sym] = if tie_heavy {
                    1u64 << rng.random_range(0..14u32)
                } else {
                    rng.random_range(1..10_000_000)
                };
            }
            for max_depth in [8u8, 9, 11] {
                let got = PivcoTree::from_histogram_with_max_depth(
                    &counts,
                    PivcoTreeMode::Huffman,
                    true,
                    max_depth,
                )?
                .code_lens();
                let expected = reference_huffman_lens(&counts, max_depth);
                assert_eq!(got, expected, "n={n_syms}, tie={tie_heavy}, md={max_depth}");
            }
        }
    }

    let mut huge = [0u64; 256];
    for i in 0..80 {
        huge[i * 3] = (u64::MAX - (i as u64 % 5)) >> (i % 4);
    }
    let got_huge = PivcoTree::from_histogram(&huge, PivcoTreeMode::Huffman, true).code_lens();
    assert_eq!(got_huge, reference_huffman_lens(&huge, 11));
    Ok(())
}

#[test]
fn test_accumulate_histogram_size_tiers_and_repeated_word_runs() {
    let mut data = Vec::with_capacity(20_000);
    // 192B repeated 8-byte pattern (`run = 24` in 64B coalescer).
    for _ in 0..24 {
        data.extend_from_slice(b"ABCD1234");
    }
    // 64B block where first 32B match (`w0..=w3` equal) and second 32B differ.
    for _ in 0..4 {
        data.extend_from_slice(b"ZZZZZZZZ");
    }
    for i in 0..32u8 {
        data.push(i.wrapping_mul(7));
    }
    // Fill past 8_192B boundary with mixed bytes + another 256B zero run + odd tail.
    while data.len() < 12_000 {
        data.push(((data.len() * 131 + 19) & 0xFF) as u8);
    }
    data.extend(core::iter::repeat_n(0u8, 256));
    data.extend_from_slice(&[250, 251, 252, 253, 254]);

    for end in [0usize, 17, 255, 256, 4_096, 8_192, 8_193, data.len()] {
        let slice = &data[..end];
        let mut expected = [0u64; 256];
        for &b in slice {
            expected[usize::from(b)] += 1;
        }
        assert_eq!(crate::histogram(slice), expected, "mismatch at len={end}");
    }
}

#[test]
fn test_order_preserving_balanced_pow2_and_uniform_shortcuts_match_dp() -> Result<()> {
    // 1. Power-of-two `n` with `2 * min_w >= max_w` (`n = 16, 64, 256`): verify `allow_flat = true`
    //    emits a single `Flat(k)` root and `allow_flat = false` matches exact reference cost.
    let mut rng = StdRng::seed_from_u64(0xB41A_2CE0);
    for &n in &[16usize, 64, 256] {
        let mut counts = [0u64; crate::MAX_SYMBOLS];
        for slot in counts.iter_mut().take(n) {
            *slot = rng.random_range(3_000..=5_900);
        }
        let active: Vec<(u8, u64)> = (0..n).map(|s| (s as u8, counts[s])).collect();
        let k = n.trailing_zeros() as u8;
        for allow_flat in [true, false] {
            let tree = PivcoTree::from_histogram_with_max_depth(
                &counts,
                PivcoTreeMode::OrderPreserving,
                allow_flat,
                9,
            )?;
            assert!(tree.is_order_preserving());
            verify_kraft_and_depth(&tree, &counts, crate::MAX_SYMBOLS, 9)?;
            assert_eq!(
                weighted_path_len(&tree, &counts),
                reference_limited_alphabetic_cost(&active, 9)
            );
            if allow_flat {
                assert_eq!(tree.flat_node_count(), 1);
                assert_eq!(tree.flat_leaf_count(), n);
                assert!(tree.code_lens()[..n].iter().all(|&len| len == k));
            }
        }
    }

    // 2. Non-power-of-two identical weights (`n = 3, 5, 6, 7, 13, 37, 99`) must match exact DP cost.
    for &n in &[3usize, 5, 6, 7, 13, 37, 99] {
        let mut counts = [0u64; crate::MAX_SYMBOLS];
        counts[..n].fill(42);
        let active: Vec<(u8, u64)> = (0..n).map(|s| (s as u8, 42)).collect();
        let tree = PivcoTree::from_histogram(&counts, PivcoTreeMode::OrderPreserving, true);
        assert!(tree.is_order_preserving());
        verify_kraft_and_depth(&tree, &counts, crate::MAX_SYMBOLS, crate::MAX_CODE_LEN)?;
        assert_eq!(
            weighted_path_len(&tree, &counts),
            reference_limited_alphabetic_cost(&active, crate::MAX_CODE_LEN),
            "uniform n={n}"
        );
    }
    Ok(())
}

#[test]
fn test_joint_flat8_shortcut_obeys_bit_and_depth_guards() -> Result<()> {
    let mut counts = [1000u64; crate::MAX_SYMBOLS];
    counts[0] = 10_000;
    let plain = PivcoTree::from_histogram_with_options(
        &counts,
        PivcoTreeMode::Huffman,
        true,
        11,
        crate::JointEffort::Plain,
        false,
        32_768,
    )?;
    assert_ne!(plain.code_lens(), [8; crate::MAX_SYMBOLS]);
    for effort in [
        crate::JointEffort::Fast,
        crate::JointEffort::Coarse,
        crate::JointEffort::Auto,
        crate::JointEffort::Exact,
    ] {
        for pha in [false, true] {
            let tree = PivcoTree::from_histogram_with_options(
                &counts,
                PivcoTreeMode::Huffman,
                true,
                11,
                effort,
                pha,
                32_768,
            )?;
            assert_eq!(tree.code_lens(), [8; crate::MAX_SYMBOLS]);
            let before = plain.code_lens();
            let mut too_shallow = before;
            assert!(!crate::joint::joint_optimize_lengths_bounded(
                &counts,
                &mut too_shallow,
                effort,
                pha,
                32_768,
                crate::MAX_SYMBOLS,
                7,
            ));
            assert_eq!(too_shallow, before);
        }
    }
    counts.fill(1);
    counts[0] = 1 << 20;
    for pha in [false, true] {
        let tree = PivcoTree::from_histogram_with_options(
            &counts,
            PivcoTreeMode::Huffman,
            true,
            11,
            crate::JointEffort::Exact,
            pha,
            32_768,
        )?;
        assert_ne!(tree.code_lens(), [8; crate::MAX_SYMBOLS]);
    }
    Ok(())
}

#[test]
fn test_fast_op_planner_cost_bound_and_exact_fallback() -> Result<()> {
    let mut counts = [0u64; crate::MAX_SYMBOLS];
    for (i, slot) in counts[..17].iter_mut().enumerate() {
        *slot = 1u64 << i;
    }
    let active: Vec<(u8, u64)> = counts[..17]
        .iter()
        .enumerate()
        .map(|(i, &weight)| (i as u8, weight))
        .collect();
    let unbounded = reference_limited_alphabetic_cost(&active, 16);
    let limited = reference_limited_alphabetic_cost(&active, 11);
    assert!(limited > unbounded);
    let fast = PivcoTree::from_histogram_fast_op(&counts, 11, 5)
        .expect("a shallow repair of a rare tail fits the bit budget");
    let bits = weighted_path_len(&fast, &counts);
    assert!(bits >= limited);
    assert!(bits * 1000 <= unbounded * 1005);
    verify_kraft_and_depth(&fast, &counts, crate::MAX_SYMBOLS, 11)?;
    assert!(PivcoTree::from_histogram_fast_op(&counts, 11, 0).is_none());
    assert!(PivcoTree::from_histogram_fast_op(&counts, 5, 5).is_none());

    let mut rng = StdRng::seed_from_u64(0xB0AD_EDC0);
    let mut accepted = 0;
    for n in [17usize, 25, 37, 65, 129, 256] {
        for pattern in 0..3 {
            counts.fill(0);
            for (i, slot) in counts[..n].iter_mut().enumerate() {
                *slot = match pattern {
                    0 => rng.random_range(1..10_000),
                    1 => 1u64 << i.min(24),
                    _ => 1 + ((n - i) as u64).pow(4) / 256,
                };
            }
            for depth in [n.next_power_of_two().trailing_zeros() as u8, 11] {
                let exact = PivcoTree::from_histogram_with_max_depth(
                    &counts,
                    PivcoTreeMode::OrderPreserving,
                    true,
                    depth,
                )?;
                let optimal = weighted_path_len(&exact, &counts);
                // Small histograms also check the stronger unconstrained lower bound with
                // the independent cubic reference, rather than only the limited optimum.
                let lower_bound = if n <= 37 {
                    let active: Vec<_> = counts[..n]
                        .iter()
                        .enumerate()
                        .map(|(i, &weight)| (i as u8, weight))
                        .collect();
                    reference_limited_alphabetic_cost(&active, (n - 1) as u8)
                } else {
                    optimal
                };
                for budget in [5, 20] {
                    if let Some(tree) = PivcoTree::from_histogram_fast_op(&counts, depth, budget) {
                        accepted += 1;
                        let bits = weighted_path_len(&tree, &counts);
                        assert!(bits >= optimal);
                        assert!(
                            bits * 1000 <= lower_bound * (1000 + u128::from(budget)),
                            "n={n} pattern={pattern} budget={budget}"
                        );
                        assert!(tree.is_order_preserving());
                        verify_kraft_and_depth(&tree, &counts, crate::MAX_SYMBOLS, depth)?;
                        assert_eq!(
                            PivcoTree::from_bytes(&tree.to_bytes())?.code_lens(),
                            tree.code_lens()
                        );
                    }
                }
            }
        }
    }
    assert!(accepted >= 6);
    counts.fill(u64::MAX);
    assert!(PivcoTree::from_histogram_fast_op(&counts, 11, 5).is_none());
    Ok(())
}

#[test]
fn test_order_preserving_wide_alphabet_exact_cost_and_ties() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x6A25_1A5A);
    for (n, kind) in [(65usize, 0), (97, 1), (129, 2), (192, 0), (256, 1)] {
        let mut counts = [0u64; crate::MAX_SYMBOLS];
        for (i, slot) in counts[..n].iter_mut().enumerate() {
            *slot = match kind {
                0 => rng.random_range(1..10_000),
                1 => 1 + (i % 7) as u64,
                _ => u64::MAX / (3 + (i % 19)) as u64,
            };
        }
        let active: Vec<(u8, u64)> = counts[..n]
            .iter()
            .enumerate()
            .map(|(i, &weight)| (i as u8, weight))
            .collect();
        let tree = PivcoTree::from_histogram_with_max_depth(
            &counts,
            PivcoTreeMode::OrderPreserving,
            false,
            11,
        )?;
        assert!(tree.is_order_preserving());
        verify_kraft_and_depth(&tree, &counts, crate::MAX_SYMBOLS, 11)?;
        assert_eq!(
            weighted_path_len(&tree, &counts),
            reference_limited_alphabetic_cost(&active, 11),
            "n={n} kind={kind}"
        );
    }
    Ok(())
}

#[test]
fn test_order_preserving_large_alphabet_skips_unconstrained_stage() -> Result<()> {
    // `n > 2^(max_depth - 2)` goes straight to the height-limited DP; it must still be optimal,
    // including mildly skewed inputs whose unconstrained optimum fits within `max_depth`.
    let mut rng = StdRng::seed_from_u64(0x0B5E_57A6);
    for &(n, max_depth, lo, hi) in &[
        (40usize, 7u8, 1u64, 100_000u64),
        (200, 9, 1, 80_000),
        (256, 9, 1_000, 3_500),
        (129, 9, 500, 1_200),
    ] {
        let mut counts = [0u64; crate::MAX_SYMBOLS];
        for slot in counts.iter_mut().take(n) {
            *slot = rng.random_range(lo..=hi);
        }
        let active: Vec<(u8, u64)> = (0..n).map(|s| (s as u8, counts[s])).collect();
        let tree = PivcoTree::from_histogram_with_max_depth(
            &counts,
            PivcoTreeMode::OrderPreserving,
            false,
            max_depth,
        )?;
        assert!(tree.is_order_preserving());
        verify_kraft_and_depth(&tree, &counts, crate::MAX_SYMBOLS, max_depth)?;
        assert_eq!(
            weighted_path_len(&tree, &counts),
            reference_limited_alphabetic_cost(&active, max_depth),
            "n={n} max_depth={max_depth}"
        );
    }
    Ok(())
}

#[test]
fn test_exact_op_row_band_depth_and_weight_boundaries() -> Result<()> {
    // Tight heights exercise partial final bands; adjacent heights alternate which row buffer
    // holds the result. Compare all cost widths with the independent cubic reference solver.
    for n in [3usize, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65] {
        let minimum = n.next_power_of_two().trailing_zeros() as u8;
        let mut depths = vec![minimum, minimum + 1, 11];
        depths.sort_unstable();
        depths.dedup();
        for width in 0..3 {
            let mut counts = [0u64; crate::MAX_SYMBOLS];
            for (i, weight) in counts[..n].iter_mut().enumerate() {
                let small = 1u64 << i.min(16);
                *weight = match width {
                    0 => small,
                    1 => small * 1_000_000_000,
                    _ => u64::MAX / (3 + i % 19) as u64,
                };
            }
            let active: Vec<(u8, u64)> = counts[..n]
                .iter()
                .enumerate()
                .map(|(i, &weight)| (i as u8, weight))
                .collect();
            for &depth in &depths {
                let optimal = reference_limited_alphabetic_cost(&active, depth);
                for flat in [false, true] {
                    let tree = PivcoTree::from_histogram_with_max_depth(
                        &counts,
                        PivcoTreeMode::OrderPreserving,
                        flat,
                        depth,
                    )?;
                    assert_eq!(
                        weighted_path_len(&tree, &counts),
                        optimal,
                        "n={n} width={width} depth={depth} flat={flat}"
                    );
                    verify_kraft_and_depth(&tree, &counts, crate::MAX_SYMBOLS, depth)?;
                    assert_eq!(
                        PivcoTree::from_bytes(&tree.to_bytes())?.code_lens(),
                        tree.code_lens()
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn test_histogram_scratch_drain_boundaries_and_saturation() -> Result<()> {
    super::with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0x5EED_1248_789A);
        for len in [
            0, 1, 63, 64, 65, 511, 512, 513, 16_319, 16_320, 16_321, 65_471, 65_472, 65_473,
            131_137,
        ] {
            for pattern in 0..5 {
                let input: Vec<u8> = (0..len)
                    .map(|i| match pattern {
                        0 => 0,
                        1 => 0x7F,
                        2 => 0x40 + (i & 63) as u8,
                        3 => i as u8,
                        _ => rng.random(),
                    })
                    .collect();
                for initial in [37, u64::MAX - 3] {
                    let mut expected = [initial; 256];
                    for &b in &input {
                        expected[usize::from(b)] = expected[usize::from(b)].saturating_add(1);
                    }
                    let mut got = [initial; 256];
                    crate::accumulate_histogram(&input, &mut got);
                    assert_eq!(
                        got, expected,
                        "len={len} pattern={pattern} initial={initial}"
                    );
                }
            }
        }
        Ok(())
    })
}

#[test]
fn test_validate_tree_bytes_matches_materializing_parser() {
    let check = |bytes: &[u8]| {
        let mut tree = PivcoTree::single_symbol(99);
        let saved_map = *tree.sym_to_rank();
        let expected = tree.parse_for_decode_into(bytes).is_ok();
        assert_eq!(
            PivcoTree::single_symbol(0)
                .validate_unused_for_decode(bytes)
                .is_ok(),
            expected,
            "{bytes:?}"
        );
        let full = PivcoTree::from_bytes(bytes);
        assert_eq!(full.is_ok(), expected, "{bytes:?}");
        if let Ok(full) = full {
            assert_eq!(tree.nodes, full.nodes, "{bytes:?}");
            assert_eq!(tree.rank_to_sym, full.rank_to_sym, "{bytes:?}");
            assert_eq!(tree.max_internal_depth, full.max_internal_depth);
            assert_eq!(tree.has_all_256, full.has_all_256);
            assert_eq!(tree.is_identity_flat8, full.is_identity_flat8);
            assert_eq!(tree.to_bytes(), bytes);
            // Decode-only parsing leaves the encoder map alone, both initially and on reuse.
            assert_eq!(tree.sym_to_rank(), &saved_map);
            tree.parse_for_decode_into(bytes).expect("valid on reuse");
            assert_eq!(tree.sym_to_rank(), &saved_map);
        } else {
            assert_eq!(tree, PivcoTree::single_symbol(0));
        }
    };
    let mut rng = StdRng::seed_from_u64(0xA11A_0005);
    let mut valid = vec![
        vec![0, 255],
        (0..=255).fold(vec![8], |mut v, x| {
            v.push(x);
            v
        }),
    ];
    let cases = if cfg!(miri) { 3 } else { 12 };
    for case in 0..cases {
        let mut counts = [0u64; 256];
        for (i, c) in counts.iter_mut().enumerate() {
            if i < 2 + case * 21 {
                *c = rng.random_range(1..100_000);
            }
        }
        for mode in [PivcoTreeMode::Huffman, PivcoTreeMode::OrderPreserving] {
            for flat in [false, true] {
                valid.push(PivcoTree::from_histogram(&counts, mode, flat).to_bytes());
            }
        }
    }
    let step = if cfg!(miri) { 32 } else { 1 };
    for bytes in valid {
        assert!(
            PivcoTree::single_symbol(0)
                .validate_unused_for_decode(&bytes)
                .is_ok()
        );
        for cut in (0..=bytes.len()).step_by(step) {
            check(&bytes[..cut]);
        }
        if !bytes.is_empty() && !bytes.len().is_multiple_of(step) {
            check(&bytes);
        }
        let mut mutated = bytes.clone();
        for pos in (0..bytes.len()).step_by(step) {
            for byte in [0, 1, 2, 8, 9, 255, bytes[pos] ^ 1, bytes[pos] ^ 128] {
                mutated[pos] = byte;
                check(&mutated);
            }
            mutated[pos] = bytes[pos];
        }
        for suffix in [0, 1, 8, 255] {
            let mut trailing = bytes.clone();
            trailing.push(suffix);
            check(&trailing);
        }
    }
    for n in 0..12 {
        // Left-spine boundary depths and a flat subtree crossing the maximum depth.
        let mut bytes = vec![1; n];
        bytes.extend_from_slice(&[0, 0]);
        for sym in 1..=n {
            bytes.extend_from_slice(&[0, sym as u8]);
        }
        check(&bytes);
        let mut flat = vec![1; n];
        flat.extend_from_slice(&[2, 0, 1, 2, 3]);
        for sym in 4..4 + n {
            flat.extend_from_slice(&[0, sym as u8]);
        }
        check(&flat);
    }
    let random_cases = if cfg!(miri) { 64 } else { 4096 };
    for _ in 0..random_cases {
        let len = rng.random_range(0..128);
        let bytes: Vec<u8> = (0..len).map(|_| rng.random()).collect();
        check(&bytes);
    }
}
