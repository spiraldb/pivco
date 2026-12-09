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

/// Repeated suffixes preserve the public accumulator's existing counts and saturation.
#[test]
fn test_histogram_repeated_tails_accumulate_and_saturate() {
    for symbol in [0u8, 127, 255] {
        for prefix in [0usize, 1, 63, 64, 65, 257, 1023, 1024, 1025, 65_535] {
            for suffix in [0usize, 1, 63, 64, 65, 4096, 65_536] {
                let mut data: Vec<u8> = (0..prefix)
                    .map(|i| (i as u8).wrapping_mul(73).wrapping_add(19))
                    .collect();
                data.resize(prefix + suffix, symbol);
                for initial in [0, u64::MAX - 17, u64::MAX - data.len() as u64] {
                    let mut expected = [initial; 256];
                    for &b in &data {
                        expected[usize::from(b)] = expected[usize::from(b)].saturating_add(1);
                    }
                    let mut actual = [initial; 256];
                    crate::accumulate_histogram(&data, &mut actual);
                    assert_eq!(
                        actual, expected,
                        "symbol={symbol} prefix={prefix} suffix={suffix}"
                    );
                }
            }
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
    const MAX_POW2_SYMS: usize = 150;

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

    let mut improved_prose = false;
    for effort in [JointEffort::Coarse, JointEffort::Auto, JointEffort::Exact] {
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
    let shaped_256 = PivcoTree::from_histogram_with_effort(
        &near_flat256,
        PivcoTreeMode::Huffman,
        true,
        JointEffort::Auto,
        false,
        DEFAULT_BYTE_BLOCK_SIZE,
    );
    verify_kraft_and_depth(&shaped_256, &near_flat256, MAX_SYMBOLS, MAX_CODE_LEN)?;
    assert_eq!(shaped_256.flat_leaf_count(), 256);
    assert_eq!(shaped_256.internal_node_count(), 0);

    // 3. Pow2-Bin boundary test: 149 and 150 active symbols (< MAX_POW2_SYMS = 150) under grouped
    //    efforts must never emit ghost symbols >= 150.
    for active_n in [149usize, MAX_POW2_SYMS] {
        let mut full = [0u64; MAX_SYMBOLS];
        for (i, slot) in full[..active_n].iter_mut().enumerate() {
            *slot = (50_000u64 / ((i as u64) + 1)).max(1);
        }
        for effort in [JointEffort::Coarse, JointEffort::Auto, JointEffort::Exact] {
            let tree = PivcoTree::from_histogram_bounded(
                &full,
                PivcoTreeMode::Huffman,
                true,
                MAX_CODE_LEN,
                effort,
                false,
                4_096,
                MAX_POW2_SYMS,
            )?;
            verify_kraft_and_depth(&tree, &full, MAX_POW2_SYMS, MAX_CODE_LEN)?;
        }
    }

    // 4. Full 256-symbol skewed distribution (exercises `sigma > MAX_STACK_DP_SIGMA` on Exact).
    let mut all256 = [0u64; MAX_SYMBOLS];
    for (i, slot) in all256.iter_mut().enumerate() {
        *slot = (100_000u64 / ((i as u64) + 1)).max(1);
    }
    for effort in [JointEffort::Coarse, JointEffort::Auto, JointEffort::Exact] {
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
        for effort in [JointEffort::Coarse, JointEffort::Auto, JointEffort::Exact] {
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

/// The `AVX-512` and `AVX2` slot-DP kernels pick the same code lengths as the scalar loops, bit
/// for bit, on every alphabet size and effort tier.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[test]
fn test_joint_lengths_match_scalar_dp_sweep() {
    use rand::Rng;
    use rand::SeedableRng;

    use crate::JointEffort;
    use crate::MAX_SYMBOLS;
    use crate::joint_optimize_lengths;

    let has_avx512 = crate::simd::test_only::has_avx512();
    let has_avx2 = crate::simd::test_only::has_avx2();
    if !has_avx512 && !has_avx2 {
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
                    let run = |disable_avx512: bool, disable_avx2: bool| {
                        crate::simd::test_only::set_avx512_disabled(disable_avx512);
                        crate::simd::test_only::set_avx2_disabled(disable_avx2);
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
                        crate::simd::test_only::set_avx2_disabled(false);
                        (adopted, l)
                    };
                    let scalar = run(true, true);
                    if has_avx2 {
                        assert_eq!(
                            run(true, false),
                            scalar,
                            "avx2 vs scalar: sigma={sigma} {effort:?} pha={pha}"
                        );
                    }
                    if has_avx512 {
                        assert_eq!(
                            run(false, false),
                            scalar,
                            "avx512 vs scalar: sigma={sigma} {effort:?} pha={pha}"
                        );
                    }
                }
            }
        }
    }
}

/// The `AVX-512` and `AVX2` slot-DP kernels must give the scalar loops' rows bit for bit,
/// including on non-finite costs, so that `JointEffort` lengths never depend on the CPU.
#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[test]
fn test_dp_kernels_match_scalar_bits() {
    use core::mem::MaybeUninit;

    use rand::Rng;
    use rand::SeedableRng;

    let has_avx512 = crate::simd::test_only::has_avx512();
    let has_avx2 = crate::simd::test_only::has_avx2();
    if !has_avx512 && !has_avx2 {
        return;
    }
    let mut modes: Vec<(&str, bool)> = Vec::new();
    if has_avx512 {
        modes.push(("avx512", false));
    }
    if has_avx2 {
        modes.push(("avx2", true));
    }

    for &(mode_name, disable_avx512) in &modes {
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
        // Cover arbitrary rows and packed model decisions.
        for case in 0..2_000 {
            let jcap = rng.random_range(0..140usize);
            let bmax = rng.random_range(1..=8usize);
            let level = rng.random_range(bmax..=12usize);
            let stride = jcap + 1 + rng.random_range(0..8usize);
            let mut border: Vec<usize> = (1..=8).collect();
            for i in (1..border.len()).rev() {
                border.swap(i, rng.random_range(0..=i));
            }
            let lam = rng.random_range(0.0..4.0f64);
            let kap: Vec<f64> = (0..=8).map(|_| rng.random_range(0.0..3.0)).collect();
            let tc1 = rng.random_range(0.0..64.0f32);
            let dpt: Vec<f32> = (0..9 * stride)
                .map(|_| rng.random_range(0.0..1e4f32))
                .collect();
            let packed = disable_avx512 && case % 2 == 1;
            let mut row0: Vec<f32> = (0..=jcap)
                .map(|_| {
                    let v = value(&mut rng);
                    if packed {
                        if v.is_finite() {
                            v.abs()
                        } else {
                            f32::INFINITY
                        }
                    } else {
                        v
                    }
                })
                .collect();
            if packed && case % 4 == 3 {
                // Narrow or empty live intervals exercise decision-byte tails
                // that begin above column zero.
                let lo = rng.random_range(0..=jcap + 1);
                let hi = rng.random_range(lo..=jcap + 1);
                row0[..lo].fill(f32::INFINITY);
                row0[hi..].fill(f32::INFINITY);
            }

            let mut want = row0.clone();
            let mut want_p = vec![0u16; jcap + 1];
            for &b in &border {
                if b > bmax || jcap < 1 << (b - 1) {
                    continue;
                }
                let jstep = 1usize << (b - 1);
                let a = ((level as f64) + lam * (((level - b) as f64) + kap[b])) as f32;
                for j in (0..=jcap - jstep).rev() {
                    let v = want[j];
                    if !v.is_finite() {
                        continue;
                    }
                    let cand = v + a * dpt[b * stride + j] + tc1;
                    if cand < want[j + jstep] {
                        want[j + jstep] = cand;
                        want_p[j + jstep] = want_p[j] | 1 << b;
                    }
                }
            }

            let mut a_coeff = [0.0f32; 9];
            for b in 1..=bmax {
                a_coeff[b] = ((level as f64) + lam * (((level - b) as f64) + kap[b])) as f32;
            }
            let mut got = row0.clone();
            let mut got_p = vec![MaybeUninit::new(0xffffu16); jcap + 1];
            crate::simd::test_only::set_avx512_disabled(disable_avx512);
            let handled = if packed {
                let mut marks = vec![MaybeUninit::uninit(); 8 * (jcap + 1).div_ceil(8)];
                let handled = crate::simd::dp_sweep_row_packed_simd(
                    &mut got, &mut marks, jcap, &border, bmax, &a_coeff, tc1, &dpt, stride,
                );
                assert!(handled);
                let marks: Vec<u8> = marks.iter().map(|x| unsafe { x.assume_init() }).collect();
                for j in 0..=jcap {
                    got_p[j].write(crate::simd::dp_trace_packed(&marks, jcap, &border, bmax, j));
                }
                true
            } else {
                crate::simd::dp_sweep_row_simd(
                    &mut got,
                    &mut got_p,
                    jcap,
                    &border,
                    bmax,
                    &a_coeff[..=bmax],
                    tc1,
                    &dpt,
                    stride,
                )
            };
            crate::simd::test_only::set_avx512_disabled(false);
            assert!(handled, "{mode_name} sweep not handled");
            let got_p: Vec<u16> = got_p.iter().map(|p| unsafe { p.assume_init() }).collect();
            assert_eq!(
                got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "{mode_name} sweep row, jcap {jcap}"
            );
            assert_eq!(got_p, want_p, "{mode_name} sweep prow, jcap {jcap}");
        }

        // Doubling transition, against the scalar loop in `solve_slot_dp_inner`.
        for _ in 0..1_000 {
            let w = rng.random_range(1..140usize);
            let tp = rng.random_range(0..300usize);
            let pp = tp & 1;
            let t0 = usize::midpoint(tp, pp);
            let jhi2 = rng.random_range(0..w);
            let jlo = rng.random_range(0..=jhi2);
            let rows = tp.max(t0 + jhi2) + 1;
            let cost0: Vec<f32> = (0..rows * w).map(|_| value(&mut rng)).collect();
            let dp0: Vec<f32> = (0..=2 * jhi2 + pp)
                .map(|_| rng.random_range(0.0..1e4f32))
                .collect();
            let a0 = rng.random_range(0.0..32.0f32);
            let tcz = rng.random_range(0.0..64.0f32);
            let nrow_off = tp * w;

            let mut want = cost0.clone();
            for jp2 in (jlo..=jhi2).rev() {
                let k1 = 2 * jp2 + pp;
                let t1 = t0 + jp2;
                let val = if ((t1 ^ k1) & 1) == 0 {
                    want[t1 * w + ((k1 - (t1 & 1)) >> 1)]
                } else if k1 == 0 {
                    f32::INFINITY
                } else {
                    want[t1 * w + ((k1 - 1 - (t1 & 1)) >> 1)] + a0 * dp0[k1] + tcz
                };
                want[nrow_off + jp2] = val;
            }

            let mut got: Vec<MaybeUninit<f32>> =
                cost0.iter().copied().map(MaybeUninit::new).collect();
            crate::simd::test_only::set_avx512_disabled(disable_avx512);
            // SAFETY: Every cell of `got` was initialized from `cost0`.
            let handled = unsafe {
                crate::simd::dp_double_row_simd(
                    &mut got, w, nrow_off, jlo, jhi2, t0, pp, a0, tcz, &dp0,
                )
            };
            crate::simd::test_only::set_avx512_disabled(false);
            assert!(handled, "{mode_name} doubling not handled");
            let got: Vec<u32> = got
                .iter()
                .map(|x| unsafe { x.assume_init() }.to_bits())
                .collect();
            assert_eq!(
                got,
                want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "{mode_name} doubling row, w {w} tp {tp} jlo {jlo} jhi2 {jhi2}"
            );
        }
    }
}

/// The general NEON slot-DP sweep (`jcap >= 36` or `dpt_stride < 36`) must match the scalar loop
/// bit for bit, including on non-finite costs.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[test]
fn test_dp_sweep_neon_general_matches_scalar_bits() {
    use core::mem::MaybeUninit;

    use rand::Rng;
    use rand::SeedableRng;

    let mut rng = rand::rngs::StdRng::seed_from_u64(0x5eed_0095);
    let value = |rng: &mut rand::rngs::StdRng| -> f32 {
        match rng.random_range(0..20) {
            0 => f32::INFINITY,
            1 => f32::NEG_INFINITY,
            2 => f32::NAN,
            _ => rng.random_range(-1e3f32..1e6),
        }
    };

    for iter in 0..1_000 {
        // Cover both `jcap >= 36` and `jcap < 36` with `dpt_stride < 36` (both hit the general path).
        let (jcap, stride) = if iter < 200 {
            let jcap = rng.random_range(0..35usize);
            let stride = rng.random_range((jcap + 1)..36usize);
            (jcap, stride)
        } else {
            let jcap = rng.random_range(36..140usize);
            let stride = jcap + 1 + rng.random_range(0..8usize);
            (jcap, stride)
        };
        let bmax = rng.random_range(1..=8usize);
        let level = rng.random_range(bmax..=12usize);
        let mut border: Vec<usize> = (1..=8).collect();
        for i in (1..border.len()).rev() {
            border.swap(i, rng.random_range(0..=i));
        }
        let lam = rng.random_range(0.0..4.0f64);
        let kap: Vec<f64> = (0..=8).map(|_| rng.random_range(0.0..3.0)).collect();
        let tc1 = rng.random_range(0.0..64.0f32);
        let dpt: Vec<f32> = (0..9 * stride)
            .map(|_| rng.random_range(0.0..1e4f32))
            .collect();
        let row0: Vec<f32> = (0..=jcap).map(|_| value(&mut rng)).collect();

        let mut want = row0.clone();
        let mut want_p = vec![0u16; jcap + 1];
        for &b in &border {
            if b > bmax || jcap < 1 << (b - 1) {
                continue;
            }
            let jstep = 1usize << (b - 1);
            let a = ((level as f64) + lam * (((level - b) as f64) + kap[b])) as f32;
            for j in (0..=jcap - jstep).rev() {
                let v = want[j];
                if !v.is_finite() {
                    continue;
                }
                let cand = v + a * dpt[b * stride + j] + tc1;
                if cand < want[j + jstep] {
                    want[j + jstep] = cand;
                    want_p[j + jstep] = want_p[j] | 1 << b;
                }
            }
        }

        let mut a_coeff = [0.0f32; 9];
        for b in 1..=bmax {
            a_coeff[b] = ((level as f64) + lam * (((level - b) as f64) + kap[b])) as f32;
        }
        let mut got = row0.clone();
        let mut got_p = vec![MaybeUninit::new(0xffffu16); jcap + 1];
        assert!(crate::simd::dp_sweep_row_simd(
            &mut got,
            &mut got_p,
            jcap,
            &border,
            bmax,
            &a_coeff[..=bmax],
            tc1,
            &dpt,
            stride,
        ));
        let got_p: Vec<u16> = got_p.iter().map(|p| unsafe { p.assume_init() }).collect();
        assert_eq!(
            got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "neon general sweep row, jcap {jcap} stride {stride}"
        );
        assert_eq!(
            got_p, want_p,
            "neon general sweep prow, jcap {jcap} stride {stride}"
        );
    }

    // Doubling transition, against the scalar loop in `solve_slot_dp_inner`.
    for _ in 0..1_000 {
        let w = rng.random_range(1..140usize);
        let tp = rng.random_range(0..300usize);
        let pp = tp & 1;
        let t0 = usize::midpoint(tp, pp);
        let jhi2 = rng.random_range(0..w);
        let jlo = rng.random_range(0..=jhi2);
        let rows = tp.max(t0 + jhi2) + 1;
        let cost0: Vec<f32> = (0..rows * w).map(|_| value(&mut rng)).collect();
        let dp0: Vec<f32> = (0..=2 * jhi2 + pp)
            .map(|_| rng.random_range(0.0..1e4f32))
            .collect();
        let a0 = rng.random_range(0.0..32.0f32);
        let tcz = rng.random_range(0.0..64.0f32);
        let nrow_off = tp * w;

        let mut want = cost0.clone();
        for jp2 in (jlo..=jhi2).rev() {
            let k1 = 2 * jp2 + pp;
            let t1 = t0 + jp2;
            let val = if ((t1 ^ k1) & 1) == 0 {
                want[t1 * w + ((k1 - (t1 & 1)) >> 1)]
            } else if k1 == 0 {
                f32::INFINITY
            } else {
                want[t1 * w + ((k1 - 1 - (t1 & 1)) >> 1)] + a0 * dp0[k1] + tcz
            };
            want[nrow_off + jp2] = val;
        }

        let mut got: Vec<MaybeUninit<f32>> = cost0.iter().copied().map(MaybeUninit::new).collect();
        // SAFETY: Every cell of `got` was initialized from `cost0`.
        assert!(unsafe {
            crate::simd::dp_double_row_simd(&mut got, w, nrow_off, jlo, jhi2, t0, pp, a0, tcz, &dp0)
        });
        let got: Vec<u32> = got
            .iter()
            .map(|x| unsafe { x.assume_init() }.to_bits())
            .collect();
        assert_eq!(
            got,
            want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "neon doubling row, w {w} tp {tp} jlo {jlo} jhi2 {jhi2}"
        );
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
fn test_radix_sort_and_kraft_clamping_match_reference_sort() -> Result<()> {
    use core::cmp::Reverse;

    fn reference_huffman_lens(counts: &[u64; 256], max_depth: u8) -> [u8; 256] {
        let mut active: Vec<(u8, u64)> = counts
            .iter()
            .enumerate()
            .filter_map(|(s, &c)| (c > 0).then_some((s as u8, c)))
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
fn test_validate_tree_bytes_matches_materializing_parser() {
    let check = |bytes: &[u8]| {
        let mut tree = PivcoTree::single_symbol(99);
        let saved_map = *tree.sym_to_rank();
        let expected = tree.parse_for_decode_into(bytes).is_ok();
        assert_eq!(
            crate::tree::validate_tree_bytes(bytes).is_ok(),
            expected,
            "{bytes:?}"
        );
        let full = PivcoTree::from_bytes(bytes);
        assert_eq!(full.is_ok(), expected, "{bytes:?}");
        if let Ok(full) = full {
            assert_eq!(tree.nodes, full.nodes, "{bytes:?}");
            assert_eq!(tree.rank_to_sym, full.rank_to_sym, "{bytes:?}");
            assert_eq!(tree.max_internal_depth, full.max_internal_depth);
            assert_eq!(tree.has_vec_vec, full.has_vec_vec);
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
        assert!(crate::tree::validate_tree_bytes(&bytes).is_ok());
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

/// Boolean SIMD must validate every vector and tail before committing counts, and
/// rejected alphabets must reach the ordinary histogram without a partial update.
#[test]
fn test_boolean_histogram_bounds_fallback_and_saturation() -> Result<()> {
    super::with_each_simd_level(|| {
        for offset in [0usize, 1, 7, 15, 16, 31] {
            for n in [
                0usize, 1, 31, 32, 127, 128, 129, 1023, 1024, 1025, 16384, 16385,
            ] {
                for pattern in 0..5 {
                    let mut storage = vec![0xA7u8; offset + n];
                    for (i, b) in storage[offset..].iter_mut().enumerate() {
                        *b = match pattern {
                            0 => 0,
                            1 => 1,
                            2 => (i & 1) as u8,
                            3 => ((i / 127) & 1) as u8,
                            _ => (((i * 73) ^ (i / 3)) & 1) as u8,
                        };
                    }
                    let mut initial = core::array::from_fn(|i| (i * 37) as u64);
                    if pattern == 4 {
                        initial[0] = u64::MAX - 19;
                        initial[1] = u64::MAX - 17;
                    }
                    let check = |bytes: &[u8]| {
                        let mut want = initial;
                        for &b in bytes {
                            want[usize::from(b)] = want[usize::from(b)].saturating_add(1);
                        }
                        let mut got = initial;
                        crate::tree::accumulate_histogram(bytes, &mut got);
                        assert_eq!(got, want, "offset={offset} n={n} pattern={pattern}");
                    };
                    check(&storage[offset..]);
                    if n == 1024 || n == 16385 {
                        for pos in [0, 31, 32, 63, 127, 128, n / 2, n - 1] {
                            let old = storage[offset + pos];
                            for bad in [2u8, 3, 127, 128, 255] {
                                storage[offset + pos] = bad;
                                check(&storage[offset..]);
                            }
                            storage[offset + pos] = old;
                        }
                    }
                }
            }
        }
        Ok(())
    })
}
