// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::panic,
    clippy::similar_names,
    clippy::unwrap_used,
    clippy::use_debug
)]

use alloc::vec;
use alloc::vec::Vec;

use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::MAX_SYMS;
use crate::PivcoOptions;
use crate::PivcoTree;
use crate::PivcoTreeMode;
use crate::Result;
use crate::Validity;
use crate::encode_pow2_bin;
use crate::encode_primitive_slice;
use crate::estimate_compressed_bits;
use crate::simd::MERGE_OVERREAD;
use crate::simd::merge_cst_cst;
use crate::simd::merge_cst_cst_scalar;
use crate::simd::merge_cst_vec;
use crate::simd::merge_cst_vec_in_place;
use crate::simd::merge_cst_vec_scalar;
use crate::simd::merge_vec_cst;
use crate::simd::merge_vec_cst_in_place;
use crate::simd::merge_vec_cst_scalar;
use crate::simd::merge_vec_vec;
use crate::simd::merge_vec_vec_in_place_left;
use crate::simd::merge_vec_vec_in_place_right;
use crate::simd::merge_vec_vec_scalar;
use crate::simd::pack_64_bytes01;
use crate::simd::pack_64_bytes01_scalar;
use crate::simd::pack_flat_codes;
use crate::simd::pack_flat_codes_scalar;
use crate::simd::partition_ranks_by_pivot;
use crate::simd::partition_ranks_scalar;
use crate::simd::popcount_bits;
use crate::simd::popcount_bits_scalar;
use crate::simd::unpack_flat_codes;
use crate::simd::unpack_flat_codes_scalar;

#[test]
fn test_tree_wire_roundtrip_and_validation() -> Result<()> {
    let mut counts = [0u64; MAX_SYMS];
    for (s, slot) in counts.iter_mut().enumerate().take(64) {
        *slot = ((s + 1) * 17) as u64;
    }
    for mode in [PivcoTreeMode::Huffman, PivcoTreeMode::OrderPreserving] {
        for allow_flat in [false, true] {
            let tree = PivcoTree::build(&counts, mode, allow_flat);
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
        vec![0x07],                   // invalid opcode
        vec![0x00, 0, 0x00],          // trailing byte
    ] {
        assert!(
            PivcoTree::from_bytes(&bad).is_err(),
            "expected err for {bad:?}"
        );
    }
    // Bounded Pow2-Bin deserialization rejects symbols >= MAX_SYMS (150), while general
    // byte-alphabet deserialization accepts 0..=255.
    assert!(PivcoTree::from_bytes_bounded(&[0x00, MAX_SYMS as u8], MAX_SYMS).is_err());
    assert_eq!(PivcoTree::from_bytes(&[0x00, 255])?.rank_to_sym(), &[255]);

    // Sanity check `encode_pow2_bin` covers full `u64` range.
    let (sym, ebits, _) = encode_pow2_bin(u64::MAX);
    assert_eq!(sym, (MAX_SYMS - 1) as u8);
    assert_eq!(ebits, 62);
    Ok(())
}

// Keep `Arc` used for explicit construction checks if needed; verify untrimmed device-style
// `PivcoData` trims cleanly on serialize.
#[test]
fn test_simd_decode_merges_and_popcount_match_scalar() {
    #[derive(Clone, Copy)]
    enum Pattern {
        AllZero,
        AllOne,
        AltAA,
        Alt55,
        SkewLow,
        SkewHigh,
        Uniform,
    }

    let make_bm = |len: usize, pat: Pattern, seed: u64| -> Vec<u8> {
        let nbytes = len.div_ceil(8);
        let mut rng = StdRng::seed_from_u64(seed);
        match pat {
            Pattern::AllZero => vec![0u8; nbytes],
            Pattern::AllOne => vec![0xFFu8; nbytes],
            Pattern::AltAA => vec![0xAAu8; nbytes],
            Pattern::Alt55 => vec![0x55u8; nbytes],
            Pattern::SkewLow | Pattern::SkewHigh => {
                let mut bm = vec![0u8; nbytes];
                let thresh = if matches!(pat, Pattern::SkewLow) {
                    5u8
                } else {
                    95u8
                };
                for i in 0..len {
                    if rng.random_range(0..100u8) < thresh {
                        bm[i >> 3] |= 1u8 << (i & 7);
                    }
                }
                bm
            }
            Pattern::Uniform => (0..nbytes).map(|_| rng.random::<u8>()).collect(),
        }
    };

    let lengths = [
        0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 513, 1_024,
    ];
    let patterns = [
        Pattern::AllZero,
        Pattern::AllOne,
        Pattern::AltAA,
        Pattern::Alt55,
        Pattern::SkewLow,
        Pattern::SkewHigh,
        Pattern::Uniform,
    ];

    for (pat_i, pat) in patterns.into_iter().enumerate() {
        for slack in [MERGE_OVERREAD, 0] {
            for &k in &lengths {
                let bm = make_bm(k, pat, 0xD00D_0000 + (pat_i as u64) * 997 + k as u64);
                let pop_simd = popcount_bits(&bm, k);
                let pop_scalar = popcount_bits_scalar(&bm, k);
                assert_eq!(pop_simd, pop_scalar);

                let k_right = pop_scalar;
                let k_left = k - k_right;
                let mut left = vec![0u8; k_left + slack];
                let mut right = vec![0u8; k_right + slack];
                for (i, b) in left[..k_left].iter_mut().enumerate() {
                    *b = ((i * 7 + 3) % 149) as u8;
                }
                for (i, b) in right[..k_right].iter_mut().enumerate() {
                    *b = ((i * 11 + 5) % 149) as u8;
                }

                // 1. vec_vec disjoint + in-place left + in-place right
                let mut expected_vv = vec![0u8; k];
                let mut actual_vv = vec![0u8; k];
                merge_vec_vec_scalar(&bm, k, &left, &right, &mut expected_vv);
                merge_vec_vec(&bm, k, &left, &right, &mut actual_vv);
                assert_eq!(actual_vv, expected_vv);

                let mut ip_left = vec![0u8; k + slack];
                ip_left[k_right..k].copy_from_slice(&left[..k_left]);
                // SAFETY: `k_right == popcount_bits(&bm, k)` and `ip_left.len() >= k`.
                unsafe { merge_vec_vec_in_place_left(&bm, k, k_right, &right, &mut ip_left) };
                assert_eq!(&ip_left[..k], &expected_vv[..]);

                let mut ip_right = vec![0u8; k + slack];
                ip_right[k_left..k].copy_from_slice(&right[..k_right]);
                // SAFETY: `k_left == k - popcount_bits(&bm, k)` and `ip_right.len() >= k`.
                unsafe { merge_vec_vec_in_place_right(&bm, k, &left, k_left, &mut ip_right) };
                assert_eq!(&ip_right[..k], &expected_vv[..]);

                // 2. cst_vec disjoint + in-place
                let mut expected_cv = vec![0u8; k];
                let mut actual_cv = vec![0u8; k];
                merge_cst_vec_scalar(&bm, k, 42, &right, &mut expected_cv);
                merge_cst_vec(&bm, k, 42, &right, &mut actual_cv);
                assert_eq!(actual_cv, expected_cv);

                let mut ip_cv = vec![0u8; k + slack];
                ip_cv[k_left..k].copy_from_slice(&right[..k_right]);
                // SAFETY: `k_left == k - popcount_bits(&bm, k)`.
                unsafe { merge_cst_vec_in_place(&bm, k, 42, k_left, &mut ip_cv) };
                assert_eq!(&ip_cv[..k], &expected_cv[..]);

                // 3. vec_cst disjoint + in-place
                let mut expected_vc = vec![0u8; k];
                let mut actual_vc = vec![0u8; k];
                merge_vec_cst_scalar(&bm, k, &left, 99, &mut expected_vc);
                merge_vec_cst(&bm, k, &left, 99, &mut actual_vc);
                assert_eq!(actual_vc, expected_vc);

                let mut ip_vc = vec![0u8; k + slack];
                ip_vc[k_right..k].copy_from_slice(&left[..k_left]);
                // SAFETY: `k_right == popcount_bits(&bm, k)`.
                unsafe { merge_vec_cst_in_place(&bm, k, k_right, 99, &mut ip_vc) };
                assert_eq!(&ip_vc[..k], &expected_vc[..]);

                // 4. cst_cst
                let mut expected_cc = vec![0u8; k];
                let mut actual_cc = vec![0u8; k];
                merge_cst_cst_scalar(&bm, k, 17, 131, &mut expected_cc);
                merge_cst_cst(&bm, k, 17, 131, &mut actual_cc);
                assert_eq!(actual_cc, expected_cc);
            }
        }
    }
}

#[test]
fn test_simd_unpack_flat_codes_match_scalar() {
    let mut rng = StdRng::seed_from_u64(0xF1A7_51D0);
    let lengths = [
        0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 127, 128, 257,
    ];
    for depth in 2u8..=6 {
        let cardinality = 1usize << depth;
        let mut c2s = [0u8; 64];
        for (i, slot) in c2s.iter_mut().take(cardinality).enumerate() {
            *slot = ((i * 2 + 11) % MAX_SYMS) as u8;
        }
        for &n in &lengths {
            let ranks: Vec<u8> = (0..n)
                .map(|_| 5 + rng.random_range(0..cardinality as u8))
                .collect();
            let mut packed = Vec::new();
            pack_flat_codes(depth, &ranks, 5, &mut packed);

            let mut expected = vec![0u8; n];
            let mut actual = vec![0u8; n];
            unpack_flat_codes_scalar(depth, n, &packed, &c2s, &mut expected);
            unpack_flat_codes(depth, n, &packed, &c2s, &mut actual);
            assert_eq!(actual, expected, "depth={depth}, n={n}");
        }
    }
}

#[test]
fn test_simd_merge_exhaustive_16bit() {
    let mut left = [0u8; 16 + MERGE_OVERREAD];
    let mut right = [0u8; 16 + MERGE_OVERREAD];
    for i in 0..16 {
        left[i] = 10 + i as u8;
        right[i] = 100 + i as u8;
    }

    let mut actual = [0u8; 16];
    let mut expected = [0u8; 16];
    for mask in 0u32..=0xFFFF {
        let bm = [(mask & 0xFF) as u8, (mask >> 8) as u8];

        merge_vec_vec_scalar(&bm, 16, &left, &right, &mut expected);
        merge_vec_vec(&bm, 16, &left, &right, &mut actual);
        assert_eq!(actual, expected, "vec_vec mask={mask:#06x}");

        merge_cst_vec_scalar(&bm, 16, 42, &right, &mut expected);
        merge_cst_vec(&bm, 16, 42, &right, &mut actual);
        assert_eq!(actual, expected, "cst_vec mask={mask:#06x}");

        merge_vec_cst_scalar(&bm, 16, &left, 99, &mut expected);
        merge_vec_cst(&bm, 16, &left, 99, &mut actual);
        assert_eq!(actual, expected, "vec_cst mask={mask:#06x}");
    }
}

#[test]
fn test_simd_pack_64_bytes01_matches_scalar() {
    let mut rng = StdRng::seed_from_u64(0x6401_51D0);
    for case in 0..256u32 {
        let chunk: [u8; 64] = match case {
            0 => [0u8; 64],
            1 => [1u8; 64],
            2..=65 => {
                let mut arr = [0u8; 64];
                arr[(case - 2) as usize] = 1;
                arr
            }
            _ => core::array::from_fn(|_| rng.random_range(0..=1u8)),
        };
        assert_eq!(pack_64_bytes01(&chunk), pack_64_bytes01_scalar(&chunk));
    }
}

#[test]
fn test_simd_pack_flat_codes_matches_scalar() {
    let mut rng = StdRng::seed_from_u64(0xE0C0_DE55);
    let lengths = [
        0usize, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 257,
    ];
    for depth in 2u8..=6 {
        let cardinality = 1u8 << depth;
        for base_rank in [0u8, 3, 19] {
            for &n in &lengths {
                let ranks: Vec<u8> = (0..n)
                    .map(|_| base_rank + rng.random_range(0..cardinality))
                    .collect();
                let mut expected = Vec::new();
                let mut actual = Vec::new();
                pack_flat_codes_scalar(depth, &ranks, base_rank, &mut expected);
                pack_flat_codes(depth, &ranks, base_rank, &mut actual);
                assert_eq!(actual, expected, "depth={depth}, base={base_rank}, n={n}");
            }
        }
    }
}

#[test]
fn test_simd_partition_ranks_matches_scalar() {
    let mut rng = StdRng::seed_from_u64(0x9A71_7100);
    let lengths = [
        0usize, 1, 7, 8, 15, 16, 17, 31, 32, 63, 64, 65, 127, 128, 255, 513,
    ];
    for pivot in [0u8, 1, 16, 127, 128, 255] {
        for &n in &lengths {
            let ranks: Vec<u8> = (0..n).map(|_| rng.random::<u8>()).collect();
            let bm_bytes = n.div_ceil(8);
            let mut bm_exp = vec![0u8; bm_bytes];
            let mut l_exp = vec![0u8; n + 8];
            let mut r_exp = vec![0u8; n + 8];
            let k_exp = partition_ranks_scalar(&ranks, pivot, &mut bm_exp, &mut l_exp, &mut r_exp);

            let mut bm_act = vec![0u8; bm_bytes];
            let mut l_act = vec![0u8; n + 8];
            let mut r_act = vec![0u8; n + 8];
            let k_act =
                partition_ranks_by_pivot(&ranks, pivot, &mut bm_act, &mut l_act, &mut r_act);

            assert_eq!(k_act, k_exp, "pivot={pivot}, n={n}");
            assert_eq!(bm_act, bm_exp, "pivot={pivot}, n={n}");
            assert_eq!(&l_act[..n - k_exp], &l_exp[..n - k_exp]);
            assert_eq!(&r_act[..k_exp], &r_exp[..k_exp]);
        }
    }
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
        let (sym, _) = crate::pow2_bin::pow2_sym_and_ebits(v);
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
fn test_pow2_raw_bits_formula_and_simd_sum_match_table() {
    for sym in 0..MAX_SYMS {
        assert_eq!(
            crate::pow2_bin::raw_bits_of(sym as u8),
            crate::EBITS_TABLE[sym],
            "sym={sym}"
        );
    }
    // The SIMD sum must equal the scalar formula for every byte value, not just valid symbols.
    let mut rng = StdRng::seed_from_u64(0x5EB1_7500);
    for n in [0usize, 1, 31, 32, 33, 63, 64, 65, 100, 1_000, 8_192] {
        let syms: Vec<u8> = (0..n).map(|_| rng.random()).collect();
        assert_eq!(
            crate::simd::sum_pow2_raw_bits(&syms),
            crate::pow2_bin::sum_raw_bits(&syms),
            "n={n}"
        );
    }
}

#[test]
fn test_simd_pow2_values_match_scalar() {
    let mut rng = StdRng::seed_from_u64(0x9_0002_B175);
    for n in [0usize, 1, 3, 4, 5, 7, 8, 9, 31, 32, 33, 255, 256, 257] {
        for start_bit in [0usize, 1, 7, 8, 63] {
            // Symbols `0..140` cover every raw width up to 57 bits.
            let syms: Vec<u8> = (0..n).map(|_| rng.random_range(0..140u8)).collect();
            let bits = start_bit + crate::pow2_bin::sum_raw_bits(&syms);
            // Pad so every raw field starts at least 8 bytes before the end.
            let raw: Vec<u8> = (0..bits.div_ceil(8) + 8).map(|_| rng.random()).collect();

            let mut expected = vec![0u64; n];
            let mut bit_pos = start_bit;
            for (value, &s) in expected.iter_mut().zip(&syms) {
                let eb = crate::EBITS_TABLE[usize::from(s)];
                let byte = bit_pos >> 3;
                let word = u64::from_le_bytes(raw[byte..byte + 8].try_into().unwrap());
                let mask = (1u64 << eb) - 1;
                *value =
                    crate::pow2_bin::BASE_TABLE[usize::from(s)] | ((word >> (bit_pos & 7)) & mask);
                bit_pos += usize::from(eb);
            }

            let mut actual = vec![0u64; n];
            // SAFETY: symbols are below 140 (at most 57 raw bits), `actual` holds `n` values, and
            // `raw` has 8 bytes of padding past the last field.
            let (done, end_bit) = unsafe {
                crate::simd::reconstruct_pow2_values_prefix(&syms, &raw, start_bit, &mut actual)
            };
            assert!(done <= n);
            assert_eq!(
                actual[..done],
                expected[..done],
                "n={n} start_bit={start_bit}"
            );
            let expected_end = start_bit + crate::pow2_bin::sum_raw_bits(&syms[..done]);
            assert_eq!(end_bit, expected_end, "n={n} start_bit={start_bit}");
            if crate::simd::has_pow2_values_kernel() {
                assert_eq!(done, n / 4 * 4);
            }
        }
    }
}
