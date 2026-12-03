// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

use super::with_each_simd_level;
use crate::Result;
use crate::simd::MERGE_OVERREAD;
use crate::simd::PARTITION_SLACK;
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
use crate::simd::partition_ranks_for_children;
use crate::simd::partition_ranks_scalar;
use crate::simd::popcount_bits;
use crate::simd::popcount_bits_scalar;
use crate::simd::unpack_flat_codes;
use crate::simd::unpack_flat_codes_scalar;
use crate::simd::unpack_flat_wide_scalar;
use alloc::vec;
use alloc::vec::Vec;
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;

// Keep `Arc` used for explicit construction checks if needed; verify untrimmed device-style
// `PivcoData` trims cleanly on serialize.
#[test]
fn test_simd_decode_merges_and_popcount_match_scalar() -> Result<()> {
    with_each_simd_level(|| {
        simd_decode_merges_and_popcount_match_scalar();
        Ok(())
    })
}

fn simd_decode_merges_and_popcount_match_scalar() {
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
fn test_simd_unpack_flat_codes_match_scalar() -> Result<()> {
    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0xF1A7_51D0);
        let lengths = [
            0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 127, 128, 257,
        ];
        for depth in 2u8..=8 {
            let cardinality = 1usize << depth;
            // A depth-8 subtree is the whole tree, so its leaves start at rank 0.
            let base = if depth == 8 { 0 } else { 5 };
            let mut c2s = [0u8; 256];
            for (i, slot) in c2s.iter_mut().take(cardinality).enumerate() {
                *slot = ((i * 7 + 11) % 256) as u8;
            }
            let mut identity = [0u8; 256];
            for (i, slot) in identity.iter_mut().enumerate() {
                *slot = i as u8;
            }
            for &n in &lengths {
                let ranks: Vec<u8> = (0..n)
                    .map(|_| (base + rng.random_range(0..cardinality)) as u8)
                    .collect();
                let mut packed = Vec::new();
                pack_flat_codes(depth, &ranks, base as u8, &mut packed);
                for table in [&c2s, &identity] {
                    let mut expected = vec![0u8; n];
                    let mut actual = vec![0u8; n];
                    unpack_flat_wide_scalar(depth, n, &packed, table, &mut expected);
                    unpack_flat_codes(depth, n, &packed, table, &mut actual);
                    assert_eq!(actual, expected, "depth={depth}, n={n}");
                    if depth <= 6 {
                        let c64: &[u8; 64] = table[..64]
                            .try_into()
                            .map_err(|_| crate::error::pivco_err!("short"))?;
                        unpack_flat_codes_scalar(depth, n, &packed, c64, &mut expected);
                        assert_eq!(actual, expected, "depth={depth}, n={n}");
                    }
                    let decoded: Vec<u8> = ranks
                        .iter()
                        .map(|&r| table[usize::from(r) - base])
                        .collect();
                    assert_eq!(actual, decoded, "depth={depth}, n={n}");
                }
            }
        }
        Ok(())
    })
}

#[test]
fn test_simd_merge_exhaustive_16bit() -> Result<()> {
    with_each_simd_level(|| {
        simd_merge_exhaustive_16bit();
        Ok(())
    })
}

fn simd_merge_exhaustive_16bit() {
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
    for depth in 2u8..=8 {
        let cardinality = 1u16 << depth;
        for base_rank in [0u8, 3, 19] {
            if usize::from(base_rank) + usize::from(cardinality) > 256 {
                continue;
            }
            for &n in &lengths {
                let ranks: Vec<u8> = (0..n)
                    .map(|_| (u16::from(base_rank) + rng.random_range(0..cardinality)) as u8)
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
fn test_simd_partition_ranks_matches_scalar() -> Result<()> {
    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0x9A71_7100);
        let lengths = [
            0usize, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 255, 513,
        ];
        for pivot in [0u8, 1, 16, 127, 128, 255] {
            for &n in &lengths {
                let ranks: Vec<u8> = (0..n).map(|_| rng.random::<u8>()).collect();
                let bm_bytes = n.div_ceil(8);
                let mut bm_exp = vec![0u8; bm_bytes];
                let mut l_exp = vec![0u8; n + PARTITION_SLACK];
                let mut r_exp = vec![0u8; n + PARTITION_SLACK];
                let k_exp =
                    partition_ranks_scalar(&ranks, pivot, &mut bm_exp, &mut l_exp, &mut r_exp);
                // Every combination of sides a node's children need, `(true, true)` being
                // `partition_ranks_by_pivot`.
                for (need_left, need_right) in
                    [(true, true), (true, false), (false, true), (false, false)]
                {
                    let mut bm_act = vec![0u8; bm_bytes];
                    let mut l_act = vec![0u8; n + PARTITION_SLACK];
                    let mut r_act = vec![0u8; n + PARTITION_SLACK];
                    let k_act = partition_ranks_for_children(
                        &ranks,
                        pivot,
                        &mut bm_act,
                        &mut l_act,
                        &mut r_act,
                        need_left,
                        need_right,
                    );
                    let ctx =
                        alloc::format!("pivot={pivot}, n={n}, sides=({need_left}, {need_right})");
                    assert_eq!(k_act, k_exp, "{ctx}");
                    assert_eq!(bm_act, bm_exp, "{ctx}");
                    if need_left {
                        assert_eq!(&l_act[..n - k_exp], &l_exp[..n - k_exp], "{ctx}");
                    }
                    if need_right {
                        assert_eq!(&r_act[..k_exp], &r_exp[..k_exp], "{ctx}");
                    }
                }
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
        Ok(())
    })
}
