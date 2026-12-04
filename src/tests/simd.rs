// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

use core::mem::MaybeUninit;

use super::with_each_simd_level;
use crate::Result;
use crate::simd::MERGE_OVERREAD;
use crate::simd::PARTITION_SLACK;
use crate::simd::accumulate_histogram_simd;
use crate::simd::map_bytes_lut;
use crate::simd::map_into;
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

fn naive_popcount(bm: &[u8], k: usize) -> usize {
    (0..k)
        .filter(|&i| ((bm[i >> 3] >> (i & 7)) & 1) != 0)
        .count()
}

fn naive_merge(bm: &[u8], k: usize, left: &[u8], right: &[u8]) -> (Vec<u8>, usize) {
    let mut out = vec![0u8; k];
    let mut lc = 0usize;
    let mut rc = 0usize;
    for (idx, dst) in out.iter_mut().enumerate() {
        if ((bm[idx >> 3] >> (idx & 7)) & 1) != 0 {
            *dst = right.get(rc).copied().unwrap_or(0);
            rc += 1;
        } else {
            *dst = left.get(lc).copied().unwrap_or(0);
            lc += 1;
        }
    }
    (out, rc)
}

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
                let pop_ref = naive_popcount(&bm, k);
                assert_eq!(popcount_bits(&bm, k), pop_ref);
                assert_eq!(popcount_bits_scalar(&bm, k), pop_ref);

                let k_right = pop_ref;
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
                let (ref_vv, ref_rc) = naive_merge(&bm, k, &left[..k_left], &right[..k_right]);
                assert_eq!(ref_rc, k_right);

                let mut expected_vv = vec![0u8; k];
                let mut actual_vv = vec![0u8; k];
                assert_eq!(
                    merge_vec_vec_scalar(&bm, k, &left, &right, &mut expected_vv),
                    k_right
                );
                assert_eq!(expected_vv, ref_vv);
                assert_eq!(
                    merge_vec_vec(&bm, k, &left, &right, &mut actual_vv),
                    k_right
                );
                assert_eq!(actual_vv, ref_vv);

                let mut ip_left = vec![0u8; k + slack];
                ip_left[k_right..k].copy_from_slice(&left[..k_left]);
                // SAFETY: `bm` covers `k` bits and `ip_left.len() >= k`.
                let rc_ip_left =
                    unsafe { merge_vec_vec_in_place_left(&bm, k, k_right, &right, &mut ip_left) };
                assert_eq!(rc_ip_left, k_right);
                assert_eq!(&ip_left[..k], &ref_vv[..]);

                let mut ip_right = vec![0u8; k + slack];
                ip_right[k_left..k].copy_from_slice(&right[..k_right]);
                // SAFETY: `bm` covers `k` bits and `ip_right.len() >= k`.
                let rc_ip_right =
                    unsafe { merge_vec_vec_in_place_right(&bm, k, &left, k_left, &mut ip_right) };
                assert_eq!(rc_ip_right, k_right);
                assert_eq!(&ip_right[..k], &ref_vv[..]);

                // 2. cst_vec disjoint + in-place
                let cst_left = vec![42u8; k_left];
                let (ref_cv, _) = naive_merge(&bm, k, &cst_left, &right[..k_right]);
                let mut expected_cv = vec![0u8; k];
                let mut actual_cv = vec![0u8; k];
                assert_eq!(
                    merge_cst_vec_scalar(&bm, k, 42, &right, &mut expected_cv),
                    k_right
                );
                assert_eq!(expected_cv, ref_cv);
                assert_eq!(merge_cst_vec(&bm, k, 42, &right, &mut actual_cv), k_right);
                assert_eq!(actual_cv, ref_cv);

                let mut ip_cv = vec![0u8; k + slack];
                ip_cv[k_left..k].copy_from_slice(&right[..k_right]);
                // SAFETY: `bm` covers `k` bits and `ip_cv.len() >= k`.
                let vc_ip_cv = unsafe { merge_cst_vec_in_place(&bm, k, 42, k_left, &mut ip_cv) };
                assert_eq!(vc_ip_cv, k_right);
                assert_eq!(&ip_cv[..k], &ref_cv[..]);

                // 3. vec_cst disjoint + in-place
                let cst_right = vec![99u8; k_right];
                let (ref_vc, _) = naive_merge(&bm, k, &left[..k_left], &cst_right);
                let mut expected_vc = vec![0u8; k];
                let mut actual_vc = vec![0u8; k];
                assert_eq!(
                    merge_vec_cst_scalar(&bm, k, &left, 99, &mut expected_vc),
                    k_left
                );
                assert_eq!(expected_vc, ref_vc);
                assert_eq!(merge_vec_cst(&bm, k, &left, 99, &mut actual_vc), k_left);
                assert_eq!(actual_vc, ref_vc);

                let mut ip_vc = vec![0u8; k + slack];
                ip_vc[k_right..k].copy_from_slice(&left[..k_left]);
                // SAFETY: `bm` covers `k` bits and `ip_vc.len() >= k`.
                let vc_ip_vc = unsafe { merge_vec_cst_in_place(&bm, k, k_right, 99, &mut ip_vc) };
                assert_eq!(vc_ip_vc, k_left);
                assert_eq!(&ip_vc[..k], &ref_vc[..]);

                // 4. cst_cst
                let (ref_cc, _) = naive_merge(&bm, k, &vec![17u8; k_left], &vec![131u8; k_right]);
                let mut expected_cc = vec![0u8; k];
                let mut actual_cc = vec![0u8; k];
                merge_cst_cst_scalar(&bm, k, 17, 131, &mut expected_cc);
                merge_cst_cst(&bm, k, 17, 131, &mut actual_cc);
                assert_eq!(expected_cc, ref_cc);
                assert_eq!(actual_cc, ref_cc);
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
    let mut ip_buf = [0u8; 16];
    for mask in 0u32..=0xFFFF {
        let bm = [(mask & 0xFF) as u8, (mask >> 8) as u8];
        let ones = mask.count_ones() as usize;
        let zeros = 16 - ones;

        let mut lc = 0usize;
        let mut rc = 0usize;
        for bit in 0..16 {
            if ((mask >> bit) & 1) != 0 {
                expected[bit] = right[rc];
                rc += 1;
            } else {
                expected[bit] = left[lc];
                lc += 1;
            }
        }

        assert_eq!(
            merge_vec_vec_scalar(&bm, 16, &left, &right, &mut actual),
            ones
        );
        assert_eq!(actual, expected, "vec_vec_scalar mask={mask:#06x}");
        assert_eq!(merge_vec_vec(&bm, 16, &left, &right, &mut actual), ones);
        assert_eq!(actual, expected, "vec_vec mask={mask:#06x}");

        ip_buf[ones..16].copy_from_slice(&left[..zeros]);
        // SAFETY: `bm` has 16 bits and `ip_buf` has 16 bytes.
        assert_eq!(
            unsafe { merge_vec_vec_in_place_left(&bm, 16, ones, &right[..ones], &mut ip_buf) },
            ones
        );
        assert_eq!(ip_buf, expected, "ip_left mask={mask:#06x}");

        ip_buf[zeros..16].copy_from_slice(&right[..ones]);
        // SAFETY: `bm` has 16 bits and `ip_buf` has 16 bytes.
        assert_eq!(
            unsafe { merge_vec_vec_in_place_right(&bm, 16, &left[..zeros], zeros, &mut ip_buf) },
            ones
        );
        assert_eq!(ip_buf, expected, "ip_right mask={mask:#06x}");

        for bit in 0..16 {
            if ((mask >> bit) & 1) == 0 {
                expected[bit] = 42;
            }
        }
        assert_eq!(merge_cst_vec_scalar(&bm, 16, 42, &right, &mut actual), ones);
        assert_eq!(actual, expected, "cst_vec_scalar mask={mask:#06x}");
        assert_eq!(merge_cst_vec(&bm, 16, 42, &right, &mut actual), ones);
        assert_eq!(actual, expected, "cst_vec mask={mask:#06x}");

        lc = 0;
        for bit in 0..16 {
            if ((mask >> bit) & 1) != 0 {
                expected[bit] = 99;
            } else {
                expected[bit] = left[lc];
                lc += 1;
            }
        }
        assert_eq!(merge_vec_cst_scalar(&bm, 16, &left, 99, &mut actual), zeros);
        assert_eq!(actual, expected, "vec_cst_scalar mask={mask:#06x}");
        assert_eq!(merge_vec_cst(&bm, 16, &left, 99, &mut actual), zeros);
        assert_eq!(actual, expected, "vec_cst mask={mask:#06x}");
    }
}

#[test]
fn test_simd_merge_corrupted_counts_bounds_safe() -> Result<()> {
    with_each_simd_level(|| {
        simd_merge_corrupted_counts_bounds_safe();
        Ok(())
    })
}

fn simd_merge_corrupted_counts_bounds_safe() {
    let mut rng = StdRng::seed_from_u64(0xC0DE_007E_D5AF_E123);
    let lengths = [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 129];

    for &k in &lengths {
        let nbytes = k.div_ceil(8);
        let bitmaps = [
            vec![0x00u8; nbytes],
            vec![0xFFu8; nbytes],
            vec![0xAAu8; nbytes],
            vec![0x55u8; nbytes],
            (0..nbytes).map(|_| rng.random::<u8>()).collect(),
        ];

        for bm in &bitmaps {
            let true_ones = naive_popcount(bm, k);
            let true_zeros = k - true_ones;

            // 1. Disjoint merges with truncated `left` and `right` slices (including empty).
            for &l_len in &[0usize, 1, true_zeros / 2, true_zeros] {
                for &r_len in &[0usize, 1, true_ones / 2, true_ones] {
                    let left: Vec<u8> = (0..l_len).map(|i| (10 + i) as u8).collect();
                    let right: Vec<u8> = (0..r_len).map(|i| (150 + i) as u8).collect();
                    let (ref_vv, _) = naive_merge(bm, k, &left, &right);

                    let mut out = vec![0xEEu8; k];
                    assert_eq!(merge_vec_vec(bm, k, &left, &right, &mut out), true_ones);
                    assert_eq!(out, ref_vv);

                    out.fill(0xEE);
                    assert_eq!(
                        merge_vec_vec_scalar(bm, k, &left, &right, &mut out),
                        true_ones
                    );
                    assert_eq!(out, ref_vv);

                    let (ref_cv, _) = naive_merge(bm, k, &vec![42u8; k], &right);
                    out.fill(0xEE);
                    assert_eq!(merge_cst_vec(bm, k, 42, &right, &mut out), true_ones);
                    assert_eq!(out, ref_cv);
                    out.fill(0xEE);
                    assert_eq!(merge_cst_vec_scalar(bm, k, 42, &right, &mut out), true_ones);
                    assert_eq!(out, ref_cv);

                    let (ref_vc, _) = naive_merge(bm, k, &left, &vec![99u8; k]);
                    out.fill(0xEE);
                    assert_eq!(merge_vec_cst(bm, k, &left, 99, &mut out), true_zeros);
                    assert_eq!(out, ref_vc);
                    out.fill(0xEE);
                    assert_eq!(merge_vec_cst_scalar(bm, k, &left, 99, &mut out), true_zeros);
                    assert_eq!(out, ref_vc);
                }
            }

            // 2. In-place merges with arbitrary corrupted `k_right` / `k_left` and truncated side
            //    buffers, both with zero slack (`buf.len() == k`) and with `MERGE_OVERREAD`.
            let bad_counts = [
                0usize,
                1,
                true_ones / 2,
                true_ones.saturating_sub(1),
                true_ones,
                true_ones + 1,
                true_zeros,
                k,
                k + 1,
                k + 100,
                usize::MAX,
            ];
            for slack in [0usize, MERGE_OVERREAD] {
                for &bad_count in &bad_counts {
                    for side_len in [0usize, 1, k / 2, k] {
                        let side: Vec<u8> = (0..side_len).map(|i| (33 + i) as u8).collect();
                        let mut buf = vec![0x77u8; k + slack];

                        // SAFETY: `bm` covers `k` bits and `buf.len() >= k`; all four kernels
                        // clamp reads against slice bounds even when `bad_count` is corrupted.
                        unsafe {
                            assert_eq!(
                                merge_vec_vec_in_place_left(bm, k, bad_count, &side, &mut buf),
                                true_ones
                            );
                            buf.fill(0x77);
                            assert_eq!(
                                merge_vec_vec_in_place_right(bm, k, &side, bad_count, &mut buf),
                                true_ones
                            );
                            buf.fill(0x77);
                            assert_eq!(
                                merge_cst_vec_in_place(bm, k, 42, bad_count, &mut buf),
                                true_ones
                            );
                            buf.fill(0x77);
                            assert_eq!(
                                merge_vec_cst_in_place(bm, k, bad_count, 99, &mut buf),
                                true_zeros
                            );
                        }
                    }
                }
            }
        }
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
        let mut ref_mask = 0u64;
        for (bit, &b) in chunk.iter().enumerate() {
            ref_mask |= u64::from(b) << bit;
        }
        assert_eq!(pack_64_bytes01_scalar(&chunk), ref_mask);
        assert_eq!(pack_64_bytes01(&chunk), ref_mask);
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
fn test_simd_partition_ranks_matches_scalar() {
    let mut rng = StdRng::seed_from_u64(0x9A71_7100);
    let lengths = [
        0usize, 1, 7, 8, 15, 16, 17, 31, 32, 63, 64, 65, 127, 128, 255, 513,
    ];
    for pivot in [0u8, 1, 16, 127, 128, 255] {
        for &n in &lengths {
            let ranks: Vec<u8> = (0..n).map(|_| rng.random::<u8>()).collect();
            let bm_bytes = n.div_ceil(8);

            let mut bm_ref = vec![0u8; bm_bytes];
            let mut l_ref = Vec::new();
            let mut r_ref = Vec::new();
            for (idx, &rank) in ranks.iter().enumerate() {
                if rank >= pivot {
                    bm_ref[idx >> 3] |= 1u8 << (idx & 7);
                    r_ref.push(rank);
                } else {
                    l_ref.push(rank);
                }
            }

            let mut bm_exp = vec![0u8; bm_bytes];
            let mut l_exp = vec![0u8; n + PARTITION_SLACK];
            let mut r_exp = vec![0u8; n + PARTITION_SLACK];
            let k_exp = partition_ranks_scalar(&ranks, pivot, &mut bm_exp, &mut l_exp, &mut r_exp);
            assert_eq!(k_exp, r_ref.len());
            assert_eq!(bm_exp, bm_ref);
            assert_eq!(&l_exp[..l_ref.len()], &l_ref[..]);
            assert_eq!(&r_exp[..r_ref.len()], &r_ref[..]);

            let mut bm_act = vec![0u8; bm_bytes];
            let mut l_act = vec![0u8; n + PARTITION_SLACK];
            let mut r_act = vec![0u8; n + PARTITION_SLACK];
            let k_act =
                partition_ranks_by_pivot(&ranks, pivot, &mut bm_act, &mut l_act, &mut r_act);
            assert_eq!(k_act, r_ref.len(), "pivot={pivot}, n={n}");
            assert_eq!(bm_act, bm_ref, "pivot={pivot}, n={n}");
            assert_eq!(&l_act[..l_ref.len()], &l_ref[..]);
            assert_eq!(&r_act[..r_ref.len()], &r_ref[..]);

            for (keep_left, keep_right) in
                [(true, true), (true, false), (false, true), (false, false)]
            {
                let mut bm_sides = vec![0xFFu8; bm_bytes];
                let mut l_sides = if keep_left {
                    vec![0u8; n + PARTITION_SLACK]
                } else {
                    Vec::new()
                };
                let mut r_sides = if keep_right {
                    vec![0u8; n + PARTITION_SLACK]
                } else {
                    Vec::new()
                };
                let k_sides = partition_ranks_for_children(
                    &ranks,
                    pivot,
                    &mut bm_sides,
                    &mut l_sides,
                    &mut r_sides,
                    keep_left,
                    keep_right,
                );
                assert_eq!(k_sides, r_ref.len());
                assert_eq!(bm_sides, bm_ref);
                if keep_left {
                    assert_eq!(&l_sides[..l_ref.len()], &l_ref[..]);
                }
                if keep_right {
                    assert_eq!(&r_sides[..r_ref.len()], &r_ref[..]);
                }
            }
        }
    }
}

#[test]
fn test_simd_lut_and_histogram_helpers() {
    let mut lut = [0u8; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = ((i * 5 + 3) % 250) as u8;
    }
    let input: Vec<u8> = (0..=255u8).collect();
    let mut out = vec![0u8; 256];
    assert!(!map_bytes_lut(&input, &lut, &mut out));
    assert_eq!(out.as_slice(), &lut[..]);

    lut[123] = 0xFF;
    assert!(map_bytes_lut(&input, &lut, &mut out));
    assert_eq!(out[123], 0xFF);
    assert!(!map_bytes_lut(&input[..100], &lut, &mut out[..100]));

    let mut counts = [7u64; 256];
    assert!(!accumulate_histogram_simd(&input, &mut counts));
    assert_eq!(counts, [7u64; 256]);

    let src = [1u8, 5, 200];
    let mut dst = [MaybeUninit::<u32>::uninit(); 3];
    map_into(&mut dst, &src, |v| (v * 10) as u32);
    // SAFETY: `map_into` initialized every element of `dst`.
    let initialized = dst.map(|v| unsafe { v.assume_init() });
    assert_eq!(initialized, [10u32, 50, 2000]);
}
