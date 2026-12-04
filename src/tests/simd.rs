// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

use super::with_each_simd_level;
use crate::Result;
use crate::bitmap_rans::BM_RANS_L;
use crate::bitmap_rans::static_enc_dec_tables;
use crate::simd::MERGE_OVERREAD;
use crate::simd::PARTITION_SLACK;
use crate::simd::accumulate_histogram_simd;
use crate::simd::decode_byte_rans;
use crate::simd::encode_byte_rans_simd;
use crate::simd::map_bytes_lut;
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
use crate::simd::read_flat_code;
use crate::simd::test_only;
use crate::simd::unpack_flat_codes;
use crate::simd::unpack_flat_codes_scalar;
use crate::simd::unpack_flat_wide_scalar;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::MaybeUninit;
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

    // Sweep every length `0..=550` on `Uniform`, `SkewLow`, and `SkewHigh` (hitting every NEON
    // 512-bit popcount iteration, 128-byte pipelined merge, 64-byte epilogue, 16-byte loop, 8-byte
    // residue, and bit tail), plus key lengths up to 2,048 across all 7 bitmap patterns.
    let key_lengths = [
        0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 512, 513,
        1_024, 2_048,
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
        let sweep_all_550 = matches!(pat, Pattern::Uniform | Pattern::SkewLow | Pattern::SkewHigh);
        let lengths: Vec<usize> = if sweep_all_550 {
            (0..=550).chain([1_024usize, 2_048]).collect()
        } else {
            key_lengths.to_vec()
        };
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
                merge_vec_vec_scalar(&bm, k, &left, &right, &mut expected_vv);
                assert_eq!(expected_vv, ref_vv);
                assert_eq!(
                    merge_vec_vec(&bm, k, &left, &right, &mut actual_vv),
                    k_right
                );
                assert_eq!(actual_vv, ref_vv);

                let mut ip_left = vec![0u8; k + slack];
                ip_left[k_right..k].copy_from_slice(&left[..k_left]);
                let rc_ip_left = merge_vec_vec_in_place_left(&bm, k, k_right, &right, &mut ip_left);
                assert_eq!(rc_ip_left, k_right);
                assert_eq!(&ip_left[..k], &ref_vv[..]);

                let mut ip_right = vec![0u8; k + slack];
                ip_right[k_left..k].copy_from_slice(&right[..k_right]);
                let rc_ip_right =
                    merge_vec_vec_in_place_right(&bm, k, &left, k_left, &mut ip_right);
                assert_eq!(rc_ip_right, k_right);
                assert_eq!(&ip_right[..k], &ref_vv[..]);

                // 2. cst_vec disjoint + in-place
                let cst_left = vec![42u8; k_left];
                let (ref_cv, _) = naive_merge(&bm, k, &cst_left, &right[..k_right]);
                let mut expected_cv = vec![0u8; k];
                let mut actual_cv = vec![0u8; k];
                merge_cst_vec_scalar(&bm, k, 42, &right, &mut expected_cv);
                assert_eq!(expected_cv, ref_cv);
                assert_eq!(merge_cst_vec(&bm, k, 42, &right, &mut actual_cv), k_right);
                assert_eq!(actual_cv, ref_cv);

                let mut ip_cv = vec![0u8; k + slack];
                ip_cv[k_left..k].copy_from_slice(&right[..k_right]);
                let vc_ip_cv = merge_cst_vec_in_place(&bm, k, 42, k_left, &mut ip_cv);
                assert_eq!(vc_ip_cv, k_right);
                assert_eq!(&ip_cv[..k], &ref_cv[..]);

                // 3. vec_cst disjoint + in-place
                let cst_right = vec![99u8; k_right];
                let (ref_vc, _) = naive_merge(&bm, k, &left[..k_left], &cst_right);
                let mut expected_vc = vec![0u8; k];
                let mut actual_vc = vec![0u8; k];
                merge_vec_cst_scalar(&bm, k, &left, 99, &mut expected_vc);
                assert_eq!(expected_vc, ref_vc);
                assert_eq!(merge_vec_cst(&bm, k, &left, 99, &mut actual_vc), k_right);
                assert_eq!(actual_vc, ref_vc);

                let mut ip_vc = vec![0u8; k + slack];
                ip_vc[k_right..k].copy_from_slice(&left[..k_left]);
                let vc_ip_vc = merge_vec_cst_in_place(&bm, k, k_right, 99, &mut ip_vc);
                assert_eq!(vc_ip_vc, k_right);
                assert_eq!(&ip_vc[..k], &ref_vc[..]);

                // 4. cst_cst (depth-1 flat decode)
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
fn test_simd_flat_pack_and_unpack_depths_1_to_8_match_scalar() -> Result<()> {
    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0xF1A7_51D0);
        let lengths = [
            0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 127, 128, 129, 255,
            256, 257, 384, 511, 512, 513, 640, 647, 1_024, 1_159,
        ];
        for depth in 2u8..=8 {
            let cardinality = 1usize << depth;
            let mut c2s = [0u8; 256];
            for (i, slot) in c2s.iter_mut().take(cardinality).enumerate() {
                *slot = ((i * 7 + 11) % 256) as u8;
            }
            let mut identity = [0u8; 256];
            for (i, slot) in identity.iter_mut().enumerate() {
                *slot = i as u8;
            }
            for &n in &lengths {
                let base = 256 - cardinality;
                let ranks: Vec<u8> = (0..n)
                    .map(|_| (base + rng.random_range(0..cardinality)) as u8)
                    .collect();
                let mut packed = Vec::new();
                let mut packed_scalar = Vec::new();
                pack_flat_codes(depth, &ranks, base as u8, &mut packed);
                pack_flat_codes_scalar(depth, &ranks, base as u8, &mut packed_scalar);
                assert_eq!(packed, packed_scalar, "pack mismatch depth={depth}, n={n}");
                assert_eq!(packed.len(), (n * usize::from(depth)).div_ceil(8));
                for (pos, &r) in ranks.iter().enumerate() {
                    assert_eq!(
                        read_flat_code(&packed, n, depth, pos),
                        usize::from(r) - base,
                        "read_flat_code mismatch depth={depth}, n={n}, pos={pos}"
                    );
                }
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
                    assert_eq!(actual, decoded, "roundtrip depth={depth}, n={n}");
                    let mut packed_scal = vec![0xAAu8; 3];
                    let mut packed_simd = vec![0xAAu8; 3];
                    pack_flat_codes_scalar(depth, &ranks, base as u8, &mut packed_scal);
                    pack_flat_codes(depth, &ranks, base as u8, &mut packed_simd);
                    assert_eq!(
                        packed_simd, packed_scal,
                        "pack depth={depth}, base={base}, n={n}"
                    );

                    let packed = &packed_simd[3..];
                    for table in [&c2s, &identity] {
                        let mut expected = vec![0u8; n];
                        let mut actual = vec![0u8; n];
                        unpack_flat_wide_scalar(depth, n, packed, table, &mut expected);
                        unpack_flat_codes(depth, n, packed, table, &mut actual);
                        assert_eq!(actual, expected, "unpack depth={depth}, base={base}, n={n}");
                        if depth <= 6 {
                            let c64: &[u8; 64] = table[..64]
                                .try_into()
                                .map_err(|_| crate::error::pivco_err!("short"))?;
                            unpack_flat_codes_scalar(depth, n, packed, c64, &mut expected);
                            assert_eq!(
                                actual, expected,
                                "unpack narrow depth={depth}, base={base}, n={n}"
                            );
                        }
                        for (idx, &r) in ranks.iter().enumerate() {
                            assert_eq!(actual[idx], table[usize::from(r.wrapping_sub(base as u8))]);
                        }
                    }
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

        merge_vec_vec_scalar(&bm, 16, &left, &right, &mut actual);
        assert_eq!(actual, expected, "vec_vec_scalar mask={mask:#06x}");
        assert_eq!(merge_vec_vec(&bm, 16, &left, &right, &mut actual), ones);
        assert_eq!(actual, expected, "vec_vec mask={mask:#06x}");

        ip_buf[ones..16].copy_from_slice(&left[..zeros]);
        assert_eq!(
            merge_vec_vec_in_place_left(&bm, 16, ones, &right[..ones], &mut ip_buf),
            ones
        );
        assert_eq!(ip_buf, expected, "ip_left mask={mask:#06x}");

        ip_buf[zeros..16].copy_from_slice(&right[..ones]);
        assert_eq!(
            merge_vec_vec_in_place_right(&bm, 16, &left[..zeros], zeros, &mut ip_buf),
            ones
        );
        assert_eq!(ip_buf, expected, "ip_right mask={mask:#06x}");

        for bit in 0..16 {
            if ((mask >> bit) & 1) == 0 {
                expected[bit] = 42;
            }
        }
        merge_cst_vec_scalar(&bm, 16, 42, &right, &mut actual);
        assert_eq!(actual, expected, "cst_vec_scalar mask={mask:#06x}");
        assert_eq!(merge_cst_vec(&bm, 16, 42, &right, &mut actual), ones);
        assert_eq!(actual, expected, "cst_vec mask={mask:#06x}");
        ip_buf[zeros..16].copy_from_slice(&right[..ones]);
        assert_eq!(
            merge_cst_vec_in_place(&bm, 16, 42, zeros, &mut ip_buf),
            ones
        );
        assert_eq!(ip_buf, expected, "ip_cst_vec mask={mask:#06x}");

        lc = 0;
        for bit in 0..16 {
            if ((mask >> bit) & 1) != 0 {
                expected[bit] = 99;
            } else {
                expected[bit] = left[lc];
                lc += 1;
            }
        }
        merge_vec_cst_scalar(&bm, 16, &left, 99, &mut actual);
        assert_eq!(actual, expected, "vec_cst_scalar mask={mask:#06x}");
        assert_eq!(merge_vec_cst(&bm, 16, &left, 99, &mut actual), ones);
        assert_eq!(actual, expected, "vec_cst mask={mask:#06x}");
        ip_buf[ones..16].copy_from_slice(&left[..zeros]);
        assert_eq!(merge_vec_cst_in_place(&bm, 16, ones, 99, &mut ip_buf), ones);
        assert_eq!(ip_buf, expected, "ip_vec_cst mask={mask:#06x}");

        for bit in 0..16 {
            expected[bit] = if ((mask >> bit) & 1) != 0 { 99 } else { 42 };
        }
        merge_cst_cst(&bm, 16, 42, 99, &mut actual);
        assert_eq!(actual, expected, "cst_cst mask={mask:#06x}");
    }
}

#[test]
fn test_simd_merge_corrupted_counts_bounds_safe() -> Result<()> {
    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0xC0DE_007E_D5AF_E123);
        let lengths = [
            0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65, 128, 129, 193,
        ];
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
                for &l_len in &[0usize, 1, 16, true_zeros / 2, true_zeros] {
                    for &r_len in &[0usize, 1, 16, true_ones / 2, true_ones] {
                        let left: Vec<u8> = (0..l_len).map(|i| (10 + i) as u8).collect();
                        let right: Vec<u8> = (0..r_len).map(|i| (150 + i) as u8).collect();
                        let (ref_vv, _) = naive_merge(bm, k, &left, &right);
                        let mut out = vec![0xEEu8; k];
                        assert_eq!(merge_vec_vec(bm, k, &left, &right, &mut out), true_ones);
                        assert_eq!(out, ref_vv);
                        let (ref_cv, _) = naive_merge(bm, k, &vec![42u8; k], &right);
                        out.fill(0xEE);
                        assert_eq!(merge_cst_vec(bm, k, 42, &right, &mut out), true_ones);
                        assert_eq!(out, ref_cv);
                        let (ref_vc, _) = naive_merge(bm, k, &left, &vec![99u8; k]);
                        out.fill(0xEE);
                        assert_eq!(merge_vec_cst(bm, k, &left, 99, &mut out), true_ones);
                        assert_eq!(out, ref_vc);
                    }
                }
            }
        }
        Ok(())
    })
}

#[test]
fn test_simd_pack_flat_codes_matches_scalar() -> Result<()> {
    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0xE0C0_DE55);
        let lengths = [
            0usize, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256, 257, 384, 511,
            512, 513, 640, 659, 1_024, 1_171,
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
                    let mut expected = vec![0xA5u8; 3];
                    let mut actual = vec![0xA5u8; 3];
                    pack_flat_codes_scalar(depth, &ranks, base_rank, &mut expected);
                    pack_flat_codes(depth, &ranks, base_rank, &mut actual);
                    assert_eq!(actual, expected, "depth={depth}, base={base_rank}, n={n}");
                }
            }
        }
        Ok(())
    })
}

#[test]
fn test_simd_partition_ranks_matches_scalar() -> Result<()> {
    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0x9A71_7100);
        let lengths = [
            0usize, 1, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 63, 64, 65, 127, 128, 129, 191, 192,
            193, 255, 256, 513,
        ];
        for pivot in [0u8, 1, 16, 127, 128, 255] {
            for &n in &lengths {
                let ranks: Vec<u8> = (0..n).map(|_| rng.random::<u8>()).collect();
                let bm_bytes = n.div_ceil(8);
                let mut bm_exp = vec![0u8; bm_bytes];
                let mut l_exp = vec![0u8; n + 8];
                let mut r_exp = vec![0u8; n + 8];
                let k_exp =
                    partition_ranks_scalar(&ranks, pivot, &mut bm_exp, &mut l_exp, &mut r_exp);

                let mut bm_act = vec![0u8; bm_bytes];
                let mut l_act = vec![0u8; n + 8];
                let mut r_act = vec![0u8; n + 8];
                let k_act =
                    partition_ranks_by_pivot(&ranks, pivot, &mut bm_act, &mut l_act, &mut r_act);

                assert_eq!(k_act, k_exp, "pivot={pivot}, n={n}");
                assert_eq!(bm_act, bm_exp, "pivot={pivot}, n={n}");
                assert_eq!(&l_act[..n - k_exp], &l_exp[..n - k_exp]);
                assert_eq!(&r_act[..k_exp], &r_exp[..k_exp]);

                for (need_left, need_right) in
                    [(false, false), (false, true), (true, false), (true, true)]
                {
                    let mut bm_side = vec![0u8; bm_bytes];
                    let mut l_side = if need_left {
                        vec![0u8; n + crate::simd::PARTITION_SLACK]
                    } else {
                        Vec::new()
                    };
                    let mut r_side = if need_right {
                        vec![0u8; n + crate::simd::PARTITION_SLACK]
                    } else {
                        Vec::new()
                    };
                    let k_side = crate::simd::partition_ranks_for_children(
                        &ranks,
                        pivot,
                        &mut bm_side,
                        &mut l_side,
                        &mut r_side,
                        need_left,
                        need_right,
                    );
                    assert_eq!(
                        k_side, k_exp,
                        "pivot={pivot}, n={n}, sides=({need_left},{need_right})"
                    );
                    assert_eq!(
                        bm_side, bm_exp,
                        "pivot={pivot}, n={n}, sides=({need_left},{need_right})"
                    );
                    if need_left {
                        assert_eq!(&l_side[..n - k_exp], &l_exp[..n - k_exp]);
                    }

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
                        assert_eq!(k_sides, k_exp);
                        assert_eq!(bm_sides, bm_exp);
                        if keep_left {
                            let l_count = n - k_exp;
                            assert_eq!(&l_sides[..l_count], &l_exp[..l_count]);
                        }
                        if keep_right {
                            assert_eq!(&r_sides[..k_exp], &r_exp[..k_exp]);
                        }
                    }

                    // Also verify in-place left compaction (`ranks_buf` aliases `left_out`).
                    let mut bm_ip = vec![0u8; bm_bytes];
                    let mut ranks_ip = vec![0u8; n + crate::simd::PARTITION_SLACK];
                    ranks_ip[..n].copy_from_slice(&ranks);
                    let mut r_ip = if need_right {
                        vec![0u8; n + crate::simd::PARTITION_SLACK]
                    } else {
                        Vec::new()
                    };
                    let k_ip = crate::simd::partition_ranks_in_place_for_children(
                        &mut ranks_ip,
                        n,
                        pivot,
                        &mut bm_ip,
                        &mut r_ip,
                        need_left,
                        need_right,
                    );
                    assert_eq!(
                        k_ip, k_exp,
                        "in-place pivot={pivot}, n={n}, sides=({need_left},{need_right})"
                    );
                    assert_eq!(
                        bm_ip, bm_exp,
                        "in-place bm pivot={pivot}, n={n}, sides=({need_left},{need_right})"
                    );
                    if need_left {
                        assert_eq!(&ranks_ip[..n - k_exp], &l_exp[..n - k_exp]);
                    }
                    if need_right {
                        assert_eq!(&r_ip[..k_exp], &r_exp[..k_exp]);
                    }
                }
            }
        }
        Ok(())
    })
}

#[test]
fn test_simd_map_bytes_lut_matches_scalar_and_missing_symbol() -> Result<()> {
    use crate::PivcoTree;
    use crate::PivcoTreeMode;
    use crate::simd::map_bytes_lut;
    use crate::simd::map_bytes_lut_bounded;
    use crate::simd::map_bytes_lut_scalar;
    use crate::simd::map_bytes_lut_unchecked;

    // 1. Full 256-entry bijective permutation (includes valid rank 255 == 0xFF).
    let mut full_lut = [0u8; 256];
    for (i, slot) in full_lut.iter_mut().enumerate() {
        *slot = (i.wrapping_mul(197).wrapping_add(43) & 0xFF) as u8;
    }

    let all_bytes: [u8; 256] = core::array::from_fn(|i| i as u8);
    let mut out_full = [0u8; 256];
    let mut exp_full = [0u8; 256];
    map_bytes_lut_unchecked(&all_bytes, &full_lut, &mut out_full);
    let _ = map_bytes_lut_scalar(&all_bytes, &full_lut, &mut exp_full);
    assert_eq!(out_full, exp_full);

    // Bounded LUT tiers (`< 64`, `< 128`, `< 192`, and `>= 192`) across odd and aligned lengths.
    for max_sym in [0u8, 31, 63, 64, 127, 128, 191, 192, 255] {
        for len in [
            0usize, 1, 15, 16, 19, 20, 21, 47, 48, 49, 63, 64, 65, 96, 141,
        ] {
            let src_b: Vec<u8> = (0..len)
                .map(|i| ((i * 53 + 11) % (usize::from(max_sym) + 1)) as u8)
                .collect();
            let mut act_b = vec![0u8; len];
            let mut exp_b = vec![0u8; len];
            map_bytes_lut_bounded(&src_b, &full_lut, max_sym, &mut act_b);
            let _ = map_bytes_lut_scalar(&src_b, &full_lut, &mut exp_b);
            assert_eq!(act_b, exp_b, "bounded max_sym={max_sym}, len={len}");
        }
    }

    // Partial LUT with `0xFF` marking missing byte `0xAB` (and `0xFE` as highest valid rank).
    let mut partial_lut = [0u8; 256];
    for (i, slot) in partial_lut.iter_mut().enumerate() {
        *slot = ((i * 7 + 3) % 255) as u8;
    }
    partial_lut[0xAB] = 0xFF;

    for len in 0..=200usize {
        let mut src: Vec<u8> = (0..len)
            .map(|i| {
                let b = (i.wrapping_mul(73).wrapping_add(19) & 0xFF) as u8;
                if b == 0xAB { 0xAC } else { b }
            })
            .collect();
        let mut dst_unchk = vec![0u8; len];
        let mut dst_chk = vec![0u8; len];
        let mut dst_ref = vec![0u8; len];

        map_bytes_lut_unchecked(&src, &full_lut, &mut dst_unchk);
        let _ = map_bytes_lut_scalar(&src, &full_lut, &mut dst_ref);
        assert_eq!(dst_unchk, dst_ref, "unchecked mismatch at len={len}");

        let err_act = map_bytes_lut(&src, &partial_lut, &mut dst_chk);
        let err_ref = map_bytes_lut_scalar(&src, &partial_lut, &mut dst_ref);
        assert!(
            !err_act && !err_ref,
            "unexpected missing symbol at len={len}"
        );
        assert_eq!(dst_chk, dst_ref, "checked mismatch at len={len}");

        // Inject missing symbol `0xAB` at every lane offset `0..=64` within `src`.
        for bad_pos in 0..len.min(65) {
            let saved = src[bad_pos];
            src[bad_pos] = 0xAB;
            assert!(
                map_bytes_lut(&src, &partial_lut, &mut dst_chk),
                "missed 0xFF sentinel at len={len}, bad_pos={bad_pos}"
            );
            src[bad_pos] = saved;
        }
    }

    // 2. Round-trip `encode_byte_rans_simd` -> `decode_byte_rans` across bit lengths, tail masks,
    //    `flip` values, and tables, plus verify truncated renormalization stream rejection.
    let mut rng = StdRng::seed_from_u64(0x514D_D2A5);
    for table_idx in [0usize, 3, 7, 15] {
        let (enc_soa, dec_packed) = static_enc_dec_tables(table_idx);
        for len in [1usize, 7, 8, 31, 32, 33, 255, 256, 257, 1_029] {
            let nbytes = len.div_ceil(8);
            let tail_mask = if len.is_multiple_of(8) {
                0xFFu8
            } else {
                (1u8 << (len & 7)) - 1
            };
            for flip in [0x00u8, 0xFFu8] {
                let mut bm = vec![0u8; nbytes];
                for (i, slot) in bm.iter_mut().enumerate() {
                    let raw = if i % 11 == 0 {
                        0xFFu8
                    } else if i % 3 == 0 {
                        0x00u8
                    } else {
                        1u8 << (rng.random_range(0..8u32))
                    };
                    *slot = raw ^ flip;
                }
                bm[nbytes - 1] &= tail_mask;

                let mut states = [BM_RANS_L; 32];
                let mut words_rev = Vec::new();
                if encode_byte_rans_simd(&bm, flip, tail_mask, enc_soa, &mut states, &mut words_rev)
                {
                    let words: Vec<[u8; 2]> =
                        words_rev.iter().rev().map(|w| w.to_le_bytes()).collect();
                    let mut dec_states = states;
                    let mut out = vec![MaybeUninit::<u8>::uninit(); nbytes];
                    if let Some(res) = decode_byte_rans(
                        &mut dec_states,
                        dec_packed,
                        &words,
                        flip,
                        BM_RANS_L,
                        &mut out,
                    ) {
                        let used = res?;
                        assert_eq!(used, words.len());
                        assert_eq!(dec_states, [BM_RANS_L; 32]);
                        let mut decoded: Vec<u8> = out
                            .iter()
                            // SAFETY: `decode_byte_rans` initialized all `nbytes` bytes.
                            .map(|b| unsafe { b.assume_init() })
                            .collect();
                        decoded[nbytes - 1] &= tail_mask;
                        assert_eq!(decoded, bm, "table={table_idx} len={len} flip={flip:#x}");

                        if !words.is_empty() {
                            let mut bad_states = states;
                            let mut bad_out = vec![MaybeUninit::<u8>::uninit(); nbytes];
                            let trunc = decode_byte_rans(
                                &mut bad_states,
                                dec_packed,
                                &words[..words.len() - 1],
                                flip,
                                BM_RANS_L,
                                &mut bad_out,
                            );
                            assert!(matches!(trunc, Some(Err(_))));
                        }
                    }
                }
            }
        }
    }

    // Exhaustively test every single missing byte value `0..=255` across all 4 64-byte quadrants
    // and both NEON (`0..32`) and scalar (`32..48`) lanes of the 48B/iter loop.
    for missing_sym in 0u16..=255 {
        let missing = missing_sym as u8;
        let mut lut_one = [0u8; 256];
        for (i, slot) in lut_one.iter_mut().enumerate() {
            *slot = ((i * 11 + 5) % 255) as u8;
        }
        lut_one[usize::from(missing)] = 0xFF;
        let safe = missing.wrapping_add(1);
        let mut buf = [safe; 96];
        let mut dst = [0u8; 96];
        let mut exp = [0u8; 96];
        assert!(!map_bytes_lut(&buf, &lut_one, &mut dst));
        assert!(!map_bytes_lut_scalar(&buf, &lut_one, &mut exp));
        assert_eq!(dst, exp, "safe mismatch for missing={missing}");
        for pos in [0usize, 15, 16, 31, 32, 35, 36, 40, 47, 48, 79, 80, 95] {
            buf[pos] = missing;
            assert!(
                map_bytes_lut(&buf, &lut_one, &mut dst),
                "missed 0xFF for missing={missing} at pos={pos}"
            );
            let _ = map_bytes_lut_scalar(&buf, &lut_one, &mut exp);
            assert_eq!(
                dst, exp,
                "output mismatch for missing={missing} at pos={pos}"
            );
            buf[pos] = safe;
        }
    }

    // Exercise tricky boundary byte combinations (`0x00`, `0x7F`, `0x80`, `0xFE`) in the 48B/iter
    // 4-byte SWAR lanes (`32..48`, `80..96`) to rule out borrow/MSB false positives, and verify
    // NEON and scalar `compress_bytes` produce byte-for-byte identical containers.
    let mut tricky_lut = [0u8; 256];
    tricky_lut[0] = 0x00;
    tricky_lut[1] = 0x7F;
    tricky_lut[2] = 0x80;
    tricky_lut[3] = 0xFE;
    tricky_lut[4] = 0xFF;
    for combo in 0..256u32 {
        let mut block = [0u8; 96];
        for lane in 0..4 {
            let v0 = ((combo >> (lane * 2)) & 3) as u8;
            let v1 = (((combo >> (lane * 2)) + 1) & 3) as u8;
            block[32 + lane] = v0;
            block[36 + lane] = v1;
            block[40 + lane] = v1;
            block[44 + lane] = v0;
            block[80 + lane] = v0;
            block[84 + lane] = v1;
        }
        let mut out_chk = [0u8; 96];
        let mut out_ref = [0u8; 96];
        assert!(!map_bytes_lut(&block, &tricky_lut, &mut out_chk));
        assert!(!map_bytes_lut_scalar(&block, &tricky_lut, &mut out_ref));
        assert_eq!(out_chk, out_ref);
    }

    // Verify 2-symbol root fast path (`encode_two_leaf_block_trusted`) matches scalar bit-for-bit.
    for len in [1usize, 7, 8, 9, 15, 16, 63, 64, 65, 129, 2_053] {
        let two_sym: Vec<u8> = (0..len)
            .map(|i| if (i * 37 + 11) % 7 == 0 { 0xE5 } else { 0x1A })
            .collect();
        for opts in [crate::ByteOptions::ph(), crate::ByteOptions::pha()] {
            let exp2 = crate::compress_bytes(&two_sym, opts).unwrap();
            super::with_each_simd_level(|| {
                let act2 = crate::compress_bytes(&two_sym, opts)?;
                assert_eq!(act2, exp2, "two-leaf container mismatch len={len}");
                assert_eq!(crate::decompress_bytes(&act2)?, two_sym);
                Ok(())
            })
            .unwrap();
        }
    }

    let sample: Vec<u8> = (0..4099usize)
        .map(|i| ((i.wrapping_mul(131).wrapping_add(17)) % 97) as u8)
        .collect();
    let expected = crate::compress_bytes(&sample, crate::ByteOptions::pha()).unwrap();
    super::with_each_simd_level(|| {
        let actual = crate::compress_bytes(&sample, crate::ByteOptions::pha())?;
        assert_eq!(actual, expected);
        let decoded = crate::decompress_bytes(&actual)?;
        assert_eq!(decoded, sample);
        Ok(())
    })?;
    Ok(())
}

#[test]
fn test_simd_checked_bounded_lut_all_bytes_eq_and_patch_unseen() -> crate::Result<()> {
    use crate::simd::all_bytes_eq;
    use crate::simd::map_bytes_lut_checked;
    use crate::simd::map_bytes_lut_scalar;
    use crate::simd::patch_unseen_counts;

    // 1. `map_bytes_lut_checked` across `< 64`, `< 128`, `< 192`, and `>= 192` max_sym tiers.
    super::with_each_simd_level(|| {
        for max_sym in [0u8, 15, 31, 63, 64, 127, 128, 191, 192, 254] {
            let mut lut = [0xFFu8; 256];
            let mut rank = 0u8;
            for s in 0..=max_sym {
                if s != 17 && s != 93 {
                    lut[usize::from(s)] = rank;
                    rank = rank.wrapping_add(1).min(254);
                }
            }
            for len in [0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 145] {
                let mut src: Vec<u8> = (0..len)
                    .map(|i| {
                        let mut v = ((i * 37 + 5) % (usize::from(max_sym) + 1)) as u8;
                        if v == 17 || v == 93 {
                            v = 0;
                        }
                        v
                    })
                    .collect();
                let mut act = vec![0u8; len];
                let mut exp = vec![0u8; len];
                assert!(!map_bytes_lut_checked(&src, &lut, max_sym, &mut act));
                assert!(!map_bytes_lut_scalar(&src, &lut, &mut exp));
                assert_eq!(act, exp);

                for bad_pos in 0..len.min(66) {
                    let saved = src[bad_pos];
                    for &bad_byte in &[17u8, 93u8, max_sym.saturating_add(1).max(17)] {
                        if lut[usize::from(bad_byte)] != 0xFF {
                            continue;
                        }
                        src[bad_pos] = bad_byte;
                        assert!(
                            map_bytes_lut_checked(&src, &lut, max_sym, &mut act),
                            "missed bad byte {bad_byte} at pos={bad_pos}, len={len}, max_sym={max_sym}"
                        );
                    }
                    src[bad_pos] = saved;
                }
            }
        }

        // 2. `all_bytes_eq` across aligned and tail lengths.
        for len in [0usize, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 139] {
            let mut buf = vec![0x5Au8; len];
            assert!(all_bytes_eq(&buf, 0x5A));
            if len > 0 {
                assert!(!all_bytes_eq(&buf, 0x5B));
            }
            for pos in 0..len {
                buf[pos] = 0x5B;
                assert!(
                    !all_bytes_eq(&buf, 0x5A),
                    "missed diff at pos={pos}, len={len}"
                );
                buf[pos] = 0x5A;
            }
        }
        Ok(())
    })?;

    // 3. `patch_unseen_counts` exactness and `max_unseen` early stop across SIMD levels.
    let mut data: Vec<u8> = (0..4_200).map(|i| b'a' + (i % 16) as u8).collect();
    data[13] = 0xFE;
    data[1_025] = 0xFE;
    data[2_500] = 0x03;
    data[4_199] = 0xFF;

    let mut base_counts = [0u64; 256];
    for sym in b'a'..=(b'a' + 15) {
        base_counts[usize::from(sym)] = 250;
    }
    super::with_each_simd_level(|| {
        let mut c = base_counts;
        let hits = patch_unseen_counts(&data, &mut c, 100);
        assert_eq!(hits, 4);
        assert_eq!(c[0xFE], 2);
        assert_eq!(c[0x03], 1);
        assert_eq!(c[0xFF], 1);

        let mut c_cap = base_counts;
        let capped = patch_unseen_counts(&data, &mut c_cap, 2);
        assert!(capped > 2);
        Ok(())
    })
}

#[test]
fn test_simd_raw_quad_merge_and_part_match_scalar() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x51A0_00AD);
    let lengths = [
        0usize, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 191, 192, 193,
        255, 256, 513,
    ];
    for &n in &lengths {
        let ranks: Vec<u8> = (0..n).map(|_| rng.random::<u8>()).collect();
        let nbytes = n.div_ceil(8);
        let (piv_l, piv_p, piv_r) = (64u8, 128u8, 192u8);

        if n >= 64 {
            let exp_s = crate::simd::quad_stratified64(&ranks, piv_l, piv_p, piv_r);
            with_each_simd_level(|| {
                let s = crate::simd::quad_stratified64(&ranks, piv_l, piv_p, piv_r);
                assert_eq!(s, exp_s, "quad_stratified64 n={n}");
                Ok(())
            })?;
        }

        // Test every `emit_mask` in `0..16` across SIMD levels.
        for emit_mask in 0u8..16 {
            let mut ref_p0 = vec![0u8; nbytes];
            let mut ref_p1 = vec![0u8; nbytes];
            let mut ref_bufs: [Vec<u8>; 4] = core::array::from_fn(|q| {
                if ((emit_mask >> q) & 1) != 0 {
                    vec![0u8; n + crate::simd::PARTITION_SLACK]
                } else {
                    Vec::new()
                }
            });
            let ref_ptrs = core::array::from_fn(|q| {
                if ((emit_mask >> q) & 1) != 0 {
                    ref_bufs[q].as_mut_ptr()
                } else {
                    core::ptr::null_mut()
                }
            });
            let ref_ns = unsafe {
                test_only::part_quad_raw(
                    &ranks,
                    piv_l,
                    piv_p,
                    piv_r,
                    &mut ref_p0,
                    &mut ref_p1,
                    emit_mask,
                    ref_ptrs,
                )
            };

            with_each_simd_level(|| {
                let mut p0 = vec![0xAAu8; nbytes];
                let mut p1 = vec![0x55u8; nbytes];
                let mut bufs: [Vec<u8>; 4] = core::array::from_fn(|q| {
                    if ((emit_mask >> q) & 1) != 0 {
                        vec![0u8; n + crate::simd::PARTITION_SLACK]
                    } else {
                        Vec::new()
                    }
                });
                let ptrs = core::array::from_fn(|q| {
                    if ((emit_mask >> q) & 1) != 0 {
                        bufs[q].as_mut_ptr()
                    } else {
                        core::ptr::null_mut()
                    }
                });
                let ns = unsafe {
                    test_only::part_quad_raw(
                        &ranks, piv_l, piv_p, piv_r, &mut p0, &mut p1, emit_mask, ptrs,
                    )
                };
                if n > 0 && (n & 7) != 0 {
                    let mask = (1u8 << (n & 7)) - 1;
                    assert_eq!(p0[nbytes - 1] & !mask, 0);
                    assert_eq!(p1[nbytes - 1] & !mask, 0);
                }
                let qc = crate::simd::quad_counts(&p0, &p1, n);
                assert_eq!(qc, ns, "quad_counts mismatch n={n} emit_mask={emit_mask}");
                assert_eq!(ns, ref_ns, "part_quad ns n={n} mask={emit_mask}");
                assert_eq!(p0, ref_p0, "part_quad p0 n={n} mask={emit_mask}");
                assert_eq!(p1, ref_p1, "part_quad p1 n={n} mask={emit_mask}");
                for q in 0..4 {
                    if ((emit_mask >> q) & 1) != 0 {
                        assert_eq!(
                            &bufs[q][..ns[q]],
                            &ref_bufs[q][..ns[q]],
                            "part_quad stream {q} n={n} mask={emit_mask}"
                        );
                    }
                }
                Ok(())
            })?;
        }

        // Test `merge_quad_raw` across all 16 `vec_mask` values, including all-zero leaf symbols
        // (`leaf_c2s == [0; 4]`) and arbitrary leaf symbols, plus truncated `caps` fallback!
        let mut p0 = vec![0u8; nbytes];
        let mut p1 = vec![0u8; nbytes];
        let mut streams_data: [Vec<u8>; 4] =
            core::array::from_fn(|_| vec![0u8; n + crate::simd::PARTITION_SLACK]);
        let ptrs = core::array::from_fn(|q| streams_data[q].as_mut_ptr());
        let ns = unsafe {
            test_only::part_quad_raw(&ranks, piv_l, piv_p, piv_r, &mut p0, &mut p1, 0x0F, ptrs)
        };
        for q in 0..4 {
            streams_data[q].truncate(ns[q]);
            streams_data[q].resize(ns[q] + MERGE_OVERREAD, 0);
        }

        for vec_mask in 0u8..16 {
            for zero_leaves in [false, true] {
                let leaf_syms = if zero_leaves {
                    [0u8; 4]
                } else {
                    [11u8, 22, 33, 44]
                };
                let mut leaf_c2s = [0u8; 4];
                let mut streams = [core::ptr::null::<u8>(); 4];
                let mut caps = [0usize; 4];
                for q in 0..4 {
                    if ((vec_mask >> q) & 1) != 0 {
                        streams[q] = streams_data[q].as_ptr();
                        caps[q] = streams_data[q].len();
                    } else {
                        leaf_c2s[q] = leaf_syms[q];
                    }
                }

                let mut exp_out = vec![0xEEu8; n];
                let exp_ns = unsafe {
                    test_only::merge_quad_raw(
                        &p0,
                        &p1,
                        n,
                        vec_mask,
                        leaf_c2s,
                        streams,
                        caps,
                        exp_out.as_mut_ptr(),
                    )
                };
                assert_eq!(exp_ns, ns);

                with_each_simd_level(|| {
                    let mut out = vec![0xEEu8; n];
                    let act_ns = unsafe {
                        test_only::merge_quad_raw(
                            &p0,
                            &p1,
                            n,
                            vec_mask,
                            leaf_c2s,
                            streams,
                            caps,
                            out.as_mut_ptr(),
                        )
                    };
                    assert_eq!(act_ns, ns, "merge_quad counts n={n} vec_mask={vec_mask}");
                    if vec_mask == 0x0F {
                        assert_eq!(out, ranks, "4-vec roundtrip n={n}");
                    }
                    assert_eq!(out, exp_out, "merge_quad out n={n} vec_mask={vec_mask}");
                    Ok(())
                })?;

                // Also test small `caps` (forcing SIMD loop to exit early into scalar tail).
                if vec_mask != 0 && n >= 64 {
                    let mut short_caps = caps;
                    for q in 0..4 {
                        if ((vec_mask >> q) & 1) != 0 {
                            short_caps[q] = ns[q].saturating_sub(5).max(1);
                        }
                    }
                    let mut exp_short = vec![0xEEu8; n];
                    let _ = unsafe {
                        test_only::merge_quad_raw(
                            &p0,
                            &p1,
                            n,
                            vec_mask,
                            leaf_c2s,
                            streams,
                            short_caps,
                            exp_short.as_mut_ptr(),
                        )
                    };
                    with_each_simd_level(|| {
                        let mut out = vec![0xEEu8; n];
                        let act_ns = unsafe {
                            test_only::merge_quad_raw(
                                &p0,
                                &p1,
                                n,
                                vec_mask,
                                leaf_c2s,
                                streams,
                                short_caps,
                                out.as_mut_ptr(),
                            )
                        };
                        assert_eq!(act_ns, ns);
                        assert_eq!(out, exp_short, "short_caps n={n} vec_mask={vec_mask}");
                        Ok(())
                    })?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn test_simd_pack_eq_quad_counts_cstcst_pop01238_reverse_u16() -> Result<()> {
    use crate::simd::count_pop01238_bytes;
    use crate::simd::count_pop01238_bytes_scalar;
    use crate::simd::merge_cst_cstcst;
    use crate::simd::pack_eq_bytes;
    use crate::simd::quad_counts;
    use crate::simd::quad_counts_scalar;
    use crate::simd::reverse_copy_u16_le;

    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0x51D0_BEEF);

        // 1. `pack_eq_bytes`
        for len in [
            0usize, 1, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 135,
        ] {
            let src: Vec<u8> = (0..len)
                .map(|i| if (i * 17 + 3) % 5 == 0 { 0x42 } else { 0x19 })
                .collect();
            let nbytes = len.div_ceil(8);
            let mut bm = vec![0xFFu8; nbytes];
            let rc = pack_eq_bytes(&src, 0x42, &mut bm);
            let mut exp_bm = vec![0u8; nbytes];
            let mut exp_rc = 0usize;
            for (i, &b) in src.iter().enumerate() {
                if b == 0x42 {
                    exp_bm[i >> 3] |= 1u8 << (i & 7);
                    exp_rc += 1;
                }
            }
            assert_eq!(rc, exp_rc, "pack_eq_bytes rc len={len}");
            assert_eq!(bm, exp_bm, "pack_eq_bytes bm len={len}");
        }

        // 2. `quad_counts`
        for k in [
            0usize, 1, 7, 8, 9, 63, 64, 65, 127, 128, 255, 256, 511, 512, 519, 1_024, 1_031,
        ] {
            let nbytes = k.div_ceil(8);
            let p0: Vec<u8> = (0..nbytes).map(|_| rng.random::<u8>()).collect();
            let p1: Vec<u8> = (0..nbytes).map(|_| rng.random::<u8>()).collect();
            assert_eq!(
                quad_counts(&p0, &p1, k),
                quad_counts_scalar(&p0, &p1, k),
                "quad_counts k={k}"
            );
        }

        // 3. `merge_cst_cstcst` (`INVERT = false` and `true`, full and truncated `bm_c`)
        for k in [
            0usize, 1, 7, 8, 15, 16, 17, 31, 32, 63, 64, 65, 127, 128, 193, 260,
        ] {
            let nbytes = k.div_ceil(8);
            let bm_p: Vec<u8> = (0..nbytes).map(|_| rng.random::<u8>()).collect();
            let bm_c: Vec<u8> = (0..nbytes).map(|_| rng.random::<u8>()).collect();
            let short_c = &bm_c[..(nbytes / 2)];
            for c_slice in [bm_c.as_slice(), short_c] {
                for invert in [false, true] {
                    let mut exp = vec![0u8; k];
                    let mut c_bit = 0usize;
                    for (idx, dst) in exp.iter_mut().enumerate() {
                        let bit = ((bm_p[idx >> 3] >> (idx & 7)) & 1) != 0;
                        *dst = if bit ^ invert {
                            let b_idx = c_bit >> 3;
                            let cb = if b_idx < c_slice.len() {
                                (c_slice[b_idx] >> (c_bit & 7)) & 1
                            } else {
                                0
                            };
                            c_bit += 1;
                            if cb != 0 { 0xC2 } else { 0xB1 }
                        } else {
                            0xA0
                        };
                    }
                    let mut act = vec![0xEEu8; k];
                    let got = if invert {
                        merge_cst_cstcst::<true>(&bm_p, c_slice, k, 0xA0, 0xB1, 0xC2, &mut act)
                    } else {
                        merge_cst_cstcst::<false>(&bm_p, c_slice, k, 0xA0, 0xB1, 0xC2, &mut act)
                    };
                    assert_eq!(got, c_bit, "merge_cst_cstcst c_bit k={k} invert={invert}");
                    assert_eq!(act, exp, "merge_cst_cstcst out k={k} invert={invert}");
                }
            }
        }

        // 4. `count_pop01238_bytes`
        for len in [0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 139] {
            let data: Vec<u8> = (0..len).map(|_| rng.random::<u8>()).collect();
            for flip in [0x00u8, 0xFF, 0x5A] {
                assert_eq!(
                    count_pop01238_bytes(&data, flip),
                    count_pop01238_bytes_scalar(&data, flip),
                    "count_pop01238_bytes len={len} flip={flip:#x}"
                );
            }
        }

        // 5. `reverse_copy_u16_le`
        for len in [0usize, 1, 7, 15, 16, 17, 31, 32, 33, 64, 67] {
            let words: Vec<u16> = (0..len)
                .map(|i| (i as u16).wrapping_mul(257).wrapping_add(0x1234))
                .collect();
            let mut act = vec![0xEEu8; len * 2];
            // SAFETY: `act` holds `len * 2` bytes.
            unsafe { reverse_copy_u16_le(&words, act.as_mut_ptr()) };
            let exp: Vec<u8> = words.iter().rev().flat_map(|w| w.to_le_bytes()).collect();
            assert_eq!(act, exp, "reverse_copy_u16_le len={len}");
        }

        Ok(())
    })
}
