// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

use super::sizes;
use super::with_each_simd_level;
use crate::Result;
use crate::simd::COMPRESS_SLACK;
use crate::simd::MERGE_OVERREAD;
use crate::simd::PARTITION_SLACK;
use crate::simd::Unmasked;
use crate::simd::accumulate_histogram_simd;
use crate::simd::compress_masked_bytes;
use crate::simd::decode_byte_rans;
use crate::simd::encode_byte_rans_simd;
use crate::simd::expand_masked_bytes;
use crate::simd::map_bytes_lut;
use crate::simd::merge_cst_cst;
use crate::simd::merge_cst_vec;
use crate::simd::merge_cst_vec_in_place;
use crate::simd::merge_vec_cst;
use crate::simd::merge_vec_cst_in_place;
use crate::simd::merge_vec_vec;
use crate::simd::merge_vec_vec_in_place_left;
use crate::simd::merge_vec_vec_in_place_right;
use crate::simd::pack_bytes01_words;
use crate::simd::pack_flat_codes;
use crate::simd::partition_ranks_for_children;
use crate::simd::popcount_bits;
use crate::simd::rank_before;
use crate::simd::test_only::map_bytes_lut_scalar;
use crate::simd::test_only::merge_cst_cst_scalar;
use crate::simd::test_only::merge_cst_vec_scalar;
use crate::simd::test_only::merge_vec_cst_scalar;
use crate::simd::test_only::merge_vec_vec_scalar;
use crate::simd::test_only::pack_64_bytes01_scalar;
use crate::simd::test_only::pack_flat_codes_scalar;
use crate::simd::test_only::partition_ranks_by_pivot;
use crate::simd::test_only::partition_ranks_scalar;
use crate::simd::test_only::popcount_bits_scalar;
use crate::simd::test_only::unpack_flat_codes_scalar;
use crate::simd::test_only::unpack_flat_wide_scalar;
use crate::simd::unpack_flat_codes;
use alloc::boxed::Box;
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
fn rank_before_matches_every_prefix() -> Result<()> {
    with_each_simd_level(|| {
        let lvl = crate::simd::level();
        let bm = core::array::from_fn::<_, 81, _>(|i| (i * 37 + 19) as u8);
        for len in [1, 15, 16, 17, 63, 64, 65, 80, 81] {
            let bytes = &bm[..len];
            let mut ones = 0;
            for pos in 0..len * 8 {
                assert_eq!(rank_before(lvl, bytes, pos), ones, "len={len}, pos={pos}");
                ones += usize::from((bytes[pos / 8] >> (pos % 8)) & 1);
            }
        }
        Ok(())
    })
}

#[test]
fn test_simd_decode_merges_and_popcount_match_scalar() -> Result<()> {
    with_each_simd_level(|| {
        simd_decode_merges_and_popcount_match_scalar();
        Ok(())
    })
}

#[expect(clippy::similar_names)]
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
    // 512-bit popcount iteration, 256-byte pipelined merge, 64-byte epilogue, 16-byte loop, 8-byte
    // residue, and bit tail), plus pipeline boundaries up to 2,049 across all 7 patterns.
    let key_lengths = [
        0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 512, 513,
        767, 768, 769, 1_023, 1_024, 1_025, 2_047, 2_048, 2_049,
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
        let full: Vec<usize> = if sweep_all_550 {
            (0..=550)
                .chain([767usize, 768, 769, 1_023, 1_024, 1_025, 2_047, 2_048, 2_049])
                .collect()
        } else {
            key_lengths.to_vec()
        };
        let lengths = sizes(full, &[59, 64]);
        // The generous padding makes both vector inputs at least k + 16 bytes long,
        // exercising the unchecked pipeline for disjoint and both in-place directions.
        // Seven and eight bytes straddle the NEON partial-byte load threshold.
        for slack in sizes(
            [0, 7, 8, MERGE_OVERREAD, 2_049 + MERGE_OVERREAD],
            &[0, 13, 14, 15, 16, MERGE_OVERREAD],
        ) {
            for &k in &lengths {
                let bm = make_bm(k, pat, 0xD00D_0000 + (pat_i as u64) * 997 + k as u64);
                let pop_ref = naive_popcount(&bm, k);
                assert_eq!(popcount_bits(crate::simd::level(), &bm, k), pop_ref);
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
                    merge_vec_vec(crate::simd::level(), &bm, k, &left, &right, &mut actual_vv),
                    k_right
                );
                assert_eq!(actual_vv, ref_vv);

                let mut ip_left = vec![0xA7u8; k + slack];
                ip_left[k_right..k].copy_from_slice(&left[..k_left]);
                let rc_ip_left = merge_vec_vec_in_place_left(
                    crate::simd::level(),
                    &bm,
                    k,
                    k_right,
                    &right,
                    &mut ip_left,
                );
                assert_eq!(rc_ip_left, k_right);
                assert_eq!(&ip_left[..k], &ref_vv[..]);
                assert!(ip_left[k..].iter().all(|&v| v == 0xA7));

                let mut ip_right = vec![0xA7u8; k + slack];
                ip_right[k_left..k].copy_from_slice(&right[..k_right]);
                let rc_ip_right = merge_vec_vec_in_place_right(
                    crate::simd::level(),
                    &bm,
                    k,
                    &left,
                    k_left,
                    &mut ip_right,
                );
                assert_eq!(rc_ip_right, k_right);
                assert_eq!(&ip_right[..k], &ref_vv[..]);
                assert!(ip_right[k..].iter().all(|&v| v == 0xA7));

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
                assert_eq!(
                    merge_cst_vec(crate::simd::level(), &bm, k, 42, &right, &mut actual_cv),
                    k_right
                );
                assert_eq!(actual_cv, ref_cv);

                let mut ip_cv = vec![0xA7u8; k + slack];
                ip_cv[k_left..k].copy_from_slice(&right[..k_right]);
                let vc_ip_cv =
                    merge_cst_vec_in_place(crate::simd::level(), &bm, k, 42, k_left, &mut ip_cv);
                assert_eq!(vc_ip_cv, k_right);
                assert_eq!(&ip_cv[..k], &ref_cv[..]);
                assert!(ip_cv[k..].iter().all(|&v| v == 0xA7));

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
                assert_eq!(
                    merge_vec_cst(crate::simd::level(), &bm, k, &left, 99, &mut actual_vc),
                    k_left
                );
                assert_eq!(actual_vc, ref_vc);

                let mut ip_vc = vec![0xA7u8; k + slack];
                ip_vc[k_right..k].copy_from_slice(&left[..k_left]);
                let vc_ip_vc =
                    merge_vec_cst_in_place(crate::simd::level(), &bm, k, k_right, 99, &mut ip_vc);
                assert_eq!(vc_ip_vc, k_left);
                assert_eq!(&ip_vc[..k], &ref_vc[..]);
                assert!(ip_vc[k..].iter().all(|&v| v == 0xA7));

                // 4. cst_cst (depth-1 flat decode)
                let (ref_cc, _) = naive_merge(&bm, k, &vec![17u8; k_left], &vec![131u8; k_right]);
                let mut expected_cc = vec![0u8; k];
                let mut actual_cc = vec![0u8; k];
                merge_cst_cst_scalar(&bm, k, 17, 131, &mut expected_cc);
                merge_cst_cst(crate::simd::level(), &bm, k, 17, 131, &mut actual_cc);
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

        // Depth 1 (`2` leaf symbols) packs via `partition_ranks_for_children(..., false, false)`
        // and unpacks via `merge_cst_cst`; sweep every length `0..=550`.
        for n in sizes(0..=550usize, &[5, 75]) {
            let base = 11u8;
            let s0 = 37u8;
            let s1 = 211u8;
            let ranks: Vec<u8> = (0..n).map(|_| base + rng.random_range(0..=1u8)).collect();
            let mut bm_simd = vec![0xEEu8; n.div_ceil(8)];
            let mut bm_scal = vec![0xEEu8; n.div_ceil(8)];
            let mut l_scal = vec![0u8; n];
            let mut r_scal = vec![0u8; n];
            let k_scal =
                partition_ranks_scalar(&ranks, base + 1, &mut bm_scal, &mut l_scal, &mut r_scal);
            let k_simd = partition_ranks_for_children(
                crate::simd::level(),
                &ranks,
                base + 1,
                &mut bm_simd,
                &mut [],
                &mut [],
                false,
                false,
            );
            assert_eq!(k_simd, k_scal, "depth=1, n={n}");
            assert_eq!(bm_simd, bm_scal, "depth=1, n={n}");

            let mut out_scal = vec![0u8; n];
            let mut out_simd = vec![0u8; n];
            merge_cst_cst_scalar(&bm_simd, n, s0, s1, &mut out_scal);
            merge_cst_cst(crate::simd::level(), &bm_simd, n, s0, s1, &mut out_simd);
            assert_eq!(out_simd, out_scal, "depth=1, n={n}");
            for (idx, &r) in ranks.iter().enumerate() {
                assert_eq!(out_simd[idx], if r == base { s0 } else { s1 });
            }
        }

        // Depths `2..=8`: sweep every length `0..=550` comparing `pack_flat_codes` against
        // `pack_flat_codes_scalar` and `unpack_flat_codes` against `unpack_flat_wide_scalar`
        // (and `unpack_flat_codes_scalar` for `d <= 6`).
        let mut identity = [0u8; 256];
        for (i, slot) in identity.iter_mut().enumerate() {
            *slot = i as u8;
        }
        for depth in 2u8..=8 {
            let cardinality = 1usize << depth;
            let mut c2s = [0u8; 256];
            for (i, slot) in c2s.iter_mut().take(cardinality).enumerate() {
                *slot = ((i * 7 + 11) % 256) as u8;
            }
            let bases: &[u8] = if depth == 8 { &[0, 13] } else { &[0, 5, 19] };
            for base in sizes(bases.iter().copied(), &bases[1..2]) {
                if depth < 8 && usize::from(base) + cardinality > 256 {
                    continue;
                }
                for n in sizes(0..=550usize, &[5, 33, 36, 40, 60, 72]) {
                    let ranks: Vec<u8> = (0..n)
                        .map(|_| base.wrapping_add(rng.random_range(0..cardinality) as u8))
                        .collect();
                    let mut packed_scal = vec![0xAAu8; 3];
                    let mut packed_simd = vec![0xAAu8; 3];
                    pack_flat_codes_scalar(depth, &ranks, base, &mut packed_scal);
                    pack_flat_codes(crate::simd::level(), depth, &ranks, base, &mut packed_simd);
                    assert_eq!(
                        packed_simd, packed_scal,
                        "pack depth={depth}, base={base}, n={n}"
                    );

                    let packed = &packed_simd[3..];
                    for table in [&c2s, &identity] {
                        let mut expected = vec![0u8; n];
                        let mut actual = vec![0u8; n];
                        unpack_flat_wide_scalar(depth, n, packed, table, &mut expected);
                        unpack_flat_codes(
                            crate::simd::level(),
                            depth,
                            n,
                            packed,
                            table,
                            &mut actual,
                        );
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
                            assert_eq!(actual[idx], table[usize::from(r.wrapping_sub(base))]);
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
    for mask in sizes(0u32..=0xFFFF, &[0, 0x00FF, 0xA5C3, 0xFFFF]) {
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
        assert_eq!(
            merge_vec_vec(crate::simd::level(), &bm, 16, &left, &right, &mut actual),
            ones
        );
        assert_eq!(actual, expected, "vec_vec mask={mask:#06x}");

        ip_buf[ones..16].copy_from_slice(&left[..zeros]);
        assert_eq!(
            merge_vec_vec_in_place_left(
                crate::simd::level(),
                &bm,
                16,
                ones,
                &right[..ones],
                &mut ip_buf
            ),
            ones
        );
        assert_eq!(ip_buf, expected, "ip_left mask={mask:#06x}");

        ip_buf[zeros..16].copy_from_slice(&right[..ones]);
        assert_eq!(
            merge_vec_vec_in_place_right(
                crate::simd::level(),
                &bm,
                16,
                &left[..zeros],
                zeros,
                &mut ip_buf
            ),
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
        assert_eq!(
            merge_cst_vec(crate::simd::level(), &bm, 16, 42, &right, &mut actual),
            ones
        );
        assert_eq!(actual, expected, "cst_vec mask={mask:#06x}");
        ip_buf[zeros..16].copy_from_slice(&right[..ones]);
        assert_eq!(
            merge_cst_vec_in_place(crate::simd::level(), &bm, 16, 42, zeros, &mut ip_buf),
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
        assert_eq!(merge_vec_cst_scalar(&bm, 16, &left, 99, &mut actual), zeros);
        assert_eq!(actual, expected, "vec_cst_scalar mask={mask:#06x}");
        assert_eq!(
            merge_vec_cst(crate::simd::level(), &bm, 16, &left, 99, &mut actual),
            zeros
        );
        assert_eq!(actual, expected, "vec_cst mask={mask:#06x}");
        ip_buf[ones..16].copy_from_slice(&left[..zeros]);
        assert_eq!(
            merge_vec_cst_in_place(crate::simd::level(), &bm, 16, ones, 99, &mut ip_buf),
            zeros
        );
        assert_eq!(ip_buf, expected, "ip_vec_cst mask={mask:#06x}");

        for bit in 0..16 {
            expected[bit] = if ((mask >> bit) & 1) != 0 { 99 } else { 42 };
        }
        merge_cst_cst(crate::simd::level(), &bm, 16, 42, 99, &mut actual);
        assert_eq!(actual, expected, "cst_cst mask={mask:#06x}");
    }
}

#[test]
fn test_simd_merge_corrupted_counts_bounds_safe() -> Result<()> {
    with_each_simd_level(|| {
        simd_merge_corrupted_counts_bounds_safe();
        Ok(())
    })
}

#[expect(clippy::similar_names)]
fn simd_merge_corrupted_counts_bounds_safe() {
    let mut rng = StdRng::seed_from_u64(0xC0DE_007E_D5AF_E123);
    let lengths = sizes(
        [
            0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65, 128, 129, 193, 255, 256, 257, 511,
            1025,
        ],
        &[129],
    );

    for &k in &lengths {
        let nbytes = k.div_ceil(8);
        // Resume consuming vector symbols after two all-constant bitmap words.
        let sparse: Vec<u8> = (0..nbytes).map(|i| u8::from(i % 24 == 0)).collect();
        let bitmaps = [
            vec![0x00u8; nbytes],
            vec![0xFFu8; nbytes],
            vec![0xAAu8; nbytes],
            vec![0x55u8; nbytes],
            sparse.iter().map(|b| !b).collect(),
            sparse,
            (0..nbytes).map(|_| rng.random::<u8>()).collect(),
        ];

        for bm in &bitmaps {
            let true_ones = naive_popcount(bm, k);
            let true_zeros = k - true_ones;

            // 1. Disjoint merges with truncated `left` and `right` slices (including empty and
            //    around the 16-byte NEON vector threshold).
            for &l_len in &[0usize, 1, 16, true_zeros / 2, true_zeros] {
                for &r_len in &[0usize, 1, 16, true_ones / 2, true_ones] {
                    let left: Vec<u8> = (0..l_len).map(|i| (10 + i) as u8).collect();
                    let right: Vec<u8> = (0..r_len).map(|i| (150 + i) as u8).collect();
                    let (ref_vv, _) = naive_merge(bm, k, &left, &right);

                    let mut out = vec![0xEEu8; k];
                    assert_eq!(
                        merge_vec_vec(crate::simd::level(), bm, k, &left, &right, &mut out),
                        true_ones
                    );
                    assert_eq!(out, ref_vv);

                    out.fill(0xEE);
                    assert_eq!(
                        merge_vec_vec_scalar(bm, k, &left, &right, &mut out),
                        true_ones
                    );
                    assert_eq!(out, ref_vv);

                    let (ref_cv, _) = naive_merge(bm, k, &vec![42u8; k], &right);
                    out.fill(0xEE);
                    assert_eq!(
                        merge_cst_vec(crate::simd::level(), bm, k, 42, &right, &mut out),
                        true_ones
                    );
                    assert_eq!(out, ref_cv);
                    out.fill(0xEE);
                    assert_eq!(merge_cst_vec_scalar(bm, k, 42, &right, &mut out), true_ones);
                    assert_eq!(out, ref_cv);

                    let (ref_vc, _) = naive_merge(bm, k, &left, &vec![99u8; k]);
                    out.fill(0xEE);
                    assert_eq!(
                        merge_vec_cst(crate::simd::level(), bm, k, &left, 99, &mut out),
                        true_zeros
                    );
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
                k.saturating_sub(16),
                k,
                k + 1,
                k + 100,
                usize::MAX,
            ];
            for slack in [0usize, MERGE_OVERREAD] {
                for bad_count in sizes(bad_counts, &[0, true_ones + 1, usize::MAX]) {
                    for side_len in sizes([0usize, 1, 16, k / 2, k], &[0, 16]) {
                        let side: Vec<u8> = (0..side_len).map(|i| (33 + i) as u8).collect();
                        let mut buf = vec![0x77u8; k + slack];

                        assert_eq!(
                            merge_vec_vec_in_place_left(
                                crate::simd::level(),
                                bm,
                                k,
                                bad_count,
                                &side,
                                &mut buf
                            ),
                            true_ones
                        );
                        buf.fill(0x77);
                        assert_eq!(
                            merge_vec_vec_in_place_right(
                                crate::simd::level(),
                                bm,
                                k,
                                &side,
                                bad_count,
                                &mut buf
                            ),
                            true_ones
                        );
                        buf.fill(0x77);
                        assert_eq!(
                            merge_cst_vec_in_place(
                                crate::simd::level(),
                                bm,
                                k,
                                42,
                                bad_count,
                                &mut buf
                            ),
                            true_ones
                        );
                        buf.fill(0x77);
                        assert_eq!(
                            merge_vec_cst_in_place(
                                crate::simd::level(),
                                bm,
                                k,
                                bad_count,
                                99,
                                &mut buf
                            ),
                            true_zeros
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_simd_pack_64_bytes01_matches_scalar() -> Result<()> {
    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0x6401_51D0);
        for case in sizes(0..256u32, &[0, 1, 40, 100]) {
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
            let mut word = [[MaybeUninit::uninit(); 8]];
            pack_bytes01_words(crate::simd::level(), &[chunk], 0, &mut word);
            // SAFETY: `pack_bytes01_words` initializes one word per chunk.
            let word = word[0].map(|b| unsafe { b.assume_init() });
            assert_eq!(u64::from_le_bytes(word), ref_mask);
        }
        Ok(())
    })
}

#[test]
fn test_simd_partition_ranks_matches_scalar() -> Result<()> {
    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0x9A71_7100);
        for pivot in [0u8, 1, 16, 127, 128, 255] {
            for n in sizes(0..=550usize, &[0, 1, 15, 33, 64, 100, 150]) {
                let ranks: Vec<u8> = (0..n).map(|_| rng.random::<u8>()).collect();
                let bm_bytes = n.div_ceil(8);

                let mut bm_exp = vec![0u8; bm_bytes];
                let mut l_exp = vec![0u8; n + PARTITION_SLACK];
                let mut r_exp = vec![0u8; n + PARTITION_SLACK];
                let k_exp =
                    partition_ranks_scalar(&ranks, pivot, &mut bm_exp, &mut l_exp, &mut r_exp);
                let l_count = n - k_exp;

                // Test both `PARTITION_SLACK` (64-wide NEON `p16rev` / AVX-512) and tight 8-byte
                // slack (16-wide NEON `vtbl1` / AVX2).
                for slack in [PARTITION_SLACK, 8] {
                    let mut bm_act = vec![0xFFu8; bm_bytes];
                    let mut l_act = vec![0u8; n + slack];
                    let mut r_act = vec![0u8; n + slack];
                    let k_act = partition_ranks_by_pivot(
                        &ranks,
                        pivot,
                        &mut bm_act,
                        &mut l_act,
                        &mut r_act,
                    );
                    assert_eq!(k_act, k_exp, "pivot={pivot}, n={n}, slack={slack}");
                    assert_eq!(bm_act, bm_exp, "pivot={pivot}, n={n}, slack={slack}");
                    assert_eq!(&l_act[..l_count], &l_exp[..l_count]);
                    assert_eq!(&r_act[..k_exp], &r_exp[..k_exp]);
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
                        crate::simd::level(),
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
                        assert_eq!(&l_sides[..l_count], &l_exp[..l_count]);
                    }
                    if keep_right {
                        assert_eq!(&r_sides[..k_exp], &r_exp[..k_exp]);
                    }
                }
            }
        }
        Ok(())
    })
}

#[test]
fn test_simd_map_bytes_lut_matches_scalar() -> Result<()> {
    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0x1070_2560);
        let mut lut = [0u8; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = ((i * 5 + 3) % 250) as u8;
        }

        for n in sizes(0..=550usize, &[0, 1, 15, 33, 64, 100, 150]) {
            let mut input: Vec<u8> = (0..n).map(|_| rng.random_range(0..=254u8)).collect();
            let mut exp = vec![0u8; n];
            let mut act = vec![0u8; n];

            lut[255] = 200;
            assert!(!map_bytes_lut_scalar(&input, &lut, &mut exp));
            assert!(!map_bytes_lut(crate::simd::level(), &input, &lut, &mut act));
            assert_eq!(act, exp, "no-miss n={n}");

            lut[255] = 0xFF;
            assert!(!map_bytes_lut_scalar(&input, &lut, &mut exp));
            assert!(!map_bytes_lut(crate::simd::level(), &input, &lut, &mut act));
            assert_eq!(act, exp, "unhit-miss n={n}");

            for &pos in &[
                0usize,
                1,
                15,
                16,
                17,
                31,
                32,
                33,
                63,
                64,
                n / 2,
                n.saturating_sub(1),
            ] {
                if pos < n {
                    let saved = input[pos];
                    input[pos] = 255;
                    assert!(map_bytes_lut_scalar(&input, &lut, &mut exp));
                    assert!(
                        map_bytes_lut(crate::simd::level(), &input, &lut, &mut act),
                        "miss n={n}, pos={pos}"
                    );
                    assert_eq!(act, exp, "miss out n={n}, pos={pos}");
                    input[pos] = saved;
                }
            }
        }
        Ok(())
    })
}

#[test]
fn test_simd_accumulate_histogram() -> Result<()> {
    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0x4157_064A);

        // Short random inputs fit no SIMD kernel and leave `counts` untouched.
        for short_len in [0usize, 1, 256, 4095] {
            let short: Vec<u8> = (0..short_len).map(|_| rng.random::<u8>()).collect();
            let mut counts = [7u64; 256];
            assert!(!accumulate_histogram_simd(
                crate::simd::level(),
                &short,
                &mut counts
            ));
            assert_eq!(counts, [7u64; 256]);
        }

        // The AVX-512 histogram kernel takes inputs of at least 16 KiB.
        // Mix 64-byte uniform runs, skewed bytes, and full-alphabet random bytes, plus
        // non-64-aligned tails.
        for len in sizes([4096usize, 4097, 4159, 8253, 20_000], &[8253]) {
            let mut data = vec![0u8; len];
            let mut pos = 0usize;
            while pos + 64 <= len {
                match (pos / 64) % 4 {
                    0 => data[pos..pos + 64].fill(0x5A),
                    1 => data[pos..pos + 64].fill(((pos / 64) & 0xFF) as u8),
                    2 => {
                        for b in &mut data[pos..pos + 64] {
                            *b = rng.random_range(0..4u8);
                        }
                    }
                    _ => {
                        for b in &mut data[pos..pos + 64] {
                            *b = rng.random::<u8>();
                        }
                    }
                }
                pos += 64;
            }
            for b in &mut data[pos..] {
                *b = rng.random::<u8>();
            }

            let mut expected = [7u64; 256];
            for &b in &data {
                expected[usize::from(b)] += 1;
            }

            let mut actual = [7u64; 256];
            let used_simd = accumulate_histogram_simd(crate::simd::level(), &data, &mut actual);
            if used_simd {
                assert_eq!(actual, expected, "histogram mismatch for len={len}");
            } else {
                assert_eq!(actual, [7u64; 256]);
            }
            let mut full_actual = [7u64; 256];
            crate::accumulate_histogram(&data, &mut full_actual);
            assert_eq!(
                full_actual, expected,
                "accumulate_histogram mismatch for len={len}"
            );
            // Sampling must still count every byte that occurs.
            crate::tree::sample_histogram_stratified(crate::simd::level(), &data, &mut actual);
            for (&sampled, &exact) in actual.iter().zip(&expected) {
                assert_eq!(sampled != 0, exact != 7, "sampled histogram for len={len}");
            }
        }

        // Large input (>= 16 KiB) with near-u64::MAX initial counts must saturate, never wrap/panic.
        let mut big_counts = [u64::MAX - 5; 256];
        let mut big_input = vec![42u8; 20 * 1024 + 13];
        big_input[20 * 1024 + 10] = 99;
        crate::accumulate_histogram(&big_input, &mut big_counts);
        assert_eq!(big_counts[42], u64::MAX);
        assert_eq!(big_counts[99], u64::MAX - 4);
        assert_eq!(big_counts[0], u64::MAX - 5);

        Ok(())
    })
}

#[test]
fn test_simd_byte_rans_encode_decode_roundtrip() -> Result<()> {
    use crate::bitmap_rans::BM_RANS_L;
    use crate::bitmap_rans::static_enc_dec_tables;

    // Round-trip `encode_byte_rans_simd` -> `decode_byte_rans` across bit lengths, tail masks,
    //    `flip` values, and tables, plus verify truncated renormalization stream rejection. The
    //    `zero_runs` inputs hold 80-byte runs that are zero after `flip`, so whole 16-byte lanes
    //    and full 32-byte stripes take the all-zero encode path.
    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0x514D_D2A5);
        for table_idx in [0usize, 3, 7, 15] {
            let (enc_soa, dec_packed) = static_enc_dec_tables(table_idx);
            for len in sizes(
                [1usize, 7, 8, 31, 32, 33, 255, 256, 257, 1_029, 8_195],
                &[1, 257, 2_051],
            ) {
                let nbytes = len.div_ceil(8);
                let tail_mask = if len.is_multiple_of(8) {
                    0xFFu8
                } else {
                    (1u8 << (len & 7)) - 1
                };
                for (flip, zero_runs) in
                    [(0x00u8, false), (0xFF, false), (0x00, true), (0xFF, true)]
                {
                    let mut bm = vec![0u8; nbytes];
                    for (i, slot) in bm.iter_mut().enumerate() {
                        let raw = if zero_runs && (7..87).contains(&(i % 160)) {
                            0x00u8
                        } else if i % 11 == 0 {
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
                    if encode_byte_rans_simd(
                        crate::simd::level(),
                        &bm,
                        flip,
                        tail_mask,
                        enc_soa,
                        &mut states,
                        &mut words_rev,
                    ) {
                        let words: Vec<[u8; 2]> =
                            words_rev.iter().rev().map(|w| w.to_le_bytes()).collect();
                        let mut dec_states = states;
                        let mut out = vec![MaybeUninit::<u8>::uninit(); nbytes];
                        if let Some(res) = decode_byte_rans(
                            crate::simd::level(),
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
                            assert_eq!(
                                decoded, bm,
                                "table={table_idx} len={len} flip={flip:#x} zero_runs={zero_runs}"
                            );

                            if !words.is_empty() {
                                let mut bad_states = states;
                                let mut bad_out = vec![MaybeUninit::<u8>::uninit(); nbytes];
                                let trunc = decode_byte_rans(
                                    crate::simd::level(),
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
        Ok(())
    })
}

#[test]
fn test_simd_reverse_copy_u16_le() -> Result<()> {
    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0x2E71_161E);
        for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 71] {
            let words: Vec<u16> = (0..len).map(|_| rng.random::<u16>()).collect();
            let expected: Vec<u8> = words.iter().rev().flat_map(|w| w.to_le_bytes()).collect();
            let mut actual = vec![0xAAu8; len * 2];
            // SAFETY: `actual` has `len * 2` writable bytes.
            unsafe {
                crate::simd::reverse_copy_u16_le(crate::simd::level(), &words, actual.as_mut_ptr());
            };
            assert_eq!(actual, expected, "len={len}");
        }
        Ok(())
    })
}

#[test]
fn test_simd_count_pop01238_bytes_matches_scalar() -> Result<()> {
    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0xC001_0123);
        for len in sizes(
            [0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 3840, 4096],
            &[1, 33, 100],
        ) {
            let data: Vec<u8> = (0..len).map(|_| rng.random::<u8>()).collect();
            for flip in [0x00u8, 0xFF, 0x5A] {
                let expected = crate::simd::test_only::count_pop01238_bytes_scalar(&data, flip);
                let actual = crate::simd::count_pop01238_bytes(crate::simd::level(), &data, flip);
                assert_eq!(actual, expected, "len={len} flip={flip:#x}");
            }
        }
        Ok(())
    })
}

#[test]
fn test_simd_checked_bounded_lut_all_bytes_eq_and_pack_eq() -> Result<()> {
    use crate::simd::all_bytes_eq;
    use crate::simd::map_bytes_lut_bounded;
    use crate::simd::map_bytes_lut_checked;
    use crate::simd::map_bytes_lut_unchecked;
    use crate::simd::pack_eq_bytes;

    with_each_simd_level(|| {
        // 1. `map_bytes_lut_checked`, `map_bytes_lut_bounded`, and `map_bytes_lut_unchecked`
        //    across `< 16`, `< 32`, `< 64`, `< 128`, `< 192`, and `>= 192` max_sym tiers.
        for max_sym in [0u8, 15, 31, 63, 64, 127, 128, 191, 192, 254] {
            let mut lut = [0xFFu8; 256];
            let mut rank = 0u8;
            for s in 0..=max_sym {
                if s != 17 && s != 93 {
                    lut[usize::from(s)] = rank;
                    rank = rank.wrapping_add(1).min(254);
                }
            }
            for len in sizes(
                [0usize, 1, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 145],
                &[0, 15, 33, 145],
            ) {
                let mut src: Vec<u8> = (0..len)
                    .map(|i| {
                        let mut v = ((i * 37 + 5) % (usize::from(max_sym) + 1)) as u8;
                        if v == 17 || v == 93 {
                            v = 0;
                        }
                        v
                    })
                    .collect();
                let mut exp = vec![0u8; len];
                assert!(!map_bytes_lut_scalar(&src, &lut, &mut exp));

                let mut act_checked = vec![0u8; len];
                assert!(!map_bytes_lut_checked(
                    crate::simd::level(),
                    &src,
                    &lut,
                    max_sym,
                    &mut act_checked
                ));
                assert_eq!(act_checked, exp);

                let mut act_bounded = vec![0u8; len];
                map_bytes_lut_bounded(crate::simd::level(), &src, &lut, max_sym, &mut act_bounded);
                assert_eq!(act_bounded, exp);

                let mut act_unchecked = vec![0u8; len];
                map_bytes_lut_unchecked(crate::simd::level(), &src, &lut, &mut act_unchecked);
                assert_eq!(act_unchecked, exp);

                for bad_pos in sizes(0..len.min(66), &[]) {
                    let saved = src[bad_pos];
                    for &bad_byte in &[17u8, 93u8, max_sym.saturating_add(1).max(17)] {
                        if lut[usize::from(bad_byte)] != 0xFF {
                            continue;
                        }
                        src[bad_pos] = bad_byte;
                        assert!(
                            map_bytes_lut_checked(
                                crate::simd::level(),
                                &src,
                                &lut,
                                max_sym,
                                &mut act_checked
                            ),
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
            assert!(all_bytes_eq(crate::simd::level(), &buf, 0x5A));
            if len > 0 {
                assert!(!all_bytes_eq(crate::simd::level(), &buf, 0x5B));
            }
            for pos in 0..len {
                buf[pos] = 0x5B;
                assert!(
                    !all_bytes_eq(crate::simd::level(), &buf, 0x5A),
                    "missed diff at pos={pos}, len={len}"
                );
                buf[pos] = 0x5A;
            }
        }

        // 3. `pack_eq_bytes` across scalar, 8B, 16B, 32B, 64B, and 128B+ paths.
        let mut rng = StdRng::seed_from_u64(0x2EAF_51ED);
        for len in [
            0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 300,
        ] {
            let src: Vec<u8> = (0..len)
                .map(|_| if rng.random_bool(0.35) { 0x42 } else { 0x19 })
                .collect();
            let nbytes = len.div_ceil(8);
            let mut exp_bm = vec![0u8; nbytes];
            let mut exp_cnt = 0usize;
            for (i, &b) in src.iter().enumerate() {
                if b == 0x42 {
                    exp_bm[i >> 3] |= 1u8 << (i & 7);
                    exp_cnt += 1;
                }
            }
            // Pre-fill with `0xFF` to verify trailing bits past `len` are cleared.
            let mut act_bm = vec![0xFFu8; nbytes];
            let act_cnt = pack_eq_bytes(crate::simd::level(), &src, 0x42, &mut act_bm);
            assert_eq!(act_cnt, exp_cnt, "count mismatch at len={len}");
            assert_eq!(act_bm, exp_bm, "bitmap mismatch at len={len}");
        }

        Ok(())
    })
}

/// Compare fused mapping/partitioning with an independent byte-by-byte oracle, including
/// LUT boundaries, skipped leaf outputs, unaligned source slices and partial bitmap bytes.
#[cfg(target_arch = "x86_64")]
#[test]
fn test_mapped_root_partition_matches_scalar() -> Result<()> {
    with_each_simd_level(|| {
        let mut lut = [0u8; 256];
        for (i, v) in lut.iter_mut().enumerate() {
            *v = (i * 73 + 19) as u8;
        }
        for max_sym in [0u8, 15, 16, 31, 32, 63, 64, 127, 128, 191, 255] {
            if !crate::simd::mapped_partition_available(crate::simd::level()) {
                continue;
            }
            for n in sizes(
                [
                    0usize, 1, 7, 8, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129, 255, 256, 257,
                    1023, 4097,
                ],
                &[0, 15, 64, 100],
            ) {
                for offset in sizes([0usize, 1, 7], &[0]) {
                    let mut src = vec![0u8; n + offset];
                    for (i, v) in src[offset..].iter_mut().enumerate() {
                        *v = ((i * 17 + i / 7) % (usize::from(max_sym) + 1)) as u8;
                    }
                    for pivot in sizes([0u8, 1, 17, 127, 255], &[127]) {
                        let mut want_left = Vec::new();
                        let mut want_right = Vec::new();
                        let mut want_bm = vec![0u8; n.div_ceil(8)];
                        for (i, &v) in src[offset..].iter().enumerate() {
                            let rank = lut[usize::from(v)];
                            if rank >= pivot {
                                want_right.push(rank);
                                want_bm[i / 8] |= 1 << (i % 8);
                            } else {
                                want_left.push(rank);
                            }
                        }
                        for (keep_left, keep_right) in
                            [(true, true), (true, false), (false, true), (false, false)]
                        {
                            let mut left = vec![0xA7u8; n + 80];
                            let mut right = left.clone();
                            let mut bm = vec![0xA7u8; want_bm.len() + 16];
                            let count = crate::simd::partition_mapped_root(
                                crate::simd::level(),
                                &src[offset..],
                                &lut,
                                max_sym,
                                pivot,
                                &mut bm[..want_bm.len()],
                                &mut left[..n + 64],
                                &mut right[..n + 64],
                                keep_left,
                                keep_right,
                            );
                            assert_eq!(count, want_right.len());
                            assert_eq!(&bm[..want_bm.len()], &want_bm);
                            assert!(bm[want_bm.len()..].iter().all(|&b| b == 0xA7));
                            if keep_left {
                                assert_eq!(&left[..want_left.len()], &want_left);
                            } else {
                                assert!(left.iter().all(|&b| b == 0xA7));
                            }
                            if keep_right {
                                assert_eq!(&right[..want_right.len()], &want_right);
                            } else {
                                assert!(right.iter().all(|&b| b == 0xA7));
                            }
                            assert!(
                                left[n + 64..]
                                    .iter()
                                    .chain(&right[n + 64..])
                                    .all(|&b| b == 0xA7)
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    })
}

/// A peeled constant merge must keep its bitmap position and leave both output
/// canaries intact for every byte alignment, including unaligned fallback slices.
#[test]
fn test_leaf_pair_merge_output_alignment() -> Result<()> {
    with_each_simd_level(|| {
        for offset in sizes(0..64, &[0, 8, 16]) {
            for bitmap_offset in sizes(0..4, &[0]) {
                // Cover every short tail alone and following a full vector.
                for n in sizes(
                    (0usize..=32).chain([
                        63, 64, 65, 127, 128, 129, 191, 255, 256, 257, 511, 1023, 1024, 1025, 2047,
                    ]),
                    &[7, 75, 1050],
                ) {
                    let bits: Vec<u8> = (0..bitmap_offset + n.div_ceil(8))
                        .map(|i| (i * 73 + i / 3 + offset * 11) as u8)
                        .collect();
                    let bm = &bits[bitmap_offset..];
                    for (left, right) in [(0u8, 1u8), (255, 0), (93, 171)] {
                        let mut got = vec![0xA7u8; offset + n + 64];
                        let mut want = got.clone();
                        for i in 0..n {
                            want[offset + i] = if (bm[i / 8] >> (i & 7)) & 1 == 0 {
                                left
                            } else {
                                right
                            };
                        }
                        merge_cst_cst(
                            crate::simd::level(),
                            bm,
                            n,
                            left,
                            right,
                            &mut got[offset..offset + n],
                        );
                        assert_eq!(got, want, "offset={offset} n={n}");
                    }
                }
            }
        }
        Ok(())
    })
}

/// Compare disjoint and both in-place merges at each output alignment. The
/// reference partitions symbols directly from bitmap bits, independent of SIMD.
#[test]
fn test_vector_merge_output_alignment() -> Result<()> {
    with_each_simd_level(|| {
        for offset in sizes(0..64, &[3]) {
            for n in sizes([1023usize, 1024, 1025, 2047, 4097], &[600]) {
                for pattern in [0u8, 255, 0x5D, 1, 254] {
                    let bm: Vec<u8> = (0..n.div_ceil(8))
                        .map(|i| match pattern {
                            0x5D => (i * 73 + i / 3) as u8,
                            1 => u8::from(i % 16 == 0),
                            254 => !u8::from(i % 16 == 0),
                            _ => pattern,
                        })
                        .collect();
                    let symbols: Vec<u8> = (0..n).map(|i| (i * 37 + i / 5) as u8).collect();
                    let mut left = Vec::new();
                    let mut right = Vec::new();
                    for (i, &sym) in symbols.iter().enumerate() {
                        if (bm[i / 8] >> (i & 7)) & 1 == 0 {
                            left.push(sym);
                        } else {
                            right.push(sym);
                        }
                    }
                    let mut want = vec![0xA7u8; offset + n + MERGE_OVERREAD];
                    want[offset..offset + n].copy_from_slice(&symbols);
                    let mut got = vec![0xA7u8; want.len()];
                    let count = merge_vec_vec(
                        crate::simd::level(),
                        &bm,
                        n,
                        &left,
                        &right,
                        &mut got[offset..offset + n],
                    );
                    assert_eq!(count, right.len());
                    assert_eq!(got, want);
                    // Initialized physical slack exercises bounded vector loads,
                    // including empty logical children.
                    let mut padded_left = left.clone();
                    padded_left.resize(left.len() + MERGE_OVERREAD, 0xD3);
                    let mut padded_right = right.clone();
                    padded_right.resize(right.len() + MERGE_OVERREAD, 0xB9);
                    got.fill(0xA7);
                    let count = merge_vec_vec(
                        crate::simd::level(),
                        &bm,
                        n,
                        &padded_left,
                        &padded_right,
                        &mut got[offset..offset + n],
                    );
                    assert_eq!(count, right.len());
                    assert_eq!(got, want);
                    got.fill(0xA7);
                    got[offset + right.len()..offset + n].copy_from_slice(&left);
                    let count = merge_vec_vec_in_place_left(
                        crate::simd::level(),
                        &bm,
                        n,
                        right.len(),
                        &padded_right,
                        &mut got[offset..],
                    );
                    assert_eq!(count, right.len());
                    assert_eq!(got, want);
                    got.fill(0xA7);
                    got[offset + left.len()..offset + n].copy_from_slice(&right);
                    let count = merge_vec_vec_in_place_right(
                        crate::simd::level(),
                        &bm,
                        n,
                        &padded_left,
                        left.len(),
                        &mut got[offset..],
                    );
                    assert_eq!(count, right.len());
                    assert_eq!(got, want);
                    got.fill(0xA7);
                    got[offset + right.len()..offset + n].copy_from_slice(&left);
                    let count = merge_vec_vec_in_place_left(
                        crate::simd::level(),
                        &bm,
                        n,
                        right.len(),
                        &right,
                        &mut got[offset..],
                    );
                    assert_eq!(count, right.len());
                    assert_eq!(got, want);
                    for invert in [false, true] {
                        for constant in [0u8, 137] {
                            let mut expected = want.clone();
                            for i in 0..n {
                                if ((bm[i / 8] >> (i & 7)) & 1 == 0) != invert {
                                    expected[offset + i] = constant;
                                }
                            }
                            got.fill(0xA7);
                            let count = if invert {
                                merge_vec_cst(
                                    crate::simd::level(),
                                    &bm,
                                    n,
                                    &padded_left,
                                    constant,
                                    &mut got[offset..offset + n],
                                )
                            } else {
                                merge_cst_vec(
                                    crate::simd::level(),
                                    &bm,
                                    n,
                                    constant,
                                    &padded_right,
                                    &mut got[offset..offset + n],
                                )
                            };
                            assert_eq!(count, if invert { left.len() } else { right.len() });
                            assert_eq!(got, expected);
                            got.fill(0xA7);
                            let vector = if invert { &left } else { &right };
                            let constant_count = n - vector.len();
                            got[offset + constant_count..offset + n].copy_from_slice(vector);
                            let count = if invert {
                                merge_vec_cst_in_place(
                                    crate::simd::level(),
                                    &bm,
                                    n,
                                    constant_count,
                                    constant,
                                    &mut got[offset..],
                                )
                            } else {
                                merge_cst_vec_in_place(
                                    crate::simd::level(),
                                    &bm,
                                    n,
                                    constant,
                                    constant_count,
                                    &mut got[offset..],
                                )
                            };
                            assert_eq!(count, vector.len());
                            assert_eq!(got, expected);
                        }
                    }
                    got.fill(0xA7);
                    got[offset + left.len()..offset + n].copy_from_slice(&right);
                    let count = merge_vec_vec_in_place_right(
                        crate::simd::level(),
                        &bm,
                        n,
                        &left,
                        left.len(),
                        &mut got[offset..],
                    );
                    assert_eq!(count, right.len());
                    assert_eq!(got, want);
                }
            }
        }
        Ok(())
    })
}

/// Construct the packed stream one bit at a time, independently of SIMD packing,
/// and check every output byte offset across the prefix threshold and final tails.
#[test]
fn test_flat_decode_output_alignment() -> Result<()> {
    with_each_simd_level(|| {
        let c2s: [u8; 256] = core::array::from_fn(|i| (i * 73 + 19) as u8);
        let mut rng = StdRng::seed_from_u64(0xF1A7_A116_DECA_FBAD);
        for depth in 2u8..=7 {
            let code_mask = (1usize << depth) - 1;
            for n in sizes([1023usize, 1024, 1025, 2049], &[75]) {
                let mut packed = vec![0u8; (n * usize::from(depth)).div_ceil(8)];
                let mut want = Vec::with_capacity(n);
                for i in 0..n {
                    let code = usize::from(rng.random::<u8>()) & code_mask;
                    want.push(c2s[code]);
                    for bit in 0..usize::from(depth) {
                        if code >> bit & 1 != 0 {
                            let at = i * usize::from(depth) + bit;
                            packed[at / 8] |= 1 << (at & 7);
                        }
                    }
                }
                for offset in sizes(0..64, &[3]) {
                    let mut out = vec![0xA7u8; offset + n + 64];
                    crate::simd::unpack_flat_codes(
                        crate::simd::level(),
                        depth,
                        n,
                        &packed,
                        &c2s,
                        &mut out[offset..offset + n],
                    );
                    assert_eq!(&out[offset..offset + n], &want);
                    assert!(
                        out[..offset]
                            .iter()
                            .chain(&out[offset + n..])
                            .all(|&b| b == 0xA7)
                    );
                }
            }
        }
        Ok(())
    })
}

#[test]
fn test_shallow_cost_rows_match_scalar_min_plus() {
    let mut rng = StdRng::seed_from_u64(0x4641_5354);
    for len in sizes(0..=256, &[17]) {
        for count in [0, 1, 4, 16, 128] {
            let mut prefix = vec![0u32; len + count + 1];
            for i in 1..prefix.len() {
                prefix[i] = prefix[i - 1] + rng.random_range(0..32768);
            }
            let source: Vec<u32> = (0..len)
                .map(|i| match i % 3 {
                    0 => u32::MAX,
                    1 => u32::MAX - 1,
                    _ => rng.random_range(0..1_000_000),
                })
                .collect();
            let mut actual: Vec<u32> = (0..len)
                .map(|i| {
                    if i % 2 == 0 {
                        u32::MAX
                    } else {
                        rng.random_range(0..1_000_000)
                    }
                })
                .collect();
            let mut expected = actual.clone();
            let unit = 236;
            for i in 0..len {
                expected[i] = expected[i]
                    .min(source[i].saturating_add((prefix[i + count] - prefix[i]) * unit));
            }
            crate::simd::shallow_cost_row(&source, &prefix, count, unit, &mut actual);
            assert_eq!(actual, expected, "len={len}, count={count}");
        }
    }
}

/// Only the per-arch dispatch files and the kernel modules name an architecture, a target
/// feature, an instruction set or a kernel module, in code or in comments; shared code passes a
/// `Level` to `crate::simd` ops instead. Exceptions: `cfg` on module declarations in
/// `simd/mod.rs`, the default block size in `bytes.rs`, tests, and the hardware cost model in
/// `cost/`, which models every target from any host.
#[cfg(feature = "std")]
#[cfg_attr(miri, ignore = "reads the source tree")]
#[test]
fn simd_dispatch_stays_in_arch_files() {
    use std::path::Path;

    const KERNELS: [&str; 10] = [
        "simd/arch_x86.rs",
        "simd/arch_neon.rs",
        "simd/arch_scalar.rs",
        "simd/tables.rs",
        "simd/x86/",
        "simd/x86_512/",
        "simd/neon/",
        "simd/x86_dp.rs",
        "simd/x86_encode_spine.rs",
        "simd/x86_512_encode_spine.rs",
    ];
    /// Substrings no shared line may hold.
    const NAMES: [&str; 6] = [
        "target_arch",
        "target_feature",
        "target_vendor",
        "core::arch",
        "cpufeatures",
        "_feature_detected",
    ];
    /// Prefixes no word of a shared line may start with, ignoring case.
    const WORDS: [&str; 16] = [
        "aarch64", "x86", "neon", "sve", "avx", "sse", "bmi", "pext", "gfni", "vbmi", "vpopcnt",
        "vqtbl", "vpshufb", "zmm", "ymm", "apple",
    ];

    fn files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("readable source dir") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                files(&path, out);
            } else if path.extension().is_some_and(|e| e == "rs") {
                out.push(path);
            }
        }
    }

    fn names_arch(line: &str) -> bool {
        NAMES.iter().any(|n| line.contains(n))
            || line
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .map(str::to_ascii_lowercase)
                .any(|w| WORDS.iter().any(|p| w.starts_with(p)))
    }

    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut paths = Vec::new();
    files(&src, &mut paths);
    let mut leaks = Vec::new();
    for path in paths {
        let rel = path
            .strip_prefix(&src)
            .expect("under src")
            .to_string_lossy()
            .replace('\\', "/");
        if rel.starts_with("tests/")
            || rel.starts_with("cost/")
            || KERNELS.iter().any(|k| rel.starts_with(k))
        {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("readable source file");
        let lines: Vec<&str> = text.lines().collect();
        let mut i = 0;
        while i < lines.len() {
            // Doc comments and attributes (each `#[` up to its closing `]`), and their item.
            let start = i;
            let mut depth = 0i32;
            while i < lines.len()
                && (depth > 0
                    || lines[i].trim_start().starts_with("#[")
                    || lines[i].trim_start().starts_with("///"))
            {
                depth +=
                    lines[i].matches('[').count() as i32 - lines[i].matches(']').count() as i32;
                i += 1;
            }
            let is_attr = i > start;
            let (block, item) = if is_attr {
                (
                    &lines[start..i],
                    lines.get(i).map_or("", |l| l.trim_start()),
                )
            } else {
                i += 1;
                (&lines[start..i], "")
            };
            let attrs = block.join("\n");
            let test_only = attrs.contains("cfg(test)") || attrs.contains("#[test]");
            if test_only && item.starts_with("mod ") {
                // Test modules close the file.
                break;
            }
            let allowed = test_only
                || (rel == "simd/mod.rs" && item.starts_with("mod "))
                || (rel == "bytes.rs" && item.contains("DEFAULT_BYTE_BLOCK_SIZE"));
            if allowed {
                // The item's own line.
                i += 1;
            }
            for (k, line) in block.iter().enumerate() {
                let code = line.trim_start();
                if !allowed && names_arch(code) {
                    leaks.push(format!("src/{rel}:{}: {code}", start + k + 1));
                }
            }
        }
    }
    assert!(
        leaks.is_empty(),
        "arch-specific code outside the arch files:\n{}",
        leaks.join("\n")
    );
}

#[cfg(all(feature = "std", panic = "unwind"))]
#[test]
fn nested_level_caps_restore_on_unwind() {
    use crate::simd::test_only::{levels, with_level};
    let supported = levels();
    let highest = supported[0];
    let scalar = *supported.last().unwrap();
    assert_eq!(crate::simd::level(), highest);
    with_level(scalar, || {
        assert_eq!(crate::simd::level(), scalar);
        with_level(highest, || assert_eq!(crate::simd::level(), highest));
        assert_eq!(crate::simd::level(), scalar);
    });
    assert_eq!(crate::simd::level(), highest);

    let result = std::panic::catch_unwind(|| with_level(scalar, || panic!("test unwind")));
    assert!(result.is_err());
    assert_eq!(crate::simd::level(), highest);
}

/// Every level expands masks of every density like a byte loop, reads no literal past the slice,
/// and rejects masks that do not match it.
#[test]
fn test_simd_expand_masked_bytes() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x3A5C);
    let lens = sizes(
        (1..=200usize).chain([255, 256, 257, 511, 1024, 4095, 4096]),
        &[1, 7, 63, 64, 65, 150, 200],
    );
    for nbytes in lens {
        for density in [0.0, 0.02, 0.3, 0.9, 1.0] {
            let mut mask = vec![0u8; nbytes.div_ceil(8)];
            for i in 0..nbytes {
                mask[i / 8] |= u8::from(rng.random_bool(density)) << (i % 8);
            }
            let count = naive_popcount(&mask, nbytes);
            // An exact allocation, so that Miri catches an overread.
            let lits: Box<[u8]> = (0..count).map(|_| rng.random()).collect();
            for unmasked in [Unmasked::Fill(0), Unmasked::Fill(0xFF), Unmasked::Repeat] {
                let mut next = lits.iter().copied();
                let mut prev = 0u8;
                let want: Vec<u8> = (0..nbytes)
                    .map(|i| {
                        if mask[i / 8] >> (i % 8) & 1 != 0 {
                            prev = next.next().unwrap();
                            prev
                        } else if let Unmasked::Fill(fill) = unmasked {
                            fill
                        } else {
                            prev
                        }
                    })
                    .collect();
                with_each_simd_level(|| {
                    let lvl = crate::simd::level();
                    let mut out = vec![MaybeUninit::uninit(); nbytes];
                    let got = expand_masked_bytes(lvl, &mask, &lits, unmasked, &mut out);
                    assert_eq!(got.as_deref(), Some(&want[..]), "{nbytes} {density}");

                    // The filled bytes are not selected, so compressing gives the literals back.
                    let mut packed = vec![0u8; count + COMPRESS_SLACK].into_boxed_slice();
                    assert_eq!(compress_masked_bytes(lvl, &mask, &want, &mut packed), count);
                    assert_eq!(&packed[..count], &lits[..]);

                    let mut expand = |mask: &[u8], lits: &[u8]| {
                        expand_masked_bytes(lvl, mask, lits, unmasked, &mut out).is_some()
                    };
                    let more: Vec<u8> = lits.iter().copied().chain([1]).collect();
                    assert!(!expand(&mask, &more));
                    assert!(count == 0 || !expand(&mask, &lits[1..]));
                    if nbytes % 8 != 0 {
                        let mut stray = mask.clone();
                        stray[nbytes / 8] |= 0x80;
                        assert!(!expand(&stray, &more));
                    }
                    Ok(())
                })?;
            }
        }
    }
    Ok(())
}
