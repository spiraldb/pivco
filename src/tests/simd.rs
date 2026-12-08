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

#[test]
fn test_sampled_histogram_matches_exact_counts() -> Result<()> {
    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0x5A4D_1ED0);
        for alphabet in [1usize, 2, 4, 5, 16, 256] {
            let symbols: Vec<u8> = (0..alphabet).map(|s| (s as u8).wrapping_mul(85)).collect();
            let data: Vec<u8> = (0..70_003)
                .map(|_| symbols[rng.random_range(0..alphabet)])
                .collect();
            // Overlapping, unaligned, repeated, and final slices, including more than one
            // 65,472-byte round in the positional histogram's 16-bit counters.
            let offsets: Vec<usize> = (0..800)
                .map(|i| [0, 1, 13, 64, 511, data.len() - 192][i % 6])
                .collect();
            let mut expected = [0u64; 256];
            for &off in &offsets {
                for &b in &data[off..off + 192] {
                    expected[usize::from(b)] += 1;
                }
            }
            for candidates in [&symbols[..alphabet.min(4)], &symbols[..0]] {
                let mut got = [42u64; 256];
                if crate::simd::accumulate_sampled_histogram_simd(
                    &data, &offsets, candidates, &mut got,
                ) {
                    assert_eq!(got, expected, "alphabet={alphabet}");
                } else {
                    assert_eq!(got, [42u64; 256], "fallback must leave counts untouched");
                }
            }
        }
        Ok(())
    })
}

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
            0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65, 128, 129, 193, 255, 256, 257, 511,
            512, 513, 1_025,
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
        255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 4096, 32768,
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

                // Derive the oracle directly from the original ranks, independently of
                // both production partition bitplanes and the native merge implementation.
                let exp_out: Vec<u8> = ranks
                    .iter()
                    .map(|&rank| {
                        let q = usize::from(rank >> 6);
                        if vec_mask & (1 << q) != 0 {
                            rank
                        } else {
                            leaf_syms[q]
                        }
                    })
                    .collect();
                let mut exp_ns = [0usize; 4];
                for &rank in &ranks {
                    exp_ns[usize::from(rank >> 6)] += 1;
                }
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
                    let mut consumed = [0usize; 4];
                    let exp_short: Vec<u8> = ranks
                        .iter()
                        .map(|&rank| {
                            let q = usize::from(rank >> 6);
                            let at = consumed[q];
                            consumed[q] += 1;
                            if vec_mask & (1 << q) == 0 {
                                leaf_syms[q]
                            } else if at < short_caps[q] {
                                rank
                            } else {
                                0
                            }
                        })
                        .collect();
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
#[test]
fn test_shift_frame_body_left_matches_memmove() -> crate::Result<()> {
    super::with_each_simd_level(|| {
        for n in [0usize, 127, 128, 16_384, 32_768, 32_769]
            .into_iter()
            .chain((1..=65).map(|tail| 16_384 + tail))
        {
            for gap in [0usize, 1, 2, 3, 4, 8, 16, 31, 32, 63, 64, 65] {
                for offset in [0usize, 1, 15, 63] {
                    let src = 64 + offset + gap;
                    let dst = 64 + offset;
                    let original: Vec<u8> = (0..src + n + 64)
                        .map(|i| (i.wrapping_mul(37) % 251) as u8)
                        .collect();
                    let mut expected = original.clone();
                    expected.copy_within(src..src + n, dst);
                    let mut actual = original;
                    crate::simd::shift_frame_body_left(&mut actual, src, dst, n);
                    assert_eq!(actual, expected, "n={n} gap={gap} offset={offset}");
                }
            }
        }
        Ok(())
    })
}

#[test]
fn test_simd_unseen_small_alphabets_preserve_exact_early_stop() -> Result<()> {
    with_each_simd_level(|| {
        let syms = [0u8, 3, 21, 255, 128];
        for n_known in 0..=syms.len() {
            let mut initial = [0u64; 256];
            for &sym in &syms[..n_known] {
                initial[usize::from(sym)] = 100;
            }
            for len in [0usize, 1, 31, 32, 33, 63, 64, 65, 129, 4_099] {
                // Offset one keeps vector loads unaligned. Repeated unseen symbols must keep
                // counting after their first occurrence changes their entry in `counts`.
                let mut storage = vec![0u8; len + 1];
                for (i, byte) in storage[1..].iter_mut().enumerate() {
                    *byte = if i % 17 == 0 || n_known == 0 {
                        250
                    } else {
                        syms[i % n_known]
                    };
                }
                for cap in [0usize, 1, 2, 7, usize::MAX] {
                    let mut expected = initial;
                    let mut expected_hits = 0;
                    for &byte in &storage[1..] {
                        if initial[usize::from(byte)] == 0 {
                            expected[usize::from(byte)] += 1;
                            expected_hits += 1;
                            if expected_hits > cap {
                                break;
                            }
                        }
                    }
                    let mut actual = initial;
                    let hits = crate::simd::patch_unseen_counts(&storage[1..], &mut actual, cap);
                    assert_eq!(hits, expected_hits, "known={n_known}, len={len}, cap={cap}");
                    assert_eq!(actual, expected, "known={n_known}, len={len}, cap={cap}");
                }
            }
        }
        Ok(())
    })
}

#[test]
fn test_simd_sparse_partition_sampling_and_in_place_tails() -> Result<()> {
    with_each_simd_level(|| {
        for n in [2_047usize, 2_048, 2_049, 4_099] {
            for majority in [0u8, 255] {
                for exceptions in [0usize, 1, 17, 256] {
                    let mut storage = vec![majority; n + 1];
                    for i in 0..exceptions {
                        storage[1 + (i * 193 + 31) % n] = 255 - majority;
                    }
                    let ranks = &storage[1..];
                    let mut expected_bm = vec![0; n.div_ceil(8)];
                    let mut expected_l = vec![0; n + PARTITION_SLACK];
                    let mut expected_r = vec![0; n + PARTITION_SLACK];
                    let expected_k = partition_ranks_scalar(
                        ranks,
                        128,
                        &mut expected_bm,
                        &mut expected_l,
                        &mut expected_r,
                    );
                    for (left, right) in
                        [(true, true), (true, false), (false, true), (false, false)]
                    {
                        let mut bm = vec![0xA5; n.div_ceil(8) + 1];
                        let mut in_place = vec![0; n + PARTITION_SLACK];
                        in_place[..n].copy_from_slice(ranks);
                        let mut right_out = if right {
                            vec![0; n + PARTITION_SLACK]
                        } else {
                            Vec::new()
                        };
                        let k = crate::simd::partition_ranks_in_place_for_children(
                            &mut in_place,
                            n,
                            128,
                            &mut bm[..n.div_ceil(8)],
                            &mut right_out,
                            left,
                            right,
                        );
                        assert_eq!(
                            k, expected_k,
                            "n={n}, majority={majority}, exceptions={exceptions}"
                        );
                        assert_eq!(&bm[..n.div_ceil(8)], expected_bm);
                        assert_eq!(bm[n.div_ceil(8)], 0xA5);
                        if left {
                            assert_eq!(&in_place[..n - k], &expected_l[..n - k]);
                        }
                        if right {
                            assert_eq!(&right_out[..k], &expected_r[..k]);
                        }
                    }
                }
            }
        }
        Ok(())
    })
}

#[test]
fn test_threeleaf_merge_short_child_bitmaps_and_exact_output_bounds() -> Result<()> {
    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0x3EAF_0832);
        for k in [31usize, 32, 33, 63, 64, 65, 127, 128, 1_031, 32_768] {
            for pattern in [0u8, 1, 0x55, 0x80, 0xFE, 0xFF] {
                let mut parent = vec![pattern; k.div_ceil(8) + 1];
                // Misalign the parent read. Random exceptions move the child bit cursor across
                // byte boundaries without requiring a full child vector at the end.
                for i in (0..k).step_by(97) {
                    parent[1 + i / 8] ^= 1 << (i & 7);
                }
                let child: Vec<u8> = (0..=k.div_ceil(8)).map(|_| rng.random::<u8>()).collect();
                for child_len in [0usize, 1, 2, 3, 4, 5, 8, k.div_ceil(8)] {
                    let child_len = child_len.min(k.div_ceil(8));
                    let child = &child[1..][..child_len];
                    for invert in [false, true] {
                        let mut expected = vec![0u8; k];
                        let mut used = 0;
                        for (i, out) in expected.iter_mut().enumerate() {
                            let selected = ((parent[1 + i / 8] >> (i & 7)) & 1 != 0) ^ invert;
                            *out = if selected {
                                let bit = child.get(used / 8).map_or(0, |&b| (b >> (used & 7)) & 1);
                                used += 1;
                                if bit == 0 { 0xB1 } else { 0xC2 }
                            } else {
                                0xA0
                            };
                        }
                        let mut output = vec![0xED; k + 2];
                        let actual = if invert {
                            crate::simd::merge_cst_cstcst::<true>(
                                &parent[1..],
                                child,
                                k,
                                0xA0,
                                0xB1,
                                0xC2,
                                &mut output[1..=k],
                            )
                        } else {
                            crate::simd::merge_cst_cstcst::<false>(
                                &parent[1..],
                                child,
                                k,
                                0xA0,
                                0xB1,
                                0xC2,
                                &mut output[1..=k],
                            )
                        };
                        assert_eq!(
                            actual, used,
                            "k={k}, pattern={pattern}, child_len={child_len}, invert={invert}"
                        );
                        assert_eq!(&output[1..=k], expected);
                        assert_eq!(output[0], 0xED);
                        assert_eq!(output[k + 1], 0xED);
                    }
                }
            }
        }
        Ok(())
    })
}

#[test]
fn test_simd_partition32_all_masks_in_place_and_guards() -> Result<()> {
    with_each_simd_level(|| {
        // Every pair of 8-bit masks exercises both p16 tables. The second 16-byte
        // half uses a different mask; distinct rank values verify stable output order.
        for mask16 in 0u32..=u32::from(u16::MAX) {
            let high = ((mask16 << 7) | (mask16 >> 9)) & 0xFFFF;
            let mask = mask16 | (high << 16);
            let n = 32 + (mask16 as usize & 1);
            let mut input = [0xA7u8; 42];
            let mut expected_l = [0u8; 33];
            let mut expected_r = [0u8; 33];
            let mut expected_bm = [0u8; 5];
            let mut left = 0;
            let mut right = 0;
            for i in 0..n {
                let goes_right = if i < 32 {
                    mask & (1u32 << i) != 0
                } else {
                    true
                };
                let rank = i as u8 + if goes_right { 128 } else { 0 };
                input[1 + i] = rank;
                if goes_right {
                    expected_r[right] = rank;
                    expected_bm[i / 8] |= 1 << (i % 8);
                    right += 1;
                } else {
                    expected_l[left] = rank;
                    left += 1;
                }
            }
            let mut output_r = [0xA7u8; 42];
            let mut bitmap = [0xA7u8; 7];
            let k = crate::simd::partition_ranks_in_place_sides::<true, true>(
                &mut input[1..n + 9],
                n,
                128,
                &mut bitmap[1..=n.div_ceil(8)],
                &mut output_r[1..n + 9],
            );
            assert_eq!(k, right, "mask={mask:08x}");
            assert_eq!(&input[1..][..left], &expected_l[..left]);
            assert_eq!(&output_r[1..][..right], &expected_r[..right]);
            assert_eq!(&bitmap[1..=n.div_ceil(8)], &expected_bm[..n.div_ceil(8)]);
            assert_eq!(bitmap[0], 0xA7);
            assert!(bitmap[1 + n.div_ceil(8)..].iter().all(|&b| b == 0xA7));
            // Every full-vector store ends before the input consumed so far. The
            // permitted eight-byte output slack must remain untouched in these cases.
            assert_eq!(input[0], 0xA7);
            assert!(input[n + 1..].iter().all(|&b| b == 0xA7));
            assert_eq!(output_r[0], 0xA7);
            assert!(output_r[n + 1..].iter().all(|&b| b == 0xA7));
        }
        Ok(())
    })
}

#[test]
fn test_decode_alignment_and_tail_oracles() -> crate::Result<()> {
    super::with_each_simd_level(|| {
        for n in [
            0usize, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511,
            512, 513, 1023,
        ] {
            let bm: Vec<u8> = (0..n.div_ceil(8))
                .map(|i| (i.wrapping_mul(173).wrapping_add(i / 31)) as u8)
                .collect();
            let count = (0..n).filter(|&i| bm[i / 8] >> (i & 7) & 1 != 0).count();
            let left: Vec<u8> = (0..n - count).map(|i| i as u8 ^ 0x5D).collect();
            let right: Vec<u8> = (0..count).map(|i| i as u8 ^ 0xB3).collect();
            let mut expected = vec![0u8; n];
            crate::simd::merge_vec_vec_scalar(&bm, n, &left, &right, &mut expected);
            for offset in 0..64 {
                let begin = 64 + offset;
                let mut output = vec![0xCB; begin + n + 64];
                crate::simd::merge_cst_cst(&bm, n, 17, 219, &mut output[begin..begin + n]);
                for i in 0..n {
                    assert_eq!(
                        output[begin + i],
                        if bm[i / 8] >> (i & 7) & 1 != 0 {
                            219
                        } else {
                            17
                        }
                    );
                }
                assert!(output[..begin].iter().all(|&b| b == 0xCB));
                assert!(output[begin + n..].iter().all(|&b| b == 0xCB));
                let mut l = left.clone();
                l.resize(n + 256, 0xE7);
                let mut r = right.clone();
                r.resize(n + 256, 0x9D);
                crate::simd::merge_vec_vec(&bm, n, &l, &r, &mut output[begin..begin + n]);
                assert_eq!(&output[begin..begin + n], &expected);
                assert!(output[..begin].iter().all(|&b| b == 0xCB));
                assert!(output[begin + n..].iter().all(|&b| b == 0xCB));
            }
        }
        Ok(())
    })
}

#[test]
fn test_sample_probe_symbols_and_pairs_match_scalar() -> crate::Result<()> {
    super::with_each_simd_level(|| {
        for alphabet in [1usize, 2, 4, 5, 8, 256] {
            for style in 0..3 {
                let data: Vec<u8> = (0..4096usize)
                    .map(|i| {
                        let j = match style {
                            0 => i,
                            1 => i / 64,
                            _ => i / 4,
                        };
                        ((j.wrapping_mul(173) % alphabet) as u8).wrapping_add(127)
                    })
                    .collect();
                let offsets = [0, 17, 255, 511, 1021, 2047, 3071, 3904];
                let mut expected = 0usize;
                let mut present = [false; 256];
                for &off in &offsets {
                    let sample = &data[off..off + 192];
                    for pair in sample.as_chunks::<16>().0 {
                        expected += usize::from(pair[..8] == pair[8..]);
                    }
                    for &b in sample {
                        present[usize::from(b)] = true;
                    }
                }
                let probe = crate::simd::probe_sample_symbols(&data, &offsets);
                #[cfg(all(target_arch = "x86_64", feature = "std"))]
                if alphabet <= 4
                    && std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("popcnt")
                {
                    assert!(probe.is_some());
                }
                if let Some((equal, symbols, n)) = probe {
                    assert_eq!(equal, expected);
                    assert_eq!(n, present.iter().filter(|&&b| b).count().min(5));
                    assert!(symbols[..n].windows(2).all(|p| p[0] < p[1]));
                    assert!(symbols[..n].iter().all(|&b| present[usize::from(b)]));
                }
            }
        }
        Ok(())
    })
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_boolean_byte_count_matches_scalar_at_all_boundaries() -> crate::Result<()> {
    super::with_each_simd_level(|| {
        let supported = crate::simd::count_zero_one_bytes(&[0u8; 64]).is_some();
        for n in [
            0usize, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 191, 192, 193, 511,
            512, 513, 1_023, 1_024, 1_025, 32_767, 32_768, 65_536, 131_072,
        ] {
            for off in [0usize, 1, 7, 15, 31, 48, 63] {
                for pattern in 0..4 {
                    let mut data = vec![0xDDu8; off + n + 31];
                    for (i, b) in data[off..off + n].iter_mut().enumerate() {
                        *b = match pattern {
                            0 => 0,
                            1 => 1,
                            2 => (i & 1) as u8,
                            _ => ((i.wrapping_mul(37) + i / 17) & 1) as u8,
                        };
                    }
                    let expected = data[off..off + n]
                        .iter()
                        .map(|&b| usize::from(b))
                        .sum::<usize>();
                    let got = crate::simd::count_zero_one_bytes(&data[off..off + n]);
                    assert_eq!(
                        got,
                        (n < 64 || supported).then_some(expected),
                        "n={n} off={off} pattern={pattern}"
                    );
                    if n > 0 {
                        for pos in [0, n / 2, n - 1] {
                            let old = data[off + pos];
                            for bad in [2u8, 128, 255] {
                                data[off + pos] = bad;
                                assert_eq!(
                                    crate::simd::count_zero_one_bytes(&data[off..off + n]),
                                    None,
                                    "n={n} off={off} pos={pos} bad={bad}"
                                );
                            }
                            data[off + pos] = old;
                        }
                    }
                }
            }
        }
        Ok(())
    })
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_constant_byte_matches_scalar_at_all_boundaries() -> crate::Result<()> {
    super::with_each_simd_level(|| {
        assert_eq!(crate::simd::constant_byte(&[]), None);
        for n in [
            1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513,
            1023, 1024, 1025, 32_767, 32_768, 32_769, 131_072,
        ] {
            for symbol in [0u8, 1, 2, 21, 127, 128, 254, 255] {
                for offset in [0, 1, 7, 15, 31, 48, 63] {
                    let mut data = vec![symbol.wrapping_add(1); offset + n + 64];
                    data[offset..offset + n].fill(symbol);
                    assert_eq!(
                        crate::simd::constant_byte(&data[offset..offset + n]),
                        Some(symbol)
                    );
                    for pos in [0, n / 3, n / 2, n.saturating_sub(2), n - 1] {
                        data[offset + pos] = symbol.wrapping_add(1);
                        let input = &data[offset..offset + n];
                        let expected = input.iter().all(|&b| b == input[0]).then_some(input[0]);
                        assert_eq!(
                            crate::simd::constant_byte(input),
                            expected,
                            "n={n} off={offset} pos={pos}"
                        );
                        data[offset + pos] = symbol;
                    }
                }
            }
        }
        Ok(())
    })
}

#[test]
fn test_raw_quad_single_stream_in_place_and_guards() -> Result<()> {
    for n in [
        0usize, 1, 7, 8, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513,
        1025, 4096, 32768,
    ] {
        for q in 0..4usize {
            for style in 0..4 {
                let groups: Vec<usize> = (0..n)
                    .map(|i| match style {
                        0 => (i * 13 + i / 7) & 3,
                        1 => {
                            if i < 3 * n / 4 {
                                q
                            } else {
                                q ^ 1
                            }
                        }
                        2 => {
                            if i < n / 4 {
                                q ^ 1
                            } else {
                                q
                            }
                        }
                        _ => q,
                    })
                    .collect();
                let mut counts = [0usize; 4];
                let mut p0 = vec![0u8; n.div_ceil(8)];
                let mut p1 = p0.clone();
                let mut leaves = [0u8, 61, 128, 255];
                leaves[q] = 0;
                let mut child = Vec::new();
                let mut expected = Vec::new();
                for (i, &which) in groups.iter().enumerate() {
                    counts[which] += 1;
                    p0[i / 8] |= ((which >> 1) as u8) << (i & 7);
                    p1[i / 8] |= ((which & 1) as u8) << (i & 7);
                    let sym = if which == q {
                        let b = (child.len() * 73 + q * 61) as u8;
                        child.push(b);
                        b
                    } else {
                        leaves[which]
                    };
                    expected.push(sym);
                }
                for lead in [1usize, 15] {
                    with_each_simd_level(|| {
                        let mut guarded = vec![0xCDu8; lead + n + 17];
                        let start = n - child.len();
                        guarded[lead + start..lead + n].copy_from_slice(&child);
                        let got = crate::simd::merge_quad_in_place_single(
                            &p0,
                            &p1,
                            n,
                            q,
                            start,
                            leaves,
                            &mut guarded[lead..lead + n],
                        );
                        assert_eq!(got, counts, "n={n} q={q} style={style}");
                        assert_eq!(
                            &guarded[lead..lead + n],
                            expected.as_slice(),
                            "n={n} q={q} style={style}"
                        );
                        assert!(
                            guarded[..lead]
                                .iter()
                                .chain(&guarded[lead + n..])
                                .all(|&b| b == 0xCD)
                        );
                        Ok(())
                    })?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn test_raw_quad_two_streams_tails_and_guards() -> Result<()> {
    for n in [
        255usize, 256, 257, 319, 320, 511, 512, 513, 1023, 1024, 1025, 32768,
    ] {
        for mask in [5u8, 6, 9, 10] {
            let left = (mask & 3).trailing_zeros() as usize;
            let right = (mask & 0b1100).trailing_zeros() as usize;
            for pattern in 0..4 {
                let quadrants: Vec<usize> = (0..n)
                    .map(|i| match pattern {
                        0 => i & 3,
                        1 => {
                            if i < n / 2 {
                                left
                            } else {
                                right
                            }
                        }
                        2 => {
                            if i % 127 == 0 {
                                right
                            } else {
                                left ^ 1
                            }
                        }
                        _ => {
                            if i < n / 3 {
                                right ^ 1
                            } else {
                                (i / 17) & 3
                            }
                        }
                    })
                    .collect();
                let mut p0 = vec![0u8; n.div_ceil(8)];
                let mut p1 = vec![0u8; n.div_ceil(8)];
                let mut source: [Vec<u8>; 4] = core::array::from_fn(|_| Vec::new());
                for (i, &q) in quadrants.iter().enumerate() {
                    p0[i / 8] |= (((q >> 1) & 1) as u8) << (i & 7);
                    p1[i / 8] |= ((q & 1) as u8) << (i & 7);
                    source[q].push((i.wrapping_mul(37) & 255) as u8);
                }
                let expected_counts: [usize; 4] = core::array::from_fn(|q| source[q].len());
                for cap_mode in 0..3 {
                    let mut caps = [0usize; 4];
                    for q in [left, right] {
                        caps[q] = match cap_mode {
                            1 if q == left => 0,
                            2 => source[q].len().saturating_sub(5),
                            _ => source[q].len(),
                        };
                    }
                    let streams = core::array::from_fn(|q| source[q].as_ptr());
                    let mut leaf_c2s = [11u8, 0, 222, 255];
                    leaf_c2s[left] = 0;
                    leaf_c2s[right] = 0;
                    let mut seen = [0usize; 4];
                    let expected: Vec<u8> = quadrants
                        .iter()
                        .map(|&q| {
                            let at = seen[q];
                            seen[q] += 1;
                            if mask & (1 << q) == 0 {
                                leaf_c2s[q]
                            } else if at < caps[q] {
                                source[q][at]
                            } else {
                                0
                            }
                        })
                        .collect();
                    for offset in [1usize, 15, 63] {
                        with_each_simd_level(|| {
                            let mut guarded = vec![0xCD; offset + n + 17];
                            // The streams have exactly their initialized lengths, with no
                            // SIMD overread padding. Bounds are supplied independently.
                            let counts = unsafe {
                                test_only::merge_quad_raw(
                                    &p0,
                                    &p1,
                                    n,
                                    mask,
                                    leaf_c2s,
                                    streams,
                                    caps,
                                    guarded.as_mut_ptr().add(offset),
                                )
                            };
                            assert_eq!(
                                counts, expected_counts,
                                "n={n} mask={mask} pattern={pattern} cap={cap_mode}"
                            );
                            assert_eq!(
                                &guarded[offset..offset + n],
                                expected.as_slice(),
                                "n={n} mask={mask} pattern={pattern} cap={cap_mode}"
                            );
                            assert!(
                                guarded[..offset]
                                    .iter()
                                    .chain(&guarded[offset + n..])
                                    .all(|&b| b == 0xCD)
                            );
                            Ok(())
                        })?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn test_copy_xor_uninit_bytes_and_guards() -> Result<()> {
    for n in [
        0usize, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 4095,
        4096, 4097,
    ] {
        for (source_offset, output_offset) in [(0usize, 1usize), (1, 15), (31, 63)] {
            let source: Vec<u8> = (0..source_offset + n)
                .map(|i| (i.wrapping_mul(37) & 255) as u8)
                .collect();
            for xor in [0u8, 0xFF, 0x5A] {
                let expected: Vec<u8> = source[source_offset..].iter().map(|&v| v ^ xor).collect();
                with_each_simd_level(|| {
                    let mut guarded =
                        vec![core::mem::MaybeUninit::new(0xCDu8); output_offset + n + 17];
                    guarded[output_offset..output_offset + n]
                        .fill(core::mem::MaybeUninit::uninit());
                    crate::simd::copy_xor_bytes_into(
                        &source[source_offset..],
                        xor,
                        &mut guarded[output_offset..output_offset + n],
                    );
                    // The successful call must initialize every output byte, including tails.
                    let actual: Vec<u8> = guarded[output_offset..output_offset + n]
                        .iter()
                        .map(|&v| unsafe { v.assume_init() })
                        .collect();
                    assert_eq!(
                        actual, expected,
                        "n={n} xor={xor} offsets={source_offset}/{output_offset}"
                    );
                    assert!(
                        guarded[..output_offset]
                            .iter()
                            .chain(&guarded[output_offset + n..])
                            .all(|&v| unsafe { v.assume_init() } == 0xCD)
                    );
                    Ok(())
                })?;
            }
        }
    }
    Ok(())
}

#[test]
fn test_quad_writer_counts_streams_exact_bounds_and_guards() -> Result<()> {
    for len in [
        0usize, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511,
        512, 513, 8_191, 32_767, 32_768,
    ] {
        for pattern in 0..4 {
            let input: Vec<u8> = (0..len)
                .map(|idx| match pattern {
                    0 => 0,
                    1 => {
                        if idx % 97 == 0 {
                            255
                        } else {
                            0
                        }
                    }
                    2 => {
                        let mut x = (idx as u64)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            .wrapping_add(0xD1B5_4A32_D192_ED03);
                        x ^= x >> 29;
                        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
                        (x >> 48) as u8
                    }
                    _ => [0, 90, 160, 255][(idx / 64) % 4],
                })
                .collect();
            for (pl, pp, pr) in [(0u8, 1u8, 2u8), (1, 2, 3), (64, 128, 192), (253, 254, 255)] {
                let bytes = len.div_ceil(8);
                let mut ep0 = vec![0u8; bytes];
                let mut ep1 = ep0.clone();
                let mut streams: [Vec<u8>; 4] = core::array::from_fn(|_| Vec::new());
                for (idx, &value) in input.iter().enumerate() {
                    let first_bit = usize::from(value >= pp);
                    let second_bit = usize::from(value >= if first_bit == 0 { pl } else { pr });
                    ep0[idx / 8] |= (first_bit as u8) << (idx & 7);
                    ep1[idx / 8] |= (second_bit as u8) << (idx & 7);
                    streams[2 * first_bit + second_bit].push(value);
                }
                let expected = streams.each_ref().map(Vec::len);
                for offset in [0usize, 63] {
                    let mut source = vec![0xA7u8; offset + len].into_boxed_slice();
                    source[offset..].copy_from_slice(&input);
                    for mask in 0u8..16 {
                        with_each_simd_level(|| {
                            let mut p0 = vec![0xA7u8; 17 + bytes + 17];
                            let mut p1 = p0.clone();
                            let mut out: [Vec<u8>; 4] = core::array::from_fn(|quad| {
                                if mask & (1 << quad) != 0 {
                                    vec![0xA7u8; offset + len + crate::simd::PARTITION_SLACK + 17]
                                } else {
                                    Vec::new()
                                }
                            });
                            let pointers = core::array::from_fn(|quad| {
                                if mask & (1 << quad) != 0 {
                                    out[quad].as_mut_ptr().wrapping_add(offset)
                                } else {
                                    core::ptr::null_mut()
                                }
                            });
                            // SAFETY: Exact source and plane bounds; every active output has
                            // len+PARTITION_SLACK writable bytes and distinct allocation/guards.
                            let actual = unsafe {
                                test_only::part_quad_raw(
                                    &source[offset..],
                                    pl,
                                    pp,
                                    pr,
                                    &mut p0[17..17 + bytes],
                                    &mut p1[17..17 + bytes],
                                    mask,
                                    pointers,
                                )
                            };
                            assert_eq!(
                                actual, expected,
                                "len={len} mask={mask} pattern={pattern} pivots={pl},{pp},{pr}"
                            );
                            assert_eq!(&p0[17..17 + bytes], ep0);
                            assert_eq!(&p1[17..17 + bytes], ep1);
                            assert!(
                                p0[..17]
                                    .iter()
                                    .chain(&p0[17 + bytes..])
                                    .chain(p1[..17].iter())
                                    .chain(&p1[17 + bytes..])
                                    .all(|&second_bit| second_bit == 0xA7)
                            );
                            for quad in 0..4 {
                                if mask & (1 << quad) != 0 {
                                    assert_eq!(
                                        &out[quad][offset..offset + actual[quad]],
                                        streams[quad]
                                    );
                                    assert!(
                                        out[quad][..offset]
                                            .iter()
                                            .chain(
                                                &out[quad]
                                                    [offset + len + crate::simd::PARTITION_SLACK..]
                                            )
                                            .all(|&second_bit| second_bit == 0xA7)
                                    );
                                }
                            }
                            Ok(())
                        })?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn test_merge_full_source_capacity_and_overlap_oracle() -> Result<()> {
    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0xCA9A_C17A);
        for k in [
            0usize, 1, 31, 32, 63, 64, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1_023, 32_767,
            32_768,
        ] {
            for pattern in 0..7 {
                for offset in [0usize, 63] {
                    let mut bitmap = vec![0u8; offset + k.div_ceil(8)];
                    for byte in &mut bitmap[offset..] {
                        *byte = match pattern {
                            0 => 0,
                            1 => 255,
                            2 => 0x55,
                            3 => 0xAA,
                            4 => rng.random::<u8>(),
                            5 => u8::from(rng.random::<u8>() < 16),
                            _ => 255 - u8::from(rng.random::<u8>() < 16),
                        };
                    }
                    let bm = &bitmap[offset..];
                    for lcap in [k.saturating_sub(1), k, k + 64] {
                        for rcap in [k.saturating_sub(1), k, k + 64] {
                            let mut left = vec![0u8; offset + lcap];
                            let mut right = vec![0u8; offset + rcap];
                            for (i, b) in left[offset..].iter_mut().enumerate() {
                                *b = (i * 7 + 17) as u8;
                            }
                            for (i, b) in right[offset..].iter_mut().enumerate() {
                                *b = (i * 11 + 91) as u8;
                            }
                            let left = &left[offset..];
                            let right = &right[offset..];
                            let (expected, ones) = naive_merge(bm, k, left, right);
                            let mut output = vec![0xED; k + 2];
                            let count =
                                crate::simd::merge_vec_vec(bm, k, left, right, &mut output[1..=k]);
                            assert_eq!(count, ones);
                            assert_eq!(&output[1..=k], expected);
                            assert_eq!(output[0], 0xED);
                            assert_eq!(output[k + 1], 0xED);
                        }
                    }
                    let ones = naive_popcount(bm, k);
                    let zeros = k - ones;
                    let left: Vec<u8> = (0..k).map(|i| (i * 7 + 17) as u8).collect();
                    let right: Vec<u8> = (0..k).map(|i| (i * 11 + 91) as u8).collect();
                    let (expected, _) = naive_merge(bm, k, &left, &right);
                    for flip in [false, true] {
                        let mut arena = vec![0xED; 4 * k + 130];
                        let dst = 63;
                        let far = 2 * k + 65;
                        let (lo, ro) = if flip {
                            (far, dst + zeros)
                        } else {
                            (dst + ones, far)
                        };
                        arena[lo..lo + zeros].copy_from_slice(&left[..zeros]);
                        arena[ro..ro + ones].copy_from_slice(&right[..ones]);
                        let old = arena.clone();
                        let count =
                            crate::simd::merge_vec_vec_in_arena(bm, k, dst, lo, ro, &mut arena);
                        assert_eq!(count, ones);
                        assert_eq!(&arena[dst..dst + k], expected);
                        assert_eq!(&arena[..dst], &old[..dst]);
                        assert_eq!(&arena[dst + k..], &old[dst + k..]);
                    }
                }
            }
        }
        Ok(())
    })
}

#[test]
fn test_flat_lookup_dirty_unused_bits_and_output_guards() -> Result<()> {
    with_each_simd_level(|| {
        let mut table = [0u8; 256];
        for (i, symbol) in table.iter_mut().enumerate() {
            *symbol = (i as u8).wrapping_mul(53).wrapping_add(7);
        }
        for depth in 2u8..=7 {
            let code_mask = ((1u16 << depth) - 1) as u8;
            for n in [
                0usize, 1, 16, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1_023,
                1_024, 1_025, 32_767, 32_768, 32_769,
            ] {
                for pattern in 0..4 {
                    let mut state = 0x1879_8823u64;
                    let ranks: Vec<u8> = (0..n)
                        .map(|i| {
                            state ^= state << 13;
                            state ^= state >> 7;
                            state ^= state << 17;
                            match pattern {
                                0 => 0,
                                1 => code_mask,
                                2 => (i as u8) & code_mask,
                                _ => (state as u8) & code_mask,
                            }
                        })
                        .collect();
                    let expected: Vec<u8> = ranks.iter().map(|&r| table[usize::from(r)]).collect();
                    let mut encoded = Vec::new();
                    pack_flat_codes_scalar(depth, &ranks, 0, &mut encoded);
                    let used_tail_bits = n * usize::from(depth) % 8;
                    if used_tail_bits != 0 {
                        *encoded.last_mut().expect("nonempty packed tail") |=
                            u8::MAX << used_tail_bits;
                    }
                    for offset in [0usize, 63] {
                        let mut packed = vec![0xED; offset];
                        packed.extend_from_slice(&encoded);
                        let before = packed.clone();
                        let mut output = vec![0xED; n + 2];
                        unpack_flat_codes(depth, n, &packed[offset..], &table, &mut output[1..=n]);
                        assert_eq!(
                            &output[1..=n],
                            expected,
                            "d={depth} n={n} pattern={pattern} offset={offset}"
                        );
                        assert_eq!(output[0], 0xED);
                        assert_eq!(output[n + 1], 0xED);
                        assert_eq!(packed, before);
                    }
                }
            }
        }
        Ok(())
    })
}

#[test]
fn test_canonical_nibble_vectors_match_scalar() -> crate::Result<()> {
    super::with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0x77ca_0011);
        for pattern in 0..384 {
            let mut input = [0u8; 128];
            for b in &mut input {
                *b = if pattern < 256 {
                    pattern as u8
                } else {
                    rng.random()
                };
            }
            let mut lens = [0u8; 256];
            let mut hist = [usize::MAX; 16];
            crate::simd::decode_canonical_nibbles(&input, &mut lens, &mut hist);
            let mut expected = [0usize; 16];
            for (i, &b) in input.iter().enumerate() {
                assert_eq!(lens[2 * i], b & 15);
                assert_eq!(lens[2 * i + 1], b >> 4);
                expected[usize::from(b & 15)] += 1;
                expected[usize::from(b >> 4)] += 1;
            }
            assert_eq!(hist, expected, "pattern={pattern}");
        }
        Ok(())
    })
}
