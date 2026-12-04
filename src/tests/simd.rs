// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

use super::with_each_simd_level;
use crate::Result;
use crate::simd::MERGE_OVERREAD;
use crate::simd::PARTITION_SLACK;
use crate::simd::accumulate_histogram_simd;
use crate::simd::decode_byte_rans;
use crate::simd::encode_byte_rans_simd;
use crate::simd::map_bytes_lut;
use crate::simd::merge_cst_cst;
use crate::simd::merge_cst_vec;
use crate::simd::merge_cst_vec_in_place;
use crate::simd::merge_vec_cst;
use crate::simd::merge_vec_cst_in_place;
use crate::simd::merge_vec_vec;
use crate::simd::merge_vec_vec_in_place_left;
use crate::simd::merge_vec_vec_in_place_right;
use crate::simd::pack_64_bytes01;
use crate::simd::pack_flat_codes;
use crate::simd::partition_ranks_for_children;
use crate::simd::popcount_bits;
use crate::simd::test_only;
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
                assert_eq!(
                    merge_cst_vec_scalar(&bm, k, 42, &right, &mut expected_cv),
                    k_right
                );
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
                assert_eq!(
                    merge_vec_cst_scalar(&bm, k, &left, 99, &mut expected_vc),
                    k_left
                );
                assert_eq!(expected_vc, ref_vc);
                assert_eq!(merge_vec_cst(&bm, k, &left, 99, &mut actual_vc), k_left);
                assert_eq!(actual_vc, ref_vc);

                let mut ip_vc = vec![0u8; k + slack];
                ip_vc[k_right..k].copy_from_slice(&left[..k_left]);
                let vc_ip_vc = merge_vec_cst_in_place(&bm, k, k_right, 99, &mut ip_vc);
                assert_eq!(vc_ip_vc, k_left);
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

        // Depth 1 (`2` leaf symbols) packs via `partition_ranks_for_children(..., false, false)`
        // and unpacks via `merge_cst_cst`; sweep every length `0..=550`.
        for n in 0..=550usize {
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
            merge_cst_cst(&bm_simd, n, s0, s1, &mut out_simd);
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
            for &base in bases {
                if depth < 8 && usize::from(base) + cardinality > 256 {
                    continue;
                }
                for n in 0..=550usize {
                    let ranks: Vec<u8> = (0..n)
                        .map(|_| base.wrapping_add(rng.random_range(0..cardinality) as u8))
                        .collect();
                    let mut packed_scal = vec![0xAAu8; 3];
                    let mut packed_simd = vec![0xAAu8; 3];
                    pack_flat_codes_scalar(depth, &ranks, base, &mut packed_scal);
                    pack_flat_codes(depth, &ranks, base, &mut packed_simd);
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
        assert_eq!(merge_cst_vec_scalar(&bm, 16, 42, &right, &mut actual), ones);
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
        assert_eq!(merge_vec_cst_scalar(&bm, 16, &left, 99, &mut actual), zeros);
        assert_eq!(actual, expected, "vec_cst_scalar mask={mask:#06x}");
        assert_eq!(merge_vec_cst(&bm, 16, &left, 99, &mut actual), zeros);
        assert_eq!(actual, expected, "vec_cst mask={mask:#06x}");
        ip_buf[ones..16].copy_from_slice(&left[..zeros]);
        assert_eq!(
            merge_vec_cst_in_place(&bm, 16, ones, 99, &mut ip_buf),
            zeros
        );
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
        simd_merge_corrupted_counts_bounds_safe();
        Ok(())
    })
}

fn simd_merge_corrupted_counts_bounds_safe() {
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

            // 1. Disjoint merges with truncated `left` and `right` slices (including empty and
            //    around the 16-byte NEON vector threshold).
            for &l_len in &[0usize, 1, 16, true_zeros / 2, true_zeros] {
                for &r_len in &[0usize, 1, 16, true_ones / 2, true_ones] {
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
                k.saturating_sub(16),
                k,
                k + 1,
                k + 100,
                usize::MAX,
            ];
            for slack in [0usize, MERGE_OVERREAD] {
                for &bad_count in &bad_counts {
                    for side_len in [0usize, 1, 16, k / 2, k] {
                        let side: Vec<u8> = (0..side_len).map(|i| (33 + i) as u8).collect();
                        let mut buf = vec![0x77u8; k + slack];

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

#[test]
fn test_simd_pack_64_bytes01_matches_scalar() -> Result<()> {
    with_each_simd_level(|| {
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
        Ok(())
    })
}

#[test]
fn test_simd_partition_ranks_matches_scalar() -> Result<()> {
    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0x9A71_7100);
        for pivot in [0u8, 1, 16, 127, 128, 255] {
            for n in 0..=550usize {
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

        for n in 0..=550usize {
            let mut input: Vec<u8> = (0..n).map(|_| rng.random_range(0..=254u8)).collect();
            let mut exp = vec![0u8; n];
            let mut act = vec![0u8; n];

            lut[255] = 200;
            assert!(!map_bytes_lut_scalar(&input, &lut, &mut exp));
            assert!(!map_bytes_lut(&input, &lut, &mut act));
            assert_eq!(act, exp, "no-miss n={n}");

            lut[255] = 0xFF;
            assert!(!map_bytes_lut_scalar(&input, &lut, &mut exp));
            assert!(!map_bytes_lut(&input, &lut, &mut act));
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
                        map_bytes_lut(&input, &lut, &mut act),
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

        // Short inputs stay below the SIMD threshold and leave `counts` untouched.
        for short_len in [0usize, 1, 256, 4095] {
            let short: Vec<u8> = (0..short_len).map(|_| rng.random::<u8>()).collect();
            let mut counts = [7u64; 256];
            assert!(!accumulate_histogram_simd(&short, &mut counts));
            assert_eq!(counts, [7u64; 256]);
        }

        // Inputs >= 4096 trigger NEON (`>= 4096`) and AVX-512 GFNI+BITALG (`>= 16384`).
        // Mix 64-byte uniform runs (hitting NEON's `vminvq_u8` uniform-block shortcut), skewed
        // bytes, and full-alphabet random bytes, plus non-64-aligned tails.
        for len in [4096usize, 4097, 4159, 8253, 20_000] {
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
            let used_simd = accumulate_histogram_simd(&data, &mut actual);
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            assert!(used_simd, "expected NEON histogram for len={len}");
            if used_simd {
                assert_eq!(actual, expected, "histogram mismatch for len={len}");
            } else {
                assert_eq!(actual, [7u64; 256]);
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

    // 1. Verify the 32-bit reciprocal (`recip32` + `neg_rshift`) matches exact integer division
    //    `s / freq` across all 16 static Bernoulli tables at every boundary state `s < x_max`.
    for table_idx in 0..16usize {
        let (enc_soa, _) = static_enc_dec_tables(table_idx);
        for sym in 0..256usize {
            let freq = enc_soa.freq[sym];
            let x_max = enc_soa.x_max[sym];
            let slot = enc_soa.slots16[sym];
            let recip32 = u64::from(slot.mul32);
            let rshift = (-slot.neg_sh) as u32;
            for s in [
                0u32,
                1,
                freq.saturating_sub(1),
                freq,
                freq + 1,
                BM_RANS_L,
                x_max - freq,
                x_max - 1,
            ] {
                if s < x_max {
                    let got = ((u64::from(s) * recip32) >> rshift) as u32;
                    assert_eq!(
                        got,
                        s / freq,
                        "table={table_idx} sym={sym} freq={freq} s={s}"
                    );
                }
            }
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
    Ok(())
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
            unsafe { crate::simd::reverse_copy_u16_le(&words, actual.as_mut_ptr()) };
            assert_eq!(actual, expected, "len={len}");
        }
        Ok(())
    })
}

#[test]
fn test_simd_count_pop01238_bytes_matches_scalar() -> Result<()> {
    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0xC001_0123);
        for len in [0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 3840, 4096] {
            let data: Vec<u8> = (0..len).map(|_| rng.random::<u8>()).collect();
            for flip in [0x00u8, 0xFF, 0x5A] {
                let expected = crate::simd::count_pop01238_bytes_scalar(&data, flip);
                let actual = crate::simd::count_pop01238_bytes(&data, flip);
                assert_eq!(actual, expected, "len={len} flip={flip:#x}");
            }
        }
        Ok(())
    })
}

#[test]
fn test_simd_pack_eq_cst_cstcst_and_in_place_partition() -> Result<()> {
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
            let rc = crate::simd::pack_eq_bytes(&src, 0x42, &mut bm);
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

        // 2. `merge_cst_cstcst` (`INVERT = false` and `true`, full and truncated `bm_c`)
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
                    let exp_c_bit = if invert {
                        crate::simd::test_only::merge_cst_cstcst_scalar::<true>(
                            &bm_p, c_slice, k, 0xA0, 0xB1, 0xC2, &mut exp,
                        )
                    } else {
                        crate::simd::test_only::merge_cst_cstcst_scalar::<false>(
                            &bm_p, c_slice, k, 0xA0, 0xB1, 0xC2, &mut exp,
                        )
                    };
                    let mut act = vec![0xEEu8; k];
                    let got = if invert {
                        crate::simd::merge_cst_cstcst::<true>(
                            &bm_p, c_slice, k, 0xA0, 0xB1, 0xC2, &mut act,
                        )
                    } else {
                        crate::simd::merge_cst_cstcst::<false>(
                            &bm_p, c_slice, k, 0xA0, 0xB1, 0xC2, &mut act,
                        )
                    };
                    assert_eq!(
                        got, exp_c_bit,
                        "merge_cst_cstcst c_bit k={k} invert={invert}"
                    );
                    assert_eq!(act, exp, "merge_cst_cstcst out k={k} invert={invert}");
                }
            }
        }

        // 3. `partition_ranks_in_place_for_children` across all `(need_left, need_right)` modes
        for len in [
            0usize, 1, 7, 8, 15, 16, 31, 63, 64, 65, 127, 128, 191, 256, 300,
        ] {
            let ranks: Vec<u8> = (0..len).map(|_| rng.random::<u8>()).collect();
            let pivot = 128u8;
            let nbytes = len.div_ceil(8);
            let mut exp_bm = vec![0u8; nbytes];
            let mut exp_l = vec![0u8; len + crate::simd::PARTITION_SLACK];
            let mut exp_r = vec![0u8; len + crate::simd::PARTITION_SLACK];
            let exp_rc = crate::simd::test_only::partition_ranks_scalar(
                &ranks,
                pivot,
                &mut exp_bm,
                &mut exp_l,
                &mut exp_r,
            );
            let exp_lc = len - exp_rc;
            for (need_left, need_right) in
                [(false, false), (false, true), (true, false), (true, true)]
            {
                let mut buf = vec![0u8; len + crate::simd::PARTITION_SLACK];
                buf[..len].copy_from_slice(&ranks);
                let mut right_out = vec![0u8; len + crate::simd::PARTITION_SLACK];
                let mut bm = vec![0xFFu8; nbytes];
                let rc = crate::simd::partition_ranks_in_place_for_children(
                    &mut buf,
                    len,
                    pivot,
                    &mut bm,
                    &mut right_out,
                    need_left,
                    need_right,
                );
                assert_eq!(rc, exp_rc, "in-place partition rc len={len}");
                assert_eq!(bm, exp_bm, "in-place partition bm len={len}");
                if need_left {
                    assert_eq!(&buf[..exp_lc], &exp_l[..exp_lc], "left len={len}");
                }
                if need_right {
                    assert_eq!(&right_out[..exp_rc], &exp_r[..exp_rc], "right len={len}");
                }
            }
        }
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
