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
        // The arena decoder can leave at least `k + 16` readable bytes behind both sources.
        // Exercise that branch-free merge path too, including aliased sources at every tail.
        for slack in [MERGE_OVERREAD, 0, 2_048 + MERGE_OVERREAD] {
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
        // D=7 may replace symbol lookup with addition after checking the full table.
        // Exercise wrapping maps and maps whose endpoints match but interior does not,
        // including unaligned buffers, exact packed lengths, and the dispatch threshold.
        for base in [0u8, 36, 128, 223] {
            let mut table = [0u8; 256];
            for (i, slot) in table[..128].iter_mut().enumerate() {
                *slot = base.wrapping_add(i as u8);
            }
            for swapped in [false, true] {
                if swapped {
                    table.swap(63, 64);
                }
                for n in
                    (0..=160usize).chain([255, 256, 257, 511, 512, 513, 4097, 32767, 32768, 32769])
                {
                    let codes: Vec<u8> = (0..n).map(|i| ((i * 73 + 19) & 127) as u8).collect();
                    let mut packed = vec![0xA5];
                    pack_flat_codes_scalar(7, &codes, 0, &mut packed);
                    assert_eq!(packed.len(), 1 + (n * 7).div_ceil(8));
                    let mut actual = vec![0xA5; n + 2];
                    unpack_flat_codes(7, n, &packed[1..], &table, &mut actual[1..=n]);
                    let expected: Vec<u8> =
                        codes.iter().map(|&code| table[usize::from(code)]).collect();
                    assert_eq!(
                        actual[1..=n],
                        expected,
                        "D7 base={base}, swapped={swapped}, n={n}"
                    );
                    assert_eq!(actual[0], 0xA5);
                    assert_eq!(actual[n + 1], 0xA5);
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

        // Exercise fallback and SIMD dispatch with uniform runs, skewed bytes, and
        // full-alphabet random bytes, including tails around the ARM dispatch thresholds.
        for len in [
            4096usize, 4097, 4159, 8253, 20_000, 32767, 32768, 32831, 65535, 65536, 65599,
        ] {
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
        }

        // Large input (>= 16 KiB) with near-u64::MAX initial counts must saturate, never wrap/panic.
        let mut big_counts = [u64::MAX - 5; 256];
        let mut big_input = vec![42u8; 64 * 1024 + 13];
        big_input[64 * 1024 + 10] = 99;
        crate::accumulate_histogram(&big_input, &mut big_counts);
        assert_eq!(big_counts[42], u64::MAX);
        assert_eq!(big_counts[99], u64::MAX - 4);
        assert_eq!(big_counts[0], u64::MAX - 5);

        Ok(())
    })
}

#[test]
fn test_simd_byte_rans_encode_decode_roundtrip() -> Result<()> {
    use crate::bitmap_rans::BM_PROB_SCALE;
    use crate::bitmap_rans::BM_RANS_L;
    use crate::bitmap_rans::static_enc_dec_tables;

    // 1. Verify rounded Q31 multiplication matches exact integer division
    //    `s / freq` across all 16 static tables at small, interior and maximum quotient boundaries.
    for table_idx in 0..16usize {
        let (enc_soa, _) = static_enc_dec_tables(table_idx);
        for sym in 0..256usize {
            let freq = enc_soa.freq[sym];
            let x_max = enc_soa.x_max[sym];
            let slot = enc_soa.slots16[sym];
            let multiplier = i64::from(slot.mul32 as i32);
            let unsigned = enc_soa.slots16[0].mul32 & (1 << 31) != 0;
            assert_eq!(slot.mul32 & (1 << 31) != 0, unsigned);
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
            ]
            .into_iter()
            .chain(
                [2, 31, 1024, 65535, (1 << 20) - 2, (1 << 20) - 1]
                    .into_iter()
                    .flat_map(|k| [k * freq, (k + 1) * freq - 1]),
            ) {
                if s < x_max {
                    let mut product = ((i64::from(s) * multiplier + (1 << 30)) >> 31) as u32;
                    if unsigned {
                        product = product.wrapping_add(s.wrapping_mul(2));
                    }
                    let got = product >> rshift;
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
    with_each_simd_level(|| {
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
                    if encode_byte_rans_simd(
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
    })?;
    // 3. Compare the exact encoder states and word order with integer division. Equal four-byte
    //    groups exercise shared-slot loads; near-matches must use each lane's own slot. Include
    //    every symbol, unaligned input, masked tails and lengths around stripe boundaries.
    let lengths: Vec<usize> = (0..=65)
        .chain([127, 128, 129, 255, 256, 257, 1_023, 1_024, 1_025, 4_097])
        .collect();
    for table_idx in 0..16 {
        let (enc, _) = static_enc_dec_tables(table_idx);
        for &nbytes in &lengths {
            for pattern in 0..3 {
                let mut storage = vec![0u8; nbytes + 1];
                for (i, b) in storage[1..].iter_mut().enumerate() {
                    *b = match pattern {
                        0 => (i / 4) as u8,
                        1 => ((i / 4) as u8).wrapping_add(u8::from(i % 4 == 3)),
                        _ => 0,
                    };
                }
                let bm = &storage[1..];
                for flip in [0u8, 0xFF] {
                    for tail_mask in [1u8, 0x7F, 0xFF] {
                        let mut expected_states = [BM_RANS_L; 32];
                        let mut expected_words = vec![0x1234u16];
                        for i in (0..nbytes.div_ceil(32) * 32).rev() {
                            let sym = if i < nbytes {
                                let b = bm[i] ^ flip;
                                if i + 1 == nbytes { b & tail_mask } else { b }
                            } else {
                                0
                            } as usize;
                            let s = &mut expected_states[i % 32];
                            if *s >= enc.x_max[sym] {
                                expected_words.push(*s as u16);
                                *s >>= 16;
                            }
                            *s = (*s / enc.freq[sym]) * BM_PROB_SCALE
                                + enc.cumfreq[sym]
                                + *s % enc.freq[sym];
                        }
                        let mut states = [BM_RANS_L; 32];
                        let mut words = vec![0x1234u16];
                        if encode_byte_rans_simd(bm, flip, tail_mask, enc, &mut states, &mut words)
                        {
                            assert_eq!(
                                states, expected_states,
                                "table={table_idx} bytes={nbytes} pattern={pattern} flip={flip:#x} tail={tail_mask:#x}"
                            );
                            assert_eq!(
                                words, expected_words,
                                "table={table_idx} bytes={nbytes} pattern={pattern} flip={flip:#x} tail={tail_mask:#x}"
                            );
                        } else {
                            assert_eq!(states, [BM_RANS_L; 32]);
                            assert_eq!(words, [0x1234]);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn test_simd_byte_rans_decode_renormalization_boundaries() -> Result<()> {
    use crate::bitmap_rans::BM_RANS_L;
    use crate::bitmap_rans::static_enc_dec_tables;

    with_each_simd_level(|| {
        for table_idx in 0..16 {
            let (enc, table) = static_enc_dec_tables(table_idx);
            // Every possible number of consumed words, distributed across the eight groups.
            // Exact-size allocations also expose loads past the logical tail under ASan.
            for needed in 0..=32usize {
                for rotation in [0usize, 1, 3, 7, 15, 31] {
                    let mut initial = [0u32; 32];
                    let mut expected = [0u32; 32];
                    let words: Vec<[u8; 2]> = (0..needed)
                        .map(|i| (0x1234u16.wrapping_add(i as u16 * 257)).to_le_bytes())
                        .collect();
                    let mut symbols = [0u8; 32];
                    let mut pos = 0;
                    for lane in 0..32 {
                        let slot = ((lane * 61 + rotation * 37) & 2047) as u32;
                        let needs_word = (lane * 13 + rotation) % 32 < needed;
                        let state = if needs_word {
                            BM_RANS_L
                        } else {
                            BM_RANS_L << 11
                        } | slot;
                        let entry = table[slot as usize];
                        let mut next = (entry >> 19) * (state >> 11) + ((entry >> 8) & 2047);
                        assert_eq!(next < BM_RANS_L, needs_word);
                        if needs_word {
                            next = (next << 16) | u32::from(u16::from_le_bytes(words[pos]));
                            pos += 1;
                        }
                        initial[lane] = state;
                        expected[lane] = next;
                        symbols[lane] = entry as u8 ^ 0xFF;
                    }
                    assert_eq!(pos, needed);
                    for nbytes in [1usize, 15, 31, 32] {
                        let mut states = initial;
                        let mut out = vec![MaybeUninit::new(0xA7u8); nbytes + 2];
                        if let Some(read) = decode_byte_rans(
                            &mut states,
                            table,
                            &words,
                            0xFF,
                            BM_RANS_L,
                            &mut out[1..=nbytes],
                        ) {
                            assert_eq!(read?, needed);
                            assert_eq!(states, expected);
                            // SAFETY: Every element was initialized before decoding.
                            let bytes: Vec<u8> =
                                out.iter().map(|b| unsafe { b.assume_init() }).collect();
                            assert_eq!(&bytes[1..=nbytes], &symbols[..nbytes]);
                            assert_eq!((bytes[0], bytes[nbytes + 1]), (0xA7, 0xA7));
                        }
                    }
                    for cut in 0..needed {
                        let truncated = words[..cut].to_vec();
                        let mut states = initial;
                        let mut out = [MaybeUninit::uninit(); 32];
                        if let Some(read) =
                            decode_byte_rans(&mut states, table, &truncated, 0, BM_RANS_L, &mut out)
                        {
                            assert!(read.is_err(), "table={table_idx} needed={needed} cut={cut}");
                        }
                    }
                }
            }
            // Long zero runs and transitions between zero and nonzero symbols exercise empty
            // stripes after earlier stripes have consumed the final renormalization word.
            for nbytes in [33usize, 1_025, 16_385] {
                for pattern in 0..3 {
                    let input: Vec<u8> = (0..nbytes)
                        .map(|i| match pattern {
                            0 => 0,
                            1 => u8::from(i % 257 == 0),
                            _ => {
                                if i % 67 < 32 {
                                    0
                                } else {
                                    i as u8
                                }
                            }
                        })
                        .collect();
                    let mut states = [BM_RANS_L; 32];
                    let mut reversed = Vec::new();
                    if !encode_byte_rans_simd(&input, 0, 0xFF, enc, &mut states, &mut reversed) {
                        continue;
                    }
                    let words: Vec<[u8; 2]> =
                        reversed.iter().rev().map(|w| w.to_le_bytes()).collect();
                    let mut out = vec![MaybeUninit::uninit(); nbytes];
                    if let Some(read) =
                        decode_byte_rans(&mut states, table, &words, 0, BM_RANS_L, &mut out)
                    {
                        assert_eq!(read?, words.len());
                        assert_eq!(states, [BM_RANS_L; 32]);
                        // SAFETY: Successful decoding initializes the complete output slice.
                        let bytes: Vec<u8> =
                            out.iter().map(|b| unsafe { b.assume_init() }).collect();
                        assert_eq!(
                            bytes, input,
                            "table={table_idx} bytes={nbytes} pattern={pattern}"
                        );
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
            for len in [0usize, 1, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 145] {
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
                    &src,
                    &lut,
                    max_sym,
                    &mut act_checked
                ));
                assert_eq!(act_checked, exp);

                let mut act_bounded = vec![0u8; len];
                map_bytes_lut_bounded(&src, &lut, max_sym, &mut act_bounded);
                assert_eq!(act_bounded, exp);

                let mut act_unchecked = vec![0u8; len];
                map_bytes_lut_unchecked(&src, &lut, &mut act_unchecked);
                assert_eq!(act_unchecked, exp);

                for bad_pos in 0..len.min(66) {
                    let saved = src[bad_pos];
                    for &bad_byte in &[17u8, 93u8, max_sym.saturating_add(1).max(17)] {
                        if lut[usize::from(bad_byte)] != 0xFF {
                            continue;
                        }
                        src[bad_pos] = bad_byte;
                        assert!(
                            map_bytes_lut_checked(&src, &lut, max_sym, &mut act_checked),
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
            let act_cnt = pack_eq_bytes(&src, 0x42, &mut act_bm);
            assert_eq!(act_cnt, exp_cnt, "count mismatch at len={len}");
            assert_eq!(act_bm, exp_bm, "bitmap mismatch at len={len}");
        }

        Ok(())
    })
}

#[test]
fn test_bounded_lut_ascii_exceptions_and_fallback() -> Result<()> {
    with_each_simd_level(|| {
        let lut = core::array::from_fn(|i| (i * 131 + 197) as u8);
        // Cover the dispatch boundary, every vector tail, probe rejection, exact corrections,
        // and fallback after provisional stores. Source and destination are unaligned.
        for len in (1000usize..=1088).chain([0, 1, 15, 16, 63, 64, 2047, 4097, 16384]) {
            for max_sym in [128u8, 191, 255] {
                for pattern in 0..6 {
                    let mut storage = vec![0xCC; len + 3];
                    let src = &mut storage[3..];
                    for (i, b) in src.iter_mut().enumerate() {
                        let high = match pattern {
                            0 => false,
                            1 => i == len / 3,
                            2 => i % 1024 == 257,
                            3 => [129, 257, 385].contains(&i),
                            4 => (128..384).contains(&i),
                            _ => true,
                        };
                        *b = if high {
                            128 + ((i * 11) % (usize::from(max_sym) - 127)) as u8
                        } else {
                            ((i * 37 + 5) & 127) as u8
                        };
                    }
                    let mut output = vec![0x5A; len + 10];
                    crate::simd::map_bytes_lut_bounded(src, &lut, max_sym, &mut output[5..5 + len]);
                    for (i, &b) in src.iter().enumerate() {
                        assert_eq!(
                            output[5 + i],
                            lut[usize::from(b)],
                            "len={len}, max_sym={max_sym}, pattern={pattern}, i={i}"
                        );
                    }
                    assert_eq!(&output[..5], &[0x5A; 5]);
                    assert_eq!(&output[5 + len..], &[0x5A; 5]);
                }
            }
        }
        Ok(())
    })
}

#[test]
fn test_patch_unseen_counts_preserves_known_bins_and_counts_rare_symbols() -> Result<()> {
    with_each_simd_level(|| {
        for n in [0usize, 1, 15, 63, 64, 65, 1023, 1024, 1025, 4097] {
            let mut data = vec![17; n + 3];
            for i in (3..data.len()).step_by(71) {
                data[i] = ((i / 71) % 256) as u8;
            }
            let data = &data[3..];
            let mut counts = [0u64; 256];
            counts[17] = u64::MAX;
            let mut expected = counts;
            for &b in data {
                if b != 17 {
                    expected[usize::from(b)] += 1;
                }
            }
            let hits = crate::simd::patch_unseen_counts(data, &mut counts, usize::MAX);
            assert_eq!(hits, data.iter().filter(|&&b| b != 17).count());
            assert_eq!(counts, expected, "n={n}");
        }
        // Exercise every bit of all 32 membership bytes, with all other bins known. This
        // catches a missed high bit or a shift that lets an adjacent symbol affect counting.
        let data: Vec<u8> = (0..2054).map(|i| i as u8).collect();
        let data = &data[3..];
        for unseen in 0u8..=255 {
            let mut counts = [u64::MAX; 256];
            counts[usize::from(unseen)] = 0;
            #[expect(clippy::naive_bytecount, reason = "Scalar oracle for SIMD membership")]
            let expected = data.iter().filter(|&&b| b == unseen).count();
            let hits = crate::simd::patch_unseen_counts(data, &mut counts, usize::MAX);
            assert_eq!(hits, expected, "unseen={unseen}");
            for (b, &count) in counts.iter().enumerate() {
                assert_eq!(
                    count,
                    if b == usize::from(unseen) {
                        expected as u64
                    } else {
                        u64::MAX
                    }
                );
            }
        }
        let mut counts = [0; 256];
        counts[17] = 9;
        let hits = crate::simd::patch_unseen_counts(&[255; 4097], &mut counts, 7);
        assert!(hits > 7 && hits <= 4097);
        assert_eq!(counts[17], 9);
        assert_eq!(counts[255], hits as u64);
        Ok(())
    })
}

#[test]
fn test_three_leaf_constant_spans_and_truncated_child() -> Result<()> {
    with_each_simd_level(|| {
        for k in (0usize..=130).chain([191, 192, 193, 255, 256, 257, 1025, 16384]) {
            let nbytes = k.div_ceil(8);
            for pattern in 0..5 {
                for invert in [false, true] {
                    let mut storage = vec![0u8; nbytes + 1];
                    let bm = &mut storage[1..];
                    for i in 0..k {
                        let child = match pattern {
                            0 => false,
                            1 => (i / 64) % 2 == 1 && i % 3 == 0,
                            2 => (64..128).contains(&i),
                            3 => i % 257 == 129,
                            _ => true,
                        };
                        bm[i / 8] |= u8::from(child ^ invert) << (i % 8);
                    }
                    for child_len in [0, 1, 7, nbytes / 2, nbytes, nbytes + 4] {
                        let child: Vec<u8> =
                            (0..child_len).map(|i| (i * 37 + 0xA5) as u8).collect();
                        let mut expected = vec![0u8; k];
                        let mut actual = vec![0xEEu8; k + 6];
                        let (got, want) = if invert {
                            (
                                crate::simd::merge_cst_cstcst::<true>(
                                    bm,
                                    &child,
                                    k,
                                    10,
                                    20,
                                    30,
                                    &mut actual[3..3 + k],
                                ),
                                crate::simd::test_only::merge_cst_cstcst_scalar::<true>(
                                    bm,
                                    &child,
                                    k,
                                    10,
                                    20,
                                    30,
                                    &mut expected,
                                ),
                            )
                        } else {
                            (
                                crate::simd::merge_cst_cstcst::<false>(
                                    bm,
                                    &child,
                                    k,
                                    10,
                                    20,
                                    30,
                                    &mut actual[3..3 + k],
                                ),
                                crate::simd::test_only::merge_cst_cstcst_scalar::<false>(
                                    bm,
                                    &child,
                                    k,
                                    10,
                                    20,
                                    30,
                                    &mut expected,
                                ),
                            )
                        };
                        assert_eq!(got, want, "k={k} pattern={pattern} invert={invert}");
                        assert_eq!(&actual[3..3 + k], &expected);
                        assert_eq!(&actual[..3], &[0xEE; 3]);
                        assert_eq!(&actual[3 + k..], &[0xEE; 3]);
                    }
                }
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
fn test_simd_partition_leaf_bytes_matches_scalar() -> Result<()> {
    super::with_each_simd_level(|| {
        for leaf in 0..=255u8 {
            let lengths: &[usize] = if [0, 1, 10, 44, 127, 128, 254, 255].contains(&leaf) {
                &[
                    0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256,
                    257, 1023, 1024, 1025, 32767, 32768,
                ]
            } else {
                &[15, 16, 17, 127, 128, 129]
            };
            for &n in lengths {
                for pattern in 0..6 {
                    let input: Vec<_> = (0..n)
                        .map(|i| match pattern {
                            0 => leaf,
                            1 => leaf.wrapping_add(1),
                            2 if i % 23 != 0 => leaf,
                            3 if i % 23 == 0 => leaf,
                            4 if (i / 64) % 3 != 1 => leaf,
                            5 if (i / 64) % 3 == 1 => leaf,
                            _ => (i as u8).wrapping_mul(73).wrapping_add(19),
                        })
                        .collect();
                    let expected: Vec<_> = input.iter().copied().filter(|&b| b != leaf).collect();
                    let mut unaligned = vec![0xD3];
                    unaligned.extend_from_slice(&input);
                    unaligned.push(0xD3);
                    for right in [false, true] {
                        let bytes = n.div_ceil(8);
                        let mut bm = vec![0xA5; bytes + 4];
                        let mut out = vec![0xD3; n + crate::simd::PARTITION_SLACK + 6];
                        let cap = n + crate::simd::PARTITION_SLACK;
                        let count = crate::simd::partition_leaf_bytes(
                            &unaligned[1..=n],
                            leaf,
                            right,
                            &mut bm[2..2 + bytes],
                            &mut out[3..3 + cap],
                        );
                        let mut expected_bm = vec![0; bytes];
                        for (i, &b) in input.iter().enumerate() {
                            expected_bm[i >> 3] |= u8::from((b == leaf) == right) << (i & 7);
                        }
                        assert_eq!(
                            count,
                            if right {
                                n - expected.len()
                            } else {
                                expected.len()
                            }
                        );
                        assert_eq!(&bm[2..2 + bytes], expected_bm);
                        assert_eq!(&out[3..3 + expected.len()], expected);
                        assert_eq!(&bm[..2], &[0xA5; 2]);
                        assert_eq!(&bm[2 + bytes..], &[0xA5; 2]);
                        assert_eq!(&out[..3], &[0xD3; 3]);
                        assert_eq!(&out[3 + cap..], &[0xD3; 3]);
                        assert_eq!(&unaligned[1..=n], input);
                    }
                }
            }
        }
        Ok(())
    })
}

#[test]
fn test_leaf_root_frames_match_full_rank_mapping() -> Result<()> {
    use crate::JointEffort;
    use crate::simd::PARTITION_SLACK;
    use crate::tree::{ChildSpec, PivcoNode, PivcoTree, PivcoTreeMode};
    super::with_each_simd_level(|| {
        for alphabet in [
            [0u8, 1, 2, 3, 4],
            [3, 17, 44, 83, 126],
            [128, 190, 220, 254, 255],
        ] {
            for leaf_right in [false, true] {
                let leaf = alphabet[if leaf_right { 4 } else { 0 }];
                let mut counts = [0u64; 256];
                for &b in &alphabet {
                    counts[usize::from(b)] = 100;
                }
                counts[usize::from(leaf)] = 100_000;
                for flat in [false, true] {
                    let tree = PivcoTree::from_histogram_with_effort(
                        &counts,
                        PivcoTreeMode::OrderPreserving,
                        flat,
                        JointEffort::Plain,
                        true,
                        32768,
                    );
                    let child = match tree.nodes[0] {
                        PivcoNode::Internal {
                            left_child: ChildSpec::Leaf(sym),
                            right_child: ChildSpec::Node(child),
                            ..
                        } => {
                            assert_eq!(sym, leaf);
                            assert!(!leaf_right);
                            child
                        }
                        PivcoNode::Internal {
                            left_child: ChildSpec::Node(child),
                            right_child: ChildSpec::Leaf(sym),
                            ..
                        } => {
                            assert_eq!(sym, leaf);
                            assert!(leaf_right);
                            child
                        }
                        _ => unreachable!("dominant edge symbol must form the root leaf"),
                    };
                    for n in [
                        1usize, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257,
                        1024, 32767, 32768,
                    ] {
                        for pattern in 0..3 {
                            let input: Vec<_> = (0..n)
                                .map(|i| match pattern {
                                    0 => leaf,
                                    1 if i % 23 != 0 => leaf,
                                    _ => alphabet[i % alphabet.len()],
                                })
                                .collect();
                            for pha in [false, true] {
                                let cap = n + 12 * PARTITION_SLACK;
                                let mut ranks = vec![0; cap];
                                for (r, &b) in ranks.iter_mut().zip(&input) {
                                    *r = tree.sym_to_rank[usize::from(b)];
                                }
                                let mut bm = vec![0xA5; n.div_ceil(8)];
                                let mut alt = vec![0; cap];
                                let mut words = Vec::new();
                                let mut headers = Vec::new();
                                let mut expected = vec![0x12, 0x34, 0x56];
                                crate::codec::encode_block_ranks(
                                    &tree,
                                    &mut ranks,
                                    n,
                                    pha,
                                    &mut bm,
                                    &mut words,
                                    &mut alt,
                                    &mut headers,
                                    &mut expected,
                                )?;
                                let mut actual = vec![0x12, 0x34, 0x56];
                                bm.fill(0xA5);
                                ranks.fill(0xD3);
                                alt.fill(0xD3);
                                crate::codec::encode_leaf_root_trusted(
                                    &tree,
                                    &input,
                                    child,
                                    leaf,
                                    leaf_right,
                                    pha,
                                    &mut ranks,
                                    &mut bm,
                                    &mut words,
                                    &mut alt,
                                    &mut headers,
                                    &mut actual,
                                )?;
                                assert_eq!(
                                    actual, expected,
                                    "leaf={leaf} right={leaf_right} n={n} flat={flat} pha={pha}"
                                );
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
fn code_length_sum_matches_scalar_at_exact_allocations() -> Result<()> {
    with_each_simd_level(|| {
        let lens: [u8; 256] = core::array::from_fn(|i| ((i * 37 + 5) % 12) as u8);
        for len in [0usize, 1, 15, 16, 17, 255, 2047, 2048, 8191, 32768] {
            for offset in 0..32 {
                let input = (0..offset + len)
                    .map(|i| ((i * 73 + i / 127) % 256) as u8)
                    .collect::<Vec<_>>()
                    .into_boxed_slice();
                let src = &input[offset..];
                let expected = src
                    .iter()
                    .map(|&s| usize::from(lens[usize::from(s)]))
                    .sum::<usize>();
                assert_eq!(crate::simd::sum_byte_code_lengths(src, &lens), expected);
                assert_eq!(
                    crate::simd::sum_byte_code_lengths(src, &[11; 256]),
                    len * 11
                );
            }
        }
        Ok(())
    })
}
