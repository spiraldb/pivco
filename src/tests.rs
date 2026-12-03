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
use core::mem::MaybeUninit;

use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::BlockReader;
use crate::DecodeWorkspace;
use crate::MAX_SYMS;
use crate::PivcoOptions;
use crate::PivcoTree;
use crate::PivcoTreeMode;
use crate::RankPredicate;
use crate::Result;
use crate::Validity;
use crate::bitmap_rans::compute_bernoulli_freqs;
use crate::bitmap_rans::decode_static_byte_rans;
use crate::bitmap_rans::encode_static_byte_rans_into;
use crate::bitmap_rans::write_node_bitmap;
use crate::compute_tree_max_ebits;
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
use crate::simd::unpack_flat_wide_scalar;
use crate::wire::BitmapMarker;

fn decode_all_u64(reader: &BlockReader<'_>) -> Result<Vec<u64>> {
    let mut ws = DecodeWorkspace::for_tree(reader.tree, reader.block_values());
    let mut out = vec![MaybeUninit::<u64>::uninit(); reader.len];
    let bv = reader.block_values();
    let offset = usize::from(reader.offset);
    let total_end = offset + reader.len;
    let mut dst_pos = 0usize;
    for block_idx in 0..reader.num_blocks() {
        let block_abs_start = block_idx * bv;
        let in_block_start = if block_idx == 0 { offset } else { 0 };
        let in_block_end = (total_end - block_abs_start).min(bv);
        let n = in_block_end - in_block_start;
        reader.decode_range_into(
            block_idx,
            in_block_start,
            in_block_end,
            &mut ws,
            &mut out[dst_pos..dst_pos + n],
            |u| u,
        )?;
        dst_pos += n;
    }
    // SAFETY: every element of `out[..reader.len]` was initialized by `decode_range_into`.
    Ok(out
        .into_iter()
        .map(|v| unsafe { v.assume_init() })
        .collect())
}

fn headers_to_le_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn raw_words_to_le_bytes(words: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 8);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Runs `f` with every SIMD kernel level this machine has: on `x86_64`, once with AVX-512 (when
/// present) and once with it disabled, so the AVX2 kernels run too.
fn with_each_simd_level(f: impl Fn() -> Result<()>) -> Result<()> {
    f()?;
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        crate::simd::set_avx512_disabled_for_tests(true);
        let result = f();
        crate::simd::set_avx512_disabled_for_tests(false);
        result?;
    }
    Ok(())
}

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

fn fnv1a_128(bytes: &[u8]) -> u128 {
    let mut hash: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
    for &b in bytes {
        hash ^= u128::from(b);
        hash = hash.wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013b);
    }
    hash
}

#[test]
fn test_bernoulli_rans_tables_and_pinned_wire_bytes() -> Result<()> {
    const PINNED: [(u128, [u16; 4]); 16] = [
        (0x91d9_fa87_5923_30cb_b4cc_b39b_046d_c53d, [1779, 2, 1, 1]),
        (0xa7a1_cafc_913e_de26_ec8c_409f_f035_ac31, [1567, 29, 1, 1]),
        (0x582e_232d_e7eb_198f_f475_a3aa_9571_9ae4, [1379, 52, 1, 1]),
        (0x451f_14cf_22d0_d122_7ad6_4716_ee2e_7dbd, [1214, 73, 1, 1]),
        (0xd55c_229b_df34_4d0b_2706_8576_72ca_8f2f, [1063, 85, 1, 1]),
        (0x3f3e_b281_9d79_297b_eb45_c92f_cb65_17be, [927, 92, 1, 1]),
        (0x4c20_73fa_e00d_953c_0577_35a5_b508_7324, [808, 96, 1, 1]),
        (0xb785_5b15_4cc3_8970_83ed_ed82_5c27_d119, [702, 98, 1, 1]),
        (0xbea1_a964_4f30_bbbd_976b_e0cf_08fe_eddd, [608, 99, 1, 1]),
        (0x5648_cd72_d9df_a6d1_f72a_6e3e_6aab_7f77, [525, 96, 1, 1]),
        (0x4fbf_4d7b_1f77_74ec_973b_e434_c60c_1bae, [452, 93, 1, 1]),
        (0x3509_bf57_9813_da99_1ef0_ed5c_9815_52ea, [389, 89, 1, 1]),
        (0xcc3b_ad7d_c514_978e_66f8_9514_0de3_270a, [333, 85, 1, 1]),
        (0x6692_93c5_0712_d20d_da7f_42fb_fcfc_5d1c, [284, 79, 2, 1]),
        (0x8767_17d6_92ab_f4eb_514d_a378_a0c5_d9cd, [241, 74, 2, 1]),
        (0xdb06_a16e_14ab_542f_4bb8_7237_e2cf_8161, [205, 68, 2, 1]),
    ];

    for (table_idx, &(expected_hash, expected_samples)) in PINNED.iter().enumerate() {
        let freqs = compute_bernoulli_freqs((table_idx + 1) as u64);
        assert_eq!(freqs.iter().map(|&f| u32::from(f)).sum::<u32>(), 2048);
        let mut le_bytes = [0u8; 512];
        for (i, &f) in freqs.iter().enumerate() {
            le_bytes[i * 2..i * 2 + 2].copy_from_slice(&f.to_le_bytes());
        }
        assert_eq!(fnv1a_128(&le_bytes), expected_hash);
        assert_eq!(
            [freqs[0x00], freqs[0x01], freqs[0x0F], freqs[0xFF]],
            expected_samples
        );
    }

    let raw_vals: Vec<u32> = (0..128u32).map(|i| i & 1).collect();
    let mut all_const_vals = vec![0u32; 1024];
    all_const_vals.extend(core::iter::repeat_n(1u32, 1024));
    let mut sparse_one_vals = vec![0u32; 2048];
    for idx in [17usize, 503, 1029, 2001] {
        sparse_one_vals[idx] = 1;
    }
    let mut sparse_zero_vals = vec![1u32; 2048];
    for idx in [19usize, 509, 1031, 2003] {
        sparse_zero_vals[idx] = 0;
    }
    let mut rng = StdRng::seed_from_u64(0x91A5_0001);
    let rans_vals: Vec<u32> = (0..4096)
        .map(|_| u32::from(rng.random_range(0..100u32) < 10))
        .collect();

    let cases = [
        (
            "raw",
            raw_vals,
            10u8,
            BitmapMarker::Raw.to_byte(),
            8usize,
            0x9c9b_b7d2_9465_995b_e47d_da30_756f_9b19u128,
            20usize,
            0xc377_3c18_fb73_cb7b_e1fd_b982_5d9b_26bdu128,
        ),
        (
            "all_zero_one",
            all_const_vals,
            10,
            BitmapMarker::AllZero.to_byte(),
            12,
            0x0770_fc1a_976d_2f23_958e_3fae_44c4_b191,
            8,
            0x59c6_7af5_0465_9956_a33c_86e2_207a_66ee,
        ),
        (
            "sparse_one",
            sparse_one_vals,
            11,
            BitmapMarker::SparseOnes.to_byte(),
            8,
            0x9cd7_557a_f465_995b_e47d_da42_cc2f_26a1,
            12,
            0xf1a2_eeb7_a91b_a82d_199c_4315_f242_aa36,
        ),
        (
            "sparse_zero",
            sparse_zero_vals,
            11,
            BitmapMarker::SparseZeros.to_byte(),
            8,
            0x9cd7_557a_f465_995b_e47d_da42_cc2f_26a1,
            12,
            0x20b6_7ba9_6a53_d308_16fc_519b_94ab_817d,
        ),
        (
            "static_rans",
            rans_vals,
            12,
            0x86,
            8,
            0x9dc5_c791_a965_995b_e47d_da8c_2550_677e,
            364,
            0xc918_bd93_e68a_22db_c1f1_4cd8_488f_1207,
        ),
    ];

    for (name, vals, shift, marker, hdr_len, hdr_hash, pay_len, pay_hash) in cases {
        let enc = encode_primitive_slice(
            &vals,
            false,
            Validity::AllValid,
            PivcoOptions::pha().with_block_shift(shift),
        )?;
        let headers = headers_to_le_bytes(&enc.block_headers);
        let raw_bytes = raw_words_to_le_bytes(&enc.raw_bits);
        let payload = &enc.tree_payload;
        assert_eq!(payload[0], marker, "{name}: marker mismatch");
        if name == "all_zero_one" {
            assert_eq!(payload[4], BitmapMarker::AllOne.to_byte());
        }
        assert_eq!(headers.len(), hdr_len, "{name}: header len");
        assert_eq!(fnv1a_128(&headers), hdr_hash, "{name}: header hash");
        assert_eq!(payload.len(), pay_len, "{name}: payload len");
        assert_eq!(fnv1a_128(payload), pay_hash, "{name}: payload hash");

        let max_ebits = compute_tree_max_ebits(&enc.tree);
        let reader = BlockReader {
            tree: &enc.tree,
            headers_bytes: &headers,
            tree_payload: payload,
            raw_bits: &raw_bytes,
            tree_base_offset: 0,
            raw_base_word_offset: 0,
            block_shift: enc.block_shift,
            offset: 0,
            len: vals.len(),
            last_block_len: enc.last_block_len,
            has_extra_bits: max_ebits > 0,
            max_ebits,
        };
        let decoded: Vec<u32> = decode_all_u64(&reader)?
            .into_iter()
            .map(|u| u as u32)
            .collect();
        assert_eq!(decoded, vals, "{name}: roundtrip mismatch");
    }
    Ok(())
}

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

/// Encodes `bm` (`len` bits) as a byte-rANS payload: initial states, then words in read order.
fn byte_rans_payload(bm: &[u8], len: usize, xor_flip: bool, table_idx: usize) -> Vec<u8> {
    let mut words_rev = Vec::new();
    let states = encode_static_byte_rans_into(bm, len, xor_flip, table_idx, &mut words_rev);
    let mut payload: Vec<u8> = states.iter().flat_map(|s| s.to_le_bytes()).collect();
    payload.extend(words_rev.iter().rev().flat_map(|w| w.to_le_bytes()));
    payload
}

#[test]
fn test_byte_rans_decode_matches_across_simd_levels() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0xB17E_2A45);
    for (len, minor_pct, table_idx, xor_flip) in [
        (8usize, 10u32, 5usize, false),
        (257, 20, 12, true),
        (1000, 3, 1, false),
        (4096, 10, 6, false),
        (4096, 30, 15, true),
        (4093, 1, 0, false),
    ] {
        let bits: Vec<bool> = (0..len)
            .map(|_| (rng.random_range(0..100u32) < minor_pct) != xor_flip)
            .collect();
        let mut bm = vec![0u8; len.div_ceil(8)];
        for (i, _) in bits.iter().enumerate().filter(|&(_, &b)| b) {
            bm[i >> 3] |= 1 << (i & 7);
        }
        let payload = byte_rans_payload(&bm, len, xor_flip, table_idx);
        let mut truncated = payload.clone();
        truncated.truncate(payload.len() - 2);
        let mut corrupt = payload.clone();
        let mid = usize::midpoint(payload.len(), 128).min(payload.len() - 1);
        corrupt[mid] ^= 0x5A;

        let decode = |payload: &[u8]| -> Result<Vec<u8>> {
            let mut out = vec![MaybeUninit::uninit(); bm.len()];
            Ok(decode_static_byte_rans(payload, len, xor_flip, table_idx, &mut out)?.to_vec())
        };
        let simd = (
            decode(&payload)?,
            decode(&truncated).ok(),
            decode(&corrupt).ok(),
        );
        assert_eq!(simd.0, bm, "len={len}");
        assert!(simd.1.is_none(), "len={len}: truncated stream decoded");
        with_each_simd_level(|| {
            let level = (
                decode(&payload)?,
                decode(&truncated).ok(),
                decode(&corrupt).ok(),
            );
            assert_eq!(level, simd, "len={len}");
            Ok(())
        })?;
    }
    Ok(())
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
fn test_codec_roundtrip_nullable_point_access_and_spine_compare() -> Result<()> {
    with_each_simd_level(codec_roundtrip_nullable_point_access_and_spine_compare)
}

fn codec_roundtrip_nullable_point_access_and_spine_compare() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0xC0DE_C001);
    let len = 5_000usize;
    let values: Vec<u64> = (0..len)
        .map(|i| match i % 10 {
            0..=5 => 0,
            6..=7 => 1,
            8 => 2,
            _ => rng.random_range(3..5_000),
        })
        .collect();

    // Build an offset validity bitmask with a mix of set and unset runs.
    let bit_offset = 5usize;
    let mut mask_bytes = vec![0u8; (bit_offset + len).div_ceil(8)];
    let mut is_valid = vec![false; len];
    for (i, valid_slot) in is_valid.iter_mut().enumerate() {
        let valid = i % 7 != 0;
        *valid_slot = valid;
        if valid {
            let abs = bit_offset + i;
            mask_bytes[abs >> 3] |= 1u8 << (abs & 7);
        }
    }

    for opts in [
        PivcoOptions::ph(),
        PivcoOptions::pha(),
        PivcoOptions::op_pha(),
    ] {
        let enc = encode_primitive_slice(
            &values,
            false,
            Validity::Bitmask {
                bytes: &mask_bytes,
                bit_offset,
            },
            opts,
        )?;
        let headers = headers_to_le_bytes(&enc.block_headers);
        let raw_bytes = raw_words_to_le_bytes(&enc.raw_bits);
        let max_ebits = compute_tree_max_ebits(&enc.tree);
        let reader = BlockReader {
            tree: &enc.tree,
            headers_bytes: &headers,
            tree_payload: &enc.tree_payload,
            raw_bits: &raw_bytes,
            tree_base_offset: 0,
            raw_base_word_offset: 0,
            block_shift: enc.block_shift,
            offset: 0,
            len,
            last_block_len: enc.last_block_len,
            has_extra_bits: max_ebits > 0,
            max_ebits,
        };
        let decoded = decode_all_u64(&reader)?;
        let bv = reader.block_values();

        for i in 0..len {
            if is_valid[i] {
                assert_eq!(decoded[i], values[i], "decode mismatch at {i} for {opts:?}");
            }
            if i % 97 == 0 {
                let pt = reader.decode_value_at(i / bv, i % bv)?;
                assert_eq!(pt, decoded[i], "scalar_at mismatch at {i} for {opts:?}");
            }
        }

        // Verify spine predicate pushdown for `== 0`.
        let rank0 = enc.tree.sym_to_rank()[0];
        let eq0_bits = reader.evaluate_spine_predicate(RankPredicate::Eq(rank0), false)?;
        for (i, &dec) in decoded.iter().enumerate() {
            let bit = (eq0_bits[i >> 3] >> (i & 7)) & 1 != 0;
            assert_eq!(bit, dec == 0, "spine Eq(0) mismatch at {i} for {opts:?}");
        }
    }
    Ok(())
}

#[test]
fn test_byte_codec_all_256_symbols_and_predicates() -> Result<()> {
    // Exercise every single byte value `0..=255` across multiple blocks (including rank 255).
    let mut input = Vec::with_capacity(40_000);
    for i in 0..40_000usize {
        if i % 5 == 0 {
            input.push(255);
        } else if i % 7 == 0 {
            input.push(0);
        } else {
            input.push((i.wrapping_mul(37).wrapping_add(13) & 0xFF) as u8);
        }
    }

    for opts in [
        crate::ByteOptions::ph().with_block_size(4_096),
        crate::ByteOptions::pha().with_block_size(16_384),
        crate::ByteOptions::op_pha().with_block_size(crate::MAX_BYTE_BLOCK_SIZE),
    ] {
        let encoded = crate::EncodedBytes::encode(&input, opts)?;
        assert_eq!(encoded.tree().rank_to_sym().len(), crate::MAX_SYMBOLS);
        assert_eq!(encoded.len(), input.len());

        // Round-trip through binary container.
        let wire = encoded.to_bytes()?;
        let reloaded = crate::EncodedBytes::from_bytes(&wire)?;
        assert_eq!(reloaded, encoded);
        assert_eq!(reloaded.decode()?, input);

        // Point access across block boundaries.
        for idx in [
            0,
            1,
            4_095,
            4_096,
            16_383,
            16_384,
            32_767,
            32_768,
            input.len() - 1,
        ] {
            assert_eq!(reloaded.get(idx)?, input[idx], "get({idx}) mismatch");
        }

        // Cross-block range decode.
        assert_eq!(reloaded.decode_range(4_090, 16_390)?, &input[4_090..16_390]);
        assert_eq!(reloaded.decode_range(100, 100)?, Vec::<u8>::new());

        // Equality pushdown works in every mode, including for symbol 255 and symbol 0.
        for target in [0u8, 127, 255] {
            let eq_mask = reloaded.evaluate_predicate(crate::BytePredicate::Eq(target))?;
            let ne_mask = reloaded.evaluate_predicate(crate::BytePredicate::NotEq(target))?;
            for (i, &b) in input.iter().enumerate() {
                let eq_bit = (eq_mask[i >> 3] >> (i & 7)) & 1 != 0;
                let ne_bit = (ne_mask[i >> 3] >> (i & 7)) & 1 != 0;
                assert_eq!(eq_bit, b == target);
                assert_eq!(ne_bit, b != target);
            }
        }

        // Range pushdown works in OrderPreserving mode, and rejects non-OP trees cleanly.
        if reloaded.tree().is_order_preserving() {
            for target in [0u8, 1, 128, 254, 255] {
                for pred in [
                    crate::BytePredicate::Lt(target),
                    crate::BytePredicate::Lte(target),
                    crate::BytePredicate::Gt(target),
                    crate::BytePredicate::Gte(target),
                ] {
                    let mask = reloaded.evaluate_predicate(pred)?;
                    for (i, &b) in input.iter().enumerate() {
                        let bit = (mask[i >> 3] >> (i & 7)) & 1 != 0;
                        let expected = match pred {
                            crate::BytePredicate::Lt(v) => b < v,
                            crate::BytePredicate::Lte(v) => b <= v,
                            crate::BytePredicate::Gt(v) => b > v,
                            crate::BytePredicate::Gte(v) => b >= v,
                            crate::BytePredicate::Eq(_) | crate::BytePredicate::NotEq(_) => {
                                unreachable!()
                            }
                        };
                        assert_eq!(bit, expected, "pred {pred:?} mismatch at {i}");
                    }
                }
            }
        } else {
            assert!(
                reloaded
                    .evaluate_predicate(crate::BytePredicate::Lt(128))
                    .is_err()
            );
        }
    }

    // Verify `from_code_lens` reconstructs the exact same Huffman tree from `code_lens()`.
    let counts = crate::histogram(&input);
    let tree = PivcoTree::from_histogram(&counts, PivcoTreeMode::Huffman, true);
    let lens = tree.code_lens();
    let rebuilt = PivcoTree::from_code_lens(&lens, true)?;
    assert_eq!(rebuilt, tree);
    Ok(())
}

#[test]
fn test_compress_bytes_into_any_offset_roundtrips() -> Result<()> {
    // The container is written in place after the header, tree and offsets, so PHA's aligned
    // sparse and rANS bitmaps must align to the block, not to the output buffer.
    let mut rng = StdRng::seed_from_u64(0x0069_6e70_6c61_6365);
    let input: Vec<u8> = (0..100_000)
        .map(|i| match rng.random_range(0..100) {
            0 => rng.random(),
            1..=3 => b'x',
            _ => b"ab"[i % 2],
        })
        .collect();
    let mut encoder = crate::ByteEncoder::new();
    for prefix in 0..4 {
        for opts in [crate::ByteOptions::ph(), crate::ByteOptions::pha()] {
            let mut out = vec![0xA5u8; prefix];
            encoder.compress_into(&input, opts, &mut out)?;
            assert_eq!(&out[..prefix], &vec![0xA5u8; prefix][..]);
            assert_eq!(crate::decompress_bytes(&out[prefix..])?, input);
            assert_eq!(out[prefix..], crate::compress_bytes(&input, opts)?[..]);
        }
    }
    Ok(())
}

#[test]
fn test_byte_rans_encode_is_identical_at_every_simd_level() {
    let mut rng = StdRng::seed_from_u64(0x7261_6e73);
    let mut cases = Vec::new();
    for len in [1usize, 7, 8, 9, 255, 256, 257, 1000, 4096, 32_768] {
        for density in [2u32, 10, 30] {
            let nbytes = len.div_ceil(8);
            let bm: Vec<u8> = (0..nbytes)
                .map(|_| {
                    (0..8).fold(0u8, |b, i| {
                        b | (u8::from(rng.random_range(0..100) < density) << i)
                    })
                })
                .collect();
            for xor_flip in [false, true] {
                for table_idx in [0usize, 5, 15] {
                    cases.push((bm.clone(), len, xor_flip, table_idx));
                }
            }
        }
    }
    let run = || {
        cases
            .iter()
            .map(|(bm, len, xor_flip, table_idx)| {
                let mut words = Vec::new();
                let states =
                    encode_static_byte_rans_into(bm, *len, *xor_flip, *table_idx, &mut words);
                (states, words)
            })
            .collect::<Vec<_>>()
    };
    let simd = run();
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        crate::simd::set_avx512_disabled_for_tests(true);
        let scalar = run();
        crate::simd::set_avx512_disabled_for_tests(false);
        assert!(simd == scalar, "SIMD and scalar byte-rANS encoders differ");
    }
    // The encoder must actually emit words for the comparison to cover renormalization.
    assert!(simd.iter().any(|(_, words)| words.len() > 64));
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

#[test]
fn test_decompress_bytes_into_matches_input_around_block_edges() -> Result<()> {
    // Blocks decode in place except when fewer than `MERGE_OVERREAD` bytes follow them, so
    // cover last blocks shorter, equal to and longer than the overread slack.
    let mut rng = StdRng::seed_from_u64(0x7a65_726f_636f_7079);
    let block_size = 1024;
    let mut decoder = crate::ByteDecoder::new();
    for len in [
        1,
        63,
        64,
        65,
        1024,
        1024 + 63,
        1024 + 64,
        3 * 1024 - 1,
        3 * 1024 + 200,
    ] {
        let input: Vec<u8> = (0..len).map(|_| rng.random_range(0..40u8) * 3).collect();
        for opts in [crate::ByteOptions::ph(), crate::ByteOptions::pha()] {
            let compressed = crate::compress_bytes(&input, opts.with_block_size(block_size))?;
            assert_eq!(crate::decompressed_len(&compressed)?, len);
            let mut out = vec![0xEEu8; len + 100];
            assert_eq!(decoder.decompress_into(&compressed, &mut out)?, len);
            assert_eq!(&out[..len], &input[..]);
            assert!(
                out[len..].iter().all(|&b| b == 0xEE),
                "wrote past the decoded length"
            );
            assert!(
                decoder
                    .decompress_into(&compressed, &mut out[..len - 1])
                    .is_err()
            );
            assert_eq!(crate::decompress_bytes(&compressed)?, input);
        }
    }
    Ok(())
}

#[test]
fn test_byte_codec_skewed_text_and_edge_cases() -> Result<()> {
    // 1. Empty, 1-byte, and constant streams.
    for sample in [vec![], vec![0xAB], vec![0x42; 10_000]] {
        let compressed = crate::compress_bytes(&sample, crate::ByteOptions::pha())?;
        assert_eq!(crate::decompress_bytes(&compressed)?, sample);
    }

    // 2. Heavily skewed `proba80`-like stream: PHA must break the 1-bit/symbol Huffman floor.
    let mut rng = StdRng::seed_from_u64(0x5049_5643_4F5F_4259);
    let mut skewed = Vec::with_capacity(32_768);
    for _ in 0..32_768 {
        let r: u32 = rng.random_range(0..100);
        if r < 85 {
            skewed.push(b'a');
        } else if r < 95 {
            skewed.push(b'b');
        } else {
            skewed.push(b'c' + (r % 5) as u8);
        }
    }
    let ph = crate::EncodedBytes::encode(&skewed, crate::ByteOptions::ph())?;
    let pha = crate::EncodedBytes::encode(&skewed, crate::ByteOptions::pha())?;
    assert_eq!(ph.decode()?, skewed);
    assert_eq!(pha.decode()?, skewed);
    assert!(
        pha.compressed_bytes() < ph.compressed_bytes(),
        "expected PHA ({}) < PH ({}) on skewed bytes",
        pha.compressed_bytes(),
        ph.compressed_bytes()
    );
    // PHA breaks 1.0 bit/byte (4,096 bytes for 32,768 symbols).
    assert!(pha.compressed_bytes() < skewed.len() / 8);

    // 3. Reusable ByteEncoder / ByteDecoder across multiple blocks of prose text.
    let prose =
        b"The quick brown fox jumps over the lazy dog. PIVCO-Huffman wavelet trees!\n".repeat(500);
    let counts = crate::histogram(&prose);
    let tree = PivcoTree::from_histogram(&counts, PivcoTreeMode::Huffman, true);
    let mut encoder = crate::ByteEncoder::new();
    let mut decoder = crate::ByteDecoder::for_tree(&tree, 4_096);
    let mut wire = Vec::new();
    let mut out = vec![0u8; 4_096];
    for chunk in prose.chunks(4_096) {
        wire.clear();
        encoder.encode_block(&tree, chunk, true, &mut wire)?;
        decoder.decode_block(&tree, &wire, chunk.len(), &mut out[..chunk.len()])?;
        assert_eq!(&out[..chunk.len()], chunk);
        assert_eq!(
            crate::decode_symbol_at(&tree, &wire, chunk.len(), 0)?,
            chunk[0]
        );
        assert_eq!(
            crate::decode_symbol_at(&tree, &wire, chunk.len(), chunk.len() - 1)?,
            chunk[chunk.len() - 1]
        );
    }

    // 4. Error handling: missing symbol in tree, invalid container bytes, estimator sanity.
    let small_tree = PivcoTree::single_symbol(b'x');
    wire.clear();
    assert!(
        encoder
            .encode_block(&small_tree, b"xy", true, &mut wire)
            .is_err()
    );
    assert!(crate::decompress_bytes(b"BAD!").is_err());
    let (est_bits, is_op) = crate::estimate_byte_compressed_bits(
        &counts,
        prose.len(),
        4_096,
        crate::ByteOptions::op_pha(),
    )?;
    assert!(is_op);
    assert!(est_bits > 0 && est_bits < prose.len() * 8);
    Ok(())
}

/// Small fixed input whose encodings are pinned byte for byte below.
const GOLDEN_VALUES: [u64; 14] = [2, 4, 2, 4, 3, 7, 6, 0, 5, 1, 5, 1, 8, 1];

fn reader_for<'a>(
    enc: &'a crate::EncodedPivcoBuffers,
    headers: &'a [u8],
    payload: &'a [u8],
) -> BlockReader<'a> {
    BlockReader {
        tree: &enc.tree,
        headers_bytes: headers,
        tree_payload: payload,
        raw_bits: &[],
        tree_base_offset: 0,
        raw_base_word_offset: 0,
        block_shift: enc.block_shift,
        offset: 0,
        len: GOLDEN_VALUES.len(),
        last_block_len: enc.last_block_len,
        has_extra_bits: false,
        max_ebits: 0,
    }
}

/// Options, tree bytes, block headers and payload of one pinned encoding.
type GoldenCase = (PivcoOptions, &'static [u8], [u32; 2], &'static [u8]);

/// Pins the integer wire format. If this fails, the change breaks existing data: keep the old
/// bytes decodable and add a new wire ID or feature bit instead of updating the expectations.
#[test]
fn test_wire_format_golden_bytes() -> Result<()> {
    let cases: [GoldenCase; 2] = [
        (
            PivcoOptions::ph().with_block_shift(10),
            &[
                0x01, 0x02, 0x02, 0x04, 0x05, 0x08, 0x01, 0x00, 0x01, 0x02, 0x00, 0x03, 0x06, 0x07,
            ],
            [0, 12],
            &[
                0x00, 0xf0, 0x2a, 0x02, 0x00, 0x44, 0x3a, 0x00, 0x0f, 0x2d, 0x00, 0x00,
            ],
        ),
        (
            PivcoOptions::op_pha().with_block_shift(10),
            &[
                0x01, 0x02, 0x00, 0x01, 0x02, 0x03, 0x01, 0x00, 0x04, 0x01, 0x00, 0x05, 0x01, 0x00,
                0x06, 0x01, 0x00, 0x07, 0x00, 0x08,
            ],
            [0, 16],
            &[
                0x00, 0x6a, 0x15, 0x02, 0x00, 0x3a, 0x15, 0x00, 0x7c, 0x00, 0x13, 0x00, 0x05, 0x00,
                0x02, 0x00,
            ],
        ),
    ];
    for (opts, tree, headers, payload) in cases {
        let enc = encode_primitive_slice(&GOLDEN_VALUES, false, Validity::AllValid, opts)?;
        assert_eq!(enc.features, crate::FormatFeatures::NONE, "{opts:?}");
        assert_eq!(enc.tree.to_bytes(), tree, "tree bytes for {opts:?}");
        assert_eq!(enc.block_headers, headers, "block headers for {opts:?}");
        assert_eq!(enc.tree_payload, payload, "payload for {opts:?}");
        assert_eq!(enc.raw_bits, [] as [u64; 0]);

        // The pinned bytes decode on their own, without the encoder's in-memory tree.
        let decoded_tree = PivcoTree::from_bytes_bounded(tree, MAX_SYMS)?;
        let headers = headers_to_le_bytes(&headers);
        let mut reader = reader_for(&enc, &headers, payload);
        reader.tree = &decoded_tree;
        assert_eq!(decode_all_u64(&reader)?, GOLDEN_VALUES);
    }
    Ok(())
}

/// Every unlisted opcode, marker, rANS variant and feature bit is reserved: a reader must reject
/// it rather than guess, so that later formats can claim it without old readers misdecoding.
#[test]
fn test_wire_format_rejects_reserved_values() -> Result<()> {
    use crate::FormatFeatures;

    assert_eq!(FormatFeatures::from_bits(0)?, FormatFeatures::NONE);
    assert_eq!(FormatFeatures::from_bits(1)?, FormatFeatures::SEGMENT_TREES);
    for bits in [2u64, 1 << 7, 1 << 63, u64::MAX] {
        assert!(
            FormatFeatures::from_bits(bits).is_err(),
            "feature bits {bits:#x}"
        );
    }

    for opcode in [0x09u8, 0x40, 0x7F, 0x80, 0xFF] {
        assert!(
            PivcoTree::from_bytes(&[opcode, 0, 0, 0, 0, 0, 0, 0]).is_err(),
            "tree opcode {opcode:#x}"
        );
    }

    // The root bitmap marker is the first payload byte; swap in reserved markers.
    let enc = encode_primitive_slice(
        &GOLDEN_VALUES,
        false,
        Validity::AllValid,
        PivcoOptions::ph().with_block_shift(10),
    )?;
    let headers = headers_to_le_bytes(&enc.block_headers);
    assert_eq!(enc.tree_payload[0], BitmapMarker::Raw.to_byte());
    for marker in [0x05u8, 0x10, 0x7F, 0x90, 0xA0, 0xB0, 0xFF] {
        let mut payload = enc.tree_payload.clone();
        payload[0] = marker;
        assert!(
            decode_all_u64(&reader_for(&enc, &headers, &payload)).is_err(),
            "bitmap marker {marker:#x}"
        );
    }

    let mut container = crate::compress_bytes(b"coconut papaya", crate::ByteOptions::ph())?;
    assert_eq!(crate::decompress_bytes(&container)?, b"coconut papaya");
    for flags in [0x01u8, 0x80] {
        container[5] = flags;
        assert!(
            crate::decompress_bytes(&container).is_err(),
            "container features {flags:#x}"
        );
    }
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
fn test_simd_pow2_values_match_scalar() -> Result<()> {
    with_each_simd_level(|| {
        simd_pow2_values_match_scalar();
        Ok(())
    })
}

fn simd_pow2_values_match_scalar() {
    let mut rng = StdRng::seed_from_u64(0x9_0002_B175);
    // Symbols `0..140` cover every raw width up to 57 bits; `0..76` every width up to 25, the
    // limit of the 32-bit-lane kernel; `0..56` every width up to 15, the one-pass kernel's.
    for (max_ebits, sym_end) in [(57u8, 140u8), (25, 76), (15, 56)] {
        for n in [
            0usize, 1, 3, 4, 5, 7, 8, 9, 31, 32, 33, 63, 64, 65, 255, 256, 257,
        ] {
            for start_bit in [0usize, 1, 7, 8, 63] {
                let syms: Vec<u8> = (0..n).map(|_| rng.random_range(0..sym_end)).collect();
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
                    *value = crate::pow2_bin::BASE_TABLE[usize::from(s)]
                        | ((word >> (bit_pos & 7)) & mask);
                    bit_pos += usize::from(eb);
                }

                let mut actual = vec![0u64; n];
                // SAFETY: symbols have at most `max_ebits` raw bits, `actual` holds `n` values, and
                // `raw` has 8 bytes of padding past the last field.
                let (done, end_bit) = unsafe {
                    crate::simd::reconstruct_pow2_values_prefix(
                        max_ebits,
                        &syms,
                        &raw,
                        start_bit,
                        &mut actual,
                    )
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
                    assert!(n - done < 16, "n={n} done={done}");
                }

                // The one-pass kernel writes every value through `map_out` and needs no padding.
                let unpadded = &raw[..bits.div_ceil(8)];
                let mut wide = vec![MaybeUninit::<u64>::uninit(); n];
                let mut narrow = vec![MaybeUninit::<u16>::uninit(); n];
                let wide_end = crate::simd::decode_pow2_values_into(
                    max_ebits,
                    &syms,
                    unpadded,
                    start_bit,
                    &mut wide,
                    |u| u,
                );
                let narrow_end = crate::simd::decode_pow2_values_into(
                    max_ebits,
                    &syms,
                    unpadded,
                    start_bit,
                    &mut narrow,
                    |u| u as u16,
                );
                assert_eq!(wide_end, narrow_end);
                if let Some(end) = wide_end {
                    assert_eq!(end, bits, "n={n} start_bit={start_bit}");
                    // SAFETY: the kernel wrote all `n` values.
                    let wide: Vec<u64> = wide.iter().map(|v| unsafe { v.assume_init() }).collect();
                    // SAFETY: as above.
                    let narrow: Vec<u16> =
                        narrow.iter().map(|v| unsafe { v.assume_init() }).collect();
                    assert_eq!(wide, expected, "n={n} start_bit={start_bit}");
                    let expected_narrow: Vec<u16> = expected.iter().map(|&v| v as u16).collect();
                    assert_eq!(narrow, expected_narrow, "n={n} start_bit={start_bit}");
                }
            }
        }
    }
}

/// Decodes sub-ranges that start and end mid-block, so the SIMD value path runs with a nonzero
/// starting bit offset and hands raw fields in each block's last 8 bytes to the scalar reader.
#[test]
fn test_decode_ranges_with_raw_bits() -> Result<()> {
    with_each_simd_level(decode_ranges_with_raw_bits)
}

fn decode_ranges_with_raw_bits() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x0DEC_0DE5);
    for (bits, block_shift) in [(16u32, 10u8), (31, 10), (56, 12), (63, 10)] {
        let len = 3_000usize;
        let values: Vec<u64> = (0..len)
            .map(|i| {
                // Runs of small values put several fields at the same offset near block ends.
                if i % 50 < 10 {
                    rng.random_range(0..32)
                } else {
                    rng.random_range(0..(1u64 << bits))
                }
            })
            .collect();
        let enc = encode_primitive_slice(
            &values,
            false,
            Validity::AllValid,
            PivcoOptions::pha().with_block_shift(block_shift),
        )?;
        let headers = headers_to_le_bytes(&enc.block_headers);
        let raw_bytes = raw_words_to_le_bytes(&enc.raw_bits);
        let max_ebits = compute_tree_max_ebits(&enc.tree);
        let reader = BlockReader {
            tree: &enc.tree,
            headers_bytes: &headers,
            tree_payload: &enc.tree_payload,
            raw_bits: &raw_bytes,
            tree_base_offset: 0,
            raw_base_word_offset: 0,
            block_shift: enc.block_shift,
            offset: 0,
            len,
            last_block_len: enc.last_block_len,
            has_extra_bits: max_ebits > 0,
            max_ebits,
        };
        let mut ws = DecodeWorkspace::for_tree(&enc.tree, reader.block_values());
        for block_idx in 0..reader.num_blocks() {
            let block_len = reader.block_len(block_idx);
            let block_start = block_idx * reader.block_values();
            for (start, end) in [
                (0, block_len),
                (1, block_len),
                (0, block_len - 3),
                (5, 6),
                (7, 300),
            ] {
                let end = end.min(block_len);
                let mut out = vec![MaybeUninit::<u64>::uninit(); end - start];
                reader.decode_range_into(block_idx, start, end, &mut ws, &mut out, |u| u)?;
                // SAFETY: `decode_range_into` initialized every element.
                let out: Vec<u64> = out
                    .into_iter()
                    .map(|v| unsafe { v.assume_init() })
                    .collect();
                assert_eq!(
                    out,
                    values[block_start + start..block_start + end],
                    "bits={bits} block={block_idx} range={start}..{end}"
                );
            }
        }
    }
    Ok(())
}

/// Blocks where only a few values have raw bits: every field sits near the end of a short raw
/// buffer, which used to send almost the whole block to the scalar reader. Decodes into `u16` to
/// cover narrowing output.
#[test]
fn test_decode_rare_raw_bits_into_narrow_output() -> Result<()> {
    with_each_simd_level(decode_rare_raw_bits_into_narrow_output)
}

fn decode_rare_raw_bits_into_narrow_output() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x5A7E_B175);
    let len = 10_000usize;
    let values: Vec<u64> = (0..len)
        .map(|i| {
            if i % 997 == 0 {
                rng.random_range(32..60_000)
            } else {
                rng.random_range(0..4)
            }
        })
        .collect();
    let enc = encode_primitive_slice(&values, false, Validity::AllValid, PivcoOptions::pha())?;
    let headers = headers_to_le_bytes(&enc.block_headers);
    let raw_bytes = raw_words_to_le_bytes(&enc.raw_bits);
    let max_ebits = compute_tree_max_ebits(&enc.tree);
    let reader = BlockReader {
        tree: &enc.tree,
        headers_bytes: &headers,
        tree_payload: &enc.tree_payload,
        raw_bits: &raw_bytes,
        tree_base_offset: 0,
        raw_base_word_offset: 0,
        block_shift: enc.block_shift,
        offset: 0,
        len,
        last_block_len: enc.last_block_len,
        has_extra_bits: max_ebits > 0,
        max_ebits,
    };
    let mut ws = DecodeWorkspace::for_tree(&enc.tree, reader.block_values());
    let mut out = vec![MaybeUninit::<u16>::uninit(); len];
    let mut pos = 0usize;
    for block_idx in 0..reader.num_blocks() {
        let n = reader.block_len(block_idx);
        reader.decode_range_into(block_idx, 0, n, &mut ws, &mut out[pos..pos + n], |u| {
            u as u16
        })?;
        pos += n;
    }
    // SAFETY: `decode_range_into` initialized every element.
    let out: Vec<u64> = out
        .into_iter()
        .map(|v| u64::from(unsafe { v.assume_init() }))
        .collect();
    assert_eq!(out, values);
    Ok(())
}

/// Clustered minority bits (whole `0xFF` bytes at ~10% density) cost far fewer bits under a
/// low-density table than under the table matching the bit density. The encoder must pick a table
/// no worse than the density-matched one.
#[test]
fn test_rans_table_choice_beats_density_table_on_clustered_bits() -> Result<()> {
    let len = 4096usize;
    let mut rng = StdRng::seed_from_u64(0x91A5_0002);
    let bm: Vec<u8> = (0..len / 8)
        .map(|_| {
            if rng.random_range(0..10u32) == 0 {
                0xFF
            } else {
                0
            }
        })
        .collect();
    let k_right: usize = bm.iter().map(|b| b.count_ones() as usize).sum();

    let mut words = Vec::new();
    let mut dst = Vec::new();
    write_node_bitmap(&bm, len, k_right, 0, true, &mut words, &mut dst, 0);
    let BitmapMarker::Rans { table, .. } = BitmapMarker::from_byte(dst[0])? else {
        panic!("expected a rANS bitmap");
    };
    let chosen = usize::from(table);

    let density_idx = ((k_right * 128 + len) / (2 * len))
        .saturating_sub(1)
        .min(15);
    let mut chosen_words = Vec::new();
    encode_static_byte_rans_into(&bm, len, false, chosen, &mut chosen_words);
    let mut density_words = Vec::new();
    encode_static_byte_rans_into(&bm, len, false, density_idx, &mut density_words);
    assert_ne!(chosen, density_idx);
    assert!(
        chosen_words.len() < density_words.len(),
        "chosen table {chosen} ({} words) should beat density table {density_idx} ({} words)",
        chosen_words.len(),
        density_words.len()
    );
    Ok(())
}

/// Block decode must round-trip every bitmap kind and tree shape, and must reject or tolerate
/// any corrupted payload without panicking.
#[test]
fn test_block_decode_roundtrips_and_survives_corruption() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x504C_414E);
    let mut samples: Vec<Vec<u8>> = Vec::new();
    // Uniform bytes (raw bitmaps, flat subtrees), a skewed alphabet (all-one/all-zero and sparse
    // bitmaps), long runs (rANS bitmaps), and odd lengths.
    samples.push((0..4_096).map(|_| rng.random::<u8>()).collect());
    samples.push(
        (0..4_096)
            .map(|_| match rng.random_range(0..1_000u32) {
                0..=979 => b'a',
                980..=995 => b'b',
                r => b'c' + (r % 4) as u8,
            })
            .collect(),
    );
    let mut runs = Vec::with_capacity(4_096);
    while runs.len() < 4_096 {
        let sym = rng.random_range(0..12u8);
        let len = rng.random_range(1..200usize);
        runs.extend(core::iter::repeat_n(sym, len));
    }
    runs.truncate(4_096);
    samples.push(runs);
    samples.push((0..1_001).map(|_| rng.random_range(0..3u8) * 7).collect());
    samples.push(vec![9]);

    with_each_simd_level(|| {
        let mut rng = StdRng::seed_from_u64(0xC0_22_09_7E);
        let modes = [PivcoTreeMode::Huffman, PivcoTreeMode::OrderPreserving];
        for (sample, mode) in samples.iter().flat_map(|s| modes.map(|m| (s, m))) {
            let tree = PivcoTree::from_histogram(&crate::histogram(sample), mode, true);
            let mut wire = Vec::new();
            crate::ByteEncoder::new().encode_block(&tree, sample, true, &mut wire)?;
            let mut decoder = crate::ByteDecoder::for_tree(&tree, sample.len());
            assert_eq!(
                decoder.decode_block_slice(&tree, &wire, sample.len())?,
                &sample[..]
            );

            for _ in 0..if wire.is_empty() { 0 } else { 200 } {
                let mut bad = wire.clone();
                match rng.random_range(0..3u32) {
                    0 => bad.truncate(rng.random_range(0..wire.len())),
                    1 => {
                        let at = rng.random_range(0..bad.len());
                        bad[at] ^= 1 << rng.random_range(0..8u32);
                    }
                    _ => {
                        let at = rng.random_range(0..bad.len());
                        bad[at] = rng.random();
                    }
                }
                // Either an error or some decoded block; never a panic or an out-of-bounds read.
                let _ = decoder.decode_block_slice(&tree, &bad, sample.len());
            }
            // The decoder still works after rejecting corrupt blocks.
            assert_eq!(
                decoder.decode_block_slice(&tree, &wire, sample.len())?,
                &sample[..]
            );
        }
        Ok(())
    })
}

/// Input whose 4-block segments have unrelated byte distributions, so most get a tree of their
/// own: text, a run of one byte, uniform noise, digits, then text again.
fn segmented_input(block_size: usize) -> Vec<u8> {
    let mut rng = StdRng::seed_from_u64(0x7365_676d);
    let seg = 4 * block_size;
    let mut input = Vec::new();
    input.extend((0..seg).map(|_| b"etaoin shrdlu"[rng.random_range(0..13)]));
    input.extend(core::iter::repeat_n(0u8, seg));
    input.extend((0..seg).map(|_| rng.random::<u8>()));
    input.extend((0..seg).map(|_| b'0' + rng.random_range(0..10u8)));
    input.extend((0..seg + 333).map(|_| b"etaoin shrdlu"[rng.random_range(0..13)]));
    input
}

#[test]
fn test_segment_trees_roundtrip_through_every_api() -> Result<()> {
    use crate::ByteOptions;
    use crate::BytePredicate;
    use crate::EncodedBytes;

    let block_size = 1024;
    let input = segmented_input(block_size);
    for opts in [ByteOptions::ph(), ByteOptions::pha()] {
        let opts = opts.with_block_size(block_size).with_segment_blocks(4);
        let enc = EncodedBytes::encode(&input, opts)?;
        assert!(enc.trees().len() > 2, "{} trees", enc.trees().len());

        let wire = crate::compress_bytes(&input, opts)?;
        assert_eq!(wire, enc.to_bytes()?);
        assert_eq!(crate::decompress_bytes(&wire)?, input);
        let enc = EncodedBytes::from_bytes(&wire)?;
        assert_eq!(enc.decode()?, input);

        // One decoder across a segmented stream, a single-tree stream and back.
        let single = crate::compress_bytes(&input, opts.with_segment_blocks(0))?;
        assert!(
            single.len() > wire.len(),
            "{} <= {}",
            single.len(),
            wire.len()
        );
        let mut decoder = crate::ByteDecoder::new();
        let mut out = vec![0u8; input.len()];
        for w in [&wire, &single, &wire] {
            assert_eq!(decoder.decompress_into(w, &mut out)?, input.len());
            assert_eq!(out, input);
        }

        for (start, end) in [
            (0, 1),
            (4000, 4200),
            (3 * 4096 - 7, 4 * 4096 + 9),
            (0, input.len()),
        ] {
            assert_eq!(enc.decode_range(start, end)?, input[start..end]);
        }
        for i in (0..input.len()).step_by(97) {
            assert_eq!(enc.get(i)?, input[i], "index {i}");
        }

        let ordered = enc.trees().iter().all(PivcoTree::is_order_preserving);
        let mut preds = vec![BytePredicate::Eq(0), BytePredicate::NotEq(b'e')];
        if ordered {
            preds.extend([BytePredicate::Lt(b'5'), BytePredicate::Gte(b'a')]);
        }
        for pred in preds {
            let bits = enc.evaluate_predicate(pred)?;
            let want: Vec<u8> = input
                .chunks(8)
                .map(|c| {
                    c.iter().enumerate().fold(0u8, |acc, (i, &b)| {
                        let hit = match pred {
                            BytePredicate::Eq(v) => b == v,
                            BytePredicate::NotEq(v) => b != v,
                            BytePredicate::Lt(v) => b < v,
                            BytePredicate::Gte(v) => b >= v,
                            _ => unreachable!(),
                        };
                        acc | (u8::from(hit) << i)
                    })
                })
                .collect();
            assert_eq!(bits, want, "{pred:?}");
        }
    }
    Ok(())
}

#[test]
fn test_segment_trees_reject_bad_tree_indices() -> Result<()> {
    let block_size = 1024;
    let input = segmented_input(block_size);
    let opts = crate::ByteOptions::ph()
        .with_block_size(block_size)
        .with_segment_blocks(4);
    let enc = crate::EncodedBytes::encode(&input, opts)?;
    let wire = enc.to_bytes()?;
    let num_trees = enc.trees().len();
    let num_blocks = enc.num_blocks();

    // The block tree indices sit just before the offsets.
    let offsets_start = wire.len() - enc.payload().len() - 4 * (num_blocks + 1);
    let last_index = offsets_start - 2;
    let mut bad = wire.clone();
    bad[last_index..offsets_start].copy_from_slice(&(num_trees as u16).to_le_bytes());
    assert!(crate::decompress_bytes(&bad).is_err());
    assert!(crate::EncodedBytes::from_bytes(&bad).is_err());

    // Without the feature bit, the tree section reads as offsets and fails validation.
    let mut bad = wire.clone();
    bad[5] = 0;
    assert!(crate::decompress_bytes(&bad).is_err());

    for cut in [crate::ContainerHeader::BYTES + 1, offsets_start - 1] {
        assert!(crate::decompress_bytes(&wire[..cut]).is_err(), "cut {cut}");
    }
    Ok(())
}
