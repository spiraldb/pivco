// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use alloc::vec;
use alloc::vec::Vec;

use crate::pp_v3::pack::{
    merge_cst_cst, merge_cst_cst_scalar, merge_cst_side, merge_cst_side_scalar, merge_vec_vec,
    merge_vec_vec_scalar, pack_classes_bp, pack_flat_codes, popcount_bits, popcount_bits_scalar,
    split_syms, split_syms_scalar, unpack_classes_bp, unpack_classes_bp_scalar, unpack_flat,
    unpack_flat_scalar, widen_u8_to_u32, widen_u8_to_u32_scalar,
};
use crate::pp_v3::{
    BLOCK_LEN, PivcoPpBytes, PivcoPpConfig, PivcoPpU32, PpDecodeWorkspace, decode_bytes,
    decode_bytes_into, decode_u32, decode_u32_into, encode_bytes, encode_bytes_with_config,
    encode_u32, encode_u32_with_config,
};

fn lcg(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

fn verify_bytes_roundtrip(data: &[u8], config: PivcoPpConfig) -> PivcoPpBytes {
    let enc = encode_bytes_with_config(data, config);
    assert_eq!(enc.len(), data.len());
    assert_eq!(enc.is_empty(), data.is_empty());

    let wire = enc.to_bytes().expect("to_bytes");
    let parsed = PivcoPpBytes::from_bytes(&wire).expect("valid PV3B wire");
    assert_eq!(parsed.len(), data.len());
    assert_eq!(parsed.is_empty(), data.is_empty());

    let decoded = decode_bytes(&parsed);
    assert_eq!(decoded, data);

    let mut into_buf = vec![0u8; data.len()];
    decode_bytes_into(&parsed, &mut into_buf).expect("decode_bytes_into");
    assert_eq!(into_buf, data);

    if data.is_empty() {
        assert!(parsed.get(0).is_err());
    } else {
        let step = (data.len() / 257).max(1);
        let mut idx = 0usize;
        while idx < data.len() {
            assert_eq!(parsed.get(idx).unwrap(), data[idx], "get mismatch at {idx}");
            idx += step;
        }
        for &boundary in &[
            0,
            1,
            14,
            15,
            16,
            63,
            64,
            1023,
            1024,
            BLOCK_LEN.saturating_sub(1),
            BLOCK_LEN,
            data.len() - 1,
        ] {
            if boundary < data.len() {
                assert_eq!(
                    parsed.get(boundary).unwrap(),
                    data[boundary],
                    "boundary get mismatch at {boundary}"
                );
            }
        }
        assert!(parsed.get(data.len()).is_err());
    }
    parsed
}

fn verify_u32_roundtrip(data: &[u32], config: PivcoPpConfig) -> PivcoPpU32 {
    let enc = encode_u32_with_config(data, config);
    assert_eq!(enc.len(), data.len());
    assert_eq!(enc.is_empty(), data.is_empty());

    let wire = enc.to_bytes().expect("to_bytes");
    let parsed = PivcoPpU32::from_bytes(&wire).expect("valid PV3I wire");
    assert_eq!(parsed.len(), data.len());
    assert_eq!(parsed.is_empty(), data.is_empty());

    let decoded = decode_u32(&parsed);
    assert_eq!(decoded, data);

    let mut into_buf = vec![0u32; data.len()];
    decode_u32_into(&parsed, &mut into_buf).expect("decode_u32_into");
    assert_eq!(into_buf, data);

    if data.is_empty() {
        assert!(parsed.get(0).is_err());
    } else {
        let step = (data.len() / 257).max(1);
        let mut idx = 0usize;
        while idx < data.len() {
            assert_eq!(parsed.get(idx).unwrap(), data[idx], "get mismatch at {idx}");
            idx += step;
        }
        for &boundary in &[
            0,
            1,
            14,
            15,
            16,
            63,
            64,
            1023,
            1024,
            BLOCK_LEN.saturating_sub(1),
            BLOCK_LEN,
            data.len() - 1,
        ] {
            if boundary < data.len() {
                assert_eq!(
                    parsed.get(boundary).unwrap(),
                    data[boundary],
                    "boundary get mismatch at {boundary}"
                );
            }
        }
        assert!(parsed.get(data.len()).is_err());
    }
    parsed
}

#[test]
fn edge_cases_empty_singleton_constant() {
    let cfg = PivcoPpConfig::default();

    verify_bytes_roundtrip(&[], cfg);
    verify_u32_roundtrip(&[], cfg);

    verify_bytes_roundtrip(&[0x42], cfg);
    verify_u32_roundtrip(&[u32::MAX], cfg);
    verify_u32_roundtrip(&[0], cfg);

    let const_max = vec![u32::MAX; 5_000];
    verify_u32_roundtrip(&const_max, cfg);

    let const_u8 = vec![0xA5u8; 20_000];
    verify_bytes_roundtrip(&const_u8, cfg);

    let enc_b = encode_bytes(&[1, 2, 3, 4]);
    let mut small_b = [0u8; 3];
    assert!(decode_bytes_into(&enc_b, &mut small_b).is_err());
    let mut big_b = [0u8; 5];
    assert!(decode_bytes_into(&enc_b, &mut big_b).is_err());

    let enc_u = encode_u32(&[1, 2, 3, 4]);
    let mut small_u = [0u32; 3];
    assert!(decode_u32_into(&enc_u, &mut small_u).is_err());
    let mut big_u = [0u32; 5];
    assert!(decode_u32_into(&enc_u, &mut big_u).is_err());
}

#[test]
fn bytes_distributions_roundtrip_and_order1() {
    let mut state = 0x1234_5678_9ABC_DEF0u64;

    // Skewed (mostly 0/1 with rare tail symbols)
    let mut skewed = Vec::with_capacity(18_000);
    for _ in 0..18_000 {
        let r = lcg(&mut state) >> 48;
        let sym = if r < 55_000 {
            0u8
        } else if r < 62_000 {
            1u8
        } else {
            (r & 0xFF) as u8
        };
        skewed.push(sym);
    }
    verify_bytes_roundtrip(&skewed, PivcoPpConfig::default());
    verify_bytes_roundtrip(&skewed, PivcoPpConfig::order0_only());

    // Uniform 256-symbol stream (triggers Flat(D=6) collapsing)
    let mut uniform = Vec::with_capacity(17_000);
    for _ in 0..17_000 {
        uniform.push((lcg(&mut state) >> 56) as u8);
    }
    verify_bytes_roundtrip(&uniform, PivcoPpConfig::default());

    // Bursty correlated runs (triggers Order-1 root splitting)
    let mut bursty = Vec::with_capacity(16_384);
    for i in 0..16_384usize {
        if (i / 64).is_multiple_of(2) {
            bursty.push((i % 4) as u8);
        } else {
            bursty.push((120 + (i % 7)) as u8);
        }
    }
    let parsed_o1 = verify_bytes_roundtrip(&bursty, PivcoPpConfig::default());
    assert!(
        parsed_o1.order1_blocks() > 0,
        "expected bursty stream to use Order-1 root"
    );
    let parsed_o0 = verify_bytes_roundtrip(&bursty, PivcoPpConfig::order0_only());
    assert_eq!(parsed_o0.order1_blocks(), 0);
}

#[test]
fn u32_distributions_and_boundary_values() {
    let mut state = 0xDEAD_BEEF_CAFE_BABEu64;

    // Direct u8 fast path
    let small: Vec<u32> = (0..10_000).map(|i| (i % 200) as u32).collect();
    let parsed_small = verify_u32_roundtrip(&small, PivcoPpConfig::default());
    assert!(parsed_small.is_direct_u8());

    // Mixed u32::MAX + pow2 boundary values across multiple blocks
    let mut edge_u32: Vec<u32> = vec![
        0,
        1,
        2,
        15,
        16,
        17,
        19,
        20,
        255,
        256,
        65_535,
        65_536,
        (1 << 24) - 1,
        1 << 24,
        (1 << 31) - 1,
        1 << 31,
        u32::MAX - 1,
        u32::MAX,
    ];
    while edge_u32.len() < 17_000 {
        let r = lcg(&mut state);
        let val = if (edge_u32.len() % 32) < 20 {
            u32::MAX
        } else {
            match r & 7 {
                0 => 0,
                1 => u32::MAX,
                2 => u32::MAX - 1,
                3 => (r >> 32) as u32,
                _ => ((r >> 48) as u32) & 0xFF,
            }
        };
        edge_u32.push(val);
    }
    let parsed_edge = verify_u32_roundtrip(&edge_u32, PivcoPpConfig::default());
    assert!(!parsed_edge.is_direct_u8());
    verify_u32_roundtrip(&edge_u32, PivcoPpConfig::order0_only());

    // Uniform full-range u32
    let uniform_u32: Vec<u32> = (0..10_000)
        .map(|_| (lcg(&mut state) >> 32) as u32)
        .collect();
    verify_u32_roundtrip(&uniform_u32, PivcoPpConfig::default());
}

#[test]
fn pack_kernels_match_scalar() {
    let mut state = 0x51C0_CAFE_1234_5678u64;

    // 1. popcount_bits
    let bm: Vec<u8> = (0..128).map(|_| (lcg(&mut state) >> 56) as u8).collect();
    for k in [0, 1, 7, 8, 15, 63, 64, 127, 128, 511, 512, 1023, 1024] {
        assert_eq!(popcount_bits(&bm, k), popcount_bits_scalar(&bm, k));
    }

    // 2. split_syms
    let mut sym_code_aligned = [0u16; 256];
    for (s, slot) in sym_code_aligned.iter_mut().enumerate() {
        *slot = ((s as u16).wrapping_mul(257)) ^ 0xA55A;
    }
    let syms: Vec<u8> = (0..333).map(|_| (lcg(&mut state) >> 56) as u8).collect();
    let mut l_fast = vec![0u8; syms.len() + 16];
    let mut r_fast = vec![0u8; syms.len() + 16];
    let mut bm_fast = vec![0u64; syms.len().div_ceil(64)];
    let mut l_sc = vec![0u8; syms.len() + 16];
    let mut r_sc = vec![0u8; syms.len() + 16];
    let mut bm_sc = vec![0u64; syms.len().div_ceil(64)];
    let (lc1, rc1) = split_syms(
        &syms,
        &sym_code_aligned,
        15,
        &mut l_fast,
        &mut r_fast,
        &mut bm_fast,
    );
    let (lc2, rc2) = split_syms_scalar(
        &syms,
        &sym_code_aligned,
        15,
        &mut l_sc,
        &mut r_sc,
        &mut bm_sc,
    );
    assert_eq!((lc1, rc1), (lc2, rc2));
    assert_eq!(&l_fast[..lc1], &l_sc[..lc2]);
    assert_eq!(&r_fast[..rc1], &r_sc[..rc2]);
    assert_eq!(bm_fast, bm_sc);

    // 3. merge_vec_vec, merge_cst_side, merge_cst_cst
    let k = 275usize;
    let bm_merge: Vec<u8> = (0..k.div_ceil(8))
        .map(|_| (lcg(&mut state) >> 56) as u8)
        .collect();
    let ones = popcount_bits_scalar(&bm_merge, k);
    let zeros = k - ones;
    let mut left_v: Vec<u8> = (0..zeros + 64).map(|i| (i & 0xFF) as u8).collect();
    let mut right_v: Vec<u8> = (0..ones + 64).map(|i| ((i * 3 + 1) & 0xFF) as u8).collect();
    left_v.resize(zeros + 64, 0);
    right_v.resize(ones + 64, 0);

    let mut out_fast = vec![0u8; k];
    let mut out_sc = vec![0u8; k];
    merge_vec_vec(
        &bm_merge,
        k,
        &left_v,
        left_v.len(),
        &right_v,
        right_v.len(),
        &mut out_fast,
    );
    merge_vec_vec_scalar(&bm_merge, k, &left_v, &right_v, &mut out_sc);
    assert_eq!(out_fast, out_sc);

    merge_cst_side::<false>(&bm_merge, k, 0x77, &right_v, right_v.len(), &mut out_fast);
    merge_cst_side_scalar::<false>(&bm_merge, k, 0x77, &right_v, &mut out_sc);
    assert_eq!(out_fast, out_sc);

    merge_cst_side::<true>(&bm_merge, k, 0x88, &left_v, left_v.len(), &mut out_fast);
    merge_cst_side_scalar::<true>(&bm_merge, k, 0x88, &left_v, &mut out_sc);
    assert_eq!(out_fast, out_sc);

    merge_cst_cst(&bm_merge, k, 0x11, 0x22, &mut out_fast);
    merge_cst_cst_scalar(&bm_merge, k, 0x11, 0x22, &mut out_sc);
    assert_eq!(out_fast, out_sc);

    // 4. Flat pack/unpack D = 2..=6
    for depth in 2u8..=6u8 {
        let card = 1usize << depth;
        let mut c2s = [0u8; 64];
        let mut sym_code = [0u16; 256];
        for c in 0..card {
            let sym = ((c * 3 + 5) & 0xFF) as u8;
            c2s[c] = sym;
            sym_code[usize::from(sym)] = c as u16;
        }
        let n = 137usize;
        let input: Vec<u8> = (0..n).map(|i| c2s[(i * 7 + 3) % card]).collect();
        let mut packed = Vec::new();
        pack_flat_codes(depth, &input, &sym_code, &mut packed);
        let mut dec_fast = vec![0u8; n];
        let mut dec_sc = vec![0u8; n];
        unpack_flat(depth, n, &packed, &c2s, &mut dec_fast);
        unpack_flat_scalar(depth, n, &packed, &c2s, &mut dec_sc);
        assert_eq!(dec_fast, input);
        assert_eq!(dec_sc, input);
    }

    // 5. Class header pack/unpack w = 1..=4
    for w in 1u32..=4u32 {
        let max_v = (1u8 << w) - 1;
        let n = 149usize;
        let classes: Vec<u8> = (0..n).map(|i| ((i * 5 + 1) as u8) & max_v).collect();
        let mut packed = Vec::new();
        pack_classes_bp(w, &classes, &mut packed);
        let mut dec_fast = vec![0u8; n];
        let mut dec_sc = vec![0u8; n];
        unpack_classes_bp(w, &packed, n, &mut dec_fast);
        unpack_classes_bp_scalar(w, &packed, n, &mut dec_sc);
        assert_eq!(dec_fast, classes);
        assert_eq!(dec_sc, classes);
    }

    // 6. widen_u8_to_u32
    let mut w_fast = vec![0u32; syms.len()];
    let mut w_sc = vec![0u32; syms.len()];
    widen_u8_to_u32(&syms, &mut w_fast);
    widen_u8_to_u32_scalar(&syms, &mut w_sc);
    assert_eq!(w_fast, w_sc);
}

#[test]
fn corrupt_and_truncated_wire_fuzz() {
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut sample_bytes = Vec::with_capacity(10_000);
    for i in 0..10_000usize {
        if i < 5_000 {
            sample_bytes.push(if (i / 40).is_multiple_of(2) {
                (i % 4) as u8
            } else {
                (10 + (i % 7)) as u8
            });
        } else {
            sample_bytes.push((lcg(&mut state) >> 56) as u8);
        }
    }
    let bytes_wire = encode_bytes(&sample_bytes).to_bytes().expect("to_bytes");

    let mut sample_u32 = Vec::with_capacity(10_000);
    for i in 0..10_000usize {
        let r = lcg(&mut state);
        if (i % 32) < 20 {
            sample_u32.push(u32::MAX);
        } else {
            sample_u32.push((r >> 32) as u32);
        }
    }
    let ints_wire = encode_u32(&sample_u32).to_bytes().expect("to_bytes");

    // Truncation checks
    for k in 0..bytes_wire.len() {
        if k < 256 || k + 128 >= bytes_wire.len() || k % 13 == 0 {
            assert!(
                PivcoPpBytes::from_bytes(&bytes_wire[..k]).is_err(),
                "truncation {k}/{} unexpectedly succeeded for bytes",
                bytes_wire.len()
            );
        }
    }
    let mut extra_b = bytes_wire.clone();
    extra_b.push(0);
    assert!(PivcoPpBytes::from_bytes(&extra_b).is_err());

    for k in 0..ints_wire.len() {
        if k < 256 || k + 128 >= ints_wire.len() || k % 17 == 0 {
            assert!(
                PivcoPpU32::from_bytes(&ints_wire[..k]).is_err(),
                "truncation {k}/{} unexpectedly succeeded for ints",
                ints_wire.len()
            );
        }
    }
    let mut extra_i = ints_wire.clone();
    extra_i.push(0xFF);
    assert!(PivcoPpU32::from_bytes(&extra_i).is_err());

    // Header corruption checks
    for &(idx, val) in &[(0, b'X'), (4, 99), (5, 2), (5, 0), (5, 255)] {
        let mut mutated = bytes_wire.clone();
        mutated[idx] = val;
        assert!(PivcoPpBytes::from_bytes(&mutated).is_err());
    }
    for &(idx, val) in &[(0, b'Z'), (4, 2), (5, 2), (5, 0xFF)] {
        let mut mutated = ints_wire.clone();
        mutated[idx] = val;
        assert!(PivcoPpU32::from_bytes(&mutated).is_err());
    }

    // 1,000 mutated / random buffers for PV3B + 1,000 for PV3I
    let mut rng = 0xCAFE_BABE_DEAD_BEEFu64;
    let mut dec_ws = PpDecodeWorkspace::new();

    for iter in 0..1_000usize {
        let buf = if iter.is_multiple_of(5) {
            let sz = (lcg(&mut rng) as usize) % 256;
            (0..sz).map(|_| (lcg(&mut rng) >> 56) as u8).collect()
        } else {
            let mut b = bytes_wire.clone();
            let flips = 1 + ((lcg(&mut rng) as usize) % 4);
            for _ in 0..flips {
                let p = (lcg(&mut rng) as usize) % b.len();
                b[p] ^= 1u8 << ((lcg(&mut rng) & 7) as u8);
            }
            b
        };
        if let Ok(parsed) = PivcoPpBytes::from_bytes(&buf) {
            let mut out = vec![0u8; parsed.len()];
            parsed
                .decode_into_with_workspace(&mut out, &mut dec_ws)
                .expect("validated PV3B must decode");
            if !parsed.is_empty() {
                for &r in &[0, parsed.len() / 2, parsed.len() - 1] {
                    assert_eq!(parsed.get(r).unwrap(), out[r]);
                }
            }
        }
    }

    for iter in 0..1_000usize {
        let buf = if iter.is_multiple_of(5) {
            let sz = (lcg(&mut rng) as usize) % 256;
            (0..sz).map(|_| (lcg(&mut rng) >> 56) as u8).collect()
        } else {
            let mut b = ints_wire.clone();
            let flips = 1 + ((lcg(&mut rng) as usize) % 4);
            for _ in 0..flips {
                let p = (lcg(&mut rng) as usize) % b.len();
                b[p] ^= 1u8 << ((lcg(&mut rng) & 7) as u8);
            }
            b
        };
        if let Ok(parsed) = PivcoPpU32::from_bytes(&buf) {
            let mut out = vec![0u32; parsed.len()];
            parsed
                .decode_into_with_workspace(&mut out, &mut dec_ws)
                .expect("validated PV3I must decode");
            if !parsed.is_empty() {
                for &r in &[0, parsed.len() / 2, parsed.len() - 1] {
                    assert_eq!(parsed.get(r).unwrap(), out[r]);
                }
            }
        }
    }
}

#[test]
fn rejects_allocation_bomb_single_leaf_streams() {
    // 12-byte single-leaf PV3B with len = u32::MAX
    let mut bomb_b = Vec::new();
    bomb_b.extend_from_slice(b"PV3B");
    bomb_b.push(3); // version
    bomb_b.push(1); // RRR_VARIANT_ID_DUAL15
    bomb_b.extend_from_slice(&u32::MAX.to_le_bytes());
    bomb_b.push(0); // n_act - 1 = 0 (single leaf)
    bomb_b.push(0x42); // leaf symbol
    assert!(PivcoPpBytes::from_bytes(&bomb_b).is_err());

    // Direct-u8 PV3I wrapping the same single-leaf bomb
    let mut bomb_i = Vec::new();
    bomb_i.extend_from_slice(b"PV3I");
    bomb_i.push(3); // version
    bomb_i.push(1); // flags = direct_u8
    bomb_i.extend_from_slice(&u32::MAX.to_le_bytes());
    bomb_i.extend_from_slice(&(bomb_b.len() as u32).to_le_bytes());
    bomb_i.extend_from_slice(&bomb_b);
    assert!(PivcoPpU32::from_bytes(&bomb_i).is_err());
}

#[test]
fn rejects_truncated_pv3i_raw_bits() {
    // 1. Multi-block non-direct-u8 PV3I stream
    let mut vals = Vec::with_capacity(BLOCK_LEN + 256);
    for i in 0..(BLOCK_LEN + 256) {
        vals.push(if i % 3 == 0 {
            100_000 + (i as u32)
        } else {
            1_000_000 + (i as u32) * 7
        });
    }
    let wire = encode_u32(&vals).to_bytes().expect("to_bytes");
    assert!(PivcoPpU32::from_bytes(&wire).is_ok());

    let syms_wire_len = u32::from_le_bytes([wire[10], wire[11], wire[12], wire[13]]) as usize;
    let offsets_pos = 14 + syms_wire_len;
    let num_blocks = vals.len().div_ceil(BLOCK_LEN);
    assert_eq!(num_blocks, 2);
    let raw_len_pos = offsets_pos + num_blocks * 4;
    let raw_len = u32::from_le_bytes([
        wire[raw_len_pos],
        wire[raw_len_pos + 1],
        wire[raw_len_pos + 2],
        wire[raw_len_pos + 3],
    ]) as usize;
    assert!(raw_len > 16);

    // Case A: shrink raw_bits_len by 1 byte and drop the final byte
    let mut trunc_end = wire[..wire.len() - 1].to_vec();
    trunc_end[raw_len_pos..raw_len_pos + 4].copy_from_slice(&((raw_len - 1) as u32).to_le_bytes());
    assert!(
        PivcoPpU32::from_bytes(&trunc_end).is_err(),
        "truncated PV3I raw_bits tail must be rejected"
    );

    // Case B: shift block 1's raw offset earlier by 1 byte so block 0 is 1 byte short
    // while total raw_bits_len remains unchanged
    let mut shifted_blk = wire.clone();
    let blk1_off_pos = offsets_pos + 4;
    let blk1_off = u32::from_le_bytes([
        shifted_blk[blk1_off_pos],
        shifted_blk[blk1_off_pos + 1],
        shifted_blk[blk1_off_pos + 2],
        shifted_blk[blk1_off_pos + 3],
    ]);
    assert!(blk1_off > 1);
    shifted_blk[blk1_off_pos..blk1_off_pos + 4].copy_from_slice(&(blk1_off - 1).to_le_bytes());
    assert!(
        PivcoPpU32::from_bytes(&shifted_blk).is_err(),
        "shifted PV3I block raw_bits span must be rejected"
    );

    // 2. Single-leaf Pow2-Bin PV3I stream (all values share one symbol with ebits = 29)
    let single_leaf_vals = vec![u32::MAX; 100];
    let sl_wire = encode_u32(&single_leaf_vals).to_bytes().expect("to_bytes");
    let sl_syms_len =
        u32::from_le_bytes([sl_wire[10], sl_wire[11], sl_wire[12], sl_wire[13]]) as usize;
    let sl_raw_len_pos = 14 + sl_syms_len + 4;
    let sl_raw_len = u32::from_le_bytes([
        sl_wire[sl_raw_len_pos],
        sl_wire[sl_raw_len_pos + 1],
        sl_wire[sl_raw_len_pos + 2],
        sl_wire[sl_raw_len_pos + 3],
    ]) as usize;
    assert!(sl_raw_len > 1);
    let mut sl_trunc = sl_wire[..sl_wire.len() - 1].to_vec();
    sl_trunc[sl_raw_len_pos..sl_raw_len_pos + 4]
        .copy_from_slice(&((sl_raw_len - 1) as u32).to_le_bytes());
    assert!(
        PivcoPpU32::from_bytes(&sl_trunc).is_err(),
        "truncated single-leaf PV3I raw_bits must be rejected"
    );
}
