// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use alloc::vec;
use alloc::vec::Vec;

use crate::tans4::{
    TABLE_SIZE, TansEncScratch, TansTable, decode_block, decode_stream, decode_stream_into,
    decoded_stream_len, encode_block, encode_stream,
};

#[test]
fn roundtrip_streaming_compact_and_table_reuse() {
    let mut enc_tbl = TansTable::new();
    let mut dec_tbl = TansTable::new();
    let mut scratch = TansEncScratch::new();
    let mut wire = Vec::new();
    let mut dec = Vec::new();

    let payloads: Vec<Vec<u8>> = vec![
        vec![],
        vec![42; 15],
        vec![7; 5000],
        // Small skewed stream (< 512 B) -> compact 6-byte framing (tag 4).
        (0..200).map(|i| u8::from(i % 6 == 0)).collect(),
        // Second similar small stream -> compact reuse (tag 5).
        (0..200).map(|i| u8::from((i + 1) % 6 == 0)).collect(),
        // Large skewed 25-symbol stream (>= 512 B) -> 4-independent-bitstream (tag 2).
        (0..50_000)
            .map(|i| ((i * 37 + (i >> 3)) % 25) as u8)
            .collect(),
        // Second similar large stream -> 4-stream table reuse (tag 3).
        (0..50_000)
            .map(|i| (((i + 13) * 37 + (i >> 3)) % 25) as u8)
            .collect(),
        // Full 256-symbol alphabet.
        (0..16_384).map(|i| (i & 0xFF) as u8).collect(),
    ];

    let mut saw_compact_fresh = false;
    let mut saw_compact_reuse = false;
    let mut saw_4way_reuse = false;

    for (idx, p) in payloads.iter().enumerate() {
        encode_stream(p, &mut enc_tbl, &mut scratch, &mut wire);
        assert_eq!(decoded_stream_len(&wire).unwrap(), p.len());
        match (idx, wire.first().copied()) {
            (3, Some(4)) => saw_compact_fresh = true,
            (4, Some(5)) => saw_compact_reuse = true,
            (6, Some(3)) => saw_4way_reuse = true,
            _ => {}
        }
        let n = decode_stream(&wire, &mut dec_tbl, &mut dec)
            .unwrap_or_else(|e| panic!("tans4 dec failed on {idx}: {e}"));
        assert_eq!(&dec[..n], p.as_slice(), "tans4 mismatch on {idx}");
    }
    assert!(
        saw_compact_fresh,
        "expected compact 6B fresh tag on payload 3"
    );
    assert!(
        saw_compact_reuse,
        "expected compact 6B reuse tag on payload 4"
    );
    assert!(saw_4way_reuse, "expected 4-way reuse tag on payload 6");
}

#[test]
fn roundtrip_hoisted_blocks_and_unseen_symbol_fallback() {
    let full: Vec<u8> = (0..65_536)
        .map(|i| {
            let x = (i * 2_654_435_761usize) >> 24;
            if x < 120 {
                0
            } else if x < 180 {
                1
            } else {
                (x % 32) as u8
            }
        })
        .collect();

    let mut enc_tbl = TansTable::new();
    assert!(enc_tbl.build_from_data(&full));

    let mut hdr = Vec::new();
    enc_tbl.write_header(&mut hdr);
    let mut dec_tbl = TansTable::new();
    let consumed = dec_tbl.read_header(&hdr).unwrap();
    assert_eq!(consumed, hdr.len());

    let mut scratch = TansEncScratch::new();
    let mut wire = Vec::new();
    let mut out = vec![0u8; 4096];

    // 256 B chunks exercise compact 6B hoisted framing (tag 5) with 0 embedded length bytes.
    for blk in full.chunks(256).take(16) {
        encode_block(blk, &enc_tbl, &mut scratch, &mut wire);
        assert_eq!(wire[0], 5, "expected compact hoisted tag 5 on 256 B block");
        decode_block(&wire, &dec_tbl, &mut out[..blk.len()]).unwrap();
        assert_eq!(&out[..blk.len()], blk);
    }

    // 4 KiB chunks exercise 4-independent-bitstream hoisted framing (tag 3).
    for blk in full.chunks(4096) {
        encode_block(blk, &enc_tbl, &mut scratch, &mut wire);
        assert_eq!(wire[0], 3, "expected 4-way hoisted tag 3 on 4 KiB block");
        decode_block(&wire, &dec_tbl, &mut out[..blk.len()]).unwrap();
        assert_eq!(&out[..blk.len()], blk);
    }

    // Unseen symbol (255 not in 0..32) must fall back to raw (tag 0) without panicking.
    let mut unseen = full[..256].to_vec();
    unseen[123] = 255;
    encode_block(&unseen, &enc_tbl, &mut scratch, &mut wire);
    assert_eq!(wire[0], 0, "expected raw fallback for unseen symbol");
    decode_block(&wire, &dec_tbl, &mut out[..256]).unwrap();
    assert_eq!(&out[..256], unseen.as_slice());

    // Empty and single-symbol blocks roundtrip cleanly.
    encode_block(&[], &enc_tbl, &mut scratch, &mut wire);
    decode_block(&wire, &dec_tbl, &mut []).unwrap();
    let rle = vec![9u8; 257];
    encode_block(&rle, &enc_tbl, &mut scratch, &mut wire);
    assert_eq!(wire, [1, 9]);
    decode_block(&wire, &dec_tbl, &mut out[..257]).unwrap();
    assert_eq!(&out[..257], rle.as_slice());
}

#[test]
fn rejects_corrupt_headers_and_streams() {
    let mut tbl = TansTable::new();
    let mut out = vec![0u8; 64];

    // Single-symbol count == TABLE_SIZE must be rejected (would underflow delta_nb_bits).
    let mut single = [0u16; 256];
    single[0] = TABLE_SIZE as u16;
    assert!(tbl.build_from_counts(single).is_err());

    // Duplicate symbol in header must be rejected.
    let dup_hdr = [2u8, 0, 0x80, 4, 0, 0x80, 4];
    assert!(tbl.read_header(&dup_hdr).is_err());

    // Non-canonical varint (high bit set, b1 == 0) must be rejected.
    let non_canon_hdr = [2u8, 0, 0x81, 0, 1, 0xFF, 7];
    assert!(tbl.read_header(&non_canon_hdr).is_err());

    // Zero count in header must be rejected.
    let zero_cnt_hdr = [2u8, 0, 0, 1, 0x80, 8];
    assert!(tbl.read_header(&zero_cnt_hdr).is_err());

    // Corrupt/truncated streams and undersized output buffer.
    assert!(decode_stream_into(&[], &mut tbl, &mut out).is_err());
    assert!(decode_stream_into(&[3, 10, 0, 0, 0], &mut tbl, &mut out).is_err());
    assert!(decode_stream_into(&[5, 10, 0, 0, 0], &mut tbl, &mut out).is_err());
    assert!(decode_stream_into(&[99, 10, 0, 0, 0], &mut tbl, &mut out).is_err());
    assert!(decode_stream_into(&[0, 0xFF, 0xFF, 0xFF, 0x7F], &mut tbl, &mut out).is_err());
    assert!(decode_block(&[2, 10, 0, 0, 0], &tbl, &mut out[..10]).is_err());
    assert!(decode_block(&[5, 1, 2, 3], &tbl, &mut out[..10]).is_err());
}

#[test]
fn fuzz_2000_mutations_and_truncations_zero_panics() {
    let mut enc_tbl = TansTable::new();
    let mut scratch = TansEncScratch::new();
    let mut compact_wire = Vec::new();
    let mut fourway_wire = Vec::new();

    let small: Vec<u8> = (0..256)
        .map(|i| u8::from(i % 7 == 0) + (i % 3) as u8)
        .collect();
    let medium: Vec<u8> = (0..1024).map(|i| ((i * 29) % 19) as u8).collect();
    encode_stream(&small, &mut enc_tbl, &mut scratch, &mut compact_wire);
    encode_stream(&medium, &mut enc_tbl, &mut scratch, &mut fourway_wire);

    let mut dec_tbl = TansTable::new();
    let mut out = vec![0u8; 2048];
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    // Every prefix truncation of both compact and 4-way streams.
    for wire in [&compact_wire, &fourway_wire] {
        for cut in 0..wire.len() {
            dec_tbl.invalidate();
            let _ = decode_stream_into(&wire[..cut], &mut dec_tbl, &mut out);
        }
    }

    // 2,000 single/multi-byte random mutations.
    for iter in 0..2000 {
        let base = if iter & 1 == 0 {
            &compact_wire
        } else {
            &fourway_wire
        };
        let mut mutated = base.clone();
        let flips = 1 + (next_u64() as usize % 4);
        for _ in 0..flips {
            let idx = next_u64() as usize % mutated.len();
            mutated[idx] ^= 1 + (next_u64() as u8 % 255);
        }
        dec_tbl.invalidate();
        let _ = decode_stream_into(&mutated, &mut dec_tbl, &mut out);
    }
}
