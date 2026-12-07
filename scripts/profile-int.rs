// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Common integer-decode runner copied into historical snapshots that provide the integer API.
//! `x86_int <uniform16|uniform31|wide56|skewed> <ph|pha|op-pha> <iterations>`.

use std::hint::black_box;
use std::mem::MaybeUninit;
use std::time::Instant;
use pivco::{BlockReader, DecodeWorkspace, PivcoOptions, Validity, encode_primitive_slice};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert_eq!(args.len(), 3);
    let len = 262_144;
    let mut state = 0x51C0_1234_5678_9ABCu64;
    let input: Vec<u64> = (0..len).map(|_| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        match args[0].as_str() {
            "uniform16" => state & 0xFFFF,
            "uniform31" => state & 0x7FFF_FFFF,
            "wide56" => state & ((1u64 << 56) - 1),
            "skewed" => if state % 100 < 95 { state % 3 } else { state & 0xFFFF },
            _ => panic!("unknown distribution"),
        }
    }).collect();
    let opts = match args[1].as_str() {
        "ph" => PivcoOptions::ph(),
        "pha" => PivcoOptions::pha(),
        "op-pha" => PivcoOptions::op_pha(),
        _ => panic!("unknown mode"),
    };
    let encoded = encode_primitive_slice(&input, false, Validity::AllValid, opts).expect("encode");
    let headers: Vec<u8> = encoded.block_headers.iter().flat_map(|x| x.to_le_bytes()).collect();
    let raw: Vec<u8> = encoded.raw_bits.iter().flat_map(|x| x.to_le_bytes()).collect();
    let reader = BlockReader {
        tree: &encoded.tree, headers_bytes: &headers, tree_payload: &encoded.tree_payload,
        raw_bits: &raw, tree_base_offset: 0, raw_base_word_offset: 0,
        block_shift: encoded.block_shift, offset: 0, len, last_block_len: encoded.last_block_len,
    };
    let mut ws = DecodeWorkspace::for_tree(&encoded.tree, reader.block_values());
    let mut out = vec![MaybeUninit::<u64>::uninit(); len];
    let mut decode = |check: bool| {
        let mut pos = 0;
        for b in 0..reader.num_blocks() {
            let n = reader.block_len(b);
            reader.decode_range_into(b, 0, n, &mut ws, &mut out[pos..pos+n], |u| u).expect("decode");
            pos += n;
        }
        if check {
            for (got, &want) in out.iter().zip(&input) {
                assert_eq!(unsafe { got.assume_init() }, want);
            }
        }
        black_box(&out);
    };
    decode(true);
    for _ in 0..2 { decode(false); }
    let iters: usize = args[2].parse().expect("iterations");
    assert!(iters > 0);
    let start = Instant::now();
    for _ in 0..iters { decode(false); }
    let elapsed = start.elapsed().as_nanos();
    println!("{}\t{}\t{len}\t{}\t{iters}\t{:.1}", args[0], args[1], headers.len()+raw.len()+encoded.tree_payload.len(), elapsed as f64/iters as f64);
}
