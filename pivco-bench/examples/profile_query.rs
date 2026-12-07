// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Fixed-work query comparison. `profile_query <file> <ph|pha|op-ph|op-pha> <eq|lt> <value> <iters>`.

use std::hint::black_box;
use std::time::Instant;

use pivco::{ByteOptions, BytePredicate, EncodedBytes};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert_eq!(args.len(), 5);
    let mut input = std::fs::read(&args[0]).expect("read input");
    input.truncate(512 << 10);
    let opts = match args[1].as_str() {
        "ph" => ByteOptions::ph(),
        "pha" => ByteOptions::pha(),
        "op-ph" => ByteOptions::op_ph(),
        "op-pha" => ByteOptions::op_pha(),
        _ => panic!("unknown mode"),
    };
    let value: u8 = args[3].parse().expect("predicate value");
    let pred = match args[2].as_str() {
        "eq" => BytePredicate::Eq(value),
        "lt" => BytePredicate::Lt(value),
        _ => panic!("unknown predicate"),
    };
    let encoded = EncodedBytes::encode(&input, opts).expect("encode fixture");
    let expected: Vec<u8> = input
        .chunks(8)
        .map(|chunk| {
            chunk.iter().enumerate().fold(0, |acc, (i, &v)| {
                let hit = match args[2].as_str() {
                    "eq" => v == value,
                    _ => v < value,
                };
                acc | (u8::from(hit) << i)
            })
        })
        .collect();
    assert_eq!(
        encoded.evaluate_predicate(pred).expect("check query"),
        expected
    );
    let run = || {
        black_box(encoded.evaluate_predicate(black_box(pred)).expect("query"));
    };
    let warmup = std::env::var("PIVCO_BENCH_WARMUP").map_or(32, |s| s.parse().expect("warmup"));
    for _ in 0..warmup {
        run();
    }
    let iters: usize = args[4].parse().expect("iterations");
    assert!(iters > 0);
    let start = Instant::now();
    for _ in 0..iters {
        run();
    }
    let elapsed = start.elapsed().as_nanos();
    println!(
        "{}\t{}\t{}\t{}\t{value}\t{iters}\t{:.1}",
        args[0],
        args[1],
        args[2],
        input.len(),
        elapsed as f64 / iters as f64
    );
}
