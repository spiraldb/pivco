// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Fixed-work profiling without benchmark sampling or C calls in the measured loop.
//! `cargo run --release -p pivco-bench --example profile -- <file> <mode> <encode|decode> <iters>`
//! Uses the first 512 KiB, or `PIVCO_BENCH_MAX_BYTES` (`0` means the whole file).

use std::hint::black_box;
use std::io::{self,Write};
use std::time::Instant;

use pivco::ByteOptions;
use pivco::JointEffort;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert_eq!(
        args.len(),
        4,
        "profile <file> <mode> <encode|decode> <iters>"
    );
    let mut data = std::fs::read(&args[0]).expect("read input");
    let cap: usize = std::env::var("PIVCO_BENCH_MAX_BYTES")
        .map_or(512 << 10, |v| v.parse().expect("invalid byte cap"));
    if cap != 0 {
        data.truncate(cap);
    }
    let opts = match args[1].as_str() {
        "ph" => ByteOptions::ph(),
        "pha" => ByteOptions::pha(),
        "op-ph" => ByteOptions::op_ph(),
        "op-pha" => ByteOptions::op_pha(),
        "pha-auto" => ByteOptions::pha().with_joint_effort(JointEffort::Auto),
        "pha-exact" => ByteOptions::pha().with_joint_effort(JointEffort::Exact),
        _ => panic!("unknown mode"),
    };
    let iters: usize = args[3].parse().expect("invalid iteration count");
    assert!(iters > 0);
    let encoded = if let Ok(path) = std::env::var("PIVCO_BENCH_ENCODED_INPUT") {
        assert_eq!(args[2], "decode", "external fixtures are for decode runs");
        std::fs::read(path).expect("read encoded fixture")
    } else {
        pivco::compress_bytes(&data, opts).expect("encode fixture")
    };
    if let Ok(path) = std::env::var("PIVCO_BENCH_ENCODED_OUTPUT") {
        std::fs::write(path, &encoded).expect("write encoded fixture");
    }
    let mut decoded = vec![0; data.len()];
    assert_eq!(
        pivco::decompress_bytes_into(&encoded, &mut decoded).expect("decode fixture"),
        data.len(),
    );
    assert_eq!(decoded, data);
    let mut output = Vec::new();
    let mut run = || match args[2].as_str() {
        "encode" => {
            output.clear();
            pivco::compress_bytes_into(black_box(&data), opts, &mut output).expect("encode");
            black_box(&output);
        }
        "decode" => {
            pivco::decompress_bytes_into(black_box(&encoded), &mut decoded).expect("decode");
            black_box(&decoded);
        }
        _ => panic!("unknown operation"),
    };
    let warmup = std::env::var("PIVCO_BENCH_WARMUP")
        .map_or(32, |v| v.parse().expect("invalid warmup count"));
    for _ in 0..warmup {
        run();
    }
    let controlled = std::env::var("PIVCO_BENCH_CONTROLLED").as_deref() == Ok("1");
    if controlled { println!("READY"); io::stdout().flush().unwrap(); let mut s=String::new(); io::stdin().read_line(&mut s).unwrap(); assert_eq!(s.trim(),"go"); }
    let start = Instant::now();
    for _ in 0..iters {
        run();
    }
    let elapsed = start.elapsed().as_nanos();
    if controlled { println!("DONE"); io::stdout().flush().unwrap(); let mut s=String::new(); io::stdin().read_line(&mut s).unwrap(); assert_eq!(s.trim(),"exit"); }
    let hash = encoded.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3)
    });
    println!(
        "{}\t{}\t{}\t{}\t{}\t{iters}\t{:.1}\t{hash:016x}",
        args[0],
        args[1],
        args[2],
        data.len(),
        encoded.len(),
        elapsed as f64 / iters as f64,
    );
}
