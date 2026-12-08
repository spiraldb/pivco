// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Fixed-work profiling without benchmark sampling or C calls in the measured loop.
//! `cargo run --release -p pivco --example profile_bytes -- <file> <mode> <encode|decode> <iters>`
//! Uses the first 512 KiB, or `PIVCO_BENCH_MAX_BYTES` (`0` means the whole file).

#![allow(clippy::panic)]

use std::hint::black_box;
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
    let fixture = if let Ok(path) = std::env::var("PIVCO_BENCH_ENCODED_INPUT") {
        assert_eq!(args[2], "decode", "external fixtures are for decode runs");
        std::fs::read(path).expect("read encoded fixture")
    } else {
        pivco::compress_bytes(&data, opts).expect("encode fixture")
    };
    if let Ok(path) = std::env::var("PIVCO_BENCH_ENCODED_OUTPUT") {
        std::fs::write(path, &fixture).expect("write encoded fixture");
    }
    let source_offset = alignment_offset("PIVCO_PROFILE_SRC_OFFSET");
    let output_offset = alignment_offset("PIVCO_PROFILE_DST_OFFSET");
    let mut source_storage = if source_offset.is_some() {
        vec![0u8; fixture.len() + 8192]
    } else {
        Vec::new()
    };
    let encoded = if let Some(offset) = source_offset {
        let start = source_storage.as_ptr().align_offset(4096) + offset;
        source_storage[start..start + fixture.len()].copy_from_slice(&fixture);
        &source_storage[start..start + fixture.len()]
    } else {
        fixture.as_slice()
    };
    let mut output_storage = vec![0; data.len() + usize::from(output_offset.is_some()) * 8192];
    let output_start =
        output_offset.map_or(0, |off| output_storage.as_ptr().align_offset(4096) + off);
    let decoded = &mut output_storage[output_start..output_start + data.len()];
    if source_offset.is_some() || output_offset.is_some() {
        let actual_source = encoded.as_ptr() as usize % 4096;
        let actual_output = decoded.as_ptr() as usize % 4096;
        assert!(source_offset.is_none_or(|off| actual_source == off));
        assert!(output_offset.is_none_or(|off| actual_output == off));
        eprintln!("ALIGNMENT\t{actual_source}\t{actual_output}");
    }
    assert_eq!(
        pivco::decompress_bytes_into(encoded, decoded).expect("decode fixture"),
        data.len(),
    );
    assert_eq!(decoded, data.as_slice());
    let mut output = Vec::new();
    let mut run = || match args[2].as_str() {
        "encode" => {
            output.clear();
            pivco::compress_bytes_into(black_box(&data), opts, &mut output).expect("encode");
            black_box(&output);
        }
        "decode" => {
            pivco::decompress_bytes_into(black_box(encoded), decoded).expect("decode");
            black_box(&decoded);
        }
        _ => panic!("unknown operation"),
    };
    let warmup = std::env::var("PIVCO_BENCH_WARMUP")
        .map_or(32, |v| v.parse().expect("invalid warmup count"));
    for _ in 0..warmup {
        run();
    }
    let start = Instant::now();
    for _ in 0..iters {
        run();
    }
    let elapsed = start.elapsed().as_nanos();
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

fn alignment_offset(name: &str) -> Option<usize> {
    std::env::var(name).ok().map(|value| {
        let offset = value.parse().expect("alignment offset is an integer");
        assert!(offset < 4096, "alignment offset must be below one page");
        offset
    })
}
