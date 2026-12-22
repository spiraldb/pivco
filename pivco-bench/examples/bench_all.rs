// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! End-to-end benchmark across all `pivco` byte block sizes (`bytes-1024`, `bytes-16k`,
//! `bytes-32k`, `bytes-bool`), printing one TSV row per `(suite, input, mode)`.
//! `scripts/bench_all_report.py` turns head and base TSVs into the Markdown comment posted by the
//! `bench/all` pull request label.
//!
//! ```bash
//! PIVCO_BENCH_INPUTS=all PIVCO_BENCH_MAX_BYTES=0 \
//!   cargo run --release -p pivco-bench --example bench_all > head.tsv
//! ```
//!
//! Environment knobs:
//! - `PIVCO_BENCH_ALL_SAMPLES`: median over this many batches (default `11`).
//! - `PIVCO_BENCH_ALL_BATCH_MS`: target duration of one batch in ms (default `2`).
//! - `PIVCO_BENCH_ALL_SUITES`: optional comma-separated filter (`bytes-1024,bytes-16k,bytes-32k,view-32k,view-256k,flat3-32k,bytes-bool`).

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::unwrap_used
)]

use std::hint::black_box;
use std::time::Instant;

use pivco::ByteOptions;
use pivco::DecodeWorkspace;
use pivco::EncodedBytes;
use pivco::JointEffort;
use pivco::PivcoTree;
use pivco::ShallowDepth;
use pivco::TreeOpcode;
use pivco_bench::byte_inputs;

fn main() {
    let samples = env_usize("PIVCO_BENCH_ALL_SAMPLES", 11);
    let batch_ns = env_usize("PIVCO_BENCH_ALL_BATCH_MS", 2) as f64 * 1e6;
    let suite_filter: Option<Vec<String>> = std::env::var("PIVCO_BENCH_ALL_SUITES")
        .ok()
        .map(|s| s.split(',').map(|x| x.trim().to_owned()).collect());
    let run_suite = |name: &str| {
        suite_filter
            .as_ref()
            .is_none_or(|list| list.iter().any(|x| x == name))
    };

    println!("suite\tinput\tmode\tbytes\tsize\ttree_payload\tencode_ns\tdecode_ns\tblock_size");

    let inputs: Vec<(&str, &[u8])> = byte_inputs()
        .iter()
        .map(|i| (i.name.as_str(), i.data.as_slice()))
        .collect();
    // Keep 128 KiB tree segments at both large block sizes. The 1 KiB
    // benchmark retains its original four-block segments on CI.
    for (suite, block_size, segment_blocks) in [
        ("bytes-1024", 1024, 4),
        ("bytes-16k", 16_384, 8),
        ("bytes-32k", 32_768, 4),
    ] {
        if !run_suite(suite) {
            continue;
        }
        let configure = |opts: ByteOptions| {
            opts.with_block_size(block_size)
                .with_segment_blocks(segment_blocks)
        };
        let mut modes = vec![
            ("ph", configure(ByteOptions::ph())),
            ("pha", configure(ByteOptions::pha())),
            ("fast-ph", configure(ByteOptions::fast())),
            ("fast-pha", configure(ByteOptions::fast().with_pha(true))),
        ];
        if block_size > 1024 {
            modes.push(("op-pha", configure(ByteOptions::op_pha())));
            modes.push((
                "pha-auto",
                configure(ByteOptions::pha().with_joint_effort(JointEffort::Auto)),
            ));
        }
        bench_byte_suite(suite, &inputs, &modes, samples, batch_ns);
    }
    let ph_d3 = ByteOptions::ph()
        .with_block_size(32_768)
        .with_segment_blocks(0)
        .with_joint_effort(JointEffort::Shallow(ShallowDepth::D3));
    if run_suite("bytes-32k") {
        bench_byte_suite("bytes-32k", &inputs, &[("ph-d3", ph_d3)], samples, batch_ns);
    }
    // Array readers already have a parsed tree and offsets. Measure one and eight
    // blocks separately so the cost per array stays visible on long input files.
    for (suite, limit) in [("view-32k", 32_768), ("view-256k", 262_144)] {
        if run_suite(suite) {
            assert!(!inputs.is_empty(), "run scripts/fetch-bench-data.sh");
            for &(name, data) in &inputs {
                let chunk = &data[..data.len().min(limit)];
                let encoded = EncodedBytes::encode(chunk, ph_d3).unwrap();
                let mut out = vec![0; chunk.len()];
                encoded.decode_into(&mut out).unwrap();
                assert!(out == chunk, "{suite}/{name}: byte roundtrip mismatch");
                let encode_ns = time_one(samples, batch_ns, || {
                    black_box(EncodedBytes::encode(black_box(chunk), ph_d3).unwrap());
                });
                let fresh_ns = time_one(samples, batch_ns, || {
                    black_box(&encoded).decode_into(&mut out).unwrap();
                    black_box(&out);
                });

                // Warm only the workspace. Both paths decode the same parsed array.
                let view = encoded.as_view();
                let mut workspace = DecodeWorkspace::empty();
                out.fill(0);
                view.decode_into_with_workspace(&mut workspace, &mut out)
                    .unwrap();
                assert!(out == chunk, "{suite}/{name}: reused workspace mismatch");
                let reused_ns = time_one(samples, batch_ns, || {
                    black_box(&view)
                        .decode_into_with_workspace(&mut workspace, &mut out)
                        .unwrap();
                    black_box(&out);
                });

                for (mode, decode_ns) in [("ph-d3", fresh_ns), ("ph-d3-reuse", reused_ns)] {
                    println!(
                        "{suite}\t{name}\t{mode}\t{}\t{}\t{}\t{encode_ns:.1}\t{decode_ns:.1}\t{}",
                        chunk.len(),
                        encoded.serialized_len(),
                        encoded.compressed_bytes(),
                        encoded.block_size(),
                    );
                }
            }
        }
    }
    if run_suite("flat3-32k") {
        let data = std::fs::read(pivco_bench::data_dir().join("bytes/silesia.dickens"))
            .expect("run scripts/fetch-bench-data.sh");
        bench_flat3(&data[..pivco_bench::DEFAULT_MAX_BYTES], samples, batch_ns);
    }
    if run_suite("bytes-bool") {
        let synth = synthetic_bool_inputs();
        let mut inputs: Vec<_> = inputs
            .into_iter()
            .filter(|(_, data)| data.iter().all(|&b| b <= 1))
            .collect();
        inputs.extend(synth.iter().map(|(n, d)| (*n, d.as_slice())));
        bench_byte_suite(
            "bytes-bool",
            &inputs,
            &[("ph", ByteOptions::ph()), ("pha", ByteOptions::pha())],
            samples,
            batch_ns,
        );
    }
}

fn lcg_bools(n: usize, density: f64) -> Vec<u8> {
    let thresh = (density * f64::from(u32::MAX)) as u64;
    let mut s = 0x1234_5678_9abc_def0u64;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            u8::from((s >> 32) < thresh)
        })
        .collect()
}

/// Sparse and skewed `{0, 1}` byte streams modeled on `vortex-btrblocks`'s `BoolSparseScheme`
/// and validity-density benchmarks, exercising `PHA` (`AllZero`, `Sparse`, and 32-lane rANS).
fn synthetic_bool_inputs() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        (
            "bool.sparse-4.5pct",
            (0..65_536).map(|i| u8::from(i % 22 == 0)).collect(),
        ),
        (
            "bool.clustered-0.3pct",
            (0..64_000)
                .map(|i| u8::from(i < 256 && i % 4 != 3))
                .collect(),
        ),
        ("bool.random-1pct", lcg_bools(262_144, 0.01)),
        ("bool.random-2pct", lcg_bools(262_144, 0.02)),
        ("bool.random-5pct", lcg_bools(262_144, 0.05)),
        ("bool.random-10pct", lcg_bools(262_144, 0.10)),
    ]
}

// Pin the tree on the same Dickens prefix as fast_root_decode_into. Only
// the root's left child changes layout, even if the writer policy changes.
fn bench_flat3(data: &[u8], samples: usize, batch_ns: f64) {
    let opts = ByteOptions::pha()
        .with_joint_effort(JointEffort::Fast)
        .with_segment_blocks(0)
        .with_block_size(32_768);
    let fitted = EncodedBytes::encode(data, opts).unwrap();
    let mut bytes = fitted.tree().to_bytes();
    assert_eq!(bytes[0], TreeOpcode::Internal.to_byte());
    let layouts = [
        ("horizontal", TreeOpcode::Flat { depth: 3 }.to_byte()),
        ("vertical", TreeOpcode::VerticalFlat { depth: 3 }.to_byte()),
    ];
    assert!(layouts.iter().any(|&(_, opcode)| bytes[1] == opcode));
    let [horizontal, vertical] = layouts.map(|(mode, opcode)| {
        bytes[1] = opcode;
        let tree = PivcoTree::from_bytes(&bytes).unwrap();
        let encode =
            || EncodedBytes::encode_with_tree(black_box(data), tree.clone(), opts).unwrap();
        let encoded = encode();
        let mut out = vec![0; data.len()];
        encoded.decode_into(&mut out).unwrap();
        assert!(out == data, "Dickens {mode} roundtrip mismatch");
        let encode_ns = time_one(samples, batch_ns, || {
            black_box(encode());
        });
        let decode_ns = time_one(samples, batch_ns, || {
            black_box(&encoded).decode_into(&mut out).unwrap();
            black_box(&out);
        });
        println!(
            "flat3-32k\tsilesia.dickens\t{mode}\t{}\t{}\t{}\t{encode_ns:.1}\t{decode_ns:.1}\t{}",
            data.len(),
            encoded.serialized_len(),
            encoded.compressed_bytes(),
            encoded.block_size(),
        );
        encoded
    });
    assert_eq!(horizontal.serialized_len(), vertical.serialized_len());
    assert!(
        horizontal.bodies() != vertical.bodies(),
        "no full Flat3 tile"
    );
}

fn bench_byte_suite(
    suite: &str,
    inputs: &[(&str, &[u8])],
    modes: &[(&str, ByteOptions)],
    samples: usize,
    batch_ns: f64,
) {
    assert!(
        !inputs.is_empty(),
        "no byte inputs for suite `{suite}`: run scripts/fetch-bench-data.sh"
    );

    for &(name, data) in inputs {
        for &(mode, opts) in modes {
            let encoded = pivco::compress_bytes(data, opts).unwrap();
            let block_size = pivco::BytesView::parse(&encoded, &mut Vec::new())
                .unwrap()
                .block_size();
            assert_eq!(block_size, opts.block_size);
            let mut dec = vec![0u8; data.len()];
            assert_eq!(
                pivco::decompress_bytes_into(&encoded, &mut dec).unwrap(),
                data.len()
            );
            assert!(
                dec == data,
                "{suite}/{name}/{mode}: byte roundtrip mismatch"
            );

            let mut out = Vec::with_capacity(encoded.len());
            let encode_ns = time_one(samples, batch_ns, || {
                out.clear();
                pivco::compress_bytes_into(black_box(data), opts, &mut out).unwrap();
                black_box(&out);
            });
            let decode_ns = time_one(samples, batch_ns, || {
                pivco::decompress_bytes_into(black_box(&encoded), &mut dec).unwrap();
                black_box(&dec);
            });

            println!(
                "{suite}\t{name}\t{mode}\t{}\t{}\t{}\t{encode_ns:.1}\t{decode_ns:.1}\t{block_size}",
                data.len(),
                encoded.len(),
                encoded.len(),
            );
        }
    }
}

fn env_usize(var: &str, default: usize) -> usize {
    std::env::var(var).map_or(default, |v| {
        v.parse()
            .unwrap_or_else(|_| panic!("{var}={v} is not a number"))
    })
}

fn time_one(samples: usize, batch_ns: f64, mut f: impl FnMut()) -> f64 {
    let iters = calibrate(batch_ns, &mut f);
    let mut times = Vec::with_capacity(samples);
    for _ in 0..samples {
        times.push(batch(iters, &mut f));
    }
    median(times)
}

fn calibrate(batch_ns: f64, f: &mut impl FnMut()) -> usize {
    let mut iters = 1;
    loop {
        let per_call = batch(iters, f);
        if per_call * iters as f64 >= batch_ns / 4.0 || iters >= 1 << 24 {
            return ((batch_ns / per_call).ceil() as usize).max(1);
        }
        iters *= 2;
    }
}

fn batch(iters: usize, f: &mut impl FnMut()) -> f64 {
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    start.elapsed().as_nanos() as f64 / iters as f64
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}
