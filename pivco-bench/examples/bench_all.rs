// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! End-to-end benchmark across all `pivco` codecs and block sizes (`ints-1024`, `ints-4096`,
//! `bytes-1024`, `bytes-16k`, `bytes-bool`), printing one TSV row per `(suite, input, mode)`.
//! `scripts/bench_all_report.py` turns head and base TSVs into the Markdown comment posted by the
//! `bench/all` pull request label.
//!
//! ```bash
//! PIVCO_BENCH_INPUTS=all PIVCO_BENCH_MAX_BYTES=0 PIVCO_BENCH_MAX_ROWS=0 \
//!   cargo run --release -p pivco-bench --example bench_all > head.tsv
//! ```
//!
//! Environment knobs:
//! - `PIVCO_BENCH_ALL_SAMPLES`: median over this many batches (default `11`).
//! - `PIVCO_BENCH_ALL_BATCH_MS`: target duration of one batch in ms (default `2`).
//! - `PIVCO_BENCH_ALL_SUITES`: optional comma-separated filter (`ints-1024,ints-4096,bytes-1024,bytes-16k,bytes-bool`).

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::unwrap_used
)]

use std::hint::black_box;
use std::mem::MaybeUninit;
use std::time::Instant;

use pivco::BlockReader;
use pivco::ByteOptions;
use pivco::DecodeWorkspace;
use pivco::JointEffort;
use pivco::PivcoOptions;
use pivco::Validity;
use pivco::encode_primitive_slice;
use pivco_bench::byte_inputs;
use pivco_bench::int_inputs;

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

    println!("suite\tinput\tmode\tbytes\tsize\ttree_payload\tencode_ns\tdecode_ns");

    if run_suite("ints-1024") {
        bench_int_suite("ints-1024", 10, samples, batch_ns);
    }
    if run_suite("ints-4096") {
        bench_int_suite("ints-4096", 12, samples, batch_ns);
    }
    if run_suite("bytes-1024") {
        let inputs: Vec<(&str, &[u8])> = byte_inputs()
            .iter()
            .map(|i| (i.name.as_str(), i.data.as_slice()))
            .collect();
        bench_byte_suite(
            "bytes-1024",
            &inputs,
            &[
                ("ph", ByteOptions::ph().with_block_size(1024)),
                ("pha", ByteOptions::pha().with_block_size(1024)),
            ],
            samples,
            batch_ns,
        );
    }
    if run_suite("bytes-16k") {
        let inputs: Vec<(&str, &[u8])> = byte_inputs()
            .iter()
            .map(|i| (i.name.as_str(), i.data.as_slice()))
            .collect();
        bench_byte_suite(
            "bytes-16k",
            &inputs,
            &[
                ("ph", ByteOptions::ph()),
                ("pha", ByteOptions::pha()),
                ("op-pha", ByteOptions::op_pha()),
                (
                    "pha-auto",
                    ByteOptions::pha().with_joint_effort(JointEffort::Auto),
                ),
            ],
            samples,
            batch_ns,
        );
    }
    if run_suite("bytes-bool") {
        let synth = synthetic_bool_inputs();
        let mut inputs: Vec<(&str, &[u8])> = byte_inputs()
            .iter()
            .filter(|i| i.data.iter().all(|&b| b <= 1))
            .map(|i| (i.name.as_str(), i.data.as_slice()))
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

fn bench_int_suite(suite: &str, block_shift: u8, samples: usize, batch_ns: f64) {
    let inputs = int_inputs();
    assert!(
        !inputs.is_empty(),
        "no int inputs: run scripts/fetch-bench-data.sh"
    );
    let modes = [
        ("ph", PivcoOptions::ph().with_block_shift(block_shift)),
        ("pha", PivcoOptions::pha().with_block_shift(block_shift)),
        (
            "op-pha",
            PivcoOptions::op_pha().with_block_shift(block_shift),
        ),
    ];

    for input in inputs {
        let vals = &input.data;
        let raw_input_bytes = vals.len() * size_of::<u64>();
        for (mode, opts) in modes {
            let encoded = encode_primitive_slice(vals, false, Validity::AllValid, opts).unwrap();
            let tree_bytes = encoded.tree.to_bytes();
            let headers_bytes: Vec<u8> = encoded
                .block_headers
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            let raw_bytes: Vec<u8> = encoded
                .raw_bits
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            let total_size = tree_bytes.len()
                + headers_bytes.len()
                + encoded.tree_payload.len()
                + raw_bytes.len();
            let payload_size = encoded.tree_payload.len();

            let reader = BlockReader::try_new(
                &encoded.tree,
                encoded.features.bits(),
                &headers_bytes,
                &encoded.tree_payload,
                &raw_bytes,
                0,
                0,
                encoded.block_shift,
                0,
                vals.len(),
                encoded.last_block_len,
            )
            .unwrap();

            let mut ws = DecodeWorkspace::for_tree(reader.tree, reader.block_values());
            let mut decoded = vec![MaybeUninit::<u64>::uninit(); vals.len()];
            decode_all_u64_into(&reader, &mut ws, &mut decoded);
            // SAFETY: `decode_all_u64_into` initialized all `vals.len()` entries.
            let decoded_slice =
                unsafe { core::slice::from_raw_parts(decoded.as_ptr().cast::<u64>(), vals.len()) };
            assert!(
                decoded_slice == vals.as_slice(),
                "{suite}/{}/{mode}: int roundtrip mismatch",
                input.name
            );

            let encode_ns = time_one(samples, batch_ns, || {
                let enc = encode_primitive_slice(black_box(vals), false, Validity::AllValid, opts)
                    .unwrap();
                black_box(enc);
            });
            let decode_ns = time_one(samples, batch_ns, || {
                decode_all_u64_into(black_box(&reader), &mut ws, &mut decoded);
                black_box(&decoded);
            });

            println!(
                "{suite}\t{}\t{mode}\t{raw_input_bytes}\t{total_size}\t{payload_size}\t{encode_ns:.1}\t{decode_ns:.1}",
                input.name
            );
        }
    }
}

fn decode_all_u64_into(
    reader: &BlockReader<'_>,
    ws: &mut DecodeWorkspace,
    out: &mut [MaybeUninit<u64>],
) {
    let bv = reader.block_values();
    let offset = usize::from(reader.offset);
    let total_end = offset + reader.len;
    let mut dst_pos = 0usize;
    for block_idx in 0..reader.num_blocks() {
        let block_abs_start = block_idx * bv;
        let in_block_start = if block_idx == 0 { offset } else { 0 };
        let in_block_end = (total_end - block_abs_start).min(bv);
        let n = in_block_end - in_block_start;
        reader
            .decode_range_into(
                block_idx,
                in_block_start,
                in_block_end,
                ws,
                &mut out[dst_pos..dst_pos + n],
                |v| v,
            )
            .unwrap();
        dst_pos += n;
    }
    debug_assert_eq!(dst_pos, reader.len);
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
                "{suite}\t{name}\t{mode}\t{}\t{}\t{}\t{encode_ns:.1}\t{decode_ns:.1}",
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
