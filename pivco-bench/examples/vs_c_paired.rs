// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Records raw paired samples, hashes, sizes and the checked C primitive table.
//! Run through `scripts/compare-c-baseline.py` to pin compiler and runtime tiers.
//!
//! Times `pivco` against the C `pivco-huffman` on every byte input, and prints one TSV row per
//! input and mode: sizes, and the median nanoseconds per call of encode and decode on each side.
//! `scripts/vs_c_report.py` turns the output into the table that the `bench/vs-c` pull request
//! label posts.
//!
//! ```bash
//! PIVCO_BENCH_INPUTS=all cargo run --release -p pivco-bench --example vs_c > vs_c.tsv
//! ```
//!
//! Each sample runs a batch of `pivco` calls and then a batch of C calls on the same input, so
//! clock drift and noisy neighbours hit both sides alike. `PIVCO_VS_C_SAMPLES` sets the number of
//! samples (default 21), and `PIVCO_VS_C_BATCH_MS` the target length of one batch (default 2).

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::unwrap_used
)]

#[cfg(not(pivco_c))]
fn main() {
    eprintln!(
        "vs_c: the C pivco-huffman was not built. Run scripts/fetch-bench-data.sh, and set \
         PIVCO_BENCH_REQUIRE_C=1 to make that a build error."
    );
    std::process::exit(1);
}

#[cfg(pivco_c)]
fn main() {
    use std::hint::black_box;

    use pivco::ByteOptions;
    use pivco::JointEffort;
    use pivco_bench::byte_inputs;
    use pivco_bench::c;

    let samples = env_usize("PIVCO_VS_C_SAMPLES", 3);
    unsafe extern "C" {
        fn pivco_prims_name() -> *const core::ffi::c_char;
    }
    let actual = unsafe { std::ffi::CStr::from_ptr(pivco_prims_name()) }
        .to_str()
        .unwrap();
    let expected = std::env::var("PIVCO_PRIMS").unwrap();
    assert_eq!(
        actual, expected,
        "C primitive tier must match the requested baseline"
    );
    eprintln!("C_PRIMS\t{actual}");
    let batch_ns = env_usize("PIVCO_VS_C_BATCH_MS", 2) as f64 * 1e6;

    let inputs = byte_inputs();
    assert!(
        !inputs.is_empty(),
        "no inputs: run scripts/fetch-bench-data.sh"
    );

    println!(
        "input\tmode\tbytes\tours_size\tc_size\tours_encode_ns\tc_encode_ns\tours_decode_ns\tc_decode_ns"
    );
    let modes = [
        ("ph", ByteOptions::ph()),
        ("pha", ByteOptions::pha()),
        (
            "pha-auto",
            ByteOptions::pha().with_joint_effort(JointEffort::Auto),
        ),
        (
            "pha-exact",
            ByteOptions::pha().with_joint_effort(JointEffort::Exact),
        ),
    ];
    for input in inputs {
        let data = &input.data[..];
        for (mode, opts) in modes {
            let ours_encoded = pivco::compress_bytes(data, opts).unwrap();
            let mut c_encoded = vec![0u8; c::compress_bound(data.len())];
            let c_size =
                c::compress_with_effort(data, opts.pha_enabled, opts.joint_effort, &mut c_encoded);
            c_encoded.truncate(c_size);

            let mut ours_out = Vec::new();
            let mut c_out = vec![0u8; c::compress_bound(data.len())];
            let (ours_encode, c_encode, enc_samples, enc_n, c_enc_n) = time_pair(
                samples,
                batch_ns,
                || {
                    ours_out.clear();
                    pivco::compress_bytes_into(black_box(data), opts, &mut ours_out).unwrap();
                    black_box(&ours_out);
                },
                || {
                    black_box(c::compress_with_effort(
                        black_box(data),
                        opts.pha_enabled,
                        opts.joint_effort,
                        &mut c_out,
                    ));
                },
            );

            let mut ours_dec = vec![0u8; data.len()];
            let mut c_dec = vec![0u8; data.len()];
            assert_eq!(
                pivco::decompress_bytes_into(&ours_encoded, &mut ours_dec).unwrap(),
                data.len()
            );
            assert!(ours_dec == data, "{}/{mode}: pivco round trip", input.name);
            assert_eq!(c::decompress(&c_encoded, &mut c_dec), data.len());
            assert!(c_dec == data, "{}/{mode}: C round trip", input.name);
            let (ours_decode, c_decode, dec_samples, dec_n, c_dec_n) = time_pair(
                samples,
                batch_ns,
                || {
                    pivco::decompress_bytes_into(black_box(&ours_encoded), &mut ours_dec).unwrap();
                    black_box(&ours_dec);
                },
                || {
                    black_box(c::decompress(black_box(&c_encoded), &mut c_dec));
                    black_box(&c_dec);
                },
            );

            let digest = |bytes: &[u8]| {
                bytes.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, &b| {
                    (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3)
                })
            };
            eprintln!(
                "HASH\t{}\t{mode}\t{:016x}\t{:016x}",
                input.name,
                digest(&ours_encoded),
                digest(&c_encoded)
            );
            for (op, values, ours_n, c_n) in [
                ("encode", enc_samples, enc_n, c_enc_n),
                ("decode", dec_samples, dec_n, c_dec_n),
            ] {
                for (sample, (a, b)) in values.into_iter().enumerate() {
                    eprintln!(
                        "SAMPLE\t{}\t{mode}\t{op}\t{sample}\t{a:.1}\t{b:.1}\t{ours_n}\t{c_n}",
                        input.name
                    );
                }
            }
            println!(
                "{}\t{mode}\t{}\t{}\t{c_size}\t{ours_encode:.1}\t{c_encode:.1}\t{ours_decode:.1}\t{c_decode:.1}",
                input.name,
                data.len(),
                ours_encoded.len(),
            );
        }
    }
}

#[cfg(pivco_c)]
fn env_usize(var: &str, default: usize) -> usize {
    std::env::var(var).map_or(default, |v| {
        v.parse()
            .unwrap_or_else(|_| panic!("{var}={v} is not a number"))
    })
}

/// Median nanoseconds per call of `a` and of `b`, measured in alternating batches.
#[cfg(pivco_c)]
fn time_pair(
    samples: usize,
    batch_ns: f64,
    mut a: impl FnMut(),
    mut b: impl FnMut(),
) -> (f64, f64, Vec<(f64, f64)>, usize, usize) {
    let iters_a = calibrate(batch_ns, &mut a);
    let iters_b = calibrate(batch_ns, &mut b);
    let mut ta = Vec::with_capacity(samples);
    let mut tb = Vec::with_capacity(samples);
    for sample in 0..samples {
        if sample % 2 == 0 {
            ta.push(batch(iters_a, &mut a));
            tb.push(batch(iters_b, &mut b));
        } else {
            let b_ns = batch(iters_b, &mut b);
            let a_ns = batch(iters_a, &mut a);
            ta.push(a_ns);
            tb.push(b_ns);
        }
    }
    let raw = ta.iter().copied().zip(tb.iter().copied()).collect();
    (median(ta), median(tb), raw, iters_a, iters_b)
}

/// Calls per batch so that one batch takes about `batch_ns`, after a warm-up.
#[cfg(pivco_c)]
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

/// Nanoseconds per call over `iters` calls.
#[cfg(pivco_c)]
fn batch(iters: usize, f: &mut impl FnMut()) -> f64 {
    let start = std::time::Instant::now();
    for _ in 0..iters {
        f();
    }
    start.elapsed().as_nanos() as f64 / iters as f64
}

#[cfg(pivco_c)]
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}
