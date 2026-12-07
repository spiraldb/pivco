// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Reproducible timing and perf driver, without C calls in the measured loop.
//! `profile [input-substring] [mode|all] [encode|decode|both] [iterations]`
//! With iterations, runs a fixed batch for perf; otherwise prints median timings.

use std::hint::black_box;
use std::time::Instant;

use pivco::{ByteOptions, HistogramSampling, JointEffort};

fn batch(iterations: usize, f: &mut impl FnMut()) -> f64 {
    let start = Instant::now();
    for _ in 0..iterations {
        f();
    }
    start.elapsed().as_nanos() as f64 / iterations as f64
}

fn measure(fixed: Option<usize>, f: &mut impl FnMut()) -> f64 {
    f();
    if let Some(iterations) = fixed {
        return batch(iterations, f);
    }
    let mut iterations = 1;
    loop {
        if batch(iterations, f) * iterations as f64 >= 1e6 {
            break;
        }
        iterations *= 2;
    }
    let mut samples: Vec<_> = (0..11).map(|_| batch(iterations, f)).collect();
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert!(
        args.len() <= 4,
        "profile [input] [mode] [operation] [iterations]"
    );
    let filter = args.first().map_or("", String::as_str);
    let mode_filter = args.get(1).map_or("all", String::as_str);
    let operation = args.get(2).map_or("both", String::as_str);
    assert!(["encode", "decode", "both"].contains(&operation));
    let fixed = args.get(3).map(|s| {
        let n = s.parse::<usize>().expect("positive iteration count");
        assert!(n > 0);
        n
    });
    let sampling = std::env::var("PIVCO_PROFILE_SAMPLING").ok();
    let sample_histogram = std::env::var_os("PIVCO_PROFILE_SAMPLE").is_some() || sampling.is_some();
    let sampling = match sampling.as_deref() {
        None | Some("conservative") => HistogramSampling::Conservative,
        Some("balanced") => HistogramSampling::Balanced,
        Some("fast") => HistogramSampling::Fast,
        Some(_) => unreachable!("PIVCO_PROFILE_SAMPLING must be conservative, balanced, or fast"),
    };
    let stream_dir = std::env::var_os("PIVCO_PROFILE_STREAMS").map(std::path::PathBuf::from);
    if let Some(dir) = &stream_dir {
        std::fs::create_dir_all(dir).expect("stream output directory");
    }
    let input_dir = std::env::var_os("PIVCO_PROFILE_INPUTS").map(std::path::PathBuf::from);
    if let Some(dir) = &input_dir {
        std::fs::create_dir_all(dir).expect("input output directory");
    }
    let modes = [
        ("ph", ByteOptions::ph()),
        ("pha", ByteOptions::pha()),
        (
            "pha-fast",
            ByteOptions::pha().with_joint_effort(JointEffort::Fast),
        ),
        (
            "pha-coarse",
            ByteOptions::pha().with_joint_effort(JointEffort::Coarse),
        ),
        ("op-ph", ByteOptions::op_ph()),
        ("op-pha", ByteOptions::op_pha()),
        (
            "pha-auto",
            ByteOptions::pha().with_joint_effort(JointEffort::Auto),
        ),
        (
            "pha-exact",
            ByteOptions::pha().with_joint_effort(JointEffort::Exact),
        ),
    ];
    assert!(mode_filter == "all" || modes.iter().any(|(m, _)| *m == mode_filter));
    let inputs: Vec<_> = pivco_bench::byte_inputs()
        .iter()
        .filter(|i| i.name.contains(filter))
        .collect();
    assert!(!inputs.is_empty(), "no matching benchmark inputs");
    println!("input\tmode\tbytes\tencoded\tencode_ns\tdecode_ns");
    for input in inputs {
        if let Some(dir) = &input_dir {
            std::fs::write(dir.join(&input.name), &input.data).expect("save input");
        }
        for (mode, options) in modes {
            if mode_filter != "all" && mode_filter != mode {
                continue;
            }
            let options = options
                .with_histogram_sampling(sampling)
                .with_sample_histogram(sample_histogram);
            let encoded = pivco::compress_bytes(&input.data, options).expect("encode");
            if let Some(dir) = &stream_dir {
                std::fs::write(dir.join(format!("{}-{mode}.pivco", input.name)), &encoded)
                    .expect("save stream");
            }
            let mut decoded = vec![0; input.data.len()];
            let n = pivco::decompress_bytes_into(&encoded, &mut decoded).expect("decode");
            assert_eq!(n, input.data.len());
            assert_eq!(decoded, input.data, "{}/{mode}", input.name);
            let mut output = Vec::new();
            let encode = if operation == "decode" {
                0.0
            } else {
                measure(fixed, &mut || {
                    output.clear();
                    pivco::compress_bytes_into(black_box(&input.data), options, &mut output)
                        .expect("encode");
                    black_box(&output);
                })
            };
            let decode = if operation == "encode" {
                0.0
            } else {
                measure(fixed, &mut || {
                    pivco::decompress_bytes_into(black_box(&encoded), &mut decoded)
                        .expect("decode");
                    black_box(&decoded);
                })
            };
            println!(
                "{}\t{mode}\t{}\t{}\t{encode:.1}\t{decode:.1}",
                input.name,
                input.data.len(),
                encoded.len()
            );
        }
    }
}
