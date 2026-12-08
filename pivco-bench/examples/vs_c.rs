// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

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
    use pivco::ShallowDepth;
    use pivco_bench::byte_inputs;
    use pivco_bench::c;

    let samples = env_usize("PIVCO_VS_C_SAMPLES", 21);
    let batch_ns = env_usize("PIVCO_VS_C_BATCH_MS", 2) as f64 * 1e6;
    let source_offset = env_usize("PIVCO_VS_C_SRC_OFFSET", 0);
    let output_offset = env_usize("PIVCO_VS_C_DST_OFFSET", 0);
    eprintln!("BUFFER_ALIGNMENT\t{source_offset}\t{output_offset}");

    let inputs = byte_inputs();
    assert!(
        !inputs.is_empty(),
        "no inputs: run scripts/fetch-bench-data.sh"
    );
    let selected_inputs = selection("PIVCO_VS_C_INPUTS");
    if let Some(names) = &selected_inputs {
        assert!(
            names
                .iter()
                .all(|name| inputs.iter().any(|input| input.name == *name)),
            "unknown input selection"
        );
    }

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
        (
            "ph-sampled",
            ByteOptions::ph().with_sampled_histograms(true),
        ),
        (
            "pha-sampled",
            ByteOptions::pha().with_sampled_histograms(true),
        ),
        (
            "shallow-d3",
            ByteOptions::ph()
                .with_joint_effort(JointEffort::Shallow(ShallowDepth::D3))
                .with_sampled_histograms(true),
        ),
        (
            "shallow-d2",
            ByteOptions::ph()
                .with_joint_effort(JointEffort::Shallow(ShallowDepth::D2))
                .with_sampled_histograms(true),
        ),
        (
            "shallow-d1",
            ByteOptions::ph()
                .with_joint_effort(JointEffort::Shallow(ShallowDepth::D1))
                .with_sampled_histograms(true),
        ),
        (
            "shallow-d0",
            ByteOptions::ph()
                .with_joint_effort(JointEffort::Shallow(ShallowDepth::D0))
                .with_sampled_histograms(true),
        ),
    ];
    let selected_modes = selection("PIVCO_VS_C_MODES");
    if let Some(names) = &selected_modes {
        assert!(
            names
                .iter()
                .all(|name| modes.iter().any(|(mode, _)| mode == name)),
            "unknown mode selection"
        );
    }
    for input in inputs {
        if selected_inputs
            .as_ref()
            .is_some_and(|names| !names.contains(&input.name))
        {
            continue;
        }
        let data = &input.data[..];
        for (mode, opts) in modes {
            if selected_modes
                .as_ref()
                .is_some_and(|names| !names.iter().any(|name| name == mode))
            {
                continue;
            }
            let c_effort = match opts.joint_effort {
                JointEffort::Shallow(_) => JointEffort::Plain,
                other => other,
            };
            let ours_encoded = pivco::compress_bytes(data, opts).unwrap();
            if let Some(path) = std::env::var_os("PIVCO_VS_C_WIRE_PATH") {
                std::fs::write(path, &ours_encoded).expect("write encoded fixture");
            }
            let mut c_encoded = vec![0u8; c::compress_bound(data.len())];
            let c_size = c::compress_with_effort(data, opts.pha_enabled, c_effort, &mut c_encoded);
            c_encoded.truncate(c_size);

            let mut ours_out = Vec::new();
            let mut c_out = vec![0u8; c::compress_bound(data.len())];
            let (ours_encode, c_encode) = time_pair(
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
                        c_effort,
                        &mut c_out,
                    ));
                },
            );

            let ours_wire = DecodeBuffer::with_bytes(&ours_encoded, source_offset);
            let c_wire = DecodeBuffer::with_bytes(&c_encoded, source_offset);
            let mut ours_dec = DecodeBuffer::new(data.len(), output_offset);
            let mut c_dec = DecodeBuffer::new(data.len(), output_offset);
            assert_eq!(
                pivco::decompress_bytes_into(ours_wire.as_slice(), ours_dec.as_mut_slice())
                    .unwrap(),
                data.len()
            );
            assert!(
                ours_dec.as_slice() == data,
                "{}/{mode}: pivco round trip",
                input.name
            );
            assert_eq!(
                c::decompress(c_wire.as_slice(), c_dec.as_mut_slice()),
                data.len()
            );
            assert!(
                c_dec.as_slice() == data,
                "{}/{mode}: C round trip",
                input.name
            );
            let (ours_decode, c_decode) = time_pair(
                samples,
                batch_ns,
                || {
                    pivco::decompress_bytes_into(
                        black_box(ours_wire.as_slice()),
                        ours_dec.as_mut_slice(),
                    )
                    .unwrap();
                    black_box(ours_dec.as_slice());
                },
                || {
                    black_box(c::decompress(
                        black_box(c_wire.as_slice()),
                        c_dec.as_mut_slice(),
                    ));
                    black_box(c_dec.as_slice());
                },
            );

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
) -> (f64, f64) {
    let iters_a = calibrate(batch_ns, &mut a);
    let iters_b = calibrate(batch_ns, &mut b);
    let mut ta = Vec::with_capacity(samples);
    let mut tb = Vec::with_capacity(samples);
    for s in 0..samples {
        if s & 1 == 0 {
            ta.push(batch(iters_a, &mut a));
            tb.push(batch(iters_b, &mut b));
        } else {
            tb.push(batch(iters_b, &mut b));
            ta.push(batch(iters_a, &mut a));
        }
    }
    (median(ta), median(tb))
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

/// Optional comma-separated selections retain the ordinary workload and names.
#[cfg(pivco_c)]
fn selection(name: &str) -> Option<Vec<String>> {
    let value = std::env::var(name).ok()?;
    let names: Vec<String> = value.split(',').map(|x| x.trim().to_owned()).collect();
    assert!(
        names.iter().all(|x| !x.is_empty()),
        "empty benchmark selection"
    );
    Some(names)
}

/// Identical page offsets make decode comparisons independent of the allocator's
/// state after encoding. Both libraries receive exactly the same requested offset.
#[cfg(pivco_c)]
struct DecodeBuffer {
    storage: Vec<u8>,
    start: usize,
    len: usize,
}

#[cfg(pivco_c)]
impl DecodeBuffer {
    fn new(len: usize, offset: usize) -> Self {
        assert!(offset < 4096, "decode offset must fit in a page");
        // Leave initialized guard bytes beyond the logical encoded/output slice.
        let storage = vec![0u8; len + 3 * 4096];
        let start = storage.as_ptr().align_offset(4096) + offset;
        assert_eq!((storage.as_ptr() as usize + start) % 4096, offset);
        Self {
            storage,
            start,
            len,
        }
    }

    fn with_bytes(bytes: &[u8], offset: usize) -> Self {
        let mut buffer = Self::new(bytes.len(), offset);
        buffer.as_mut_slice().copy_from_slice(bytes);
        buffer
    }

    fn as_slice(&self) -> &[u8] {
        &self.storage[self.start..self.start + self.len]
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.storage[self.start..self.start + self.len]
    }
}
