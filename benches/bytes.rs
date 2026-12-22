// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Divan microbenchmarks for the `pivco` byte container's encode, decode, predicate pushdown, and
//! point access.

use std::fmt::Display;
use std::fmt::Formatter;

use divan::Bencher;
use pivco::ByteOptions;
use pivco::BytePredicate;
use pivco::EncodedBytes;
use pivco::JointEffort;
use rand::Rng;
use rand::SeedableRng as _;
use rand::rngs::StdRng;

fn main() {
    divan::main();
}

#[derive(Clone, Copy)]
enum Mode {
    Ph,
    Pha,
    OpPh,
    OpPha,
    PhaAuto,
    PhaExact,
}

const ALL_MODES: [Mode; 6] = [
    Mode::Ph,
    Mode::Pha,
    Mode::OpPh,
    Mode::OpPha,
    Mode::PhaAuto,
    Mode::PhaExact,
];

const OP_MODES: [Mode; 2] = [Mode::OpPh, Mode::OpPha];

fn modes(ci: &'static [Mode]) -> &'static [Mode] {
    if option_env!("PIVCO_BENCH_CI").is_some() {
        ci
    } else {
        &ALL_MODES
    }
}

impl Mode {
    const fn byte_options(self) -> ByteOptions {
        match self {
            Self::Ph => ByteOptions::ph(),
            Self::Pha => ByteOptions::pha(),
            Self::OpPh => ByteOptions::op_ph(),
            Self::OpPha => ByteOptions::op_pha(),
            Self::PhaAuto => ByteOptions::pha().with_joint_effort(JointEffort::Auto),
            Self::PhaExact => ByteOptions::pha().with_joint_effort(JointEffort::Exact),
        }
    }
}

impl Display for Mode {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ph => write!(f, "ph"),
            Self::Pha => write!(f, "pha"),
            Self::OpPh => write!(f, "op-ph"),
            Self::OpPha => write!(f, "op-pha"),
            Self::PhaAuto => write!(f, "pha-auto"),
            Self::PhaExact => write!(f, "pha-exact"),
        }
    }
}

fn gen_zipf64(len: usize) -> Vec<u32> {
    let mut rng = StdRng::seed_from_u64(0x51C0_0002);
    let mut weights = [0.0f64; 64];
    let mut sum = 0.0f64;
    for (i, w) in weights.iter_mut().enumerate() {
        *w = 1.0 / ((i + 1) as f64).powf(1.2);
        sum += *w;
    }
    let mut cdf = [0.0f64; 64];
    let mut acc = 0.0f64;
    for (i, &w) in weights.iter().enumerate() {
        acc += w / sum;
        cdf[i] = acc;
    }
    (0..len)
        .map(|_| {
            let u: f64 = rng.random();
            cdf.partition_point(|&c| c < u).min(63) as u32
        })
        .collect()
}

/// Input for the byte-container benchmarks: 128 KiB of word text, then 128 KiB of skewed
/// binary over a different alphabet, so the encoder builds a segment tree as it does on
/// executables and mixed files.
fn gen_mixed_bytes() -> Vec<u8> {
    const WORDS: [&str; 16] = [
        "the", "of", "and", "to", "in", "a", "is", "that", "for", "it", "as", "was", "with", "be",
        "by", "on",
    ];
    let mut rng = StdRng::seed_from_u64(0x51C0_0004);
    let mut out = Vec::with_capacity(2 * 131_072);
    while out.len() < 131_072 {
        out.extend_from_slice(WORDS[rng.random_range(0..WORDS.len())].as_bytes());
        out.push(if rng.random_range(0..12) == 0 {
            b'\n'
        } else {
            b' '
        });
    }
    out.truncate(131_072);
    let zipf = gen_zipf64(131_072);
    out.extend(
        zipf.iter()
            .map(|&z| (z as u8).wrapping_mul(37).wrapping_add(0x80)),
    );
    out
}

#[divan::bench(
    args = modes(&[Mode::Pha, Mode::OpPh, Mode::OpPha, Mode::PhaExact]),
    name = concat!("bytes_encode", env!("PIVCO_BENCH_SUFFIX")),
)]
#[expect(clippy::unwrap_used, reason = "benchmark setup and inputs are valid")]
fn bytes_encode(bencher: Bencher, mode: Mode) {
    let input = gen_mixed_bytes();
    let opts = mode.byte_options();
    let mut out = Vec::new();
    bencher
        .counter(divan::counter::BytesCount::new(input.len()))
        .bench_local(|| {
            out.clear();
            pivco::compress_bytes_into(divan::black_box(&input), opts, &mut out).unwrap();
            divan::black_box(&out);
        });
}

#[divan::bench(
    args = modes(&[Mode::OpPha]),
    name = concat!("bytes_decode", env!("PIVCO_BENCH_SUFFIX")),
)]
#[expect(clippy::unwrap_used, reason = "benchmark setup and inputs are valid")]
fn bytes_decode(bencher: Bencher, mode: Mode) {
    let input = gen_mixed_bytes();
    let encoded = pivco::compress_bytes(&input, mode.byte_options()).unwrap();
    let mut out = vec![0u8; input.len()];
    bencher
        .counter(divan::counter::BytesCount::new(input.len()))
        .bench_local(|| {
            pivco::decompress_bytes_into(divan::black_box(&encoded), &mut out).unwrap();
            divan::black_box(&out);
        });
}

#[divan::bench(
    args = modes(&[Mode::Ph, Mode::OpPha]),
    name = concat!("bytes_predicate", env!("PIVCO_BENCH_SUFFIX")),
)]
#[expect(clippy::unwrap_used, reason = "benchmark setup and inputs are valid")]
fn bytes_predicate(bencher: Bencher, mode: Mode) {
    let input = gen_mixed_bytes();
    let encoded = EncodedBytes::encode(&input, mode.byte_options()).unwrap();
    bencher
        .counter(divan::counter::BytesCount::new(input.len()))
        .bench_local(|| {
            divan::black_box(&encoded)
                .evaluate_predicate(divan::black_box(BytePredicate::Eq(b' ')))
                .unwrap()
        });
}

#[divan::bench(
    args = OP_MODES,
    name = concat!("bytes_range_predicate", env!("PIVCO_BENCH_SUFFIX")),
)]
#[expect(clippy::unwrap_used, reason = "benchmark setup and inputs are valid")]
fn bytes_range_predicate(bencher: Bencher, mode: Mode) {
    let input = gen_mixed_bytes();
    let encoded = EncodedBytes::encode(&input, mode.byte_options()).unwrap();
    bencher
        .counter(divan::counter::BytesCount::new(input.len()))
        .bench_local(|| {
            divan::black_box(&encoded)
                .evaluate_predicate(divan::black_box(BytePredicate::Lt(b'm')))
                .unwrap()
        });
}

#[divan::bench(
    args = modes(&[Mode::Ph, Mode::OpPha]),
    name = concat!("bytes_get", env!("PIVCO_BENCH_SUFFIX")),
)]
#[expect(clippy::unwrap_used, reason = "benchmark setup and inputs are valid")]
fn bytes_get(bencher: Bencher, mode: Mode) {
    let input = gen_mixed_bytes();
    let encoded = EncodedBytes::encode(&input, mode.byte_options()).unwrap();
    let mut rng = StdRng::seed_from_u64(0x51C0_0006);
    let indices: Vec<usize> = (0..256).map(|_| rng.random_range(0..input.len())).collect();
    bencher
        .counter(divan::counter::ItemsCount::new(indices.len()))
        .bench_local(|| {
            let encoded = divan::black_box(&encoded);
            for &idx in divan::black_box(&indices) {
                divan::black_box(encoded.get(idx).unwrap());
            }
        });
}
