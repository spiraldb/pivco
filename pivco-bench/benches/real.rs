// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! `pivco` against the C `pivco-huffman` on real data: byte container encode and decode on real
//! files.
//!
//! Each `pivco` benchmark has a C twin with the same arguments: the byte container against
//! `pivcohuf_compress_ex` / `pivcohuf_decompress` in both `PH` and `PHA` modes. Integer decode
//! joins when `pivco` has it. Inputs come from `scripts/fetch-bench-data.sh`; see
//! `BENCHMARKING.md`.
//!
//! The C twins run under a plain `cargo bench` only. CodSpeed tracks `pivco` alone, and the
//! `bench/vs-c` pull request label compares the two with `examples/vs_c.rs` instead.

#![allow(clippy::unwrap_used)]

use std::fmt::Display;
use std::fmt::Formatter;

use divan::Bencher;
use divan::counter::BytesCount;
use pivco::ByteOptions;
use pivco_bench::Input;
use pivco_bench::byte_inputs;

fn main() {
    divan::main();
}

#[derive(Clone, Copy)]
enum Mode {
    Ph,
    Pha,
}

impl Display for Mode {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ph => write!(f, "ph"),
            Self::Pha => write!(f, "pha"),
        }
    }
}

/// One input in one mode, named `<input>/<mode>` in reports.
#[derive(Clone, Copy)]
struct Case<T: 'static> {
    input: &'static Input<T>,
    mode: Mode,
}

impl<T> Display for Case<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.input.name, self.mode)
    }
}

fn cases<T>(inputs: &'static [Input<T>]) -> Vec<Case<T>> {
    inputs
        .iter()
        .flat_map(|input| [Mode::Ph, Mode::Pha].map(|mode| Case { input, mode }))
        .collect()
}

fn byte_cases() -> Vec<Case<u8>> {
    cases(byte_inputs())
}

const fn byte_options(mode: Mode) -> ByteOptions {
    match mode {
        Mode::Ph => ByteOptions::ph(),
        Mode::Pha => ByteOptions::pha(),
    }
}

#[divan::bench(args = byte_cases(), name = concat!("bytes_encode", env!("PIVCO_BENCH_SUFFIX")))]
fn bytes_encode(bencher: Bencher, case: Case<u8>) {
    let input = &case.input.data;
    let opts = byte_options(case.mode);
    let mut out = Vec::new();
    bencher
        .counter(BytesCount::new(input.len()))
        .bench_local(|| {
            out.clear();
            pivco::compress_bytes_into(divan::black_box(input), opts, &mut out).unwrap();
            divan::black_box(&out);
        });
}

#[divan::bench(args = byte_cases(), name = concat!("bytes_decode", env!("PIVCO_BENCH_SUFFIX")))]
fn bytes_decode(bencher: Bencher, case: Case<u8>) {
    let input = &case.input.data;
    let encoded = pivco::compress_bytes(input, byte_options(case.mode)).unwrap();
    let mut out = vec![0u8; input.len()];
    assert_eq!(
        pivco::decompress_bytes_into(&encoded, &mut out).unwrap(),
        input.len()
    );
    assert!(out == *input, "{case}: round trip mismatch");
    bencher
        .counter(BytesCount::new(input.len()))
        .bench_local(|| {
            pivco::decompress_bytes_into(divan::black_box(&encoded), &mut out).unwrap();
            divan::black_box(&out);
        });
}

#[cfg(all(pivco_c, not(codspeed)))]
#[divan::bench(args = byte_cases(), name = concat!("c_bytes_encode", env!("PIVCO_BENCH_SUFFIX")))]
fn c_bytes_encode(bencher: Bencher, case: Case<u8>) {
    use pivco_bench::c;
    let input = &case.input.data;
    let pha = matches!(case.mode, Mode::Pha);
    let mut out = vec![0u8; c::compress_bound(input.len())];
    bencher
        .counter(BytesCount::new(input.len()))
        .bench_local(|| divan::black_box(c::compress(divan::black_box(input), pha, &mut out)));
}

#[cfg(all(pivco_c, not(codspeed)))]
#[divan::bench(args = byte_cases(), name = concat!("c_bytes_decode", env!("PIVCO_BENCH_SUFFIX")))]
fn c_bytes_decode(bencher: Bencher, case: Case<u8>) {
    use pivco_bench::c;
    let input = &case.input.data;
    let mut encoded = vec![0u8; c::compress_bound(input.len())];
    let len = c::compress(input, matches!(case.mode, Mode::Pha), &mut encoded);
    encoded.truncate(len);
    let mut out = vec![0u8; input.len()];
    assert_eq!(c::decompress(&encoded, &mut out), input.len());
    assert!(out == *input, "{case}: round trip mismatch");
    bencher
        .counter(BytesCount::new(input.len()))
        .bench_local(|| {
            divan::black_box(c::decompress(divan::black_box(&encoded), &mut out));
            divan::black_box(&out);
        });
}
