// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Runs every fuzz target on a fixed set of pseudo-random inputs, so that `cargo test` catches a
//! broken harness, and a regression on any of these inputs, without libFuzzer or nightly.

use pivco_fuzz::generate::SplitMix64;

/// Inputs per target. Each is a few hundred random bytes, so the structured targets build small
/// trees and streams; libFuzzer explores the rest.
const CASES: u64 = 300;

fn inputs() -> impl Iterator<Item = Vec<u8>> {
    (0..CASES).map(|seed| {
        let mut rng = SplitMix64::new(seed);
        let len = rng.below(600) as usize;
        (0..len).map(|_| rng.next_u64() as u8).collect()
    })
}

fn run(target: fn(&[u8]) -> bool) {
    let kept = inputs().filter(|data| target(data)).count();
    assert!(kept > 0, "the generator rejected every input");
}

#[test]
fn valid_bytes() {
    run(pivco_fuzz::bytes::valid_bytes);
}

#[test]
fn valid_int() {
    run(pivco_fuzz::int::valid_int);
}

#[test]
fn bytes_roundtrip() {
    run(pivco_fuzz::bytes::bytes_roundtrip);
}

#[test]
fn int_roundtrip() {
    run(pivco_fuzz::int::int_roundtrip);
}

#[test]
fn corrupt_bytes() {
    run(pivco_fuzz::parse::corrupt_bytes);
}

#[test]
fn parse() {
    for data in inputs() {
        pivco_fuzz::parse::parse(&data);
    }
}
