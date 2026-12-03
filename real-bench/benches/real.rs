// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! `pivco` against the C `pivco-huffman` on real data: byte container encode and decode on real
//! files, and integer decode on real columns.
//!
//! Each `pivco` benchmark has a C twin with the same arguments where C has an equivalent: the
//! byte container against `pivcohuf_compress_ex` / `pivcohuf_decompress`. C has no integer
//! codec, so the integer columns whose range fits a byte are also byte inputs (`hits.*.u8`), and
//! `int_decode` runs for `pivco` only. Inputs come from `scripts/fetch-bench-data.sh`; see
//! `BENCHMARKING.md`.

#![allow(clippy::unwrap_used)]

use std::fmt::Display;
use std::fmt::Formatter;
use std::mem::MaybeUninit;

use divan::Bencher;
use divan::counter::BytesCount;
use divan::counter::ItemsCount;
use pivco::BlockReader;
use pivco::ByteOptions;
use pivco::DecodeWorkspace;
use pivco::PivcoOptions;
use pivco::Validity;
use pivco::encode_primitive_slice;
use pivco_real_bench::Input;
use pivco_real_bench::byte_inputs;
use pivco_real_bench::int_inputs;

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

fn int_cases() -> Vec<Case<u64>> {
    cases(int_inputs())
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

#[cfg(pivco_c)]
#[divan::bench(args = byte_cases(), name = concat!("c_bytes_encode", env!("PIVCO_BENCH_SUFFIX")))]
fn c_bytes_encode(bencher: Bencher, case: Case<u8>) {
    use pivco_real_bench::c;
    let input = &case.input.data;
    let pha = matches!(case.mode, Mode::Pha);
    let mut out = vec![0u8; c::compress_bound(input.len())];
    bencher
        .counter(BytesCount::new(input.len()))
        .bench_local(|| divan::black_box(c::compress(divan::black_box(input), pha, &mut out)));
}

#[cfg(pivco_c)]
#[divan::bench(args = byte_cases(), name = concat!("c_bytes_decode", env!("PIVCO_BENCH_SUFFIX")))]
fn c_bytes_decode(bencher: Bencher, case: Case<u8>) {
    use pivco_real_bench::c;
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

fn le_bytes<const N: usize, W: Copy>(words: &[W], to_le: fn(W) -> [u8; N]) -> Vec<u8> {
    words.iter().flat_map(|&w| to_le(w)).collect()
}

/// Full decode of an integer column through `BlockReader`, into `u64`.
#[divan::bench(args = int_cases(), name = concat!("int_decode", env!("PIVCO_BENCH_SUFFIX")))]
fn int_decode(bencher: Bencher, case: Case<u64>) {
    let values = &case.input.data;
    let len = values.len();
    let opts = match case.mode {
        Mode::Ph => PivcoOptions::ph(),
        Mode::Pha => PivcoOptions::pha(),
    };
    let enc = encode_primitive_slice(values, false, Validity::AllValid, opts).unwrap();
    let headers = le_bytes(&enc.block_headers, u32::to_le_bytes);
    let raw_bits = le_bytes(&enc.raw_bits, u64::to_le_bytes);
    let reader = BlockReader {
        tree: &enc.tree,
        headers_bytes: &headers,
        tree_payload: &enc.tree_payload,
        raw_bits: &raw_bits,
        tree_base_offset: 0,
        raw_base_word_offset: 0,
        block_shift: enc.block_shift,
        offset: 0,
        len,
        last_block_len: enc.last_block_len,
    };
    let mut ws = DecodeWorkspace::for_tree(&enc.tree, reader.block_values());
    let mut out = vec![MaybeUninit::<u64>::uninit(); len];
    let mut decode = |out: &mut [MaybeUninit<u64>]| {
        let mut pos = 0;
        for b in 0..reader.num_blocks() {
            let n = reader.block_len(b);
            reader
                .decode_range_into(b, 0, n, &mut ws, &mut out[pos..pos + n], |u| u)
                .unwrap();
            pos += n;
        }
    };
    decode(&mut out);
    // SAFETY: the decode above wrote all `len` values.
    let decoded = unsafe { &*(std::ptr::from_ref::<[MaybeUninit<u64>]>(&out) as *const [u64]) };
    assert!(decoded == values.as_slice(), "{case}: round trip mismatch");
    bencher.counter(ItemsCount::new(len)).bench_local(|| {
        decode(&mut out);
        divan::black_box(&out);
    });
}
