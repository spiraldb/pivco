// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Divan microbenchmarks for the `pivco` codec (`PH`, `PHA`, `OP-PHA`): encode, full decode,
//! top-down `decode_value_at` (`scalar_at`), and spine-walking predicate evaluation.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::panic,
    clippy::unwrap_used
)]

use std::fmt::Display;
use std::fmt::Formatter;
use std::mem::MaybeUninit;

use divan::Bencher;
use divan::counter::ItemsCount;
use pivco::BlockReader;
use pivco::DecodeWorkspace;
use pivco::PivcoOptions;
use pivco::RankPredicate;
use pivco::Validity;
use pivco::compute_tree_max_ebits;
use pivco::encode_primitive_slice;
use rand::Rng;
use rand::SeedableRng as _;
use rand::rngs::StdRng;

fn main() {
    divan::main();
}

const THROUGHPUT_LEN: usize = 262_144;
const SCALAR_LEN: usize = 16_384;
const SCALAR_PROBES: usize = 256;

#[derive(Clone, Copy)]
enum Dist {
    SkewedGt,
    Zipf64,
}

impl Display for Dist {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SkewedGt => write!(f, "skewed_gt_u64"),
            Self::Zipf64 => write!(f, "zipf64_u32"),
        }
    }
}

#[derive(Clone, Copy)]
enum Mode {
    Ph,
    Pha,
    OpPha,
}

impl Mode {
    const fn options(self) -> PivcoOptions {
        match self {
            Self::Ph => PivcoOptions::ph(),
            Self::Pha => PivcoOptions::pha(),
            Self::OpPha => PivcoOptions::op_pha(),
        }
    }
}

impl Display for Mode {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ph => write!(f, "ph"),
            Self::Pha => write!(f, "pha"),
            Self::OpPha => write!(f, "op_pha"),
        }
    }
}

fn gen_skewed_gt(len: usize) -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(0x51C0_0001);
    (0..len)
        .map(|_| {
            let u = rng.random_range(0..1000u32);
            if u < 900 {
                0
            } else if u < 980 {
                1
            } else if u < 996 {
                2
            } else {
                rng.random_range(3..1_024)
            }
        })
        .collect()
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

fn headers_le_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn raw_le_bytes(words: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 8);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

#[derive(Clone, Copy)]
struct Case(Dist, Mode);

impl Display for Case {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.0, self.1)
    }
}

#[divan::bench(args = [
    Case(Dist::SkewedGt, Mode::Ph),
    Case(Dist::SkewedGt, Mode::Pha),
    Case(Dist::SkewedGt, Mode::OpPha),
    Case(Dist::Zipf64, Mode::Ph),
    Case(Dist::Zipf64, Mode::Pha),
    Case(Dist::Zipf64, Mode::OpPha),
])]
fn encode(bencher: Bencher, Case(dist, mode): Case) {
    let opts = mode.options();
    match dist {
        Dist::SkewedGt => {
            let vals = gen_skewed_gt(THROUGHPUT_LEN);
            bencher
                .counter(ItemsCount::new(THROUGHPUT_LEN))
                .bench_local(|| {
                    divan::black_box(
                        encode_primitive_slice(&vals, false, Validity::AllValid, opts).unwrap(),
                    )
                });
        }
        Dist::Zipf64 => {
            let vals = gen_zipf64(THROUGHPUT_LEN);
            bencher
                .counter(ItemsCount::new(THROUGHPUT_LEN))
                .bench_local(|| {
                    divan::black_box(
                        encode_primitive_slice(&vals, false, Validity::AllValid, opts).unwrap(),
                    )
                });
        }
    }
}

#[divan::bench(args = [
    Case(Dist::SkewedGt, Mode::Ph),
    Case(Dist::SkewedGt, Mode::Pha),
    Case(Dist::SkewedGt, Mode::OpPha),
    Case(Dist::Zipf64, Mode::Ph),
    Case(Dist::Zipf64, Mode::Pha),
    Case(Dist::Zipf64, Mode::OpPha),
])]
fn decode(bencher: Bencher, Case(dist, mode): Case) {
    let opts = mode.options();
    let enc = match dist {
        Dist::SkewedGt => encode_primitive_slice(
            &gen_skewed_gt(THROUGHPUT_LEN),
            false,
            Validity::AllValid,
            opts,
        )
        .unwrap(),
        Dist::Zipf64 => {
            encode_primitive_slice(&gen_zipf64(THROUGHPUT_LEN), false, Validity::AllValid, opts)
                .unwrap()
        }
    };
    let headers = headers_le_bytes(&enc.block_headers);
    let raw_bytes = raw_le_bytes(&enc.raw_bits);
    let max_ebits = compute_tree_max_ebits(&enc.tree);
    let reader = BlockReader {
        tree: &enc.tree,
        headers_bytes: &headers,
        tree_payload: &enc.tree_payload,
        raw_bits: &raw_bytes,
        tree_base_offset: 0,
        raw_base_word_offset: 0,
        block_shift: enc.block_shift,
        offset: 0,
        len: THROUGHPUT_LEN,
        last_block_len: enc.last_block_len,
        has_extra_bits: max_ebits > 0,
        max_ebits,
    };
    let bv = reader.block_values();
    let mut ws = DecodeWorkspace::for_tree(&enc.tree, bv);
    let mut out = vec![MaybeUninit::<u64>::uninit(); THROUGHPUT_LEN];

    bencher
        .counter(ItemsCount::new(THROUGHPUT_LEN))
        .bench_local(|| {
            let mut out_pos = 0usize;
            for b in 0..reader.num_blocks() {
                let n = reader.block_len(b);
                reader
                    .decode_range_into(b, 0, n, &mut ws, &mut out[out_pos..out_pos + n], |u| u)
                    .unwrap();
                out_pos += n;
            }
            divan::black_box(&out);
        });
}

#[divan::bench(args = [Mode::Ph, Mode::Pha, Mode::OpPha])]
fn scalar_at_scattered(bencher: Bencher, mode: Mode) {
    let enc = encode_primitive_slice(
        &gen_skewed_gt(SCALAR_LEN),
        false,
        Validity::AllValid,
        mode.options(),
    )
    .unwrap();
    let headers = headers_le_bytes(&enc.block_headers);
    let raw_bytes = raw_le_bytes(&enc.raw_bits);
    let max_ebits = compute_tree_max_ebits(&enc.tree);
    let reader = BlockReader {
        tree: &enc.tree,
        headers_bytes: &headers,
        tree_payload: &enc.tree_payload,
        raw_bits: &raw_bytes,
        tree_base_offset: 0,
        raw_base_word_offset: 0,
        block_shift: enc.block_shift,
        offset: 0,
        len: SCALAR_LEN,
        last_block_len: enc.last_block_len,
        has_extra_bits: max_ebits > 0,
        max_ebits,
    };
    let bv = reader.block_values();
    let mut rng = StdRng::seed_from_u64(0x5CA1_AA01);
    let probes: Vec<(usize, usize)> = (0..SCALAR_PROBES)
        .map(|_| {
            let idx = rng.random_range(0..SCALAR_LEN);
            (idx / bv, idx % bv)
        })
        .collect();

    bencher
        .counter(ItemsCount::new(SCALAR_PROBES))
        .bench_local(|| {
            let mut acc = 0u64;
            for &(b, p) in &probes {
                acc = acc.wrapping_add(reader.decode_value_at(b, p).unwrap());
            }
            divan::black_box(acc)
        });
}

#[divan::bench(args = [Mode::Pha, Mode::OpPha])]
fn compare_eq_zero(bencher: Bencher, mode: Mode) {
    let enc = encode_primitive_slice(
        &gen_skewed_gt(THROUGHPUT_LEN),
        false,
        Validity::AllValid,
        mode.options(),
    )
    .unwrap();
    let headers = headers_le_bytes(&enc.block_headers);
    let raw_bytes = raw_le_bytes(&enc.raw_bits);
    let max_ebits = compute_tree_max_ebits(&enc.tree);
    let reader = BlockReader {
        tree: &enc.tree,
        headers_bytes: &headers,
        tree_payload: &enc.tree_payload,
        raw_bits: &raw_bytes,
        tree_base_offset: 0,
        raw_base_word_offset: 0,
        block_shift: enc.block_shift,
        offset: 0,
        len: THROUGHPUT_LEN,
        last_block_len: enc.last_block_len,
        has_extra_bits: max_ebits > 0,
        max_ebits,
    };
    let rank0 = enc.tree.sym_to_rank()[0];

    bencher
        .counter(ItemsCount::new(THROUGHPUT_LEN))
        .bench_local(|| {
            divan::black_box(
                reader
                    .evaluate_spine_predicate(RankPredicate::Eq(rank0), false)
                    .unwrap(),
            )
        });
}
