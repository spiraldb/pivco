// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Divan microbenchmarks for the `pivco` codec (`PH`, `PHA`, `OP-PHA`): encode, full decode,
//! top-down `decode_value_at` (`scalar_at`), spine-walking predicate evaluation, and the byte
//! container's encode and decode.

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

    const fn byte_options(self) -> pivco::ByteOptions {
        match self {
            Self::Ph => pivco::ByteOptions::ph(),
            Self::Pha => pivco::ByteOptions::pha(),
            Self::OpPha => pivco::ByteOptions::op_pha(),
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

#[divan::bench(
    args = [
    Case(Dist::SkewedGt, Mode::Ph),
    Case(Dist::SkewedGt, Mode::Pha),
    Case(Dist::SkewedGt, Mode::OpPha),
    Case(Dist::Zipf64, Mode::Ph),
    Case(Dist::Zipf64, Mode::Pha),
    Case(Dist::Zipf64, Mode::OpPha),
],
    name = concat!("encode", env!("PIVCO_BENCH_SUFFIX")),
)]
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

#[divan::bench(
    args = [
    Case(Dist::SkewedGt, Mode::Ph),
    Case(Dist::SkewedGt, Mode::Pha),
    Case(Dist::SkewedGt, Mode::OpPha),
    Case(Dist::Zipf64, Mode::Ph),
    Case(Dist::Zipf64, Mode::Pha),
    Case(Dist::Zipf64, Mode::OpPha),
],
    name = concat!("decode", env!("PIVCO_BENCH_SUFFIX")),
)]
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

#[divan::bench(
    args = [Mode::Ph, Mode::Pha, Mode::OpPha],
    name = concat!("scalar_at_scattered", env!("PIVCO_BENCH_SUFFIX")),
)]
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

#[divan::bench(
    args = [Mode::Pha, Mode::OpPha],
    name = concat!("compare_eq_zero", env!("PIVCO_BENCH_SUFFIX")),
)]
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

/// Value distributions whose decode time is dominated by the verbatim `raw_bits` tail rather
/// than the wavelet-tree symbols.
#[derive(Clone, Copy)]
enum RawDist {
    /// Mixed magnitudes below `2^16`: many symbols with `4..=14` raw bits.
    Geom16U32,
    /// Uniform below `2^31`, decoded as `u32`.
    Uniform31U32,
    /// The same values as [`Self::Uniform31U32`], decoded as `u64`.
    Uniform31U64,
    /// Uniform below `2^56`, the widest raw fields on the fast path.
    Uniform56U64,
}

impl Display for RawDist {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Geom16U32 => write!(f, "geom16_u32"),
            Self::Uniform31U32 => write!(f, "uniform31_u32"),
            Self::Uniform31U64 => write!(f, "uniform31_u64"),
            Self::Uniform56U64 => write!(f, "uniform56_u64"),
        }
    }
}

fn gen_raw_dist(dist: RawDist, len: usize) -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(0x51C0_0003);
    (0..len)
        .map(|_| match dist {
            RawDist::Geom16U32 => {
                let bits = rng.random_range(0..=16u32);
                rng.random_range(0..(1u64 << bits))
            }
            RawDist::Uniform31U32 | RawDist::Uniform31U64 => rng.random_range(0..(1u64 << 31)),
            RawDist::Uniform56U64 => rng.random_range(0..(1u64 << 56)),
        })
        .collect()
}

fn bench_decode_values<T: Copy>(
    bencher: Bencher,
    enc: &pivco::EncodedPivcoBuffers,
    map_out: impl Copy + Fn(u64) -> T,
) {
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
    let mut ws = DecodeWorkspace::for_tree(&enc.tree, reader.block_values());
    let mut out = vec![MaybeUninit::<T>::uninit(); THROUGHPUT_LEN];

    bencher
        .counter(ItemsCount::new(THROUGHPUT_LEN))
        .bench_local(|| {
            let mut out_pos = 0usize;
            for b in 0..reader.num_blocks() {
                let n = reader.block_len(b);
                reader
                    .decode_range_into(b, 0, n, &mut ws, &mut out[out_pos..out_pos + n], map_out)
                    .unwrap();
                out_pos += n;
            }
            divan::black_box(&out);
        });
}

#[divan::bench(
    args = [
    RawDist::Geom16U32,
    RawDist::Uniform31U32,
    RawDist::Uniform31U64,
    RawDist::Uniform56U64,
],
    name = concat!("decode_raw_bits", env!("PIVCO_BENCH_SUFFIX")),
)]
fn decode_raw_bits(bencher: Bencher, dist: RawDist) {
    let vals = gen_raw_dist(dist, THROUGHPUT_LEN);
    let opts = PivcoOptions::pha();
    match dist {
        RawDist::Geom16U32 | RawDist::Uniform31U32 => {
            let vals: Vec<u32> = vals.iter().map(|&v| v as u32).collect();
            let enc = encode_primitive_slice(&vals, false, Validity::AllValid, opts).unwrap();
            bench_decode_values(bencher, &enc, |u| u as u32);
        }
        RawDist::Uniform31U64 | RawDist::Uniform56U64 => {
            let enc = encode_primitive_slice(&vals, false, Validity::AllValid, opts).unwrap();
            bench_decode_values(bencher, &enc, |u| u);
        }
    }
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
    args = [Mode::Ph, Mode::Pha],
    name = concat!("bytes_encode", env!("PIVCO_BENCH_SUFFIX")),
)]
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
    args = [Mode::Ph, Mode::Pha],
    name = concat!("bytes_decode", env!("PIVCO_BENCH_SUFFIX")),
)]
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
