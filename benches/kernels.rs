// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Kernel matrix: one decode cell per decode pattern that carries real decode time.
//!
//! Each cell forces a tree with `PivcoTree::from_bytes`, encodes a deterministic synthetic
//! stream with it, and times `BytesView::decode_into_with_workspace` on the pre-parsed view, so
//! one decode op (`pivco::cost::Op`) dominates the measured time. A kernel change then shows in
//! its own cell on every benchmark leg instead of spread across end-to-end cases.
//!
//! Vector children that should cost as little as possible are leaf pairs whose second symbol
//! never occurs: their bitmap is all zero, so each decodes as one fill.
//!
//! Set `PIVCO_KERNEL_SHARES=1` to print each cell's cost-model share per target at setup.

#![allow(clippy::unwrap_used)]

use std::fmt::Display;
use std::fmt::Formatter;
use std::fmt::Write as _;

use divan::Bencher;
use divan::counter::BytesCount;
use pivco::BitmapMarker;
use pivco::ByteOptions;
use pivco::DecodeWorkspace;
use pivco::EncodedBytes;
use pivco::PivcoTree;
use pivco::cost::Model;
use pivco::cost::Op;
use pivco::cost::Target;
use pivco::histogram;

fn main() {
    divan::main();
}

/// `SplitMix64`, inline so a `rand` update cannot change the streams.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// True with probability `num / 1024`.
    fn chance(&mut self, num: u64) -> bool {
        (self.next() >> 32) % 1024 < num
    }

    fn below(&mut self, n: u64) -> u8 {
        ((self.next() >> 32) % n) as u8
    }
}

/// Distinct symbols for each subtree: a bijection on bytes, offset by `base`.
const fn sym(base: u8, i: u8) -> u8 {
    base.wrapping_add(i).wrapping_mul(37).wrapping_add(11)
}

fn leaf(s: u8) -> Vec<u8> {
    vec![0, s]
}

fn node(left: Vec<u8>, right: Vec<u8>) -> Vec<u8> {
    let mut v = vec![1];
    v.extend(left);
    v.extend(right);
    v
}

/// Flat subtree of depth `d` (`0x10` marks a vertical layout).
fn flat(d: u8, vertical: bool, base: u8) -> Vec<u8> {
    let mut v = vec![d | if vertical { 0x10 } else { 0 }];
    v.extend((0..1u16 << d).map(|i| sym(base, i as u8)));
    v
}

/// A vector child that decodes as one fill: symbol `unused` never occurs.
fn fill(s: u8, unused: u8) -> Vec<u8> {
    node(leaf(s), leaf(unused))
}

fn balanced(lo: u8, n: u8) -> Vec<u8> {
    if n == 1 {
        leaf(sym(0, lo))
    } else {
        node(balanced(lo, n / 2), balanced(lo + n / 2, n / 2))
    }
}

/// Expected root bitmap marker of every block.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Root {
    Raw,
    Rans,
    /// Every bit zero: the block is one fill of the left leaf.
    AllZero,
    /// A flat root has no bitmap header.
    Flat,
}

#[derive(Clone, Copy)]
struct Cell {
    op: &'static str,
    variant: &'static str,
    tree: fn() -> Vec<u8>,
    data: fn(&mut Rng) -> u8,
    block: usize,
    blocks: usize,
    pha: bool,
    root: Root,
    /// Cost-model ops this cell isolates, for `PIVCO_KERNEL_SHARES`.
    measures: fn(Op) -> bool,
}

impl Display for Cell {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.op, self.variant)
    }
}

const KIB: usize = 1024;

fn two_vector_tree() -> Vec<u8> {
    node(fill(1, 2), fill(3, 4))
}

/// 37.5% right.
fn two_vector_data(r: &mut Rng) -> u8 {
    if r.chance(384) { 3 } else { 1 }
}

fn is_two_vector(op: Op) -> bool {
    op == Op::TwoVectors
}

fn pair_tree() -> Vec<u8> {
    node(leaf(0), leaf(1))
}

fn is_rans(op: Op) -> bool {
    op == Op::Rans
}

const fn two_vector(variant: &'static str, block: usize, blocks: usize) -> Cell {
    Cell {
        op: "two-vector",
        variant,
        tree: two_vector_tree,
        data: two_vector_data,
        block,
        blocks,
        pha: false,
        root: Root::Raw,
        measures: is_two_vector,
    }
}

const fn rans(variant: &'static str, data: fn(&mut Rng) -> u8) -> Cell {
    Cell {
        op: "rans",
        variant,
        tree: pair_tree,
        data,
        block: 32 * KIB,
        blocks: 8,
        pha: true,
        root: Root::Rans,
        measures: is_rans,
    }
}

/// A flat root of depth `D`, uniform codes.
const fn flat_root<const D: u8, const V: bool>(variant: &'static str) -> Cell {
    Cell {
        op: "flat",
        variant,
        tree: || flat(D, V, 0),
        data: |r| sym(0, r.below(1 << D)),
        block: 32 * KIB,
        blocks: 8,
        pha: false,
        root: Root::Flat,
        measures: |op| matches!(op, Op::Flat(_) | Op::Vertical(_)),
    }
}

// BENCHMARKING.md gives each cell's reason and the patterns left out.
const CELLS: &[Cell] = &[
    // Largest decode op. Fixed tree and one node size, unlike Dickens/pha.
    two_vector("32k", 32 * KIB, 8),
    // 4 MiB output: the only cell beyond L2, for prefetch and store changes.
    two_vector("4m", 32 * KIB, 128),
    // Non-zero constant, dense vector (hits.OS shape): AVX2 non-ZERO and NEON dense kernels.
    Cell {
        op: "one-vector",
        variant: "dense",
        tree: || node(leaf(0x2c), fill(1, 2)),
        data: |r| if r.chance(512) { 1 } else { 0x2c },
        block: 32 * KIB,
        blocks: 8,
        pha: false,
        root: Root::Raw,
        measures: |op| op == Op::OneVector,
    },
    // 1/128 vector, below both sparse gates: AVX2 and NEON sparse merges.
    Cell {
        op: "one-vector",
        variant: "sparse",
        tree: || node(leaf(0), fill(1, 2)),
        data: |r| u8::from(r.chance(8)),
        block: 32 * KIB,
        blocks: 8,
        pha: false,
        root: Root::Raw,
        measures: |op| matches!(op, Op::OneVector | Op::SparseMerge),
    },
    // AVX-512 fused root merge with a horizontal four-bit left child. The right child needs body
    // bytes (a fill leaves no slack and disables the fused path), so it is a Flat2.
    Cell {
        op: "fused4",
        variant: "32k",
        tree: || node(flat(4, false, 0), flat(2, false, 64)),
        data: |r| {
            if r.chance(256) {
                sym(64, r.below(4))
            } else {
                sym(0, r.below(16))
            }
        },
        block: 32 * KIB,
        blocks: 8,
        pha: false,
        root: Root::Raw,
        measures: |op| op == Op::Fused4,
    },
    // Zero constant beside a 2.9% vector (AdvEngineID): AVX2 ZERO and NEON sparse-band merges.
    // Forced-tree twin of ph_d3_decode_into[hits.AdvEngineID.u8].
    Cell {
        op: "one-vector",
        variant: "zero",
        tree: || node(leaf(0), fill(1, 2)),
        data: |r| u8::from(r.chance(30)),
        block: 32 * KIB,
        blocks: 8,
        pha: false,
        root: Root::Raw,
        measures: |op| matches!(op, Op::OneVector | Op::SparseMerge),
    },
    // Leaf-pair merge of a raw bitmap at IsRefresh's 49% minority. Forced-tree twin of
    // bytes_decode[hits.IsRefresh.u8/ph].
    Cell {
        op: "pair",
        variant: "raw",
        tree: pair_tree,
        data: |r| u8::from(r.chance(500)),
        block: 32 * KIB,
        blocks: 8,
        pha: false,
        root: Root::Raw,
        measures: |op| op == Op::Pair,
    },
    // rANS root bitmap at AdvEngineID's density, under the cheapest consumer (a leaf pair).
    rans("p03", |r| u8::from(r.chance(31))),
    // rANS root bitmap under a zero-constant one-vector merge, AdvEngineID's root. Forced-tree
    // twin of bytes_decode[hits.AdvEngineID.u8/pha].
    Cell {
        op: "rans",
        variant: "one-vector",
        tree: || node(leaf(0), fill(1, 2)),
        data: |r| u8::from(r.chance(30)),
        block: 32 * KIB,
        blocks: 8,
        pha: true,
        root: Root::Rans,
        measures: |op| matches!(op, Op::Rans | Op::OneVector | Op::SparseMerge),
    },
    // All-zero root bitmap on CounterID's tree: each block is one 32 KiB fill. Forced-tree twin
    // of bytes_decode[hits.CounterID.u8/pha], whose constant blocks decode this way.
    Cell {
        op: "fill",
        variant: "32k",
        tree: || node(leaf(21), node(leaf(0), leaf(3))),
        data: |_| 21,
        block: 32 * KIB,
        blocks: 8,
        pha: true,
        root: Root::AllZero,
        measures: |op| op == Op::Fill,
    },
    flat_root::<2, false>("h2"),
    flat_root::<3, false>("h3"),
    flat_root::<4, false>("h4"),
    flat_root::<5, false>("h5"),
    flat_root::<6, false>("h6"),
    flat_root::<7, false>("h7"),
    flat_root::<3, true>("v3"),
    flat_root::<4, true>("v4"),
    flat_root::<5, true>("v5"),
    flat_root::<6, true>("v6"),
    flat_root::<7, true>("v7"),
    // 128 node visits per 4 KiB block, most under 64 rows: per-node parse, dispatch and tails.
    Cell {
        op: "node",
        variant: "small",
        tree: || node(leaf(200), balanced(0, 128)),
        data: |r| {
            if r.chance(128) {
                sym(0, r.below(128))
            } else {
                200
            }
        },
        block: 4 * KIB,
        blocks: 16,
        pha: false,
        root: Root::Raw,
        measures: |op| matches!(op, Op::Node | Op::Tail),
    },
];

fn encode(cell: &Cell, tree: &PivcoTree, data: &[u8]) -> EncodedBytes {
    let opts = ByteOptions::ph()
        .with_pha(cell.pha)
        .with_block_size(cell.block)
        .with_segment_blocks(0);
    let encoded = EncodedBytes::encode_with_tree(data, tree.clone(), opts).unwrap();
    let view = encoded.as_view();
    assert_eq!(view.num_blocks(), cell.blocks, "{cell}");
    for b in 0..view.num_blocks() {
        assert!(!view.block_is_raw(b), "{cell}: block {b} is stored raw");
        let headers = view.block(b).headers;
        let root = headers
            .first()
            .map(|&m| BitmapMarker::from_byte(m).unwrap());
        let found = match root {
            None => Some(Root::Flat),
            Some(BitmapMarker::Raw) => Some(Root::Raw),
            Some(BitmapMarker::Rans { .. }) => Some(Root::Rans),
            Some(BitmapMarker::AllZero) => Some(Root::AllZero),
            Some(_) => None,
        };
        assert!(
            found == Some(cell.root),
            "{cell}: block {b} has the wrong root marker"
        );
    }
    encoded
}

fn estimate(target: Target, cell: &Cell, tree: &PivcoTree, block: &[u8]) -> pivco::cost::Estimate {
    Model::new(target)
        .estimate(tree, &histogram(block), block.len(), cell.pha)
        .unwrap()
}

fn print_shares(cell: &Cell, tree: &PivcoTree, block: &[u8]) {
    let mut line = format!("{cell}:");
    for (target, name) in [
        (Target::Avx512, "avx512"),
        (Target::Avx2, "avx2"),
        (Target::Neon, "neon"),
    ] {
        let est = estimate(target, cell, tree, block);
        let hit: f64 = est
            .steps
            .iter()
            .filter(|s| (cell.measures)(s.op))
            .fold(0.0, |acc, s| acc + s.decode.ns);
        write!(line, " {name} {:.0}%", 100.0 * hit / est.decode_ns()).unwrap();
    }
    eprintln!("{line}");
}

#[divan::bench(args = CELLS, name = concat!("kernels", env!("PIVCO_BENCH_SUFFIX")))]
fn kernels(bencher: Bencher, cell: &Cell) {
    let tree = PivcoTree::from_bytes(&(cell.tree)()).unwrap();
    // A fixed seed per cell name.
    let seed = cell.to_string().bytes().fold(0x51C0_1000, |h: u64, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3)
    });
    let mut rng = Rng(seed);
    let input: Vec<u8> = (0..cell.block * cell.blocks)
        .map(|_| (cell.data)(&mut rng))
        .collect();
    let encoded = encode(cell, &tree, &input);
    if cell.op == "fused4" {
        let est = estimate(Target::Avx512, cell, &tree, &input[..cell.block]);
        assert!(est.steps.iter().any(|s| s.op == Op::Fused4), "{cell}");
    }
    if std::env::var_os("PIVCO_KERNEL_SHARES").is_some() {
        print_shares(cell, &tree, &input[..cell.block]);
    }
    let view = encoded.as_view();
    let mut ws = DecodeWorkspace::empty();
    let mut out = vec![0u8; input.len()];
    view.decode_into_with_workspace(&mut ws, &mut out).unwrap();
    assert!(out == input, "{cell}: round trip mismatch");
    bencher
        .counter(BytesCount::new(input.len()))
        .bench_local(|| {
            divan::black_box(&view)
                .decode_into_with_workspace(&mut ws, &mut out)
                .unwrap();
            divan::black_box(&out);
        });
}
