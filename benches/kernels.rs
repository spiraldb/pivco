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

mod common;

use common::ADV_ENGINE;
use common::KIB;
use common::LONG_RUNS;
use common::Rng;
use common::Root;
use common::SPARSE_BURSTS;
use common::bursty;
use common::fill;
use common::flat;
use common::iid;
use common::leaf;
use common::node;
use common::pair_tree;
use common::root_of;
use common::sym;
use common::syms;

fn main() {
    divan::main();
}

#[derive(Clone, Copy)]
struct Cell {
    op: &'static str,
    variant: &'static str,
    tree: fn() -> Vec<u8>,
    /// `n` input bytes from the cell's seeded generator.
    data: fn(&mut Rng, usize) -> Vec<u8>,
    block: usize,
    blocks: usize,
    pha: bool,
    root: Root,
    /// Number of `fill` children under the root. Each must be a lone `AllZero` marker.
    fills: usize,
    /// Cost-model ops this cell isolates. Setup asserts that one of them is in every block's
    /// decode plan on each target, and `PIVCO_KERNEL_SHARES` prints their share.
    measures: fn(Op) -> bool,
}

impl Display for Cell {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.op, self.variant)
    }
}

fn two_vector_tree() -> Vec<u8> {
    node(fill(1, 2), fill(3, 4))
}

/// 37.5% right.
fn two_vector_data(r: &mut Rng, n: usize) -> Vec<u8> {
    iid(r, n, |r| if r.chance(384) { 3 } else { 1 })
}

fn is_two_vector(op: Op) -> bool {
    op == Op::TwoVectors
}

fn is_rans(op: Op) -> bool {
    op == Op::Rans
}

/// `hits.AdvEngineID` rows: about 3% ones in bursts.
fn adv_engine(r: &mut Rng, n: usize) -> Vec<u8> {
    bursty(r, n, 1, ADV_ENGINE)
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
        fills: 2,
        measures: is_two_vector,
    }
}

/// A flat root of depth `D`, uniform codes.
const fn flat_root<const D: u8, const V: bool>(variant: &'static str) -> Cell {
    Cell {
        op: "flat",
        variant,
        tree: || flat(D, V, syms(0)),
        data: |r, n| iid(r, n, |r| sym(0, r.below(1 << D))),
        block: 32 * KIB,
        blocks: 8,
        pha: false,
        root: Root::Flat,
        fills: 0,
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
        data: |r, n| iid(r, n, |r| if r.chance(512) { 1 } else { 0x2c }),
        block: 32 * KIB,
        blocks: 8,
        pha: false,
        root: Root::Raw,
        fills: 1,
        measures: |op| op == Op::OneVector,
    },
    // About 0.9% vector in AdvEngineID-shaped bursts, below both sparse gates: AVX2 and NEON
    // sparse merges. Bursts leave 82% of the 64-row words all zero (independent rows of the same
    // density leave 61%), which sets how often the merges skip a word.
    Cell {
        op: "one-vector",
        variant: "sparse",
        tree: || node(leaf(0), fill(1, 2)),
        data: |r, n| bursty(r, n, 1, SPARSE_BURSTS),
        block: 32 * KIB,
        blocks: 8,
        pha: false,
        root: Root::Raw,
        fills: 1,
        measures: |op| matches!(op, Op::OneVector | Op::SparseMerge),
    },
    // AVX-512 fused root merge with a horizontal four-bit left child. The right child needs body
    // bytes (a fill leaves no slack and disables the fused path), so it is a Flat2.
    Cell {
        op: "fused4",
        variant: "32k",
        tree: || node(flat(4, false, syms(0)), flat(2, false, syms(64))),
        data: |r, n| {
            iid(r, n, |r| {
                if r.chance(256) {
                    sym(64, r.below(4))
                } else {
                    sym(0, r.below(16))
                }
            })
        },
        block: 32 * KIB,
        blocks: 8,
        pha: false,
        root: Root::Raw,
        fills: 0,
        measures: |op| op == Op::Fused4,
    },
    // Flat3 left child beside a raw-bitmap node whose children are a flat and another node: the
    // two stacked raw merges that a fused AVX-512 root merge would take in one pass. Half the
    // rows go right, then half of those each way, so both bitmaps stay raw. Real roots of this
    // shape (Dickens, x-ray, XML, samba under fast and exact presets) send 41 to 62% right.
    Cell {
        op: "fused3",
        variant: "stacked",
        tree: || {
            node(
                flat(3, false, syms(0)),
                node(flat(2, false, syms(64)), flat(2, false, syms(128))),
            )
        },
        data: |r, n| {
            iid(r, n, |r| match r.below(16) {
                0..=7 => sym(0, r.below(8)),
                8..=11 => sym(64, r.below(4)),
                _ => sym(128, r.below(4)),
            })
        },
        block: 32 * KIB,
        blocks: 8,
        pha: false,
        root: Root::Raw,
        fills: 0,
        measures: is_two_vector,
    },
    // Zero constant beside AdvEngineID's bursts: AVX2 ZERO and NEON sparse-band merges.
    // Forced-tree twin of ph_d3_decode_into[hits.AdvEngineID.u8].
    Cell {
        op: "one-vector",
        variant: "zero",
        tree: || node(leaf(0), fill(1, 2)),
        data: adv_engine,
        block: 32 * KIB,
        blocks: 8,
        pha: false,
        root: Root::Raw,
        fills: 1,
        measures: |op| matches!(op, Op::OneVector | Op::SparseMerge),
    },
    // Leaf-pair merge of a raw bitmap at IsRefresh's 49% minority. Forced-tree twin of
    // bytes_decode[hits.IsRefresh.u8/ph].
    Cell {
        op: "pair",
        variant: "raw",
        tree: pair_tree,
        data: |r, n| iid(r, n, |r| u8::from(r.chance(500))),
        block: 32 * KIB,
        blocks: 8,
        pha: false,
        root: Root::Raw,
        fills: 0,
        measures: |op| op == Op::Pair,
    },
    // rANS root bitmap of AdvEngineID's bursts, under the cheapest consumer (a leaf pair).
    Cell {
        op: "rans",
        variant: "p03",
        tree: pair_tree,
        data: adv_engine,
        block: 32 * KIB,
        blocks: 8,
        pha: true,
        root: Root::Rans,
        fills: 0,
        measures: is_rans,
    },
    // Masked root bitmaps under the cheapest consumer, a leaf pair: runs of 51 rows for the repeat
    // kernel, and noisy bursts between long gaps for the fill kernel. The cost model sees only bit
    // density, so it plans rANS for both; `encode` checks the marker.
    Cell {
        op: "masked",
        variant: "repeat",
        tree: pair_tree,
        data: |r, n| bursty(r, n, 1, LONG_RUNS),
        block: 32 * KIB,
        blocks: 8,
        pha: true,
        root: Root::MaskedRepeat,
        fills: 0,
        measures: |op| op == Op::Pair,
    },
    Cell {
        op: "masked",
        variant: "zeros",
        tree: pair_tree,
        data: |r, n| {
            let mut rows = bursty(r, n, 1, LONG_RUNS);
            for row in &mut rows {
                *row &= u8::from(r.chance(512));
            }
            rows
        },
        block: 32 * KIB,
        blocks: 8,
        pha: true,
        root: Root::MaskedZeros,
        fills: 0,
        measures: |op| op == Op::Pair,
    },
    // rANS root bitmap under a zero-constant one-vector merge, AdvEngineID's root. Forced-tree
    // twin of bytes_decode[hits.AdvEngineID.u8/pha].
    Cell {
        op: "rans",
        variant: "one-vector",
        tree: || node(leaf(0), fill(1, 2)),
        data: adv_engine,
        block: 32 * KIB,
        blocks: 8,
        pha: true,
        root: Root::Rans,
        fills: 1,
        measures: |op| matches!(op, Op::Rans | Op::OneVector | Op::SparseMerge),
    },
    // All-zero root bitmap on CounterID's tree: each block is one 32 KiB fill. Forced-tree twin
    // of bytes_decode[hits.CounterID.u8/pha], whose constant blocks decode this way.
    Cell {
        op: "fill",
        variant: "32k",
        tree: || node(leaf(21), node(leaf(0), leaf(3))),
        data: |_, n| vec![21; n],
        block: 32 * KIB,
        blocks: 8,
        pha: true,
        root: Root::AllZero,
        fills: 0,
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
    // 1 KiB blocks, 16 flat children of depth 2 to 4 with about 32 rows each: the scalar flat
    // codes, the tails of the SIMD unpackers and per-block setup, which only small blocks reach.
    Cell {
        op: "flat",
        variant: "tails",
        tree: common::short_tiles_tree,
        data: |_, n| common::short_tiles(n),
        block: KIB,
        blocks: 32,
        pha: false,
        root: Root::Raw,
        fills: 0,
        measures: |op| matches!(op, Op::Flat(_) | Op::Tail | Op::Block),
    },
    // 128 node visits per 4 KiB block, most under 64 rows: per-node parse, dispatch and tails.
    Cell {
        op: "node",
        variant: "small",
        tree: common::small_nodes_tree,
        data: |_, n| common::small_nodes(n),
        block: 4 * KIB,
        blocks: 16,
        pha: false,
        root: Root::Raw,
        fills: 0,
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
        assert!(
            root_of(headers) == Some(cell.root),
            "{cell}: block {b} has the wrong root marker"
        );
        if cell.fills > 0 {
            // The root entry is its marker and `n_right: u16`, plus `coded_len: u16` for rANS;
            // each fill child after it is one marker byte.
            let root_entry = if cell.root == Root::Rans { 5 } else { 3 };
            assert!(
                headers.len() == root_entry + cell.fills
                    && headers[root_entry..]
                        .iter()
                        .all(|&m| BitmapMarker::from_byte(m).unwrap() == BitmapMarker::AllZero),
                "{cell}: block {b} has a fill child that is not all zero"
            );
        }
    }
    encoded
}

const TARGETS: [(Target, &str); 3] = [
    (Target::Avx512, "avx512"),
    (Target::Avx2, "avx2"),
    (Target::Neon, "neon"),
];

fn estimate(target: Target, cell: &Cell, tree: &PivcoTree, block: &[u8]) -> pivco::cost::Estimate {
    Model::new(target)
        .estimate(tree, &histogram(block), block.len(), cell.pha)
        .unwrap()
}

/// The cell's op is in every block's decode plan on every target. Only AVX-512 has the fused
/// merge; AVX2 and NEON decode the `fused4` stream with a flat unpack and a two-vector merge.
fn check_plan(cell: &Cell, tree: &PivcoTree, input: &[u8]) {
    for (target, name) in TARGETS {
        let measures = if cell.op == "fused4" && target != Target::Avx512 {
            |op| matches!(op, Op::Flat(4) | Op::TwoVectors)
        } else {
            cell.measures
        };
        for (b, block) in input.chunks(cell.block).enumerate() {
            let est = estimate(target, cell, tree, block);
            assert!(
                est.steps.iter().any(|s| measures(s.op)),
                "{cell}: block {b} does not decode with the cell's op on {name}"
            );
        }
    }
}

fn print_shares(cell: &Cell, tree: &PivcoTree, block: &[u8]) {
    let mut line = format!("{cell}:");
    for (target, name) in TARGETS {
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
    let mut rng = Rng(common::seed(&cell.to_string()));
    let input = (cell.data)(&mut rng, cell.block * cell.blocks);
    assert_eq!(input.len(), cell.block * cell.blocks, "{cell}");
    let encoded = encode(cell, &tree, &input);
    check_plan(cell, &tree, &input);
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
