// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! The format version 1 corpus: each case's input, how its golden file was written, and why it
//! exists.
//!
//! Natural cases come from the encoder with pinned options. Forced cases come from the
//! [reference writer](super::refwriter), which writes encodings the encoder would not choose.
//! Inputs are formulas or [`SplitMix64`] streams so that they never depend on another crate.

use alloc::vec;
use alloc::vec::Vec;

use super::Case;
use super::refwriter::Block;
use super::refwriter::Choice;
use super::refwriter::Node;
use super::refwriter::NodeCtx;
use super::refwriter::assemble;
use crate::ByteOptions;
use crate::EncodedBytes;
use crate::PivcoTree;
use crate::Result;
use crate::compress_bytes;

/// The version 1 golden files, in `tests/golden/v1/`.
pub(super) const CASES: &[Case] = &[
    case!(
        Natural,
        "empty",
        "Empty stream with the default `00 00` tree: header and tree only",
        empty,
        natural_empty
    ),
    case!(
        Natural,
        "empty_explicit_tree",
        "Empty stream keeps an explicit two-leaf tree",
        empty,
        natural_empty_explicit_tree
    ),
    case!(
        Natural,
        "single_symbol",
        "One symbol: a single-leaf tree, empty block spans, a 1-byte final block",
        single_symbol,
        natural_single_symbol
    ),
    case!(
        Natural,
        "block_size_1",
        "Block size 1: header-only blocks with constant markers",
        three_symbols_37,
        natural_block_size_1
    ),
    case!(
        Natural,
        "raw_all",
        "Every block raw, block size 6: raw pads 2 and 1",
        distinct_243,
        natural_raw_all
    ),
    case!(
        Natural,
        "natural_ph",
        "Text coded by `ph`: raw bitmaps, flat subtrees",
        text_4096,
        natural_ph
    ),
    case!(
        Natural,
        "natural_pha",
        "Rare symbols coded by `pha`: the sparse and rANS bitmaps the encoder picks",
        rare_8192,
        natural_pha
    ),
    case!(
        Natural,
        "natural_op_pha",
        "Text coded by `op_pha`: an order-preserving tree",
        text_4096,
        natural_op_pha
    ),
    case!(
        Natural,
        "natural_huffman256",
        "All 256 symbols, skewed, one 4096-byte block",
        skewed_256,
        natural_huffman256
    ),
    case!(
        Natural,
        "block_16384",
        "Vortex's 16 KiB blocks with a skewed three-symbol column",
        skewed3_32773,
        natural_block_16384
    ),
    case!(
        Natural,
        "block_32768",
        "The largest block: nodes of 32768 values",
        skewed3_65536,
        natural_block_32768
    ),
    case!(
        Natural,
        "segment_trees_natural",
        "Segment trees as the encoder writes them",
        segmented_8192,
        natural_segment_trees
    ),
    case!(
        Natural,
        "depth11_comb",
        "Leaves at depth 11 below a chain of 11 internal nodes",
        geometric_3000,
        natural_depth11_comb
    ),
    case!(
        Natural,
        "depth11_flats_256",
        "Every flat depth at its deepest position, both layouts, 256 symbols",
        depth11_input,
        natural_depth11_flats
    ),
    case!(
        Forced,
        "flat_roots_horizontal",
        "A horizontal flat root of each depth 2-8, one tree per block",
        flat_h_input,
        forced_flat_roots_h
    ),
    case!(
        Forced,
        "flat_roots_vertical",
        "A vertical flat root of each depth 2-7: tiles and a tail",
        flat_v_input,
        forced_flat_roots_v
    ),
    case!(
        Forced,
        "mixed_h_v",
        "Horizontal and vertical flat children: no values, tail only, tile only, both",
        mixed_input,
        forced_mixed_h_v
    ),
    case!(
        Forced,
        "bitmap_markers",
        "Raw, constant and sparse bitmaps, with and without `n_right`, and a sparse pad",
        markers_input,
        forced_bitmap_markers
    ),
    case!(
        Forced,
        "rans_tables_flip0",
        "rANS tables 0-15 without flip, one block each",
        rans_flip0_input,
        forced_rans_flip0
    ),
    case!(
        Forced,
        "rans_tables_flip1",
        "rANS tables 0-15 with flip, one block each",
        rans_flip1_input,
        forced_rans_flip1
    ),
    case!(
        Forced,
        "rans_edges",
        "rANS pads 0-3, `n_right`, nodes of 1 and 7 values",
        rans_edges_input,
        forced_rans_edges
    ),
    case!(
        Forced,
        "rans_full_block",
        "rANS over a 32768-value node",
        rans_full_input,
        forced_rans_full_block
    ),
    case!(
        Forced,
        "segment_trees_forced",
        "Segment trees: an unused first tree, leaf and vertical extra trees, a raw block",
        segment_forced_input,
        forced_segment_trees
    ),
    case!(
        Forced,
        "raw_mixed",
        "Raw blocks of 7 bytes, each padded by 1, between coded blocks",
        raw_mixed_input,
        forced_raw_mixed
    ),
    case!(
        Forced,
        "masked_bitmaps",
        "Masked bitmaps of each kind, with and without `n_right`, and a short block",
        masked_input,
        forced_masked_bitmaps
    ),
];

/// A small deterministic generator, copied here so inputs never change with a dependency.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// A `true` with probability `num / den`.
    fn chance(&mut self, num: u64, den: u64) -> bool {
        self.below(den) < num
    }
}

/// Deterministically shuffles `values` (Fisher-Yates).
fn shuffle(values: &mut [u8], seed: u64) {
    let mut rng = SplitMix64(seed);
    for i in (1..values.len()).rev() {
        values.swap(i, rng.below(i as u64 + 1) as usize);
    }
}

fn opts(base: ByteOptions, block_size: usize) -> ByteOptions {
    base.with_block_size(block_size).with_segment_blocks(0)
}

fn tree(bytes: &[u8]) -> Result<PivcoTree> {
    PivcoTree::from_bytes(bytes)
}

// ---- Inputs ----

fn empty() -> Vec<u8> {
    Vec::new()
}

fn single_symbol() -> Vec<u8> {
    vec![b'z'; 65_537]
}

fn three_symbols_37() -> Vec<u8> {
    (0..37u32)
        .map(|i| b"aab"[(i % 3) as usize] + u8::from(i % 7 == 0) * 2)
        .collect()
}

fn distinct_243() -> Vec<u8> {
    (0..243u32).map(|i| (i * 167 + 13) as u8).collect()
}

fn text_4096() -> Vec<u8> {
    const WORDS: [&[u8]; 16] = [
        b"the", b"of", b"and", b"pivco", b"tree", b"wavelet", b"block", b"bitmap", b"a", b"to",
        b"in", b"is", b"huffman", b"decode", b"vortex", b"column",
    ];
    let mut rng = SplitMix64(0x5445_5854);
    let mut out = Vec::with_capacity(4096);
    while out.len() < 4096 {
        // Zipf-like: earlier words are more common.
        let w = WORDS[(rng.below(16) * rng.below(16) / 15) as usize];
        out.extend_from_slice(w);
        out.push(if rng.chance(1, 12) { b'.' } else { b' ' });
    }
    out.truncate(4096);
    out
}

fn skewed_256() -> Vec<u8> {
    let mut rng = SplitMix64(0x0256);
    let mut out: Vec<u8> = (0..=255).collect();
    while out.len() < 4096 {
        let v = rng.next();
        out.push(
            (v.leading_zeros() as u8)
                .wrapping_mul(16)
                .wrapping_add((v & 15) as u8),
        );
    }
    out
}

fn skewed3(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = SplitMix64(seed);
    (0..len)
        .map(|_| match rng.below(1000) {
            0..50 => b'b',
            50..55 => b'c',
            _ => b'a',
        })
        .collect()
}

/// Two 4096-byte blocks of mostly `a`: one with rare `b` and `c`, one with fewer.
fn rare_8192() -> Vec<u8> {
    let mut out = sprinkle(4096, b'a', b"bc", 200, 0x8192);
    out.extend(sprinkle(4096, b'a', b"bc", 12, 0x8193));
    out
}

fn skewed3_32773() -> Vec<u8> {
    skewed3(32_773, 0x1_6384)
}

fn skewed3_65536() -> Vec<u8> {
    skewed3(65_536, 0x3_2768)
}

/// Four 2048-byte segments of letters, digits, punctuation and letters again. Mixing three
/// disjoint alphabets costs the shared tree over a bit per byte, so each segment pays for a
/// tree of its own, and the last reuses the first segment's.
fn segmented_8192() -> Vec<u8> {
    const ALPHABETS: [&[u8]; 4] = [
        b"abcdefghijklmnopqrstuvwxyz",
        b"0123456789",
        b".,;:!?-'",
        b"abcdefghijklmnopqrstuvwxyz",
    ];
    let mut rng = SplitMix64(0x5E6);
    let mut out = Vec::with_capacity(8192);
    for alphabet in ALPHABETS {
        out.extend((0..2048).map(|_| alphabet[rng.below(alphabet.len() as u64) as usize]));
    }
    out
}

/// Symbol `k` of the comb has probability about `2^-(k+1)`.
fn geometric_3000() -> Vec<u8> {
    let mut rng = SplitMix64(0xC0B);
    (0..3000)
        .map(|_| b'A' + (rng.next().trailing_zeros().min(11) as u8))
        .collect()
}

/// The 256 symbols of `depth11_flats_256`, in tree order.
fn depth11_symbols() -> Vec<u8> {
    (0..256u32).map(|i| (i * 29 + 7) as u8).collect()
}

/// `(first symbol index, symbol count, weight)` of each node hanging off the chain.
/// The leaves near the root are common, so the blocks code to fewer bytes than raw.
const DEPTH11_GROUPS: [(usize, usize, u64); 9] = [
    (0, 1, 30),
    (1, 1, 20),
    (2, 1, 15),
    (3, 128, 10),
    (131, 64, 8),
    (195, 32, 6),
    (227, 16, 5),
    (243, 8, 3),
    (251, 5, 3),
];

pub(super) fn depth11_input() -> Vec<u8> {
    let syms = depth11_symbols();
    let total: u64 = DEPTH11_GROUPS.iter().map(|g| g.2).sum();
    let mut rng = SplitMix64(0xD11);
    let mut out: Vec<u8> = syms.clone();
    while out.len() < 3000 {
        let mut pick = rng.below(total);
        for &(start, count, weight) in &DEPTH11_GROUPS {
            if pick < weight {
                out.push(syms[start + rng.below(count as u64) as usize]);
                break;
            }
            pick -= weight;
        }
    }
    out
}

/// Symbols of a flat tree of depth `d`: odd bytes, so they differ from code values.
fn flat_symbols(d: u8) -> Vec<u8> {
    if d == 8 {
        (0..=255u8)
            .map(|i| i.wrapping_mul(77).wrapping_add(5))
            .collect()
    } else {
        (0..1u8 << d).map(|i| i * 2 + 1).collect()
    }
}

fn flat_tree_bytes(d: u8, vertical: bool) -> Vec<u8> {
    let mut bytes = vec![if vertical { 0x10 | d } else { d }];
    bytes.extend(flat_symbols(d));
    bytes
}

const FLAT_H_BLOCK: usize = 300;
pub(super) const FLAT_V_BLOCK: usize = 1100;

fn flat_values(d: u8, len: usize, seed: u64) -> Vec<u8> {
    flat_values_of(&flat_symbols(d), len, seed)
}

fn flat_h_input() -> Vec<u8> {
    (2..=8)
        .flat_map(|d| flat_values(d, FLAT_H_BLOCK, u64::from(d)))
        .collect()
}

pub(super) fn flat_v_input() -> Vec<u8> {
    // The final block is a single tile of depth 7.
    let mut out: Vec<u8> = (2..=7)
        .flat_map(|d| flat_values(d, FLAT_V_BLOCK, 0x10 + u64::from(d)))
        .collect();
    out.extend(flat_values(7, 512, 0x27));
    out
}

pub(super) const MIXED_TREE: &[u8] = &[
    0x01, //
    0x01, 0x02, b'a', b'b', b'c', b'd', 0x12, b'e', b'f', b'g', b'h', //
    0x01, 0x00, b's', 0x13, b'i', b'j', b'k', b'l', b'm', b'n', b'o', b'p',
];
pub(super) const MIXED_BLOCK: usize = 1024;

/// Per block: values for the vertical depth-2 node, then for the vertical depth-3 node. The
/// rest go to the horizontal node and the leaf.
const MIXED_COUNTS: [(usize, usize); 3] = [(0, 512), (100, 600), (300, 0)];

pub(super) fn mixed_input() -> Vec<u8> {
    let mut out = Vec::new();
    for (b, &(v2, v3)) in MIXED_COUNTS.iter().enumerate() {
        let mut rng = SplitMix64(0x313 + b as u64);
        let mut block = Vec::with_capacity(MIXED_BLOCK);
        block.extend((0..v2).map(|_| b"efgh"[rng.below(4) as usize]));
        block.extend((0..v3).map(|_| b"ijklmnop"[rng.below(8) as usize]));
        while block.len() < MIXED_BLOCK {
            block.push(b"abcds"[rng.below(5) as usize]);
        }
        shuffle(&mut block, 0x515 + b as u64);
        out.extend(block);
    }
    out
}

/// Root (not both leaves), left pair `a`/`b`, right `c` and pair `d`/`e`.
pub(super) const MARKERS_TREE: &[u8] = &[
    0x01, 0x01, 0x00, b'a', 0x00, b'b', 0x01, 0x00, b'c', 0x01, 0x00, b'd', 0x00, b'e',
];
pub(super) const MARKERS_BLOCK: usize = 2048;

/// Mostly `common`, with a `1 / den` chance of each symbol in `rare`.
fn sprinkle(len: usize, common: u8, rare: &[u8], den: u64, seed: u64) -> Vec<u8> {
    let mut rng = SplitMix64(seed);
    (0..len)
        .map(|_| {
            let r = rng.below(den * rare.len() as u64);
            if r < rare.len() as u64 {
                rare[r as usize]
            } else {
                common
            }
        })
        .collect()
}

pub(super) fn markers_input() -> Vec<u8> {
    let mut out = Vec::new();
    // 0: raw everywhere.
    out.extend(sprinkle(MARKERS_BLOCK, b'a', b"bcde", 2, 1));
    // 1: sparse ones: rare right-hand values at every node.
    out.extend(sprinkle(MARKERS_BLOCK, b'a', b"bcde", 100, 2));
    // 2: sparse zeros: mostly `e`, the rightmost leaf.
    out.extend(sprinkle(MARKERS_BLOCK, b'e', b"adcb", 100, 3));
    // 3: only `a` and `c`: the `a`/`b` node is all zero, the `c` node all zero, written raw.
    out.extend(sprinkle(MARKERS_BLOCK, b'a', b"c", 3, 4));
    // 4: 1848 `a`/`b` values, whose raw bitmap of 231 bytes leaves the body at an odd offset,
    // then 200 values with 3 `d`/`e` among the `c`s: a sparse bitmap after a pad byte.
    let mut block = sprinkle(1848, b'a', b"b", 2, 6);
    block.extend([b'c'; 197]);
    block.extend_from_slice(b"ded");
    shuffle(&mut block, 7);
    out.extend(block);
    // 5: only `a`: a constant root and a constant inner node. Short final block, 1001 values.
    out.extend(sprinkle(1001, b'a', b"b", 50, 5));
    out
}

/// One block for each masked marker, and a short one. Each has runs of `a`, then sprinkled values.
pub(super) fn masked_input() -> Vec<u8> {
    let mut out = Vec::new();
    for (seed, len) in [(20, 2048), (21, 2048), (22, 2048), (23, 1001)] {
        let mut block = vec![b'a'; len / 2];
        block[100..300].fill(b'e');
        block.extend(sprinkle(len - len / 2, b'e', b"abcd", 9, seed));
        out.extend(block);
    }
    out
}

const RANS_BLOCK: usize = 1024;

fn rans_bits(b: usize, flip: bool) -> Vec<u8> {
    let mut rng = SplitMix64(0x5049_5643_4F00 + b as u64 + if flip { 0x100 } else { 0 });
    (0..RANS_BLOCK)
        .map(|_| {
            let minority = rng.chance(b as u64 + 1, 64);
            if minority == flip { b'a' } else { b'b' }
        })
        .collect()
}

fn rans_flip0_input() -> Vec<u8> {
    (0..16).flat_map(|b| rans_bits(b, false)).collect()
}

fn rans_flip1_input() -> Vec<u8> {
    (0..16).flat_map(|b| rans_bits(b, true)).collect()
}

/// Root raw; its left child `X` raw with `n_right`; `X`'s left child `Y` rANS.
const RANS_EDGES_TREE: &[u8] = &[
    0x01, 0x01, 0x01, 0x00, b'a', 0x00, b'b', 0x00, b'c', 0x00, b'd',
];
const RANS_EDGES_BLOCK: usize = 2048;

/// Per block: values reaching `X` and `Y`. `X` writes `ceil(x / 8)` bytes after the root's 256,
/// so `Y`'s pad is `(4 - ceil(x / 8)) & 3`.
const RANS_EDGES_COUNTS: [(usize, usize); 6] = [
    (1024, 1000), // pad 0
    (1032, 1000), // pad 3
    (1040, 1000), // pad 2
    (1048, 1000), // pad 1
    (1030, 1),    // Y has 1 value
    (1030, 7),    // Y has 7 values, flipped
];

fn rans_edges_input() -> Vec<u8> {
    let mut out = Vec::new();
    for (b, &(x, y)) in RANS_EDGES_COUNTS.iter().enumerate() {
        let mut rng = SplitMix64(0xED6E + b as u64);
        let mut block = Vec::with_capacity(RANS_EDGES_BLOCK);
        block.extend((0..y).map(|_| if rng.chance(1, 8) { b'b' } else { b'a' }));
        block.extend((y..x).map(|_| b'c'));
        block.resize(RANS_EDGES_BLOCK, b'd');
        shuffle(&mut block, 0xED6F + b as u64);
        out.extend(block);
    }
    // A short final block whose root is rANS with `n_right` present.
    out.extend(sprinkle(999, b'd', b"ac", 20, 0xED70));
    out
}

fn rans_full_input() -> Vec<u8> {
    let mut rng = SplitMix64(0xF011);
    (0..32_768)
        .map(|_| if rng.chance(1, 64) { b'b' } else { b'a' })
        .collect()
}

const SEG_BLOCK: usize = 300;
const SEG_TREES: [&[u8]; 4] = [
    &[0x01, 0x00, b'a', 0x00, b'b'],
    &[0x00, b'c'],
    &[0x12, b'a', b'b', b'c', b'd'],
    &[0x01, 0x00, b'x', 0x00, b'y'],
];
/// Tree of each block. Tree 0 is never used, and tree 3 only by a raw block.
const SEG_BLOCK_TREES: [u16; 4] = [2, 1, 3, 2];

fn segment_forced_input() -> Vec<u8> {
    let mut out = flat_values_of(b"abcd", SEG_BLOCK, 0x5E61);
    out.extend(vec![b'c'; SEG_BLOCK]);
    out.extend((0..SEG_BLOCK).map(|i| if i % 3 == 0 { b'x' } else { b'y' }));
    out.extend(flat_values_of(b"abcd", 77, 0x5E62));
    out
}

fn flat_values_of(syms: &[u8], len: usize, seed: u64) -> Vec<u8> {
    let mut rng = SplitMix64(seed);
    (0..len)
        .map(|_| syms[rng.below(syms.len() as u64) as usize])
        .collect()
}

const RAW_MIXED_BLOCK: usize = 7;

fn raw_mixed_input() -> Vec<u8> {
    b"abbabaa_aaaaaab_babbbab_bbbba"
        .iter()
        .copied()
        .filter(|&c| c != b'_')
        .collect()
}

// ---- Natural writers ----

fn natural_empty(input: &[u8]) -> Result<Vec<u8>> {
    compress_bytes(input, opts(ByteOptions::ph(), 4096))
}

fn natural_empty_explicit_tree(input: &[u8]) -> Result<Vec<u8>> {
    EncodedBytes::encode_with_tree(input, tree(SEG_TREES[0])?, opts(ByteOptions::ph(), 4096))?
        .to_bytes()
}

fn natural_single_symbol(input: &[u8]) -> Result<Vec<u8>> {
    compress_bytes(input, opts(ByteOptions::ph(), 32_768))
}

fn natural_block_size_1(input: &[u8]) -> Result<Vec<u8>> {
    compress_bytes(input, opts(ByteOptions::ph(), 1))
}

fn natural_raw_all(input: &[u8]) -> Result<Vec<u8>> {
    compress_bytes(input, opts(ByteOptions::ph(), 6))
}

fn natural_ph(input: &[u8]) -> Result<Vec<u8>> {
    compress_bytes(input, opts(ByteOptions::ph(), 1024))
}

fn natural_pha(input: &[u8]) -> Result<Vec<u8>> {
    compress_bytes(input, opts(ByteOptions::pha(), 4096))
}

fn natural_op_pha(input: &[u8]) -> Result<Vec<u8>> {
    compress_bytes(input, opts(ByteOptions::op_pha(), 1024))
}

fn natural_huffman256(input: &[u8]) -> Result<Vec<u8>> {
    compress_bytes(input, opts(ByteOptions::pha(), 4096))
}

fn natural_block_16384(input: &[u8]) -> Result<Vec<u8>> {
    compress_bytes(input, opts(ByteOptions::pha(), 16_384))
}

fn natural_block_32768(input: &[u8]) -> Result<Vec<u8>> {
    compress_bytes(input, opts(ByteOptions::pha(), 32_768))
}

fn natural_segment_trees(input: &[u8]) -> Result<Vec<u8>> {
    compress_bytes(
        input,
        ByteOptions::pha()
            .with_block_size(1024)
            .with_segment_blocks(2),
    )
}

fn natural_depth11_comb(input: &[u8]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for k in 0..11 {
        bytes.extend_from_slice(&[0x01, 0x00, b'A' + k]);
    }
    bytes.extend_from_slice(&[0x00, b'A' + 11]);
    EncodedBytes::encode_with_tree(input, tree(&bytes)?, opts(ByteOptions::ph(), 2048))?.to_bytes()
}

fn natural_depth11_flats(input: &[u8]) -> Result<Vec<u8>> {
    let syms = depth11_symbols();
    let mut bytes = Vec::new();
    // Internal nodes at depths 0..=8, each with its hanging node on the left.
    for (i, &(start, count, _)) in DEPTH11_GROUPS[..8].iter().enumerate() {
        bytes.push(0x01);
        let group = &syms[start..start + count];
        match i {
            0..=2 => bytes.extend_from_slice(&[0x00, group[0]]),
            3 => bytes.push(0x17),
            4 => bytes.push(0x06),
            5 => bytes.push(0x15),
            6 => bytes.push(0x04),
            _ => bytes.push(0x13),
        }
        if i >= 3 {
            bytes.extend_from_slice(group);
        }
    }
    let last = &syms[251..256];
    bytes.extend_from_slice(&[0x01, 0x02]);
    bytes.extend_from_slice(&last[..4]);
    bytes.extend_from_slice(&[0x00, last[4]]);
    EncodedBytes::encode_with_tree(input, tree(&bytes)?, opts(ByteOptions::pha(), 2048))?.to_bytes()
}

// ---- Forced writers ----

fn canonical(_: &NodeCtx) -> Choice {
    Choice::Canonical
}

/// One block per tree, block `b` coded with tree `b`.
fn one_tree_per_block(input: &[u8], block_size: usize, trees: &[Vec<u8>]) -> Result<Vec<u8>> {
    let blocks: Vec<Block> = input
        .chunks(block_size)
        .enumerate()
        .map(|(b, values)| {
            Block::coded(
                &Node::parse(&trees[b.min(trees.len() - 1)]),
                values,
                b,
                &canonical,
            )
        })
        .collect();
    let refs: Vec<&[u8]> = trees.iter().map(Vec::as_slice).collect();
    let indices: Vec<u16> = (0..blocks.len())
        .map(|b| b.min(trees.len() - 1) as u16)
        .collect();
    assemble(input.len(), block_size, &refs, &indices, &blocks)
}

fn forced_flat_roots_h(input: &[u8]) -> Result<Vec<u8>> {
    let trees: Vec<Vec<u8>> = (2..=8).map(|d| flat_tree_bytes(d, false)).collect();
    one_tree_per_block(input, FLAT_H_BLOCK, &trees)
}

fn forced_flat_roots_v(input: &[u8]) -> Result<Vec<u8>> {
    let trees: Vec<Vec<u8>> = (2..=7).map(|d| flat_tree_bytes(d, true)).collect();
    one_tree_per_block(input, FLAT_V_BLOCK, &trees)
}

fn single_tree(
    input: &[u8],
    block_size: usize,
    tree_bytes: &[u8],
    policy: &dyn Fn(&NodeCtx) -> Choice,
) -> Result<Vec<u8>> {
    let tree = Node::parse(tree_bytes);
    let blocks: Vec<Block> = input
        .chunks(block_size)
        .enumerate()
        .map(|(b, values)| Block::coded(&tree, values, b, policy))
        .collect();
    assemble(input.len(), block_size, &[tree_bytes], &[], &blocks)
}

fn forced_mixed_h_v(input: &[u8]) -> Result<Vec<u8>> {
    single_tree(input, MIXED_BLOCK, MIXED_TREE, &canonical)
}

fn forced_bitmap_markers(input: &[u8]) -> Result<Vec<u8>> {
    single_tree(input, MARKERS_BLOCK, MARKERS_TREE, &|ctx| {
        let sparse_ok = |count: usize| count >= 1 && count * 64 <= ctx.n;
        match ctx.block {
            1 if sparse_ok(ctx.n_right) => Choice::SparseOnes,
            2 if sparse_ok(ctx.n - ctx.n_right) => Choice::SparseZeros,
            // All-zero and all-one bitmaps written raw.
            3 => Choice::Raw,
            4 if ctx.depth == 1 && sparse_ok(ctx.n_right) => Choice::SparseOnes,
            _ => Choice::Canonical,
        }
    })
}

fn forced_masked_bitmaps(input: &[u8]) -> Result<Vec<u8>> {
    single_tree(input, MARKERS_BLOCK, MARKERS_TREE, &|ctx| match ctx.block {
        0 => Choice::MaskedZeros,
        1 => Choice::MaskedOnes,
        _ => Choice::MaskedRepeat,
    })
}

fn forced_rans(input: &[u8], flip: bool) -> Result<Vec<u8>> {
    single_tree(input, RANS_BLOCK, SEG_TREES[0], &|ctx| Choice::Rans {
        flip,
        table: ctx.block as u8,
    })
}

fn forced_rans_flip0(input: &[u8]) -> Result<Vec<u8>> {
    forced_rans(input, false)
}

fn forced_rans_flip1(input: &[u8]) -> Result<Vec<u8>> {
    forced_rans(input, true)
}

fn forced_rans_edges(input: &[u8]) -> Result<Vec<u8>> {
    single_tree(
        input,
        RANS_EDGES_BLOCK,
        RANS_EDGES_TREE,
        &|ctx| match (ctx.block, ctx.depth) {
            (5, 2) => Choice::Rans {
                flip: true,
                table: 9,
            },
            (_, 2) => Choice::Rans {
                flip: false,
                table: 7,
            },
            // The short final block codes its root with rANS and `n_right`.
            (6, 0) => Choice::Rans {
                flip: false,
                table: 3,
            },
            _ => Choice::Canonical,
        },
    )
}

fn forced_rans_full_block(input: &[u8]) -> Result<Vec<u8>> {
    single_tree(input, 32_768, SEG_TREES[0], &|_| Choice::Rans {
        flip: false,
        table: 0,
    })
}

fn forced_segment_trees(input: &[u8]) -> Result<Vec<u8>> {
    let blocks: Vec<Block> = input
        .chunks(SEG_BLOCK)
        .zip(SEG_BLOCK_TREES)
        .enumerate()
        .map(|(b, (values, t))| {
            if t == 3 {
                Block::raw(values)
            } else {
                Block::coded(
                    &Node::parse(SEG_TREES[usize::from(t)]),
                    values,
                    b,
                    &canonical,
                )
            }
        })
        .collect();
    assemble(
        input.len(),
        SEG_BLOCK,
        &SEG_TREES,
        &SEG_BLOCK_TREES,
        &blocks,
    )
}

fn forced_raw_mixed(input: &[u8]) -> Result<Vec<u8>> {
    let tree_bytes = SEG_TREES[0];
    let tree = Node::parse(tree_bytes);
    let blocks: Vec<Block> = input
        .chunks(RAW_MIXED_BLOCK)
        .enumerate()
        .map(|(b, values)| {
            if b % 2 == 0 {
                Block::raw(values)
            } else {
                Block::coded(&tree, values, b, &canonical)
            }
        })
        .collect();
    assemble(input.len(), RAW_MIXED_BLOCK, &[tree_bytes], &[], &blocks)
}
