// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Pieces shared by the kernel benchmarks: the seeded generator, forced-tree builders, the
//! expected root marker, and the input generators. Each benchmark uses a subset.

#![allow(dead_code)]

use pivco::BitmapMarker;

pub const KIB: usize = 1024;

/// `SplitMix64`, inline so a `rand` update cannot change the streams.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// True with probability `num / 1024`.
    pub fn chance(&mut self, num: u64) -> bool {
        (self.next() >> 32) % 1024 < num
    }

    pub fn below(&mut self, n: u64) -> u8 {
        ((self.next() >> 32) % n) as u8
    }
}

/// A fixed seed per cell name.
pub fn seed(name: &str) -> u64 {
    name.bytes().fold(0x51C0_1000, |h: u64, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3)
    })
}

// Forced trees (`PivcoTree::from_bytes` opcodes).

/// Distinct symbols for each subtree: a bijection on bytes, offset by `base`.
pub const fn sym(base: u8, i: u8) -> u8 {
    base.wrapping_add(i).wrapping_mul(37).wrapping_add(11)
}

pub fn leaf(s: u8) -> Vec<u8> {
    vec![0, s]
}

pub fn node(left: Vec<u8>, right: Vec<u8>) -> Vec<u8> {
    let mut v = vec![1];
    v.extend(left);
    v.extend(right);
    v
}

/// Flat subtree of depth `d` over the next `2^d` of `syms` (`0x10` marks a vertical layout).
pub fn flat(d: u8, vertical: bool, syms: impl Iterator<Item = u8>) -> Vec<u8> {
    let mut v = vec![d | if vertical { 0x10 } else { 0 }];
    v.extend(syms.take(1 << d));
    v
}

/// The symbols `sym(base, 0..)`, for `flat`.
pub fn syms(base: u8) -> impl Iterator<Item = u8> {
    (0..=255).map(move |i| sym(base, i))
}

/// A vector child that decodes as one fill: symbol `unused` never occurs.
pub fn fill(s: u8, unused: u8) -> Vec<u8> {
    node(leaf(s), leaf(unused))
}

pub fn balanced(lo: u8, n: u8) -> Vec<u8> {
    if n == 1 {
        leaf(sym(0, lo))
    } else {
        node(balanced(lo, n / 2), balanced(lo + n / 2, n / 2))
    }
}

pub fn pair_tree() -> Vec<u8> {
    node(leaf(0), leaf(1))
}

/// Expected root bitmap marker of every block.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Root {
    Raw,
    Rans,
    /// Every bit zero: the block is one fill of the left leaf.
    AllZero,
    /// A flat root has no bitmap header.
    Flat,
}

pub fn root_of(headers: &[u8]) -> Option<Root> {
    match headers
        .first()
        .map(|&m| BitmapMarker::from_byte(m).unwrap())
    {
        None => Some(Root::Flat),
        Some(BitmapMarker::Raw) => Some(Root::Raw),
        Some(BitmapMarker::Rans { .. }) => Some(Root::Rans),
        Some(BitmapMarker::AllZero) => Some(Root::AllZero),
        Some(_) => None,
    }
}

// Small nodes: the `node/small` cells of both matrices.

/// One leaf beside 128 balanced leaves: 128 node visits per block, most under 64 rows.
pub fn small_nodes_tree() -> Vec<u8> {
    node(leaf(200), balanced(0, 128))
}

/// 1/8 of the rows spread uniformly over the 128 leaves, the rest on the single leaf.
pub fn small_nodes(n: usize) -> Vec<u8> {
    iid(&mut Rng(seed("node/small")), n, |r| {
        if r.chance(128) {
            sym(0, r.below(128))
        } else {
            200
        }
    })
}

// Deep nodes: the `node/deep` cell.

/// A chain of internal nodes over `syms`, each with one leaf and one subtree, alternating the
/// leaf's side so the chain runs both one-vector merge orientations.
fn chain(syms: &[u8], leaf_left: bool) -> Vec<u8> {
    match syms {
        [s] => leaf(*s),
        [s, rest @ ..] if leaf_left => node(leaf(*s), chain(rest, false)),
        [s, rest @ ..] => node(chain(rest, true), leaf(*s)),
        [] => unreachable!(),
    }
}

/// One leaf beside 8 chains of 7 internal nodes under 3 balanced levels: 64 node visits per
/// block at the maximum depth of 11, each chain node a one-vector merge.
pub fn deep_nodes_tree() -> Vec<u8> {
    fn level(lo: u8, n: u8) -> Vec<u8> {
        if n == 1 {
            let syms: Vec<u8> = (0..8).map(|i| sym(0, lo * 8 + i)).collect();
            chain(&syms, lo.is_multiple_of(2))
        } else {
            node(level(lo, n / 2), level(lo + n / 2, n / 2))
        }
    }
    node(leaf(200), level(0, 8))
}

/// 1/8 of the rows spread uniformly over the 64 chain leaves, the rest on the single leaf: in a
/// 4 KiB block each chain gets about 64 rows, so every chain bitmap holds 16 to 64 rows.
pub fn deep_nodes(n: usize) -> Vec<u8> {
    iid(&mut Rng(seed("node/deep")), n, |r| {
        if r.chance(128) {
            sym(0, r.below(64))
        } else {
            200
        }
    })
}

// Short flat tiles: the `flat/tails` and `pack/tails` cells.

/// Flat depths of the short-tile tree, one per flat child.
const TAIL_DEPTHS: [u8; 16] = [2, 3, 4, 2, 3, 4, 2, 3, 4, 2, 3, 4, 2, 3, 4, 2];

/// First symbol base of each flat child, so the children hold distinct symbols.
const fn tail_bases() -> [u8; 16] {
    let mut bases = [0u8; 16];
    let mut i = 1;
    while i < 16 {
        bases[i] = bases[i - 1] + (1 << TAIL_DEPTHS[i - 1]);
        i += 1;
    }
    bases
}

const TAIL_BASES: [u8; 16] = tail_bases();

/// One leaf beside 16 horizontal flat children of depth 2 to 4 (144 symbols).
pub fn short_tiles_tree() -> Vec<u8> {
    fn level(lo: usize, n: usize) -> Vec<u8> {
        if n == 1 {
            flat(TAIL_DEPTHS[lo], false, syms(TAIL_BASES[lo]))
        } else {
            node(level(lo, n / 2), level(lo + n / 2, n / 2))
        }
    }
    node(leaf(200), level(0, 16))
}

/// Half the rows on the single leaf, the rest uniform over the 16 flat children: about 32 rows
/// per child in each 1 KiB block, so the children run the scalar codes and the SIMD tails.
pub fn short_tiles(n: usize) -> Vec<u8> {
    iid(&mut Rng(seed("short-tiles")), n, |r| {
        if r.chance(512) {
            200
        } else {
            let c = usize::from(r.below(16));
            sym(TAIL_BASES[c], r.below(1 << TAIL_DEPTHS[c]))
        }
    })
}

// Inputs.

/// `n` draws of `f`.
pub fn iid(r: &mut Rng, n: usize, mut f: impl FnMut(&mut Rng) -> u8) -> Vec<u8> {
    (0..n).map(|_| f(r)).collect()
}

/// `hits.IsRefresh` shape: 0/1, the previous value repeats with probability 0.28, so about half
/// ones (48.8% in the real column).
pub fn boolean(r: &mut Rng, n: usize) -> Vec<u8> {
    let mut b = 0u8;
    (0..n)
        .map(|_| {
            if !r.chance(287) {
                b ^= 1;
            }
            b
        })
        .collect()
}

/// `hits.CounterID` shape: one value, with 15 other bytes at the start.
pub fn constant(n: usize) -> Vec<u8> {
    let mut v = vec![21u8; n];
    for (i, b) in v.iter_mut().take(15).enumerate() {
        *b = if i < 9 { 0 } else { 3 };
    }
    v
}

/// Burst and gap process of `bursty`, in 1/1024 steps.
#[derive(Clone, Copy)]
pub struct Bursts {
    /// Chance that a burst ends at each row.
    exit: u64,
    /// Chance that the gap after a burst is short.
    short: u64,
    /// Chance that a short or long gap ends at each row.
    short_enter: u64,
    long_enter: u64,
}

/// `hits.AdvEngineID`: about 3% of rows in bursts (mean length 2.15). After a burst 27% of gaps
/// are short (mean 3) and the rest long (mean 93), which matches the real gap quartiles and the
/// share of constant 64-byte blocks (0.50 against 0.52).
pub const ADV_ENGINE: Bursts = Bursts {
    exit: 476,
    short: 276,
    short_enter: 341,
    long_enter: 11,
};

/// The same bursts with long gaps of mean 341: about 0.9% of rows.
pub const SPARSE_BURSTS: Bursts = Bursts {
    long_enter: 3,
    ..ADV_ENGINE
};

/// Rows are `one` inside a burst and 0 between bursts.
pub fn bursty(r: &mut Rng, n: usize, one: u8, shape: Bursts) -> Vec<u8> {
    let (mut on, mut enter) = (false, shape.long_enter);
    (0..n)
        .map(|_| {
            if on {
                if r.chance(shape.exit) {
                    on = false;
                    enter = if r.chance(shape.short) {
                        shape.short_enter
                    } else {
                        shape.long_enter
                    };
                }
            } else {
                on = r.chance(enter);
            }
            if on { one } else { 0 }
        })
        .collect()
}

/// Share of `B`-byte blocks that hold one repeated byte.
pub fn constant_share<const B: usize>(data: &[u8]) -> f64 {
    let (blocks, _) = data.as_chunks::<B>();
    let constant = blocks
        .iter()
        .filter(|b| b.iter().all(|&x| x == b[0]))
        .count();
    constant as f64 / blocks.len() as f64
}

/// Bytes that start on a 4 KiB page boundary, so a streaming cell's timing does not depend on
/// where the allocator placed its input.
pub struct PageAligned {
    buf: Vec<u8>,
    start: usize,
    len: usize,
}

pub fn page_aligned(data: &[u8]) -> PageAligned {
    const PAGE: usize = 4096;
    let mut buf = vec![0u8; data.len() + PAGE];
    let start = buf.as_ptr().align_offset(PAGE);
    buf[start..start + data.len()].copy_from_slice(data);
    PageAligned {
        buf,
        start,
        len: data.len(),
    }
}

impl std::ops::Deref for PageAligned {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.buf[self.start..self.start + self.len]
    }
}
