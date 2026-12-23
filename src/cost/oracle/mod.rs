// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Exact interval DP for a fixed rank order and additive block objective.
//! Retain the full nondominated set, including unsupported points between
//! the vertices of the convex hull. No beam or quantization during search.

mod price;
#[cfg(test)]
mod tests;

use super::{Model, Op};
use crate::{MAX_CODE_LEN, MAX_SYMBOLS, PivcoTree, TreeOpcode};
use price::Prices;

/// Select the worker thread's backend before fitting or measuring trees.
/// Only allow disabling instructions the CPU supports.
pub fn select_backend(target: super::Target) -> crate::Result<()> {
    match target {
        #[cfg(target_arch = "x86_64")]
        super::Target::Avx512 | super::Target::Avx2 => {
            use crate::simd::x86;
            x86::DISABLE_AVX512.set(target == super::Target::Avx2);
            let features = x86::features();
            if features.avx2 && features.avx512 == (target == super::Target::Avx512) {
                return Ok(());
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        super::Target::Neon => return Ok(()),
        _ => {}
    }
    Err(crate::Error::new(
        "cannot measure the requested SIMD backend on this machine",
    ))
}

/// Estimated decode time in nanoseconds of a block of `rows` bytes stored raw: the block
/// overhead and the copy an identity `Flat8` root would do. `rows` must be in
/// `1..=MAX_BYTE_BLOCK_SIZE`.
pub fn raw_decode_ns(model: Model, rows: usize) -> crate::Result<f64> {
    crate::error::pivco_ensure!(
        (1..=crate::MAX_BYTE_BLOCK_SIZE).contains(&rows),
        "Invalid block length {rows}"
    );
    Ok(model.raw_decode_ns(rows))
}

/// One representative for an unpadded size and estimated decode time.
pub struct Candidate {
    pub bytes: usize,
    pub decode_ns: f64,
    pub tree: PivcoTree,
}

/// Search one permutation of the observed symbols using the block estimator.
/// The fitted tree supplies scratch context for the estimator's local operations.
pub fn search(
    model: Model,
    fitted: &PivcoTree,
    counts: &[u64; MAX_SYMBOLS],
    order: &[u8],
    rows: usize,
    pha: bool,
    vertical: bool,
) -> crate::Result<Vec<Candidate>> {
    let prices = Prices::new(model, fitted, counts, order, rows, pha)?;
    Search {
        order,
        prices,
        vertical,
        pool: Vec::new(),
    }
    .solve(MAX_CODE_LEN)
    .into_iter()
    .map(|(cost, wire)| {
        let tree = PivcoTree::from_bytes(&wire)?;
        debug_assert_eq!(tree.rank_to_sym(), order);
        Ok(Candidate {
            bytes: cost.bytes,
            decode_ns: cost.ns,
            tree,
        })
    })
    .collect()
}

#[derive(Clone, Copy, Default, Debug)]
struct Cost {
    bytes: usize,
    ns: f64,
}

impl std::ops::Add for Cost {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self {
            bytes: self.bytes + other.bytes,
            ns: self.ns + other.ns,
        }
    }
}

// Only retain backpointers, never copy subtrees in the inner loop.
#[derive(Clone, Copy)]
enum Node {
    Leaf(u8),
    Flat(u8, u8),
    Split(usize, usize),
}

#[derive(Clone, Copy)]
struct Point {
    cost: Cost,
    node: Node,
}

/// Sorted by strictly increasing bytes and strictly decreasing time.
#[derive(Default)]
struct Frontier(Vec<Point>);

impl Frontier {
    /// Return the latency of a point that dominates this one, if any.
    fn insert(&mut self, cost: Cost, node: Node) -> Option<f64> {
        let v = &mut self.0;
        let mut at = v.partition_point(|p| p.cost.bytes <= cost.bytes);
        if at > 0 {
            let prev = v[at - 1].cost;
            if prev.ns <= cost.ns {
                return Some(prev.ns);
            }
            if prev.bytes == cost.bytes {
                at -= 1;
            }
        }
        let count = v[at..].partition_point(|p| p.cost.ns >= cost.ns);
        if count == 0 {
            v.insert(at, Point { cost, node });
        } else {
            v[at] = Point { cost, node };
            if count > 1 {
                v.drain(at + 1..at + count);
            }
        }
        None
    }

    fn combine(&mut self, left: Span, right: Span, local: Cost, pool: &[Point]) {
        let l = &pool[left.start..left.end];
        let r = &pool[right.start..right.end];
        let fastest_right = r[r.len() - 1].cost.ns;
        // Each row is sorted by increasing size and decreasing latency.
        // A predecessor that beats the current pair on both axes also
        // beats every later pair until its latency is strictly lower.
        let mut i = 0;
        while i < l.len() {
            let base = local + l[i].cost;
            let mut j = 0;
            while j < r.len() {
                let cost = base + r[j].cost;
                let node = Node::Split(left.start + i, right.start + j);
                j += 1;
                if let Some(bound) = self.insert(cost, node) {
                    if base.ns + fastest_right >= bound {
                        if j == 1 {
                            // The first pair has minimum size across the remaining
                            // rows. Skip rows whose fastest pair is still dominated.
                            if local.ns + l[l.len() - 1].cost.ns + fastest_right >= bound {
                                return;
                            }
                            i += l[i + 1..]
                                .partition_point(|p| local.ns + p.cost.ns + fastest_right >= bound);
                        }
                        break;
                    }
                    j += r[j..].partition_point(|p| base.ns + p.cost.ns >= bound);
                }
            }
            i += 1;
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Span {
    start: usize,
    end: usize,
}

fn write_tree(pool: &[Point], id: usize, order: &[u8], out: &mut Vec<u8>) {
    match pool[id].node {
        Node::Leaf(sym) => out.extend([TreeOpcode::Leaf.to_byte(), sym]),
        Node::Flat(first, tag) => {
            out.push(tag);
            let start = usize::from(first);
            out.extend_from_slice(&order[start..start + (1 << (tag & 15))]);
        }
        Node::Split(a, b) => {
            out.push(TreeOpcode::Internal.to_byte());
            write_tree(pool, a, order, out);
            write_tree(pool, b, order, out);
        }
    }
}

struct Search<'a> {
    order: &'a [u8],
    prices: Prices<'a>,
    vertical: bool,
    pool: Vec<Point>,
}

impl Search<'_> {
    fn flat(&mut self, start: usize, width: u8, vertical: bool) -> Point {
        let tag = if vertical {
            TreeOpcode::VerticalFlat { depth: width }
        } else {
            TreeOpcode::Flat { depth: width }
        };
        let n = self.prices.rows(start, start + (1 << width));
        Point {
            cost: self.prices.flat(n, width, vertical),
            node: Node::Flat(start as u8, tag.to_byte()),
        }
    }

    fn solve(mut self, max_depth: u8) -> Vec<(Cost, Vec<u8>)> {
        let n = self.order.len();
        let key = |i: usize, j: usize| i * (n + 1) + j;
        let mut below = vec![Span::default(); n * (n + 1)];
        let mut layer = below.clone();

        let mut best = Frontier::default();
        // At depth d each child can hold at most 2^(max_depth-d-1)
        // symbols. Read their frontiers from the previous layer. Only
        // the root needs the entire alphabet in the final layer.
        for depth in (0..=max_depth).rev() {
            let cap = 1 << (max_depth - depth);
            let half = cap / 2;
            for lo in 0..if depth == 0 { 1 } else { n } {
                let first = if depth == 0 { n } else { lo + 1 };
                for hi in first..=(lo + cap).min(n) {
                    let len = hi - lo;
                    best.0.clear();
                    if len == 1 {
                        best.insert(Cost::default(), Node::Leaf(self.order[lo]));
                    } else {
                        let rows = self.prices.rows(lo, hi);
                        for k in (lo + 1).max(hi.saturating_sub(half))..=(hi - 1).min(lo + half) {
                            let (left, right) = (below[key(lo, k)], below[key(k, hi)]);
                            let right_rows = self.prices.rows(k, hi);
                            let split =
                                self.prices
                                    .split(depth, rows, right_rows, k - lo > 1, hi - k > 1);
                            best.combine(left, right, split, &self.pool);
                        }
                        if len >= 4 && len.is_power_of_two() {
                            let d = len.ilog2() as u8;
                            let p = self.flat(lo, d, false);
                            best.insert(p.cost, p.node);
                            if d < 8 && self.vertical {
                                let v = self.flat(lo, d, true);
                                best.insert(v.cost, v.node);
                            }
                        }
                    }
                    let start = self.pool.len();
                    self.pool.extend_from_slice(&best.0);
                    layer[key(lo, hi)] = Span {
                        start,
                        end: self.pool.len(),
                    };
                }
            }
            std::mem::swap(&mut layer, &mut below);
        }
        let root = below[key(0, n)];
        (root.start..root.end)
            .map(|idx| {
                let mut wire = Vec::new();
                write_tree(&self.pool, idx, self.order, &mut wire);
                (self.pool[idx].cost + self.prices.fixed(n == 1), wire)
            })
            .collect()
    }
}
