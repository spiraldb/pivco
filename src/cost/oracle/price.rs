// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Score one operation at a time. This additive objective excludes
//! cross-node fusion, container overhead, raw fallback and final padding.

use super::super::{Estimate, NONE, Walk, fixed};
use super::{Cost, MAX_SYMBOLS, Model, Op, PivcoTree};
use crate::bitmap_rans::{BitmapKind, estimate_node_bitmap};
use crate::error::pivco_ensure;

pub(super) struct Prices<'a> {
    pub(super) walk: Walk<'a>,
    pub(super) prefix: [usize; MAX_SYMBOLS + 1],
    pha: bool,
    identity: bool,
    rows: usize,
}

impl<'a> Prices<'a> {
    pub(super) fn new(
        model: Model,
        tree: &'a PivcoTree,
        counts: &[u64; MAX_SYMBOLS],
        order: &[u8],
        rows: usize,
        pha: bool,
    ) -> crate::Result<Self> {
        let total: u128 = counts.iter().copied().map(u128::from).sum();
        pivco_ensure!(
            (1..=crate::MAX_BYTE_BLOCK_SIZE).contains(&rows),
            "Invalid block length {rows}"
        );
        pivco_ensure!(
            total > 0 && !order.is_empty(),
            "Empty histogram or symbol order"
        );
        let mut prefix = [0; MAX_SYMBOLS + 1];
        let mut seen = [false; MAX_SYMBOLS];
        let mut mass = 0;
        for (i, &symbol) in order.iter().enumerate() {
            let s = usize::from(symbol);
            pivco_ensure!(
                !seen[s] && counts[s] != 0,
                "Invalid rank order at symbol {s}"
            );
            seen[s] = true;
            mass += u128::from(counts[s]);
            prefix[i + 1] = ((mass * rows as u128 + total / 2) / total) as usize;
        }
        pivco_ensure!(mass == total, "Rank order misses an input symbol");
        Ok(Self {
            walk: Walk {
                model,
                tree,
                cost: Estimate::default(),
            },
            prefix,
            pha,
            identity: order.iter().copied().eq(0..=255),
            rows,
        })
    }

    pub(super) fn rows(&self, lo: usize, hi: usize) -> usize {
        self.prefix[hi] - self.prefix[lo]
    }

    // Keep the estimator's step allocation across millions of split prices.
    fn reset(&mut self) -> &mut Walk<'a> {
        self.walk.cost.steps.clear();
        self.walk.cost.body_bytes = 0;
        self.walk.cost.header_bytes = 0;
        &mut self.walk
    }

    pub(super) fn fixed(&mut self, single: bool) -> Cost {
        let n = self.rows;
        let walk = self.reset();
        walk.add(0, Op::Block, n, NONE, fixed(95));
        if single {
            walk.add(0, Op::Node, n, NONE, fixed(75));
            walk.fill(0, n);
        }
        Cost {
            bytes: 0,
            ns: walk.cost.decode_ns(),
        }
    }

    pub(super) fn flat(&mut self, n: usize, d: u8, vertical: bool) -> Cost {
        if n == 0 {
            return Cost::default();
        }
        let identity = self.identity;
        let walk = self.reset();
        walk.add(0, Op::Node, n, NONE, fixed(75));
        if d == 8 {
            let (op, inst) = if identity {
                (Op::Copy, [10, 6, 4])
            } else {
                (Op::Map, [36, 48, 9])
            };
            walk.add(0, op, n, NONE, walk.model.kernel(n, inst, 2 * n, 0));
            walk.cost.body_bytes = n;
        } else {
            walk.flat(0, n, usize::from(d), vertical);
        }
        Cost {
            bytes: walk.cost.body_bytes,
            ns: walk.cost.decode_ns(),
        }
    }

    pub(super) fn split(&mut self, depth: u8, n: usize, r: usize, lv: bool, rv: bool) -> Cost {
        if n == 0 {
            return Cost::default();
        }
        let l = n - r;
        let vectors = usize::from(lv) + usize::from(rv);
        let kept = usize::from(lv) * l + usize::from(rv) * r;
        let bm = estimate_node_bitmap(n, r, usize::from(depth), vectors == 0, self.pha);
        let direct = depth == 0 && vectors == 0 && bm.kind == BitmapKind::Sparse;
        let w = self.reset();
        w.add(0, Op::Node, n, NONE, fixed(75));
        w.bitmap(0, n, l.min(r), &bm, direct);
        let bytes = bm.header_bytes + bm.body_bytes;
        if bm.kind == BitmapKind::Constant {
            if kept == 0 {
                w.fill(0, n);
            }
        } else if !direct {
            let (op, inst) = match vectors {
                0 => (Op::Pair, [16, 12, 4]),
                1 => (Op::OneVector, [38, 42, 8]),
                _ => (Op::TwoVectors, [58, 66, 12]),
            };
            w.merge(0, n, vectors, kept, op, inst);
        }
        Cost {
            bytes,
            ns: w.cost.decode_ns(),
        }
    }
}
