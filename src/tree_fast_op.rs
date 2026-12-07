// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Bounded-cost writer-side alphabetic planning. Histogram constructors retain the exact DP.
//! Reuse unconstrained optimal subtrees where they fit; otherwise explore the original split
//! and the two weighted-median neighbors, memoizing a bounded number of interval/depth states.
//! Failure or excess cost falls back to the exact height-limited builder.

use super::{
    MAX_RAW_NODES, MAX_SMALL_SYMS, MAX_SYMBOLS, PivcoTree, RawNodeArena, build_tri_row_bases,
    garsia_wachs_depths, reconstruct_alphabetic_depths,
};
use alloc::vec;
use alloc::vec::Vec;

#[derive(Clone, Copy)]
struct Original {
    cost: u64,
    left: u16,
    right: u16,
    split: u16,
    height: u8,
}
impl Original {
    const EMPTY: Self = Self {
        cost: 0,
        left: 0,
        right: 0,
        split: 0,
        height: 0,
    };
}
#[derive(Clone, Copy)]
struct Memo {
    cost: u64,
    key: u32,
    split: u16,
}
impl Memo {
    const EMPTY: Self = Self {
        cost: 0,
        key: 0,
        split: 0,
    };
}
// At most 4,096 expanded states; keep the open-addressed cache below half full. Limit probe
// chains as well as work so adversarial histograms can always fall back to the exact builder.
const MEMO_SLOTS: usize = 8192;

struct Solver<'a> {
    active: &'a [(u8, u64)],
    prefix: [u64; MAX_SYMBOLS + 1],
    rows: [usize; MAX_SYMBOLS],
    original: [Original; MAX_RAW_NODES],
    original_at: Vec<u16>,
    memo: Vec<Memo>,
    states: usize,
}

impl<'a> Solver<'a> {
    fn new(active: &'a [(u8, u64)], levels: &[u8]) -> Self {
        let n = active.len();
        let mut solver = Self {
            active,
            prefix: [0; MAX_SYMBOLS + 1],
            rows: build_tri_row_bases(n),
            original: [Original::EMPTY; MAX_RAW_NODES],
            original_at: vec![0; n * (n + 1) / 2],
            memo: Vec::new(),
            states: 0,
        };
        for (i, &(_, weight)) in active.iter().enumerate() {
            solver.prefix[i + 1] = solver.prefix[i] + weight;
        }
        let mut stack = [(0usize, 0u8, 0usize, 0usize); MAX_SYMBOLS];
        let mut len = 0;
        let mut next = n;
        for i in 0..n {
            stack[len] = (i, levels[i], i, i + 1);
            len += 1;
            solver.original_at[solver.rows[i] + i] = (i + 1) as u16;
            while len >= 2 && stack[len - 2].1 == stack[len - 1].1 {
                let (left, level, lo, _) = stack[len - 2];
                let (right, _, split, hi) = stack[len - 1];
                let l = solver.original[left];
                let r = solver.original[right];
                solver.original[next] = Original {
                    cost: l.cost + r.cost + solver.prefix[hi] - solver.prefix[lo],
                    left: left as u16,
                    right: right as u16,
                    split: split as u16,
                    height: l.height.max(r.height) + 1,
                };
                solver.original_at[solver.rows[lo] + hi - 1] = (next + 1) as u16;
                stack[len - 2] = (next, level - 1, lo, hi);
                len -= 1;
                next += 1;
            }
        }
        debug_assert_eq!(len, 1);
        solver
    }
    fn original(&self, lo: usize, hi: usize) -> Option<Original> {
        let id = self.original_at[self.rows[lo] + hi - 1];
        if id == 0 {
            None
        } else {
            Some(self.original[id as usize - 1])
        }
    }
    fn key(&self, lo: usize, hi: usize, height: u8) -> u32 {
        (((u32::from(height)) << 16) | (self.rows[lo] + hi - 1) as u32) + 1
    }
    fn slot(&self, key: u32) -> Option<usize> {
        let mut idx = (key.wrapping_mul(0x9E37_79B9) >> 19) as usize;
        for _ in 0..64 {
            if self.memo[idx].key == 0 || self.memo[idx].key == key {
                return Some(idx);
            }
            idx = (idx + 1) & (MEMO_SLOTS - 1);
        }
        None
    }
    fn cost(&mut self, lo: usize, hi: usize, height: u8) -> Option<u64> {
        let n = hi - lo;
        if n == 1 {
            return Some(0);
        }
        let original = self.original(lo, hi);
        if let Some(old) = original
            && old.height <= height
        {
            return Some(old.cost);
        }
        if n == 2 {
            return Some(self.prefix[hi] - self.prefix[lo]);
        }
        let key = self.key(lo, hi, height);
        let at = self.slot(key)?;
        if self.memo[at].key == key {
            return Some(self.memo[at].cost);
        }
        self.states += 1;
        if self.states > 4096 {
            return None;
        }
        let cap = 1usize << (height - 1);
        let first = (lo + 1).max(hi.saturating_sub(cap));
        let last = (hi - 1).min(lo + cap);
        let target = (self.prefix[lo] + self.prefix[hi]).div_ceil(2);
        let center = (first + self.prefix[first..=last].partition_point(|&p| p < target)).min(last);
        let old_split = original.map_or(center, |o| (o.split as usize).clamp(first, last));
        let mut candidates = [center, center.saturating_sub(1).max(first), old_split];
        candidates.sort_unstable();
        let mut best = u64::MAX;
        let mut split = first;
        for (i, &k) in candidates.iter().enumerate() {
            if i > 0 && k == candidates[i - 1] {
                continue;
            }
            let cost = self.cost(lo, k, height - 1)? + self.cost(k, hi, height - 1)?;
            if cost < best {
                best = cost;
                split = k;
            }
        }
        best += self.prefix[hi] - self.prefix[lo];
        let at = self.slot(key)?;
        self.memo[at] = Memo {
            cost: best,
            key,
            split: split as u16,
        };
        Some(best)
    }
    fn emit_original(&self, id: usize, arena: &mut RawNodeArena) -> u16 {
        if id < self.active.len() {
            return arena.push_leaf(self.active[id].0);
        }
        let node = self.original[id];
        let left = self.emit_original(node.left as usize, arena);
        let right = self.emit_original(node.right as usize, arena);
        arena.push_branch(left, right)
    }
    fn emit(&self, lo: usize, hi: usize, height: u8, arena: &mut RawNodeArena) -> Option<u16> {
        if hi - lo == 1 {
            return Some(arena.push_leaf(self.active[lo].0));
        }
        if let Some(old) = self.original(lo, hi)
            && old.height <= height
        {
            let id = usize::from(self.original_at[self.rows[lo] + hi - 1]) - 1;
            return Some(self.emit_original(id, arena));
        }
        let split = if hi - lo == 2 {
            lo + 1
        } else {
            let key = self.key(lo, hi, height);
            let slot = self.memo[self.slot(key)?];
            if slot.key != key {
                return None;
            }
            slot.split as usize
        };
        let left = self.emit(lo, split, height - 1, arena)?;
        let right = self.emit(split, hi, height - 1, arena)?;
        Some(arena.push_branch(left, right))
    }
}

impl PivcoTree {
    /// Tries a writer-side alphabetic tree within `budget / 1000` of the unconstrained optimum,
    /// which is also a lower bound on the height-limited optimum. The public histogram builders
    /// remain exact. Inputs must use the byte encoder's validated maximum depth.
    pub(crate) fn from_histogram_fast_op(
        counts: &[u64; MAX_SYMBOLS],
        max_depth: u8,
        budget: u16,
    ) -> Option<Self> {
        let mut active = [(0u8, 0u64); MAX_SYMBOLS];
        let mut n = 0;
        let mut total = 0u128;
        let mut min = u64::MAX;
        let mut max = 0;
        for (sym, &weight) in counts.iter().enumerate() {
            if weight != 0 {
                active[n] = (sym as u8, weight);
                n += 1;
                total += u128::from(weight);
                min = min.min(weight);
                max = max.max(weight);
            }
        }
        if n <= MAX_SMALL_SYMS
            || total > u128::from(u64::MAX) / 512
            || min == max
            || (n.is_power_of_two() && min.saturating_mul(2) >= max)
        {
            return None;
        }
        let active = &active[..n];
        let max_depth = max_depth.max(n.next_power_of_two().trailing_zeros() as u8);
        let levels = if total <= u128::from(u32::MAX / 512) {
            garsia_wachs_depths::<u32>(active)
        } else {
            garsia_wachs_depths::<u64>(active)
        };
        if levels[..n].iter().all(|&d| d <= max_depth) {
            let mut arena = RawNodeArena::<MAX_RAW_NODES>::new();
            let root = reconstruct_alphabetic_depths(active, &levels, &mut arena);
            return Some(Self::compile_raw_tree(&arena, root, true, false));
        }
        let mut solver = Solver::new(active, &levels);
        let root_original = solver.original(0, n)?;
        debug_assert!(root_original.height > max_depth);
        solver.memo = vec![Memo::EMPTY; MEMO_SLOTS];
        let cost = solver.cost(0, n, max_depth)?;
        debug_assert!(cost >= root_original.cost);
        if u128::from(cost) * 1000 > u128::from(root_original.cost) * (1000 + u128::from(budget)) {
            return None;
        }
        let mut arena = RawNodeArena::<MAX_RAW_NODES>::new();
        let root = solver.emit(0, n, max_depth, &mut arena)?;
        Some(Self::compile_raw_tree(&arena, root, true, false))
    }
}
