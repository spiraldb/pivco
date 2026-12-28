// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Lay out the bitmap and rank arenas of a validated GPU plan.
use pivco::gpu::DecodePlan;

// Start with sparse and rANS jobs first so raw ranks can run
// while those streams finish. Give expanded words and ranks matching
// offsets. Raw maps stay in the input and consume only the rank suffix.
pub(crate) fn compact_bitmaps(plan: &mut DecodePlan) -> usize {
    let mut first_raw = 0;
    let mut expanded = 0;
    for i in 0..plan.bitmaps.len() {
        let n = &mut plan.nodes[plan.bitmaps[i] as usize];
        if n.kind != 16 {
            n.rank = expanded;
            expanded += n.n.div_ceil(32);
            plan.bitmaps.swap(first_raw, i);
            first_raw += 1;
        }
    }
    let mut words = expanded;
    for &id in &plan.bitmaps[first_raw..] {
        let n = &mut plan.nodes[id as usize];
        n.rank = words;
        words += n.n.div_ceil(32);
    }
    debug_assert_eq!(words, plan.words);
    // For large plans dominated by long maps, mix raw and entropy jobs
    // by length so that the last thread groups finish on short runs.
    // Only the job list changes. Keep the compact arena offsets above.
    if plan.bitmaps.len() >= 4096 && plan.words as usize >= 256 * plan.bitmaps.len() {
        // Maps are at most 32,768 bits. Stable counting sort keeps
        // entropy work first within each 4,096-bit band.
        let bucket = |id: u32| 8 - (plan.nodes[id as usize].n as usize >> 12);
        let mut offsets = [0; 9];
        for &id in &plan.bitmaps {
            offsets[bucket(id)] += 1;
        }
        let mut start = 0;
        for offset in &mut offsets {
            let count = *offset;
            *offset = start;
            start += count;
        }
        let mut jobs = alloc::vec![0; plan.bitmaps.len()];
        for &id in &plan.bitmaps {
            let next = &mut offsets[bucket(id)];
            jobs[*next] = id;
            *next += 1;
        }
        plan.bitmaps = jobs;
    }
    expanded as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use pivco::gpu::Node;

    #[test]
    fn bitmap_job_order_miri() {
        let mut plan = DecodePlan::default();
        for (kind, n) in [(16, 33), (32, 128), (16, 31), (18, 65), (48, 19)] {
            plan.bitmaps.push(plan.nodes.len() as u32);
            plan.nodes.push(Node {
                kind,
                n,
                ..Node::default()
            });
            plan.words += n.div_ceil(32);
        }
        assert_eq!(compact_bitmaps(&mut plan), 8);
        assert_eq!(plan.bitmaps[..3], [1, 3, 4]);
        let mut end = 0;
        for &id in &plan.bitmaps {
            let node = plan.nodes[id as usize];
            assert_eq!(node.rank, end);
            end += node.n.div_ceil(32);
        }
        assert_eq!(end, plan.words);
    }

    #[test]
    fn long_bitmap_jobs_keep_compact_offsets() {
        let mut plan = DecodePlan::default();
        for id in 0..4096 {
            let n = (id % 9 * 4096).max(1);
            let kind = if id % 2 == 0 { 16 } else { 32 };
            plan.bitmaps.push(id);
            plan.nodes.push(Node {
                kind,
                n,
                ..Node::default()
            });
            plan.words += n.div_ceil(32);
        }
        let expanded = compact_bitmaps(&mut plan);
        let mut ids = plan.bitmaps.clone();
        assert!(ids.is_sorted_by_key(|&id| {
            let node = plan.nodes[id as usize];
            (core::cmp::Reverse(node.n >> 12), node.kind == 16)
        }));
        ids.sort_unstable();
        assert!(ids.iter().copied().eq(0..4096));
        ids.sort_unstable_by_key(|&id| plan.nodes[id as usize].rank);
        let mut end = 0;
        for id in ids {
            let node = plan.nodes[id as usize];
            assert_eq!(node.rank, end);
            assert_eq!(node.kind == 16, end as usize >= expanded);
            end += node.n.div_ceil(32);
        }
        assert_eq!(end, plan.words);
    }
}
