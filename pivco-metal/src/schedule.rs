// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Lower the validated GPU plan into ordered Metal dispatches.
//! Keep original descriptors for scalar execution whenever SIMD work diverges.
use alloc::vec::Vec;
use pivco::gpu::{DecodePlan, LEAF, Node, Tile};

// Direct roots, two splits, three splits, general traversal, windows and packed merges.
// Only the stack traversal needs multiple groups per tile.
pub(crate) const WIDTHS: [usize; 6] = [128, 128, 128, 32, 32, 32];

pub(crate) const PACKED_TILES: usize = 12_288;
pub(crate) const WINDOW_TILES: usize = 32_768;

/// Return (pipeline index, threadgroups, threads per group) for one traversal queue.
pub(crate) fn launch(queue: usize, tiles: usize, has_children: bool) -> (usize, usize, usize) {
    match queue {
        // Reusing a whole root word pays off only on large queues.
        1 if tiles >= WINDOW_TILES && has_children => (4, tiles, 32),
        // Short runs need the extra parallelism of four SIMD groups.
        1 if tiles >= PACKED_TILES => (5, tiles, 32),
        3 => (queue, tiles * 4, WIDTHS[queue]),
        _ => (queue, tiles, WIDTHS[queue]),
    }
}

// schedule_blocks fills these indirect grids after bitmap validation.
// The first 16 bytes hold status and stride. Each grid is (x, 1, 1, padding).
pub(crate) const GRIDS: usize = 6;
pub(crate) const GRID_BYTES: usize = 16;

// Only the root merge and direct queues can receive work on single-split
// trees. On deeper trees, direct, general and three-split runs use original
// data. Two intermediate merge queues then feed the final root merge.
pub(crate) fn indirect_grids(
    blocks: usize,
    tiles: usize,
    stride: usize,
    root_only: bool,
) -> impl Iterator<Item = (usize, usize, usize)> {
    // Device scheduling keeps raw pairs packed even on shorter queues.
    // Amortize their code loads over a full window on both wide passes.
    let merge = if !root_only && tiles >= 8192 {
        4
    } else {
        launch(1, tiles, false).0
    };
    let pipelines: [usize; GRIDS] = [0, 3, 2, 1, merge, merge];
    pipelines
        .into_iter()
        .enumerate()
        .filter_map(move |(i, pipeline)| {
            if root_only && i != 0 && i != GRIDS - 1 {
                return None;
            }
            let offset = (blocks + i * stride) * size_of::<Tile>();
            Some((pipeline, offset, (i + 1) * GRID_BYTES))
        })
}

// Bypasses have already been resolved. Stop at four splits since deeper
// subtrees all use the same kernel, independent of the actual tree depth.
fn splits(nodes: &[Node], id: u32, remaining: usize) -> usize {
    if remaining == 0 || id & LEAF != 0 {
        return 0;
    }
    let node = &nodes[id as usize];
    if !node.is_split() {
        return 0;
    }
    1 + splits(nodes, node.left, remaining - 1).max(splits(nodes, node.right, remaining - 1))
}

fn queue(nodes: &[Node], root: u32) -> usize {
    if root & LEAF != 0 {
        return 0;
    }
    let node = &nodes[root as usize];
    if node.has_leaf_children() {
        return 0;
    }
    match splits(nodes, root, 4) {
        0 => 0,
        1 | 2 => 1,
        3 => 2,
        _ => 3,
    }
}

// Stage every other level. A pass reads only the original
// body and completed deeper passes. Each queue holds whole, disjoint runs.
pub(crate) const PASSES: usize = 4;
const TEMPORARY: u32 = 1 << 31; // high bit of Tile.n in SIMD queues only

// Keep each contiguous run together until the final upload order is
// known. Only promotion can split a run, always at a tile boundary.
#[derive(Clone, Copy)]
struct Run {
    root: u32,
    pos: u32,
    out: u32,
    len: u32,
    temporary: bool,
}

impl Run {
    fn emit(self, tiles: &mut Vec<Tile>) {
        let flag = if self.temporary { TEMPORARY } else { 0 };
        tiles.extend(
            Tile::run(self.root, self.pos, self.out, self.len).map(|mut tile| {
                tile.n |= flag;
                tile
            }),
        );
    }
}

fn tile_count(runs: &[Run]) -> usize {
    runs.iter()
        .map(|r| r.len.div_ceil(Tile::BYTES) as usize)
        .sum()
}

#[derive(Default)]
struct Schedule {
    passes: [[Vec<Run>; 4]; PASSES],
    end: usize,
    limit: usize,
    max_depth: usize,
    pair_base: Option<usize>,
    pairs: Vec<u8>,
    identity: u32,
    merge_limit: usize,
    live_nodes: usize,
    merges: Vec<Merge>,
}

// At a staging boundary a raw literal pair is already a packed
// one-bit column. Keep the direct kernel for small runs.
const MIN_PAIR: usize = 2048;

impl Schedule {
    // Build two-split descriptors while the subtree is still hot. If the
    // merge table is full, the three-split kernel can walk these roots too.
    fn enqueue(&mut self, nodes: &[Node], pass: usize, mut run: Run) {
        let mut k = queue(nodes, run.root);
        if k == 1 {
            if self.merges.len() < self.merge_limit {
                let merge = Merge::new(nodes, run.root, self.identity);
                run.root = self.merges.len() as u32;
                self.merges.push(merge);
            } else {
                k = 2;
            }
        }
        // Merges inline their terminals. Other queues still walk their
        // roots, whose copied children precede them in the node array.
        if k != 1 && run.root & LEAF == 0 {
            self.live_nodes = self.live_nodes.max(run.root as usize + 1);
        }
        self.passes[pass][k].push(run);
    }

    // Copy only changed paths. The original nodes and bitmap jobs stay intact
    // for preparation and for the independent scalar reference.
    fn lower(&mut self, nodes: &mut Vec<Node>, id: u32, depth: usize) -> u32 {
        if id & LEAF != 0 || self.end >= self.limit {
            return id;
        }
        let mut node = nodes[id as usize];
        if !node.is_split() {
            return id;
        }

        let mut root = id;
        if depth < self.max_depth {
            let left = self.lower(nodes, node.left, depth + 1);
            let right = self.lower(nodes, node.right, depth + 1);
            if (left, right) != (node.left, node.right) {
                node.left = left;
                node.right = right;
                root = nodes.len() as u32;
                nodes.push(node);
            }
        }
        if depth == 0 || !depth.is_multiple_of(2) {
            return root;
        }

        if let Some(base) = self.pair_base
            && node.kind == 16
            && node.has_leaf_children()
            && node.n as usize >= MIN_PAIR
        {
            // Only the SIMD copy uses kind 1. The original node remains
            // a split for the scalar decoder. The two-entry table follows
            // the identity table in the shared symbol buffer.
            let aux = base + self.pairs.len();
            self.pairs.extend([node.left as u8, node.right as u8]);
            let flat = nodes.len() as u32;
            nodes.push(Node {
                kind: 1,
                aux: aux as u32,
                ..node
            });
            return flat;
        }

        // Only live symbol addresses are gathered, so alignment suffices.
        let start = self.end.next_multiple_of(8);
        let end = start + node.n as usize;
        if end > self.limit {
            return root;
        }
        self.end = end;
        if node.n != 0 {
            self.enqueue(
                nodes,
                depth / 2,
                Run {
                    root,
                    pos: 0,
                    out: start as u32,
                    len: node.n,
                    temporary: true,
                },
            );
        }

        // A staged terminal supplies symbol addresses directly. Its
        // offset is relative to the symbol buffer, not the wire.
        let flat = nodes.len() as u32;
        nodes.push(Node {
            kind: 10,
            n: node.n,
            src: start as u32,
            ..Node::default()
        });
        flat
    }
}

// Each row mirrors one uint4 in the two-split kernel. A missing branch
// passes its entire run to the first terminal. A raw literal pair has
// a bitmap but does not need a rank. Neither sentinel is a valid rank.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Merge {
    pub(crate) root: [u32; 4],
    pub(crate) branches: [[u32; 2]; 2],
    pub(crate) ends: [[u32; 4]; 4],
}

const _: () = assert!(size_of::<Merge>() == 96);

impl Merge {
    fn new(nodes: &[Node], root: u32, identity: u32) -> Self {
        let parent = nodes[root as usize];
        let mut merge = Self {
            root: [parent.src, parent.rank, parent.kind, 0],
            ..Self::default()
        };
        for (i, child) in [parent.left, parent.right].into_iter().enumerate() {
            if child & LEAF == 0 {
                let node = nodes[child as usize];
                if node.is_split() {
                    let pair = node.kind == 16 && node.has_leaf_children();
                    merge.branches[i] = [node.src, if pair { u32::MAX } else { node.rank }];
                    if node.kind == 16 {
                        merge.root[3] |= 1 << i;
                    }
                    merge.ends[2 * i] = Self::terminal(nodes, node.left, identity);
                    merge.ends[2 * i + 1] = Self::terminal(nodes, node.right, identity);
                    continue;
                }
            }
            merge.branches[i] = [u32::MAX, 0];
            merge.ends[2 * i] = Self::terminal(nodes, child, identity);
        }
        merge
    }

    fn terminal(nodes: &[Node], id: u32, identity: u32) -> [u32; 4] {
        if id & LEAF != 0 {
            return [0, 0, 0, identity + (id & 255)];
        }
        let n = nodes[id as usize];
        debug_assert!(!n.is_split());
        [n.kind & 127, n.vertical_len(), n.src, n.aux]
    }
}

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
    // by length so that the last SIMD groups finish on short runs.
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

// On mid-sized inputs only one extra dispatch level pays for itself,
// and only if the general queue has enough tiles to benefit.
pub(crate) fn staging_depth(plan: &DecodePlan) -> usize {
    if plan.tiles.len() + plan.shallow_tiles.len() < 512 {
        return if plan.tiles.len() >= 320 { 2 } else { 0 };
    }
    if plan.len >= 4 * 1024 * 1024 && plan.words as usize > plan.len / 16 {
        6
    } else {
        4
    }
}

// A merge with two packed inputs reads no temporary bytes. Move complete
// tiles into the preceding packed dispatch while preserving both launch
// thresholds. All other tiles keep their original dependency order.
fn promote_packed(merges: &[Merge], windows: &mut Vec<Run>, packed: &mut Vec<Run>) {
    let from = tile_count(windows);
    if from <= WINDOW_TILES {
        return;
    }
    let to = tile_count(packed);
    if !(PACKED_TILES..WINDOW_TILES).contains(&to) {
        return;
    }
    let mut room = (WINDOW_TILES - 1 - to).min(from - WINDOW_TILES);
    windows.retain_mut(|run| {
        if room == 0 {
            return true;
        }
        let merge = &merges[run.root as usize];
        if merge.branches.iter().any(|b| b[0] != u32::MAX)
            || !(1..=8).contains(&merge.ends[0][0])
            || !(1..=8).contains(&merge.ends[2][0])
        {
            return true;
        }
        // Only the last tile can have a partial group of eight.
        let eligible = if run.len & 7 == 0 {
            run.len.div_ceil(Tile::BYTES)
        } else {
            run.len / Tile::BYTES
        };
        let take = room.min(eligible as usize);
        if take == 0 {
            return true;
        }
        room -= take;
        let len = run.len.min(take as u32 * Tile::BYTES);
        packed.push(Run { len, ..*run });
        if len == run.len {
            return false;
        }
        run.pos += len;
        run.out += len;
        run.len -= len;
        true
    });
}

pub(crate) struct Dispatch {
    pub(crate) merges: Vec<Merge>,
    pub(crate) tiles: Vec<Tile>,
    pub(crate) queues: [[usize; 4]; PASSES],
    pub(crate) first: usize,
    pub(crate) scratch: usize,
}

pub(crate) fn schedule(plan: &mut DecodePlan, max_buffer: usize, max_depth: usize) -> Dispatch {
    let original_nodes = plan.nodes.len();
    // An identity table gives every literal an address in the same buffer
    // as the original symbol tables and the temporary decoded runs.
    let identity = plan.symbols.len();
    let pair_base = identity + 256;
    // On short queues, re-reading packed codes can cost more than
    // staging them. Literal pairs are disjoint, so their combined length
    // cannot exceed the output. Bound the table without rescanning nodes.
    let pairs = if max_depth > 0 && plan.tiles.len() >= WINDOW_TILES {
        plan.len / MIN_PAIR
    } else {
        0
    };
    let start = pair_base + 2 * pairs;
    // A node can produce at most one copy and one synthetic flat. Fall
    // back to the original traversal when indices cannot represent them.
    let tables_fit = start <= max_buffer.min(u32::MAX as usize);
    let room = max_depth != 0 && plan.nodes.len() < LEAF as usize / 3 && tables_fit;
    // Staging at depths 2, 4 and 6 can exhaust a single output length
    // before the last blocks. Leave those blocks room to use merges
    // instead of stack traversal. Only actual temporary runs are allocated.
    let budget = if max_depth == 6 {
        plan.len + plan.len / 2
    } else {
        plan.len
    };
    let mut stages = Schedule {
        identity: identity as u32,
        live_nodes: original_nodes,
        merge_limit: if tables_fit {
            (max_buffer / size_of::<Merge>()).min(u32::MAX as usize)
        } else {
            0
        },
        pair_base: (pairs != 0).then_some(pair_base),
        end: start,
        limit: if room {
            (start + budget).min(max_buffer).min(u32::MAX as usize)
        } else {
            start
        },
        max_depth,
        ..Schedule::default()
    };
    for list in [&plan.tiles, &plan.shallow_tiles] {
        // Each block starts at pos zero, including adjacent blocks that
        // resolve to the same literal.
        for run in list.chunk_by(|_, b| b.pos != 0) {
            let root = stages.lower(&mut plan.nodes, run[0].root, 0);
            let last = run[run.len() - 1];
            stages.enqueue(
                &plan.nodes,
                0,
                Run {
                    root,
                    pos: 0,
                    out: run[0].out,
                    len: last.pos + last.n,
                    temporary: false,
                },
            );
            plan.nodes.truncate(stages.live_nodes);
        }
    }
    let scratch = stages.end - start;
    let merges = stages.merges;
    if scratch != 0 {
        // Direct tiles have no dependencies beyond preparation. They
        // can run alongside the deepest traversal in this plan.
        let (deepest, rest) = stages.passes[..=max_depth / 2].split_last_mut().unwrap();
        for pass in rest {
            deepest[0].append(&mut pass[0]);
        }
        // Small three-split runs can share an existing stack dispatch.
        for [_, _, three, deep] in &mut stages.passes {
            if !deep.is_empty() && tile_count(three) <= 1024 {
                deep.append(three);
            }
        }
    }
    for i in 1..PASSES {
        let (later, earlier) = stages.passes.split_at_mut(i);
        promote_packed(&merges, &mut later[i - 1][1], &mut earlier[0][1]);
    }
    // Preserve the scalar roots only when SIMD changes the descriptors.
    let first = if scratch == 0 && stages.pairs.is_empty() && merges.is_empty() {
        0
    } else {
        plan.tiles.len() + plan.shallow_tiles.len()
    };
    let queues = stages
        .passes
        .each_ref()
        .map(|pass| pass.each_ref().map(|runs| tile_count(runs)));
    let count = first + queues.iter().flatten().sum::<usize>();
    if first != 0
        && (count > max_buffer / size_of::<Tile>()
            || plan.nodes.len() > max_buffer / size_of::<Node>())
    {
        plan.nodes.truncate(original_nodes);
        drop(stages.passes);
        drop(merges);
        return schedule(plan, 0, 0);
    }
    let mut tiles = Vec::with_capacity(count);
    if first != 0 {
        plan.symbols.extend(0..=255);
        assert!(stages.pairs.len() <= 2 * pairs);
        plan.symbols.extend_from_slice(&stages.pairs);
        if scratch != 0 {
            plan.symbols.resize(start, 0);
        }
        tiles.append(&mut plan.tiles);
        tiles.append(&mut plan.shallow_tiles);
    }
    for run in stages.passes.into_iter().rev().flatten().flatten() {
        run.emit(&mut tiles);
    }
    Dispatch {
        merges,
        tiles,
        queues,
        first,
        scratch,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indirect_grids_miri() {
        for tiles in [512, 8191, 8192, PACKED_TILES, WINDOW_TILES] {
            for root_only in [true, false] {
                let stride = tiles * 2;
                let blocks = tiles / 32;
                let mut last = None;
                let mut count = 0;
                for (pipeline, offset, grid) in indirect_grids(blocks, tiles, stride, root_only) {
                    assert!(pipeline < WIDTHS.len());
                    let index = grid / GRID_BYTES - 1;
                    assert!(index < GRIDS);
                    assert_eq!(offset, (blocks + index * stride) * size_of::<Tile>());
                    last = Some(pipeline);
                    count += 1;
                }
                assert_eq!(count, if root_only { 2 } else { GRIDS });
                let expected = match (root_only, tiles) {
                    (false, 8192..) => 4,
                    (true, PACKED_TILES..) => 5,
                    _ => 1,
                };
                assert_eq!(last, Some(expected));
            }
        }
    }

    // Five splits, with a literal sibling at every level.
    fn chain(lengths: [u32; 5]) -> DecodePlan {
        let mut plan = DecodePlan {
            len: lengths[0] as usize,
            ..DecodePlan::default()
        };
        for (i, n) in lengths.into_iter().enumerate() {
            plan.nodes.push(Node {
                kind: 16,
                n,
                left: if i == 4 { LEAF | 7 } else { i as u32 + 1 },
                right: LEAF | i as u32,
                ..Node::default()
            });
        }
        for pos in (0..lengths[0]).step_by(1024) {
            plan.tiles.push(Tile {
                root: 0,
                pos,
                out: pos,
                n: (lengths[0] - pos).min(1024),
            });
        }
        plan
    }

    #[test]
    fn tile_launch_miri() {
        assert_eq!(launch(1, 12287, true), (1, 12287, 128));
        assert_eq!(launch(1, 12288, true), (5, 12288, 32));
        assert_eq!(launch(1, 12289, true), (5, 12289, 32));
        assert_eq!(launch(1, 32767, true), (5, 32767, 32));
        assert_eq!(launch(1, 32768, false), (5, 32768, 32));
        assert_eq!(launch(1, 32768, true), (4, 32768, 32));
        assert_eq!(launch(1, 32769, true), (4, 32769, 32));
        for tiles in [1, 12288, 32768] {
            assert_eq!(launch(0, tiles, true), (0, tiles, 128));
            assert_eq!(launch(2, tiles, true), (2, tiles, 128));
            assert_eq!(launch(3, tiles, true), (3, 4 * tiles, 32));
        }
    }

    #[test]
    fn staging_depth_miri() {
        let tile = Tile {
            root: 0,
            pos: 0,
            out: 0,
            n: 1024,
        };
        let mut plan = DecodePlan::default();
        plan.tiles.resize(319, tile);
        plan.shallow_tiles.resize(191, tile);
        assert_eq!(staging_depth(&plan), 0);
        plan.tiles.push(tile);
        assert_eq!(staging_depth(&plan), 2);
        plan.shallow_tiles.push(tile);
        assert_eq!(staging_depth(&plan), 4);
        plan.len = 4 * 1024 * 1024;
        plan.words = (plan.len / 16) as u32;
        assert_eq!(staging_depth(&plan), 4);
        plan.words += 1;
        assert_eq!(staging_depth(&plan), 6);
    }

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

    #[test]
    fn compact_and_merge_miri() {
        let mut plan = chain([4096, 97, 33, 0, 0]);
        plan.nodes[0].src = 15;
        plan.nodes[1].kind = 32;
        plan.nodes[1].src = 527;
        plan.nodes[2] = Node {
            kind: 2,
            n: 33,
            src: 678,
            ..Node::default()
        };
        plan.symbols.extend([5, 6, 7, 8]);
        plan.bitmaps.extend([0, 1]);
        plan.words = 132;
        assert_eq!(compact_bitmaps(&mut plan), 4);
        assert_eq!(plan.bitmaps, [1, 0]);
        assert_eq!((plan.nodes[0].rank, plan.nodes[1].rank), (4, 0));

        // A descriptor is shared across four tiles. Without room for
        // the identity table, the original tiles must remain usable.
        let fallback = schedule(&mut plan, 259, 0);
        assert_eq!(fallback.queues[0], [0, 0, 4, 0]);
        assert_eq!(fallback.first, 0);
        assert!(fallback.merges.is_empty());
        let d = schedule(&mut plan, 260, 0);
        assert_eq!(d.queues[0], [0, 4, 0, 0]);
        assert_eq!((d.first, d.merges.len()), (4, 1));
        let m = d.merges[0];
        assert_eq!(m.root, [15, 4, 16, 0]);
        assert_eq!(m.branches, [[527, 0], [u32::MAX, 0]]);
        assert_eq!(m.ends[0], [2, 0, 678, 0]);
        assert_eq!(m.ends[1], [0, 0, 0, 5]);
        assert_eq!(m.ends[2], [0, 0, 0, 4]);
        assert_eq!(m.ends[3], [0; 4]);

        // A raw literal pair needs its source but no rank lookup.
        plan.nodes[1].kind = 16;
        plan.nodes[1].left = LEAF | 23;
        let m = Merge::new(&plan.nodes, 0, 4);
        assert_eq!(m.root[3], 1);
        assert_eq!(m.branches[0], [527, u32::MAX]);
        assert_eq!(m.ends[0], [0, 0, 0, 27]);
    }

    #[test]
    fn vertical_tail_offsets_miri() {
        for (depth, tile) in [(2, 256), (3, 512), (4, 128), (5, 512), (6, 256), (7, 512)] {
            for n in [tile - 1, tile, tile + 7, 3 * tile - 1] {
                let node = Node {
                    kind: 128 + depth,
                    n,
                    src: 11,
                    aux: 9,
                    ..Node::default()
                };
                assert_eq!(
                    Merge::terminal(&[node], 0, 0),
                    [depth, n / tile * tile, 11, 9]
                );
            }
        }
    }

    #[test]
    fn raw_pair_staging_miri() {
        for (kind, n, folded) in [(16, 2047, false), (16, 2048, true), (32, 2048, false)] {
            let mut plan = chain([4096, 3073, n, 0, 0]);
            plan.nodes[2].kind = kind;
            plan.nodes[2].left = LEAF | 239;
            plan.nodes[2].src = 75;
            let mut stages = Schedule {
                end: 258,
                limit: 4352,
                max_depth: 2,
                pair_base: Some(256),
                ..Schedule::default()
            };
            let root = stages.lower(&mut plan.nodes, 0, 0);
            let m = Merge::new(&plan.nodes, root, 0);
            assert_eq!(plan.nodes[2].kind, kind);
            if folded {
                assert_eq!(m.ends[0], [1, 0, 75, 256]);
                assert_eq!(stages.pairs, [239, 2]);
                assert!(stages.passes[1][0].is_empty());
            } else {
                assert_eq!(m.ends[0], [10, 0, 264, 0]);
                assert!(stages.pairs.is_empty());
                assert_eq!(tile_count(&stages.passes[1][0]), 2);
            }
        }
    }

    #[test]
    fn promote_only_independent_packed_tiles() {
        let flat = Merge {
            branches: [[u32::MAX, 0]; 2],
            ends: [[2, 0, 0, 0], [0; 4], [5, 512, 0, 0], [0; 4]],
            ..Merge::default()
        };
        let mut staged = flat;
        staged.ends[2][0] = 10;
        let mut split = flat;
        split.branches[0][0] = 0;
        let merges = [flat, staged, split];
        let run = Run {
            root: 0,
            pos: 0,
            out: 42,
            len: 2048 + 7,
            temporary: true,
        };
        for (from, to, moved) in [
            (WINDOW_TILES + 1, PACKED_TILES, 1),
            (WINDOW_TILES + 2, WINDOW_TILES - 2, 1),
            (WINDOW_TILES + 3, PACKED_TILES, 2),
        ] {
            let mut windows = alloc::vec![
                Run {
                    root: 1,
                    len: (from as u32 - 6) * 1024,
                    ..run
                },
                Run { root: 2, ..run },
                run,
            ];
            let mut packed = alloc::vec![Run {
                len: to as u32 * 1024,
                ..run
            }];
            promote_packed(&merges, &mut windows, &mut packed);
            assert_eq!(
                (tile_count(&windows), tile_count(&packed)),
                (from - moved, to + moved)
            );
            assert_eq!((windows[0].root, windows[1].root), (1, 2));
            let mut tiles = Vec::new();
            packed[1].emit(&mut tiles);
            assert_eq!(tiles.len(), moved);
            windows[2].emit(&mut tiles);
            assert_eq!(tiles.len(), 3);
            for (i, tile) in tiles.iter().enumerate() {
                assert_eq!(tile.pos, i as u32 * 1024);
                assert_eq!(tile.out, tile.pos + 42);
                assert_eq!(tile.n, TEMPORARY | if i == 2 { 7 } else { 1024 });
            }
        }
    }

    #[test]
    fn staged_subtrees_miri() {
        let lengths = [4096, 3073, 2051, 2001, 1025];
        let mut plan = chain(lengths);
        let d = schedule(&mut plan, usize::MAX, 4);
        assert_eq!(d.queues, [[0, 4, 0, 0], [0, 3, 0, 0], [2, 0, 0, 0], [0; 4]]);
        assert_eq!(d.first, 4);
        assert!(d.tiles[..4].iter().all(|t| t.root == 0 && t.n == 1024));
        assert_eq!(plan.nodes[1].left, 2);
        assert!(plan.symbols.iter().copied().eq(0..=255));
        assert_eq!(d.merges.len(), 2);
        // Both merges inline their inputs, so only the scalar nodes remain.
        assert_eq!(plan.nodes.len(), lengths.len());
        let merge = |tile: &Tile| &d.merges[tile.root as usize];
        assert_eq!(merge(&d.tiles[6]).ends[0], [10, 0, 256, 0]);
        assert_eq!(merge(&d.tiles[9]).ends[0], [10, 0, 1288, 0]);
        let mut end = 256usize;
        for (run, n) in [(&d.tiles[4..6], 1025), (&d.tiles[6..9], 2051)] {
            let start = end.next_multiple_of(8);
            for t in run {
                assert_eq!(t.out as usize, start + t.pos as usize);
                assert_eq!(t.n, TEMPORARY | (n - t.pos).min(1024));
            }
            end = start + n as usize;
        }
        assert_eq!(256 + d.scratch, end);
        assert!(d.tiles[9..].iter().all(|t| t.n == 1024 && t.out == t.pos));

        // The deeper run fits exactly. Its parent stays in the final traversal.
        // A subsequent merge must preserve every copied ancestor.
        let mut plan = chain(lengths);
        plan.symbols.extend([1, 2, 3, 4]);
        append_merge(&mut plan);
        let start = (plan.symbols.len() + 256).next_multiple_of(8);
        let d = schedule(&mut plan, start + 1025, 4);
        assert_eq!(d.queues, [[0, 1, 0, 4], [0; 4], [2, 0, 0, 0], [0; 4]]);
        assert_eq!(plan.symbols.len() + d.scratch, start + 1025);
        let mut root = d.tiles.last().unwrap().root;
        for _ in 0..4 {
            let node = plan.nodes[root as usize];
            assert!(node.is_split());
            root = node.left;
        }
        let staged = plan.nodes[root as usize];
        assert_eq!(
            (staged.kind, staged.src, staged.n),
            (10, start as u32, 1025)
        );
    }

    // Add a shallow block with a flat child and one literal.
    fn append_merge(plan: &mut DecodePlan) {
        let root = plan.nodes.len() as u32;
        plan.nodes.push(Node {
            kind: 16,
            n: 64,
            left: root + 1,
            right: LEAF | 5,
            ..Node::default()
        });
        plan.nodes.push(Node {
            kind: 2,
            n: 32,
            ..Node::default()
        });
        plan.shallow_tiles
            .extend(Tile::run(root, 0, plan.len as u32, 64));
        plan.len += 64;
    }

    #[test]
    fn partial_merge_capacity_miri() {
        let mut plan = DecodePlan::default();
        plan.symbols.extend([1, 2, 3, 4]);
        for _ in 0..3 {
            append_merge(&mut plan);
        }
        // The identity table fits, but the last 96-byte descriptor does not.
        let d = schedule(&mut plan, 260, 0);
        assert_eq!(d.queues[0], [0, 2, 1, 0]);
        assert_eq!((d.first, d.merges.len()), (3, 2));
        assert_eq!(d.tiles[5].root, 4);
        assert_eq!(d.tiles[5].out, 128);
    }

    #[test]
    fn adjacent_literal_blocks_keep_separate_tails_miri() {
        // Adjacent blocks can resolve to the same leaf. A run ends at
        // the position reset, even when the root descriptor is unchanged.
        let literal = LEAF | 42;
        let mut plan = DecodePlan::default();
        for (pos, out, n) in [(0, 0, 1024), (1024, 1024, 3), (0, 1027, 7)] {
            plan.shallow_tiles.push(Tile {
                root: literal,
                pos,
                out,
                n,
            });
        }
        plan.len = 1034;
        let dispatch = schedule(&mut plan, usize::MAX, 0);
        assert_eq!(dispatch.queues[0], [3, 0, 0, 0]);
        assert_eq!(dispatch.first, 0);
        assert_eq!(dispatch.tiles.len(), plan.shallow_tiles.len());
        for (actual, expected) in dispatch.tiles.iter().zip(&plan.shallow_tiles) {
            assert_eq!(
                (actual.root, actual.pos, actual.out, actual.n),
                (expected.root, expected.pos, expected.out, expected.n)
            );
        }
    }

    #[test]
    fn deep_staging_budget_miri() {
        // Two materialized children together exceed the output length.
        // Only the deepest schedule with space for both can inline the root.
        for (depth, limit, staged) in [
            (6, usize::MAX, true),
            (6, 256 + 4096, false),
            (4, usize::MAX, false),
        ] {
            let mut plan = chain([4096, 3550, 2980, 2450, 2016]);
            let d = schedule(&mut plan, limit, depth);
            if staged {
                assert_eq!(d.scratch, 2016 + 2980);
                assert_eq!(d.queues[0], [0, 4, 0, 0]);
            } else {
                assert_eq!(d.scratch, 2016);
                assert_eq!(d.queues[0], [0, 0, 0, 4]);
            }
        }
    }

    #[test]
    fn staging_limits_miri() {
        // At 295 the deepest run fits but the copied nodes do not. Roll
        // back to the original traversal even after lowering has started.
        for limit in [256, 287, 295] {
            let mut plan = chain([4096, 3073, 110, 83, 39]);
            let d = schedule(&mut plan, limit, 4);
            assert_eq!((d.first, d.scratch, d.tiles.len()), (0, 0, 4));
            assert_eq!(plan.nodes.len(), 5);
            assert!(plan.symbols.is_empty());
            assert!(d.tiles.iter().all(|t| t.root == 0));
        }
    }
}
