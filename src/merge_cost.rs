// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Prefer trees that process fewer symbols in bitmap merges. The comparison
//! uses the same cost on every CPU, including readers without fused kernels.

use crate::bitmap_rans::estimate_node_bitmap_bits;
use crate::error::Result;
use crate::joint::{JointEffort, ShallowDepth};
use crate::tree::MAX_SYMBOLS;
use crate::tree::{ChildSpec, PivcoNode, PivcoTree};

struct Score {
    bits: u64,
    work: u64,
}

// One pass to emit the symbols, then one visit per symbol per nonconstant
// bitmap. Raw code bits exclude block padding and metadata.
fn score(tree: &PivcoTree, counts: &[u64; MAX_SYMBOLS], rows: u64, block: usize) -> Option<Score> {
    let mut score = Score {
        bits: 8 * tree.serialized_len() as u64,
        work: rows,
    };
    // The nodes are in preorder, so a reverse pass has both child counts available.
    let mut mass = [0u64; MAX_SYMBOLS];
    let project = |n: u64| {
        ((u128::from(n) * block as u128 + u128::from(rows / 2)) / u128::from(rows)) as usize
    };
    for (i, node) in tree.nodes.iter().enumerate().rev() {
        match *node {
            PivcoNode::SingleLeaf { .. } => return None,
            PivcoNode::Flat {
                depth, base_rank, ..
            } => {
                let start = usize::from(base_rank);
                mass[i] = tree.rank_to_sym()[start..start + (1 << depth)]
                    .iter()
                    .map(|&sym| counts[usize::from(sym)])
                    .sum::<u64>();
                score.bits += mass[i] * u64::from(depth);
            }
            PivcoNode::Internal {
                tree_depth,
                left_child,
                right_child,
                ..
            } => {
                let child = |c| match c {
                    ChildSpec::Node(index) => mass[usize::from(index)],
                    ChildSpec::Leaf(sym) => counts[usize::from(sym)],
                };
                let r = child(right_child);
                let n = child(left_child) + r;
                mass[i] = n;
                let leaves = matches!(
                    (left_child, right_child),
                    (ChildSpec::Leaf(_), ChildSpec::Leaf(_))
                );
                let bits = |pha| {
                    estimate_node_bitmap_bits(
                        project(n),
                        project(r),
                        usize::from(tree_depth),
                        leaves,
                        pha,
                    )
                };
                // Sparse and rANS bitmaps have different size and decode costs.
                // Keep the existing planner when it would compress a bitmap.
                if bits(true) < bits(false) {
                    return None;
                }
                score.bits += n;
                if r != 0 && r != n {
                    score.work += n;
                }
            }
        }
    }
    Some(score)
}

// A global histogram can hide a change of alphabet between segments. Keep
// Fast when more than a sixth of the probability mass moves in any segment.
fn representative(total: &[u64; MAX_SYMBOLS], rows: u64, segment: &[u64; MAX_SYMBOLS]) -> bool {
    let n = u128::from(segment.iter().sum::<u64>());
    let rows = u128::from(rows);
    let distance = segment
        .iter()
        .zip(total)
        .map(|(&c, &t)| (u128::from(c) * rows).abs_diff(u128::from(t) * n))
        .sum::<u128>();
    distance <= n * rows / 3
}

pub(crate) fn choose(
    tree: &mut PivcoTree,
    counts: &[u64; MAX_SYMBOLS],
    rows: u64,
    block: usize,
    segments: &[[u64; MAX_SYMBOLS]],
    fit: impl Fn(JointEffort) -> Result<PivcoTree>,
) -> Result<JointEffort> {
    let Some(reference) = score(tree, counts, rows, block) else {
        return Ok(JointEffort::Fast);
    };
    // Skip narrow alphabets and nearly incompressible streams. Neither
    // typically has enough merge work to pay for the additional fits.
    if reference.bits < 2 * rows
        || reference.bits >= 79 * rows / 10
        || !segments
            .iter()
            .all(|hist| representative(counts, rows, hist))
    {
        return Ok(JointEffort::Fast);
    }
    // Require at least 12.5% less work for at most 2.5% more estimated bits
    // than Fast. This budget applies to the model, before segment selection.
    let mut best = reference.work * 7 / 8;
    let mut selected = JointEffort::Fast;
    for depth in [ShallowDepth::D2, ShallowDepth::D3] {
        let effort = JointEffort::Shallow(depth);
        let candidate = fit(effort)?;
        if let Some(cost) = score(&candidate, counts, rows, block)
            && cost.bits <= reference.bits * 41 / 40
            && cost.work < best
        {
            best = cost.work;
            selected = effort;
            *tree = candidate;
        }
    }
    Ok(selected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::PivcoTreeMode;

    #[test]
    fn segment_shift_prevents_global_choice() {
        let mut counts = [0; MAX_SYMBOLS];
        counts[..8].fill(1024);
        let mut segment = [0; MAX_SYMBOLS];
        segment[..8].fill(512);
        assert!(representative(&counts, 8192, &segment));
        segment[..4].fill(1024);
        segment[4..8].fill(0);
        assert!(!representative(&counts, 8192, &segment));
    }

    #[test]
    fn raw_merge_work_includes_materialization() -> Result<()> {
        // The root merges a four-symbol flat child and one leaf.
        let tree = PivcoTree::from_bytes(&[1, 2, 0, 1, 2, 3, 0, 4])?;
        let mut counts = [0; MAX_SYMBOLS];
        counts[..4].fill(1024);
        counts[4] = 4096;
        let cost = score(&tree, &counts, 8192, 8192).unwrap();
        assert_eq!(cost.bits, 8 * 8 + 8192 + 2 * 4096);
        assert_eq!(cost.work, 2 * 8192);
        // A sparse right child needs its own cost model.
        counts[4] = 1;
        assert!(score(&tree, &counts, 4097, 4097).is_none());
        Ok(())
    }

    #[test]
    fn shallow_candidate_reduces_merge_work_within_budget() -> Result<()> {
        let mut counts = [0; MAX_SYMBOLS];
        counts[..106].fill(4096);
        let rows = counts.iter().sum();
        let fit = |effort| {
            PivcoTree::from_histogram_with_options(
                &counts,
                PivcoTreeMode::Huffman,
                true,
                11,
                effort,
                true,
                16384,
            )
        };
        let mut tree = fit(JointEffort::Fast)?;
        let before = score(&tree, &counts, rows, 16384).unwrap();
        let effort = choose(&mut tree, &counts, rows, 16384, &[counts], fit)?;
        assert!(effort.is_shallow_flat());
        let after = score(&tree, &counts, rows, 16384).unwrap();
        assert!(after.work * 8 < before.work * 7);
        assert!(after.bits * 40 <= before.bits * 41);
        Ok(())
    }
}
