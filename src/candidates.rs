// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Offline tree searches for CPU and GPU readers. Every candidate uses the
//! standard byte encoder, regardless of where its stream will be decoded.

use crate::budget::preset;
use crate::{ByteOptions, EncodedBytes, JointEffort, PivcoTree, ShallowDepth, histogram};
use alloc::{format, string::String, vec, vec::Vec};
use core::cmp::Reverse;

const MODES: [(&str, ByteOptions); 2] = [("ph", ByteOptions::ph()), ("pha", ByteOptions::pha())];
const SEGMENTS: &[usize] = &[1, 2, 4, 8, 16, 0];

/// An encoder preset with an optional fixed tree.
pub struct Candidate {
    pub name: String,
    opts: ByteOptions,
    tree: Option<Vec<u8>>,
}

impl Candidate {
    /// Encode the input used to build this pool.
    pub fn encode(&self, input: &[u8]) -> crate::Result<EncodedBytes> {
        match &self.tree {
            Some(tree) => {
                EncodedBytes::encode_with_tree(input, PivcoTree::from_bytes(tree)?, self.opts)
            }
            None => EncodedBytes::encode(input, self.opts),
        }
    }
}

// Split adjacent symbols at the median rank so that short, locally
// constant ranges can collapse all the way to a literal.
fn balanced_tree(symbols: &[u8], tree: &mut Vec<u8>) {
    if symbols.len() == 1 {
        tree.extend([0, symbols[0]]);
    } else {
        let (left, right) = symbols.split_at(symbols.len() / 2);
        tree.push(1);
        balanced_tree(left, tree);
        balanced_tree(right, tree);
    }
}

fn group_leaf(symbols: &[u8], width: u8, tree: &mut Vec<u8>) {
    if width < 2 {
        balanced_tree(symbols, tree);
    } else {
        tree.push(width);
        tree.extend_from_slice(symbols);
    }
}

/// Extra mixed-pool PHA candidates for a second, size-capped search.
/// These can change both block size and symbol order. Keep the parent
/// selection as a fallback and compare complete files against its byte count.
#[must_use]
pub fn compression_layouts(data: &[u8]) -> Vec<Candidate> {
    let hist = histogram(data);
    let mut symbols: Vec<u8> = (0..=255).filter(|&v| hist[v as usize] != 0).collect();
    let count = symbols.len();
    if count < 2 {
        return Vec::new();
    }
    let mut result = Vec::new();
    let mut add = |name, tree: Vec<u8>, block| {
        result.push(Candidate {
            name,
            opts: ByteOptions::pha().with_block_size(block),
            tree: Some(tree),
        });
    };
    let natural = symbols.clone();
    let mut ordered = Vec::new();
    balanced_tree(&symbols, &mut ordered);
    symbols.sort_by_key(|&v| Reverse(hist[v as usize]));
    let mut ranked = Vec::new();
    balanced_tree(&symbols, &mut ranked);
    for block in [512, 1024, 2048, 4096, 8192, 16384] {
        add(format!("pha-local-{block}"), ordered.clone(), block);
        if ordered != ranked && count > 2 {
            add(format!("pha-ranked-{block}"), ranked.clone(), block);
        }
    }

    // With one symbol beyond a power of two, a single bitmap can
    // route the most frequent symbol away from a flat tail.
    if (count - 1).is_power_of_two() && count >= 5 {
        for (order, sequence) in [("ranked", &symbols), ("local", &natural)] {
            if order == "local" && natural == symbols {
                continue;
            }
            let mut tree = vec![1, 0, sequence[0]];
            group_leaf(
                &sequence[1..],
                (count - 1).trailing_zeros() as u8,
                &mut tree,
            );
            for block in [16384, 32768] {
                add(format!("pha-head-{order}-{block}"), tree.clone(), block);
            }
        }
    }

    // Pad only the final group with previously unused symbols.
    symbols.extend((0..=255).filter(|&v| hist[v as usize] == 0));
    // A frequent literal followed by a short chain of terminal pairs
    // avoids unpacking a sparse tail as a full-width group.
    if (6..=7).contains(&count) {
        let mut tree = vec![1, 0, symbols[0]];
        for i in [1, 3, 5] {
            if i != 5 {
                tree.push(1);
            }
            group_leaf(&symbols[i..i + 2], 1, &mut tree);
        }
        add("pha-pairs-16384".into(), tree, 16384);
    }
    // Split four groups as ((A,B),(C,D)) and three as (A,(B,C)).
    // Only two routing levels precede the terminal groups.
    for widths in [&[1u8, 2, 4][..], &[1, 1, 4], &[2, 3]] {
        let start: usize = widths.iter().map(|w| 1usize << w).sum();
        if count <= start || start + (count - start).next_power_of_two() > 256 {
            continue;
        }
        let tail = (count - start).next_power_of_two().trailing_zeros() as u8;
        if tail < widths[widths.len() - 1] {
            continue;
        }
        let mut name = String::from("pha-partition-");
        let mut tree = vec![1];
        let mut offset = 0;
        for (i, width) in widths.iter().copied().chain([tail]).enumerate() {
            if (widths.len() == 3 && i % 2 == 0) || (widths.len() == 2 && i == 1) {
                tree.push(1);
            }
            name.push(char::from(b'0' + width));
            let end = offset + (1 << width);
            group_leaf(&symbols[offset..end], width, &mut tree);
            offset = end;
        }
        add(name, tree, 32768);
    }
    // Runs can leave a much smaller local alphabet than the global
    // one. Fit each block separately to keep flat unpacking available.
    if count >= 32 {
        for block in [2048, 4096] {
            result.push(Candidate {
                name: format!("pha-local-d0-{block}"),
                opts: ByteOptions::pha()
                    .with_block_size(block)
                    .with_joint_effort(JointEffort::Shallow(ShallowDepth::D0))
                    .with_segment_blocks(1),
                tree: None,
            });
        }
    }
    result
}

// A split emits a fixed-width group on the left and continues on the right.
// Rank by raw code bits only to bound the search. Final eligibility and
// ordering always use the measured, complete serialized file.
fn groups(hist: &[u64; 256]) -> Vec<(String, Vec<u8>)> {
    let mut symbols: Vec<u8> = (0..=255).collect();
    symbols.sort_by_key(|&v| Reverse(hist[v as usize]));
    let count = hist.iter().filter(|&&n| n > 0).count();
    let mut result = Vec::new();
    for levels in [2, 3] {
        let mut choices = Vec::new();
        for a in 0..=7u8 {
            for b in a..=7 {
                let tails = if levels == 2 { 0..=0 } else { b..=7 };
                for c in tails {
                    let widths = &[a, b, c][..levels];
                    let slots: usize = widths.iter().map(|d| 1usize << d).sum();
                    if slots < count || slots > 256 || slots - (1 << widths[levels - 1]) >= count {
                        continue;
                    }
                    let mut start = 0;
                    let mut bits = 0;
                    for (i, &d) in widths.iter().enumerate() {
                        let end = start + (1 << d);
                        let mass: u64 = symbols[start..end].iter().map(|&s| hist[s as usize]).sum();
                        bits += mass * (u64::from(d) + (i + 1).min(levels - 1) as u64);
                        start = end;
                    }
                    choices.push((bits, widths.to_vec()));
                }
            }
        }
        choices.sort();
        for (_, widths) in choices.into_iter().take(2) {
            let mut tree = Vec::new();
            let mut start = 0;
            let mut name = String::from("g");
            for (i, &d) in widths.iter().enumerate() {
                name.push(char::from(b'0' + d));
                if i + 1 < levels {
                    tree.push(1);
                }
                let end = start + (1 << d);
                group_leaf(&symbols[start..end], d, &mut tree);
                start = end;
            }
            result.push((name, tree));
        }
    }
    result
}

// Enumerate oriented binary trees without padding. The 4-symbol flat
// root has the same length under every permutation, so one order suffices.
fn small_trees(symbols: &[u8]) -> Vec<Vec<u8>> {
    if symbols.len() == 1 {
        return vec![vec![0, symbols[0]]];
    }
    let mut trees = Vec::new();
    if symbols.len() == 4 {
        trees.push([&[2][..], symbols].concat());
    }
    for mask in 1..(1 << symbols.len()) - 1 {
        let mut left = Vec::new();
        let mut right = Vec::new();
        for (i, &symbol) in symbols.iter().enumerate() {
            if mask & (1 << i) == 0 {
                left.push(symbol);
            } else {
                right.push(symbol);
            }
        }
        let suffixes = small_trees(&right);
        for a in small_trees(&left) {
            for b in &suffixes {
                trees.push([&[1][..], &a, b].concat());
            }
        }
    }
    trees
}

// Only nominate one exhaustive-search winner so the replay pool stays small.
fn smallest_fixed(
    data: &[u8],
    block: usize,
    hist: &[u64; 256],
) -> crate::Result<Option<Candidate>> {
    let symbols: Vec<_> = (0..=255u8).filter(|&v| hist[v as usize] != 0).collect();
    if !(2..=4).contains(&symbols.len()) {
        return Ok(None);
    }
    let mut best = None;
    let mut size = usize::MAX;
    for (index, tree) in small_trees(&symbols).into_iter().enumerate() {
        for (mode, opts) in MODES {
            let candidate = Candidate {
                name: format!("{mode}-enum-{index}"),
                opts: opts.with_block_size(block),
                tree: Some(tree.clone()),
            };
            let bytes = candidate.encode(data)?.serialized_len();
            if bytes < size {
                best = Some(candidate);
                size = bytes;
            }
        }
    }
    Ok(best)
}

/// Build a PH, PHA or mixed candidate pool (`"ph"`, `"pha"` or `"mixed"`).
/// A sweep varies the number of blocks per tree. Mixed pools also try
/// fixed trees and the order-preserving PHA encoder.
pub fn build(
    data: &[u8],
    family: &str,
    block: usize,
    sweep: bool,
) -> crate::Result<Vec<Candidate>> {
    let mut out = Vec::new();
    let mixed = family == "mixed";
    let hist = mixed.then(|| histogram(data));
    let trees = hist.as_ref().map(groups).unwrap_or_default();
    let default_segments = [ByteOptions::ph().segment_blocks];
    let segments = if sweep { SEGMENTS } else { &default_segments };
    for (mode, base) in MODES {
        if !mixed && family != mode {
            continue;
        }
        let base = base.with_block_size(block);
        let prefix = if mixed {
            format!("{mode}-")
        } else {
            String::new()
        };
        let mut add = |name: String, opts, tree| {
            out.push(Candidate {
                name: format!("{prefix}{name}"),
                opts,
                tree,
            });
        };
        let efforts = [
            ("plain", JointEffort::Plain),
            ("fast", JointEffort::Fast),
            ("exact", JointEffort::Exact),
            ("d0", JointEffort::Shallow(ShallowDepth::D0)),
            ("d1", JointEffort::Shallow(ShallowDepth::D1)),
            ("d2", JointEffort::Shallow(ShallowDepth::D2)),
            ("d3", JointEffort::Shallow(ShallowDepth::D3)),
        ];
        for &s in segments {
            for (name, effort) in efforts {
                let opts = preset(base, effort).with_segment_blocks(s);
                let name = if sweep {
                    format!("{name}-s{s}")
                } else if name == "plain" {
                    "base".into()
                } else {
                    name.into()
                };
                add(name, opts, None);
            }
            if mixed && sweep && matches!(s, 0 | 16) {
                add(
                    format!("binary-s{s}"),
                    base.with_segment_blocks(s).with_allow_flat(false),
                    None,
                );
            }
        }
        if !sweep {
            add(
                "exact-single".into(),
                preset(base, JointEffort::Exact).with_segment_blocks(0),
                None,
            );
        }
        for (name, tree) in &trees {
            add(name.clone(), base, Some(tree.clone()));
        }
    }
    if mixed {
        let base = ByteOptions::op_pha().with_block_size(block);
        for &s in segments {
            out.push(Candidate {
                name: format!("oppha-plain-s{s}"),
                opts: base.with_segment_blocks(s),
                tree: None,
            });
        }
    }
    if sweep && let Some(hist) = &hist {
        out.extend(smallest_fixed(data, block, hist)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_pool_contains_budgeted_presets() -> crate::Result<()> {
        for (mode, base) in MODES {
            let pool = build(&[], mode, 4096, false)?;
            assert_eq!(pool.len(), 8);
            for opts in crate::budget::candidates(base.with_block_size(4096)) {
                assert!(pool.iter().any(|c| c.opts == opts && c.tree.is_none()));
            }
        }
        Ok(())
    }

    #[test]
    fn fixed_tree_search_counts_shapes_and_both_polarities() {
        assert_eq!(small_trees(&[0, 1]).len(), 2);
        assert_eq!(small_trees(&[0, 1, 2]).len(), 12);
        assert_eq!(small_trees(&[0, 1, 2, 3]).len(), 121);
    }

    #[test]
    fn extra_layouts_round_trip_and_have_distinct_names() -> crate::Result<()> {
        for count in [0u16, 1, 2, 3, 5, 7, 17, 23, 57, 91, 128, 129, 255, 256] {
            let data: Vec<_> = (0..count)
                .flat_map(|v| core::iter::repeat_n((v as u8).wrapping_mul(197), 1 + v as usize % 5))
                .collect();
            let candidates = compression_layouts(&data);
            assert_eq!(candidates.is_empty(), count < 2);
            let mut names = alloc::collections::BTreeSet::new();
            for candidate in candidates {
                assert!(names.insert(candidate.name.clone()));
                assert_eq!(candidate.encode(&data)?.decode()?, data);
            }
        }
        Ok(())
    }

    #[test]
    fn grouped_trees_cover_the_observed_alphabet() -> crate::Result<()> {
        for n in 1..=256 {
            let data: Vec<u8> = (0..n).map(|v| (v as u8).wrapping_mul(197)).collect();
            for (_, bytes) in groups(&histogram(&data)) {
                let tree = PivcoTree::from_bytes(&bytes)?;
                let encoded = EncodedBytes::encode_with_tree(&data, tree, ByteOptions::pha())?;
                assert_eq!(encoded.decode()?, data);
            }
        }
        Ok(())
    }
}
