// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

// Develop's sampled planner, kept separate from the conservative sampled Pareto modes.
use super::{
    ByteOptions, JointEffort, MAX_SYMBOLS, MIN_SEGMENT_LEN_FOR_ONE_PASS, PivcoTree, PivcoTreeMode,
    Result, SEGMENT_TREE_MIN_GAIN_BITS, TreePlan, Vec, accumulate_histogram, all_bytes_covered,
    apply_joint_code_lens, coded_bits, entropy_bits, huffman_code_lens, vec,
};
use crate::simd::patch_unseen_presence;
use crate::tree::sample_histogram_develop as sample_histogram_stratified;
use crate::tree::sample_histogram_unpatched;

pub(super) fn fit_trees(
    input: &[u8],
    opts: ByteOptions,
    block_size: usize,
    max_depth: u8,
    seg_hists_scratch: &mut Vec<[u64; MAX_SYMBOLS]>,
) -> Result<TreePlan> {
    let build = |counts: &[u64; MAX_SYMBOLS]| {
        PivcoTree::from_histogram_with_options(
            counts,
            opts.tree_mode,
            opts.allow_flat,
            max_depth,
            opts.joint_effort,
            opts.pha_enabled,
            block_size,
        )
    };
    let seg_len = opts.segment_blocks.saturating_mul(block_size);
    if seg_len == 0 || input.len() <= seg_len {
        let mut counts = [0u64; MAX_SYMBOLS];
        if opts.sampled_histograms {
            sample_histogram_stratified(input, &mut counts);
        } else {
            accumulate_histogram(input, &mut counts);
        }
        return Ok(TreePlan {
            trees: vec![build(&counts)?],
            block_trees: Vec::new(),
            raw_segs: Vec::new(),
            segment_blocks: 0,
        });
    }

    // A segment codes at most `max_depth` bits per byte, so when even that cannot clear the
    // switching margin, no segment can ever get its own tree.
    let max_seg_bits = u64::from(max_depth).saturating_mul(seg_len as u64);
    if max_seg_bits <= SEGMENT_TREE_MIN_GAIN_BITS {
        let mut counts = [0u64; MAX_SYMBOLS];
        if opts.sampled_histograms {
            sample_histogram_stratified(input, &mut counts);
        } else {
            accumulate_histogram(input, &mut counts);
        }
        return Ok(TreePlan {
            trees: vec![build(&counts)?],
            block_trees: Vec::new(),
            raw_segs: Vec::new(),
            segment_blocks: 0,
        });
    }

    let num_segs = input.len().div_ceil(seg_len);
    let (use_seg_hists, total) = if seg_len >= MIN_SEGMENT_LEN_FOR_ONE_PASS {
        if seg_hists_scratch.len() < num_segs {
            seg_hists_scratch.resize(num_segs, [0u64; MAX_SYMBOLS]);
        }
        let mut total = [0u64; MAX_SYMBOLS];
        let mut exact = true;
        for (seg_idx, seg_bytes) in input.chunks(seg_len).enumerate() {
            let counts = &mut seg_hists_scratch[seg_idx];
            if opts.sampled_histograms {
                exact &= sample_histogram_unpatched(seg_bytes, counts) == seg_bytes.len();
            } else {
                counts.fill(0);
                accumulate_histogram(seg_bytes, counts);
            }
            for (t, &c) in total.iter_mut().zip(counts.iter()) {
                *t += c;
            }
        }
        if !exact {
            patch_unseen_presence(input, &mut total);
        }
        (true, total)
    } else {
        let mut total = [0u64; MAX_SYMBOLS];
        if opts.sampled_histograms {
            sample_histogram_stratified(input, &mut total);
        } else {
            accumulate_histogram(input, &mut total);
        }
        (false, total)
    };
    let total_sum: u64 = total.iter().sum();
    let effective_effort = if opts.allow_flat && opts.tree_mode == PivcoTreeMode::Huffman {
        opts.joint_effort
    } else {
        JointEffort::Plain
    };
    let (first_tree, baseline_lens) =
        if effective_effort == JointEffort::Plain || effective_effort.is_shallow_flat() {
            let t0 = build(&total)?;
            let l0 = t0.code_lens();
            (t0, l0)
        } else {
            let base = huffman_code_lens(
                &total,
                max_depth,
                JointEffort::Plain,
                opts.pha_enabled,
                block_size,
            );
            let joint = apply_joint_code_lens(
                &total,
                &base,
                max_depth,
                effective_effort,
                opts.pha_enabled,
                block_size,
            );
            let t0 = match PivcoTree::from_code_lens(&joint, opts.allow_flat) {
                Ok(tree) => tree,
                Err(_) => build(&total)?,
            };
            debug_assert_eq!(t0.to_bytes(), build(&total)?.to_bytes());
            (t0, base)
        };
    let mut trees = vec![first_tree];
    let first_tree_bits = 8 * trees[0].serialized_len() as u64;
    if max_seg_bits <= first_tree_bits + SEGMENT_TREE_MIN_GAIN_BITS {
        return Ok(TreePlan {
            trees,
            block_trees: Vec::new(),
            raw_segs: Vec::new(),
            segment_blocks: 0,
        });
    }
    let mut lens = vec![trees[0].code_lens()];
    // A segment's own tree is assumed to miss its entropy by as much per byte as the first tree
    // misses the whole input's, and to take as many bytes to store: building one only pays when
    // the tree in force misses by more than that.
    let first_excess = coded_bits(&total, &baseline_lens).saturating_sub(entropy_bits(&total));
    let mut seg_tree = Vec::with_capacity(num_segs);
    let mut raw_segs = Vec::with_capacity(num_segs);
    let mut current = 0usize;
    let mut scratch_counts = [0u64; MAX_SYMBOLS];
    for (seg_idx, seg_bytes) in input.chunks(seg_len).enumerate() {
        let counts = if use_seg_hists {
            &seg_hists_scratch[seg_idx]
        } else {
            if opts.sampled_histograms {
                sample_histogram_stratified(seg_bytes, &mut scratch_counts);
            } else {
                scratch_counts.fill(0);
                accumulate_histogram(seg_bytes, &mut scratch_counts);
            }
            &scratch_counts
        };
        let seg_exact = !opts.sampled_histograms || seg_bytes.len() <= 8_192;
        // Stay with the tree in force, a recent tree, or the first one, whichever is cheaper.
        // Raw block bypass caps any covering tree's cost at 8 bits/byte.
        let seg_sum = counts.iter().sum::<u64>();
        let raw_bits = 8 * seg_sum;
        let first_bits = coded_bits(counts, &lens[0]).min(raw_bits);
        let mut best = 0usize;
        let mut best_bits = first_bits;
        // Gather up to 5 candidates (`current` + 4 most recent trees) cheaper than (or tied with,
        // for `current`) the global tree, then check coverage in cost order.
        let mut cands = [(0usize, u64::MAX); 5];
        let mut n_cands = 0usize;
        let recent_start = trees.len().saturating_sub(4).max(1);
        for cand in recent_start..trees.len() {
            let cand_bits = coded_bits(counts, &lens[cand]);
            if cand_bits != u64::MAX {
                let cand_capped = cand_bits.min(raw_bits);
                if cand_capped < first_bits || (cand == current && cand_capped == first_bits) {
                    cands[n_cands] = (cand, cand_capped);
                    n_cands += 1;
                }
            }
        }
        if current != 0 && current < recent_start {
            let cur_bits = coded_bits(counts, &lens[current]);
            if cur_bits != u64::MAX {
                let cur_capped = cur_bits.min(raw_bits);
                if cur_capped <= first_bits {
                    cands[n_cands] = (current, cur_capped);
                    n_cands += 1;
                }
            }
        }
        cands[..n_cands].sort_unstable_by_key(|&(cand, bits)| (bits, cand != current));
        for &(cand, cand_bits) in &cands[..n_cands] {
            if seg_exact || trees[cand].has_all_256 || all_bytes_covered(seg_bytes, &lens[cand]) {
                best = cand;
                best_bits = cand_bits;
                break;
            }
        }
        let ref_bits = if best == 0
            && effective_effort != JointEffort::Plain
            && !effective_effort.is_shallow_flat()
        {
            coded_bits(counts, &baseline_lens).min(best_bits)
        } else {
            best_bits
        };
        let own_excess = first_excess.saturating_mul(seg_sum) / total_sum.max(1);
        // Finite-sample bias + variance guard for `4 KiB` stratified sampling: prevents building
        // overfit segment trees from sampling noise while preserving true regime switches.
        let mm_bias_bits = if seg_exact {
            0
        } else {
            let active = counts.iter().filter(|&&c| c != 0).count() as u64;
            (seg_sum.saturating_mul(active.saturating_sub(1)) * 144) / (100 * 4_096)
        };
        let switch_margin = first_tree_bits + SEGMENT_TREE_MIN_GAIN_BITS + mm_bias_bits;
        if u16::try_from(trees.len()).is_ok()
            && ref_bits.saturating_sub(entropy_bits(counts)) > own_excess + switch_margin
        {
            // Ensure the candidate segment tree covers every byte in `seg_bytes`.
            let mut patched_counts;
            let own_counts = if seg_exact {
                counts
            } else {
                patched_counts = *counts;
                patch_unseen_presence(seg_bytes, &mut patched_counts);
                &patched_counts
            };
            // Price plain Huffman lengths before running joint optimization, and keep an
            // `OrderPreserving` candidate rather than solving its DP twice.
            match opts.tree_mode {
                PivcoTreeMode::Huffman => {
                    if effective_effort.is_shallow_flat() {
                        let own_lens = huffman_code_lens(
                            own_counts,
                            max_depth,
                            effective_effort,
                            opts.pha_enabled,
                            block_size,
                        );
                        let own_bits = coded_bits(own_counts, &own_lens);
                        if own_bits.saturating_add(switch_margin) < best_bits {
                            let own = match PivcoTree::from_code_lens(&own_lens, opts.allow_flat) {
                                Ok(tree) => tree,
                                Err(_) => build(own_counts)?,
                            };
                            debug_assert_eq!(own.to_bytes(), build(own_counts)?.to_bytes());
                            let total_own = own_bits.saturating_add(
                                8 * own.serialized_len() as u64
                                    + SEGMENT_TREE_MIN_GAIN_BITS
                                    + mm_bias_bits,
                            );
                            if total_own < best_bits {
                                trees.push(own);
                                lens.push(own_lens);
                                best = trees.len() - 1;
                            }
                        }
                    } else {
                        let plain_lens = huffman_code_lens(
                            own_counts,
                            max_depth,
                            JointEffort::Plain,
                            opts.pha_enabled,
                            block_size,
                        );
                        let plain_bits = coded_bits(own_counts, &plain_lens);
                        if plain_bits.saturating_add(switch_margin) < ref_bits {
                            let own_lens = if effective_effort == JointEffort::Plain {
                                plain_lens
                            } else {
                                apply_joint_code_lens(
                                    own_counts,
                                    &plain_lens,
                                    max_depth,
                                    effective_effort,
                                    opts.pha_enabled,
                                    block_size,
                                )
                            };
                            let own_bits = coded_bits(own_counts, &own_lens);
                            if own_bits.saturating_add(switch_margin) < best_bits {
                                let own =
                                    match PivcoTree::from_code_lens(&own_lens, opts.allow_flat) {
                                        Ok(tree) => tree,
                                        Err(_) => build(own_counts)?,
                                    };
                                debug_assert_eq!(own.to_bytes(), build(own_counts)?.to_bytes());
                                let total_own = own_bits.saturating_add(
                                    8 * own.serialized_len() as u64
                                        + SEGMENT_TREE_MIN_GAIN_BITS
                                        + mm_bias_bits,
                                );
                                if total_own < best_bits {
                                    trees.push(own);
                                    lens.push(own_lens);
                                    best = trees.len() - 1;
                                }
                            }
                        }
                    }
                }
                PivcoTreeMode::OrderPreserving => {
                    let own = build(own_counts)?;
                    let own_lens = own.code_lens();
                    let total_own = coded_bits(own_counts, &own_lens).saturating_add(
                        8 * own.serialized_len() as u64 + SEGMENT_TREE_MIN_GAIN_BITS + mm_bias_bits,
                    );
                    if total_own < best_bits {
                        trees.push(own);
                        lens.push(own_lens);
                        best = trees.len() - 1;
                    }
                }
            }
        }
        current = best;
        seg_tree.push(best as u16);
        raw_segs.push(coded_bits(counts, &lens[best]) >= raw_bits);
    }
    if trees.len() == 1 {
        return Ok(TreePlan {
            trees,
            block_trees: Vec::new(),
            raw_segs,
            segment_blocks: opts.segment_blocks,
        });
    }
    let num_blocks = input.len().div_ceil(block_size);
    let block_trees = (0..num_blocks)
        .flat_map(|b| seg_tree[b / opts.segment_blocks].to_le_bytes())
        .collect();
    Ok(TreePlan {
        trees,
        block_trees,
        raw_segs,
        segment_blocks: opts.segment_blocks,
    })
}
