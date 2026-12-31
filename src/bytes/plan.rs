// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Encoder options and histogram-based tree planning. Produces a block-to-tree assignment.
use super::{BYTE_BLOCK_SIZE, TreePlanRef};
use crate::error::Error;
use crate::error::Result;
use crate::format::FormatVersion;
use crate::joint::JointEffort;
use crate::simd::Level;
use crate::simd::all_bytes_covered;
use crate::simd::patch_unseen_counts;
use crate::tree::MAX_SYMBOLS;
use crate::tree::MAX_TREE_DEPTH;
use crate::tree::PivcoTree;
use crate::tree::PivcoTreeMode;
use crate::tree::accumulate_histogram_at;
use crate::tree::apply_joint_code_lens;
use crate::tree::huffman_code_lens;
use crate::tree::sample_histogram_stratified;
use crate::tree::sample_histogram_unpatched;
use alloc::vec;
use alloc::vec::Vec;
use num_traits::float::FloatCore;

/// Four blocks per tree segment give 128 KiB segments by default.
pub(crate) const DEFAULT_SEGMENT_BLOCKS: usize = (128 * 1024) / BYTE_BLOCK_SIZE;

/// Configuration for the 256-symbol PIVCO-Huffman byte codec (`PH` / `PHA` / `OP-PH` / `OP-PHA`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ByteOptions {
    /// Tree construction strategy (`Huffman` or `OrderPreserving`).
    pub(crate) tree_mode: PivcoTreeMode,
    /// Enable adaptive skewed per-node bitmap compression (`PHA`: sparse indices + 32-lane static
    /// byte-rANS). Disable (`PH`) for maximum decode throughput.
    pub(crate) pha_enabled: bool,
    /// Enable equal-depth flat-subtree (`D in 2..=8`) packing.
    pub(crate) allow_flat: bool,
    /// Blocks per segment that may get a tree of its own (`0` builds one tree for the whole
    /// input). A segment switches tree only when its own tree saves more than it costs to
    /// store, as `pivco-huffman`'s per-128 KB tables do.
    pub(crate) segment_blocks: usize,
    /// Maximum wavelet-tree depth (`1..=MAX_CODE_LEN`, or `0` for `MAX_CODE_LEN = 11`).
    /// Automatically floored to `ceil(log2(num_active_symbols))` when the active alphabet
    /// requires more than `2^max_depth` leaves.
    pub(crate) max_depth: u8,
    /// Effort tier for joint Huffman code-length / flat-shape optimization (encoder-side only).
    pub(crate) joint_effort: JointEffort,
    /// Use `256 × 16 B` stratified segment sampling with SIMD unseen-byte patching instead of
    /// exact full-input histograms (`+29–60%` faster encode for `~0.38%` average size overhead).
    pub(crate) sampled_histograms: bool,
    /// Newest wire format version the output may need. Encoding fails rather than write a
    /// value newer than this, which only a caller-supplied tree can require.
    pub(crate) version: FormatVersion,
}

impl Default for ByteOptions {
    fn default() -> Self {
        Self::pha()
    }
}

impl ByteOptions {
    /// Tree ordering requested by this configuration.
    #[must_use]
    pub const fn tree_mode(self) -> PivcoTreeMode {
        self.tree_mode
    }

    /// Whether adaptive bitmap compression is enabled.
    #[must_use]
    pub const fn pha_enabled(self) -> bool {
        self.pha_enabled
    }

    /// Configured effort before resolving the tree mode.
    #[must_use]
    pub const fn joint_effort(self) -> JointEffort {
        self.joint_effort
    }

    pub(super) fn fit_byte_tree(
        self,
        lvl: crate::simd::Level,
        counts: &[u64; MAX_SYMBOLS],
        max_depth: u8,
    ) -> Result<PivcoTree> {
        // Keep the tree in its result slot. Moving it out and back copies
        // the inline node and rank tables on the fitting path.
        let mut fitted = PivcoTree::from_histogram_bounded(
            lvl,
            counts,
            self.tree_mode,
            self.allow_flat,
            max_depth,
            self.joint_effort,
            self.pha_enabled,
            MAX_SYMBOLS,
        );
        if let Ok(tree) = &mut fitted {
            tree.choose_layouts(counts);
        }
        fitted
    }

    /// Raw wavelet-tree bitmaps + flat subtrees (`PH` mode: peak decode bandwidth, zero rANS).
    #[must_use]
    pub const fn ph() -> Self {
        Self {
            tree_mode: PivcoTreeMode::Huffman,
            pha_enabled: false,
            allow_flat: true,
            segment_blocks: DEFAULT_SEGMENT_BLOCKS,
            max_depth: MAX_TREE_DEPTH,
            joint_effort: JointEffort::Plain,
            sampled_histograms: false,
            version: FormatVersion::LATEST,
        }
    }

    /// Adaptive skewed-bitmap wavelet tree (`PHA` mode: breaks Huffman's `1.0` bit/symbol floor
    /// on skewed distributions while preserving fast SIMD decode).
    #[must_use]
    pub const fn pha() -> Self {
        Self::ph().with_pha(true)
    }

    /// Throughput-oriented Huffman trees with stratified sampling and raw bitmaps.
    /// Use `with_pha(true)` for adaptive bitmap coding. Uses the existing wire format;
    /// the tree-planning size budget does not guarantee a final container-size bound.
    #[must_use]
    pub const fn fast() -> Self {
        Self::ph()
            .with_joint_effort(JointEffort::Fast)
            .with_sampled_histograms(true)
    }

    /// Order-preserving alphabet tree + raw wavelet-tree bitmaps (`OP-PH` mode: enables direct
    /// `<` / `<=` / `>` / `>=` predicate pushdown on encoded byte blocks).
    #[must_use]
    pub const fn op_ph() -> Self {
        Self::ph().with_tree_mode(PivcoTreeMode::OrderPreserving)
    }

    /// Order-preserving alphabet tree + adaptive skewed-bitmap coding (`OP-PHA` mode: enables
    /// direct `<` / `<=` / `>` / `>=` predicate pushdown on encoded byte blocks).
    #[must_use]
    pub const fn op_pha() -> Self {
        Self::op_ph().with_pha(true)
    }

    /// Overrides `pha_enabled`.
    #[must_use]
    pub const fn with_pha(mut self, pha_enabled: bool) -> Self {
        self.pha_enabled = pha_enabled;
        self
    }

    /// Overrides `tree_mode`.
    #[must_use]
    pub const fn with_tree_mode(mut self, tree_mode: PivcoTreeMode) -> Self {
        self.tree_mode = tree_mode;
        self
    }

    /// Overrides `allow_flat`.
    #[must_use]
    pub const fn with_allow_flat(mut self, allow_flat: bool) -> Self {
        self.allow_flat = allow_flat;
        self
    }

    /// Overrides `segment_blocks` (`0` for one tree over the whole input).
    #[must_use]
    pub const fn with_segment_blocks(mut self, segment_blocks: usize) -> Self {
        self.segment_blocks = segment_blocks;
        self
    }

    /// Overrides `max_depth` (`1..=MAX_CODE_LEN`, or `0` for `MAX_CODE_LEN`).
    #[must_use]
    pub const fn with_max_depth(mut self, max_depth: u8) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Overrides `joint_effort` for joint Huffman code-length / flat-shape optimization.
    #[must_use]
    pub const fn with_joint_effort(mut self, effort: JointEffort) -> Self {
        self.joint_effort = effort;
        self
    }

    /// Enables or disables `256 × 16 B` stratified histogram sampling during tree planning.
    #[must_use]
    pub const fn with_sampled_histograms(mut self, sampled_histograms: bool) -> Self {
        self.sampled_histograms = sampled_histograms;
        self
    }

    /// Overrides `version`, the newest wire format version the output may need.
    ///
    /// Choose the version that the stream's readers support. Every stream this crate writes
    /// records its own version, the oldest that can read it, which may be older than this.
    #[must_use]
    pub const fn with_version(mut self, version: FormatVersion) -> Self {
        self.version = version;
        self
    }

    /// Fails if `plan` needs a newer format version than these options allow.
    pub(super) fn ensure_writable(self, plan: TreePlanRef<'_>) -> Result<()> {
        self.version.ensure_supports(plan.version())
    }

    /// Joint length and shape fitting only applies to Huffman trees with flat nodes.
    fn effective_effort(self) -> JointEffort {
        if self.allow_flat && self.tree_mode == PivcoTreeMode::Huffman {
            self.joint_effort
        } else {
            JointEffort::Plain
        }
    }

    pub(super) fn resolved_max_depth(self) -> Result<u8> {
        let md = if self.max_depth == 0 {
            MAX_TREE_DEPTH
        } else {
            self.max_depth
        };
        if !(1..=MAX_TREE_DEPTH).contains(&md) {
            return Err(Error::InvalidArgument(alloc::format!(
                "Pivco byte max_depth {md} must be in 1..={MAX_TREE_DEPTH}"
            )));
        }
        Ok(md)
    }
}

/// The trees a container codes its blocks with, and which tree each block uses.
pub(super) struct TreePlan {
    pub(super) trees: Vec<PivcoTree>,
    /// Little-endian `u16` tree index per block, or empty when there is one tree.
    pub(super) block_trees: Vec<u8>,
    /// Per-segment hint: `true` when the chosen tree cannot beat 8 bits/byte on the segment so
    /// encoding can bypass straight to raw without running a wasted wavelet pass.
    raw_segs: Vec<bool>,
    segment_blocks: usize,
}

impl TreePlan {
    /// Codes every block with `trees[0]`, without raw-block hints.
    pub(super) fn unsegmented(trees: Vec<PivcoTree>) -> Self {
        Self {
            trees,
            block_trees: Vec::new(),
            raw_segs: Vec::new(),
            segment_blocks: 0,
        }
    }

    pub(super) fn block_force_raw(&self, block_idx: usize) -> bool {
        self.segment_blocks > 0
            && self
                .raw_segs
                .get(block_idx / self.segment_blocks)
                .copied()
                .unwrap_or(false)
    }

    pub(super) fn as_ref(&self) -> TreePlanRef<'_> {
        TreePlanRef {
            trees: &self.trees,
            block_trees: &self.block_trees,
        }
    }
}

/// Plans which tree codes each block: one tree from the whole input's histogram, plus a tree of
/// its own for any `segment_blocks`-block segment where that tree saves more than it costs to
/// store. Costs use each tree's code lengths, as `pivco-huffman` does.
pub(super) fn plan_trees(
    lvl: Level,
    input: &[u8],
    mut opts: ByteOptions,
    max_depth: u8,
    seg_hists_scratch: &mut Vec<[u64; MAX_SYMBOLS]>,
) -> Result<TreePlan> {
    if opts.joint_effort == JointEffort::Fast && opts.sampled_histograms && input.len() <= 524_288 {
        let mut sample = [0u64; MAX_SYMBOLS];
        sample_histogram_unpatched(lvl, input, &mut sample);
        let total: u64 = sample.iter().sum();
        // A short skewed input can hide many rare symbols from 4 KiB of samples. Exact
        // counting and plain Huffman avoid both sampling inflation and unamortized DP work.
        if sample.iter().filter(|&&n| n > 0).count() > 64
            && sample.iter().copied().max().unwrap_or(0) > total / 2
        {
            opts.sampled_histograms = false;
            opts.joint_effort = JointEffort::Plain;
        }
    }
    let build = |counts: &[u64; MAX_SYMBOLS]| opts.fit_byte_tree(lvl, counts, max_depth);
    // Joint fitting can supply the lengths directly. Use the same layout policy
    // as the histogram path, including for trees local to one segment.
    let from_lens = |lens: &[u8; MAX_SYMBOLS], counts: &[u64; MAX_SYMBOLS]| -> Result<PivcoTree> {
        let mut fitted = PivcoTree::from_code_lens(lens, opts.allow_flat);
        let Ok(tree) = &mut fitted else {
            return build(counts);
        };
        tree.choose_layouts(counts);
        debug_assert_eq!(tree.to_bytes(), build(counts)?.to_bytes());
        fitted
    };
    let seg_len = opts.segment_blocks.saturating_mul(BYTE_BLOCK_SIZE);
    // A segment codes at most `max_depth` bits per byte, so when even that cannot clear the
    // switching margin, no segment can ever get its own tree.
    let max_seg_bits = u64::from(max_depth).saturating_mul(seg_len as u64);
    if seg_len == 0 || input.len() <= seg_len || max_seg_bits <= SEGMENT_TREE_MIN_GAIN_BITS {
        let mut counts = [0u64; MAX_SYMBOLS];
        if opts.sampled_histograms {
            sample_histogram_stratified(lvl, input, &mut counts);
        } else {
            accumulate_histogram_at(lvl, input, &mut counts);
        }
        return Ok(TreePlan::unsegmented(vec![build(&counts)?]));
    }

    let num_segs = input.len().div_ceil(seg_len);
    let total = {
        if seg_hists_scratch.len() < num_segs {
            seg_hists_scratch.resize(num_segs, [0u64; MAX_SYMBOLS]);
        }
        let mut total = [0u64; MAX_SYMBOLS];
        let mut exact = true;
        for (seg_idx, seg_bytes) in input.chunks(seg_len).enumerate() {
            let counts = &mut seg_hists_scratch[seg_idx];
            if opts.sampled_histograms {
                exact &= sample_histogram_unpatched(lvl, seg_bytes, counts) == seg_bytes.len();
            } else {
                counts.fill(0);
                accumulate_histogram_at(lvl, seg_bytes, counts);
            }
            for (t, &c) in total.iter_mut().zip(counts.iter()) {
                *t += c;
            }
        }
        if !exact {
            patch_unseen_counts(lvl, input, &mut total);
        }
        total
    };
    let total_sum: u64 = total.iter().sum();
    let effective_effort = opts.effective_effort();
    let (first_tree, baseline_lens) = if effective_effort == JointEffort::Plain
        || effective_effort == JointEffort::Fast
        || effective_effort.is_shallow_flat()
    {
        let t0 = build(&total)?;
        let l0 = t0.code_lens();
        (t0, l0)
    } else {
        let base = huffman_code_lens(lvl, &total, max_depth, JointEffort::Plain, opts.pha_enabled);
        let joint = apply_joint_code_lens(
            lvl,
            &total,
            &base,
            max_depth,
            effective_effort,
            opts.pha_enabled,
        );
        (from_lens(&joint, &total)?, base)
    };
    let mut trees = vec![first_tree];
    let first_tree_bits = 8 * trees[0].serialized_len() as u64;
    // Even a single-symbol tree is priced at one bit per byte. With at most
    // two leaves the global tree already hits that floor on every segment,
    // so neither switching trees nor forcing raw blocks can pay.
    if trees[0].rank_to_sym.len() <= 2
        || max_seg_bits <= first_tree_bits + SEGMENT_TREE_MIN_GAIN_BITS
    {
        return Ok(TreePlan::unsegmented(trees));
    }
    let mut lens = vec![trees[0].code_lens()];
    // A segment's own tree is assumed to miss its entropy by as much per byte as the first tree
    // misses the whole input's, and to take as many bytes to store: building one only pays when
    // the tree in force misses by more than that.
    let first_excess = coded_bits(&total, &baseline_lens).saturating_sub(entropy_bits(&total));
    let mut seg_tree = Vec::with_capacity(num_segs);
    let mut raw_segs = Vec::with_capacity(num_segs);
    let mut current = 0usize;
    for (seg_idx, seg_bytes) in input.chunks(seg_len).enumerate() {
        let counts = &seg_hists_scratch[seg_idx];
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
            if seg_exact
                || trees[cand].has_all_256
                || all_bytes_covered(lvl, seg_bytes, &lens[cand])
            {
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
        let mm_bias_bits = miller_madow_bias_bits(counts, seg_sum, 4_096, seg_exact);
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
                patch_unseen_counts(lvl, seg_bytes, &mut patched_counts);
                &patched_counts
            };
            // Price plain Huffman lengths before running joint optimization, and keep an
            // `OrderPreserving` candidate rather than solving its DP twice.
            match opts.tree_mode {
                PivcoTreeMode::Huffman => {
                    let candidate_lens = if effective_effort == JointEffort::Fast
                        || effective_effort.is_shallow_flat()
                    {
                        Some(huffman_code_lens(
                            lvl,
                            own_counts,
                            max_depth,
                            effective_effort,
                            opts.pha_enabled,
                        ))
                    } else {
                        let plain_lens = huffman_code_lens(
                            lvl,
                            own_counts,
                            max_depth,
                            JointEffort::Plain,
                            opts.pha_enabled,
                        );
                        let plain_bits = coded_bits(own_counts, &plain_lens);
                        (plain_bits.saturating_add(switch_margin) < ref_bits).then(|| {
                            if effective_effort == JointEffort::Plain {
                                plain_lens
                            } else {
                                apply_joint_code_lens(
                                    lvl,
                                    own_counts,
                                    &plain_lens,
                                    max_depth,
                                    effective_effort,
                                    opts.pha_enabled,
                                )
                            }
                        })
                    };
                    if let Some(own_lens) = candidate_lens {
                        let own_bits = coded_bits(own_counts, &own_lens);
                        if own_bits.saturating_add(switch_margin) < best_bits {
                            let own = from_lens(&own_lens, own_counts)?;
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
    let num_blocks = input.len().div_ceil(BYTE_BLOCK_SIZE);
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

/// Least saving, beyond its own bytes, for which a segment gets its own tree: about what
/// switching trees costs the decoder.
const SEGMENT_TREE_MIN_GAIN_BITS: u64 = 8 * 128;

/// Finite-sample Miller-Madow entropy bias guard in bits for stratified sampling (`0` when `exact`).
#[inline]
fn miller_madow_bias_bits(
    counts: &[u64; MAX_SYMBOLS],
    seg_sum: u64,
    sampled: usize,
    exact: bool,
) -> u64 {
    if exact {
        return 0;
    }
    let active = counts.iter().filter(|&&c| c != 0).count() as u64;
    (seg_sum.saturating_mul(active.saturating_sub(1)) * 144) / (100 * sampled as u64)
}

/// Bits to code `counts` with code lengths `lens`, or `u64::MAX` if a counted symbol has none.
fn coded_bits(counts: &[u64; MAX_SYMBOLS], lens: &[u8; MAX_SYMBOLS]) -> u64 {
    let mut bits = 0u64;
    for (&c, &l) in counts.iter().zip(lens) {
        if c != 0 {
            if l == 0 {
                return u64::MAX;
            }
            bits += c * u64::from(l);
        }
    }
    bits
}

/// Self-contained `no_std` IEEE-754 `log2(x)` for positive finite `f64`.
#[inline]
pub(crate) fn log2_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let (bits, exp_adj) = {
        let raw = x.to_bits();
        if (raw >> 52) == 0 {
            ((x * ((1u64 << 54) as f64)).to_bits(), -54i32)
        } else {
            (raw, 0i32)
        }
    };
    let mut exp = ((bits >> 52) & 0x7FF) as i32 - 1023 + exp_adj;
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        exp += 1;
    }
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let poly = 1.0
        + t2 * ((1.0 / 3.0)
            + t2 * ((1.0 / 5.0)
                + t2 * ((1.0 / 7.0)
                    + t2 * ((1.0 / 9.0)
                        + t2 * ((1.0 / 11.0)
                            + t2 * ((1.0 / 13.0)
                                + t2 * ((1.0 / 15.0) + t2 * ((1.0 / 17.0) + t2 / 19.0))))))));
    let ln_m = 2.0 * t * poly;
    f64::from(exp) + ln_m * core::f64::consts::LOG2_E
}

/// Order-0 entropy of `counts` in bits, rounded down: no prefix code beats it.
fn entropy_bits(counts: &[u64; MAX_SYMBOLS]) -> u64 {
    let n: u64 = counts.iter().sum();
    if n == 0 {
        return 0;
    }
    let log_n = log2_f64(n as f64);
    let mut bits = 0.0f64;
    for &c in counts {
        if c != 0 {
            bits += c as f64 * (log_n - log2_f64(c as f64));
        }
    }
    FloatCore::floor(bits) as u64
}
