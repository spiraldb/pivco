// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Size-budgeted byte encoding: the fastest-decoding stream within a byte limit.
//!
//! A [`SizeBudget`] bounds the output at `(1 + t)` times the smallest container the encoder finds
//! for that input (`t` = 1%, 5%, 20% or 50%), and among the containers within the bound picks the
//! one the cost model ([`crate::cost::Model`]) expects to decode fastest. The aim, set out in the
//! encoder issues (#274–#279), is the smallest decode time at a given size, judged against the
//! oracle (`tools/oracle`): a mode is measured by its decode-time gap to the oracle's measured
//! best tree at the same byte limit, and by its encode time.
//!
//! This first version budgets per input, not per segment. It encodes the input with a fixed
//! portfolio of existing [`ByteOptions`] variants (PHA and PH bitmaps; plain, exact, fast and
//! shallow trees; segmented and single-tree), measures each container's real size, and estimates
//! each container's decode time from its own per-block trees and exact block histograms. Since
//! the sizes are measured, the bound holds by construction, and the output is byte-identical to
//! [`compress_bytes`](crate::compress_bytes) with [`BudgetChoice::options`]: no new stream shape
//! and no new decode path. Encoding costs about twelve encodes of the input, two of them exact
//! slot DPs.

use alloc::vec::Vec;

use crate::bytes::{ByteEncoder, ByteOptions, BytesView};
use crate::cost::{Model, Target};
use crate::tree::{PivcoTreeMode, histogram};
use crate::{JointEffort, Result, ShallowDepth};

/// Size tolerance over the smallest container the encoder finds for an input.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SizeBudget {
    /// Within 1% of the smallest size.
    XSmall,
    /// Within 5% of the smallest size.
    Small,
    /// Within 20% of the smallest size.
    Regular,
    /// Within 50% of the smallest size.
    Fast,
}

impl SizeBudget {
    /// Every budget, from the tightest to the loosest.
    pub const ALL: [Self; 4] = [Self::XSmall, Self::Small, Self::Regular, Self::Fast];

    /// The tolerance in percent: 1, 5, 20 or 50.
    #[must_use]
    pub const fn percent(self) -> u32 {
        match self {
            Self::XSmall => 1,
            Self::Small => 5,
            Self::Regular => 20,
            Self::Fast => 50,
        }
    }

    /// The largest admitted size, `floor(smallest * (100 + percent) / 100)`, saturating.
    #[must_use]
    pub const fn limit(self, smallest: usize) -> usize {
        let extra = (smallest as u128 * self.percent() as u128 / 100) as usize;
        smallest.saturating_add(extra)
    }
}

/// What [`compress_bytes_budgeted_into`] chose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BudgetChoice {
    /// Options that reproduce the output with [`compress_bytes`](crate::compress_bytes).
    pub options: ByteOptions,
    /// Size of the chosen container.
    pub bytes: usize,
    /// Smallest container size among the candidates.
    pub smallest_bytes: usize,
    /// Modeled decode time of the chosen container, in nanoseconds.
    pub model_decode_ns: f64,
    /// Number of distinct candidate option sets that encoded.
    pub candidates: usize,
}

/// Choose among candidates within this fraction of the fastest modeled decode the smallest one.
/// Near-ties are common, so a small band trades no measurable speed for size.
const TIE_BAND: f64 = 1.02;

/// Pessimistic per-byte cost for a block the model cannot estimate.
const UNKNOWN_NS_PER_BYTE: f64 = 1.0;

/// The candidate option sets for `base`, deduplicated. The first is the default PHA encoder.
///
/// Each keeps `base`'s block size, segmentation, depth limit, version and tree mode, with flat
/// subtrees enabled. Order-preserving trees have no joint effort, so they only vary the bitmaps.
pub(crate) fn candidates(base: ByteOptions) -> Vec<ByteOptions> {
    let anchor = base
        .with_allow_flat(true)
        .with_joint_effort(JointEffort::Plain)
        .with_sampled_histograms(false)
        .with_pha(true);
    let mut out: Vec<ByteOptions> = Vec::new();
    let mut add = |o: ByteOptions| {
        if !out.contains(&o) {
            out.push(o);
        }
    };
    add(anchor);
    if base.tree_mode == PivcoTreeMode::OrderPreserving {
        add(anchor.with_pha(false));
        return out;
    }
    let ph = anchor.with_pha(false);
    let exact = JointEffort::Exact;
    let shallow = JointEffort::Shallow;
    add(anchor.with_joint_effort(exact));
    add(anchor
        .with_joint_effort(JointEffort::Fast)
        .with_sampled_histograms(true));
    add(ph);
    add(ph.with_joint_effort(exact));
    add(ph
        .with_joint_effort(JointEffort::Fast)
        .with_sampled_histograms(true));
    add(anchor.with_joint_effort(shallow(ShallowDepth::D3)));
    add(ph.with_joint_effort(shallow(ShallowDepth::D3)));
    add(ph.with_joint_effort(shallow(ShallowDepth::D2)));
    add(ph.with_joint_effort(shallow(ShallowDepth::D0)));
    add(anchor.with_joint_effort(exact).with_segment_blocks(0));
    add(ph.with_joint_effort(exact).with_segment_blocks(0));
    out
}

/// Modeled decode time of `container`, encoded with PHA bitmaps if `pha`, from the exact
/// histogram of each of its blocks.
fn model_ns(
    model: &Model,
    container: &[u8],
    hists: &[[u64; 256]],
    pha: bool,
    trees: &mut Vec<crate::PivcoTree>,
) -> Result<f64> {
    let view = BytesView::parse(container, trees)?;
    let mut ns = 0.0;
    for (b, hist) in hists.iter().enumerate() {
        let len = view.block_len(b);
        ns += if view.block_is_raw(b) {
            model.raw_decode_ns(len)
        } else {
            match model.estimate(view.block_tree(b), hist, len, pha) {
                Ok(est) => est.decode_ns(),
                Err(_) => len as f64 * UNKNOWN_NS_PER_BYTE,
            }
        };
    }
    Ok(ns)
}

/// Compresses `input` within `budget` for readers on `target`, appending the container to `out`.
///
/// `base` supplies the block size, segmentation, depth limit, version and tree mode. The output
/// equals [`compress_bytes`](crate::compress_bytes) with the returned [`BudgetChoice::options`],
/// and its length is at most `budget.limit(choice.smallest_bytes)`. On error, `out` is truncated
/// back to its original length.
pub fn compress_bytes_budgeted_into(
    input: &[u8],
    base: ByteOptions,
    budget: SizeBudget,
    target: Target,
    out: &mut Vec<u8>,
) -> Result<BudgetChoice> {
    let cands = candidates(base);
    let mut enc = ByteEncoder::new();
    if input.is_empty() {
        let start = out.len();
        enc.compress_into(input, cands[0], out)?;
        return Ok(BudgetChoice {
            options: cands[0],
            bytes: out.len() - start,
            smallest_bytes: out.len() - start,
            model_decode_ns: 0.0,
            candidates: 1,
        });
    }
    let mut encoded: Vec<(ByteOptions, Vec<u8>)> = Vec::with_capacity(cands.len());
    for (i, &opts) in cands.iter().enumerate() {
        let mut buf = Vec::new();
        match enc.compress_into(input, opts, &mut buf) {
            Ok(()) => encoded.push((opts, buf)),
            // The default encoder must succeed; others may hit a limit (a format version).
            Err(e) if i == 0 => return Err(e),
            Err(_) => {}
        }
    }
    let smallest = encoded.iter().map(|(_, b)| b.len()).min().unwrap_or(0);
    let limit = budget.limit(smallest);

    // Model each container within the limit from its own block trees and exact block histograms.
    let mut trees = Vec::new();
    let first = BytesView::parse(&encoded[0].1, &mut trees)?;
    let mut hists = Vec::new();
    let mut start = 0;
    while start < input.len() {
        let len = first.block_len(hists.len());
        hists.push(histogram(&input[start..start + len]));
        start += len;
    }
    let model = Model::new(target);
    let mut scored: Vec<(usize, f64)> = Vec::with_capacity(encoded.len());
    for (i, (opts, buf)) in encoded.iter().enumerate() {
        if buf.len() <= limit {
            let ns = model_ns(&model, buf, &hists, opts.pha_enabled, &mut trees)?;
            scored.push((i, ns));
        }
    }
    let best = scored
        .iter()
        .map(|&(_, ns)| ns)
        .fold(f64::INFINITY, f64::min);
    let &(pick, ns) = scored
        .iter()
        .filter(|&&(_, ns)| ns <= best * TIE_BAND)
        .min_by_key(|&&(i, _)| (encoded[i].1.len(), i))
        .unwrap_or(&scored[0]);
    let (options, buf) = &encoded[pick];
    out.extend_from_slice(buf);
    Ok(BudgetChoice {
        options: *options,
        bytes: buf.len(),
        smallest_bytes: smallest,
        model_decode_ns: ns,
        candidates: encoded.len(),
    })
}

/// Compresses `input` within `budget`, modeling decode on the SIMD target readers on this host
/// dispatch to ([`Target::detect`]) with `std`, or the target this crate was built for
/// ([`Target::for_build`]) without it. With `std` the output therefore depends on the host CPU:
/// callers that need the same bytes on every host pass an explicit [`Target`] to
/// [`compress_bytes_budgeted_into`]. See [`compress_bytes_budgeted_into`].
pub fn compress_bytes_budgeted(
    input: &[u8],
    base: ByteOptions,
    budget: SizeBudget,
) -> Result<Vec<u8>> {
    #[cfg(feature = "std")]
    let target = Target::detect();
    #[cfg(not(feature = "std"))]
    let target = Target::for_build();
    let mut out = Vec::new();
    compress_bytes_budgeted_into(input, base, budget, target, &mut out)?;
    Ok(out)
}
