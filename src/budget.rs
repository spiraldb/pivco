// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Size-budgeted byte encoding: the fastest-decoding stream of a family within a byte limit.
//!
//! A [`SizeBudget`] bounds the output at `(1 + t)` times the smallest container the encoder finds
//! for that input (`t` = 1%, 5%, 20% or 50%), and among the containers within the bound picks the
//! one the cost model ([`crate::cost::Model`]) expects to decode fastest.
//!
//! The candidates stay in the base options' bitmap family: a PH base yields PH streams and a PHA
//! base yields PHA streams, so the limit is relative to that family's smallest stream. The
//! candidates are seven existing joint-effort variants of the base (plain, exact, fast with
//! sampled histograms, shallow depth 3, 2 and 0, and exact with a single tree for the input).
//! Order-preserving bases have no joint effort to vary, so they yield the base encoding with
//! flat subtrees enabled.
//!
//! The encoder measures each candidate's real size and estimates its decode time from its own
//! per-block trees and exact block histograms. Since the sizes are measured, the bound holds by
//! construction, and the output is byte-identical to [`compress_bytes`](crate::compress_bytes)
//! with [`BudgetChoice::options`]: no new stream shape and no new decode path. Encoding costs
//! about seven encodes of the input, two of them exact slot DPs.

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
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BudgetChoice {
    /// Options that reproduce the output with [`compress_bytes`](crate::compress_bytes). They
    /// have the base options' bitmap family and tree mode.
    pub options: ByteOptions,
    /// Size of the chosen container.
    pub bytes: usize,
    /// Smallest container size among the candidates: the family's floor for this input.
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

/// The candidate option sets for `base`, deduplicated. The first is `base` with flat subtrees,
/// plain joint effort and exact histograms.
///
/// Each keeps `base`'s bitmap family, block size, depth limit, version and tree mode, and all but
/// the last keep its segmentation; the last builds one tree for the whole input. Order-preserving
/// trees have no joint effort, so they have the first candidate only.
pub(crate) fn candidates(base: ByteOptions) -> Vec<ByteOptions> {
    let anchor = base
        .with_allow_flat(true)
        .with_joint_effort(JointEffort::Plain)
        .with_sampled_histograms(false);
    let mut out: Vec<ByteOptions> = Vec::new();
    let mut add = |o: ByteOptions| {
        if !out.contains(&o) {
            out.push(o);
        }
    };
    add(anchor);
    if base.tree_mode == PivcoTreeMode::OrderPreserving {
        return out;
    }
    let exact = anchor.with_joint_effort(JointEffort::Exact);
    add(exact);
    add(anchor
        .with_joint_effort(JointEffort::Fast)
        .with_sampled_histograms(true));
    for depth in [ShallowDepth::D3, ShallowDepth::D2, ShallowDepth::D0] {
        add(anchor.with_joint_effort(JointEffort::Shallow(depth)));
    }
    add(exact.with_segment_blocks(0));
    out
}

/// Modeled decode time of `view`, encoded with PHA bitmaps if `pha`, from the exact
/// histogram of each of its blocks.
fn model_ns(
    model: &Model,
    view: &BytesView<'_>,
    input: &[u8],
    hists: &[[u64; 256]],
    pha: bool,
) -> f64 {
    let mut ns = 0.0;
    for (b, block) in input.chunks(view.block_size()).enumerate() {
        let len = block.len();
        ns += if view.block_is_raw(b) {
            model.raw_decode_ns(len)
        } else {
            let counts;
            let hist = if let Some(hist) = hists.get(b) {
                hist
            } else {
                counts = histogram(block);
                &counts
            };
            match model.estimate(view.block_tree(b), hist, len, pha) {
                Ok(est) => est.decode_ns(),
                Err(_) => len as f64 * UNKNOWN_NS_PER_BYTE,
            }
        };
    }
    ns
}

/// Compresses `input` within `budget` for readers on `target`, appending the container to `out`.
///
/// `base` supplies the bitmap family (PH or PHA), block size, segmentation, depth limit, version
/// and tree mode. Its `allow_flat`, `joint_effort` and `sampled_histograms` are not used: every
/// candidate allows flat subtrees and sets the other two itself, and one candidate builds a single
/// tree whatever `segment_blocks` is.
///
/// The output equals [`compress_bytes`](crate::compress_bytes) with the returned
/// [`BudgetChoice::options`], and its length is at most `budget.limit(choice.smallest_bytes)`.
/// The same arguments give the same bytes on every host. On error, `out` is truncated back to its
/// original length.
pub fn compress_bytes_budgeted_into(
    input: &[u8],
    base: ByteOptions,
    budget: SizeBudget,
    target: Target,
    out: &mut Vec<u8>,
) -> Result<BudgetChoice> {
    let mut enc = ByteEncoder::new();
    budgeted_into_with(input, base, budget, target, out, |opts, buf| {
        enc.compress_into(input, opts, buf)
    })
}

/// [`compress_bytes_budgeted_into`] with `encode` appending the container of `input` for the
/// given options to the buffer.
pub(crate) fn budgeted_into_with(
    input: &[u8],
    base: ByteOptions,
    budget: SizeBudget,
    target: Target,
    out: &mut Vec<u8>,
    mut encode: impl FnMut(ByteOptions, &mut Vec<u8>) -> Result<()>,
) -> Result<BudgetChoice> {
    let cands = candidates(base);
    if input.is_empty() {
        let start = out.len();
        if let Err(e) = encode(cands[0], out) {
            out.truncate(start);
            return Err(e);
        }
        return Ok(BudgetChoice {
            options: cands[0],
            bytes: out.len() - start,
            smallest_bytes: out.len() - start,
            model_decode_ns: 0.0,
            candidates: 1,
        });
    }
    let mut encoded: Vec<(ByteOptions, Vec<u8>, f64)> = Vec::with_capacity(cands.len());
    let mut buf = Vec::new();
    let mut successful = 0;
    let mut smallest = usize::MAX;
    let mut limit = usize::MAX;
    for (i, &opts) in cands.iter().enumerate() {
        buf.clear();
        if let Err(e) = encode(opts, &mut buf) {
            // The first candidate must succeed; the others may hit a limit the first does not.
            if i == 0 {
                return Err(e);
            }
            continue;
        }
        successful += 1;
        if buf.len() < smallest {
            // The limit only tightens as smaller containers arrive.
            smallest = buf.len();
            limit = budget.limit(smallest);
            encoded.retain(|(_, prev, _)| prev.len() <= limit);
        }
        // Identical containers have the same model score within this bitmap
        // family. Keep the earliest options to preserve tie breaking.
        if buf.len() <= limit && !encoded.iter().any(|(_, prev, _)| *prev == buf) {
            encoded.push((opts, core::mem::take(&mut buf), 0.0));
        }
    }

    // Parse each survivor once. Cache exact histograms only when another
    // candidate will reuse them. A single survivor still needs its score.
    let model = Model::new(target);
    let mut trees = Vec::new();
    let mut hists = Vec::new();
    let share = encoded.len() > 1;
    let mut best = f64::INFINITY;
    for (opts, buf, ns) in &mut encoded {
        let view = BytesView::parse(buf, &mut trees)?;
        if share && hists.is_empty() {
            hists = input.chunks(view.block_size()).map(histogram).collect();
        }
        *ns = model_ns(&model, &view, input, &hists, opts.pha_enabled);
        best = best.min(*ns);
    }
    // min_by_key keeps the first stream on equal sizes.
    let (options, buf, ns) = encoded
        .iter()
        .filter(|(_, _, ns)| *ns <= best * TIE_BAND)
        .min_by_key(|(_, buf, _)| buf.len())
        .unwrap_or(&encoded[0]);
    out.extend_from_slice(buf);
    Ok(BudgetChoice {
        options: *options,
        bytes: buf.len(),
        smallest_bytes: smallest,
        model_decode_ns: *ns,
        candidates: successful,
    })
}

/// Compresses `input` within `budget`, modeling decode on the SIMD target the decoder dispatches
/// to on this host ([`Target::detect`]). The output can therefore differ between hosts; callers
/// that need the same bytes everywhere pass an explicit [`Target`] to
/// [`compress_bytes_budgeted_into`].
pub fn compress_bytes_budgeted(
    input: &[u8],
    base: ByteOptions,
    budget: SizeBudget,
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    compress_bytes_budgeted_into(input, base, budget, Target::detect(), &mut out)?;
    Ok(out)
}
