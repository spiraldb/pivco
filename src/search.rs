// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Candidate selection is independent of storage. The two output types are
//! monomorphized, so owned buffers need no intermediate serialization.

use crate::budget::{BudgetChoice, SizeBudget, candidates};
use crate::cost::{Model, Target};
use crate::{
    BYTE_BLOCK_SIZE, ByteOptions, ByteParts, BytesView, EncodedBytes, PivcoTree, Result, histogram,
};
use alloc::vec::Vec;

/// Choose among candidates within this fraction of the fastest modeled decode the smallest one.
/// Near-ties are common, so a small band trades no measurable speed for size.
const TIE_BAND: f64 = 1.02;

/// Pessimistic per-byte cost for a block the model cannot estimate.
const UNKNOWN_NS_PER_BYTE: f64 = 1.0;

/// Modeled decode time of `view`, encoded with PHA bitmaps if `pha`, from the exact
/// histogram of each of its blocks.
fn model_ns(model: &Model, view: BytesView<'_>, hists: &[[u64; 256]], pha: bool) -> f64 {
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
    ns
}

trait Trial: Sized {
    fn size(&self) -> usize;
    fn view<'a>(&'a self, trees: &'a mut Vec<PivcoTree>) -> Result<BytesView<'a>>;
    // Skip duplicate containers only where equality is cheap.
    fn duplicate(&self, _other: &Self) -> bool {
        false
    }
}

impl Trial for Vec<u8> {
    fn size(&self) -> usize {
        self.len()
    }
    fn view<'a>(&'a self, trees: &'a mut Vec<PivcoTree>) -> Result<BytesView<'a>> {
        BytesView::parse(self, trees)
    }
    fn duplicate(&self, other: &Self) -> bool {
        self == other
    }
}

impl Trial for EncodedBytes {
    fn size(&self) -> usize {
        self.serialized_len()
    }
    fn view<'a>(&'a self, _: &'a mut Vec<PivcoTree>) -> Result<BytesView<'a>> {
        Ok(self.as_view())
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Search {
    Smallest,
    Budgeted(SizeBudget, Target),
}

impl Search {
    pub(crate) fn wire(
        self,
        input: &[u8],
        base: ByteOptions,
        mut encode: impl FnMut(ByteOptions, &mut Vec<u8>) -> Result<()>,
    ) -> Result<(BudgetChoice, Vec<u8>)> {
        self.select(input, base, |opts, recycled: Option<Vec<u8>>| {
            let mut buf = recycled.unwrap_or_default();
            buf.clear();
            encode(opts, &mut buf)?;
            Ok(buf)
        })
    }

    pub(crate) fn structured(
        self,
        input: &[u8],
        base: ByteOptions,
        parts: ByteParts,
    ) -> Result<(BudgetChoice, EncodedBytes)> {
        let mut first = Some(parts);
        self.select(input, base, |opts, spare: Option<EncodedBytes>| {
            let parts = first
                .take()
                .or_else(|| spare.map(EncodedBytes::into_parts))
                .unwrap_or_default();
            EncodedBytes::encode_options_in(input, opts, parts)
        })
    }

    /// The baseline must succeed. Later candidates may exceed codec limits.
    /// Recycle rejected allocations, and never expose a partial trial to a caller.
    fn select<T: Trial>(
        self,
        input: &[u8],
        base: ByteOptions,
        mut encode: impl FnMut(ByteOptions, Option<T>) -> Result<T>,
    ) -> Result<(BudgetChoice, T)> {
        let opts = candidates(base);
        let mut retained = Vec::with_capacity(opts.len());
        let mut spare = None;
        let mut smallest = usize::MAX;
        let mut limit = usize::MAX;
        let mut successful = 0;
        for opt in opts {
            let value = match encode(opt, spare.take()) {
                Ok(v) => v,
                Err(crate::Error::LimitExceeded(_)) if successful > 0 => continue,
                Err(e) => return Err(e),
            };
            successful += 1;
            let size = value.size();
            if size < smallest {
                smallest = size;
                if let Self::Budgeted(budget, _) = self {
                    limit = budget.limit(smallest);
                    retained.retain(|(_, n, _)| *n <= limit);
                } else {
                    // Keep the first minimum and recycle the previous winner.
                    spare = retained.pop().map(|(_, _, v)| v);
                }
            }
            let keep = match self {
                Self::Smallest => retained.is_empty(),
                Self::Budgeted(..) => {
                    size <= limit && !retained.iter().any(|(_, _, prev)| value.duplicate(prev))
                }
            };
            if keep {
                retained.push((opt, size, value));
            } else {
                spare = Some(value);
            }
            if input.is_empty() {
                break;
            }
        }
        let (index, ns) = match self {
            Self::Budgeted(_, target) if !input.is_empty() => score(input, &retained, target)?,
            _ => (0, 0.0),
        };
        let (options, bytes, output) = retained.swap_remove(index);
        Ok((
            BudgetChoice {
                options,
                bytes,
                smallest_bytes: smallest,
                model_decode_ns: ns,
                candidates: successful,
            },
            output,
        ))
    }
}

/// All candidates use the same block boundaries. Price each surviving tree
/// against the exact block histograms and prefer smaller streams near a tie.
fn score<T: Trial>(
    input: &[u8],
    trials: &[(ByteOptions, usize, T)],
    target: Target,
) -> Result<(usize, f64)> {
    let hists: Vec<_> = input.chunks(BYTE_BLOCK_SIZE).map(histogram).collect();
    let model = Model::new(target);
    let mut trees = Vec::new();
    let mut times = Vec::with_capacity(trials.len());
    for (opts, _, trial) in trials {
        let view = trial.view(&mut trees)?;
        times.push(model_ns(&model, view, &hists, opts.pha_enabled));
    }
    let best = times.iter().copied().fold(f64::INFINITY, f64::min);
    let pick = (0..times.len())
        .filter(|&i| times[i] <= best * TIE_BAND)
        .min_by_key(|&i| trials[i].1)
        .unwrap_or(0);
    Ok((pick, times[pick]))
}
