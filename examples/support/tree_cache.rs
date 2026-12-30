// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Example policy for streams of fixed-size chunks. All decisions about
//! trying, replacing and retaining trees live with the caller.

use pivco::{CompressionTree, Compressor, Error, Result, Strategy};

const MAX_TREES: usize = 8;
const MAX_ATTEMPTS: usize = 2;
const WINDOWS: usize = 32;
const SAMPLE_BYTES: usize = 512;
const TRAINING_BYTES: usize = 64 * 1024;

/// Use the same positions for the cheap comparison and the larger training sample.
fn windows(input: &[u8], budget: usize) -> impl Iterator<Item = &[u8]> {
    input
        .chunks(input.len().div_ceil(WINDOWS).max(1))
        .map(move |stripe| &stripe[..stripe.len().min(budget / WINDOWS)])
}

/// A bounded sample catches distribution changes even when a tree covers
/// every byte and would encode the new distribution at the same size.
struct Sample {
    counts: [u16; 256],
    len: u16,
}

impl Sample {
    fn new(input: &[u8]) -> Self {
        let mut sample = Self {
            counts: [0; 256],
            len: 0,
        };
        for window in windows(input, SAMPLE_BYTES) {
            for &byte in window {
                sample.counts[usize::from(byte)] += 1;
                sample.len += 1;
            }
        }
        sample
    }

    fn has_broad_alphabet(&self) -> bool {
        self.counts.iter().filter(|&&count| count != 0).count() > 32
    }

    fn similar(&self, other: &Self) -> bool {
        // Each observation moving between buckets contributes two to the
        // distance. Permit up to 40% of the sampled mass to move.
        let distance: u16 = self
            .counts
            .iter()
            .zip(&other.counts)
            .map(|(a, b)| a.abs_diff(*b))
            .sum();
        distance * 5 <= self.len * 4
    }
}

pub struct TreeCache {
    strategy: Strategy,
    recent: Vec<Entry>,
}

struct Entry {
    tree: CompressionTree,
    chunk_len: usize,
    sample: Sample,
    baseline: usize,
}

impl TreeCache {
    pub fn new(strategy: Strategy) -> Self {
        Self {
            strategy,
            recent: Vec::new(),
        }
    }

    /// Append one container. Return true if a cached tree supplied the output.
    pub fn compress_into(
        &mut self,
        compressor: &mut Compressor,
        input: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<bool> {
        if input.len() < 256 {
            compressor.compress_into(input, self.strategy, out)?;
            return Ok(false);
        }
        let start = out.len();
        let sample = Sample::new(input);
        let mut missing = false;
        let mut attempts = 0;
        for (i, entry) in self.recent.iter().enumerate() {
            if attempts == MAX_ATTEMPTS {
                break;
            }
            if entry.chunk_len != input.len() || !sample.similar(&entry.sample) {
                continue;
            }
            // Try the first plausible tree without a separate coverage scan.
            // After a miss, screen older trees before paying for another encode.
            if attempts != 0 && !entry.tree.covers(input) {
                continue;
            }
            attempts += 1;
            match compressor.compress_with_tree_into(input, &entry.tree, out) {
                Err(Error::MissingSymbol { .. }) => {
                    missing = true;
                    continue;
                }
                Err(err) => return Err(err),
                Ok(()) => {}
            }
            let size = out.len() - start;
            // Anchor the half-bit allowance to the fit, so gradual drift
            // cannot keep raising the threshold.
            if size > entry.baseline.saturating_add(input.len() / 16) {
                out.truncate(start);
                continue;
            }
            self.recent[..=i].rotate_right(1);
            return Ok(true);
        }

        let tree = self.refit(compressor, input, out, &sample, missing)?;
        let size = out.len() - start;
        if size < input.len() {
            self.recent.truncate(MAX_TREES - 1);
            self.recent.insert(
                0,
                Entry {
                    tree,
                    chunk_len: input.len(),
                    sample,
                    baseline: size,
                },
            );
        }
        Ok(false)
    }

    fn refit(
        &self,
        compressor: &mut Compressor,
        input: &[u8],
        out: &mut Vec<u8>,
        sample: &Sample,
        missing: bool,
    ) -> Result<CompressionTree> {
        // Rare bytes can alternate between otherwise similar text chunks.
        // After a coverage miss on a broad alphabet, include every possible
        // byte once in the training data. Only the real input is encoded.
        if missing && input.len() >= TRAINING_BYTES && sample.has_broad_alphabet() {
            let mut training = Vec::with_capacity(TRAINING_BYTES + 256);
            for window in windows(input, TRAINING_BYTES) {
                training.extend_from_slice(window);
            }
            training.extend(0..=255);
            let tree = compressor.fit_tree(&training, self.strategy)?;
            let start = out.len();
            compressor.compress_with_tree_into(input, &tree, out)?;
            if out.len() - start < input.len() {
                return Ok(tree);
            }
            out.truncate(start);
        }
        let (wire, tree) = compressor.compress_and_fit(input, self.strategy)?;
        out.extend_from_slice(&wire);
        Ok(tree)
    }
}
