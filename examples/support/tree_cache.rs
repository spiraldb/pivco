// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Example caller-owned policy for a stream of related chunks.
//! Try the last successful tree first and retain up to eight alphabets.

use pivco::{CompressionTree, Compressor, Error, Result, Strategy, histogram};
use std::collections::VecDeque;

pub struct TreeCache {
    strategy: Strategy,
    recent: VecDeque<Entry>,
}

struct Entry {
    tree: Box<CompressionTree>,
    chunk_len: usize,
    excess_per_byte: f64,
}

impl TreeCache {
    pub fn new(strategy: Strategy) -> Self {
        Self {
            strategy,
            recent: VecDeque::new(),
        }
    }

    /// Return true when a previously fitted tree supplied the output.
    pub fn compress_into(
        &mut self,
        compressor: &mut Compressor,
        input: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<bool> {
        // Avoid learning a baseline from a short final chunk.
        if input.len() < 256 {
            compressor.compress_into(input, self.strategy, out)?;
            return Ok(false);
        }
        let start = out.len();
        // Compare excess over the entropy of *this* chunk. A tree that
        // worked on noisy data must not keep accepting raw runs of zeros.
        let n = input.len() as f64;
        let entropy_bits = histogram(input)
            .into_iter()
            .filter(|&count| count != 0)
            .map(|count| count as f64 * (n / count as f64).log2())
            .sum::<f64>();
        let excess = |bytes: usize| (8.0 * bytes as f64 - entropy_bits) / n;
        let mut attempts = 0;
        let mut i = 0;
        while i < self.recent.len() && attempts < 2 {
            let entry = &self.recent[i];
            // Compare like-sized chunks so the same tree and directory
            // contribute the same fixed cost. A short tail gets its own fit.
            if entry.chunk_len != input.len() {
                i += 1;
                continue;
            }
            // The first try checks the alphabet while encoding. After a
            // miss, screen the remaining entries before another full encode.
            if attempts > 0 && !entry.tree.covers(input) {
                i += 1;
                continue;
            }
            attempts += 1;
            match compressor.compress_with_tree_into(input, &entry.tree, out) {
                Err(Error::MissingSymbol { .. }) => {
                    i += 1;
                    continue;
                }
                Err(err) => return Err(err),
                Ok(()) => {}
            }
            // The fixed cost of the same tree cancels in the difference.
            if excess(out.len() - start) <= entry.excess_per_byte + 0.30 {
                self.recent.make_contiguous()[..=i].rotate_right(1);
                return Ok(true);
            }
            out.truncate(start);
            self.recent.remove(i);
        }
        let (wire, tree) = compressor.compress_and_fit(input, self.strategy)?;
        if wire.len() < input.len() {
            self.recent.truncate(7);
            self.recent.push_front(Entry {
                tree: Box::new(tree),
                chunk_len: input.len(),
                excess_per_byte: excess(wire.len()),
            });
        }
        out.extend_from_slice(&wire);
        Ok(false)
    }
}
