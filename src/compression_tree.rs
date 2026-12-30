// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Frozen encoding decisions. Cache lifetime and retry policy belong to the caller.
use crate::simd::{all_bytes_covered, level};
use crate::{Compressor, FormatVersion, PivcoTree, Result, Strategy};
use alloc::vec::Vec;

/// An immutable fitted alphabet and bitmap policy. Share it between workers,
/// each with its own [`Compressor`]. Every output includes the tree.
#[derive(Clone, Debug)]
pub struct CompressionTree {
    pub(crate) tree: PivcoTree,
    pub(crate) pha: bool,
}

impl CompressionTree {
    /// Fit one tree to a representative sample. Size budgets apply to this
    /// sample only. Subsequent chunks reuse the winner without another search.
    pub fn fit(sample: &[u8], strategy: Strategy) -> Result<Self> {
        Compressor::new().fit_tree(sample, strategy)
    }

    /// Check the alphabet without encoding. To avoid a separate scan, try
    /// compression directly and handle [`crate::Error::MissingSymbol`].
    #[must_use]
    pub fn covers(&self, input: &[u8]) -> bool {
        self.tree.has_all_256 || all_bytes_covered(level(), input, &self.tree.code_lens())
    }

    #[must_use]
    pub fn is_order_preserving(&self) -> bool {
        self.tree.is_order_preserving()
    }

    /// Minimum wire version needed by this tree.
    #[must_use]
    pub fn version(&self) -> FormatVersion {
        self.tree.version()
    }

    /// Compress without refitting or falling back on a missing symbol.
    pub fn compress(&self, input: &[u8]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.compress_into(input, &mut out)?;
        Ok(out)
    }

    /// Append a self-contained stream, leaving the destination unchanged on error.
    /// This convenience method creates fresh scratch. In a loop, reuse a
    /// [`Compressor`] with [`Compressor::compress_with_tree_into`].
    pub fn compress_into(&self, input: &[u8], out: &mut Vec<u8>) -> Result<()> {
        Compressor::new().compress_with_tree_into(input, self, out)
    }
}
