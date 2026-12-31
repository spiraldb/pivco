// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Public entry points. Scratch belongs to the compressor, while tree and
//! output ownership are independent of the compressor and its lifetime.
use crate::{
    ByteEncoder, ByteOptions, ByteParts, CompressionTree, EncodedBytes, FormatVersion, Result,
    Strategy,
};
use alloc::vec::Vec;

/// Compress one independent byte container.
#[inline]
pub fn compress(input: &[u8], strategy: Strategy) -> Result<Vec<u8>> {
    Compressor::new().compress(input, strategy)
}

/// Reusable encoder scratch. The caller owns any fitted trees.
pub struct Compressor {
    encoder: ByteEncoder,
    version: FormatVersion,
}

impl Default for Compressor {
    fn default() -> Self {
        Self::new()
    }
}

impl Compressor {
    #[must_use]
    #[inline]
    pub fn new() -> Self {
        Self {
            encoder: ByteEncoder::empty(),
            version: FormatVersion::LATEST,
        }
    }

    /// Limit output to features supported by the oldest intended reader.
    #[must_use]
    pub fn with_max_version(mut self, version: FormatVersion) -> Self {
        self.version = version;
        self
    }

    /// Encode into a new self-contained container using this compressor's scratch.
    #[inline]
    pub fn compress(&mut self, input: &[u8], strategy: Strategy) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.compress_into(input, strategy, &mut out)?;
        Ok(out)
    }

    /// Append one container. Errors leave the previous contents of `out` intact.
    #[inline]
    pub fn compress_into(
        &mut self,
        input: &[u8],
        strategy: Strategy,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let plan = strategy.plan(self.version);
        if let Some(search) = plan.search {
            let (_, winner) = search.wire(input, plan.options, |opts, buf| {
                self.encoder.compress_into(input, opts, buf)
            })?;
            if out.is_empty() && out.capacity() < winner.len() {
                *out = winner;
            } else {
                out.extend_from_slice(&winner);
            }
            Ok(())
        } else {
            self.encoder.compress_into(input, plan.options, out)
        }
    }

    /// Fit without retaining an output container.
    pub fn fit_tree(&mut self, input: &[u8], strategy: Strategy) -> Result<CompressionTree> {
        self.fit(input, strategy, None)
    }

    /// Produce a single-tree stream and return its fitted tree. A single
    /// tree can give different output from ordinary segmented compression.
    ///
    /// ```
    /// use pivco::{Compressor, Error, Strategy, decompress};
    ///
    /// let mut compressor = Compressor::new();
    /// let (_, tree) = compressor.compress_and_fit(b"banana", Strategy::Balanced)?;
    /// let mut out = Vec::new();
    /// let next = b"bandana";
    /// match compressor.compress_with_tree_into(next, &tree, &mut out) {
    ///     Err(Error::MissingSymbol { .. }) => {
    ///         compressor.compress_into(next, Strategy::Balanced, &mut out)?;
    ///     }
    ///     result => result?,
    /// }
    /// assert_eq!(decompress(&out)?, next);
    /// # Ok::<(), pivco::Error>(())
    /// ```
    pub fn compress_and_fit(
        &mut self,
        input: &[u8],
        strategy: Strategy,
    ) -> Result<(Vec<u8>, CompressionTree)> {
        let mut out = Vec::new();
        let tree = self.fit(input, strategy, Some(&mut out))?;
        Ok((out, tree))
    }

    fn fit(
        &mut self,
        input: &[u8],
        strategy: Strategy,
        out: Option<&mut Vec<u8>>,
    ) -> Result<CompressionTree> {
        let plan = strategy.plan(self.version).single_tree();
        let (tree, options) = if let Some(search) = plan.search {
            // Reuse encoder scratch across candidates and retain the winning
            // container. Only its single tree needs to be read back.
            let (choice, winner) = search.wire(input, plan.options, |opts, buf| {
                self.encoder.compress_into(input, opts, buf)
            })?;
            let mut trees = Vec::new();
            crate::BytesView::parse_with_max_version(&winner, &mut trees, self.version)?;
            debug_assert_eq!(trees.len(), 1);
            let tree = trees.swap_remove(0);
            if let Some(wire) = out {
                *wire = winner;
            }
            (tree, choice.options)
        } else {
            let tree = self.encoder.fit_single(input, plan.options)?;
            if let Some(wire) = out {
                self.encoder
                    .compress_with_tree_into(input, &tree, plan.options, wire)?;
            }
            (tree, plan.options)
        };
        Ok(CompressionTree {
            tree,
            pha: options.pha_enabled,
        })
    }

    /// Append a container using exactly this tree. A missing byte returns
    /// [`crate::Error::MissingSymbol`] and leaves `out` unchanged. No retry is implicit.
    pub fn compress_with_tree_into(
        &mut self,
        input: &[u8],
        tree: &CompressionTree,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let opts = ByteOptions::ph()
            .with_pha(tree.pha)
            .with_version(self.version);
        self.encoder
            .compress_with_tree_into(input, &tree.tree, opts, out)
    }
}

impl EncodedBytes {
    /// Encode into independently owned buffers. Use [`Self::as_view`] for
    /// lookups, predicates, slicing and decoding.
    pub fn encode(input: &[u8], strategy: Strategy) -> Result<Self> {
        Self::encode_in(input, strategy, ByteParts::default())
    }

    /// Reuse the supplied buffers for the first candidate. Search strategies
    /// may select a different allocation when another candidate wins.
    ///
    /// ```
    /// use pivco::{EncodedBytes, Strategy};
    ///
    /// let first = EncodedBytes::encode(b"first", Strategy::Balanced)?;
    /// let next = EncodedBytes::encode_in(b"second", Strategy::Balanced, first.into_parts())?;
    /// assert_eq!(next.as_view().decode()?, b"second");
    /// # Ok::<(), pivco::Error>(())
    /// ```
    pub fn encode_in(input: &[u8], strategy: Strategy, parts: ByteParts) -> Result<Self> {
        let plan = strategy.plan(FormatVersion::LATEST);
        if let Some(search) = plan.search {
            search
                .structured(input, plan.options, parts)
                .map(|(_, winner)| winner)
        } else {
            Self::encode_options_in(input, plan.options, parts)
        }
    }
}
