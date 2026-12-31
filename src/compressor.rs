// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Public entry points. Scratch belongs to the compressor, while tree and
//! output ownership are independent of the compressor and its lifetime.
use crate::{ByteEncoder, ByteParts, EncodedBytes, FormatVersion, Result, Strategy};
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
