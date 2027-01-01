// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Experimental payloads selected with [`FormatVersion::Unstable`].
//!
//! Use [`crate::Compressor::with_max_version`] for the normal selector or
//! [`compress_with`] to choose candidates, including [`Codec::Nibble`].
//! All streams use the PVCO container.
//!
//! ```
//! use pivco::{ByteDecoder, FormatVersion::Unstable, unstable::{compress_with, Codec}};
//! let input = [0,1].repeat(4096);
//! let wire = compress_with(&input, &[Codec::Xor])?;
//! let mut reader = ByteDecoder::new().with_max_version(Unstable);
//! assert_eq!(reader.decompress(&wire)?, input);
//! # Ok::<(), pivco::Error>(())
//! ```

mod payload;

#[cfg(test)]
mod tests;

mod nibble;
mod xor;

pub use payload::Codec;
pub(crate) use payload::Selector;

use crate::{ByteEncoder, ByteOptions, FormatVersion, Result};
use alloc::vec::Vec;

/// Only blocks with experimental payloads carry this header prefix.
pub(crate) const BLOCK_TAG: u8 = 0x7e;

/// Reserved bitmap tags, including values not yet assigned to a codec.
pub(crate) const BITMAP_TAGS: core::ops::RangeInclusive<u8> = 0x40..=0x4f;

/// Compete selected experimental payloads against PHA.
/// An empty slice limits the writer to ordinary PHA.
pub fn compress_with(input: &[u8], codecs: &[Codec]) -> Result<Vec<u8>> {
    let opts = ByteOptions::pha().with_version(FormatVersion::Unstable);
    let mut wire = Vec::new();
    ByteEncoder::empty().write_container(crate::simd::level(), input, opts, codecs, &mut wire)?;
    Ok(wire)
}
