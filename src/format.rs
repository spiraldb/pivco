// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Wire-format feature flags.
//!
//! Every PIVCO stream carries a [`FormatFeatures`] word next to its tree. A reader checks it once,
//! when the stream is loaded, and rejects any bit it does not implement. Decoding loops never
//! look at it, so reserving these bits costs nothing per value.
//!
//! A feature bit is for a change that an old reader could otherwise misread: a different header
//! stride, a new payload section, a different flat-subtree layout. Changes that an old reader
//! already rejects on its own, such as a new tree opcode or bitmap marker, need no bit. See
//! `FORMAT.md` for the byte layout and the full extension rules.

use core::fmt;

use crate::Result;
use crate::error::pivco_ensure;

/// Set of optional wire-format features a PIVCO stream uses.
///
/// A writer sets a bit only when the stream depends on that feature, so streams that do not use
/// a newer feature stay readable by older readers.
///
/// | Bit | Name | Applies to | Meaning |
/// | --- | --- | --- | --- |
/// | `0` | [`SEGMENT_TREES`](Self::SEGMENT_TREES) | Byte container | Blocks switch between several trees |
/// | `1` | [`COLUMN_METADATA`](Self::COLUMN_METADATA) | Byte container | Node headers precede all block bodies |
/// | `2..=63` | Reserved | — | Readers reject them |
///
/// In the byte container, bytes `16..20` (`u32`) of [`ContainerHeader`](crate::ContainerHeader)
/// hold bits `0..=31`. Readers validate it with [`from_bits_for_bytes`](Self::from_bits_for_bytes).
///
/// # Examples
///
/// ```
/// use pivco::FormatFeatures;
///
/// let features = FormatFeatures::from_bits_for_bytes(0b1)?;
/// assert!(features.contains(FormatFeatures::SEGMENT_TREES));
///
/// // Bit 2 is reserved, so data that sets it came from a newer writer.
/// assert!(FormatFeatures::from_bits(0b100).is_err());
/// # Ok::<(), pivco::Error>(())
/// ```
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct FormatFeatures(u64);

impl FormatFeatures {
    /// No optional features: the baseline format every reader decodes.
    pub const NONE: Self = Self(0);

    /// Byte container only: blocks may switch between several trees. The container lists the
    /// extra trees and a tree index per block after its first tree. See `FORMAT.md`.
    pub const SEGMENT_TREES: Self = Self(1);

    /// Paired offsets locate a column of node headers followed by aligned block bodies.
    pub const COLUMN_METADATA: Self = Self(2);

    pub(crate) const fn with_column_metadata(self, enabled: bool) -> Self {
        if enabled {
            Self(self.0 | Self::COLUMN_METADATA.0)
        } else {
            self
        }
    }

    /// Every feature this version of the crate can decode in a byte container.
    pub const SUPPORTED_BYTES: Self = Self(Self::SEGMENT_TREES.0 | Self::COLUMN_METADATA.0);

    /// Every feature this version of the crate can decode.
    pub const SUPPORTED: Self = Self::SUPPORTED_BYTES;

    /// Returns the raw feature bits, as stored on the wire.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// Parses feature bits read from the wire, rejecting any bit this crate does not support.
    ///
    /// # Errors
    ///
    /// Returns an error if `bits` sets any bit outside [`Self::SUPPORTED`].
    #[inline]
    pub fn from_bits(bits: u64) -> Result<Self> {
        let unsupported = bits & !Self::SUPPORTED.0;
        pivco_ensure!(
            unsupported == 0,
            "Unsupported PIVCO format features {unsupported:#x}; a newer pivco version wrote this data"
        );
        Ok(Self(bits))
    }

    /// Parses feature bits for a byte container, rejecting any bit outside
    /// [`Self::SUPPORTED_BYTES`].
    ///
    /// # Errors
    ///
    /// Returns an error if `bits` sets any bit not supported by the byte container.
    #[inline]
    pub fn from_bits_for_bytes(bits: u64) -> Result<Self> {
        let unsupported = bits & !Self::SUPPORTED_BYTES.0;
        pivco_ensure!(
            unsupported == 0,
            "Unsupported PIVCO byte container format features {unsupported:#x}; a newer pivco version wrote this data"
        );
        Ok(Self(bits))
    }

    /// Returns whether no feature bit is set.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns whether every feature in `other` is also in `self`.
    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl fmt::Debug for FormatFeatures {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FormatFeatures({:#x})", self.0)
    }
}
