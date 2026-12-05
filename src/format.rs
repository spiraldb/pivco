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
/// | `1..=63` | Reserved | — | Readers reject them |
///
/// Where the bits live depends on the container:
///
/// - **Byte container:** bytes `16..20` (`u32`) of the [`ContainerHeader`](crate::ContainerHeader),
///   which holds bits `0..=31`. Readers validate it with
///   [`from_bits_for_bytes`](Self::from_bits_for_bytes).
/// - **Integer codec:** a `u64` that the host stores next to the tree bytes. The host must check
///   it with [`from_bits_for_int`](Self::from_bits_for_int) before reading any buffer (which
///   rejects byte-only bits such as [`SEGMENT_TREES`](Self::SEGMENT_TREES)).
///
/// # Examples
///
/// ```
/// use pivco::FormatFeatures;
///
/// let features = FormatFeatures::from_bits_for_bytes(0b1)?;
/// assert!(features.contains(FormatFeatures::SEGMENT_TREES));
///
/// // Integer streams do not support byte-only SEGMENT_TREES (bit 0).
/// assert!(FormatFeatures::from_bits_for_int(0b1).is_err());
///
/// // Bit 1 is reserved, so data that sets it came from a newer writer.
/// assert!(FormatFeatures::from_bits(0b10).is_err());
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

    /// Every feature this version of the crate can decode in a byte container.
    pub const SUPPORTED_BYTES: Self = Self::SEGMENT_TREES;

    /// Every feature this version of the crate can decode in the integer codec.
    pub const SUPPORTED_INT: Self = Self::NONE;

    /// Every feature this version of the crate can decode across all containers.
    pub const SUPPORTED: Self = Self(Self::SUPPORTED_BYTES.0 | Self::SUPPORTED_INT.0);

    /// Returns the raw feature bits, as stored on the wire.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// Parses feature bits read from the wire, rejecting any bit this crate does not support.
    ///
    /// Prefer the container-scoped [`Self::from_bits_for_bytes`] or [`Self::from_bits_for_int`]
    /// when validating a specific container type.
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

    /// Parses feature bits for an integer stream, rejecting any bit outside
    /// [`Self::SUPPORTED_INT`] (including byte-container-only bits such as
    /// [`Self::SEGMENT_TREES`]).
    ///
    /// # Errors
    ///
    /// Returns an error if `bits` sets any bit not supported by the integer codec.
    #[inline]
    pub fn from_bits_for_int(bits: u64) -> Result<Self> {
        let unsupported = bits & !Self::SUPPORTED_INT.0;
        pivco_ensure!(
            unsupported == 0,
            "Unsupported PIVCO integer format features {unsupported:#x}; a newer pivco version wrote this data"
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
