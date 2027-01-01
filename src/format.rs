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
//!
//! Every assigned wire value also records the [`FormatVersion`] that introduced it, so a writer
//! can target the version its readers support.

use core::fmt;

use crate::BitmapMarker;
use crate::Error;
use crate::Result;
use crate::TreeOpcode;

/// A runtime limit for Pivco writers, readers and inspection.
///
/// [`Self::LATEST`] defaults to the newest numbered version. Explicitly
/// select [`Self::Unstable`] to allow experimental payloads in addition.
/// Header byte 4 records the minimum required format, independent of the limit.
///
/// A numbered version inherits earlier assignments. Readers for version `N` decode every frozen
/// numbered format through `N`. Drafts can change between builds. Each assigned tree opcode
/// ([`TreeOpcode::since`](crate::TreeOpcode::since)), bitmap marker
/// ([`BitmapMarker::since`](crate::BitmapMarker::since)) and feature bit
/// ([`FormatFeatures::since`]) records the version that introduced it. A stream's version is
/// the newest version among the values it uses.
///
/// - **Writers** target a version with [`crate::Compressor::with_max_version`]
///   (default [`Self::LATEST`]) and fail rather than write a value newer than it.
/// - **Byte containers** store the stream's version in header byte `4`.
/// - **Hosts of independent buffers**, which store no version, compare
///   [`BytesView::version`](crate::BytesView::version) with the version they promise their
///   readers. Versions are ordered, oldest first.
///
/// A number alone does not promise compatibility. Use [`Self::is_frozen`]
/// to check whether its definition is immutable. Unstable experiments have
/// a reserved sentinel ordered above all numbered versions.
///
/// # Examples
///
/// ```
/// use pivco::{Compressor, EncodedBytes, FormatVersion, Strategy};
///
/// let mut compressor = Compressor::new().with_max_version(FormatVersion::V1);
/// let wire = compressor.compress(b"banana bandana", Strategy::Balanced)?;
/// let encoded = EncodedBytes::from_bytes(&wire)?;
///
/// // A host whose readers support only version 1 checks the stream before accepting it.
/// assert!(encoded.as_view().version() <= FormatVersion::V1);
///
/// // The container records the version in byte 4.
/// assert_eq!(wire[4], FormatVersion::V1.to_byte());
/// assert!(FormatVersion::from_byte(0).is_err());
/// # Ok::<(), pivco::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
#[repr(u8)]
pub enum FormatVersion {
    /// Version `1`: every tree opcode, bitmap marker and feature bit in `FORMAT.md`.
    V1 = 1,
    /// Opt in to all numbered versions and temporary wire experiments.
    /// The sentinel is never a numbered release. Keep the source data.
    Unstable = 0xff,
}

/// Version 1's opcodes: leaves, internal nodes, and flat subtrees of depths 2-8 horizontally
/// and 2-7 vertically.
const V1_OPCODES: [TreeOpcode; 15] = {
    let mut all = [TreeOpcode::Leaf; 15];
    all[1] = TreeOpcode::Internal;
    let mut depth = 2;
    while depth <= 8 {
        all[depth as usize] = TreeOpcode::Flat { depth };
        if depth <= 7 {
            all[7 + depth as usize] = TreeOpcode::VerticalFlat { depth };
        }
        depth += 1;
    }
    all
};

/// Version 1's markers: raw, constant and sparse bitmaps, and rANS with each of the 16 tables,
/// with and without flip.
const V1_MARKERS: [BitmapMarker; 37] = {
    let mut all = [BitmapMarker::Raw; 37];
    all[1] = BitmapMarker::AllZero;
    all[2] = BitmapMarker::AllOne;
    all[3] = BitmapMarker::SparseOnes;
    all[4] = BitmapMarker::SparseZeros;
    let mut table = 0;
    while table < BitmapMarker::RANS_TABLES {
        all[5 + table as usize] = BitmapMarker::Rans { flip: false, table };
        all[21 + table as usize] = BitmapMarker::Rans { flip: true, table };
        table += 1;
    }
    all
};

impl FormatVersion {
    /// The oldest version, which every reader decodes.
    pub const OLDEST: Self = Self::V1;

    /// The newest numbered format this crate implements, including drafts.
    pub const LATEST: Self = Self::V1;

    /// The newest immutable wire format, or `None` until the first freeze.
    /// All earlier numbered formats are frozen too. Crate releases do not
    /// advance this boundary.
    pub const LATEST_FROZEN: Option<Self> = None;

    /// Whether this numbered format carries a permanent compatibility promise.
    #[must_use]
    pub const fn is_frozen(self) -> bool {
        self.is_frozen_at(Self::LATEST_FROZEN)
    }

    const fn is_frozen_at(self, boundary: Option<Self>) -> bool {
        match boundary {
            Some(last) => self.to_byte() <= last.to_byte(),
            None => false,
        }
    }

    /// Numbered versions, oldest first. Excludes the Unstable sentinel.
    pub const ALL: &'static [Self] = &[Self::V1];

    /// Parses a version number, such as byte `4` of a byte container.
    ///
    /// # Errors
    ///
    /// Rejects unassigned bytes. The Unstable sentinel is recognized even when a reader limits itself to numbered formats.
    #[inline]
    pub fn from_byte(byte: u8) -> Result<Self> {
        match byte {
            1 => Ok(Self::V1),
            0xff => Ok(Self::Unstable),
            _ => Err(Error::UnsupportedVersion { version: byte }),
        }
    }

    /// Returns the version number.
    #[inline]
    #[must_use]
    pub const fn to_byte(self) -> u8 {
        self as u8
    }

    /// The tree opcodes this version adds to the versions before it.
    ///
    /// These lists define the versions, and [`TreeOpcode::since`] reads them. Once a version is
    /// frozen its list never changes: a new opcode, or a new depth of a flat opcode, goes in the
    /// list of a new version. A test fails if a parser accepts a value that no version lists.
    #[must_use]
    pub const fn tree_opcodes(self) -> &'static [TreeOpcode] {
        match self {
            Self::V1 => &V1_OPCODES,
            Self::Unstable => &[],
        }
    }

    /// The bitmap markers this version adds to the versions before it, under the same rules as
    /// [`Self::tree_opcodes`].
    #[must_use]
    pub const fn bitmap_markers(self) -> &'static [BitmapMarker] {
        match self {
            Self::V1 => &V1_MARKERS,
            Self::Unstable => &[],
        }
    }

    /// The oldest version for which `lists` holds. Every value a parser accepts is listed, which a
    /// test checks, so the fallback is never reached.
    pub(crate) fn introducing(lists: impl Fn(Self) -> bool) -> Self {
        Self::ALL
            .iter()
            .copied()
            .find(|&version| lists(version))
            .unwrap_or(Self::LATEST)
    }

    /// Every feature that a stream of this version can use.
    #[must_use]
    pub fn features(self) -> FormatFeatures {
        FormatFeatures(
            FormatFeatures::INTRODUCED
                .iter()
                .filter(|&&(_, since)| since <= self)
                .fold(0, |bits, &(feature, _)| bits | feature.0),
        )
    }

    /// Fails if a stream needing version `needed` is not readable at version `self`.
    #[inline]
    pub(crate) fn ensure_supports(self, needed: Self) -> Result<()> {
        if needed > self {
            return Err(Error::UnsupportedVersion {
                version: needed.to_byte(),
            });
        }
        Ok(())
    }
}

impl Default for FormatVersion {
    fn default() -> Self {
        Self::LATEST
    }
}

impl fmt::Display for FormatVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unstable => f.write_str("Unstable"),
            Self::V1 => write!(f, "{}", self.to_byte()),
        }
    }
}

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

    /// Every feature this version of the crate can decode.
    pub const SUPPORTED: Self = Self::SUPPORTED_BYTES;

    /// Each assigned feature bit and the format version that introduced it.
    const INTRODUCED: [(Self, FormatVersion); 1] = [(Self::SEGMENT_TREES, FormatVersion::V1)];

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
        if unsupported != 0 {
            return Err(Error::UnsupportedFeatures { bits: unsupported });
        }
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
        if unsupported != 0 {
            return Err(Error::UnsupportedFeatures { bits: unsupported });
        }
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

    /// The oldest format version that can use every feature in `self`.
    #[must_use]
    pub fn since(self) -> FormatVersion {
        Self::INTRODUCED
            .iter()
            .filter(|&&(feature, _)| self.contains(feature))
            .map(|&(_, since)| since)
            .max()
            .unwrap_or(FormatVersion::OLDEST)
    }
}

impl fmt::Debug for FormatFeatures {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FormatFeatures({:#x})", self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::FormatVersion::{Unstable, V1};

    #[test]
    fn first_freeze_only_covers_v1() {
        assert!(!V1.is_frozen_at(None));
        assert!(V1.is_frozen_at(Some(V1)));
        assert!(!Unstable.is_frozen_at(Some(V1)));
    }
}
