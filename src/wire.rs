// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! The fixed-meaning bytes of a PIVCO stream: tree opcodes, bitmap markers and the byte container
//! header.
//!
//! These are the values `FORMAT.md` reserves for later extensions, so each parser rejects every
//! value it does not list instead of guessing. The enums are `#[non_exhaustive]` because later
//! versions add variants.
//!
//! After the trees, a paired directory points into the payload. Each active internal node
//! writes a [`BitmapMarker`] into its block's headers. Bodies start at four-byte boundaries.
//!
//! ```text
//! (header, body) offsets | bodies 0..B | headers 0..B
//!                        ^ body origin  ^ header origin
//! ```

use crate::Result;
use crate::bytes::MAX_BYTE_BLOCK_SIZE;
use crate::error::pivco_bail;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::format::FormatFeatures;
use crate::format::FormatVersion;
use crate::inspect::Field;
use crate::inspect::Trace;

/// Flag in the ending body offset indicating block `b` is stored as raw uncompressed bytes
/// (`block_len` bytes followed by `0..3` zero pad bytes to 4-byte alignment).
pub(crate) const RAW_BLOCK_BIT: u32 = 1 << 31;

/// Mask extracting the 4-byte-aligned payload byte offset (`< 2 GiB`) from a directory entry.
pub(crate) const BLOCK_OFFSET_MASK: u32 = !RAW_BLOCK_BIT;

/// Opcode byte that starts each node of a serialized tree.
///
/// A tree serializes in pre-order:
///
/// | Opcode | Node | Followed by |
/// | --- | --- | --- |
/// | `0x00` | Leaf | Its symbol (1 byte) |
/// | `0x01` | Internal node | Left child, then right child |
/// | `0x02..=0x08` | Flat subtree of depth `d = opcode` | `2^d` symbols, one byte each, in code order |
/// | `0x12..=0x17` | Vertical flat subtree of depth `d = opcode - 0x10` | Same symbols as a flat subtree |
/// | Others | Reserved | — |
///
/// A valid tree is at most `11` levels deep, counting the root as depth `0` and a flat subtree of
/// depth `d` as `d` levels. Each symbol appears at most once, and the root consumes every byte of
/// the tree. A stream with at most one distinct symbol uses a single leaf.
///
/// # Examples
///
/// The tree that routes `a` left and `b` and `c` right, with `b` left of `c`, serializes as
/// `01 00 61 01 00 62 00 63`:
///
/// ```
/// use pivco::TreeOpcode;
///
/// let tree = [0x01, 0x00, b'a', 0x01, 0x00, b'b', 0x00, b'c'];
/// assert_eq!(TreeOpcode::from_byte(tree[0])?, TreeOpcode::Internal);
/// assert_eq!(TreeOpcode::from_byte(tree[1])?, TreeOpcode::Leaf);
///
/// // A flat subtree of depth 2 holds 4 symbols, each reached by a 2-bit code.
/// assert_eq!(TreeOpcode::from_byte(0x02)?, TreeOpcode::Flat { depth: 2 });
/// assert!(TreeOpcode::from_byte(0x09).is_err());
/// # Ok::<(), pivco::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TreeOpcode {
    /// `0x00`: a leaf, followed by its symbol byte.
    Leaf,
    /// `0x01`: an internal node, followed by its left subtree and then its right subtree.
    Internal,
    /// `0x02..=0x08`: an equal-depth flat subtree, followed by its `2^depth` symbols in code
    /// order. The opcode is the depth.
    Flat {
        /// Depth in `MIN_FLAT_DEPTH..=MAX_FLAT_DEPTH`.
        depth: u8,
    },
    /// `0x12..=0x17` stores the same symbol table as [`Self::Flat`]. Full tiles of
    /// codes in the block payload use 64 vertical lanes.
    VerticalFlat {
        /// Depth in `2..=7`.
        depth: u8,
    },
}

impl TreeOpcode {
    /// Smallest flat-subtree depth.
    pub const MIN_FLAT_DEPTH: u8 = 2;
    /// Largest flat-subtree depth.
    pub const MAX_FLAT_DEPTH: u8 = 8;

    /// Parses an opcode byte.
    ///
    /// # Errors
    ///
    /// Returns an error for any reserved opcode.
    #[inline]
    pub fn from_byte(byte: u8) -> Result<Self> {
        match byte {
            0x00 => Ok(Self::Leaf),
            0x01 => Ok(Self::Internal),
            Self::MIN_FLAT_DEPTH..=Self::MAX_FLAT_DEPTH => Ok(Self::Flat { depth: byte }),
            0x12..=0x17 => Ok(Self::VerticalFlat { depth: byte - 0x10 }),
            _ => pivco_bail!("Invalid PivcoTree opcode {byte:#x}"),
        }
    }

    /// Returns the opcode byte. Invalid flat depths produce the reserved byte `0xff`.
    #[inline]
    #[must_use]
    pub const fn to_byte(self) -> u8 {
        match self {
            Self::Leaf => 0x00,
            Self::Internal => 0x01,
            Self::Flat {
                depth: depth @ 2..=8,
            } => depth,
            Self::VerticalFlat {
                depth: depth @ 2..=7,
            } => 0x10 + depth,
            Self::Flat { .. } | Self::VerticalFlat { .. } => 0xff,
        }
    }

    /// The format version whose [`FormatVersion::tree_opcodes`] lists this opcode. A tree needs
    /// the newest version among its opcodes.
    #[must_use]
    pub fn since(self) -> FormatVersion {
        FormatVersion::introducing(|v| v.tree_opcodes().contains(&self))
    }
}

/// Marker byte that starts each internal node's entry in `node_headers`.
///
/// A bitmap has one bit per value (`n > 0`) that reaches its internal node: `0` sends the value to
/// the left child and `1` to the right child. The writer picks the cheapest encoding for each
/// bitmap, and readers accept any valid one. For non-constant markers, `n_right: u16` follows
/// immediately in `node_headers` whenever at least one child of the node is not a leaf
/// (`!both_leaves`), followed by any count or length; the bitmap bytes live in the 4-byte-aligned
/// `body` section (at body offset `b`):
///
/// | Marker | Encoding | In `node_headers` (after `marker` and optional `n_right: u16`) | In `body` (at offset `b`) |
/// | --- | --- | --- | --- |
/// | `0x00` | [`Raw`](Self::Raw) | Nothing | `ceil(n / 8)` bytes, LSB-first |
/// | `0x01` | [`AllZero`](Self::AllZero) | Nothing (`n_right` omitted; `n_right = 0`) | Nothing |
/// | `0x02` | [`AllOne`](Self::AllOne) | Nothing (`n_right` omitted; `n_right = n`) | Nothing |
/// | `0x03` | [`SparseOnes`](Self::SparseOnes) | `count: u16` if `both_leaves` (else `count = n_right`) | `b & 1` zero pad byte, then `count` ascending `u16` positions of the one bits |
/// | `0x04` | [`SparseZeros`](Self::SparseZeros) | `count: u16` if `both_leaves` (else `count = n - n_right`) | As `0x03`, listing the zero bits |
/// | `0x05` | [`MaskedZeros`](Self::MaskedZeros) | `count: u16` | `ceil(B / 8)` mask bytes for the `B = ceil(n / 8)` bitmap bytes, then the `count` bytes whose mask bit is `1`; the others are `0x00` |
/// | `0x06` | [`MaskedOnes`](Self::MaskedOnes) | `count: u16` | As `0x05`; the other bytes are `0xFF` |
/// | `0x07` | [`MaskedRepeat`](Self::MaskedRepeat) | `count: u16` | As `0x05`; the other bytes repeat the byte before them |
/// | `0x08..=0x7F` | Reserved | — | — |
/// | `0x80..=0xFF` | [`Rans`](Self::Rans) | `coded_len: u16` | `(4 - (b & 3)) & 3` zero pad bytes, 32 `u32` lane states, then `u16` renormalization words |
///
/// A rANS marker packs its parameters into the byte:
///
/// ```text
///   bit   7     6      5   4      3   2   1   0
///       ┌───┬──────┬──────────┬────────────────┐
///       │ 1 │ flip │ variant  │     table      │
///       └───┴──────┴──────────┴────────────────┘
/// ```
///
/// `table` selects a static table whose minority bit has probability `(table + 1) / 64`, and
/// `flip` inverts the bits before coding so that the minority bit can be either value. Variants
/// `1..=3` are reserved.
///
/// # Examples
///
/// ```
/// use pivco::BitmapMarker;
///
/// // 0xC7 = 0x80 | flip << 6 | table 7: mostly-one bits, coded with table 7.
/// assert_eq!(
///     BitmapMarker::from_byte(0xC7)?,
///     BitmapMarker::Rans { flip: true, table: 7 },
/// );
/// // Variant 1 (bit 4) is reserved.
/// assert!(BitmapMarker::from_byte(0x90).is_err());
/// # Ok::<(), pivco::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BitmapMarker {
    /// `0x00`: `ceil(n / 8)` bitmap bytes in `body`, least significant bit first.
    Raw,
    /// `0x01`: every bit is zero; nothing else in `node_headers` or `body`.
    AllZero,
    /// `0x02`: every bit is one; nothing else in `node_headers` or `body`.
    AllOne,
    /// `0x03`: the positions of the one bits, as a sorted `u16` list in `body`.
    SparseOnes,
    /// `0x04`: the positions of the zero bits, as a sorted `u16` list in `body`.
    SparseZeros,
    /// `0x05`: a mask of the stored bitmap bytes, then those bytes. The others are `0x00`.
    MaskedZeros,
    /// `0x06`: as [`Self::MaskedZeros`], but the bytes not stored are `0xFF`.
    MaskedOnes,
    /// `0x07`: as [`Self::MaskedZeros`], but each byte not stored equals the byte before it, or
    /// `0x00` at the start of the bitmap.
    MaskedRepeat,
    /// `0x80 | flip << 6 | variant << 4 | table`: interleaved byte-rANS. Only variant `0`, 32
    /// lanes with `u32` states, is defined.
    Rans {
        /// Whether the coded bits are inverted.
        flip: bool,
        /// Static table index in `0..RANS_TABLES`.
        table: u8,
    },
}

impl BitmapMarker {
    /// Number of static rANS tables a marker can select.
    pub const RANS_TABLES: u8 = 16;

    const RANS_BIT: u8 = 0x80;
    const RANS_FLIP_BIT: u8 = 0x40;
    const RANS_VARIANT_MASK: u8 = 0x30;
    const RANS_TABLE_MASK: u8 = 0x0F;

    /// Parses a marker byte.
    ///
    /// # Errors
    ///
    /// Returns an error for `0x08..=0x7F` and for rANS markers with a nonzero variant, all of
    /// which are reserved.
    #[inline]
    pub fn from_byte(byte: u8) -> Result<Self> {
        match byte {
            0x00 => Ok(Self::Raw),
            0x01 => Ok(Self::AllZero),
            0x02 => Ok(Self::AllOne),
            0x03 => Ok(Self::SparseOnes),
            0x04 => Ok(Self::SparseZeros),
            0x05 => Ok(Self::MaskedZeros),
            0x06 => Ok(Self::MaskedOnes),
            0x07 => Ok(Self::MaskedRepeat),
            _ if byte & Self::RANS_BIT != 0 => {
                pivco_ensure!(
                    byte & Self::RANS_VARIANT_MASK == 0,
                    "Unsupported PIVCO byte-rANS variant in marker {byte:#x}"
                );
                Ok(Self::Rans {
                    flip: byte & Self::RANS_FLIP_BIT != 0,
                    table: byte & Self::RANS_TABLE_MASK,
                })
            }
            _ => pivco_bail!("Unknown PIVCO bitmap marker {byte:#x}"),
        }
    }

    /// Returns the marker byte. A `Rans` table index is masked to its low 4 bits.
    #[inline]
    #[must_use]
    pub const fn to_byte(self) -> u8 {
        match self {
            Self::Raw => 0x00,
            Self::AllZero => 0x01,
            Self::AllOne => 0x02,
            Self::SparseOnes => 0x03,
            Self::SparseZeros => 0x04,
            Self::MaskedZeros => 0x05,
            Self::MaskedOnes => 0x06,
            Self::MaskedRepeat => 0x07,
            Self::Rans { flip, table } => {
                let flip_bit = if flip { Self::RANS_FLIP_BIT } else { 0 };
                Self::RANS_BIT | flip_bit | (table & Self::RANS_TABLE_MASK)
            }
        }
    }

    /// The format version whose [`FormatVersion::bitmap_markers`] lists this marker.
    ///
    /// Every marker is in version 1, so decoders do not yet check marker versions. A marker
    /// introduced by a later version must be checked against the stream's version wherever
    /// markers are parsed.
    #[inline]
    #[must_use]
    pub fn since(self) -> FormatVersion {
        FormatVersion::introducing(|v| v.bitmap_markers().contains(&self))
    }
}

/// The fixed 24-byte header at the start of a byte container (`8`-byte aligned; every field
/// naturally aligned):
///
/// | Offset | Size | Field |
/// | --- | --- | --- |
/// | `0` | `4` | Magic `PVCO` (`50 56 43 4f`) |
/// | `4` | `1` | [`FormatVersion`] the stream needs (`1`) |
/// | `5` | `1` | Reserved (`0`) |
/// | `6` | `2` | `block_size`: `u16` in `1..=32,768` |
/// | `8` | `8` | `len`: `u64`, decoded byte length |
/// | `16` | `4` | `features`: `u32`, feature bits `0..=31` |
/// | `20` | `2` | `tree_len`: `u16`, byte length of the serialized tree |
/// | `22` | `2` | Reserved (`0`) |
///
/// The serialized tree starts at byte `24` and runs for `tree_len` bytes. With
/// [`SEGMENT_TREES`](FormatFeatures::SEGMENT_TREES) set, the extra trees and a tree index per block
/// follow it. When `len > 0`, `0`–`3` zero pad bytes align to a multiple of `4`, followed by `B + 1`
/// directory entries (where `B = ceil(len / block_size)`). Each entry is a pair
/// of offsets into the node headers and the aligned bodies that precede them.
///
/// # Examples
///
/// ```
/// use pivco::ContainerHeader;
/// use pivco::FormatFeatures;
/// use pivco::FormatVersion;
///
/// let header = ContainerHeader {
///     version: FormatVersion::V1,
///     features: FormatFeatures::NONE,
///     block_size: 32_768,
///     len: 5,
///     tree_len: 2,
/// };
/// let bytes = header.to_bytes()?;
/// assert_eq!(&bytes[..6], b"PVCO\x01\x00");
/// assert_eq!(ContainerHeader::parse(&bytes)?, header);
/// # Ok::<(), pivco::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ContainerHeader {
    /// Oldest format version that can read the container. Readers reject versions newer than
    /// [`FormatVersion::LATEST`], features newer than this version and trees that use a newer
    /// opcode.
    pub version: FormatVersion,
    /// Features the container uses. Only the low 32 bits fit in the header.
    pub features: FormatFeatures,
    /// Block size in bytes.
    pub block_size: u16,
    /// Total decoded length in bytes.
    pub len: u64,
    /// Length of the serialized tree that follows the header.
    pub tree_len: u16,
}

impl ContainerHeader {
    /// Magic bytes at offset 0.
    pub const MAGIC: [u8; 4] = *b"PVCO";
    /// Header size in bytes.
    pub const BYTES: usize = 24;

    /// Parses the header at the start of `bytes`.
    ///
    /// # Errors
    ///
    /// Returns an error if `bytes` is shorter than the header, the magic differs, the version is
    /// not one this crate reads, any reserved header byte is non-zero, `block_size` is outside
    /// `1..=MAX_BYTE_BLOCK_SIZE`, or the header sets a feature bit the byte container does not
    /// support or that is newer than its version.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        Self::parse_traced(bytes, &mut ())
    }

    /// [`Self::parse`], reporting each field to `trace` as it is read.
    pub(crate) fn parse_traced(bytes: &[u8], trace: &mut impl Trace) -> Result<Self> {
        pivco_ensure!(
            bytes.len() >= Self::BYTES,
            "Truncated Pivco byte container header"
        );
        pivco_ensure_eq!(
            &bytes[0..4],
            &Self::MAGIC,
            "Invalid Pivco byte container magic"
        );
        trace.field(0, 4, Field::Magic);
        trace.field(4, 5, Field::Version(bytes[4]));
        let version = FormatVersion::from_byte(bytes[4])?;
        trace.field(5, 6, Field::HeaderReserved);
        pivco_ensure_eq!(
            bytes[5],
            0,
            "Non-zero reserved byte 5 ({:#x}) in Pivco byte container header",
            bytes[5]
        );
        let block_size = u16::from_le_bytes([bytes[6], bytes[7]]);
        trace.field(6, 8, Field::BlockSize(block_size));
        pivco_ensure!(
            (1..=MAX_BYTE_BLOCK_SIZE).contains(&usize::from(block_size)),
            "Invalid Pivco byte block_size {block_size}"
        );
        let mut len = [0u8; 8];
        len.copy_from_slice(&bytes[8..16]);
        let len = u64::from_le_bytes(len);
        trace.field(8, 16, Field::Len(len));
        let features_raw = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let features = FormatFeatures::from_bits_for_bytes(u64::from(features_raw))?;
        pivco_ensure!(
            features.since() <= version,
            "Pivco byte container features {features:?} need a format version newer than {version}"
        );
        let tree_len = u16::from_le_bytes([bytes[20], bytes[21]]);
        let reserved_hi = u16::from_le_bytes([bytes[22], bytes[23]]);
        trace.field(16, 20, Field::Features(features));
        trace.field(20, 22, Field::TreeLen(tree_len));
        trace.field(22, 24, Field::HeaderReserved);
        pivco_ensure_eq!(
            reserved_hi,
            0,
            "Non-zero reserved bytes 22..24 ({reserved_hi:#x}) in Pivco byte container header"
        );
        Ok(Self {
            version,
            features,
            block_size,
            len,
            tree_len,
        })
    }

    /// Serializes the header.
    ///
    /// # Errors
    ///
    /// Returns an error if `features` sets a bit above bit 31, which the header cannot hold.
    pub fn to_bytes(&self) -> Result<[u8; Self::BYTES]> {
        let features = u32::try_from(self.features.bits()).map_err(|_| {
            crate::error::pivco_err!(
                "Pivco byte container cannot hold format features {:#x}",
                self.features.bits()
            )
        })?;
        let mut out = [0u8; Self::BYTES];
        out[0..4].copy_from_slice(&Self::MAGIC);
        out[4] = self.version.to_byte();
        out[5] = 0;
        out[6..8].copy_from_slice(&self.block_size.to_le_bytes());
        out[8..16].copy_from_slice(&self.len.to_le_bytes());
        out[16..20].copy_from_slice(&features.to_le_bytes());
        out[20..22].copy_from_slice(&self.tree_len.to_le_bytes());
        out[22..24].copy_from_slice(&0u16.to_le_bytes());
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::BitmapMarker;
    use super::ContainerHeader;
    use super::TreeOpcode;
    use crate::FormatFeatures;
    use crate::FormatVersion;
    use crate::Result;

    #[test]
    fn test_tree_opcodes_accept_only_listed_values() -> Result<()> {
        for byte in 0..=u8::MAX {
            let parsed = TreeOpcode::from_byte(byte);
            assert_eq!(
                parsed.is_ok(),
                matches!(byte, 0..=8 | 0x12..=0x17),
                "opcode {byte:#x}"
            );
            if let Ok(opcode) = parsed {
                assert_eq!(opcode.to_byte(), byte);
            }
        }
        assert_eq!(TreeOpcode::from_byte(0x04)?, TreeOpcode::Flat { depth: 4 });
        Ok(())
    }

    #[test]
    fn test_bitmap_markers_accept_only_listed_values() -> Result<()> {
        for byte in 0..=u8::MAX {
            let listed = byte <= 0x07 || (byte & 0x80 != 0 && byte & 0x30 == 0);
            let parsed = BitmapMarker::from_byte(byte);
            assert_eq!(parsed.is_ok(), listed, "marker {byte:#x}");
            if let Ok(marker) = parsed {
                assert_eq!(marker.to_byte(), byte);
            }
        }
        assert_eq!(
            BitmapMarker::from_byte(0xC7)?,
            BitmapMarker::Rans {
                flip: true,
                table: 7
            }
        );
        Ok(())
    }

    #[test]
    fn test_container_header_roundtrip_and_rejections() -> Result<()> {
        let header = ContainerHeader {
            version: FormatVersion::V1,
            features: FormatFeatures::NONE,
            block_size: 16_384,
            len: 1_000_003,
            tree_len: 42,
        };
        let bytes = header.to_bytes()?;
        assert_eq!(&bytes[..6], b"PVCO\x01\x00");
        assert_eq!(ContainerHeader::parse(&bytes)?, header);

        assert!(ContainerHeader::parse(&bytes[..ContainerHeader::BYTES - 1]).is_err());
        for (offset, value) in [
            (0, b'X'),
            (4, 2),
            (5, 1),
            (16, 0x02),
            (16, 0x80),
            (19, 0x80),
            (22, 1),
            (23, 1),
        ] {
            let mut bad = bytes;
            bad[offset] = value;
            assert!(
                ContainerHeader::parse(&bad).is_err(),
                "byte {offset} = {value:#x}"
            );
        }
        for bad_bs in [0u16, 32_769, u16::MAX] {
            let mut bad = bytes;
            bad[6..8].copy_from_slice(&bad_bs.to_le_bytes());
            assert!(ContainerHeader::parse(&bad).is_err(), "block_size {bad_bs}");
        }
        Ok(())
    }

    #[test]
    fn test_format_features_reject_unknown_bits() -> Result<()> {
        assert_eq!(FormatFeatures::from_bits(0)?, FormatFeatures::NONE);
        assert_eq!(
            FormatFeatures::from_bits_for_bytes(0)?,
            FormatFeatures::NONE
        );
        assert_eq!(
            FormatFeatures::from_bits_for_bytes(1)?,
            FormatFeatures::SEGMENT_TREES
        );
        for bits in [2u64, 1 << 7, 1 << 63, u64::MAX] {
            assert!(
                FormatFeatures::from_bits(bits).is_err(),
                "feature bits {bits:#x}"
            );
            assert!(
                FormatFeatures::from_bits_for_bytes(bits).is_err(),
                "byte feature bits {bits:#x}"
            );
        }
        Ok(())
    }
}
