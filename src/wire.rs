// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! The fixed-meaning bytes of a PIVCO stream: tree opcodes, bitmap markers and the byte container
//! header.
//!
//! These are the values `FORMAT.md` reserves for later extensions, so each parser rejects every
//! value it does not list instead of guessing. The enums are `#[non_exhaustive]` because later
//! versions add variants.
//!
//! A tree opcode starts each node of a serialized tree. Inside a block whose root is an internal
//! node, the active pre-order walk splits into compact `node_headers` (starting each active
//! internal node with a [`BitmapMarker`]) followed by 4-byte-aligned `body` data:
//!
//! ```text
//!  block payload (root is an internal node, n > 0 values)
//!  ┌───────────────┬──────────────────────┬─────────────┬──────────────────────────────┬─────────────┐
//!  │ hdr_len: u16  │ node_headers         │ pad 0..3    │ body (bitmaps & flat codes)  │ pad 0..3    │
//!  │ (2 bytes)     │ (hdr_len bytes,      │ (zeros to   │ (starts at block offset      │ (zeros to   │
//!  │               │  pre-order metadata) │  4B align)  │  b0 = (2 + hdr_len + 3) & !3)│  4B align)  │
//!  └───────────────┴──────────────────────┴─────────────┴──────────────────────────────┴─────────────┘
//! ```

use crate::Result;
use crate::bytes::MAX_BYTE_BLOCK_SIZE;
use crate::error::pivco_bail;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::format::FormatFeatures;
use crate::inspect::Field;
use crate::inspect::Trace;

/// Opcode byte that starts each node of a serialized tree (or, at the root, a compact 128-byte
/// canonical code-length table).
///
/// | Opcode | Node | Followed by |
/// | --- | --- | --- |
/// | `0x00` | Leaf | Its symbol (1 byte) |
/// | `0x01` | Internal node | Left child, then right child |
/// | `0x02..=0x08` | Flat subtree of depth `d = opcode` | `2^d` symbols, one byte each, in code order |
/// | `0x09` | Reserved | — |
/// | `0x0A` | [`CanonicalNibbles`](Self::CanonicalNibbles) (root only) | `128` packed nibble bytes (`lens[2*i] \| (lens[2*i+1] << 4)`) |
/// | `0x0B..=0xFF` | Reserved | — |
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
    /// `0x0A` (root only): `128` packed nibble bytes encoding the `256` per-symbol code lengths
    /// (`0` = absent, `1..=11` = code length; byte `i` holds `len[2*i] | (len[2*i + 1] << 4)`),
    /// reconstructed into the canonical flat-aware Huffman tree.
    CanonicalNibbles,
}

impl TreeOpcode {
    /// Smallest flat-subtree depth.
    pub const MIN_FLAT_DEPTH: u8 = 2;
    /// Largest flat-subtree depth.
    pub const MAX_FLAT_DEPTH: u8 = 8;
    /// Payload length in bytes following [`Self::CanonicalNibbles`] (`256` 4-bit code lengths).
    pub const CANONICAL_NIBBLES_BYTES: usize = 128;

    /// Parses an opcode byte.
    ///
    /// # Errors
    ///
    /// Returns an error for `0x09` and any byte above `0x0A`, all of which are reserved.
    #[inline]
    pub fn from_byte(byte: u8) -> Result<Self> {
        match byte {
            0x00 => Ok(Self::Leaf),
            0x01 => Ok(Self::Internal),
            Self::MIN_FLAT_DEPTH..=Self::MAX_FLAT_DEPTH => Ok(Self::Flat { depth: byte }),
            0x0A => Ok(Self::CanonicalNibbles),
            _ => pivco_bail!("Invalid PivcoTree opcode {byte:#x}"),
        }
    }

    /// Returns the opcode byte. A `Flat` depth outside `MIN_FLAT_DEPTH..=MAX_FLAT_DEPTH` writes
    /// a byte that [`Self::from_byte`] rejects.
    #[inline]
    #[must_use]
    pub const fn to_byte(self) -> u8 {
        match self {
            Self::Leaf => 0x00,
            Self::Internal => 0x01,
            Self::Flat { depth } => depth,
            Self::CanonicalNibbles => 0x0A,
        }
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
/// | `0x05` | [`RawQuad`](Self::RawQuad) | `n1: u16, n2: u16, n3: u16` (`n_right` omitted; both children must be `Internal`) | `plane0` (`ceil(n / 8)` B), then `plane1` (`ceil(n / 8)` B), LSB-first |
/// | `0x06..=0x7F` | Reserved | — | — |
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
    /// `0x05`: 2-level (`4`-way) raw bitplanes `plane0` and `plane1` (`ceil(n / 8)` bytes each in
    /// `body`, LSB-first) collapsing an internal node and its two internal child nodes into one
    /// 4-grandchild split; followed in `node_headers` by `n1: u16, n2: u16, n3: u16` (`n0 = n -
    /// (n1 + n2 + n3)`), omitting `n_right`.
    RawQuad,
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
    /// Returns an error for `0x06..=0x7F` and for rANS markers with a nonzero variant, all of
    /// which are reserved.
    #[inline]
    pub fn from_byte(byte: u8) -> Result<Self> {
        match byte {
            0x00 => Ok(Self::Raw),
            0x01 => Ok(Self::AllZero),
            0x02 => Ok(Self::AllOne),
            0x03 => Ok(Self::SparseOnes),
            0x04 => Ok(Self::SparseZeros),
            0x05 => Ok(Self::RawQuad),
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
            Self::RawQuad => 0x05,
            Self::Rans { flip, table } => {
                let flip_bit = if flip { Self::RANS_FLIP_BIT } else { 0 };
                Self::RANS_BIT | flip_bit | (table & Self::RANS_TABLE_MASK)
            }
        }
    }
}

/// The fixed 24-byte header at the start of a byte container (`8`-byte aligned; every field
/// naturally aligned):
///
/// | Offset | Size | Field |
/// | --- | --- | --- |
/// | `0` | `4` | Magic `PVCO` (`50 56 43 4f`) |
/// | `4` | `1` | Version (`1`) |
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
/// `u32` block offsets (where `B = ceil(len / block_size)`) and the `B` block payloads back to back.
///
/// # Examples
///
/// ```
/// use pivco::ContainerHeader;
/// use pivco::FormatFeatures;
///
/// let header = ContainerHeader {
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
    /// Container version at offset 4.
    pub const VERSION: u8 = 1;
    /// Header size in bytes.
    pub const BYTES: usize = 24;

    /// Parses the header at the start of `bytes`.
    ///
    /// # Errors
    ///
    /// Returns an error if `bytes` is shorter than the header, the magic or version differ,
    /// any reserved header byte is non-zero, `block_size` is outside `1..=MAX_BYTE_BLOCK_SIZE`,
    /// or the header sets a feature bit the byte container does not support.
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
        pivco_ensure_eq!(
            bytes[4],
            Self::VERSION,
            "Unsupported Pivco byte container version {}",
            bytes[4]
        );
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
        let header = Self {
            features,
            block_size,
            len,
            tree_len,
        };
        Ok(header)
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
        out[4] = Self::VERSION;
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
    use crate::Result;

    #[test]
    fn test_tree_opcodes_accept_only_listed_values() -> Result<()> {
        for byte in 0..=u8::MAX {
            let parsed = TreeOpcode::from_byte(byte);
            let expected = byte <= 0x08 || byte == 0x0A;
            assert_eq!(parsed.is_ok(), expected, "opcode {byte:#x}");
            if let Ok(opcode) = parsed {
                assert_eq!(opcode.to_byte(), byte);
            }
        }
        assert_eq!(TreeOpcode::from_byte(0x04)?, TreeOpcode::Flat { depth: 4 });
        assert_eq!(TreeOpcode::from_byte(0x0A)?, TreeOpcode::CanonicalNibbles);
        Ok(())
    }

    #[test]
    fn test_bitmap_markers_accept_only_listed_values() -> Result<()> {
        for byte in 0..=u8::MAX {
            let listed = byte <= 0x05 || (byte & 0x80 != 0 && byte & 0x30 == 0);
            let parsed = BitmapMarker::from_byte(byte);
            assert_eq!(parsed.is_ok(), listed, "marker {byte:#x}");
            if let Ok(marker) = parsed {
                assert_eq!(marker.to_byte(), byte);
            }
        }
        assert_eq!(BitmapMarker::from_byte(0x05)?, BitmapMarker::RawQuad);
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
        assert_eq!(FormatFeatures::from_bits_for_int(0)?, FormatFeatures::NONE);
        assert!(FormatFeatures::from_bits_for_int(1).is_err());
        for bits in [2u64, 1 << 7, 1 << 63, u64::MAX] {
            assert!(
                FormatFeatures::from_bits(bits).is_err(),
                "feature bits {bits:#x}"
            );
            assert!(
                FormatFeatures::from_bits_for_bytes(bits).is_err(),
                "byte feature bits {bits:#x}"
            );
            assert!(
                FormatFeatures::from_bits_for_int(bits).is_err(),
                "int feature bits {bits:#x}"
            );
        }
        Ok(())
    }
}
