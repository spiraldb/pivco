// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

use alloc::vec::Vec;

use crate::BitmapMarker;
use crate::FormatFeatures;
use crate::FormatVersion;
use crate::Result;
use crate::TreeOpcode;

/// Every unlisted feature bit is reserved: a reader must reject it rather than guess, so that
/// later formats can claim it without old readers misdecoding.
#[test]
fn test_feature_bits_reject_reserved_values() -> Result<()> {
    assert_eq!(FormatFeatures::from_bits(0)?, FormatFeatures::NONE);
    assert_eq!(FormatFeatures::from_bits(1)?, FormatFeatures::SEGMENT_TREES);
    for bits in [2u64, 1 << 7, 1 << 63, u64::MAX] {
        assert!(
            FormatFeatures::from_bits(bits).is_err(),
            "feature bits {bits:#x}"
        );
    }
    Ok(())
}

/// Versions are numbered from 1 in order, and each one permits every feature of the last.
#[test]
fn test_format_versions_parse_only_known_versions() {
    for byte in 0..=u8::MAX {
        let parsed = FormatVersion::from_byte(byte);
        assert_eq!(
            parsed.is_ok(),
            FormatVersion::ALL.iter().any(|v| v.to_byte() == byte)
                || byte == FormatVersion::Unstable.to_byte(),
            "version {byte}"
        );
        if let Ok(version) = parsed {
            assert_eq!(version.to_byte(), byte);
        }
    }
    assert_eq!(FormatVersion::ALL.first(), Some(&FormatVersion::OLDEST));
    assert_eq!(FormatVersion::ALL.last(), Some(&FormatVersion::LATEST));
    for (i, pair) in FormatVersion::ALL.windows(2).enumerate() {
        assert!(pair[0] < pair[1], "versions out of order at {i}");
        assert!(pair[1].features().contains(pair[0].features()));
    }
    assert_eq!(FormatVersion::LATEST.features(), FormatFeatures::SUPPORTED);
    assert_eq!(FormatFeatures::NONE.since(), FormatVersion::OLDEST);
    assert_eq!(FormatFeatures::SEGMENT_TREES.since(), FormatVersion::V1);
}

/// The versions' lists hold exactly the values the parsers accept, each in one version.
///
/// Decoders check tree opcodes against a stream's version but not bitmap markers, which are
/// parsed per block. Before assigning a marker to a later version, make the decoders check it.
#[test]
fn test_version_lists_match_the_parsers() {
    let versions = FormatVersion::ALL.iter().copied();
    let opcodes: Vec<TreeOpcode> = versions
        .clone()
        .flat_map(FormatVersion::tree_opcodes)
        .copied()
        .collect();
    let markers: Vec<BitmapMarker> = versions
        .flat_map(FormatVersion::bitmap_markers)
        .copied()
        .collect();
    for byte in 0..=u8::MAX {
        let opcode = TreeOpcode::from_byte(byte);
        let listed = opcodes.iter().filter(|op| op.to_byte() == byte).count();
        assert_eq!(listed, usize::from(opcode.is_ok()), "opcode {byte:#x}");
        let marker = BitmapMarker::from_byte(byte);
        let listed = markers.iter().filter(|m| m.to_byte() == byte).count();
        assert_eq!(listed, usize::from(marker.is_ok()), "marker {byte:#x}");
        if let Ok(marker) = marker {
            assert_eq!(marker.since(), FormatVersion::OLDEST, "marker {byte:#x}");
        }
    }
    for opcode in opcodes {
        assert_eq!(TreeOpcode::from_byte(opcode.to_byte()).ok(), Some(opcode));
    }
    for marker in markers {
        assert_eq!(BitmapMarker::from_byte(marker.to_byte()).ok(), Some(marker));
    }
}

/// Version 1's values, counted a second time so that a change to its lists is deliberate.
#[test]
fn test_version_1_values_are_frozen() {
    assert_eq!(FormatVersion::V1.tree_opcodes().len(), 15);
    assert_eq!(FormatVersion::V1.bitmap_markers().len(), 37);
    assert_eq!(FormatVersion::V1.features(), FormatFeatures::SEGMENT_TREES);
}

#[test]
fn runtime_reader_and_inspector_limits() -> Result<()> {
    use crate::{ByteDecoder, ByteOptions, BytesView, EncodedBytes, compress_bytes, inspect};
    let high = FormatVersion::Unstable;
    assert!(high > FormatVersion::LATEST);
    let mut wire = compress_bytes(b"banana bandana", ByteOptions::pha().with_version(high))?;
    assert_eq!(wire[4], FormatVersion::V1.to_byte());
    wire[4] = high.to_byte();
    assert!(crate::decompress(&wire).is_err());
    assert!(crate::decompressed_len(&wire).is_err());
    assert!(ByteDecoder::for_container(&wire).is_err());
    assert!(EncodedBytes::from_bytes(&wire).is_err());
    assert!(BytesView::parse(&wire, &mut Vec::new()).is_err());
    assert!(inspect::inspect_bytes(&wire).error.is_some());
    let mut reader = ByteDecoder::new().with_max_version(high);
    assert_eq!(reader.decompress(&wire)?, b"banana bandana");
    assert!(
        inspect::inspect_bytes_with_max_version(&wire, high)
            .error
            .is_none()
    );
    wire[4] = 254;
    assert!(reader.decompress(&wire).is_err());
    assert!(
        inspect::inspect_bytes_with_max_version(&wire, high)
            .error
            .is_some()
    );
    Ok(())
}
