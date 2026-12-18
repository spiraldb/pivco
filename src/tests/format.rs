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
            FormatVersion::ALL.iter().any(|v| v.to_byte() == byte),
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

/// The versions' lists are exactly the values the parsers accept, each in one version.
///
/// Decoders check tree opcodes against a stream's version but not bitmap markers, which are
/// parsed per block. Before assigning a marker to a later version, make the decoders check it.
#[test]
fn test_version_lists_match_the_parsers() {
    type Lists = fn(FormatVersion) -> &'static [u8];
    let opcodes: Lists = FormatVersion::tree_opcodes;
    let markers: Lists = FormatVersion::bitmap_markers;
    let listed = |lists: Lists, byte: u8| -> Vec<FormatVersion> {
        FormatVersion::ALL
            .iter()
            .copied()
            .filter(|&v| lists(v).contains(&byte))
            .collect()
    };
    for byte in 0..=u8::MAX {
        let opcode = TreeOpcode::from_byte(byte);
        assert_eq!(
            opcode.is_ok(),
            !listed(opcodes, byte).is_empty(),
            "opcode {byte:#x}"
        );
        assert!(
            listed(opcodes, byte).len() <= 1,
            "opcode {byte:#x} in two versions"
        );
        if let Ok(opcode) = opcode {
            assert_eq!(opcode.to_byte(), byte);
            assert_eq!([opcode.since()], *listed(opcodes, byte));
        }
        let marker = BitmapMarker::from_byte(byte);
        assert_eq!(
            marker.is_ok(),
            !listed(markers, byte).is_empty(),
            "marker {byte:#x}"
        );
        assert!(
            listed(markers, byte).len() <= 1,
            "marker {byte:#x} in two versions"
        );
        if let Ok(marker) = marker {
            assert_eq!(marker.to_byte(), byte);
            assert_eq!(marker.since(), FormatVersion::OLDEST, "marker {byte:#x}");
        }
    }
}

/// Version 1's values, counted a second time so that a change to its lists is deliberate.
#[test]
fn test_version_1_values_are_frozen() {
    assert_eq!(FormatVersion::V1.tree_opcodes().len(), 15);
    assert_eq!(FormatVersion::V1.bitmap_markers().len(), 37);
    assert_eq!(FormatVersion::V1.features(), FormatFeatures::SEGMENT_TREES);
}
