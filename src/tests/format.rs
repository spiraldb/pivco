// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

use crate::FormatFeatures;
use crate::Result;

/// Every unlisted feature bit is reserved: a reader must reject it rather than guess, so that
/// later formats can claim it without old readers misdecoding.
#[test]
fn test_feature_bits_reject_reserved_values() -> Result<()> {
    assert_eq!(FormatFeatures::from_bits(0)?, FormatFeatures::NONE);
    assert_eq!(FormatFeatures::from_bits(1)?, FormatFeatures::SEGMENT_TREES);
    assert_eq!(
        FormatFeatures::from_bits(2)?,
        FormatFeatures::COLUMN_METADATA
    );
    assert_eq!(
        FormatFeatures::from_bits(3)?,
        FormatFeatures::SUPPORTED_BYTES
    );
    for bits in [4u64, 1 << 7, 1 << 63, u64::MAX] {
        assert!(
            FormatFeatures::from_bits(bits).is_err(),
            "feature bits {bits:#x}"
        );
    }
    Ok(())
}
