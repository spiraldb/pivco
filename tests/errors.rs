// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! The error categories are exhaustive so downstream matches need no wildcard.
#[cfg(test)]
mod tests {
    use pivco::{Error, Result, Strategy, compress, decompress};

    #[test]
    fn callers_can_match_every_error() {
        fn category(err: &Error) -> &'static str {
            match err {
                Error::MissingSymbol { .. } => "missing",
                Error::InvalidData(_) => "corrupt",
                Error::InvalidArgument(_) => "argument",
                Error::OutputLength { .. } => "buffer",
                Error::UnorderedTree => "order",
                Error::UnsupportedVersion { .. } => "version",
                Error::UnsupportedFeatures { .. } => "feature",
                Error::LimitExceeded(_) => "limit",
                Error::Backend(_) => "backend",
            }
        }
        assert_eq!(category(&decompress(b"bad").unwrap_err()), "corrupt");
    }

    #[test]
    fn unsupported_features_report_only_unknown_bits() {
        let unknown = 1_u64 << 63;
        let bits = pivco::FormatFeatures::SEGMENT_TREES.bits() | unknown;
        assert_eq!(
            pivco::FormatFeatures::from_bits_for_bytes(bits),
            Err(Error::UnsupportedFeatures { bits: unknown })
        );
    }

    #[test]
    fn decode_errors_preserve_lengths_and_version() -> Result<()> {
        let mut wire = compress(b"abc", Strategy::Balanced)?;
        assert_eq!(
            pivco::decompress_bytes_into(&wire, &mut []),
            Err(Error::OutputLength {
                required: 3,
                actual: 0
            })
        );
        wire[4] = 255;
        assert_eq!(
            decompress(&wire),
            Err(Error::UnsupportedVersion { version: 255 })
        );
        Ok(())
    }
}
