// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! The error categories are exhaustive so downstream matches need no wildcard.
#[cfg(test)]
mod tests {
    use pivco::{Error, Result, Strategy, compress, decompress};

    #[test]
    fn callers_can_match_every_error() -> Result<()> {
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
