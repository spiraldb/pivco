// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Public API contracts. No access to private tree or scratch state.
#[cfg(test)]
mod tests {
    use pivco::{
        BYTE_BLOCK_SIZE, BytePredicate, Compressor, EncodedBytes, FormatVersion, Result,
        SizeBudget, Strategy, compress, decompress,
    };
    use pivco::{ByteOptions, compress_bytes, compress_bytes_budgeted};

    const STRATEGIES: [Strategy; 5] = [
        Strategy::Fast,
        Strategy::Balanced,
        Strategy::Compact,
        Strategy::OrderPreserving,
        Strategy::Budgeted(SizeBudget::Small),
    ];

    #[test]
    fn strategies_preserve_wire_and_views() -> Result<()> {
        let mut compressor = Compressor::new().with_max_version(FormatVersion::V1);
        let mut mixed = b"abcde".repeat(BYTE_BLOCK_SIZE);
        mixed.resize(mixed.len() + BYTE_BLOCK_SIZE + 1, 222);
        for data in [&[][..], b"x", b"banana", &mixed] {
            for strategy in STRATEGIES {
                let wire = compress(data, strategy)?;
                let encoded = EncodedBytes::encode(data, strategy)?;
                assert_eq!(wire, encoded.to_bytes()?);
                assert_eq!(encoded.version(), FormatVersion::V1);
                assert_eq!(decompress(&wire)?, data);
                let mut out = Vec::new();
                compressor.compress_into(data, strategy, &mut out)?;
                assert_eq!(out, wire);
                out.clear();
                out.push(42);
                compressor.compress_into(data, strategy, &mut out)?;
                assert_eq!(out[0], 42);
                assert_eq!(out[1..], wire);
                let view = encoded.as_view();
                assert_eq!(view.decode()?, data);
                if strategy == Strategy::OrderPreserving && !data.is_empty() {
                    assert_eq!(view.get(0)?, data[0]);
                    let mask = view.evaluate_predicate(BytePredicate::Lt(100))?;
                    for (i, &v) in data.iter().enumerate() {
                        assert_eq!((mask[i / 8] >> (i % 8)) & 1, u8::from(v < 100));
                    }
                }
                let reused = EncodedBytes::encode_in(data, strategy, encoded.into_parts())?;
                assert_eq!(reused.to_bytes()?, wire);
            }
        }
        Ok(())
    }

    #[test]
    fn search_respects_actual_sizes() -> Result<()> {
        let input = b"abracadabra".repeat(8192);
        let smallest = compress(&input, Strategy::Compact)?.len();
        assert!(smallest <= compress(&input, Strategy::Balanced)?.len());
        for budget in SizeBudget::ALL {
            let wire = compress(&input, Strategy::Budgeted(budget))?;
            assert_eq!(
                wire,
                compress_bytes_budgeted(&input, ByteOptions::pha(), budget)?
            );
            assert!((smallest..=budget.limit(smallest)).contains(&wire.len()));
        }
        assert_eq!(
            compress(&input, Strategy::default())?,
            compress_bytes(&input, ByteOptions::pha())?
        );
        Ok(())
    }
}
