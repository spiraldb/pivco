// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Public API contracts. No access to private tree or scratch state.
#[cfg(test)]
mod tests {
    use pivco::advanced::{ByteOptions, compress_bytes, compress_bytes_budgeted};
    use pivco::{
        BYTE_BLOCK_SIZE, BytePredicate, BytesView, CompressionTree, Compressor, EncodedBytes,
        Error, FormatVersion, Result, SizeBudget, Strategy, compress, decompress,
    };

    pub(super) const STRATEGIES: [Strategy; 5] = [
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
                let (single, tree) = compressor.compress_and_fit(data, strategy)?;
                assert!(tree.covers(data));
                assert_eq!(tree.version(), FormatVersion::V1);
                assert_eq!(tree.compress(data)?, single);
                assert_eq!(
                    CompressionTree::fit(data, strategy)?.compress(data)?,
                    single
                );
                assert_eq!(decompress(&single)?, data);
                assert_eq!(BytesView::parse(&single, &mut Vec::new())?.trees().len(), 1);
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

    #[test]
    fn retry_is_explicit_and_transactional() -> Result<()> {
        fn shareable<T: Send + Sync>() {}
        shareable::<CompressionTree>();
        let mut compressor = Compressor::new();
        for sample in [&b"a"[..], b"ab", b"abcd", b"aaabacadaefg"] {
            let tree = CompressionTree::fit(sample, Strategy::Balanced)?;
            let mut chunk = vec![b'a'; BYTE_BLOCK_SIZE + 23];
            chunk.push(254);
            assert!(!tree.covers(&chunk));
            let mut out = vec![1, 2, 3];
            assert_eq!(
                compressor.compress_with_tree_into(&chunk, &tree, &mut out),
                Err(Error::MissingSymbol { symbol: 254 })
            );
            assert_eq!(out, [1, 2, 3]);
            tree.compress_into(sample, &mut out)?;
            assert_eq!(decompress(&out[3..])?, sample);
            assert!(!tree.covers(&chunk));
            let replacement = compressor.fit_tree(&chunk, Strategy::Balanced)?;
            assert_eq!(decompress(&replacement.compress(&chunk)?)?, chunk);
        }
        Ok(())
    }
}

#[path = "../examples/support/tree_cache.rs"]
mod tree_cache;

#[cfg(test)]
mod cache_tests {
    use super::tree_cache::TreeCache;
    use pivco::{Compressor, Result, Strategy, decompress};

    #[test]
    fn cache_does_not_transfer_a_large_chunks_baseline_to_a_short_tail() -> Result<()> {
        let mut cache = TreeCache::new(Strategy::Balanced);
        let mut compressor = Compressor::new();
        let mut input = vec![0; 1 << 20];
        for (i, b) in input.iter_mut().step_by(8).enumerate() {
            *b = i as u8;
        }
        let mut out = Vec::new();
        assert!(!cache.compress_into(&mut compressor, &input, &mut out)?);
        out.clear();
        assert!(cache.compress_into(&mut compressor, &input, &mut out)?);
        out.clear();
        let tail = [255; 1024];
        assert!(!cache.compress_into(&mut compressor, &tail, &mut out)?);
        assert_eq!(
            out,
            compressor.compress_and_fit(&tail, Strategy::Balanced)?.0
        );
        Ok(())
    }

    #[test]
    fn rare_bytes_trigger_one_refit_then_reuse() -> Result<()> {
        for strategy in super::tests::STRATEGIES {
            let mut cache = TreeCache::new(strategy);
            let mut compressor = Compressor::new();
            let mut input: Vec<u8> = (0..61).cycle().take(65536).collect();
            let mut out = vec![42];
            for (last, hit) in [(0, false), (253, false), (254, true)] {
                input[65535] = last;
                out.truncate(1);
                assert_eq!(cache.compress_into(&mut compressor, &input, &mut out)?, hit);
                assert_eq!(out[0], 42);
                assert_eq!(decompress(&out[1..])?, input);
            }
            // The widened tree covers zeros, but fitting a constant is cheaper.
            out.clear();
            let zeros = vec![0; input.len()];
            assert!(!cache.compress_into(&mut compressor, &zeros, &mut out)?);
            assert_eq!(out, compressor.compress_and_fit(&zeros, strategy)?.0);
            out.clear();
            assert!(cache.compress_into(&mut compressor, &input, &mut out)?);
            assert_eq!(decompress(&out)?, input);
        }
        Ok(())
    }

    #[test]
    fn cost_increase_outside_sample_rolls_back_before_refit() -> Result<()> {
        let mut cache = TreeCache::new(Strategy::Balanced);
        let mut compressor = Compressor::new();
        let mut input = vec![0; 65536];
        input[65535] = 1;
        let mut out = vec![42];
        assert!(!cache.compress_into(&mut compressor, &input, &mut out)?);
        // Keep the sample windows unchanged and increase the payload cost.
        for stripe in input.as_chunks_mut::<2048>().0 {
            for byte in stripe[16..].iter_mut().step_by(2) {
                *byte = 1;
            }
        }
        out.truncate(1);
        assert!(!cache.compress_into(&mut compressor, &input, &mut out)?);
        assert_eq!(out[0], 42);
        assert_eq!(
            out[1..],
            compressor.compress_and_fit(&input, Strategy::Balanced)?.0
        );
        Ok(())
    }

    #[test]
    fn noise_and_short_tails_do_not_poison_the_cache() -> Result<()> {
        let mut cache = TreeCache::new(Strategy::Balanced);
        let mut compressor = Compressor::new();
        let noise: Vec<u8> = (0..=255).cycle().take(65536).collect();
        let zeros = vec![0; 65536];
        let mut out = vec![42];
        for (input, hit) in [
            (noise.as_slice(), false),
            (&zeros, false),
            (&zeros[..200], false),
            (&zeros, true),
        ] {
            out.truncate(1);
            assert_eq!(cache.compress_into(&mut compressor, input, &mut out)?, hit);
            assert_eq!(out[0], 42);
            assert_eq!(decompress(&out[1..])?, input);
            if input == zeros {
                assert!(out.len() < 128);
            }
        }
        Ok(())
    }
}
