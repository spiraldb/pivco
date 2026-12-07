// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use crate::{ByteOptions, EncodedBytes, HistogramSampling, JointEffort, Result};

fn mixed_input(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| match (i / 65_536) % 4 {
            0 => b"etaoinshrdlu   "[(i * 17 + i / 37) % 14],
            1 => i as u8,
            2 => u8::from(i % 101 == 0),
            _ => 7,
        })
        .collect()
}

fn check_decode(wire: &[u8], input: &[u8], workers: usize) -> Result<()> {
    let mut out = vec![0xA5; input.len() + 17];
    assert_eq!(
        crate::decompress_bytes_parallel_into(wire, workers, &mut out)?,
        input.len()
    );
    assert_eq!(&out[..input.len()], input);
    assert_eq!(&out[input.len()..], &[0xA5; 17]);
    assert_eq!(crate::decompress_bytes_parallel(wire, workers)?, input);
    Ok(())
}

#[test]
fn parallel_planning_preserves_segment_and_sampling_streams() -> Result<()> {
    // Nine 64 KiB segments exercise histogram workers and an uneven final worker.
    let input = mixed_input(524_288 + 37);
    for opts in [
        ByteOptions::ph(),
        ByteOptions::pha(),
        ByteOptions::op_ph(),
        ByteOptions::op_pha(),
        ByteOptions::pha().with_joint_effort(JointEffort::Shallow(crate::ShallowDepth::D3)),
        ByteOptions::ph().with_joint_effort(JointEffort::Shallow(crate::ShallowDepth::D1)),
        ByteOptions::ph().with_joint_effort(JointEffort::Shallow(crate::ShallowDepth::D0)),
    ] {
        for sampling in [
            None,
            Some(HistogramSampling::Conservative),
            Some(HistogramSampling::Balanced),
            Some(HistogramSampling::Fast),
        ] {
            let opts = opts
                .with_block_size(16_384)
                .with_segment_blocks(4)
                .with_sample_histogram(sampling.is_some())
                .with_histogram_sampling(sampling.unwrap_or(HistogramSampling::Conservative));
            let sequential = crate::compress_bytes(&input, opts)?;
            for workers in [2, 4] {
                let mut prefixed = vec![0xCA, 0xFE];
                crate::compress_bytes_parallel_into(&input, opts, workers, &mut prefixed)?;
                assert_eq!(&prefixed[..2], &[0xCA, 0xFE]);
                assert_eq!(&prefixed[2..], sequential);
                check_decode(&sequential, &input, workers)?;
            }
        }
    }
    // Develop's sampler must share the aligned container format with sequential encoding,
    // including when appending at an unaligned address in the caller's buffer.
    let opts = ByteOptions::pha()
        .with_segment_blocks(2)
        .with_sampled_histograms(true);
    let sequential = crate::compress_bytes(&input, opts)?;
    let mut prefixed = vec![0xA5; 3];
    crate::compress_bytes_parallel_into(&input, opts, 4, &mut prefixed)?;
    assert_eq!(&prefixed[3..], sequential);
    check_decode(&sequential, &input, 4)?;
    Ok(())
}

#[test]
fn parallel_adaptive_blocks_and_worker_caps() -> Result<()> {
    let mut input: Vec<u8> = (0..131_072).map(|i| i as u8).collect();
    input.extend(core::iter::repeat_n(0, 131_072));
    input.extend((0..131_072).map(|i| i as u8));
    input.extend(core::iter::repeat_n(7, 8193));
    let opts = ByteOptions::pha()
        .with_joint_effort(JointEffort::FastDecode)
        .with_block_size(32_768)
        .with_segment_blocks(4)
        .with_adaptive_block_size(true);
    let encoded = EncodedBytes::encode(&input, opts)?;
    assert_eq!(encoded.block_size(), 8192);
    let sequential = encoded.to_bytes()?;
    for workers in [0, 1, 2, 4, usize::MAX] {
        assert_eq!(
            crate::compress_bytes_parallel(&input, opts, workers)?,
            sequential
        );
        check_decode(&sequential, &input, workers)?;
    }
    Ok(())
}

#[test]
fn parallel_block_boundaries_and_heap_workspace() -> Result<()> {
    for bs in [1usize, 17, 16_384, 16_385, 32_768] {
        for blocks in [0, 1, 7, 8, 13] {
            let len = (blocks * bs)
                .saturating_sub(1)
                .max(usize::from(blocks == 1));
            let input = mixed_input(len);
            let opts = ByteOptions::pha()
                .with_block_size(bs)
                .with_segment_blocks(0);
            let sequential = crate::compress_bytes(&input, opts)?;
            assert_eq!(crate::compress_bytes_parallel(&input, opts, 4)?, sequential);
            check_decode(&sequential, &input, 4)?;
        }
    }
    Ok(())
}

#[test]
fn parallel_prebuilt_tree_streams_and_transactional_errors() -> Result<()> {
    let input = mixed_input(327_681);
    let opts = ByteOptions::pha().with_block_size(32_768);
    let tree = EncodedBytes::encode(&input, opts.with_segment_blocks(0))?
        .tree()
        .clone();
    for bytes in [&[][..], &input[..17], &input[..]] {
        let expected = EncodedBytes::encode_with_tree(bytes, tree.clone(), opts)?.to_bytes()?;
        for workers in [0, 1, 4, usize::MAX] {
            let mut prefixed = vec![0xA5; 3];
            crate::compress_bytes_with_tree_parallel_into(
                bytes,
                &tree,
                opts,
                workers,
                &mut prefixed,
            )?;
            assert_eq!(&prefixed[..3], &[0xA5; 3]);
            assert_eq!(&prefixed[3..], expected);
            check_decode(&expected, bytes, workers)?;
        }
    }
    let narrow_tree = crate::PivcoTree::single_symbol(0);
    for opts in [opts, opts.with_block_size(32_769), opts.with_max_depth(12)] {
        let mut out = vec![0xA5; 3];
        assert!(
            crate::compress_bytes_with_tree_parallel_into(&input, &narrow_tree, opts, 4, &mut out)
                .is_err()
        );
        assert_eq!(out, [0xA5; 3]);
    }
    let mut out = vec![0xA5; 3];
    assert!(
        crate::compress_bytes_parallel_into(&input, opts.with_block_size(32_769), 4, &mut out)
            .is_err()
    );
    assert_eq!(out, [0xA5; 3]);
    Ok(())
}

#[test]
fn parallel_validates_unused_trees_in_small_and_large_catalogs() -> Result<()> {
    // Leaf-only blocks have no payload. Tree 0 is unused, and catalogs over eight
    // entries exercise validation without a shared compiled-tree cache.
    for count in [2u16, 8, 9, 70] {
        let header = crate::ContainerHeader {
            features: crate::FormatFeatures::SEGMENT_TREES,
            block_size: 17,
            len: 17 * 12 - 1,
            tree_len: 2,
        };
        let mut wire = header.to_bytes()?.to_vec();
        wire.extend_from_slice(&[0, 0]);
        wire.extend_from_slice(&(count - 1).to_le_bytes());
        let mut tree_positions = vec![crate::ContainerHeader::BYTES];
        for id in 1..count {
            wire.extend_from_slice(&2u16.to_le_bytes());
            tree_positions.push(wire.len());
            wire.extend_from_slice(&[0, id as u8]);
        }
        let mut expected = Vec::new();
        for block in 0..12 {
            let id = 1 + block % (count - 1);
            wire.extend_from_slice(&id.to_le_bytes());
            expected.extend(core::iter::repeat_n(
                id as u8,
                if block == 11 { 16 } else { 17 },
            ));
        }
        wire.extend_from_slice(&[0; 13 * 4]);
        assert_eq!(crate::decompress_bytes(&wire)?, expected);
        check_decode(&wire, &expected, 4)?;
        for position in tree_positions {
            let mut bad = wire.clone();
            bad[position] = 0xFF;
            assert!(crate::decompress_bytes_parallel(&bad, 4).is_err());
        }
    }
    Ok(())
}

#[test]
fn parallel_rejects_malformed_streams_and_preserves_output_suffix() -> Result<()> {
    let input = mixed_input(262_145);
    for input in [
        &input[..],
        &(0..262_145).map(|i| i as u8).collect::<Vec<_>>()[..],
    ] {
        let wire = crate::compress_bytes(input, ByteOptions::pha().with_block_size(8192))?;
        check_decode(&wire, input, 4)?;
        for len in [0, 1, 17, wire.len() / 2, wire.len() - 1] {
            let mut out = vec![0xA5; input.len() + 17];
            assert!(crate::decompress_bytes_parallel_into(&wire[..len], 4, &mut out).is_err());
            assert_eq!(&out[input.len()..], &[0xA5; 17]);
        }
        let mut too_short = vec![0xA5; input.len() - 1];
        assert!(crate::decompress_bytes_parallel_into(&wire, 4, &mut too_short).is_err());
        assert!(too_short.iter().all(|&x| x == 0xA5));
        let mut bad = wire;
        bad[crate::ContainerHeader::BYTES] = 0xFF;
        assert!(crate::decompress_bytes_parallel(&bad, 4).is_err());
    }
    Ok(())
}
