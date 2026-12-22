// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use crate::cost::{Model, Op, Target};
use crate::{ByteEncoder, MAX_BYTE_BLOCK_SIZE, PivcoTree, Result, histogram};
use alloc::vec;
use alloc::vec::Vec;

const TARGETS: [Target; 3] = [Target::Neon, Target::Avx2, Target::Avx512];

#[test]
fn flat_tiles_and_tails_match_real_blocks() -> Result<()> {
    for d in 2..=7 {
        let mut wire = vec![0x10 + d];
        wire.extend(0..1u8 << d);
        let tree = PivcoTree::from_bytes(&wire)?;
        let tile = 64 * crate::vertical::rows(usize::from(d));
        for n in [1, tile - 1, tile, tile + 5, MAX_BYTE_BLOCK_SIZE] {
            let data: Vec<u8> = wire[1..].iter().copied().cycle().take(n).collect();
            let mut body = Vec::new();
            ByteEncoder::new().encode_block(&tree, &data, false, &mut Vec::new(), &mut body)?;
            for target in TARGETS {
                let c = Model::new(target).estimate(&tree, &histogram(&data), n, false)?;
                assert_eq!(c.body_bytes, body.len());
                let full: usize = c
                    .steps
                    .iter()
                    .filter(|s| matches!(s.op, Op::Vertical(_)))
                    .map(|s| s.rows)
                    .sum();
                assert_eq!(full, n / tile * tile);
                assert!(c.encode_ns() > 0. && c.decode_ns() > 0.);
            }
        }
    }
    Ok(())
}

#[test]
fn bitmap_paths_and_cache_pressure() -> Result<()> {
    let tree = PivcoTree::from_bytes(&[1, 0, 1, 0, 2])?;
    let mut model = Model::new(Target::Avx2);
    let mut counts = [0; 256];
    for (minor, expected) in [
        (0, Op::Fill),
        (10, Op::Sparse),
        (2000, Op::Rans),
        (16000, Op::Pair),
    ] {
        counts[1] = 32768 - minor;
        counts[2] = minor;
        let c = model.estimate(&tree, &counts, 32768, true)?;
        assert!(c.steps.iter().any(|s| s.op == expected && s.decode.ns > 0.));
        assert_eq!(
            c.steps.iter().any(|s| s.op == Op::Pair && s.decode.ns > 0.),
            minor >= 2000
        );
    }
    model.l1_bytes = 65536;
    let hot = model.estimate(&tree, &counts, 32768, false)?;
    model.l1_bytes = 8192;
    let cold = model.estimate(&tree, &counts, 32768, false)?;
    assert!(cold.encode_ns() > hot.encode_ns() && cold.decode_ns() > hot.decode_ns());
    assert_eq!(cold.body_bytes, hot.body_bytes);
    Ok(())
}

#[test]
fn fused_root_replaces_only_left_unpack() -> Result<()> {
    let mut wire = vec![1, 4];
    wire.extend(0..16);
    wire.push(3);
    wire.extend(16..24);
    let tree = PivcoTree::from_bytes(&wire)?;
    for target in TARGETS {
        for right in [1, 4096, 12288] {
            let mut counts = [0; 256];
            counts[0] = 16384 - right;
            counts[16] = right;
            let c = Model::new(target).estimate(&tree, &counts, 16384, false)?;
            let fused = target == Target::Avx512 && right == 4096;
            assert_eq!(c.steps.iter().any(|s| s.op == Op::Fused4), fused);
            let left = c.steps.iter().find(|s| s.op == Op::Flat(4)).unwrap();
            assert_eq!(left.decode.ns > 0., !fused);
            assert!(left.encode.ns > 0.);
            assert!(
                c.steps
                    .iter()
                    .any(|s| s.op == Op::Flat(3) && s.decode.ns > 0.)
            );
        }
    }
    Ok(())
}

#[test]
fn projected_counts_preserve_odd_splits_and_skip_empty_children() -> Result<()> {
    let tree = PivcoTree::from_bytes(&[1, 2, 1, 2, 3, 4, 2, 5, 6, 7, 8])?;
    let model = Model::new(Target::Avx2);
    for data in [&[1, 5, 1, 5, 1][..], &[6; 5], &[2; 5]] {
        let mut headers = Vec::new();
        let mut body = Vec::new();
        ByteEncoder::new().encode_block(&tree, data, false, &mut headers, &mut body)?;
        let cost = model.estimate(&tree, &histogram(data), data.len(), false)?;
        assert_eq!(
            (cost.header_bytes, cost.body_bytes),
            (headers.len(), body.len())
        );
    }
    let mut sample = [0; 256];
    sample[1] = u64::MAX;
    sample[5] = u64::MAX;
    let cost = model.estimate(&tree, &sample, 5, false)?;
    let rows: Vec<_> = cost
        .steps
        .iter()
        .filter(|s| s.op == Op::Flat(2))
        .map(|s| s.rows)
        .collect();
    assert_eq!(rows, [3, 2]);
    assert!(model.estimate(&tree, &sample, 0, false).is_err());
    assert!(
        model
            .estimate(&tree, &sample, MAX_BYTE_BLOCK_SIZE + 1, false)
            .is_err()
    );
    assert!(model.estimate(&tree, &[0; 256], 5, false).is_err());
    assert!(model.estimate(&tree, &histogram(&[0]), 5, false).is_err());
    Ok(())
}

#[test]
fn vertical_decode_reads_packed_bytes_and_writes_symbols_once() -> Result<()> {
    for d in 2..=7 {
        let mut wire = vec![0x10 + d];
        wire.extend(0..1u8 << d);
        let tree = PivcoTree::from_bytes(&wire)?;
        for target in TARGETS {
            let cost = Model::new(target).estimate(&tree, &histogram(&[0]), 512, false)?;
            let tile = cost.steps.iter().find(|s| s.op == Op::Vertical(d)).unwrap();
            assert_eq!(tile.decode.bytes, cost.body_bytes + 512);
        }
    }
    Ok(())
}

#[test]
fn neon_ranks_vertical_splits_with_equal_payloads() -> Result<()> {
    // Both children cover 16 KiB. Moving one bit to the left child
    // avoids the second table lookup needed for seven-bit symbols.
    let mut counts = [0; 256];
    counts[..16].fill(1024);
    counts[128..192].fill(256);
    let split = |left: u8, right: u8| {
        let mut wire = vec![1, 0x10 + left];
        wire.extend(0..1u8 << left);
        wire.push(0x10 + right);
        wire.extend((0..1u8 << right).map(|rank| 128 + rank));
        let tree = PivcoTree::from_bytes(&wire)?;
        Model::new(Target::Neon).estimate(&tree, &counts, 32768, false)
    };
    let wide = split(4, 7)?;
    let balanced = split(5, 6)?;
    assert_eq!(wide.bytes(), balanced.bytes());
    assert!(balanced.decode_ns() < wide.decode_ns());
    Ok(())
}

#[test]
fn detect_names_the_dispatched_backend() {
    #[cfg(target_arch = "x86_64")]
    {
        let dispatched = if crate::simd::x86::features().avx512 {
            Target::Avx512
        } else {
            Target::Avx2
        };
        assert_eq!(Target::detect(), dispatched);
        #[cfg(feature = "std")]
        {
            crate::simd::test_only::set_avx512_disabled(true);
            let forced = Target::detect();
            crate::simd::test_only::set_avx512_disabled(false);
            assert_eq!(forced, Target::Avx2);
            assert_eq!(Target::detect(), dispatched);
        }
    }
    #[cfg(target_arch = "aarch64")]
    assert_eq!(Target::detect(), Target::Neon);
}

#[test]
fn raw_block_costs_the_block_and_copy_steps() -> Result<()> {
    let tree = PivcoTree::from_histogram(&[100; 256], crate::PivcoTreeMode::Huffman, true);
    assert!(tree.is_identity_flat8);
    for n in [1, 100, 4096, MAX_BYTE_BLOCK_SIZE] {
        let data: Vec<u8> = (0..=255u8).cycle().take(n).collect();
        for target in TARGETS {
            let model = Model::new(target);
            let c = model.estimate(&tree, &histogram(&data), n, false)?;
            let steps: f64 = c
                .steps
                .iter()
                .filter(|s| matches!(s.op, Op::Block | Op::Copy))
                .map(|s| s.decode.ns)
                .sum();
            assert!(steps > 0.0);
            assert_eq!(model.raw_decode_ns(n), steps, "{target:?} {n}");
        }
    }
    Ok(())
}
