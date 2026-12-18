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
fn portable_cost_averages_backend_paths_and_counts_bytes_once() -> Result<()> {
    // Only AVX-512 fuses this four-bit left child into the root merge.
    let mut wire = vec![1, 4];
    wire.extend(0..16);
    wire.push(3);
    wire.extend(16..24);
    let tree = PivcoTree::from_bytes(&wire)?;
    let counts = histogram(&[0, 1, 2, 16]);
    for pha in [false, true] {
        let cost = crate::cost::estimate_portable(&tree, &counts, 32768, pha)?;
        let (mut enc, mut dec) = (0.0, 0.0);
        for target in TARGETS {
            let single = Model::new(target).estimate(&tree, &counts, 32768, pha)?;
            assert_eq!(single.bytes(), cost.bytes);
            enc += single.encode_ns();
            dec += single.decode_ns();
        }
        assert!((cost.encode_ns - enc / 3.0).abs() < 1e-9);
        assert!((cost.decode_ns - dec / 3.0).abs() < 1e-9);
    }
    assert!(crate::cost::estimate_portable(&tree, &counts, 0, false).is_err());
    Ok(())
}

#[test]
fn calibration_only_changes_selected_times_on_its_target() -> Result<()> {
    use crate::cost::{Calibration, OpScale};
    let tree = PivcoTree::from_bytes(&[2, 0, 1, 2, 3])?;
    let counts = histogram(&[0, 1, 2, 3]);
    let model = Model::new(Target::Neon);
    let standard = model.estimate(&tree, &counts, 8192, false)?;
    let calibrated = |target, decode| {
        model.estimate_with(
            &tree,
            &counts,
            8192,
            false,
            &Calibration {
                target,
                scales: &[OpScale {
                    op: Op::Flat(2),
                    encode: 1.0,
                    decode,
                }],
            },
        )
    };
    let custom = calibrated(Target::Neon, 0.5)?;
    assert_eq!(custom.bytes(), standard.bytes());
    assert!((custom.encode_ns() - standard.encode_ns()).abs() < 1e-9);
    let flat = standard.steps.iter().find(|s| s.op == Op::Flat(2)).unwrap();
    assert!((standard.decode_ns() - custom.decode_ns() - flat.decode.ns / 2.0).abs() < 1e-9);
    assert!(calibrated(Target::Avx2, 0.5).is_err());
    for invalid in [0.0, -1.0, f64::INFINITY, f64::NAN, f64::MAX] {
        assert!(calibrated(Target::Neon, invalid).is_err());
    }
    Ok(())
}
