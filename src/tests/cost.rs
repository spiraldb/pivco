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

const ALL_OPS: [Op; 26] = [
    Op::Block,
    Op::Node,
    Op::Copy,
    Op::Fill,
    Op::Map,
    Op::Pair,
    Op::OneVector,
    Op::TwoVectors,
    Op::SparseMerge,
    Op::RawBitmap,
    Op::Sparse,
    Op::Rans,
    Op::Flat(2),
    Op::Flat(3),
    Op::Flat(4),
    Op::Flat(5),
    Op::Flat(6),
    Op::Flat(7),
    Op::Vertical(2),
    Op::Vertical(3),
    Op::Vertical(4),
    Op::Vertical(5),
    Op::Vertical(6),
    Op::Vertical(7),
    Op::Fused4,
    Op::Tail,
];

// Trees and blocks that reach most operations, including the AVX-512 fused root.
type Case = (PivcoTree, [u64; 256], usize, bool);

fn scaled_cases() -> Result<Vec<Case>> {
    let mut fused = vec![1, 4];
    fused.extend(0..16);
    fused.push(3);
    fused.extend(16..24);
    let mut skewed: Vec<u8> = (0..20000u32).map(|i| (i % 97 % 13) as u8).collect();
    skewed.extend((0..12000u32).map(|i| (i * 7 % 251) as u8));
    let mut cases = vec![
        (
            PivcoTree::from_bytes(&fused)?,
            histogram(&[0, 1, 2, 16]),
            32768,
            false,
        ),
        (
            PivcoTree::from_bytes(&[2, 0, 1, 2, 3])?,
            histogram(&[0, 1, 2, 3]),
            8195,
            false,
        ),
    ];
    for (flag, widths) in [(0, 2..=8), (0x10, 2..=7)] {
        for d in widths {
            let mut wire = vec![flag + d];
            wire.extend((0..1u16 << d).map(|s| s as u8));
            cases.push((
                PivcoTree::from_bytes(&wire)?,
                histogram(&wire[1..]),
                4099,
                false,
            ));
        }
    }
    for pha in [false, true] {
        for len in [999, skewed.len()] {
            let data = &skewed[..len];
            let tree = ByteEncoder::fit_tree(data, crate::ByteOptions::pha(), false)?;
            cases.push((tree, histogram(data), len, pha));
        }
    }
    // A one-vector root whose kept child is small enough for a sparse merge.
    let mut counts = [0; 256];
    counts[..3].copy_from_slice(&[32468, 200, 100]);
    let tree = PivcoTree::from_bytes(&[1, 0, 0, 1, 0, 1, 0, 2])?;
    cases.push((tree, counts, 32768, false));
    let tree = PivcoTree::from_bytes(&[1, 0, 1, 0, 2])?;
    for minor in [0, 10, 2000, 16000] {
        let mut counts = [0; 256];
        counts[1] = 32768 - minor;
        counts[2] = minor;
        cases.push((tree.clone(), counts, 32768, true));
    }
    Ok(cases)
}

#[test]
fn identity_scales_keep_every_step_bit_identical() -> Result<()> {
    let ones: Vec<_> = ALL_OPS
        .iter()
        .map(|&op| crate::cost::OpScale {
            op,
            encode: 1.0,
            decode: 1.0,
        })
        .collect();
    for (tree, counts, rows, pha) in scaled_cases()? {
        for target in TARGETS {
            let base = Model::new(target).estimate(&tree, &counts, rows, pha)?;
            for scales in [&[][..], &ones] {
                let model = Model::new(target).with_scales(scales)?;
                let cost = model.estimate(&tree, &counts, rows, pha)?;
                assert_eq!(cost.bytes(), base.bytes());
                assert_eq!(cost.steps.len(), base.steps.len());
                for (a, b) in cost.steps.iter().zip(&base.steps) {
                    assert_eq!((a.node, a.op, a.rows), (b.node, b.op, b.rows));
                    assert_eq!(a.encode.ns.to_bits(), b.encode.ns.to_bits());
                    assert_eq!(a.decode.ns.to_bits(), b.decode.ns.to_bits());
                }
            }
        }
    }
    Ok(())
}

#[test]
fn a_scale_multiplies_only_its_operation() -> Result<()> {
    let mut reached = Vec::new();
    for (tree, counts, rows, pha) in scaled_cases()? {
        for target in TARGETS {
            let model = Model::new(target);
            let base = model.estimate(&tree, &counts, rows, pha)?;
            for op in ALL_OPS {
                let scaled = model.with_scales(&[crate::cost::OpScale {
                    op,
                    encode: 3.0,
                    decode: 0.25,
                }])?;
                let cost = scaled.estimate(&tree, &counts, rows, pha)?;
                assert_eq!(cost.bytes(), base.bytes());
                for (a, b) in cost.steps.iter().zip(&base.steps) {
                    let (enc, dec) = if b.op == op { (3.0, 0.25) } else { (1.0, 1.0) };
                    assert_eq!(a.encode.ns.to_bits(), (b.encode.ns * enc).to_bits());
                    assert_eq!(a.decode.ns.to_bits(), (b.decode.ns * dec).to_bits());
                    assert_eq!(a.encode.instructions, b.encode.instructions);
                    assert_eq!(a.decode.outside_l1, b.decode.outside_l1);
                }
                if base.steps.iter().any(|s| s.op == op) && !reached.contains(&op) {
                    reached.push(op);
                }
            }
        }
    }
    for op in ALL_OPS {
        assert!(reached.contains(&op), "{op:?} not reached");
    }
    Ok(())
}

#[test]
fn invalid_scales_are_rejected() {
    use crate::cost::OpScale;
    let model = Model::new(Target::Neon);
    let scale = |op, encode, decode| [OpScale { op, encode, decode }];
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN, f64::MAX, 1e-9, 1025.0] {
        assert!(model.with_scales(&scale(Op::Flat(2), bad, 1.0)).is_err());
        assert!(model.with_scales(&scale(Op::Flat(2), 1.0, bad)).is_err());
    }
    for edge in [1.0 / OpScale::MAX, OpScale::MAX] {
        assert!(model.with_scales(&scale(Op::Rans, edge, edge)).is_ok());
    }
    for op in [
        Op::Flat(0),
        Op::Flat(1),
        Op::Flat(8),
        Op::Vertical(1),
        Op::Vertical(9),
    ] {
        assert!(model.with_scales(&scale(op, 1.0, 1.0)).is_err());
    }
    let twice = [scale(Op::Fill, 1.0, 2.0)[0], scale(Op::Fill, 2.0, 1.0)[0]];
    assert!(model.with_scales(&twice).is_err());
    // Distinct widths are distinct operations.
    let widths = [
        scale(Op::Flat(2), 1.0, 2.0)[0],
        scale(Op::Flat(3), 1.0, 2.0)[0],
    ];
    assert!(model.with_scales(&widths).is_ok());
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

#[test]
fn sparse_leaf_costs_follow_direct_decode() -> Result<()> {
    let tree = PivcoTree::from_bytes(&[1, 0, 0, 1, 0, 1, 0, 2])?;
    for target in TARGETS {
        for (kept, op) in [(32, Op::Fill), (32736, Op::Copy)] {
            let mut counts = [0; 256];
            counts[..3].copy_from_slice(&[32768 - kept, kept / 2, kept / 2]);
            let cost = Model::new(target).estimate(&tree, &counts, 32768, true)?;
            let root_decodes = |op| {
                cost.steps
                    .iter()
                    .any(|s| s.node == 0 && s.op == op && s.decode.ns > 0.)
            };
            assert!(root_decodes(Op::Sparse) && root_decodes(op));
            assert!(!root_decodes(Op::OneVector) && !root_decodes(Op::SparseMerge));
            assert!(
                cost.steps
                    .iter()
                    .any(|s| s.op == Op::OneVector && s.encode.ns > 0.)
            );
        }
    }
    Ok(())
}

#[test]
fn neon_sparse_copy_prices_the_child_offset() -> Result<()> {
    let tree = PivcoTree::from_bytes(&[1, 0, 0, 1, 0, 1, 0, 2])?;
    let copy_ns = |minor: u64| -> Result<f64> {
        let mut counts = [0; 256];
        counts[..3].copy_from_slice(&[minor, 16384, 16384 - minor]);
        let cost = Model::new(Target::Neon).estimate(&tree, &counts, 32768, true)?;
        let copy = cost
            .steps
            .iter()
            .find(|s| s.node == 0 && s.op == Op::Copy)
            .unwrap();
        Ok(copy.decode.ns)
    };
    // Both shifts move nearly the same number of bytes.
    assert!(copy_ns(5)? > copy_ns(4)?);
    Ok(())
}
