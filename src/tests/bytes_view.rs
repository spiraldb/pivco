// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! [`BytesView`] over host-owned parts reads exactly as the [`EncodedBytes`] they came from.

use alloc::vec;
use alloc::vec::Vec;

use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::ByteDecoder;
use crate::ByteOptions;
use crate::BytePredicate;
use crate::BytesView;
use crate::DEFAULT_BYTE_BLOCK_SIZE;
use crate::DecodeWorkspace;
use crate::EncodedBytes;
use crate::JointEffort;
use crate::MAX_BYTE_BLOCK_SIZE;
use crate::PivcoTree;
use crate::Result;
use crate::ShallowDepth;

fn skewed(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..len)
        .map(|_| match rng.random_range(0..100u32) {
            0..70 => b'a',
            70..90 => b'b',
            90..97 => rng.random_range(b'0'..=b'9'),
            _ => rng.random::<u8>(),
        })
        .collect()
}

/// Segments with unrelated distributions, so a segmented encode picks several trees.
fn segmented(block_size: usize) -> Vec<u8> {
    let mut rng = StdRng::seed_from_u64(0x7669_6577);
    let seg = 4 * block_size;
    let mut input = Vec::new();
    input.extend((0..seg).map(|_| b"etaoin shrdlu"[rng.random_range(0..13)]));
    input.extend(core::iter::repeat_n(7u8, seg));
    input.extend((0..seg).map(|_| rng.random::<u8>()));
    input.extend((0..seg).map(|_| b'0' + rng.random_range(0..10u8)));
    input.extend((0..seg + 333).map(|_| b"etaoin shrdlu"[rng.random_range(0..13)]));
    input
}

fn naive_predicate(input: &[u8], pred: BytePredicate) -> Vec<u8> {
    let mut out = vec![0u8; input.len().div_ceil(8)];
    for (i, &b) in input.iter().enumerate() {
        let hit = match pred {
            BytePredicate::Eq(v) => b == v,
            BytePredicate::NotEq(v) => b != v,
            BytePredicate::Lt(v) => b < v,
            BytePredicate::Lte(v) => b <= v,
            BytePredicate::Gt(v) => b > v,
            BytePredicate::Gte(v) => b >= v,
        };
        out[i / 8] |= u8::from(hit) << (i % 8);
    }
    out
}

fn predicates(ordered: bool) -> Vec<BytePredicate> {
    let mut preds = vec![
        BytePredicate::Eq(b'a'),
        BytePredicate::Eq(0xFE),
        BytePredicate::NotEq(b'b'),
        BytePredicate::NotEq(0xFE),
    ];
    if ordered {
        for v in [0, b'0', b'5', b'a', b'b', 0xFF] {
            preds.extend([
                BytePredicate::Lt(v),
                BytePredicate::Lte(v),
                BytePredicate::Gt(v),
                BytePredicate::Gte(v),
            ]);
        }
    }
    preds
}

/// Checks every read of `view` against `input` and against `enc`.
fn assert_view_matches(view: &BytesView<'_>, enc: &EncodedBytes, input: &[u8]) -> Result<()> {
    assert_eq!(view.len(), input.len());
    assert_eq!(view.is_empty(), input.is_empty());
    assert_eq!(view.block_size(), enc.block_size());
    assert_eq!(view.num_blocks(), enc.num_blocks());
    for b in 0..view.num_blocks() {
        assert_eq!(view.block_tree(b), enc.block_tree(b), "block {b} tree");
        let expected = enc.as_view().block(b);
        let data = view.block(b);
        assert_eq!(data.headers, expected.headers, "block {b} headers");
        assert_eq!(data.body, expected.body, "block {b} body");
        assert_eq!(view.block_is_raw(b), enc.as_view().block_is_raw(b));
    }

    assert_eq!(view.decode()?, input);
    let mut out = vec![0xA5u8; input.len()];
    view.decode_into(&mut out)?;
    assert_eq!(out, input);
    assert!(view.decode_into(&mut vec![0u8; input.len() + 1]).is_err());

    let step = (input.len() / 509).max(1);
    for i in (0..input.len())
        .step_by(step)
        .chain(input.len().checked_sub(1))
    {
        assert_eq!(view.get(i)?, input[i], "index {i}");
        assert_eq!(view.get(i)?, enc.get(i)?, "index {i}");
    }
    assert!(view.get(input.len()).is_err());

    let n = input.len();
    let bs = view.block_size();
    let mut decoder = ByteDecoder::new();
    for (start, end) in [
        (0, 0),
        (0, n.min(1)),
        (n / 3, n / 2),
        (bs.min(n), (3 * bs + 1).min(n)),
        (bs.saturating_sub(1).min(n), (bs + 1).min(n)),
        (n.saturating_sub(5), n),
        (0, n),
    ] {
        assert_eq!(view.decode_range(start, end)?, input[start..end]);
        assert_eq!(
            view.decode_range(start, end)?,
            enc.decode_range(start, end)?
        );
        out.fill(0x5A);
        view.decode_range_into(start, end, &mut decoder, &mut out)?;
        assert_eq!(out[..end - start], input[start..end], "{start}..{end}");
    }
    assert!(view.decode_range(0, n + 1).is_err());

    let ordered = view.trees().iter().all(PivcoTree::is_order_preserving);
    let mut ws = DecodeWorkspace::empty();
    let mut reused = vec![0u8; n.div_ceil(8) + 2];
    for pred in predicates(ordered) {
        let bits = view.evaluate_predicate(pred)?;
        assert_eq!(bits, naive_predicate(input, pred), "{pred:?}");
        assert_eq!(bits, enc.evaluate_predicate(pred)?, "{pred:?}");
        reused.fill(0xA5);
        view.evaluate_predicate_into(pred, &mut ws, &mut reused)?;
        assert_eq!(reused[..bits.len()], bits, "{pred:?} into");
    }
    if !ordered {
        assert!(view.evaluate_predicate(BytePredicate::Lt(b'b')).is_err());
    }
    Ok(())
}

#[test]
fn test_view_from_parts_matches_encoded_bytes() -> Result<()> {
    let modes = [
        ByteOptions::ph(),
        ByteOptions::pha(),
        ByteOptions::op_ph(),
        ByteOptions::op_pha(),
    ];
    let inputs: Vec<Vec<u8>> = vec![
        Vec::new(),
        vec![42],
        vec![9; 100],
        skewed(1, 1),
        skewed(13 * 7 + 3, 2),
        skewed(5000, 3),
        (0..=255u8).cycle().take(3 * 256 + 17).collect(),
        skewed(DEFAULT_BYTE_BLOCK_SIZE + 77, 4),
    ];
    for opts in modes {
        for block_size in [7, 13, 0] {
            let opts = opts.with_block_size(block_size);
            for input in &inputs {
                let enc = EncodedBytes::encode(input, opts)?;
                let parts = enc.clone().into_parts();
                assert_view_matches(&parts.try_view()?, &enc, input)?;
                assert_view_matches(&enc.as_view(), &enc, input)?;

                let container = enc.to_bytes()?;
                let mut trees = Vec::new();
                let parsed = BytesView::parse(&container, &mut trees)?;
                assert_view_matches(&parsed, &enc, input)?;
            }
        }
    }
    Ok(())
}

#[test]
fn shallow_decode_into_exact_output() -> Result<()> {
    let block = MAX_BYTE_BLOCK_SIZE;
    let opts = ByteOptions::ph()
        .with_block_size(block)
        .with_segment_blocks(0)
        .with_joint_effort(JointEffort::Shallow(ShallowDepth::D3));
    // Single leaf, leaf pair, flat root, and a tree that needs a merge.
    for alphabet in [
        &[7u8][..],
        &[7, 23],
        &[1, 7, 23, 42],
        &[1, 1, 1, 1, 7, 23, 42, 97],
    ] {
        for len in [block, block + 1, 2 * block - 1, 2 * block] {
            let input: Vec<_> = alphabet.iter().copied().cycle().take(len).collect();
            let encoded = EncodedBytes::encode(&input, opts)?;
            let mut out = vec![0xFF; len];
            encoded.as_view().decode_into(&mut out)?;
            assert_eq!(out, input);
        }
    }
    Ok(())
}

#[test]
fn test_view_over_segmented_trees() -> Result<()> {
    let block_size = 1024;
    let input = segmented(block_size);
    for opts in [
        ByteOptions::ph(),
        ByteOptions::pha(),
        ByteOptions::op_ph(),
        ByteOptions::op_pha(),
    ] {
        let opts = opts.with_block_size(block_size).with_segment_blocks(4);
        let enc = EncodedBytes::encode(&input, opts)?;
        assert!(enc.trees().len() > 1, "{} trees", enc.trees().len());
        assert_eq!(enc.block_trees_le().len(), 2 * enc.num_blocks());
        let parts = enc.clone().into_parts();
        let view = parts.try_view()?;
        assert_view_matches(&view, &enc, &input)?;

        // Every run of blocks reads as the matching byte range.
        let nb = view.num_blocks();
        for (lo, hi) in [(0, 0), (0, 1), (3, 9), (5, nb), (nb - 1, nb), (0, nb)] {
            let sub = view.slice_blocks(lo..hi)?;
            let start = lo * block_size;
            let end = (hi * block_size).min(input.len());
            let want = &input[start..end.max(start)];
            assert_eq!(sub.len(), want.len());
            assert_eq!(sub.num_blocks(), hi - lo);
            assert_eq!(sub.decode()?, want);
            for (i, &b) in want.iter().enumerate().step_by(61) {
                assert_eq!(sub.get(i)?, b);
            }
            let ordered = sub.trees().iter().all(PivcoTree::is_order_preserving);
            for pred in predicates(ordered) {
                assert_eq!(sub.evaluate_predicate(pred)?, naive_predicate(want, pred));
            }
        }
        assert!(view.slice_blocks(0..nb + 1).is_err());
        assert!(view.slice_blocks(nb..nb - 1).is_err());
    }
    Ok(())
}

#[test]
fn moving_parts_and_slicing_views_preserves_allocations() -> Result<()> {
    let input = b"ab".repeat(48);
    let enc = EncodedBytes::encode(&input, ByteOptions::ph().with_block_size(32))?;
    let ptrs = (
        enc.trees().as_ptr(),
        enc.block_offsets_le().as_ptr(),
        enc.headers().as_ptr(),
        enc.bodies().as_ptr(),
    );
    let parts = enc.into_parts();
    let view = parts.try_view()?;
    assert_eq!(
        ptrs,
        (
            view.trees().as_ptr(),
            view.block_offsets_le().as_ptr(),
            view.headers().as_ptr(),
            view.bodies().as_ptr()
        )
    );
    let tail = view.slice_blocks(1..3)?;
    assert!(core::ptr::eq(
        tail.block_offsets_le(),
        &raw const parts.offsets[8..]
    ));
    assert!(core::ptr::eq(
        tail.block(0).headers,
        &raw const parts.headers[1..2]
    ));
    assert!(core::ptr::eq(
        tail.block(0).body,
        &raw const parts.bodies[4..8]
    ));
    let mut out = [0; 64];
    let mut ws = DecodeWorkspace::empty();
    tail.decode_into_with_workspace(&mut ws, &mut out)?;
    assert_eq!(out, input[32..]);
    let opts = ByteOptions::ph().with_block_size(32);
    let next = EncodedBytes::encode_in(&input[..64], opts, parts)?;
    assert_eq!(next.block_offsets_le().as_ptr(), ptrs.1);
    assert_eq!(next.headers().as_ptr(), ptrs.2);
    assert_eq!(next.bodies().as_ptr(), ptrs.3);
    next.as_view()
        .decode_into_with_workspace(&mut ws, &mut out)?;
    assert_eq!(out, input[..64]);
    let empty = EncodedBytes::encode_in(&[], opts, next.into_parts())?;
    assert_eq!(empty.bodies(), []);
    assert_eq!(empty.headers(), []);
    assert_eq!(empty.block_offsets_le(), []);
    Ok(())
}

#[test]
fn separate_buffers_allow_independent_origins_and_alignment() -> Result<()> {
    let input = skewed(1000, 5);
    let enc = EncodedBytes::encode(&input, ByteOptions::pha().with_block_size(64))?;
    let mut headers = vec![0xee; 3];
    headers.extend_from_slice(enc.headers());
    headers.extend_from_slice(&[0xee; 2]);
    let mut bodies = vec![0xee; 9];
    bodies.extend_from_slice(enc.bodies());
    bodies.extend_from_slice(&[0xee; 12]);
    let mut offsets = vec![0xee];
    offsets.extend(
        enc.block_offsets()
            .flat_map(|(h, b)| [h + 3, b + 8])
            .flat_map(u32::to_le_bytes),
    );
    let view = BytesView::try_new(
        enc.len(),
        enc.block_size(),
        enc.trees(),
        enc.block_trees_le(),
        &offsets[1..],
        &headers,
        &bodies[1..],
    )?;
    assert_view_matches(&view, &enc, &input)?;
    Ok(())
}

#[test]
fn raw_leaf_pairs_preserve_block_boundaries() -> Result<()> {
    let opts = ByteOptions::ph().with_block_size(128);
    let input: Vec<_> = (0..544).map(|i| if i % 7 < 3 { 17 } else { 231 }).collect();
    let enc = EncodedBytes::encode(&input, opts)?;
    assert_eq!(enc.headers(), &[0; 5]);
    assert_eq!(enc.block_trees_le(), []);
    super::with_each_simd_level(|| {
        let view = enc.as_view();
        assert_eq!(view.decode()?, input);
        assert_eq!(view.slice_blocks(1..5)?.decode()?, input[128..]);
        assert_eq!(view.slice_blocks(1..4)?.decode()?, input[128..512]);
        Ok(())
    })?;

    // Keep the aggregate byte count and all markers intact while moving
    // an interior boundary. Both malformed blocks must stay detectable.
    let mut parts = enc.into_parts();
    parts.offsets[20..24].copy_from_slice(&28u32.to_le_bytes());
    assert!(parts.try_view()?.decode().is_err());
    parts.offsets[20..24].copy_from_slice(&32u32.to_le_bytes());
    parts.headers[2] = 1;
    assert!(parts.try_view()?.decode().is_err());
    Ok(())
}

#[test]
fn test_view_rejects_malformed_parts() -> Result<()> {
    // Each block contributes one header and four body bytes.
    let input = b"ab".repeat(52);
    let enc = EncodedBytes::encode(&input, ByteOptions::ph().with_block_size(13))?;
    let p = enc.clone().into_parts();
    let nb = enc.num_blocks();
    let valid = |len, bs, trees: &[PivcoTree], bt: &[u8], off: &[u8], pl: &[u8]| {
        BytesView::try_new(len, bs, trees, bt, off, &p.headers, pl).is_ok()
    };
    assert!(p.try_view().is_ok());
    for (len, size) in [
        (p.len, 0),
        (p.len, MAX_BYTE_BLOCK_SIZE + 1),
        (p.len + 13, 13),
        (p.len - 13, 13),
    ] {
        assert!(!valid(len, size, &p.trees, &[], &p.offsets, &p.bodies));
    }
    assert!(!valid(p.len, 13, &[], &[], &p.offsets, &p.bodies));
    let valid_parts = |bt: &[u8], off: &[u8], pl: &[u8]| valid(p.len, 13, &p.trees, bt, off, pl);
    for cut in [1, 4, 8] {
        assert!(!valid_parts(
            &[],
            &p.offsets[..p.offsets.len() - cut],
            &p.bodies
        ));
    }
    assert!(!valid_parts(
        &[],
        &p.offsets,
        &p.bodies[..p.bodies.len() - 4]
    ));

    // Corrupt one side of the directory at a time.
    let offsets: Vec<_> = enc.block_offsets().collect();
    assert_eq!(&offsets[..3], &[(0, 0), (1, 4), (2, 8)]);
    for (i, header, body) in [
        (0, 0, 1),   // misaligned first body in a borrowed directory
        (0, 9, 0),   // first header past end
        (1, 3, 4),   // descending headers
        (1, 1, 5),   // unaligned body
        (1, 1, 12),  // descending bodies
        (nb, 8, 36), // body past end
        (nb, 9, 32), // header past end
    ] {
        let mut bad = offsets.clone();
        bad[i] = (header, body);
        let bytes: Vec<_> = bad
            .iter()
            .flat_map(|&(h, b)| [h, b])
            .flat_map(u32::to_le_bytes)
            .collect();
        assert!(
            !valid_parts(&[], &bytes, &p.bodies),
            "entry {i} ({header}, {body})"
        );
    }

    // Wrong number of tree indices or reference to a missing tree.
    let mut indices = vec![0u8; 2 * nb];
    assert!(valid_parts(&indices, &p.offsets, &p.bodies));
    assert!(!valid_parts(&indices[2..], &p.offsets, &p.bodies));
    indices[2 * nb - 2] = 1;
    assert!(!valid_parts(&indices, &p.offsets, &p.bodies));

    // An empty stream may carry no offsets or one complete sentinel.
    assert!(valid(0, 13, &p.trees, &[], &[], &[]));
    assert!(valid(0, 13, &p.trees, &[], &[0; 8], &[]));
    assert!(!valid(0, 13, &p.trees, &[], &[0; 4], &[]));
    assert!(!valid(0, 13, &p.trees, &[], &[0; 16], &[]));
    for pair in [[4u32, 1], [9, 0], [4, 8]] {
        let sentinel = pair.map(u32::to_le_bytes);
        assert!(!valid(
            0,
            13,
            &p.trees,
            &[],
            sentinel.as_flattened(),
            &[0; 4]
        ));
    }
    let empty = BytesView::try_new(0, 13, &p.trees, &[], &[], &[], &[])?;
    assert_eq!(empty.decode()?, Vec::<u8>::new());
    assert_eq!(
        empty.evaluate_predicate(BytePredicate::Eq(1))?,
        Vec::<u8>::new()
    );

    // Corrupt payload bytes pass construction but fail the reads that decode them, cleanly.
    let mut bad_headers = p.headers.clone();
    bad_headers[0] = 0xff; // Reserved bitmap marker.
    let view = BytesView::try_new(
        p.len,
        13,
        &p.trees,
        &[],
        &p.offsets,
        &bad_headers,
        &p.bodies,
    )?;
    assert!(view.decode().is_err());
    assert!(view.get(0).is_err());
    assert!(view.evaluate_predicate(BytePredicate::Eq(b'a')).is_err());
    Ok(())
}

#[test]
fn parsed_tail_slices_keep_absolute_offsets() -> Result<()> {
    let opts = ByteOptions::op_pha()
        .with_block_size(1024)
        .with_segment_blocks(4);
    for input in [vec![7; 2049], b"abcd".repeat(520), segmented(1024)] {
        let encoded = EncodedBytes::encode(&input, opts)?;
        let wire = encoded.to_bytes()?;
        assert_eq!(EncodedBytes::from_bytes(&wire)?, encoded);
        assert_eq!(crate::decompress_bytes(&wire)?, input);
        assert_eq!(wire[16], u8::from(encoded.trees().len() > 1));
        let parts = encoded.clone().into_parts();
        assert_view_matches(&parts.try_view()?, &encoded, &input)?;
        let mut trees = Vec::new();
        let parsed = BytesView::parse(&wire, &mut trees)?;
        let tail = parsed.slice_blocks(1..parsed.num_blocks())?;
        assert_eq!(tail.decode()?, input[1024..]);
        assert_eq!(tail.get(0)?, input[1024]);
        assert_eq!(
            tail.evaluate_predicate(BytePredicate::Eq(7))?,
            naive_predicate(&input[1024..], BytePredicate::Eq(7))
        );
    }
    Ok(())
}

#[test]
fn paired_directory_and_raw_flag() -> Result<()> {
    let opts = ByteOptions::ph().with_block_size(32).with_segment_blocks(0);
    let tree = PivcoTree::from_bytes(&[1, 0, b'a', 0, b'b'])?;
    let encoded = EncodedBytes::encode_with_tree(&b"ab".repeat(32), tree.clone(), opts)?;
    let wire = encoded.to_bytes()?;
    assert_eq!(wire[16], 0);
    assert_eq!(
        &wire[32..56],
        [0u32, 0, 1, 4, 2, 8].map(u32::to_le_bytes).as_flattened()
    );
    assert_eq!(&wire[56..64], &[0xaa; 8]);
    assert_eq!(&wire[64..], &[0; 2]);
    let second = encoded.as_view().block(1);
    assert_eq!(second.headers, [0]);
    assert_eq!(second.body, [0xaa; 4]);
    for n in 0..wire.len() {
        assert!(EncodedBytes::from_bytes(&wire[..n]).is_err());
    }
    let mut trailing = wire.clone();
    trailing.push(0);
    assert!(EncodedBytes::from_bytes(&trailing).is_err());
    for (i, value) in [
        (32, 1),    // first header starts past zero
        (36, 4),    // first body starts past zero
        (39, 0x80), // first body offset carries a raw flag
        (40, 3),    // descending headers
        (44, 7),    // unaligned body
        (48, 1),    // final header ends early
        (48, 3),    // sentinel extends past the payload
        (52, 4),    // final body ends early
    ] {
        let mut bad = wire.clone();
        bad[i] = value;
        assert!(EncodedBytes::from_bytes(&bad).is_err(), "byte {i}");
    }
    // The last two bytes bypass compression. The raw flag lives on the ending body offset.
    let input = b"ab".repeat(17);
    let mixed = EncodedBytes::encode_with_tree(&input, tree, opts)?;
    let view = mixed.as_view();
    assert!(!view.block_is_raw(0));
    assert!(view.block_is_raw(1));
    assert_eq!(view.block(1).headers, b"");
    assert_eq!(view.block(1).body, b"ab\0\0");
    assert_eq!(mixed.block_offsets().last(), Some((1, 0x8000_0008)));
    assert_eq!(mixed.decode()?, input);
    let wire = mixed.to_bytes()?;
    for (i, value) in [(40, 0), (44, 8), (wire.len() - 2, 1)] {
        let mut bad = wire.clone();
        bad[i] = value;
        assert!(
            EncodedBytes::from_bytes(&bad).is_err(),
            "raw block byte {i}"
        );
    }
    Ok(())
}
