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

/// The parts of an [`EncodedBytes`], copied into separate buffers as a host would store them.
struct HostParts {
    len: usize,
    block_size: usize,
    trees: Vec<PivcoTree>,
    block_trees: Vec<u8>,
    offsets: Vec<u8>,
    payload: Vec<u8>,
}

impl HostParts {
    fn of(enc: &EncodedBytes) -> Self {
        Self {
            len: enc.len(),
            block_size: enc.block_size(),
            trees: enc
                .trees()
                .iter()
                .map(|t| PivcoTree::from_bytes(&t.to_bytes()))
                .collect::<Result<_>>()
                .unwrap(),
            block_trees: enc.block_trees_le().to_vec(),
            offsets: enc.block_offsets_le().to_vec(),
            payload: enc.payload().to_vec(),
        }
    }

    fn view(&self) -> Result<BytesView<'_>> {
        BytesView::try_new(
            self.len,
            self.block_size,
            &self.trees,
            &self.block_trees,
            &self.offsets,
            &self.payload,
        )
    }
}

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
                let parts = HostParts::of(&enc);
                assert_view_matches(&parts.view()?, &enc, input)?;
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
        let parts = HostParts::of(&enc);
        let view = parts.view()?;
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
fn test_view_reads_offsets_into_a_larger_payload() -> Result<()> {
    // A host may keep the payload whole and slice only the offsets: offsets that start past `0`
    // and end before the payload's end still read the right blocks.
    let input = skewed(1000, 5);
    let enc = EncodedBytes::encode(&input, ByteOptions::pha().with_block_size(64))?;
    let mut payload = vec![0xEEu8; 8];
    payload.extend_from_slice(enc.payload());
    payload.extend_from_slice(&[0xEE; 12]);
    let offsets: Vec<u8> = enc
        .block_offsets()
        .flat_map(|o| (o + 8).to_le_bytes())
        .collect();
    let view = BytesView::try_new(
        enc.len(),
        enc.block_size(),
        enc.trees(),
        enc.block_trees_le(),
        &offsets,
        &payload,
    )?;
    assert_view_matches(&view, &enc, &input)?;
    Ok(())
}

#[test]
fn test_view_rejects_malformed_parts() -> Result<()> {
    let input = skewed(100, 6);
    let enc = EncodedBytes::encode(&input, ByteOptions::pha().with_block_size(13))?;
    let p = HostParts::of(&enc);
    let nb = enc.num_blocks();
    let try_new = |len: usize, bs: usize, trees: &[PivcoTree], bt: &[u8], off: &[u8], pl: &[u8]| {
        BytesView::try_new(len, bs, trees, bt, off, pl).is_ok()
    };
    assert!(try_new(p.len, 13, &p.trees, &[], &p.offsets, &p.payload));

    // Block size out of range.
    assert!(!try_new(p.len, 0, &p.trees, &[], &p.offsets, &p.payload));
    assert!(!try_new(
        p.len,
        MAX_BYTE_BLOCK_SIZE + 1,
        &p.trees,
        &[],
        &p.offsets,
        &p.payload
    ));
    // No trees.
    assert!(!try_new(p.len, 13, &[], &[], &p.offsets, &p.payload));
    // Offset count does not match the length.
    assert!(!try_new(
        p.len + 13,
        13,
        &p.trees,
        &[],
        &p.offsets,
        &p.payload
    ));
    assert!(!try_new(
        p.len - 13,
        13,
        &p.trees,
        &[],
        &p.offsets,
        &p.payload
    ));
    assert!(!try_new(
        p.len,
        13,
        &p.trees,
        &[],
        &p.offsets[..p.offsets.len() - 4],
        &p.payload
    ));
    assert!(!try_new(
        p.len,
        13,
        &p.trees,
        &[],
        &p.offsets[..p.offsets.len() - 1],
        &p.payload
    ));
    // Last offset past the payload.
    assert!(!try_new(
        p.len,
        13,
        &p.trees,
        &[],
        &p.offsets,
        &p.payload[..p.payload.len() - 4]
    ));

    let with_offset = |i: usize, v: u32| {
        let mut off = p.offsets.clone();
        off[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        off
    };
    let second = u32::from_le_bytes(p.offsets[4..8].try_into().unwrap());
    let third = u32::from_le_bytes(p.offsets[8..12].try_into().unwrap());
    // Unaligned.
    assert!(!try_new(
        p.len,
        13,
        &p.trees,
        &[],
        &with_offset(1, second + 1),
        &p.payload
    ));
    // Not monotonic.
    assert!(!try_new(
        p.len,
        13,
        &p.trees,
        &[],
        &with_offset(1, third + 4),
        &p.payload
    ));
    // Past the payload.
    let past = u32::try_from(p.payload.len() + 4).unwrap();
    assert!(!try_new(
        p.len,
        13,
        &p.trees,
        &[],
        &with_offset(nb, past),
        &p.payload
    ));

    // Block tree indices: wrong length, or naming a missing tree.
    let ones = vec![0u8; 2 * nb];
    assert!(try_new(p.len, 13, &p.trees, &ones, &p.offsets, &p.payload));
    assert!(!try_new(
        p.len,
        13,
        &p.trees,
        &ones[2..],
        &p.offsets,
        &p.payload
    ));
    let mut missing = ones.clone();
    missing[2 * nb - 2] = 1;
    assert!(!try_new(
        p.len, 13, &p.trees, &missing, &p.offsets, &p.payload
    ));

    // An empty stream may carry no offsets, or the single sentinel.
    assert!(try_new(0, 13, &p.trees, &[], &[], &[]));
    assert!(try_new(0, 13, &p.trees, &[], &[0, 0, 0, 0], &[]));
    assert!(!try_new(
        0,
        13,
        &p.trees,
        &[],
        &[0, 0, 0, 0, 0, 0, 0, 0],
        &[]
    ));
    let empty = BytesView::try_new(0, 13, &p.trees, &[], &[], &[])?;
    assert_eq!(empty.decode()?, Vec::<u8>::new());
    assert_eq!(
        empty.evaluate_predicate(BytePredicate::Eq(1))?,
        Vec::<u8>::new()
    );

    // Corrupt payload bytes pass construction but fail the reads that decode them, cleanly.
    let mut bad_payload = p.payload.clone();
    bad_payload[..4].fill(0xFF);
    let view = BytesView::try_new(p.len, 13, &p.trees, &[], &p.offsets, &bad_payload)?;
    let _ = view.decode();
    let _ = view.get(0);
    let _ = view.evaluate_predicate(BytePredicate::Eq(b'a'));
    Ok(())
}
