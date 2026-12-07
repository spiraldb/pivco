// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Hegel property-based test suite for `pivco`'s byte and integer codecs, zero-copy views,
//! predicate pushdown, layout inspector, and malformed-input resilience.
//!
//! Test case count defaults to `30` for fast local/PR runs and can be raised via
//! `HEGEL_TEST_CASES` (e.g. `HEGEL_TEST_CASES=500` in nightly Miri/ASan CI).

#![expect(clippy::tests_outside_test_module, reason = "integration test crate")]

use std::mem::MaybeUninit;

use hegel::Settings;
use hegel::TestCase;
use hegel::generators as gs;
use pivco::BlockReader;
use pivco::ByteDecoder;
use pivco::ByteOptions;
use pivco::BytePredicate;
use pivco::BytesView;
use pivco::DecodeWorkspace;
use pivco::HistogramSampling;
use pivco::IntTree;
use pivco::JointEffort;
use pivco::PivcoOptions;
use pivco::PivcoTree;
use pivco::PivcoTreeMode;
use pivco::RankPredicate;
use pivco::ShallowDepth;
use pivco::Validity;
use pivco::compress_bytes;
use pivco::decompress_bytes;
use pivco::decompressed_len;
use pivco::encode_primitive_slice;
use pivco::inspect;
use pivco::pow2_sym_and_ebits;
use pivco::validate_block_headers;

/// Default property-test case count when `HEGEL_TEST_CASES` is unset.
const DEFAULT_TEST_CASES: u64 = 30;

fn prop_settings() -> Settings {
    let cases = std::env::var("HEGEL_TEST_CASES")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_TEST_CASES);
    Settings::new().test_cases(cases)
}

/// Tiny deterministic PRNG (`splitmix64`) used to expand compact Hegel specs into multi-block
/// byte/integer streams without exhausting Hegel's choice buffer.
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }

    fn range_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

fn draw_byte_options(tc: &TestCase) -> ByteOptions {
    let mode_idx = tc.draw(gs::integers::<u8>().min_value(0).max_value(11));
    let mut opts = match mode_idx {
        0 => ByteOptions::ph(),
        1 => ByteOptions::pha(),
        2 => ByteOptions::pha().with_joint_effort(JointEffort::Auto),
        3 => ByteOptions::pha().with_joint_effort(JointEffort::Exact),
        4 => ByteOptions::op_ph(),
        5 => ByteOptions::pha().with_joint_effort(JointEffort::Fast),
        6 => ByteOptions::pha().with_joint_effort(JointEffort::FastDecode),
        7 => ByteOptions::op_pha(),
        8 => ByteOptions::pha().with_joint_effort(JointEffort::Shallow(ShallowDepth::D0)),
        9 => ByteOptions::pha().with_joint_effort(JointEffort::Shallow(ShallowDepth::D1)),
        10 => ByteOptions::pha().with_joint_effort(JointEffort::Shallow(ShallowDepth::D2)),
        _ => ByteOptions::pha().with_joint_effort(JointEffort::Shallow(ShallowDepth::D3)),
    };
    let block_size = tc.draw(gs::integers::<usize>().min_value(64).max_value(16_384));
    let allow_flat = tc.draw(gs::booleans());
    let segment_blocks = tc.draw(gs::sampled_from(&[0usize, 1, 2, 4][..]));
    opts = opts
        .with_block_size(block_size)
        .with_allow_flat(allow_flat)
        .with_segment_blocks(segment_blocks)
        .with_adaptive_block_size(tc.draw(gs::booleans()));
    opts = match tc.draw(gs::integers::<u8>().min_value(0).max_value(4)) {
        0 => opts,
        1 => opts.with_histogram_sampling(HistogramSampling::Conservative),
        2 => opts.with_histogram_sampling(HistogramSampling::Balanced),
        3 => opts.with_histogram_sampling(HistogramSampling::Fast),
        _ => opts.with_sampled_histograms(true),
    };
    opts
}

fn draw_byte_input(tc: &TestCase) -> Vec<u8> {
    let kind = tc.draw(gs::integers::<u8>().min_value(0).max_value(4));
    match kind {
        // Short arbitrary bytes (directly shrinkable by Hegel).
        0 => tc.draw(gs::binary().max_size(512)),
        // Constant run (exercises SingleLeaf / constant bitmaps / multi-block).
        1 => {
            let len = tc.draw(gs::integers::<usize>().min_value(0).max_value(40_000));
            let val = tc.draw(gs::integers::<u8>());
            vec![val; len]
        }
        // Skewed / low-cardinality distribution (exercises sparse + rANS bitmaps).
        2 => {
            let len = tc.draw(gs::integers::<usize>().min_value(1).max_value(40_000));
            let alphabet = tc.draw(gs::integers::<u8>().min_value(2).max_value(32));
            let dominant = tc.draw(gs::integers::<u8>());
            let skew_pct = tc.draw(gs::integers::<u8>().min_value(50).max_value(99));
            let mut rng = SplitMix64::new(tc.draw(gs::integers::<u64>()));
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                if (rng.next_u8() % 100) < skew_pct {
                    out.push(dominant);
                } else {
                    out.push(dominant.wrapping_add(1 + (rng.next_u8() % (alphabet - 1))));
                }
            }
            out
        }
        // Uniform / incompressible data (exercises raw-block bypass and flat subtrees).
        3 => {
            let len = tc.draw(gs::integers::<usize>().min_value(1).max_value(40_000));
            let mut rng = SplitMix64::new(tc.draw(gs::integers::<u64>()));
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                out.push(rng.next_u8());
            }
            out
        }
        // Multi-regime stream (exercises segment-tree switching across blocks).
        _ => {
            let len = tc.draw(gs::integers::<usize>().min_value(128).max_value(40_000));
            let split = tc.draw(gs::integers::<usize>().min_value(1).max_value(len - 1));
            let mut rng = SplitMix64::new(tc.draw(gs::integers::<u64>()));
            let mut out = Vec::with_capacity(len);
            for i in 0..len {
                if i < split {
                    let b = if rng.next_u8() < 230 {
                        b'a'
                    } else if rng.next_u8() < 240 {
                        b'b'
                    } else {
                        b'z'
                    };
                    out.push(b);
                } else {
                    out.push((rng.next_u8() % 64).wrapping_add(128));
                }
            }
            out
        }
    }
}

fn eval_byte_pred_ref(input: &[u8], pred: BytePredicate) -> Vec<u8> {
    let mut out = vec![0u8; input.len().div_ceil(8)];
    for (i, &b) in input.iter().enumerate() {
        let matched = match pred {
            BytePredicate::Eq(v) => b == v,
            BytePredicate::NotEq(v) => b != v,
            BytePredicate::Lt(v) => b < v,
            BytePredicate::Lte(v) => b <= v,
            BytePredicate::Gt(v) => b > v,
            BytePredicate::Gte(v) => b >= v,
        };
        if matched {
            out[i >> 3] |= 1u8 << (i & 7);
        }
    }
    out
}

fn assert_layout_tiles(layout: &inspect::Layout, len: usize) {
    let mut regions: Vec<&inspect::Region> = layout.regions.iter().collect();
    regions.sort_by_key(|r| r.start);
    let mut at = 0usize;
    for r in regions {
        assert_eq!(r.start, at, "inspect layout gap or overlap at byte {at}");
        assert!(r.end >= r.start, "inspect region end < start at byte {at}");
        at = r.end;
    }
    assert_eq!(at, len, "inspect layout did not cover container to its end");
}

#[hegel::test(prop_settings())]
fn prop_bytes_roundtrip_view_predicates_and_inspect(tc: TestCase) {
    let input = draw_byte_input(&tc);
    let opts = draw_byte_options(&tc);

    let wire = compress_bytes(&input, opts).expect("compress_bytes should succeed");
    assert_eq!(
        decompressed_len(&wire).expect("decompressed_len should succeed"),
        input.len()
    );
    assert_eq!(
        decompress_bytes(&wire).expect("decompress_bytes should succeed"),
        input
    );

    // Zero-copy BytesView: full decode, sub-range decode, point get, and predicates.
    let mut trees = Vec::new();
    let view = BytesView::parse(&wire, &mut trees).expect("BytesView::parse should succeed");
    assert_eq!(view.len(), input.len());

    let mut full = vec![0u8; input.len()];
    view.decode_into(&mut full)
        .expect("BytesView::decode_into should succeed");
    assert_eq!(full, input);

    let mut decoder = ByteDecoder::new();
    let start = tc.draw(gs::integers::<usize>().min_value(0).max_value(input.len()));
    let end = tc.draw(
        gs::integers::<usize>()
            .min_value(start)
            .max_value(input.len()),
    );
    let mut range_buf = vec![0u8; end - start];
    view.decode_range_into(start, end, &mut decoder, &mut range_buf)
        .expect("BytesView::decode_range_into should succeed");
    assert_eq!(range_buf, input[start..end]);

    if !input.is_empty() {
        let probes = tc.draw(gs::integers::<usize>().min_value(1).max_value(8));
        for _ in 0..probes {
            let idx = tc.draw(
                gs::integers::<usize>()
                    .min_value(0)
                    .max_value(input.len() - 1),
            );
            let got = view.get(idx).expect("BytesView::get should succeed");
            assert_eq!(got, input[idx]);
        }
    }

    // Predicate pushdown via reusable workspace (`evaluate_predicate_into`).
    let target = if !input.is_empty() && tc.draw(gs::booleans()) {
        let idx = tc.draw(
            gs::integers::<usize>()
                .min_value(0)
                .max_value(input.len() - 1),
        );
        input[idx]
    } else {
        tc.draw(gs::integers::<u8>())
    };
    let is_op = opts.tree_mode == PivcoTreeMode::OrderPreserving;
    let max_pred_kind: u8 = if is_op { 5 } else { 1 };
    let pred_kind = tc.draw(gs::integers::<u8>().min_value(0).max_value(max_pred_kind));
    let pred = match pred_kind {
        0 => BytePredicate::Eq(target),
        1 => BytePredicate::NotEq(target),
        2 => BytePredicate::Lt(target),
        3 => BytePredicate::Lte(target),
        4 => BytePredicate::Gt(target),
        _ => BytePredicate::Gte(target),
    };
    let mut ws = DecodeWorkspace::empty();
    let mut pred_out = vec![0xAAu8; input.len().div_ceil(8)];
    view.evaluate_predicate_into(pred, &mut ws, &mut pred_out)
        .expect("evaluate_predicate_into should succeed");
    assert_eq!(pred_out, eval_byte_pred_ref(&input, pred));

    // Layout inspection must succeed, tile the container, and reproduce the input.
    let layout = inspect::inspect_bytes(&wire);
    assert!(layout.error.is_none(), "inspect_bytes reported an error");
    assert_layout_tiles(&layout, wire.len());
    let inspected: Vec<u8> = layout
        .blocks
        .iter()
        .flat_map(|b| b.symbols.iter().copied())
        .collect();
    assert_eq!(inspected, input);
}

#[hegel::test(prop_settings())]
fn prop_bytes_malformed_containers_never_panic(tc: TestCase) {
    let raw_mode = tc.draw(gs::booleans());
    let data = if raw_mode {
        tc.draw(gs::binary().max_size(1024))
    } else {
        let len = tc.draw(gs::integers::<usize>().min_value(0).max_value(4096));
        let mut rng = SplitMix64::new(tc.draw(gs::integers::<u64>()));
        let input: Vec<u8> = (0..len)
            .map(|_| {
                if rng.next_u8() < 200 {
                    b'a'
                } else {
                    rng.next_u8() % 16
                }
            })
            .collect();
        let mode = tc.draw(gs::integers::<u8>().min_value(0).max_value(3));
        let opts = match mode {
            0 => ByteOptions::ph(),
            1 => ByteOptions::pha(),
            2 => ByteOptions::op_ph(),
            _ => ByteOptions::op_pha(),
        }
        .with_block_size(tc.draw(gs::sampled_from(&[64usize, 256, 1024][..])));
        let mut wire = compress_bytes(&input, opts).expect("valid compression should succeed");

        let mutations = tc.draw(gs::integers::<usize>().min_value(1).max_value(8));
        for _ in 0..mutations {
            if wire.is_empty() {
                break;
            }
            let op = tc.draw(gs::integers::<u8>().min_value(0).max_value(2));
            match op {
                // Byte overwrite.
                0 => {
                    let idx = tc.draw(
                        gs::integers::<usize>()
                            .min_value(0)
                            .max_value(wire.len() - 1),
                    );
                    wire[idx] = tc.draw(gs::integers::<u8>());
                }
                // Bit flip.
                1 => {
                    let idx = tc.draw(
                        gs::integers::<usize>()
                            .min_value(0)
                            .max_value(wire.len() - 1),
                    );
                    let bit = tc.draw(gs::integers::<u8>().min_value(0).max_value(7));
                    wire[idx] ^= 1u8 << bit;
                }
                // Truncation.
                _ => {
                    let cut = tc.draw(gs::integers::<usize>().min_value(0).max_value(wire.len()));
                    wire.truncate(cut);
                }
            }
        }
        wire
    };

    // Must never panic or trigger UB/ASan across all entry points.
    let _ = decompress_bytes(&data);

    let mut trees = Vec::new();
    if let Ok(view) = BytesView::parse(&data, &mut trees) {
        let len = view.len();
        if len <= 256 * 1024 {
            let mut full = vec![0u8; len];
            let _ = view.decode_into(&mut full);
            let mut ws = DecodeWorkspace::empty();
            let mut pred_out = vec![0u8; len.div_ceil(8)];
            let _ = view.evaluate_predicate_into(BytePredicate::Eq(b'a'), &mut ws, &mut pred_out);
            let _ = view.evaluate_predicate_into(BytePredicate::Lt(b'm'), &mut ws, &mut pred_out);
        }
        if len > 0 {
            let _ = view.get(0);
            let range_end = len.min(64);
            let mut decoder = ByteDecoder::new();
            let mut range_buf = vec![0u8; range_end];
            let _ = view.decode_range_into(0, range_end, &mut decoder, &mut range_buf);
        }
    }

    let _ = inspect::inspect_bytes_limited(
        &data,
        inspect::Limits {
            max_len: 256 * 1024,
            max_trees: 256,
        },
    );
}

fn headers_to_le_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn raw_to_le_bytes(words: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 8);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn draw_u64_values(tc: &TestCase, len: usize, max_bits: u32) -> Vec<u64> {
    let mask = if max_bits >= 63 {
        (1u64 << 63) - 1
    } else if max_bits == 0 {
        0
    } else {
        (1u64 << max_bits) - 1
    };
    let dist = tc.draw(gs::integers::<u8>().min_value(0).max_value(4));
    let mut rng = SplitMix64::new(tc.draw(gs::integers::<u64>()));
    match dist {
        // Small exact symbols `0..32`.
        0 => (0..len).map(|_| (rng.next_u64() % 32) & mask).collect(),
        // Skewed mix of small exact values and wide values.
        1 => (0..len)
            .map(|_| {
                let u = rng.next_u8();
                if u < 200 {
                    0
                } else if u < 235 {
                    (u64::from(u & 3) + 1) & mask
                } else {
                    rng.next_u64() & mask
                }
            })
            .collect(),
        // Geometric bit-width distribution across `0..=max_bits`.
        2 => (0..len)
            .map(|_| {
                let bits = if max_bits == 0 {
                    0
                } else {
                    (rng.next_u64() as u32) % (max_bits + 1)
                };
                if bits == 0 {
                    0
                } else {
                    rng.next_u64() & ((1u64 << bits) - 1) & mask
                }
            })
            .collect(),
        // Uniform up to `mask`.
        3 => (0..len).map(|_| rng.next_u64() & mask).collect(),
        // Constant value.
        _ => {
            let v = tc.draw(gs::integers::<u64>()) & mask;
            vec![v; len]
        }
    }
}

fn verify_int_roundtrip<T>(
    tc: &TestCase,
    values: &[T],
    validity_kind: u8,
    validity_bytes: &[u8],
    bit_offset: usize,
    opts: PivcoOptions,
) where
    T: Copy + num_traits::AsPrimitive<i64> + num_traits::AsPrimitive<u64>,
{
    let validity = match validity_kind {
        0 => Validity::AllValid,
        1 => Validity::AllInvalid,
        _ => Validity::Bitmask {
            bytes: validity_bytes,
            bit_offset,
        },
    };
    let is_valid = |i: usize| -> bool {
        match validity_kind {
            0 => true,
            1 => false,
            _ => {
                let abs = bit_offset + i;
                ((validity_bytes[abs >> 3] >> (abs & 7)) & 1) != 0
            }
        }
    };

    let enc = encode_primitive_slice(values, false, validity, opts)
        .expect("encode_primitive_slice should succeed");
    let headers = headers_to_le_bytes(&enc.block_headers);
    let raw_bytes = raw_to_le_bytes(&enc.raw_bits);
    let block_values = 1usize << enc.block_shift;
    let expected_blocks = if values.is_empty() {
        0
    } else {
        values.len().div_ceil(block_values)
    };
    validate_block_headers(
        &headers,
        enc.tree_payload.len(),
        raw_bytes.len(),
        0,
        0,
        expected_blocks,
        enc.tree.has_extra_bits(),
    )
    .expect("validate_block_headers should succeed");

    // Re-parse serialized tree bytes to exercise `IntTree::from_bytes`.
    let tree_bytes = enc.tree.tree().to_bytes();
    let parsed_tree = IntTree::from_bytes(&tree_bytes).expect("IntTree::from_bytes should succeed");
    assert_eq!(parsed_tree, enc.tree);

    let reader = BlockReader {
        tree: &parsed_tree,
        headers_bytes: &headers,
        tree_payload: &enc.tree_payload,
        raw_bits: &raw_bytes,
        tree_base_offset: 0,
        raw_base_word_offset: 0,
        block_shift: enc.block_shift,
        offset: 0,
        len: values.len(),
        last_block_len: enc.last_block_len,
    };
    assert_eq!(reader.num_blocks(), expected_blocks);

    // 1. Full decode across all blocks.
    let mut ws = DecodeWorkspace::for_tree(parsed_tree.tree(), reader.block_values());
    let mut decoded = Vec::with_capacity(values.len());
    for b in 0..reader.num_blocks() {
        let n = reader.block_len(b);
        let mut block_out = vec![MaybeUninit::<u64>::uninit(); n];
        reader
            .decode_range_into(b, 0, n, &mut ws, &mut block_out, |u| u)
            .expect("decode_range_into full block should succeed");
        for slot in block_out {
            // SAFETY: `decode_range_into` returned `Ok`, initializing all `n` slots.
            decoded.push(unsafe { slot.assume_init() });
        }
    }
    assert_eq!(decoded.len(), values.len());
    for (i, &orig) in values.iter().enumerate() {
        if is_valid(i) {
            assert_eq!(decoded[i], orig.as_());
        }
    }

    // 2. Sub-range decode within a drawn block.
    if reader.num_blocks() > 0 {
        let b = tc.draw(
            gs::integers::<usize>()
                .min_value(0)
                .max_value(reader.num_blocks() - 1),
        );
        let blen = reader.block_len(b);
        let lo = tc.draw(gs::integers::<usize>().min_value(0).max_value(blen));
        let hi = tc.draw(gs::integers::<usize>().min_value(lo).max_value(blen));
        let mut sub_out = vec![MaybeUninit::<u64>::uninit(); hi - lo];
        reader
            .decode_range_into(b, lo, hi, &mut ws, &mut sub_out, |u| u)
            .expect("decode_range_into sub-range should succeed");
        let base = b * reader.block_values();
        for (j, slot) in sub_out.into_iter().enumerate() {
            // SAFETY: `decode_range_into` returned `Ok`, initializing all `hi - lo` slots.
            let got = unsafe { slot.assume_init() };
            let idx = base + lo + j;
            if is_valid(idx) {
                assert_eq!(got, values[idx].as_());
            }
        }
    }

    // 3. Point access (`decode_value_at`).
    if !values.is_empty() {
        let probes = tc.draw(gs::integers::<usize>().min_value(1).max_value(8));
        for _ in 0..probes {
            let idx = tc.draw(
                gs::integers::<usize>()
                    .min_value(0)
                    .max_value(values.len() - 1),
            );
            let b = idx / reader.block_values();
            let pos = idx % reader.block_values();
            let got = reader
                .decode_value_at(b, pos)
                .expect("decode_value_at should succeed");
            if is_valid(idx) {
                assert_eq!(got, values[idx].as_());
            }
        }
    }

    // 4. Alloc-free spine predicate evaluation (`evaluate_spine_predicate_into`).
    let num_ranks = parsed_tree.tree().rank_to_sym().len();
    if num_ranks > 0 {
        let target_rank = tc.draw(
            gs::integers::<u8>()
                .min_value(0)
                .max_value((num_ranks - 1) as u8),
        );
        let pred = if tc.draw(gs::booleans()) {
            RankPredicate::Eq(target_rank)
        } else {
            RankPredicate::Lt(target_rank)
        };
        let negate = tc.draw(gs::booleans());
        let mut pred_out = vec![0x55u8; values.len().div_ceil(8)];
        reader
            .evaluate_spine_predicate_into(pred, negate, &mut ws, &mut pred_out)
            .expect("evaluate_spine_predicate_into should succeed");

        let sym_to_rank = parsed_tree.tree().sym_to_rank();
        for (i, &val) in decoded.iter().enumerate() {
            let (sym, _) = pow2_sym_and_ebits(val);
            let rank = sym_to_rank[sym];
            let mut expected = match pred {
                RankPredicate::Eq(r) => rank == r,
                RankPredicate::Lt(r) => rank < r,
            };
            if negate {
                expected = !expected;
            }
            let got = ((pred_out[i >> 3] >> (i & 7)) & 1) != 0;
            assert_eq!(got, expected, "spine predicate mismatch at index {i}");
        }
        // Trailing bits above `values.len()` must be cleared.
        let rem = values.len() & 7;
        if rem != 0 {
            let last = pred_out[values.len() >> 3];
            assert_eq!(last >> rem, 0, "trailing predicate bits must be zero");
        }
    }
}

#[hegel::test(prop_settings())]
fn prop_int_roundtrip_nullable_range_and_predicates(tc: TestCase) {
    let len = tc.draw(gs::integers::<usize>().min_value(0).max_value(4096));
    let width_kind = tc.draw(gs::integers::<u8>().min_value(0).max_value(3));
    let validity_kind = tc.draw(gs::integers::<u8>().min_value(0).max_value(2));
    let bit_offset = tc.draw(gs::integers::<usize>().min_value(0).max_value(15));
    let needed_validity_bytes = (bit_offset + len).div_ceil(8).max(1);
    let mut rng = SplitMix64::new(tc.draw(gs::integers::<u64>()));
    let validity_bytes: Vec<u8> = (0..needed_validity_bytes).map(|_| rng.next_u8()).collect();

    let mode_idx = tc.draw(gs::integers::<u8>().min_value(0).max_value(2));
    let block_shift = tc.draw(gs::integers::<u8>().min_value(10).max_value(13));
    let allow_flat = tc.draw(gs::booleans());
    let mut opts = match mode_idx {
        0 => PivcoOptions::ph(),
        1 => PivcoOptions::pha(),
        _ => PivcoOptions::op_pha(),
    }
    .with_block_shift(block_shift);
    opts.allow_flat = allow_flat;

    match width_kind {
        0 => {
            let vals: Vec<u8> = draw_u64_values(&tc, len, 8)
                .into_iter()
                .map(|v| v as u8)
                .collect();
            verify_int_roundtrip(&tc, &vals, validity_kind, &validity_bytes, bit_offset, opts);
        }
        1 => {
            let vals: Vec<u16> = draw_u64_values(&tc, len, 16)
                .into_iter()
                .map(|v| v as u16)
                .collect();
            verify_int_roundtrip(&tc, &vals, validity_kind, &validity_bytes, bit_offset, opts);
        }
        2 => {
            let vals: Vec<u32> = draw_u64_values(&tc, len, 32)
                .into_iter()
                .map(|v| v as u32)
                .collect();
            verify_int_roundtrip(&tc, &vals, validity_kind, &validity_bytes, bit_offset, opts);
        }
        _ => {
            let max_bits = tc.draw(gs::integers::<u32>().min_value(0).max_value(63));
            let vals = draw_u64_values(&tc, len, max_bits);
            verify_int_roundtrip(&tc, &vals, validity_kind, &validity_bytes, bit_offset, opts);
        }
    }
}

fn mutate_bytes(buf: &mut Vec<u8>, rng: &mut SplitMix64, mutations: usize) {
    for _ in 0..mutations {
        if buf.is_empty() {
            break;
        }
        match rng.range_usize(3) {
            0 => {
                let idx = rng.range_usize(buf.len());
                buf[idx] = rng.next_u8();
            }
            1 => {
                let idx = rng.range_usize(buf.len());
                buf[idx] ^= 1u8 << (rng.next_u8() & 7);
            }
            _ => {
                let cut = rng.range_usize(buf.len() + 1);
                buf.truncate(cut);
            }
        }
    }
}

#[hegel::test(prop_settings())]
fn prop_int_malformed_buffers_never_panic(tc: TestCase) {
    let len = tc.draw(gs::integers::<usize>().min_value(1).max_value(2048));
    let max_bits = tc.draw(gs::integers::<u32>().min_value(4).max_value(48));
    let vals = draw_u64_values(&tc, len, max_bits);
    let mode_idx = tc.draw(gs::integers::<u8>().min_value(0).max_value(2));
    let opts = match mode_idx {
        0 => PivcoOptions::ph(),
        1 => PivcoOptions::pha(),
        _ => PivcoOptions::op_pha(),
    }
    .with_block_shift(10);

    let enc = encode_primitive_slice(&vals, false, Validity::AllValid, opts)
        .expect("encode_primitive_slice should succeed");

    let mut tree_bytes = enc.tree.tree().to_bytes();
    let mut headers = headers_to_le_bytes(&enc.block_headers);
    let mut tree_payload = enc.tree_payload;
    let mut raw_bytes = raw_to_le_bytes(&enc.raw_bits);

    let mut rng = SplitMix64::new(tc.draw(gs::integers::<u64>()));
    let which = tc.draw(gs::integers::<u8>().min_value(0).max_value(4));
    let mutations = tc.draw(gs::integers::<usize>().min_value(1).max_value(6));
    match which {
        0 => mutate_bytes(&mut tree_bytes, &mut rng, mutations),
        1 => mutate_bytes(&mut headers, &mut rng, mutations),
        2 => mutate_bytes(&mut tree_payload, &mut rng, mutations),
        3 => mutate_bytes(&mut raw_bytes, &mut rng, mutations),
        _ => {
            mutate_bytes(&mut tree_bytes, &mut rng, 2);
            mutate_bytes(&mut headers, &mut rng, 2);
            mutate_bytes(&mut tree_payload, &mut rng, 2);
            mutate_bytes(&mut raw_bytes, &mut rng, 2);
        }
    }

    // Mutated tree bytes must never panic `IntTree::from_bytes` or `PivcoTree::from_bytes`.
    let _ = PivcoTree::from_bytes(&tree_bytes);
    let Ok(tree) = IntTree::from_bytes(&tree_bytes) else {
        return;
    };

    let block_values = 1usize << enc.block_shift;
    let expected_blocks = len.div_ceil(block_values);
    if validate_block_headers(
        &headers,
        tree_payload.len(),
        raw_bytes.len(),
        0,
        0,
        expected_blocks,
        tree.has_extra_bits(),
    )
    .is_err()
    {
        return;
    }

    // Headers passed validation: all BlockReader operations must handle corrupted payloads cleanly.
    let reader = BlockReader {
        tree: &tree,
        headers_bytes: &headers,
        tree_payload: &tree_payload,
        raw_bits: &raw_bytes,
        tree_base_offset: 0,
        raw_base_word_offset: 0,
        block_shift: enc.block_shift,
        offset: 0,
        len,
        last_block_len: enc.last_block_len,
    };
    let mut ws = DecodeWorkspace::for_tree(tree.tree(), reader.block_values());
    for b in 0..reader.num_blocks() {
        let n = reader.block_len(b);
        let mut out = vec![MaybeUninit::<u64>::uninit(); n];
        let _ = reader.decode_range_into(b, 0, n, &mut ws, &mut out, |u| u);
        if n > 0 {
            let _ = reader.decode_value_at(b, 0);
            let _ = reader.decode_value_at(b, n - 1);
        }
    }
    let mut pred_out = vec![0u8; len.div_ceil(8)];
    let _ =
        reader.evaluate_spine_predicate_into(RankPredicate::Eq(0), false, &mut ws, &mut pred_out);
    let _ =
        reader.evaluate_spine_predicate_into(RankPredicate::Lt(1), true, &mut ws, &mut pred_out);
}
