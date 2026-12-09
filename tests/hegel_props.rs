// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Hegel property-based test suite for `pivco`'s byte and integer codecs, zero-copy views,
//! predicate pushdown, layout inspector, and malformed-input resilience.
//!
//! Test case count defaults to `30` for fast local/PR runs and can be raised via
//! `HEGEL_TEST_CASES` (e.g. `HEGEL_TEST_CASES=500` in nightly Miri/ASan CI).

#![expect(clippy::tests_outside_test_module, reason = "integration test crate")]

use std::cmp::Reverse;
use std::mem::MaybeUninit;

use hegel::Settings;
use hegel::TestCase;
use hegel::generators as gs;
use pivco::BlockReader;
use pivco::ByteDecoder;
use pivco::ByteEncoder;
use pivco::ByteOptions;
use pivco::BytePredicate;
use pivco::BytesView;
use pivco::DEFAULT_BYTE_BLOCK_SIZE;
use pivco::DecodeWorkspace;
use pivco::EncodedBytes;
use pivco::IntTree;
use pivco::JointEffort;
use pivco::MAX_CODE_LEN;
use pivco::MAX_SYMBOLS;
use pivco::MAX_SYMS;
use pivco::PivcoOptions;
use pivco::PivcoTree;
use pivco::PivcoTreeMode;
use pivco::RankPredicate;
use pivco::ShallowDepth;
use pivco::TreeCache;
use pivco::Validity;
use pivco::accumulate_histogram;
use pivco::compress_bytes;
use pivco::decompress_bytes;
use pivco::decompressed_len;
use pivco::encode_primitive_slice;
use pivco::estimate_compressed_bits;
use pivco::histogram;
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
    let mode_idx = tc.draw(gs::integers::<u8>().min_value(0).max_value(5));
    let mut opts = match mode_idx {
        0 => ByteOptions::ph(),
        1 => ByteOptions::pha(),
        2 => ByteOptions::pha().with_joint_effort(JointEffort::Auto),
        3 => ByteOptions::pha().with_joint_effort(JointEffort::Exact),
        4 => ByteOptions::op_ph(),
        _ => ByteOptions::op_pha(),
    };
    let block_size = tc.draw(gs::integers::<usize>().min_value(64).max_value(16_384));
    let allow_flat = tc.draw(gs::booleans());
    let segment_blocks = tc.draw(gs::sampled_from(&[0usize, 1, 2, 4][..]));
    opts = opts
        .with_block_size(block_size)
        .with_allow_flat(allow_flat)
        .with_segment_blocks(segment_blocks);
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
    let eb = EncodedBytes::from_bytes(&wire).expect("EncodedBytes::from_bytes should succeed");
    assert_eq!(eb.serialized_len(), wire.len());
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

#[hegel::test(prop_settings())]
fn prop_bytes_compress_into_preserves_prefix(tc: TestCase) {
    let input = draw_byte_input(&tc);
    let opts = draw_byte_options(&tc);
    let prefix = tc.draw(gs::integers::<usize>().min_value(0).max_value(16));
    let sentinel = tc.draw(gs::integers::<u8>());

    let mut encoder = ByteEncoder::new();
    let mut out = vec![sentinel; prefix];
    encoder
        .compress_into(&input, opts, &mut out)
        .expect("compress_into should succeed");
    assert_eq!(&out[..prefix], &vec![sentinel; prefix][..]);
    assert_eq!(
        decompress_bytes(&out[prefix..]).expect("decompress_bytes should succeed"),
        input
    );
    assert_eq!(
        &out[prefix..],
        compress_bytes(&input, opts)
            .expect("compress_bytes should succeed")
            .as_slice()
    );
}

#[hegel::test(prop_settings())]
fn prop_bytes_decompress_into_block_edges_and_slack(tc: TestCase) {
    let block_size = tc.draw(gs::sampled_from(&[64usize, 256, 512, 1_024, 4_096][..]));
    let blocks = tc.draw(gs::integers::<usize>().min_value(0).max_value(4));
    let delta = tc.draw(gs::sampled_from(&[-1isize, 0, 1, 63, 64, 65, 200][..]));
    let len = (blocks * block_size).saturating_add_signed(delta).max(1);

    let mut rng = SplitMix64::new(tc.draw(gs::integers::<u64>()));
    let alphabet = tc.draw(gs::integers::<u8>().min_value(1).max_value(64));
    let input: Vec<u8> = (0..len)
        .map(|_| (rng.next_u8() % alphabet).wrapping_mul(3))
        .collect();

    let mode_idx = tc.draw(gs::integers::<u8>().min_value(0).max_value(3));
    let opts = match mode_idx {
        0 => ByteOptions::ph(),
        1 => ByteOptions::pha(),
        2 => ByteOptions::op_ph(),
        _ => ByteOptions::op_pha(),
    }
    .with_block_size(block_size);

    let compressed = compress_bytes(&input, opts).expect("compress_bytes should succeed");
    assert_eq!(
        decompressed_len(&compressed).expect("decompressed_len should succeed"),
        len
    );

    let slack = tc.draw(gs::integers::<usize>().min_value(0).max_value(128));
    let sentinel = tc.draw(gs::integers::<u8>());
    let mut decoder = ByteDecoder::new();
    let mut out = vec![sentinel; len + slack];
    assert_eq!(
        decoder
            .decompress_into(&compressed, &mut out)
            .expect("decompress_into should succeed"),
        len
    );
    assert_eq!(&out[..len], &input[..]);
    assert!(
        out[len..].iter().all(|&b| b == sentinel),
        "wrote past decoded length"
    );
    assert!(
        decoder
            .decompress_into(&compressed, &mut out[..len - 1])
            .is_err()
    );
    assert_eq!(
        decompress_bytes(&compressed).expect("decompress_bytes should succeed"),
        input
    );
}

#[hegel::test(prop_settings())]
fn prop_bytes_flat_root_depths_roundtrip_and_reject_absent(tc: TestCase) {
    let depth = tc.draw(gs::integers::<u8>().min_value(2).max_value(7));
    let cardinality = 1usize << depth;
    let step = (tc.draw(gs::integers::<usize>().min_value(0).max_value(127)) * 2 + 1) & 0xFF;
    let offset = tc.draw(gs::integers::<usize>().min_value(0).max_value(255));

    let mut counts = [0u64; MAX_SYMBOLS];
    let mut alphabet = Vec::with_capacity(cardinality);
    for i in 0..cardinality {
        let sym = (i * step + offset) & 0xFF;
        counts[sym] = 1_000;
        alphabet.push(sym as u8);
    }
    let tree = PivcoTree::from_histogram(&counts, PivcoTreeMode::Huffman, true);
    assert_eq!(tree.flat_node_count(), 1);
    assert_eq!(tree.flat_leaf_count(), cardinality);

    let absent = (0u8..=255)
        .find(|s| !alphabet.contains(s))
        .expect("depth <= 7 always has an absent byte");

    let n = tc.draw(gs::integers::<usize>().min_value(1).max_value(512));
    let mut rng = SplitMix64::new(tc.draw(gs::integers::<u64>()));
    let block: Vec<u8> = (0..n)
        .map(|_| alphabet[rng.range_usize(cardinality)])
        .collect();

    let mut enc = ByteEncoder::new();
    let mut wire = Vec::new();
    enc.encode_block(&tree, &block, false, &mut wire)
        .expect("encode_block should succeed");
    assert_eq!(wire.len() % 4, 0, "depth={depth} n={n}");

    let mut dec = ByteDecoder::new();
    let mut out = vec![0u8; n];
    dec.decode_block(&tree, &wire, n, &mut out)
        .expect("decode_block should succeed");
    assert_eq!(out, block, "depth={depth} n={n}");

    let bad_pos = tc.draw(gs::integers::<usize>().min_value(0).max_value(n - 1));
    let mut bad = block;
    bad[bad_pos] = absent;
    let mut bad_wire = Vec::new();
    assert!(
        enc.encode_block(&tree, &bad, false, &mut bad_wire).is_err(),
        "absent symbol should fail for depth={depth} n={n}"
    );
    assert!(
        bad_wire.is_empty(),
        "failed encode must not leave trailing bytes"
    );
}

#[hegel::test(prop_settings())]
fn prop_bytes_root_only_predicate_unaligned_blocks_and_tails(tc: TestCase) {
    let raw_bs = tc.draw(gs::integers::<usize>().min_value(17).max_value(512));
    // Bias toward unaligned block sizes (`% 8 != 0`) while still allowing aligned sizes.
    let block_size = if tc.draw(gs::booleans()) && raw_bs.is_multiple_of(8) {
        raw_bs + 1
    } else {
        raw_bs
    };
    let tail_len = tc.draw(gs::integers::<usize>().min_value(1).max_value(block_size));
    let mut rng = SplitMix64::new(tc.draw(gs::integers::<u64>()));

    // Build 6 blocks exercising AllZero, AllOne, SparseOnes, SparseZeros, Raw, and rANS on a
    // skewed alphabet where `0` is a root-only leaf, followed by an unaligned partial block.
    let mut data = Vec::with_capacity(block_size * 6 + tail_len);
    data.extend(std::iter::repeat_n(0u8, block_size));
    for i in 0..block_size {
        data.push(1 + (i % 5) as u8);
    }
    for i in 0..block_size {
        data.push(if i % 37 == 3 { 2 } else { 0 });
    }
    for i in 0..block_size {
        data.push(if i % 41 == 5 { 0 } else { 1 + (i % 4) as u8 });
    }
    for _ in 0..block_size {
        data.push(if (rng.next_u8() & 1) == 0 {
            0
        } else {
            1 + (rng.next_u8() % 6)
        });
    }
    for _ in 0..block_size {
        data.push(if (rng.next_u8() % 100) < 85 {
            0
        } else {
            1 + (rng.next_u8() % 6)
        });
    }
    for i in 0..tail_len {
        data.push(if i % 3 == 0 { 0 } else { 1 + (i % 5) as u8 });
    }

    let mode_idx = tc.draw(gs::integers::<u8>().min_value(0).max_value(3));
    let opts = match mode_idx {
        0 => ByteOptions::ph(),
        1 => ByteOptions::pha(),
        2 => ByteOptions::op_ph(),
        _ => ByteOptions::op_pha(),
    }
    .with_block_size(block_size);

    let enc = EncodedBytes::encode(&data, opts).expect("EncodedBytes::encode should succeed");
    let mut ws = DecodeWorkspace::empty();
    let mut buf = vec![0xFFu8; data.len().div_ceil(8)];

    let mut preds = vec![BytePredicate::Eq(0), BytePredicate::NotEq(0)];
    if enc.tree().is_order_preserving() {
        preds.extend([
            BytePredicate::Lt(1),
            BytePredicate::Gte(1),
            BytePredicate::Lte(0),
            BytePredicate::Gt(0),
        ]);
    }
    for pred in preds {
        let expected = eval_byte_pred_ref(&data, pred);
        let got = enc
            .evaluate_predicate(pred)
            .expect("evaluate_predicate should succeed");
        assert_eq!(got, expected);
        buf.fill(0xFF);
        enc.evaluate_predicate_into(pred, &mut ws, &mut buf)
            .expect("evaluate_predicate_into should succeed");
        assert_eq!(buf, expected);
    }
}

#[hegel::test(prop_settings())]
fn prop_bytes_shallow_modes_respect_depth_and_roundtrip(tc: TestCase) {
    let depth_idx = tc.draw(gs::integers::<u8>().min_value(0).max_value(3));
    let (shallow, max_int_depth) = match depth_idx {
        0 => (ShallowDepth::D0, 0u8),
        1 => (ShallowDepth::D1, 1u8),
        2 => (ShallowDepth::D2, 2u8),
        _ => (ShallowDepth::D3, 3u8),
    };
    let input = draw_byte_input(&tc);
    let mut opts = if tc.draw(gs::booleans()) {
        ByteOptions::ph()
    } else {
        ByteOptions::pha()
    };
    opts.joint_effort = JointEffort::Shallow(shallow);

    let mut enc = ByteEncoder::new();
    let mut dec = ByteDecoder::new();
    let mut wire = Vec::new();
    enc.compress_into(&input, opts, &mut wire)
        .expect("compress_into should succeed");
    let mut back = vec![0u8; input.len()];
    dec.decompress_into(&wire, &mut back)
        .expect("decompress_into should succeed");
    assert_eq!(back, input);

    let tree = ByteEncoder::fit_tree(&input, opts, false).expect("fit_tree should succeed");
    let distinct = histogram(&input).iter().filter(|&&c| c > 0).count();
    // There is no `Flat(1)` opcode, so a 2-symbol alphabet always has 1 internal node.
    let cap = if distinct == 2 {
        max_int_depth.max(1)
    } else {
        max_int_depth
    };
    assert!(
        tree.max_internal_depth() <= cap,
        "Shallow({shallow:?}) depth {} > {cap} (distinct={distinct})",
        tree.max_internal_depth()
    );
}

#[hegel::test(prop_settings())]
fn prop_bytes_reusable_tree_fallback_and_tree_cache(tc: TestCase) {
    let chunk_len = tc.draw(gs::integers::<usize>().min_value(256).max_value(8_192));
    let alpha_a = tc.draw(gs::integers::<u8>().min_value(2).max_value(12));
    let alpha_b = tc.draw(gs::integers::<u8>().min_value(2).max_value(6));
    let mut rng = SplitMix64::new(tc.draw(gs::integers::<u64>()));

    let chunk0: Vec<u8> = (0..chunk_len)
        .map(|_| b'a' + (rng.next_u8() % alpha_a))
        .collect();
    let unseen_pos = tc.draw(
        gs::integers::<usize>()
            .min_value(0)
            .max_value(chunk_len - 1),
    );
    let mut chunk1 = chunk0.clone();
    chunk1[unseen_pos] = 0xFE;

    let reg_b: Vec<u8> = (0..chunk_len)
        .map(|_| b'0' + (rng.next_u8() % alpha_b))
        .collect();

    let mode_idx = tc.draw(gs::integers::<u8>().min_value(0).max_value(2));
    let opts = match mode_idx {
        0 => ByteOptions::ph(),
        1 => ByteOptions::pha(),
        _ => {
            let mut o = ByteOptions::ph();
            o.joint_effort = JointEffort::Shallow(ShallowDepth::D2);
            o
        }
    };

    let mut enc = ByteEncoder::new();
    let mut dec = ByteDecoder::new();
    let mut wire = Vec::new();
    let mut back = vec![0u8; chunk_len];

    // Strict rejection + clean truncation back to existing prefix.
    let strict_tree = ByteEncoder::fit_tree(&chunk0, opts, false).expect("fit_tree should succeed");
    wire.extend_from_slice(b"PRE");
    assert!(
        enc.compress_with_tree_into(&chunk1, &strict_tree, opts, &mut wire)
            .is_err()
    );
    assert_eq!(wire, b"PRE", "failed compress_with_tree_into must truncate");

    // Reuse hits on chunk0, falls back on chunk1.
    wire.clear();
    assert!(
        enc.compress_with_tree_or_fallback_into(&chunk0, &strict_tree, opts, &mut wire)
            .expect("fallback compress chunk0")
    );
    dec.decompress_into(&wire, &mut back).expect("decompress");
    assert_eq!(back, chunk0);

    wire.clear();
    assert!(
        !enc.compress_with_tree_or_fallback_into(&chunk1, &strict_tree, opts, &mut wire)
            .expect("fallback compress chunk1")
    );
    dec.decompress_into(&wire, &mut back).expect("decompress");
    assert_eq!(back, chunk1);

    // Cached tree expands on chunk1 miss so a second call hits.
    let mut cached = strict_tree;
    wire.clear();
    assert!(
        !enc.compress_with_cached_tree_into(&chunk1, &mut cached, opts, &mut wire)
            .expect("cached compress miss")
    );
    wire.clear();
    assert!(
        enc.compress_with_cached_tree_into(&chunk1, &mut cached, opts, &mut wire)
            .expect("cached compress hit")
    );
    dec.decompress_into(&wire, &mut back).expect("decompress");
    assert_eq!(back, chunk1);

    // `cover_all_256 = true` reuses chunk0's tree on chunk1 with zero fallback.
    let full_tree =
        ByteEncoder::fit_tree(&chunk0, opts, true).expect("fit_tree(cover_all_256) should succeed");
    wire.clear();
    assert!(
        enc.compress_with_tree_or_fallback_into(&chunk1, &full_tree, opts, &mut wire)
            .expect("cover_all_256 compress")
    );
    dec.decompress_into(&wire, &mut back).expect("decompress");
    assert_eq!(back, chunk1);

    // Adaptive TreeCache: expands in-place on rare symbol and switches across regimes cleanly.
    let mut cache = TreeCache::new();
    assert!(cache.is_empty());
    wire.clear();
    assert!(
        !enc.compress_with_tree_cache_into(&chunk0, &mut cache, opts, &mut wire)
            .expect("cold start A")
    );
    assert_eq!(cache.len(), 1);
    wire.clear();
    assert!(
        enc.compress_with_tree_cache_into(&chunk0, &mut cache, opts, &mut wire)
            .expect("repeat A")
    );
    wire.clear();
    assert!(
        !enc.compress_with_tree_cache_into(&chunk1, &mut cache, opts, &mut wire)
            .expect("expand A")
    );
    assert_eq!(cache.len(), 1);
    wire.clear();
    assert!(
        !enc.compress_with_tree_cache_into(&reg_b, &mut cache, opts, &mut wire)
            .expect("cold start B")
    );
    assert_eq!(cache.len(), 2);
    wire.clear();
    assert!(
        enc.compress_with_tree_cache_into(&chunk1, &mut cache, opts, &mut wire)
            .expect("warm hit A+")
    );
    dec.decompress_into(&wire, &mut back).expect("decompress");
    assert_eq!(back, chunk1);
    wire.clear();
    assert!(
        enc.compress_with_tree_cache_into(&reg_b, &mut cache, opts, &mut wire)
            .expect("warm hit B")
    );
    dec.decompress_into(&wire, &mut back).expect("decompress");
    assert_eq!(back, reg_b);
}

#[hegel::test(prop_settings())]
fn prop_int_estimate_compressed_bits_tracks_actual_and_modes(tc: TestCase) {
    let len = tc.draw(gs::integers::<usize>().min_value(4_096).max_value(16_384));
    let extra_nulls = tc.draw(gs::integers::<usize>().min_value(0).max_value(2_048));
    let dominant_pct = tc.draw(gs::integers::<u8>().min_value(75).max_value(95));
    let max_bits = tc.draw(gs::integers::<u32>().min_value(4).max_value(20));
    let mask = (1u64 << max_bits) - 1;
    let mut rng = SplitMix64::new(tc.draw(gs::integers::<u64>()));

    let vals: Vec<u64> = (0..len)
        .map(|_| {
            let u = rng.next_u8() % 100;
            if u < dominant_pct {
                0
            } else if u < 97 {
                1 + u64::from(rng.next_u8() & 1)
            } else {
                3 + (rng.next_u64() & mask)
            }
        })
        .collect();
    let mut counts = [0u64; MAX_SYMS];
    for &v in &vals {
        let (sym, _) = pow2_sym_and_ebits(v);
        counts[sym] += 1;
    }

    let (bits_ph, is_op_ph) = estimate_compressed_bits(&counts, len, 4_096, PivcoOptions::ph())
        .expect("estimate PH should succeed");
    let (bits_pha, is_op_pha) = estimate_compressed_bits(&counts, len, 4_096, PivcoOptions::pha())
        .expect("estimate PHA should succeed");
    let (bits_op, is_op_op) = estimate_compressed_bits(&counts, len, 4_096, PivcoOptions::op_pha())
        .expect("estimate OP-PHA should succeed");
    assert!(is_op_op);
    assert_eq!(is_op_ph, is_op_pha);
    assert!(bits_op > 0);
    assert!(
        bits_pha <= bits_ph,
        "PHA ({bits_pha}) should not exceed PH ({bits_ph}) on skewed stream"
    );

    let (bits_with_nulls_ph, _) =
        estimate_compressed_bits(&counts, len + extra_nulls, 4_096, PivcoOptions::ph())
            .expect("estimate PH with nulls should succeed");
    assert!(bits_with_nulls_ph > 0);
    let (bits_with_nulls_pha, _) =
        estimate_compressed_bits(&counts, len + extra_nulls, 4_096, PivcoOptions::pha())
            .expect("estimate PHA with nulls should succeed");
    assert!(bits_with_nulls_pha > 0);
    assert!(bits_with_nulls_pha <= bits_with_nulls_ph);

    for opts in [PivcoOptions::ph(), PivcoOptions::pha()] {
        let (est_bits, est_is_op) =
            estimate_compressed_bits(&counts, len, 4_096, opts).expect("estimate should succeed");
        let encoded = encode_primitive_slice(&vals, false, Validity::AllValid, opts)
            .expect("encode_primitive_slice should succeed");
        assert_eq!(est_is_op, encoded.tree.is_order_preserving());
        let actual_payload_bits = (encoded.tree_payload.len() + encoded.raw_bits.len() * 8) * 8;
        if actual_payload_bits > 0 {
            let diff = est_bits.abs_diff(actual_payload_bits);
            assert!(
                diff * 100 <= actual_payload_bits * 20,
                "estimate ({est_bits} bits) diverged from actual payload ({actual_payload_bits} bits) for {opts:?}"
            );
        }
    }
}

const fn min_depth_for_leaves(n: usize) -> u8 {
    if n <= 1 {
        1
    } else {
        (usize::BITS - (n - 1).leading_zeros()) as u8
    }
}

fn verify_tree_kraft_and_depth(
    tree: &PivcoTree,
    counts: &[u64; MAX_SYMBOLS],
    max_syms: usize,
    max_depth: u8,
) {
    let lens = tree.code_lens();
    let mut max_len = 0u8;
    let mut n_coded = 0usize;
    for (sym, &len) in lens.iter().enumerate() {
        if counts[sym] > 0 {
            assert!(
                (1..=max_depth).contains(&len),
                "active symbol {sym} has invalid code length {len} (max {max_depth})"
            );
        }
        if len > 0 {
            assert!(
                sym < max_syms,
                "coded symbol {sym} exceeds max_syms {max_syms}"
            );
            assert!(len <= max_depth);
            max_len = max_len.max(len);
            n_coded += 1;
        }
    }
    if n_coded >= 2 {
        let scale = 1u64 << max_len;
        let kraft: u64 = lens
            .iter()
            .filter(|&&l| l > 0)
            .map(|&l| 1u64 << (max_len - l))
            .sum();
        assert_eq!(kraft, scale, "Kraft sum mismatch");
    }
    let wire = tree.to_bytes();
    let decoded =
        PivcoTree::from_bytes_bounded(&wire, max_syms).expect("from_bytes_bounded should succeed");
    assert_eq!(decoded, *tree);
    if n_coded >= 2 {
        let from_lens =
            PivcoTree::from_code_lens(&lens, true).expect("from_code_lens should succeed");
        let rebuilt_sum: u64 = from_lens
            .code_lens()
            .iter()
            .filter(|&&l| l > 0)
            .map(|&l| 1u64 << (max_len - l))
            .sum();
        assert_eq!(rebuilt_sum, 1u64 << max_len);
    }
}

fn weighted_path_len(tree: &PivcoTree, counts: &[u64; MAX_SYMBOLS]) -> u128 {
    let lens = tree.code_lens();
    counts
        .iter()
        .enumerate()
        .filter(|&(_, &w)| w > 0)
        .map(|(sym, &w)| u128::from(w) * u128::from(lens[sym]))
        .sum()
}

/// Reference `O(n^3 * D)` brute-force height-limited alphabetic DP (no Knuth-Yao pruning)
/// used to verify exact optimality of `OrderPreserving` tree construction.
fn reference_limited_alphabetic_cost(active: &[(u8, u64)], max_depth: u8) -> u128 {
    let n = active.len();
    if n <= 1 {
        return 0;
    }
    let mut prefix = vec![0u128; n + 1];
    for (i, &(_, w)) in active.iter().enumerate() {
        prefix[i + 1] = prefix[i] + u128::from(w.max(1));
    }
    let mut prev = vec![u128::MAX / 4; n * n];
    for i in 0..n {
        prev[i * n + i] = 0;
    }
    for _ in 1..=max_depth {
        let mut curr = vec![u128::MAX / 4; n * n];
        for i in 0..n {
            curr[i * n + i] = 0;
        }
        for len in 2..=n {
            for i in 0..=(n - len) {
                let j = i + len - 1;
                let w_ij = prefix[j + 1] - prefix[i];
                let mut best = u128::MAX / 4;
                for k in i..j {
                    let cand = prev[i * n + k].saturating_add(prev[(k + 1) * n + j]);
                    if cand < best {
                        best = cand;
                    }
                }
                if best < u128::MAX / 8 {
                    curr[i * n + j] = w_ij + best;
                }
            }
        }
        prev = curr;
    }
    prev[n - 1]
}

fn greedy_alphabetic_cost(active_sorted: &[(u8, u64)], depth: u8, max_depth: u8) -> u128 {
    let n = active_sorted.len();
    if n <= 1 {
        return u128::from(active_sorted.first().map_or(0, |&(_, w)| w)) * u128::from(depth.max(1));
    }
    if n == 2 {
        return (u128::from(active_sorted[0].1) + u128::from(active_sorted[1].1))
            * u128::from(depth + 1);
    }
    let remaining_child_depth = max_depth.saturating_sub(depth + 1);
    let max_child_leaves = 1usize << remaining_child_depth;
    let min_split = n.saturating_sub(max_child_leaves).max(1);
    let max_split = max_child_leaves.min(n - 1);

    let total: u128 = active_sorted.iter().map(|&(_, w)| u128::from(w)).sum();
    let half = total / 2;
    let mut cum: u128 = active_sorted[..min_split - 1]
        .iter()
        .map(|&(_, w)| u128::from(w))
        .sum();
    let mut best_split = min_split;
    let mut best_diff = u128::MAX;
    for split in min_split..=max_split {
        cum += u128::from(active_sorted[split - 1].1);
        let diff = cum.abs_diff(half);
        if diff < best_diff {
            best_diff = diff;
            best_split = split;
        }
    }
    greedy_alphabetic_cost(&active_sorted[..best_split], depth + 1, max_depth)
        + greedy_alphabetic_cost(&active_sorted[best_split..], depth + 1, max_depth)
}

fn reference_huffman_lens(counts: &[u64; 256], max_depth: u8) -> [u8; 256] {
    let mut active: Vec<(u8, u64)> = counts
        .iter()
        .enumerate()
        .filter_map(|(s, &c)| (c > 0).then_some((s as u8, c)))
        .collect();
    let mut out = [0u8; 256];
    if active.is_empty() {
        out[0] = 1;
        return out;
    }
    if active.len() == 1 {
        out[usize::from(active[0].0)] = 1;
        return out;
    }
    let eff_max = max_depth.max(min_depth_for_leaves(active.len()));
    active.sort_unstable_by_key(|&(sym, w)| (w, sym));
    let n = active.len();
    let mut nfreq = vec![0u64; n * 2];
    let mut parent = vec![0usize; n * 2];
    for i in 0..n {
        nfreq[i] = active[i].1;
    }
    let (mut lh, mut ih, mut ni) = (0usize, n, n);
    for _ in 0..(n - 1) {
        let a = if lh < n && (ih == ni || nfreq[lh] <= nfreq[ih]) {
            let x = lh;
            lh += 1;
            x
        } else {
            let x = ih;
            ih += 1;
            x
        };
        let b = if lh < n && (ih == ni || nfreq[lh] <= nfreq[ih]) {
            let x = lh;
            lh += 1;
            x
        } else {
            let x = ih;
            ih += 1;
            x
        };
        nfreq[ni] = nfreq[a].saturating_add(nfreq[b]);
        parent[a] = ni;
        parent[b] = ni;
        ni += 1;
    }
    let root = ni - 1;
    let mut depth = vec![0u8; n * 2];
    for i in (0..root).rev() {
        depth[i] = depth[parent[i]] + 1;
    }
    let mut sym_lens: Vec<(u8, u8, u64)> = (0..n)
        .map(|i| (active[i].0, depth[i].max(1), active[i].1))
        .collect();
    if sym_lens.iter().any(|&(_, l, _)| l > eff_max) {
        let scale = 1i64 << eff_max;
        let mut kraft = 0i64;
        for e in &mut sym_lens {
            e.1 = e.1.min(eff_max);
            kraft += 1i64 << (eff_max - e.1);
        }
        if kraft > scale {
            sym_lens.sort_unstable_by_key(|&(sym, _, w)| (w, Reverse(sym)));
            while kraft > scale {
                for e in &mut sym_lens {
                    if kraft <= scale {
                        break;
                    }
                    if e.1 < eff_max {
                        let old_w = 1i64 << (eff_max - e.1);
                        e.1 += 1;
                        kraft -= old_w - (1i64 << (eff_max - e.1));
                    }
                }
            }
        }
        if kraft < scale {
            sym_lens.sort_unstable_by_key(|&(sym, _, w)| (Reverse(w), sym));
            let mut changed = true;
            while kraft < scale && changed {
                changed = false;
                for e in &mut sym_lens {
                    if e.1 > 1 {
                        let d = 1i64 << (eff_max - e.1);
                        if kraft + d <= scale {
                            e.1 -= 1;
                            kraft += d;
                            changed = true;
                        }
                    }
                }
            }
        }
    }
    for (sym, len, _) in sym_lens {
        out[usize::from(sym)] = len;
    }
    out
}

#[hegel::test(prop_settings())]
fn prop_tree_histogram_matches_naive(tc: TestCase) {
    let kind = tc.draw(gs::integers::<u8>().min_value(0).max_value(3));
    let bytes = match kind {
        0 => tc.draw(gs::binary().max_size(1_024)),
        1 => {
            // Exercise past `u16::MAX` (65_536) bin round boundaries.
            let len = tc.draw(gs::integers::<usize>().min_value(65_400).max_value(75_000));
            let val = tc.draw(gs::integers::<u8>());
            vec![val; len]
        }
        2 => {
            let len = tc.draw(gs::integers::<usize>().min_value(0).max_value(70_000));
            let hot = tc.draw(gs::integers::<u8>());
            let mut rng = SplitMix64::new(tc.draw(gs::integers::<u64>()));
            (0..len)
                .map(|_| {
                    if rng.next_u8().is_multiple_of(10) {
                        rng.next_u8()
                    } else {
                        hot
                    }
                })
                .collect()
        }
        _ => {
            let len = tc.draw(gs::integers::<usize>().min_value(0).max_value(70_000));
            let mut rng = SplitMix64::new(tc.draw(gs::integers::<u64>()));
            (0..len).map(|_| rng.next_u8()).collect()
        }
    };

    let mut naive = [0u64; 256];
    for &b in &bytes {
        naive[usize::from(b)] += 1;
    }
    assert_eq!(histogram(&bytes), naive);

    // Also verify `accumulate_histogram` with non-zero initial counts and saturation.
    let init_val = if tc.draw(gs::booleans()) {
        tc.draw(gs::integers::<u64>().min_value(0).max_value(1_000))
    } else {
        u64::MAX - tc.draw(gs::integers::<u64>().min_value(0).max_value(64))
    };
    let mut acc = [init_val; 256];
    accumulate_histogram(&bytes, &mut acc);
    for i in 0..256 {
        assert_eq!(acc[i], init_val.saturating_add(naive[i]));
    }
}

#[hegel::test(prop_settings())]
fn prop_tree_order_preserving_dp_optimal_and_beats_greedy(tc: TestCase) {
    // 1. Exact brute-force DP optimality for `n <= 48` across uniform, skewed, Fibonacci-like,
    //    and `u64::MAX`-scale weights.
    let n = tc.draw(gs::integers::<usize>().min_value(2).max_value(48));
    let max_depth = tc.draw(gs::integers::<u8>().min_value(1).max_value(MAX_CODE_LEN));
    let weight_kind = tc.draw(gs::integers::<u8>().min_value(0).max_value(3));
    let step = (tc.draw(gs::integers::<usize>().min_value(0).max_value(127)) * 2 + 1) & 0xFF;
    let mut rng = SplitMix64::new(tc.draw(gs::integers::<u64>()));

    let mut counts = [0u64; MAX_SYMBOLS];
    let (mut fa, mut fb) = (1u64, 1u64);
    for i in 0..n {
        let sym = (i * step) & 0xFF;
        counts[sym] = match weight_kind {
            0 => 1 + (rng.next_u64() % 10_000),
            1 => 1u64 << (rng.next_u64() % 20),
            2 => {
                let w = fa;
                let next = fa.saturating_add(fb);
                fa = fb;
                fb = next;
                w
            }
            _ => u64::MAX / (1u64 << i.min(18)),
        };
    }
    let active: Vec<(u8, u64)> = (0..MAX_SYMBOLS)
        .filter(|&s| counts[s] > 0)
        .map(|s| (s as u8, counts[s]))
        .collect();
    let eff_d = max_depth.max(min_depth_for_leaves(active.len()));

    let tree = PivcoTree::from_histogram_with_max_depth(
        &counts,
        PivcoTreeMode::OrderPreserving,
        true,
        max_depth,
    )
    .expect("OP tree construction should succeed");
    assert!(tree.is_order_preserving());
    verify_tree_kraft_and_depth(&tree, &counts, MAX_SYMBOLS, eff_d);
    assert_eq!(
        weighted_path_len(&tree, &counts),
        reference_limited_alphabetic_cost(&active, eff_d)
    );

    let huf = PivcoTree::from_histogram_with_options(
        &counts,
        PivcoTreeMode::Huffman,
        true,
        max_depth,
        JointEffort::Auto,
        true,
        DEFAULT_BYTE_BLOCK_SIZE,
    )
    .expect("Huffman tree construction should succeed");
    verify_tree_kraft_and_depth(&huf, &counts, MAX_SYMBOLS, eff_d);

    // 2. Larger alphabet (`16..=256`): OP DP never does worse than greedy alphabetic split.
    let n_big = tc.draw(gs::integers::<usize>().min_value(16).max_value(256));
    let md_big = tc.draw(gs::integers::<u8>().min_value(8).max_value(MAX_CODE_LEN));
    let mut big_counts = [0u64; MAX_SYMBOLS];
    for slot in big_counts.iter_mut().take(n_big) {
        *slot = 1u64 << (rng.next_u64() % 24);
    }
    let big_active: Vec<(u8, u64)> = (0..n_big).map(|s| (s as u8, big_counts[s])).collect();
    let big_eff_d = md_big.max(min_depth_for_leaves(n_big));
    let big_tree = PivcoTree::from_histogram_with_max_depth(
        &big_counts,
        PivcoTreeMode::OrderPreserving,
        true,
        md_big,
    )
    .expect("OP tree should succeed");
    assert!(big_tree.is_order_preserving());
    verify_tree_kraft_and_depth(&big_tree, &big_counts, MAX_SYMBOLS, big_eff_d);
    assert!(
        weighted_path_len(&big_tree, &big_counts)
            <= greedy_alphabetic_cost(&big_active, 0, big_eff_d)
    );

    // 3. End-to-end `ByteOptions::with_max_depth` roundtrip and depth cap enforcement.
    let sample_len = tc.draw(gs::integers::<usize>().min_value(64).max_value(4_096));
    let sample: Vec<u8> = (0..sample_len)
        .map(|i| {
            if i < sample_len / 2 {
                b'a' + (rng.next_u8() % 26)
            } else {
                0x80 + (rng.next_u8() % 40)
            }
        })
        .collect();
    let md_opt = tc.draw(gs::integers::<u8>().min_value(6).max_value(MAX_CODE_LEN));
    let opts = if tc.draw(gs::booleans()) {
        ByteOptions::ph()
    } else {
        ByteOptions::op_ph()
    }
    .with_block_size(512)
    .with_segment_blocks(2)
    .with_max_depth(md_opt);
    let wire = compress_bytes(&sample, opts).expect("compress_bytes should succeed");
    assert_eq!(
        decompress_bytes(&wire).expect("decompress_bytes should succeed"),
        sample
    );
    let enc = EncodedBytes::encode(&sample, opts).expect("EncodedBytes::encode should succeed");
    for t in enc.trees() {
        let min_d = min_depth_for_leaves(t.rank_to_sym().len());
        let cap = md_opt.max(min_d);
        assert!(t.code_lens().iter().all(|&d| d <= cap));
    }
}

#[hegel::test(prop_settings())]
fn prop_tree_order_preserving_pow2_and_uniform_shortcuts(tc: TestCase) {
    // 1. Power-of-two `n = 2^k` with `2 * min_w >= max_w`: optimal cost is `k * sum(counts)`,
    //    and `allow_flat = true` collapses into a single `Flat(k)` root.
    let k = tc.draw(gs::integers::<u8>().min_value(2).max_value(8));
    let n = 1usize << k;
    let base = tc.draw(gs::integers::<u64>().min_value(100).max_value(10_000));
    let mut rng = SplitMix64::new(tc.draw(gs::integers::<u64>()));
    let mut counts = [0u64; MAX_SYMBOLS];
    let mut total_w = 0u128;
    for slot in counts.iter_mut().take(n) {
        let w = base + (rng.next_u64() % (base + 1));
        *slot = w;
        total_w += u128::from(w);
    }
    let allow_flat = tc.draw(gs::booleans());
    let tree = PivcoTree::from_histogram_with_max_depth(
        &counts,
        PivcoTreeMode::OrderPreserving,
        allow_flat,
        9,
    )
    .expect("OP tree should succeed");
    assert!(tree.is_order_preserving());
    verify_tree_kraft_and_depth(&tree, &counts, MAX_SYMBOLS, 9);
    let expected_cost = u128::from(k) * total_w;
    assert_eq!(weighted_path_len(&tree, &counts), expected_cost);
    if n <= 64 {
        let active: Vec<(u8, u64)> = (0..n).map(|s| (s as u8, counts[s])).collect();
        assert_eq!(reference_limited_alphabetic_cost(&active, 9), expected_cost);
    }
    if allow_flat {
        assert_eq!(tree.flat_node_count(), 1);
        assert_eq!(tree.flat_leaf_count(), n);
        assert!(tree.code_lens()[..n].iter().all(|&len| len == k));
    }

    // 2. Non-power-of-two identical weights: exact optimal cost is `w * (n * floor_log2(n) + 2 * (n - 2^floor_log2(n)))`.
    let raw_u = tc.draw(gs::integers::<usize>().min_value(3).max_value(255));
    let u_n = if raw_u.is_power_of_two() {
        raw_u + 1
    } else {
        raw_u
    };
    let w = tc.draw(gs::integers::<u64>().min_value(1).max_value(10_000));
    let mut u_counts = [0u64; MAX_SYMBOLS];
    u_counts[..u_n].fill(w);
    let u_tree = PivcoTree::from_histogram(&u_counts, PivcoTreeMode::OrderPreserving, true);
    assert!(u_tree.is_order_preserving());
    verify_tree_kraft_and_depth(&u_tree, &u_counts, MAX_SYMBOLS, MAX_CODE_LEN);
    let floor_k = (usize::BITS - 1 - u_n.leading_zeros()) as usize;
    let rem = u_n - (1usize << floor_k);
    let closed_form = u128::from(w) * u128::try_from(u_n * floor_k + 2 * rem).unwrap();
    assert_eq!(weighted_path_len(&u_tree, &u_counts), closed_form);
    if u_n <= 48 {
        let u_active: Vec<(u8, u64)> = (0..u_n).map(|s| (s as u8, w)).collect();
        assert_eq!(
            reference_limited_alphabetic_cost(&u_active, MAX_CODE_LEN),
            closed_form
        );
    }
}

#[hegel::test(prop_settings())]
fn prop_tree_order_preserving_large_alphabet_skips_unconstrained(tc: TestCase) {
    // `n > 2^(max_depth - 2)` goes straight to height-limited DP; verify exact optimality for
    // `n <= 64` and Kraft/depth/greedy-dominance for `n` up to `256`.
    let max_depth = tc.draw(gs::integers::<u8>().min_value(4).max_value(7));
    let min_n = (1usize << (max_depth - 2)) + 1;
    let max_n = (1usize << max_depth).min(64);
    let n = tc.draw(gs::integers::<usize>().min_value(min_n).max_value(max_n));
    let mut rng = SplitMix64::new(tc.draw(gs::integers::<u64>()));

    let mut counts = [0u64; MAX_SYMBOLS];
    for slot in counts.iter_mut().take(n) {
        *slot = 1 + (rng.next_u64() % 100_000);
    }
    let active: Vec<(u8, u64)> = (0..n).map(|s| (s as u8, counts[s])).collect();
    let tree = PivcoTree::from_histogram_with_max_depth(
        &counts,
        PivcoTreeMode::OrderPreserving,
        false,
        max_depth,
    )
    .expect("OP tree should succeed");
    assert!(tree.is_order_preserving());
    verify_tree_kraft_and_depth(&tree, &counts, MAX_SYMBOLS, max_depth);
    assert_eq!(
        weighted_path_len(&tree, &counts),
        reference_limited_alphabetic_cost(&active, max_depth),
        "n={n} max_depth={max_depth}"
    );

    // Wide alphabet (`129..=256`, `max_depth = 9`) also skips unconstrained stage.
    let n_wide = tc.draw(gs::integers::<usize>().min_value(129).max_value(256));
    let mut wide_counts = [0u64; MAX_SYMBOLS];
    for slot in wide_counts.iter_mut().take(n_wide) {
        *slot = 500 + (rng.next_u64() % 80_000);
    }
    let wide_active: Vec<(u8, u64)> = (0..n_wide).map(|s| (s as u8, wide_counts[s])).collect();
    let wide_tree = PivcoTree::from_histogram_with_max_depth(
        &wide_counts,
        PivcoTreeMode::OrderPreserving,
        false,
        9,
    )
    .expect("OP wide tree should succeed");
    assert!(wide_tree.is_order_preserving());
    verify_tree_kraft_and_depth(&wide_tree, &wide_counts, MAX_SYMBOLS, 9);
    assert!(
        weighted_path_len(&wide_tree, &wide_counts) <= greedy_alphabetic_cost(&wide_active, 0, 9)
    );
}

#[hegel::test(prop_settings())]
fn prop_tree_huffman_radix_sort_and_kraft_clamping(tc: TestCase) {
    let n_syms = tc.draw(gs::integers::<usize>().min_value(1).max_value(256));
    let weight_kind = tc.draw(gs::integers::<u8>().min_value(0).max_value(2));
    let max_depth = tc.draw(gs::integers::<u8>().min_value(1).max_value(MAX_CODE_LEN));
    let step = (tc.draw(gs::integers::<usize>().min_value(0).max_value(127)) * 2 + 1) & 0xFF;
    let offset = tc.draw(gs::integers::<usize>().min_value(0).max_value(255));
    let mut rng = SplitMix64::new(tc.draw(gs::integers::<u64>()));

    let mut counts = [0u64; 256];
    for i in 0..n_syms {
        let sym = (i * step + offset) & 0xFF;
        counts[sym] = match weight_kind {
            // Tie-heavy power-of-two weights.
            0 => 1u64 << (rng.next_u64() % 14),
            // Arbitrary wide weights.
            1 => 1 + (rng.next_u64() % 10_000_000),
            // Extreme `u64::MAX`-scale weights (`>= 2^56`).
            _ => (u64::MAX - (i as u64 % 5)) >> (i % 4),
        };
    }

    let got =
        PivcoTree::from_histogram_with_max_depth(&counts, PivcoTreeMode::Huffman, true, max_depth)
            .expect("Huffman tree construction should succeed")
            .code_lens();
    let expected = reference_huffman_lens(&counts, max_depth);
    assert_eq!(
        got, expected,
        "n={n_syms}, weight_kind={weight_kind}, md={max_depth}"
    );
}
