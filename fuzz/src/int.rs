// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Integer-codec round trips.

use std::mem::MaybeUninit;

use arbitrary::Result;
use arbitrary::Unstructured;
use pivco::BlockReader;
use pivco::DecodeWorkspace;
use pivco::IntTree;
use pivco::PivcoOptions;
use pivco::PivcoTreeMode;
use pivco::RankPredicate;
use pivco::Validity;
use pivco::encode_primitive_slice;
use pivco::validate_block_headers;

use crate::KernelCapGuard;
use crate::bytes::check_tree;
use crate::bytes::pack_bits;
use crate::generate;
use crate::generate::Dist;
use crate::generate::FuzzMarkers;
use crate::generate::SplitMix64;
use crate::spec::IntBuffers;
use crate::spec::POW2_SYMS;
use crate::spec::base_value;
use crate::spec::extra_bits;
use crate::spec::pow2_bin;

/// Most values a generated integer stream holds: four blocks of the largest size.
pub const MAX_LEN: usize = 4 << 13;

/// Borrowed integer buffers and their host metadata: what a host such as Vortex stores.
#[derive(Clone, Copy)]
pub struct IntView<'a> {
    pub tree: &'a IntTree,
    pub block_shift: u8,
    pub last_block_len: u16,
    pub block_headers: &'a [u8],
    pub tree_payload: &'a [u8],
    pub raw_bits: &'a [u8],
}

impl<'a> IntView<'a> {
    pub fn num_blocks(&self) -> usize {
        if self.last_block_len == 0 {
            0
        } else {
            self.block_headers.len() / pivco::block_header_stride(self.tree.has_extra_bits()) - 1
        }
    }

    pub fn is_empty(&self) -> bool {
        self.last_block_len == 0
    }

    pub fn len(&self) -> usize {
        match self.num_blocks() {
            0 => 0,
            b => ((b - 1) << self.block_shift) + usize::from(self.last_block_len),
        }
    }

    /// Validates the buffers as a host must before reading them.
    pub fn validate(&self) -> pivco::Result<()> {
        validate_block_headers(
            self.block_headers,
            self.tree_payload.len(),
            self.raw_bits.len(),
            0,
            0,
            self.num_blocks(),
            self.tree.has_extra_bits(),
        )
    }

    /// A reader over values `start..start + len`, sliced the way a host slices: headers from the
    /// first block covered, base offsets from that block's header.
    pub fn reader(&self, start: usize, len: usize) -> BlockReader<'a> {
        let stride = pivco::block_header_stride(self.tree.has_extra_bits());
        let bv = 1usize << self.block_shift;
        let (b0, b1) = if len == 0 {
            (0, 0)
        } else {
            (start / bv, (start + len - 1) / bv)
        };
        let headers = if self.num_blocks() == 0 {
            &[][..]
        } else {
            &self.block_headers[b0 * stride..(b1 + 2) * stride]
        };
        let base = if headers.is_empty() {
            pivco::PivcoBlockOffset {
                tree_byte_offset: 0,
                raw_word_offset: 0,
            }
        } else {
            pivco::PivcoBlockOffset::read_at(headers, 0, self.tree.has_extra_bits())
        };
        let last_block_len = if b1 + 1 == self.num_blocks() {
            self.last_block_len
        } else {
            bv as u16
        };
        BlockReader {
            tree: self.tree,
            headers_bytes: headers,
            tree_payload: &self.tree_payload[base.tree_byte_offset as usize..],
            raw_bits: &self.raw_bits[base.raw_word_offset as usize * 8..],
            tree_base_offset: base.tree_byte_offset,
            raw_base_word_offset: base.raw_word_offset,
            block_shift: self.block_shift,
            offset: (start % bv) as u16,
            len,
            last_block_len: if len == 0 { 0 } else { last_block_len },
        }
    }
}

/// Decodes every value a reader covers.
pub fn decode_all(reader: &BlockReader<'_>, ws: &mut DecodeWorkspace) -> pivco::Result<Vec<u64>> {
    let mut out = vec![MaybeUninit::<u64>::uninit(); reader.len];
    let bv = reader.block_values();
    let offset = usize::from(reader.offset);
    let end = offset + reader.len;
    let mut pos = 0;
    for b in 0..reader.num_blocks() {
        let lo = if b == 0 { offset } else { 0 };
        let hi = (end - b * bv).min(bv);
        reader.decode_range_into(b, lo, hi, ws, &mut out[pos..pos + hi - lo], |v| v)?;
        pos += hi - lo;
    }
    assert_eq!(pos, reader.len);
    // SAFETY: `decode_range_into` wrote each of `out[..pos]`, and `pos == out.len()`.
    Ok(out
        .into_iter()
        .map(|v| unsafe { v.assume_init() })
        .collect())
}

/// Property 1 for integers: valid buffers decode to the values they were written from, through
/// full, sliced, point and predicate reads, and those values re-encode and decode back.
pub fn valid_int(data: &[u8]) -> bool {
    let mut u = Unstructured::new(data);
    let Ok(cap) = generate::kernel_cap(&mut u) else {
        return false;
    };
    let _cap = KernelCapGuard::set(cap);
    let Ok(Some((spec_tree, values, buffers))) = valid_int_case(&mut u) else {
        return false;
    };

    let tree = IntTree::from_bytes(&buffers.tree).expect("valid Pow2-Bin tree must parse");
    check_tree(&spec_tree, &buffers.tree, &tree);
    assert_eq!(tree.has_extra_bits(), buffers.has_extra_bits);
    let max_ebits = spec_tree
        .leaves()
        .into_iter()
        .map(extra_bits)
        .max()
        .unwrap_or(0);
    assert_eq!(u32::from(tree.max_ebits()), max_ebits);

    let view = IntView {
        tree: &tree,
        block_shift: buffers.block_shift,
        last_block_len: buffers.last_block_len,
        block_headers: &buffers.block_headers,
        tree_payload: &buffers.tree_payload,
        raw_bits: &buffers.raw_bits,
    };
    assert_eq!(view.len(), values.len());
    view.validate().expect("valid buffers must validate");
    check_view(&mut u, &view, &values);

    // Re-encode the decoded values as several integer types.
    if let Ok(opts) = int_options(&mut u) {
        roundtrip_u64(&values, opts);
    }
    true
}

pub fn valid_int_case(
    u: &mut Unstructured<'_>,
) -> Result<Option<(crate::spec::Node, Vec<u64>, IntBuffers)>> {
    let tree = generate::tree(u, POW2_SYMS)?;
    let block_shift = u.int_in_range(10..=13)?;
    let len = generate::pick_size(u, &[0, 1, 1_024, 1_025, 8_192, 20_000], 0..=MAX_LEN)?;
    let leaves = tree.leaves();
    let dist = Dist::arbitrary(u, leaves.len())?;
    let mut raw = SplitMix64::new(u.arbitrary()?);
    let raw_mode = u.int_in_range(0..=2u8)?;
    let values: Vec<u64> = dist
        .sample(leaves.len(), len, 0)
        .into_iter()
        .map(|i| {
            let s = leaves[i];
            let e = extra_bits(s);
            let r = match raw_mode {
                0 => raw.next_u64(),
                1 => 0,
                _ => u64::MAX,
            };
            base_value(s) | (r & ((1u64 << e) - 1))
        })
        .collect();
    let mut markers = FuzzMarkers::arbitrary(u)?;
    Ok(IntBuffers::write(&tree, block_shift, &values, &mut markers)
        .ok()
        .map(|b| (tree, values, b)))
}

/// Full, sliced, point and predicate reads of `view` against `values`.
fn check_view(u: &mut Unstructured<'_>, view: &IntView<'_>, values: &[u64]) {
    let len = values.len();
    let mut ws = DecodeWorkspace::for_tree(view.tree, 1 << view.block_shift);
    let full = view.reader(0, len);
    assert!(
        decode_all(&full, &mut ws).expect("decode") == values,
        "full decode"
    );

    let start = u.int_in_range(0..=len).unwrap_or(0);
    let n = u.int_in_range(0..=len - start).unwrap_or(0);
    let slice = view.reader(start, n);
    assert!(
        decode_all(&slice, &mut ws).expect("sliced decode") == values[start..start + n],
        "decode of {start}..{}",
        start + n
    );

    let bv = 1usize << view.block_shift;
    if len > 0 {
        for _ in 0..4 {
            let i = u.int_in_range(0..=len - 1).unwrap_or(0);
            let got = full
                .decode_value_at(i / bv, i % bv)
                .expect("decode_value_at");
            assert_eq!(got, values[i], "decode_value_at({i})");
        }
    }

    // Rank predicates on the slice, against the symbols' ranks.
    let leaves = view.tree.rank_to_sym();
    let rank = |v: u64| {
        let s = pow2_bin(v).0;
        leaves
            .iter()
            .position(|&l| l == s)
            .expect("value's symbol is a leaf") as u8
    };
    let r: u8 = u.int_in_range(0..=leaves.len() - 1).unwrap_or(0) as u8;
    let negate: bool = u.arbitrary().unwrap_or(false);
    let (pred, f): (RankPredicate, fn(u8, u8) -> bool) = if u.arbitrary().unwrap_or(false) {
        (RankPredicate::Eq(r), |a, b| a == b)
    } else {
        (RankPredicate::Lt(r), |a, b| a < b)
    };
    let mask = slice
        .evaluate_spine_predicate(pred, negate)
        .expect("spine predicate");
    let want = pack_bits(
        values[start..start + n]
            .iter()
            .map(|&v| f(rank(v), r) ^ negate),
    );
    assert!(
        mask.len() >= want.len() && mask[..want.len()] == want[..],
        "{pred:?} negate={negate} on {start}..{}",
        start + n
    );
}

/// Arbitrary encoder options.
pub fn int_options(u: &mut Unstructured<'_>) -> Result<PivcoOptions> {
    let mut opts = *u.choose(&[
        PivcoOptions::pha(),
        PivcoOptions::ph(),
        PivcoOptions::op_pha(),
    ])?;
    opts.allow_flat = u.arbitrary()?;
    opts.block_shift = *u.choose(&[0, 10, 11, 12, 13])?;
    Ok(opts)
}

/// Encodes, validates and decodes `values`, checking every valid position. Returns `false` when
/// the encoder rejected the input, which it must do exactly for negative valid values.
fn roundtrip<T>(values: &[T], is_signed: bool, validity: Validity<'_>, opts: PivcoOptions) -> bool
where
    T: Copy + num_traits::AsPrimitive<i64> + num_traits::AsPrimitive<u64>,
{
    let valid = |i: usize| match validity {
        Validity::AllValid => true,
        Validity::AllInvalid => false,
        Validity::Bitmask { bytes, bit_offset } => {
            let b = bit_offset + i;
            (bytes[b / 8] >> (b % 8)) & 1 == 1
        }
    };
    let negative = is_signed && (0..values.len()).any(|i| valid(i) && AsI64::to_i64(values[i]) < 0);
    let enc = match encode_primitive_slice(values, is_signed, validity, opts) {
        Ok(enc) => {
            assert!(!negative, "encoded a negative valid value");
            enc
        }
        Err(e) => {
            assert!(negative, "encode failed: {e}");
            return false;
        }
    };
    pivco::FormatFeatures::from_bits(enc.features.bits()).expect("own features are supported");
    if opts.tree_mode == PivcoTreeMode::OrderPreserving {
        assert!(enc.tree.is_order_preserving());
    }
    let headers: Vec<u8> = enc
        .block_headers
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let raw: Vec<u8> = enc.raw_bits.iter().flat_map(|w| w.to_le_bytes()).collect();
    let tree_bytes = enc.tree.to_bytes();
    let tree = IntTree::from_bytes(&tree_bytes).expect("own tree parses");
    assert!(tree == enc.tree, "tree does not survive serialization");
    let view = IntView {
        tree: &tree,
        block_shift: enc.block_shift,
        last_block_len: enc.last_block_len,
        block_headers: &headers,
        tree_payload: &enc.tree_payload,
        raw_bits: &raw,
    };
    assert_eq!(view.len(), values.len());
    view.validate().expect("own buffers validate");
    let mut ws = DecodeWorkspace::for_tree(&tree, 1 << enc.block_shift);
    let decoded = decode_all(&view.reader(0, values.len()), &mut ws).expect("own buffers decode");
    for (i, (&d, &v)) in decoded.iter().zip(values).enumerate() {
        if valid(i) {
            let want: u64 = num_traits::AsPrimitive::<u64>::as_(v);
            let want = if is_signed {
                AsI64::to_i64(v) as u64
            } else {
                want
            };
            assert_eq!(d, want, "value {i}");
        } else {
            assert!(
                pow2_bin(d).0 < 32,
                "null {i} decoded to {d}, which has raw bits"
            );
        }
    }
    true
}

/// Sign-extending conversion, which `AsPrimitive<i64>` gives for signed types.
trait AsI64 {
    fn to_i64(self) -> i64;
}

impl<T: num_traits::AsPrimitive<i64>> AsI64 for T {
    fn to_i64(self) -> i64 {
        self.as_()
    }
}

fn roundtrip_u64(values: &[u64], opts: PivcoOptions) {
    assert!(roundtrip(values, false, Validity::AllValid, opts));
    let max = values.iter().copied().max().unwrap_or(0);
    if max <= u64::from(u32::MAX) {
        let v: Vec<u32> = values.iter().map(|&v| v as u32).collect();
        assert!(roundtrip(&v, false, Validity::AllValid, opts));
    }
    if max <= i64::MAX as u64 {
        let v: Vec<i64> = values.iter().map(|&v| v as i64).collect();
        assert!(roundtrip(&v, true, Validity::AllValid, opts));
    }
}

/// Property 2 for integers: values of every integer type, width and null pattern encode and
/// decode back to themselves.
pub fn int_roundtrip(data: &[u8]) -> bool {
    let mut u = Unstructured::new(data);
    let Ok(cap) = generate::kernel_cap(&mut u) else {
        return false;
    };
    let _cap = KernelCapGuard::set(cap);
    let Ok(opts) = int_options(&mut u) else {
        return false;
    };
    let Ok(len) = generate::pick_size(&mut u, &[0, 1, 100, 1_024, 4_097, 20_000], 0..=MAX_LEN)
    else {
        return false;
    };
    let Ok(raw) = int_values(&mut u, len) else {
        return false;
    };
    let Ok(validity_kind) = u.int_in_range(0..=3u8) else {
        return false;
    };
    let bit_offset = u.int_in_range(0..=7usize).unwrap_or(0);
    let density = u.int_in_range(0..=4u8).unwrap_or(0);
    let mut rng = SplitMix64::new(u.arbitrary().unwrap_or(0));
    let mask: Vec<u8> = (0..(len + bit_offset).div_ceil(8))
        .map(|_| match density {
            0 => 0,
            1 => 0xFF,
            2 => rng.next_u64() as u8,
            3 => (rng.next_u64() & rng.next_u64() & rng.next_u64()) as u8,
            _ => !(rng.next_u64() & rng.next_u64() & rng.next_u64()) as u8,
        })
        .collect();
    let validity = match validity_kind {
        0 | 1 => Validity::AllValid,
        2 => Validity::AllInvalid,
        _ => Validity::Bitmask {
            bytes: &mask,
            bit_offset,
        },
    };
    let Ok(ty) = u.int_in_range(0..=7u8) else {
        return false;
    };
    macro_rules! run {
        ($t:ty, $signed:expr) => {{
            let v: Vec<$t> = raw.iter().map(|&x| x as $t).collect();
            roundtrip(&v, $signed, validity, opts);
        }};
    }
    match ty {
        0 => run!(u8, false),
        1 => run!(u16, false),
        2 => run!(u32, false),
        3 => run!(u64, false),
        4 => run!(i8, true),
        5 => run!(i16, true),
        6 => run!(i32, true),
        _ => run!(i64, true),
    }
    true
}

/// `len` raw `u64` patterns, truncated to the column type by the caller: small values, values at
/// every Pow2-Bin boundary, random values of one bit width, and runs.
fn int_values(u: &mut Unstructured<'_>, len: usize) -> Result<Vec<u64>> {
    let mut rng = SplitMix64::new(u.arbitrary()?);
    let width = u.int_in_range(0..=64u32)?;
    let mask = if width == 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    let mode = u.int_in_range(0..=5u8)?;
    let alphabet = u.int_in_range(1..=POW2_SYMS)?;
    let dist = Dist::arbitrary(u, alphabet)?;
    Ok(match mode {
        // Random values of one width.
        0 => (0..len).map(|_| rng.next_u64() & mask).collect(),
        // Values at a boundary of a Pow2-Bin bucket: 2^k - 1, 2^k, 3 * 2^(k-1) and nearby.
        1 => (0..len)
            .map(|_| {
                let k = rng.below(64) as u32;
                let b = 1u64 << k;
                match rng.below(5) {
                    0 => b - 1,
                    1 => b,
                    2 => b | (b >> 1),
                    3 => b.wrapping_add(rng.below(4)),
                    _ => b | (b >> 1).wrapping_sub(1),
                }
            })
            .collect(),
        // A skewed or run-length mix of Pow2-Bin symbols, with random raw bits.
        2 | 3 => dist
            .sample(alphabet, len, 0)
            .into_iter()
            .map(|s| {
                let s = s as u8;
                base_value(s) | (rng.next_u64() & ((1u64 << extra_bits(s)) - 1))
            })
            .collect(),
        // One constant.
        4 => vec![rng.next_u64() & mask; len],
        // Direct from fuzzer bytes, eight per value.
        _ => {
            let bytes = u.bytes(u.len().min(len * 8))?;
            let mut v: Vec<u64> = bytes
                .chunks(8)
                .map(|c| {
                    let mut w = [0u8; 8];
                    w[..c.len()].copy_from_slice(c);
                    u64::from_le_bytes(w) & mask
                })
                .collect();
            v.resize(len, 0);
            v
        }
    })
}
