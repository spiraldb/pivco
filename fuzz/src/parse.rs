// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Untrusted input: every parser and decoder must return an error, never panic, read out of
//! bounds or allocate without bound, whatever bytes it is given.

use arbitrary::Unstructured;
use pivco::BitmapMarker;
use pivco::BytePredicate;
use pivco::ContainerHeader;
use pivco::DecodeWorkspace;
use pivco::EncodedBytes;
use pivco::FormatFeatures;
use pivco::IntTree;
use pivco::PivcoTree;
use pivco::RankPredicate;
use pivco::TreeOpcode;

use crate::KernelCapGuard;
use crate::bytes::ValidBytes;
use crate::generate;
use crate::int::IntView;
use crate::int::decode_all;

/// Largest decoded length the untrusted targets decode in full. Larger claims are still parsed,
/// so their validation runs, but not decoded.
const MAX_DECODE: usize = 1 << 20;

/// Feeds `data` to the byte container readers.
pub fn byte_container(data: &[u8]) {
    let _ = ContainerHeader::parse(data);
    let Ok(len) = pivco::decompressed_len(data) else {
        return;
    };
    let mut out = vec![0u8; len.min(MAX_DECODE)];
    let res = pivco::decompress_bytes_into(data, &mut out);
    if len > MAX_DECODE {
        assert!(res.is_err(), "decoded {len} bytes into a smaller buffer");
    }
    // A container holds at most one block per 4-byte offset, so a longer claimed length is
    // invalid, and the one-shot decoder must reject it before allocating anything that size.
    if len / pivco::MAX_BYTE_BLOCK_SIZE > data.len() / 4 {
        assert!(pivco::decompress_bytes(data).is_err());
    } else if len <= MAX_DECODE {
        let one_shot = pivco::decompress_bytes(data);
        assert_eq!(
            res.is_ok(),
            one_shot.is_ok(),
            "decoders disagree on validity"
        );
        if let Ok(v) = one_shot {
            assert!(v == out, "decoders disagree on values");
        }
    }
    if let Ok(enc) = EncodedBytes::from_bytes(data) {
        assert_eq!(
            enc.to_bytes().ok().as_deref(),
            Some(data),
            "parse is not exact"
        );
        if enc.len() <= MAX_DECODE {
            let decoded = enc.decode();
            assert_eq!(
                decoded.is_ok(),
                res.is_ok(),
                "EncodedBytes disagrees on validity"
            );
            for i in [0, enc.len() / 2, enc.len().saturating_sub(1)] {
                let _ = enc.get(i);
            }
            let _ = enc.decode_range(enc.len() / 3, enc.len() / 2);
            for pred in [
                BytePredicate::Eq(data[0]),
                BytePredicate::Lt(data[data.len() - 1]),
            ] {
                let _ = enc.evaluate_predicate(pred);
            }
        }
    }
}

/// Little-endian framing for the `parse` inputs, so that seeds are easy to write: reads past the
/// end give zeros and empty slices.
pub struct Frame<'a>(pub &'a [u8]);

impl<'a> Frame<'a> {
    pub fn bytes(&mut self, n: usize) -> &'a [u8] {
        let (head, rest) = self.0.split_at(n.min(self.0.len()));
        self.0 = rest;
        head
    }

    pub fn u16(&mut self) -> u16 {
        let mut b = [0u8; 2];
        let head = self.bytes(2);
        b[..head.len()].copy_from_slice(head);
        u16::from_le_bytes(b)
    }

    pub fn u32(&mut self) -> u32 {
        let mut b = [0u8; 4];
        let head = self.bytes(4);
        b[..head.len()].copy_from_slice(head);
        u32::from_le_bytes(b)
    }

    /// A `u32` length, then that many bytes.
    pub fn slice(&mut self) -> &'a [u8] {
        let n = self.u32() as usize;
        self.bytes(n)
    }
}

/// Feeds `data` to the tree parsers, the field parsers and the single-block decoders.
///
/// Framing: tree (`u32` length and bytes), `block_len - 1` (`u16`, mod 32,768), the position to
/// read (`u16`), then the block payload.
pub fn tree_and_block(data: &[u8]) {
    let mut f = Frame(data);
    let tree_bytes = f.slice();
    let block_len = usize::from(f.u16() & 0x7FFF) + 1;
    let pos = usize::from(f.u16()) % block_len;
    let wire = f.0;

    if let Some(&b) = tree_bytes.first() {
        if let Ok(op) = TreeOpcode::from_byte(b) {
            assert_eq!(op.to_byte(), b);
        }
        if let Ok(m) = BitmapMarker::from_byte(b) {
            assert_eq!(m.to_byte(), b);
        }
        let _ = FormatFeatures::from_bits(u64::from(b));
    }
    if let Ok(t) = IntTree::from_bytes(tree_bytes) {
        assert!(
            t.rank_to_sym()
                .iter()
                .all(|&s| usize::from(s) < pivco::MAX_SYMS)
        );
    }
    let Ok(tree) = PivcoTree::from_bytes(tree_bytes) else {
        return;
    };
    assert!(tree.to_bytes() == tree_bytes, "tree parse is not exact");
    let mut dec = pivco::ByteDecoder::new();
    let full = dec
        .decode_block_slice(&tree, wire, block_len)
        .map(<[u8]>::to_vec);
    let one = pivco::decode_symbol_at(&tree, wire, block_len, pos);
    if let (Ok(full), Ok(one)) = (&full, &one) {
        assert_eq!(full[pos], *one, "point read disagrees with block decode");
    }
}

/// Feeds `data`, split into a tree, host metadata and three buffers, to the integer readers.
///
/// Framing: tree (`u32` length and bytes), `block_shift - 10` (`u16`, mod 4), `last_block_len`
/// (`u16`), block headers and tree payload (each a `u32` length and bytes), 8 bytes that pick the
/// slice to read, then the raw bits.
pub fn int_buffers(data: &[u8]) {
    let mut f = Frame(data);
    let tree_bytes = f.slice();
    let block_shift = 10 + (f.u16() % 4) as u8;
    let last_block_len = f.u16();
    let headers = f.slice();
    let payload = f.slice();
    let slice_at = f.bytes(8);
    let raw = f.0;
    let Ok(tree) = IntTree::from_bytes(tree_bytes) else {
        return;
    };
    let stride = pivco::block_header_stride(tree.has_extra_bits());
    if headers.len() % stride != 0
        || (last_block_len == 0) != headers.is_empty()
        || usize::from(last_block_len) > 1 << block_shift
    {
        return;
    }
    run_int(
        &IntView {
            tree: &tree,
            block_shift,
            last_block_len,
            block_headers: headers,
            tree_payload: payload,
            raw_bits: raw,
        },
        &mut Unstructured::new(slice_at),
    );
}

/// Validates, then reads, a view a host would accept.
fn run_int(view: &IntView<'_>, u: &mut Unstructured<'_>) {
    if view.validate().is_err() {
        return;
    }
    let len = view.len();
    if len > MAX_DECODE {
        return;
    }
    let mut ws = DecodeWorkspace::for_tree(view.tree, 1 << view.block_shift);
    let full = view.reader(0, len);
    let decoded = decode_all(&full, &mut ws);
    let bv = 1usize << view.block_shift;
    if len > 0 {
        for i in [0, len / 2, len - 1] {
            let one = full.decode_value_at(i / bv, i % bv);
            if let (Ok(d), Ok(one)) = (&decoded, one) {
                assert_eq!(d[i], one, "point read disagrees with decode at {i}");
            }
        }
    }
    let start = u.int_in_range(0..=len).unwrap_or(0);
    let n = u.int_in_range(0..=len - start).unwrap_or(0);
    let slice = view.reader(start, n);
    if let (Ok(d), Ok(s)) = (&decoded, decode_all(&slice, &mut ws)) {
        assert!(s == d[start..start + n], "sliced decode disagrees");
    }
    let leaves = view.tree.rank_to_sym().len() as u8;
    for pred in [RankPredicate::Eq(leaves / 2), RankPredicate::Lt(leaves / 2)] {
        let _ = slice.evaluate_spine_predicate(pred, false);
    }
}

/// Raw bytes into every parser. The first byte picks the parser, so one corpus covers them all,
/// and a seed corpus of valid streams starts each one near the valid region.
pub fn parse(data: &[u8]) {
    let Some((&which, rest)) = data.split_first() else {
        return;
    };
    match which % 3 {
        0 => byte_container(rest),
        1 => tree_and_block(rest),
        _ => int_buffers(rest),
    }
}

/// One corruption of a valid stream.
#[derive(Debug, arbitrary::Arbitrary)]
enum Corruption {
    FlipBit(u32),
    SetByte(u32, u8),
    Truncate(u32),
    Insert(u32, u8),
    Remove(u32),
}

fn corrupt(bytes: &mut Vec<u8>, u: &mut Unstructured<'_>) {
    let n = u.int_in_range(1..=4).unwrap_or(1);
    for _ in 0..n {
        let Ok(c) = u.arbitrary::<Corruption>() else {
            return;
        };
        let at = |i: u32, len: usize| (i as usize) % len.max(1);
        match c {
            Corruption::FlipBit(i) if !bytes.is_empty() => {
                let i = i as usize % (bytes.len() * 8);
                bytes[i / 8] ^= 1 << (i % 8);
            }
            Corruption::SetByte(i, b) if !bytes.is_empty() => {
                let i = at(i, bytes.len());
                bytes[i] = b;
            }
            Corruption::Truncate(i) => bytes.truncate(at(i, bytes.len())),
            Corruption::Insert(i, b) => {
                let i = at(i, bytes.len() + 1);
                bytes.insert(i, b);
            }
            Corruption::Remove(i) if !bytes.is_empty() => {
                bytes.remove(at(i, bytes.len()));
            }
            _ => {}
        }
    }
}

/// A valid byte container with a few corruptions: reaches the checks deep in the decoder that
/// random bytes rarely get past the header to see.
pub fn corrupt_bytes(data: &[u8]) -> bool {
    let mut u = Unstructured::new(data);
    let Ok(cap) = generate::kernel_cap(&mut u) else {
        return false;
    };
    let _cap = KernelCapGuard::set(cap);
    let Ok(Some(case)) = ValidBytes::arbitrary(&mut u) else {
        return false;
    };
    let mut bytes = case.container;
    corrupt(&mut bytes, &mut u);
    byte_container(&bytes);
    true
}
