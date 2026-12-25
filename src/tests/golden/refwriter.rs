// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! A reference writer for golden files, written from `FORMAT.md` rather than from the encoder.
//!
//! The encoder chooses each bitmap's marker by cost, so it never writes some encodings that
//! readers must accept, such as most rANS tables or a raw bitmap whose bits are all zero. This
//! writer takes the marker from a caller's policy instead. It shares only the scalar rANS
//! encoder with the crate, because the rANS bytes follow from the decoder's specification.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::BitmapMarker;
use crate::ContainerHeader;
use crate::FormatFeatures;
use crate::FormatVersion;
use crate::Result;
use crate::bitmap_rans::encode_static_byte_rans_scalar_into;

/// A parsed tree, kept separate from [`crate::PivcoTree`] so the writer does not depend on it.
pub(super) enum Node {
    Leaf(u8),
    Internal(Box<Node>, Box<Node>),
    Flat {
        depth: u8,
        vertical: bool,
        syms: Vec<u8>,
    },
}

impl Node {
    pub(super) fn parse(bytes: &[u8]) -> Self {
        let mut pos = 0;
        let node = Self::parse_at(bytes, &mut pos);
        assert_eq!(pos, bytes.len(), "trailing tree bytes");
        node
    }

    fn parse_at(bytes: &[u8], pos: &mut usize) -> Self {
        let op = bytes[*pos];
        *pos += 1;
        match op {
            0x00 => {
                *pos += 1;
                Self::Leaf(bytes[*pos - 1])
            }
            0x01 => {
                let left = Self::parse_at(bytes, pos);
                let right = Self::parse_at(bytes, pos);
                Self::Internal(Box::new(left), Box::new(right))
            }
            0x02..=0x08 | 0x12..=0x17 => {
                let depth = op & 0x0F;
                let n = 1usize << depth;
                let syms = bytes[*pos..*pos + n].to_vec();
                *pos += n;
                Self::Flat {
                    depth,
                    vertical: op & 0x10 != 0,
                    syms,
                }
            }
            _ => panic!("reserved opcode {op:#x}"),
        }
    }

    fn contains(&self, sym: u8) -> bool {
        match self {
            Self::Leaf(s) => *s == sym,
            Self::Internal(left, right) => left.contains(sym) || right.contains(sym),
            Self::Flat { syms, .. } => syms.contains(&sym),
        }
    }

    const fn is_leaf(&self) -> bool {
        matches!(self, Self::Leaf(_))
    }
}

/// What the policy knows about an internal node that receives `n > 0` values.
#[derive(Clone, Copy, Debug)]
pub(super) struct NodeCtx {
    /// Index of the block in the stream.
    pub block: usize,
    /// Depth of the node, the root being `0`.
    pub depth: u8,
    pub n: usize,
    pub n_right: usize,
}

/// The bitmap encoding to write for a node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Choice {
    /// `AllZero` or `AllOne` when the bitmap is constant, else `Raw`: what `PH` writes.
    Canonical,
    Raw,
    SparseOnes,
    SparseZeros,
    MaskedZeros,
    MaskedOnes,
    MaskedRepeat,
    Rans {
        flip: bool,
        table: u8,
    },
}

pub(super) type Policy<'a> = &'a dyn Fn(&NodeCtx) -> Choice;

/// The two spans of one block, and whether it is stored raw.
pub(super) struct Block {
    pub headers: Vec<u8>,
    pub body: Vec<u8>,
    pub raw: bool,
}

impl Block {
    /// Stores `values` uncompressed.
    pub(super) fn raw(values: &[u8]) -> Self {
        let mut body = values.to_vec();
        pad_to_4(&mut body);
        Self {
            headers: Vec::new(),
            body,
            raw: true,
        }
    }

    /// Codes `values` with `tree`, choosing each internal node's bitmap with `policy`.
    pub(super) fn coded(tree: &Node, values: &[u8], block: usize, policy: Policy<'_>) -> Self {
        let mut out = Self {
            headers: Vec::new(),
            body: Vec::new(),
            raw: false,
        };
        write_node(tree, values, 0, block, policy, &mut out);
        pad_to_4(&mut out.body);
        out
    }
}

fn pad_to_4(bytes: &mut Vec<u8>) {
    bytes.resize(bytes.len().next_multiple_of(4), 0);
}

fn write_node(
    node: &Node,
    values: &[u8],
    depth: u8,
    block: usize,
    policy: Policy<'_>,
    out: &mut Block,
) {
    if values.is_empty() {
        return;
    }
    match node {
        Node::Leaf(_) => {}
        Node::Flat {
            depth: d,
            vertical,
            syms,
        } => {
            let codes: Vec<u8> = values
                .iter()
                .map(|v| {
                    syms.iter()
                        .position(|s| s == v)
                        .expect("symbol in flat node") as u8
                })
                .collect();
            pack_flat(&codes, usize::from(*d), *vertical, &mut out.body);
        }
        Node::Internal(left, right) => {
            let bits: Vec<bool> = values.iter().map(|&v| right.contains(v)).collect();
            let n = bits.len();
            let n_right = bits.iter().filter(|&&b| b).count();
            let both_leaves = left.is_leaf() && right.is_leaf();
            let ctx = NodeCtx {
                block,
                depth,
                n,
                n_right,
            };
            let marker = match policy(&ctx) {
                Choice::Canonical if n_right == 0 => BitmapMarker::AllZero,
                Choice::Canonical if n_right == n => BitmapMarker::AllOne,
                Choice::Canonical | Choice::Raw => BitmapMarker::Raw,
                Choice::SparseOnes => BitmapMarker::SparseOnes,
                Choice::SparseZeros => BitmapMarker::SparseZeros,
                Choice::MaskedZeros => BitmapMarker::MaskedZeros,
                Choice::MaskedOnes => BitmapMarker::MaskedOnes,
                Choice::MaskedRepeat => BitmapMarker::MaskedRepeat,
                Choice::Rans { flip, table } => BitmapMarker::Rans { flip, table },
            };
            out.headers.push(marker.to_byte());
            if !matches!(marker, BitmapMarker::AllZero | BitmapMarker::AllOne) {
                if !both_leaves {
                    out.headers
                        .extend_from_slice(&(n_right as u16).to_le_bytes());
                }
                write_bitmap(marker, &bits, both_leaves, out);
            }
            let (lv, rv): (Vec<u8>, Vec<u8>) = values.iter().partition(|&&v| !right.contains(v));
            write_node(left, &lv, depth + 1, block, policy, out);
            write_node(right, &rv, depth + 1, block, policy, out);
        }
    }
}

fn write_bitmap(marker: BitmapMarker, bits: &[bool], both_leaves: bool, out: &mut Block) {
    let n = bits.len();
    let mut packed = vec![0u8; n.div_ceil(8)];
    for (i, _) in bits.iter().enumerate().filter(|(_, b)| **b) {
        packed[i / 8] |= 1 << (i % 8);
    }
    match marker {
        BitmapMarker::Raw => out.body.extend_from_slice(&packed),
        BitmapMarker::SparseOnes | BitmapMarker::SparseZeros => {
            let want = marker == BitmapMarker::SparseOnes;
            let positions: Vec<u16> = (0..n)
                .filter(|&i| bits[i] == want)
                .map(|i| i as u16)
                .collect();
            assert!(
                !positions.is_empty() && positions.len() * 64 <= n,
                "a sparse bitmap needs 1..=n/64 positions, got {} of {n}",
                positions.len()
            );
            if both_leaves {
                out.headers
                    .extend_from_slice(&(positions.len() as u16).to_le_bytes());
            }
            if out.body.len() & 1 == 1 {
                out.body.push(0);
            }
            for p in positions {
                out.body.extend_from_slice(&p.to_le_bytes());
            }
        }
        BitmapMarker::MaskedZeros | BitmapMarker::MaskedOnes | BitmapMarker::MaskedRepeat => {
            let mut mask = vec![0u8; packed.len().div_ceil(8)];
            let mut stored = Vec::new();
            for (i, &byte) in packed.iter().enumerate() {
                let other = match marker {
                    BitmapMarker::MaskedZeros => 0,
                    BitmapMarker::MaskedOnes if i == n / 8 => (1 << (n % 8)) - 1,
                    BitmapMarker::MaskedOnes => 0xFF,
                    _ if i == 0 => 0,
                    _ => packed[i - 1],
                };
                if byte != other {
                    mask[i / 8] |= 1 << (i % 8);
                    stored.push(byte);
                }
            }
            out.headers
                .extend_from_slice(&(stored.len() as u16).to_le_bytes());
            out.body.extend_from_slice(&mask);
            out.body.extend_from_slice(&stored);
        }
        BitmapMarker::Rans { flip, table } => {
            let mut words_rev = Vec::new();
            let states = encode_static_byte_rans_scalar_into(
                &packed,
                n,
                flip,
                usize::from(table),
                &mut words_rev,
            );
            let coded_len = 4 * states.len() + 2 * words_rev.len();
            out.headers.extend_from_slice(
                &u16::try_from(coded_len)
                    .expect("rANS fits u16")
                    .to_le_bytes(),
            );
            pad_to_4(&mut out.body);
            for s in states {
                out.body.extend_from_slice(&s.to_le_bytes());
            }
            for w in words_rev.iter().rev() {
                out.body.extend_from_slice(&w.to_le_bytes());
            }
        }
        BitmapMarker::AllZero | BitmapMarker::AllOne => unreachable!(),
    }
}

/// Packs `d`-bit codes horizontally, or in 64-lane vertical tiles followed by a horizontal tail.
fn pack_flat(codes: &[u8], d: usize, vertical: bool, out: &mut Vec<u8>) {
    let rows = 8 / gcd(8, d);
    let tile = 64 * rows;
    let tiles = if vertical { codes.len() / tile } else { 0 };
    for t in 0..tiles {
        let start = out.len();
        out.resize(start + tile * d / 8, 0);
        for (i, &code) in codes[t * tile..(t + 1) * tile].iter().enumerate() {
            for j in 0..d {
                if code >> j & 1 == 1 {
                    let p = i / 64 * d + j;
                    out[start + 64 * (p / 8) + i % 64] |= 1 << (p % 8);
                }
            }
        }
    }
    let tail = &codes[tiles * tile..];
    let start = out.len();
    out.resize(start + (tail.len() * d).div_ceil(8), 0);
    for (i, &code) in tail.iter().enumerate() {
        for j in 0..d {
            if code >> j & 1 == 1 {
                let p = i * d + j;
                out[start + p / 8] |= 1 << (p % 8);
            }
        }
    }
}

pub(super) const fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Serializes a byte container from its trees and blocks.
///
/// `block_trees` names the tree of each block and is empty for a single tree.
pub(super) fn assemble(
    len: usize,
    block_size: usize,
    trees: &[&[u8]],
    block_trees: &[u16],
    blocks: &[Block],
) -> Result<Vec<u8>> {
    let segmented = trees.len() > 1;
    let header = ContainerHeader {
        version: FormatVersion::V1,
        features: if segmented {
            FormatFeatures::SEGMENT_TREES
        } else {
            FormatFeatures::NONE
        },
        block_size: block_size as u16,
        len: len as u64,
        tree_len: trees[0].len() as u16,
    };
    let mut out = header.to_bytes()?.to_vec();
    out.extend_from_slice(trees[0]);
    if segmented {
        assert_eq!(block_trees.len(), blocks.len());
        out.extend_from_slice(&(trees.len() as u16 - 1).to_le_bytes());
        for tree in &trees[1..] {
            out.extend_from_slice(&(tree.len() as u16).to_le_bytes());
            out.extend_from_slice(tree);
        }
        for &t in block_trees {
            out.extend_from_slice(&t.to_le_bytes());
        }
    }
    if len == 0 {
        return Ok(out);
    }
    pad_to_4(&mut out);
    let (mut h, mut e) = (0u32, 0u32);
    out.extend_from_slice(&[0; 8]);
    for block in blocks {
        h += block.headers.len() as u32;
        e += block.body.len() as u32;
        let flag = if block.raw { 1 << 31 } else { 0 };
        out.extend_from_slice(&h.to_le_bytes());
        out.extend_from_slice(&(e | flag).to_le_bytes());
    }
    for block in blocks {
        out.extend_from_slice(&block.body);
    }
    for block in blocks {
        out.extend_from_slice(&block.headers);
    }
    Ok(out)
}
