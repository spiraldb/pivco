// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Descriptor layout shared by the host planner and device kernels.

use crate::tree::{ChildSpec, PivcoNode};

/// A reference with this bit set encodes a literal symbol in the low byte.
pub const LEAF: u32 = 1 << 31;

/// Device ABI: 32 bytes. Kinds: fill=0, flat=depth (2..8), raw=16,
/// sparse ones/zeros=17/18, rANS=32+table+16*flip, bypass=64,
/// raw block copy=9, vertical flat=128+depth (2..7).
/// Child references have bit 31 set for a leaf symbol, otherwise index `nodes`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Node {
    /// Operation kind.
    pub kind: u32,
    /// Number of values, zero for inactive nodes.
    pub n: u32,
    /// Byte offset into the body buffer: the original payload for `DecodePlan::new`,
    /// the concatenated spans for `DecodePlan::batch`.
    pub src: u32,
    /// Flat symbol offset, sparse count, or rANS coded byte length.
    pub aux: u32,
    /// Left child, fill symbol, or bypass target.
    pub left: u32,
    /// Right child.
    pub right: u32,
    /// Offset into device bitmap words and exclusive word ranks.
    pub rank: u32,
    /// Expected population; `u32::MAX` when omitted by the wire format.
    pub expected_right: u32,
}

impl Node {
    pub(super) fn from_tree(node: &PivcoNode, base: u32, symbols: u32) -> Self {
        let child = |c| match c {
            ChildSpec::Leaf(sym) => LEAF | u32::from(sym),
            ChildSpec::Node(idx) => base + u32::from(idx),
        };
        let mut desc = Self {
            expected_right: u32::MAX,
            ..Self::default()
        };
        match *node {
            PivcoNode::SingleLeaf { sym } => desc.left = u32::from(sym),
            PivcoNode::Flat {
                depth,
                base_rank,
                vertical,
            } => {
                desc.kind = u32::from(depth) + if vertical { 128 } else { 0 };
                desc.aux = symbols + u32::from(base_rank);
            }
            PivcoNode::Internal {
                left_child,
                right_child,
                ..
            } => {
                desc.left = child(left_child);
                desc.right = child(right_child);
            }
        }
        desc
    }

    /// True for a stored raw, sparse or rANS bitmap, excluding bypasses.
    #[must_use]
    pub const fn is_split(&self) -> bool {
        self.kind >= 16 && self.kind < 64
    }

    /// Both children are literal symbols, possibly after resolving bypasses.
    #[must_use]
    pub const fn has_leaf_children(&self) -> bool {
        self.left & self.right & LEAF != 0
    }

    /// Number of codes in complete vertical tiles before the packed tail.
    #[must_use]
    pub const fn vertical_len(&self) -> u32 {
        if self.kind < 128 {
            return 0;
        }
        let tile = crate::vertical::tile_len((self.kind & 127) as usize) as u32;
        self.n / tile * tile
    }
}

/// One independently schedulable tile of up to 1024 output bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Tile {
    /// Root reference.
    pub root: u32,
    /// Position in this compressed block.
    pub pos: u32,
    /// Absolute output offset.
    pub out: u32,
    /// Valid output bytes in the tile.
    pub n: u32,
}

impl Tile {
    /// Number of output bytes in a full tile.
    pub const BYTES: u32 = 1024;

    /// Split a contiguous run, preserving its source and output offsets.
    pub fn run(root: u32, pos: u32, out: u32, len: u32) -> impl Iterator<Item = Self> {
        (0..len.div_ceil(Self::BYTES)).map(move |i| {
            let offset = i * Self::BYTES;
            Self {
                root,
                pos: pos + offset,
                out: out + offset,
                n: (len - offset).min(Self::BYTES),
            }
        })
    }
}

// Device implementations reserve 1024 bitmap words for one block.
const _: () = {
    assert!(crate::MAX_BYTE_BLOCK_SIZE <= 1024 * 32);
    assert!(size_of::<Node>() == 32);
    assert!(size_of::<Tile>() == 16);
};
