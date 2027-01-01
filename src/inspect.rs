// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Byte-level layout of PIVCO streams, as the decoder's own parsers read them.
//!
//! The parsers in this crate take a `Trace` and report each field as they read it: its byte
//! range and what it decoded to. Decoding passes `()`, whose methods are empty and compile away.
//! [`inspect_bytes`] passes a recorder and runs the normal decode path, so the layout it returns
//! is exactly what the decoder read, with no second parser to keep in step with `FORMAT.md`.

use alloc::vec::Vec;

use crate::Error;
use crate::FormatFeatures;
use crate::FormatVersion;
use crate::PivcoTree;
use crate::Result;
use crate::bytes::ContainerView;
use crate::codec::DecodeWorkspace;
use crate::error::pivco_ensure;
use crate::tree::ChildSpec;
use crate::tree::MAX_SYMBOLS;
use crate::tree::PivcoNode;
use crate::wire::BitmapMarker;
use crate::wire::TreeOpcode;

/// Receives the fields a parser reads. Offsets are relative to the slice the parser was given.
pub(crate) trait Trace {
    /// Whether decoding must materialize the dense bitmap for `bitmap`.
    const WANTS_BITMAP: bool = false;

    /// The parser read `field` from `start..end`.
    #[inline]
    fn field(&mut self, _start: usize, _end: usize, _field: Field) {}

    /// A field relative to the start of the block's node headers.
    #[inline]
    fn header_field(&mut self, _start: usize, _end: usize, _field: Field) {}

    /// The block decoder reached tree node `node` (an index into the tree's nodes), which holds
    /// `n > 0` of the block's values. The node's own fields follow.
    #[inline]
    fn node(&mut self, _node: u16, _n: usize) {}

    /// The current internal node's bitmap sends `n_right` of its values to the right child.
    /// Reported when the payload states it: a constant marker or an `n_right` header.
    #[inline]
    fn routed(&mut self, _n_right: usize) {}

    /// Node `node` (an index into the tree's nodes) has the dense bitmap `bits`, LSB-first. Only
    /// bitmaps the payload codes are reported: constant ones are not.
    #[inline]
    fn bitmap(&mut self, _node: u16, _bits: &[u8]) {}

    /// Whether to report rANS lane steps. Asking for them runs the scalar rANS decoder.
    #[inline]
    fn wants_rans_steps(&self) -> bool {
        false
    }

    /// The rANS decoder produced bitmap byte `byte` from lane `byte % 32` in state `state`, then
    /// read renormalization word `word`, if it needed one.
    #[inline]
    fn rans_step(&mut self, _byte: usize, _state: u32, _word: Option<usize>) {}
}

impl Trace for () {}

/// A tree position: an indexed node (internal, flat or a single-leaf root), or a leaf under an
/// internal node, named by its symbol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeRef {
    /// Index into [`tree_nodes`].
    Node(u16),
    /// Leaf of this symbol.
    Leaf(u8),
}

impl From<ChildSpec> for NodeRef {
    fn from(child: ChildSpec) -> Self {
        match child {
            ChildSpec::Leaf(sym) => Self::Leaf(sym),
            ChildSpec::Node(idx) => Self::Node(idx),
        }
    }
}

/// What a byte range of a stream holds. Values are as the parser decoded them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Field {
    /// Byte container magic `PVCO`.
    Magic,
    /// Byte container version.
    Version(u8),
    /// Byte container reserved header bytes (must be zero).
    HeaderReserved,
    /// Byte container feature bits.
    Features(FormatFeatures),
    /// Byte container decoded length in bytes.
    Len(u64),
    /// Byte container length of the first tree.
    TreeLen(u16),
    /// Opcode of a tree node at `depth`.
    TreeOpcode {
        /// The node it starts.
        node: NodeRef,
        /// The parsed opcode.
        opcode: TreeOpcode,
        /// Depth of the node, the root being `0`.
        depth: u8,
    },
    /// Symbol of a leaf, and its rank (its position in code order).
    TreeSymbol {
        /// The symbol.
        sym: u8,
        /// Its rank.
        rank: u8,
    },
    /// The `2^depth` symbols of a flat subtree, in code order.
    FlatSymbols {
        /// The flat node.
        node: u16,
        /// Rank of its first symbol.
        base_rank: u8,
    },
    /// Segment trees: number of extra trees.
    ExtraTrees(u16),
    /// Segment trees: byte length of extra tree `tree`.
    ExtraTreeLen {
        /// Index of the tree, `1..`.
        tree: u16,
    },
    /// Segment trees: the tree that codes `block`.
    BlockTree {
        /// Block index.
        block: usize,
        /// Tree index.
        tree: u16,
    },
    /// Zero bytes padding the byte container to 4-byte alignment before `block_offsets`.
    OffsetsPad,
    /// Byte container: offset of block `entry` into the body buffer (`entry == blocks` is the end).
    BlockOffset {
        /// Entry index.
        entry: usize,
        /// Masked 4-byte-aligned offset in bytes (bits `0..=30`).
        offset: u32,
        /// Whether bit `31` (`RAW_BLOCK_BIT`) is set, flagging block `entry - 1` as raw.
        is_raw: bool,
    },
    /// A column-wide node header offset.
    HeaderOffset {
        /// Directory entry, including the final sentinel.
        entry: usize,
        /// Byte offset from the start of the node header buffer.
        offset: u32,
    },
    /// One-byte prefix in the block headers enabling experimental records.
    ExperimentalBlock,
    /// Flat record marker and the following preorder node index.
    ExperimentalFlat(u8),
    /// Codec byte in an experimental node header.
    ExperimentalCodec(crate::unstable::Codec),
    /// Encoded body length in bytes, stored as a little-endian u16.
    ExperimentalLen(u16),
    /// Encoded bytes in the body for an experimental bitmap or flat subtree.
    ExperimentalPayload {
        /// Codec selected by the node header.
        codec: crate::unstable::Codec,
        /// True for packed flat codes and false for a partition bitmap.
        flat: bool,
    },
    /// Marker byte of a node bitmap.
    BitmapMarker(BitmapMarker),
    /// Values the node sends to its right child, for a node that is not both leaves.
    NRight(u16),
    /// Raw bitmap bytes, LSB-first.
    RawBitmap,
    /// Sparse bitmap: pad byte aligning the positions to 2 bytes.
    SparsePad,
    /// Sparse bitmap: number of listed positions, stated when both children are leaves.
    SparseCount(u16),
    /// Sparse bitmap: ascending `u16` positions of the minority bits.
    SparsePositions,
    /// rANS bitmap: pad bytes aligning the lane states to 4 bytes.
    RansPad,
    /// rANS bitmap: byte length of the states and words.
    RansCodedLen(u16),
    /// rANS bitmap: 32 initial `u32` lane states.
    RansStates,
    /// rANS bitmap: `u16` renormalization words.
    RansWords,
    /// Packed codes of a flat subtree.
    FlatCodes,
    /// Raw uncompressed block payload bytes (flagged by bit 31 on the block's end offset).
    RawBlock,
    /// Zero bytes padding a block payload to a multiple of 4.
    BlockPad,
}

impl Field {
    /// Whether the field belongs to the block payload of one tree node.
    fn is_node_field(self) -> bool {
        matches!(
            self,
            Self::ExperimentalFlat(_)
                | Self::ExperimentalCodec(_)
                | Self::ExperimentalLen(_)
                | Self::ExperimentalPayload { .. }
                | Self::BitmapMarker(_)
                | Self::NRight(_)
                | Self::RawBitmap
                | Self::SparsePad
                | Self::SparseCount(_)
                | Self::SparsePositions
                | Self::RansPad
                | Self::RansCodedLen(_)
                | Self::RansStates
                | Self::RansWords
                | Self::FlatCodes
        )
    }
}

/// One field of a container, at `start..end`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    /// First byte.
    pub start: usize,
    /// One past the last byte.
    pub end: usize,
    /// What the bytes hold.
    pub field: Field,
    /// Tree the field belongs to or was decoded with.
    pub tree: Option<u16>,
    /// Block the field belongs to.
    pub block: Option<usize>,
    /// Tree node whose payload the field is part of.
    pub node: Option<u16>,
}

/// A tree node that received values in a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeVisit {
    /// Index into [`tree_nodes`].
    pub node: u16,
    /// Values the node holds in this block.
    pub n: usize,
    /// For an internal node, how many of them go right.
    pub n_right: Option<usize>,
}

/// One step of a rANS bitmap decode: lane `byte % 32` was in `state` and produced bitmap byte
/// `byte`, then read renormalization word `word` if it needed one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RansStep {
    /// Bitmap byte produced; bytes past the bitmap's end are the last stripe's padding.
    pub byte: usize,
    /// Lane state before the step.
    pub state: u32,
    /// Index of the `u16` word read after it.
    pub word: Option<usize>,
}

/// The dense bitmap of a node that the payload codes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeBitmap {
    /// Index into [`tree_nodes`].
    pub node: u16,
    /// `ceil(n / 8)` bytes, LSB-first: bit `i` is `1` when value `i` goes right.
    pub bits: Vec<u8>,
    /// For a rANS bitmap, the decoder's steps in order.
    pub rans_steps: Vec<RansStep>,
}

/// One decoded block.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BlockLayout {
    /// Tree that codes the block.
    pub tree: u16,
    /// Whether the block is stored as raw uncompressed bytes (`RAW_BLOCK_BIT`).
    pub is_raw: bool,
    /// Byte range of the node headers, including any experimental prefix.
    /// Raw blocks and ordinary flat and single-symbol roots have no headers.
    pub headers: (usize, usize),
    /// Byte range of the body, including trailing pad.
    pub body: (usize, usize),
    /// Nodes that received values, in wire order.
    pub visits: Vec<NodeVisit>,
    /// Dense bitmaps of the nodes whose bitmaps the payload codes, in plan order.
    pub bitmaps: Vec<NodeBitmap>,
    /// Decoded bytes.
    pub symbols: Vec<u8>,
}

/// The layout of a stream: every field the decoder read, the trees and the decoded blocks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    /// Fields in the order the decoder read them.
    pub regions: Vec<Region>,
    /// Parsed trees; a byte container with segment trees has more than one.
    pub trees: Vec<PivcoTree>,
    /// Decoded blocks.
    pub blocks: Vec<BlockLayout>,
    /// Why decoding stopped early, if it did. Everything before the error is still reported.
    pub error: Option<Error>,
}

/// A node of a parsed tree, as [`tree_nodes`] lists them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TreeNode {
    /// A root that is a single leaf.
    SingleLeaf {
        /// Its symbol.
        sym: u8,
    },
    /// An equal-depth flat subtree.
    Flat {
        /// Its depth.
        depth: u8,
        /// Its `2^depth` symbols in code order.
        symbols: Vec<u8>,
    },
    /// An internal node at `depth`.
    Internal {
        /// Its depth, the root being `0`.
        depth: u8,
        /// Its left child (bitmap bit `0`).
        left: NodeRef,
        /// Its right child (bitmap bit `1`).
        right: NodeRef,
    },
}

/// The nodes of `tree` in pre-order; index `i` is [`NodeRef::Node`]`(i)`.
#[must_use]
pub fn tree_nodes(tree: &PivcoTree) -> Vec<TreeNode> {
    tree.nodes
        .iter()
        .map(|node| match *node {
            PivcoNode::SingleLeaf { sym } => TreeNode::SingleLeaf { sym },
            PivcoNode::Flat {
                depth, base_rank, ..
            } => TreeNode::Flat {
                depth,
                symbols: tree.flat_c2s(base_rank)[..1usize << depth].to_vec(),
            },
            PivcoNode::Internal {
                tree_depth,
                left_child,
                right_child,
                ..
            } => TreeNode::Internal {
                depth: tree_depth,
                left: left_child.into(),
                right: right_child.into(),
            },
        })
        .collect()
}

/// Records the fields that the parsers report, at offsets in the container.
#[derive(Default)]
struct Recorder {
    /// Offset of the slice being parsed within the container.
    base: usize,
    header_base: usize,
    tree: Option<u16>,
    block: Option<usize>,
    node: Option<u16>,
    regions: Vec<Region>,
    visits: Vec<NodeVisit>,
    bitmaps: Vec<NodeBitmap>,
    rans_steps: Vec<RansStep>,
}

impl Recorder {
    /// Points later fields at `base..` of the container, for `tree` and `block`.
    fn at(&mut self, base: usize, tree: Option<u16>, block: Option<usize>) {
        self.base = base;
        self.tree = tree;
        self.block = block;
        self.node = None;
    }

    fn record(&mut self, base: usize, start: usize, end: usize, field: Field) {
        self.regions.push(Region {
            start: base + start,
            end: base + end,
            field,
            tree: self.tree,
            block: self.block,
            node: self.node.filter(|_| field.is_node_field()),
        });
    }
}

impl Trace for Recorder {
    const WANTS_BITMAP: bool = true;

    fn field(&mut self, start: usize, end: usize, field: Field) {
        self.record(self.base, start, end, field);
    }

    fn header_field(&mut self, start: usize, end: usize, field: Field) {
        self.record(self.header_base, start, end, field);
    }

    fn node(&mut self, node: u16, n: usize) {
        self.node = Some(node);
        self.visits.push(NodeVisit {
            node,
            n,
            n_right: None,
        });
    }

    fn routed(&mut self, n_right: usize) {
        if let Some(visit) = self.visits.last_mut() {
            visit.n_right = Some(n_right);
        }
    }

    fn bitmap(&mut self, node: u16, bits: &[u8]) {
        self.bitmaps.push(NodeBitmap {
            node,
            bits: bits.to_vec(),
            rans_steps: core::mem::take(&mut self.rans_steps),
        });
    }

    fn wants_rans_steps(&self) -> bool {
        true
    }

    fn rans_step(&mut self, byte: usize, state: u32, word: Option<usize>) {
        self.rans_steps.push(RansStep { byte, state, word });
    }
}

/// Offset of `part` within `whole`, which must contain it.
fn offset_in(whole: &[u8], part: &[u8]) -> usize {
    part.as_ptr().addr() - whole.as_ptr().addr()
}

/// Decodes a [`compress_bytes`](crate::compress_bytes) container and reports where each of its
/// fields lies. A malformed container is reported up to the field that failed.
#[must_use]
pub fn inspect_bytes(bytes: &[u8]) -> Layout {
    inspect_bytes_with_max_version(bytes, FormatVersion::LATEST)
}

/// Like [`inspect_bytes`], accepting containers up to `max_version`.
#[must_use]
pub fn inspect_bytes_with_max_version(bytes: &[u8], max_version: FormatVersion) -> Layout {
    inspect_bytes_limited_with_max_version(bytes, Limits::NONE, max_version)
}

/// Bounds on what [`inspect_bytes_limited`] records, since a small container can declare a huge
/// decoded length or many tiny trees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Most decoded bytes.
    pub max_len: usize,
    /// Most trees.
    pub max_trees: usize,
}

impl Limits {
    /// No bounds.
    pub const NONE: Self = Self {
        max_len: usize::MAX,
        max_trees: usize::MAX,
    };
}

/// [`inspect_bytes`], stopping with an error before decoding a container that exceeds `limits`.
/// The container's header and offsets are still reported.
#[must_use]
pub fn inspect_bytes_limited(bytes: &[u8], limits: Limits) -> Layout {
    inspect_bytes_limited_with_max_version(bytes, limits, FormatVersion::LATEST)
}

/// Like [`inspect_bytes_limited`], accepting containers up to `max_version`.
/// The decoded length and tree count limits apply to every accepted version.
#[must_use]
pub fn inspect_bytes_limited_with_max_version(
    bytes: &[u8],
    limits: Limits,
    max_version: FormatVersion,
) -> Layout {
    let mut layout = Layout::default();
    let mut rec = Recorder::default();
    layout.error = inspect_bytes_into(bytes, limits, max_version, &mut rec, &mut layout).err();
    layout.regions = rec.regions;
    layout
}

fn inspect_bytes_into(
    bytes: &[u8],
    limits: Limits,
    max_version: FormatVersion,
    rec: &mut Recorder,
    layout: &mut Layout,
) -> Result<()> {
    let lvl = crate::simd::level();
    let view = ContainerView::parse_with_max_version(bytes, rec, max_version)?;
    pivco_ensure!(
        view.len <= limits.max_len,
        "Container decodes to {} bytes, over the inspect limit of {}",
        view.len,
        limits.max_len
    );
    pivco_ensure!(
        view.num_trees <= limits.max_trees,
        "Container has {} trees, over the inspect limit of {}",
        view.num_trees,
        limits.max_trees
    );
    for (t, encoded) in view.trees().enumerate() {
        rec.at(offset_in(bytes, encoded), Some(t as u16), None);
        let mut tree = PivcoTree::single_symbol(0);
        tree.parse_traced(encoded, MAX_SYMBOLS, rec)?;
        layout.trees.push(tree);
    }
    let mut ws = DecodeWorkspace::for_tree(&layout.trees[0], crate::BYTE_BLOCK_SIZE);
    for b in 0..view.num_blocks() {
        let t = view.block_tree(b);
        let tree = &layout.trees[t];
        let block = view.block(b);
        let wire = block.body;
        let start = offset_in(bytes, wire);
        let block_len = (view.len - b * crate::BYTE_BLOCK_SIZE).min(crate::BYTE_BLOCK_SIZE);
        let header_start = offset_in(bytes, block.headers);
        let headers = (header_start, header_start + block.headers.len());
        let body = (start, start + wire.len());
        rec.at(start, Some(t as u16), Some(b));
        if view.block_is_raw(b) {
            if block_len > 0 {
                rec.field(0, block_len, Field::RawBlock);
            }
            if wire.len() > block_len {
                rec.field(block_len, wire.len(), Field::BlockPad);
            }
            layout.blocks.push(BlockLayout {
                tree: t as u16,
                is_raw: true,
                headers,
                body,
                visits: Vec::new(),
                bitmaps: Vec::new(),
                symbols: wire[..block_len].to_vec(),
            });
            continue;
        }
        rec.header_base = header_start;
        let decoded = ws
            .decode_block_symbols_traced(lvl, tree, block_len, block, rec)
            .map(<[u8]>::to_vec);
        rec.rans_steps.clear();
        layout.blocks.push(BlockLayout {
            tree: t as u16,
            is_raw: false,
            headers,
            body,
            visits: core::mem::take(&mut rec.visits),
            bitmaps: core::mem::take(&mut rec.bitmaps),
            symbols: decoded.clone().unwrap_or_default(),
        });
        decoded?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::Field;
    use super::Layout;
    use super::inspect_bytes;
    use crate::ByteOptions;
    use crate::Result;
    use crate::compress_bytes;

    /// Every byte of `len` lies in exactly one region.
    fn assert_tiles(layout: &Layout, len: usize) {
        let mut regions: alloc::vec::Vec<_> = layout.regions.iter().collect();
        regions.sort_by_key(|r| r.start);
        let mut at = 0;
        for r in regions {
            assert_eq!(r.start, at, "gap or overlap before {r:?}");
            at = r.end;
        }
        assert_eq!(at, len, "container not covered to its end");
    }

    #[test]
    fn test_byte_container_fields_tile_the_container() -> Result<()> {
        // Covers raw, constant, sparse and rANS bitmaps, `n_right`, flats and segment trees.
        let n: u32 = 200_000;
        let mut input = alloc::vec::Vec::new();
        for i in 0..n {
            let b = match i {
                // Skewed: rANS root bitmaps.
                _ if i < n / 2 && i % 20 == 7 => b'b',
                // Rare minority bits: sparse bitmaps.
                _ if i >= n / 2 && i < n / 4 * 3 && i % 1000 == 0 => b'z',
                _ if i < n / 4 * 3 => b'a',
                // Many equally common bytes: flat subtrees, and a second segment tree.
                _ => (i % 97) as u8,
            };
            input.push(b);
        }
        let mut seen = alloc::vec::Vec::new();
        let mut rans_bitmaps = 0;
        for opts in [ByteOptions::ph(), ByteOptions::pha(), ByteOptions::op_pha()] {
            let encoded = compress_bytes(&input, opts)?;
            let layout = inspect_bytes(&encoded);
            assert_eq!(layout.error, None);
            assert_tiles(&layout, encoded.len());
            for block in &layout.blocks {
                for bm in &block.bitmaps {
                    let visit = block.visits.iter().find(|v| v.node == bm.node);
                    assert_eq!(bm.bits.len(), visit.map_or(0, |v| v.n.div_ceil(8)));
                    if !bm.rans_steps.is_empty() {
                        rans_bitmaps += 1;
                        assert_eq!(bm.rans_steps.len(), bm.bits.len().next_multiple_of(32));
                        let words: alloc::vec::Vec<_> =
                            bm.rans_steps.iter().filter_map(|s| s.word).collect();
                        assert!(words.iter().enumerate().all(|(i, &w)| w == i));
                    }
                    if let Some(n_right) = visit.and_then(|v| v.n_right) {
                        let ones: u32 = bm.bits.iter().map(|b| b.count_ones()).sum();
                        assert_eq!(ones as usize, n_right);
                    }
                }
            }
            let decoded: alloc::vec::Vec<u8> = layout
                .blocks
                .iter()
                .flat_map(|b| b.symbols.iter().copied())
                .collect();
            assert_eq!(decoded, input);
            for r in &layout.regions {
                seen.push(core::mem::discriminant(&r.field));
            }
        }
        assert!(rans_bitmaps > 0, "no rANS bitmap steps");
        for field in [
            Field::ExtraTrees(0),
            Field::SparsePositions,
            Field::RansStates,
            Field::HeaderOffset {
                entry: 0,
                offset: 0,
            },
            Field::NRight(0),
            Field::FlatCodes,
            Field::BlockPad,
        ] {
            assert!(
                seen.contains(&core::mem::discriminant(&field)),
                "no {field:?} region"
            );
        }
        Ok(())
    }

    #[test]
    fn test_abac_matches_the_format_examples() -> Result<()> {
        // A 4-byte block bypasses to raw, tiling cleanly as `Field::RawBlock`.
        let encoded_raw = compress_bytes(b"abac", ByteOptions::ph())?;
        let raw_layout = inspect_bytes(&encoded_raw);
        assert_eq!(raw_layout.error, None);
        assert_tiles(&raw_layout, encoded_raw.len());
        assert_eq!(encoded_raw.len(), 52);
        assert!(raw_layout.blocks[0].is_raw);
        assert_eq!(raw_layout.blocks[0].symbols, b"abac");
        assert!(raw_layout.regions.iter().any(|r| {
            r.field
                == Field::BlockOffset {
                    entry: 0,
                    offset: 0,
                    is_raw: false,
                }
        }));
        assert!(raw_layout.regions.iter().any(|r| {
            r.field
                == Field::BlockOffset {
                    entry: 1,
                    offset: 4,
                    is_raw: true,
                }
        }));
        assert!(
            raw_layout
                .regions
                .iter()
                .any(|r| r.field == Field::RawBlock && (r.start, r.end) == (48, 52))
        );

        // Repeating `"abac"` 8 times (32 bytes) compresses smaller than raw (`12 B < 32 B`),
        // exercising the split `node_headers` / `body` layout and dense node bitmaps.
        let input = b"abac".repeat(8);
        let encoded = compress_bytes(&input, ByteOptions::ph())?;
        let layout = inspect_bytes(&encoded);
        assert_eq!(layout.error, None);
        assert_tiles(&layout, encoded.len());
        let fields: alloc::vec::Vec<_> = layout
            .regions
            .iter()
            .map(|r| (r.start, r.end, r.field))
            .collect();
        assert!(fields.contains(&(8, 16, Field::Len(32))));
        assert!(fields.contains(&(20, 22, Field::TreeLen(8))));
        assert!(fields.contains(&(
            44,
            48,
            Field::BlockOffset {
                entry: 1,
                offset: 8,
                is_raw: false,
            }
        )));
        assert!(!layout.blocks[0].is_raw);
        assert_eq!(layout.blocks[0].headers, (56, 60));
        assert_eq!(layout.blocks[0].body, (48, 56));
        assert_eq!(layout.blocks[0].bitmaps.len(), 2);
        assert_eq!(layout.blocks[0].symbols, input);
        Ok(())
    }

    #[test]
    fn test_limits_stop_before_decoding() -> Result<()> {
        let encoded = compress_bytes(&[7u8; 10_000], ByteOptions::ph())?;
        let limited = super::inspect_bytes_limited(
            &encoded,
            super::Limits {
                max_len: 9_999,
                max_trees: 1,
            },
        );
        assert!(limited.error.is_some());
        assert!(limited.blocks.is_empty() && limited.trees.is_empty());
        assert!(
            limited
                .regions
                .iter()
                .any(|r| r.field == Field::Len(10_000))
        );
        Ok(())
    }

    #[test]
    fn test_truncated_container_reports_fields_before_the_error() -> Result<()> {
        let encoded = compress_bytes(b"abacabad", ByteOptions::ph())?;
        let layout = inspect_bytes(&encoded[..encoded.len() - 1]);
        assert!(layout.error.is_some());
        assert!(layout.regions.iter().any(|r| r.field == Field::Magic));
        Ok(())
    }
}
