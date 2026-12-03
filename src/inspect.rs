// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Byte-level layout of PIVCO streams, as the decoder's own parsers read them.
//!
//! The parsers in this crate take a `Trace` and report each field as they read it: its byte
//! range and what it decoded to. Decoding passes `()`, whose methods are empty and compile away.
//! [`inspect_bytes`] and [`inspect_ints`] pass a recorder and run the normal decode path, so the
//! layout they return is exactly what the decoder read, with no second parser to keep in step
//! with `FORMAT.md`.

use alloc::vec;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

use crate::BlockReader;
use crate::Error;
use crate::FormatFeatures;
use crate::IntTree;
use crate::PivcoBlockOffset;
use crate::PivcoTree;
use crate::Result;
use crate::block_header_stride;
use crate::bytes::ContainerView;
use crate::codec::DecodeWorkspace;
use crate::codec::MAX_BLOCK_SHIFT;
use crate::error::pivco_ensure;
use crate::int::MIN_BLOCK_SHIFT;
use crate::int::pow2_bin::MAX_SYMS;
use crate::tree::ChildSpec;
use crate::tree::MAX_SYMBOLS;
use crate::tree::PivcoNode;
use crate::validate_block_headers;
use crate::wire::BitmapMarker;
use crate::wire::TreeOpcode;

/// Receives the fields a parser reads. Offsets are relative to the slice the parser was given.
pub(crate) trait Trace {
    /// Whether [`Trace::routed`] records anything. When it does not, the decoder skips counting a
    /// bitmap whose count only the trace would use.
    const ROUTES: bool = true;

    /// The parser read `field` from `start..end`.
    #[inline]
    fn field(&mut self, _start: usize, _end: usize, _field: Field) {}

    /// The block decoder reached tree node `node` (an index into the tree's nodes), which holds
    /// `n > 0` of the block's values. The node's own fields follow.
    #[inline]
    fn node(&mut self, _node: u16, _n: usize) {}

    /// The current internal node's bitmap sends `n_right` of its values to the right child.
    #[inline]
    fn routed(&mut self, _n_right: usize) {}
}

impl Trace for () {
    const ROUTES: bool = false;
}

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
    /// Byte container feature bits.
    Features(FormatFeatures),
    /// Byte container block size in bytes.
    BlockSize(u16),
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
    /// Byte container: offset of block `entry` into the payload (`entry == blocks` is the end).
    BlockOffset {
        /// Entry index.
        entry: usize,
        /// Offset in bytes.
        offset: u32,
    },
    /// Integer codec: one `block_headers` entry.
    IntBlockHeader {
        /// Entry index (`entry == blocks` is the sentinel).
        entry: usize,
        /// Byte offset into `tree_payload`.
        tree_byte_offset: u32,
        /// `u64`-word offset into `raw_bits`, when the tree has symbols with raw bits.
        raw_word_offset: Option<u32>,
    },
    /// Marker byte of a node bitmap.
    BitmapMarker(BitmapMarker),
    /// Raw bitmap bytes, LSB-first.
    RawBitmap,
    /// Sparse bitmap: pad byte aligning the count to 2 bytes.
    SparsePad,
    /// Sparse bitmap: number of listed positions.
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
    /// Byte length of an internal node's left subtree payload.
    LeftLen(u16),
    /// Packed codes of a flat subtree.
    FlatCodes,
    /// Zero bytes padding a block payload to a multiple of 4.
    BlockPad,
    /// Integer codec: a block's `raw_bits` words.
    RawBits,
}

impl Field {
    /// Whether the field belongs to the block payload of one tree node.
    fn is_node_field(self) -> bool {
        matches!(
            self,
            Self::BitmapMarker(_)
                | Self::RawBitmap
                | Self::SparsePad
                | Self::SparseCount(_)
                | Self::SparsePositions
                | Self::RansPad
                | Self::RansCodedLen(_)
                | Self::RansStates
                | Self::RansWords
                | Self::LeftLen(_)
                | Self::FlatCodes
        )
    }
}

/// The buffer a [`Region`] lies in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Buffer {
    /// The whole byte container.
    Container,
    /// Integer codec: serialized tree.
    Tree,
    /// Integer codec: `block_headers`.
    BlockHeaders,
    /// Integer codec: `tree_payload`.
    TreePayload,
    /// Integer codec: `raw_bits`.
    RawBits,
}

/// One field of a stream, at `start..end` of `buffer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    /// Buffer the range indexes.
    pub buffer: Buffer,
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

/// One decoded block.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BlockLayout {
    /// Tree that codes the block.
    pub tree: u16,
    /// Byte range of its payload, in the container or in `tree_payload`.
    pub payload: (usize, usize),
    /// Integer codec: byte range of its words in `raw_bits`.
    pub raw_bits: Option<(usize, usize)>,
    /// Nodes that received values, in wire order.
    pub visits: Vec<NodeVisit>,
    /// Decoded symbols: the bytes, or the integer codec's Pow2-Bin symbols.
    pub symbols: Vec<u8>,
    /// Integer codec: decoded values.
    pub values: Vec<u64>,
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
            PivcoNode::Flat { depth, base_rank } => TreeNode::Flat {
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

/// Records the fields that the parsers report, at offsets in one buffer.
struct Recorder {
    buffer: Buffer,
    /// Offset of the slice being parsed within `buffer`.
    base: usize,
    tree: Option<u16>,
    block: Option<usize>,
    node: Option<u16>,
    regions: Vec<Region>,
    visits: Vec<NodeVisit>,
}

impl Recorder {
    const fn new(buffer: Buffer) -> Self {
        Self {
            buffer,
            base: 0,
            tree: None,
            block: None,
            node: None,
            regions: Vec::new(),
            visits: Vec::new(),
        }
    }

    /// Points later fields at `base..` of `buffer`, for `tree` and `block`.
    fn at(&mut self, buffer: Buffer, base: usize, tree: Option<u16>, block: Option<usize>) {
        self.buffer = buffer;
        self.base = base;
        self.tree = tree;
        self.block = block;
        self.node = None;
    }
}

impl Trace for Recorder {
    fn field(&mut self, start: usize, end: usize, field: Field) {
        self.regions.push(Region {
            buffer: self.buffer,
            start: self.base + start,
            end: self.base + end,
            field,
            tree: self.tree,
            block: self.block,
            node: self.node.filter(|_| field.is_node_field()),
        });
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
}

/// Offset of `part` within `whole`, which must contain it.
fn offset_in(whole: &[u8], part: &[u8]) -> usize {
    part.as_ptr().addr() - whole.as_ptr().addr()
}

/// Decodes a [`compress_bytes`](crate::compress_bytes) container and reports where each of its
/// fields lies. A malformed container is reported up to the field that failed.
#[must_use]
pub fn inspect_bytes(bytes: &[u8]) -> Layout {
    let mut layout = Layout::default();
    let mut rec = Recorder::new(Buffer::Container);
    layout.error = inspect_bytes_into(bytes, &mut rec, &mut layout).err();
    layout.regions = rec.regions;
    layout
}

fn inspect_bytes_into(bytes: &[u8], rec: &mut Recorder, layout: &mut Layout) -> Result<()> {
    let mut spans = Vec::new();
    let view = ContainerView::parse(bytes, &mut spans, rec)?;
    for (t, &(lo, hi)) in spans.iter().enumerate() {
        rec.at(Buffer::Container, lo, Some(t as u16), None);
        let mut tree = PivcoTree::single_symbol(0);
        tree.parse_traced(&bytes[lo..hi], MAX_SYMBOLS, rec)?;
        layout.trees.push(tree);
    }
    let mut ws = DecodeWorkspace::for_tree(&layout.trees[0], view.block_size);
    for b in 0..view.num_blocks() {
        let t = view.block_tree(b);
        let wire = view.block_wire(b);
        let start = offset_in(bytes, wire);
        let block_len = (view.len - b * view.block_size).min(view.block_size);
        rec.at(Buffer::Container, start, Some(t as u16), Some(b));
        let decoded = ws
            .decode_block_symbols_traced(&layout.trees[t], block_len, wire, rec)
            .map(<[u8]>::to_vec);
        layout.blocks.push(BlockLayout {
            tree: t as u16,
            payload: (start, start + wire.len()),
            visits: core::mem::take(&mut rec.visits),
            symbols: decoded.clone().unwrap_or_default(),
            ..BlockLayout::default()
        });
        decoded?;
    }
    Ok(())
}

/// The buffers and host metadata of an integer codec stream.
#[derive(Clone, Copy, Debug)]
pub struct IntBuffers<'a> {
    /// Serialized tree.
    pub tree: &'a [u8],
    /// Feature bits.
    pub features: u64,
    /// `log2` of the values per full block.
    pub block_shift: u8,
    /// Values in the final block.
    pub last_block_len: u16,
    /// `block_headers` bytes.
    pub block_headers: &'a [u8],
    /// `tree_payload` bytes.
    pub tree_payload: &'a [u8],
    /// `raw_bits` bytes.
    pub raw_bits: &'a [u8],
}

/// Decodes integer codec buffers and reports where each of their fields lies. A malformed stream
/// is reported up to the field that failed.
#[must_use]
pub fn inspect_ints(bufs: IntBuffers<'_>) -> Layout {
    let mut layout = Layout::default();
    let mut rec = Recorder::new(Buffer::Tree);
    layout.error = inspect_ints_into(bufs, &mut rec, &mut layout).err();
    layout.regions = rec.regions;
    layout
}

fn inspect_ints_into(bufs: IntBuffers<'_>, rec: &mut Recorder, layout: &mut Layout) -> Result<()> {
    rec.at(Buffer::Tree, 0, Some(0), None);
    let mut tree = PivcoTree::single_symbol(0);
    tree.parse_traced(bufs.tree, MAX_SYMS, rec)?;
    layout.trees.push(tree.clone());
    let tree = IntTree::new(tree);
    FormatFeatures::from_bits(bufs.features)?;
    pivco_ensure!(
        (MIN_BLOCK_SHIFT..=MAX_BLOCK_SHIFT).contains(&bufs.block_shift),
        "Pivco block_shift {} must be in {MIN_BLOCK_SHIFT}..={MAX_BLOCK_SHIFT}",
        bufs.block_shift
    );
    let has_extra = tree.has_extra_bits();
    let stride = block_header_stride(has_extra);
    let num_blocks = (bufs.block_headers.len() / stride).saturating_sub(1);
    let block_values = 1usize << bufs.block_shift;
    pivco_ensure!(
        num_blocks == 0 || (1..=block_values).contains(&usize::from(bufs.last_block_len)),
        "Pivco last_block_len {} must be in 1..={block_values}",
        bufs.last_block_len
    );
    validate_block_headers(
        bufs.block_headers,
        bufs.tree_payload.len(),
        bufs.raw_bits.len(),
        0,
        0,
        num_blocks,
        has_extra,
    )?;
    rec.at(Buffer::BlockHeaders, 0, None, None);
    for entry in 0..=num_blocks.min(bufs.block_headers.len() / stride) {
        if bufs.block_headers.is_empty() {
            break;
        }
        let hdr = PivcoBlockOffset::read_at(bufs.block_headers, entry, has_extra);
        rec.block = (entry < num_blocks).then_some(entry);
        rec.field(
            entry * stride,
            (entry + 1) * stride,
            Field::IntBlockHeader {
                entry,
                tree_byte_offset: hdr.tree_byte_offset,
                raw_word_offset: has_extra.then_some(hdr.raw_word_offset),
            },
        );
    }

    let reader = BlockReader {
        tree: &tree,
        headers_bytes: bufs.block_headers,
        tree_payload: bufs.tree_payload,
        raw_bits: bufs.raw_bits,
        tree_base_offset: 0,
        raw_base_word_offset: 0,
        block_shift: bufs.block_shift,
        offset: 0,
        len: num_blocks.saturating_sub(1) * block_values + usize::from(bufs.last_block_len),
        last_block_len: bufs.last_block_len,
    };
    let mut ws = DecodeWorkspace::for_tree(&tree, block_values);
    for b in 0..num_blocks {
        let wire = reader.block_tree_slice(b);
        let start = offset_in(bufs.tree_payload, wire);
        let block_len = reader.block_len(b);
        rec.at(Buffer::TreePayload, start, Some(0), Some(b));
        let decoded = ws
            .decode_block_symbols_traced(&tree, block_len, wire, rec)
            .map(<[u8]>::to_vec);
        let ok = decoded.is_ok();
        let mut block = BlockLayout {
            payload: (start, start + wire.len()),
            visits: core::mem::take(&mut rec.visits),
            symbols: decoded.clone().unwrap_or_default(),
            ..BlockLayout::default()
        };
        if has_extra {
            let raw = reader.block_raw_slice(b);
            let raw_start = offset_in(bufs.raw_bits, raw);
            rec.at(Buffer::RawBits, raw_start, Some(0), Some(b));
            rec.field(0, raw.len(), Field::RawBits);
            block.raw_bits = Some((raw_start, raw_start + raw.len()));
        }
        if ok {
            let mut values = vec![MaybeUninit::<u64>::uninit(); block_len];
            reader.decode_range_into(b, 0, block_len, &mut ws, &mut values, |v| v)?;
            // SAFETY: `decode_range_into` succeeded, so it wrote all `block_len` values.
            block.values = values.iter().map(|v| unsafe { v.assume_init() }).collect();
        }
        layout.blocks.push(block);
        decoded?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::Buffer;
    use super::Field;
    use super::IntBuffers;
    use super::Layout;
    use super::inspect_bytes;
    use super::inspect_ints;
    use crate::ByteOptions;
    use crate::PivcoOptions;
    use crate::Result;
    use crate::Validity;
    use crate::compress_bytes;
    use crate::encode_primitive_slice;

    /// Every byte of `len` lies in exactly one region of `buffer`.
    fn assert_tiles(layout: &Layout, buffer: Buffer, len: usize) {
        let mut regions: alloc::vec::Vec<_> = layout
            .regions
            .iter()
            .filter(|r| r.buffer == buffer)
            .collect();
        regions.sort_by_key(|r| r.start);
        let mut at = 0;
        for r in regions {
            assert_eq!(r.start, at, "gap or overlap before {r:?}");
            at = r.end;
        }
        assert_eq!(at, len, "{buffer:?} not covered to its end");
    }

    #[test]
    fn test_byte_container_fields_tile_the_container() -> Result<()> {
        // Covers raw, constant, sparse and rANS bitmaps, `left_len`, flats and segment trees.
        let mut input = alloc::vec::Vec::new();
        for i in 0..200_000u32 {
            let b = match i {
                // Skewed: rANS root bitmaps.
                0..100_000 if i % 20 == 7 => b'b',
                // Rare minority bits: sparse bitmaps.
                100_000..150_000 if i % 1000 == 0 => b'z',
                0..150_000 => b'a',
                // Many equally common bytes: flat subtrees, and a second segment tree.
                _ => (i % 97) as u8,
            };
            input.push(b);
        }
        let mut seen = alloc::vec::Vec::new();
        for opts in [ByteOptions::ph(), ByteOptions::pha(), ByteOptions::op_pha()] {
            let encoded = compress_bytes(&input, opts.with_block_size(4096))?;
            let layout = inspect_bytes(&encoded);
            assert_eq!(layout.error, None);
            assert_tiles(&layout, Buffer::Container, encoded.len());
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
        for field in [
            Field::ExtraTrees(0),
            Field::SparseCount(0),
            Field::RansStates,
            Field::LeftLen(0),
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
        let encoded = compress_bytes(b"abac", ByteOptions::ph().with_block_size(4))?;
        let layout = inspect_bytes(&encoded);
        let fields: alloc::vec::Vec<_> = layout
            .regions
            .iter()
            .map(|r| (r.start, r.end, r.field))
            .collect();
        assert!(fields.contains(&(8, 16, Field::Len(4))));
        assert!(fields.contains(&(16, 18, Field::TreeLen(8))));
        assert!(fields.contains(&(35, 36, Field::RawBitmap)));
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

    #[test]
    fn test_int_buffers_tile_and_decode() -> Result<()> {
        let values: alloc::vec::Vec<u64> = (0..2500u64)
            .map(|i| if i % 100 == 99 { 1000 + i } else { 7 })
            .collect();
        let enc = encode_primitive_slice(
            &values,
            false,
            Validity::AllValid,
            PivcoOptions::pha().with_block_shift(10),
        )?;
        let headers: alloc::vec::Vec<u8> = enc
            .block_headers
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let raw: alloc::vec::Vec<u8> = enc.raw_bits.iter().flat_map(|w| w.to_le_bytes()).collect();
        let tree = enc.tree.to_bytes();
        let layout = inspect_ints(IntBuffers {
            tree: &tree,
            features: enc.features.bits(),
            block_shift: enc.block_shift,
            last_block_len: enc.last_block_len,
            block_headers: &headers,
            tree_payload: &enc.tree_payload,
            raw_bits: &raw,
        });
        assert_eq!(layout.error, None);
        assert_tiles(&layout, Buffer::Tree, tree.len());
        assert_tiles(&layout, Buffer::BlockHeaders, headers.len());
        assert_tiles(&layout, Buffer::TreePayload, enc.tree_payload.len());
        assert_tiles(&layout, Buffer::RawBits, raw.len());
        let decoded: alloc::vec::Vec<u64> = layout
            .blocks
            .iter()
            .flat_map(|b| b.values.iter().copied())
            .collect();
        assert_eq!(decoded, values);
        Ok(())
    }
}
