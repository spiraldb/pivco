// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Experimental device-independent byte decode plans. Planning folds the CPU decoder's
//! traversal without materializing symbols or bitmaps. Device execution must validate sparse indices,
//! rANS states/word consumption and bitmap populations before trusting decoded output.

use alloc::vec::Vec;

use crate::bitmap_rans::compute_bernoulli_freqs;
use crate::error::pivco_ensure;
use crate::inspect::{Field, Trace};
use crate::tree::{ChildSpec, PivcoNode};
use crate::{BitmapMarker, BytesView, Result};

#[cfg(feature = "gpu-cost")]
pub mod cost;

const LEAF: u32 = 1 << 31;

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
    /// Byte offset into the original payload.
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

/// Transport metadata without expanded bitmaps or decoded bytes.
/// Device wrappers should build this plan directly from the view and keep it
/// paired with its original body buffer. Public fields can be modified by callers.
#[derive(Default)]
pub struct DecodePlan {
    /// Per-block node descriptors.
    pub nodes: Vec<Node>,
    /// Active nonconstant bitmap nodes to prepare on the device.
    pub bitmaps: Vec<u32>,
    /// General output tiles.
    pub tiles: Vec<Tile>,
    /// Tiles requiring at most three node visits, including the terminal flat/fill visit.
    pub shallow_tiles: Vec<Tile>,
    /// Flat code-to-symbol tables.
    pub symbols: Vec<u8>,
    /// Total words in each device bitmap/rank arena.
    pub words: u32,
    /// Decoded byte length.
    pub len: usize,
}

struct Recorder<'a> {
    nodes: &'a mut [Node],
    current: usize,
    payload_offset: u32,
}

impl Trace for Recorder<'_> {
    fn node(&mut self, node: u16, n: usize) {
        self.current = usize::from(node);
        self.nodes[self.current].n = n as u32;
    }

    fn routed(&mut self, n_right: usize) {
        self.nodes[self.current].expected_right = n_right as u32;
    }

    fn header_field(&mut self, start: usize, end: usize, field: Field) {
        self.field(start, end, field);
    }

    fn field(&mut self, start: usize, end: usize, field: Field) {
        let node = &mut self.nodes[self.current];
        match field {
            Field::BitmapMarker(marker) => {
                node.kind = match marker {
                    BitmapMarker::AllZero => 64,
                    BitmapMarker::AllOne => {
                        node.left = node.right;
                        64
                    }
                    BitmapMarker::Raw => 16,
                    BitmapMarker::SparseOnes => 17,
                    BitmapMarker::SparseZeros => 18,
                    BitmapMarker::Rans { flip, table } => {
                        32 + u32::from(table) + 16 * u32::from(flip)
                    }
                };
            }
            Field::RawBitmap | Field::FlatCodes | Field::SparsePositions | Field::RansStates => {
                node.src = self.payload_offset + start as u32;
                if matches!(field, Field::SparsePositions) {
                    node.aux = ((end - start) / 2) as u32;
                }
            }
            Field::RansCodedLen(n) => node.aux = u32::from(n),
            _ => {}
        }
    }
}

fn child_ref(child: ChildSpec, base: u32) -> u32 {
    match child {
        ChildSpec::Leaf(sym) => LEAF | u32::from(sym),
        ChildSpec::Node(idx) => base + u32::from(idx),
    }
}

fn resolve(nodes: &[Node], mut root: u32) -> u32 {
    while root & LEAF == 0 && nodes[root as usize].kind == 64 {
        root = nodes[root as usize].left;
    }
    root
}

impl DecodePlan {
    /// Plans a byte stream using the CPU decoder's recursive traversal.
    /// Node sources address the original body buffer. Tile outputs are relative to the view.
    /// Entropy payloads still need validation during device execution.
    ///
    /// # Errors
    /// Rejects malformed node framing or padding and plans that exceed the device's
    /// 31-bit node indices or 32-bit output, body, symbol and rank offsets.
    pub fn new(view: BytesView<'_>) -> Result<Self> {
        pivco_ensure!(
            u32::try_from(view.bodies().len()).is_ok(),
            "GPU payload exceeds 4 GiB"
        );
        let mut plan = Self::default();
        plan.append(view, 0, 0)?;
        Ok(plan)
    }

    /// Plan independent views for one GPU batch. Concatenate the returned spans in
    /// order for the device payload. A sliced view contributes only its blocks.
    /// Decoded bytes are concatenated in input order. Empty views contribute
    /// no span and no output. As with [`Self::new`], the device must still
    /// validate entropy streams and bitmap populations.
    ///
    /// # Errors
    /// Rejects invalid framing and batches exceeding the limits of [`Self::new`].
    pub fn batch<'a>(views: &[BytesView<'a>]) -> Result<(Self, Vec<&'a [u8]>)> {
        let mut plan = Self::default();
        let mut spans = Vec::with_capacity(views.len());
        let mut body_base = 0u32;
        for &view in views {
            if view.is_empty() {
                continue;
            }
            let first = view.block_body_offset(0);
            let end = view.block_body_offset(view.num_blocks());
            let next = body_base
                .checked_add(end - first)
                .ok_or_else(|| crate::Error::new("GPU batch payload exceeds 4 GiB"))?;
            spans.push(&view.bodies()[first as usize..end as usize]);
            plan.append(view, first, body_base)?;
            body_base = next;
        }
        Ok((plan, spans))
    }

    fn append(&mut self, view: BytesView<'_>, first: u32, body_base: u32) -> Result<()> {
        // Preserve absolute offsets for new(). In a batch, first is the
        // view's source origin and body_base is its destination in the upload.
        let plan = self;
        let mut payload_offset = plan.len;
        plan.len = plan
            .len
            .checked_add(view.len())
            .filter(|&n| u32::try_from(n).is_ok())
            .ok_or_else(|| crate::Error::new("GPU output exceeds 4 GiB"))?;
        for b in 0..view.num_blocks() {
            let base = plan.nodes.len() as u32;
            let block = view.block(b);
            let offset = body_base + (view.block_body_offset(b) - first);
            let depth = if view.block_is_raw(b) {
                pivco_ensure!(block.headers.is_empty(), "GPU raw block has headers");
                crate::codec::verify_zero_tail_pad(block.body, view.block_len(b))?;
                pivco_ensure!(base < LEAF, "GPU node index overflow");
                plan.nodes.push(Node {
                    kind: 9,
                    n: view.block_len(b) as u32,
                    src: offset,
                    ..Node::default()
                });
                1
            } else {
                let tree = view.block_tree(b);
                pivco_ensure!(
                    plan.nodes.len() + tree.nodes.len() < LEAF as usize,
                    "GPU node index overflow"
                );
                pivco_ensure!(
                    u32::try_from(plan.symbols.len() + tree.rank_to_sym.len()).is_ok(),
                    "GPU symbol offset overflow"
                );
                let symbols = plan.symbols.len() as u32;
                plan.symbols.extend_from_slice(&tree.rank_to_sym);
                plan.nodes.reserve(tree.nodes.len());
                for node in &tree.nodes {
                    let mut desc = Node {
                        expected_right: u32::MAX,
                        ..Node::default()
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
                            desc.left = child_ref(left_child, base);
                            desc.right = child_ref(right_child, base);
                        }
                    }
                    plan.nodes.push(desc);
                }
                let mut trace = Recorder {
                    nodes: &mut plan.nodes[base as usize..],
                    current: 0,
                    payload_offset: offset,
                };
                crate::codec::trace_block_framing(tree, view.block_len(b), block, &mut trace)?
            };
            for i in base as usize..plan.nodes.len() {
                if !(16..=64).contains(&plan.nodes[i].kind) {
                    continue;
                }
                plan.nodes[i].left = resolve(&plan.nodes, plan.nodes[i].left);
                plan.nodes[i].right = resolve(&plan.nodes, plan.nodes[i].right);
                let node = &mut plan.nodes[i];
                let raw_leaves = node.kind == 16
                    && node.left & node.right & LEAF != 0
                    && node.expected_right == u32::MAX;
                if node.n > 0 && node.kind != 64 && !raw_leaves {
                    node.rank = plan.words;
                    plan.words = plan
                        .words
                        .checked_add(node.n.div_ceil(32))
                        .ok_or_else(|| crate::Error::new("GPU bitmap arena overflow"))?;
                    plan.bitmaps.push(i as u32);
                }
            }
            let root = resolve(&plan.nodes, base);
            let tiles = if depth <= 3 {
                &mut plan.shallow_tiles
            } else {
                &mut plan.tiles
            };
            let len = view.block_len(b);
            tiles.extend((0..len).step_by(1024).map(|pos| Tile {
                root,
                pos: pos as u32,
                out: (payload_offset + pos) as u32,
                n: (len - pos).min(1024) as u32,
            }));
            payload_offset += len;
        }
        Ok(())
    }
}

/// Canonical packed rANS decode tables, derived from the codec's exact integer frequencies.
#[must_use]
pub fn rans_tables() -> Vec<u32> {
    let mut packed = Vec::with_capacity(16 * 2048);
    for t in 1..=16 {
        for (sym, freq) in compute_bernoulli_freqs(t).into_iter().enumerate() {
            for bias in 0..freq {
                packed.push(sym as u32 | (u32::from(bias) << 8) | (u32::from(freq) << 19));
            }
        }
    }
    packed
}

#[cfg(test)]
#[test]
fn gpu_tables_match_cpu() {
    let tables = rans_tables();
    assert_eq!(tables.len(), 16 * 2048);
    for (i, table) in tables.as_chunks::<2048>().0.iter().enumerate() {
        assert_eq!(table, crate::bitmap_rans::static_enc_dec_tables(i).1);
    }
}

#[cfg(test)]
#[test]
fn gpu_plan_rejects_invalid_framing() -> Result<()> {
    use crate::{ByteOptions, EncodedBytes};
    // A single binary split with a nine-byte raw bitmap, padded to twelve.
    let input = core::array::from_fn::<_, 65, _>(|i| (i % 2) as u8);
    let mut parts = EncodedBytes::encode(&input, ByteOptions::ph())?.into_parts();
    DecodePlan::new(parts.try_view()?)?;
    assert_eq!(parts.bodies.len(), 12);
    parts.bodies[11] = 1;
    assert!(DecodePlan::new(parts.try_view()?).is_err());
    parts.bodies[11] = 0;
    parts.headers[0] = 0xff;
    assert!(DecodePlan::new(parts.try_view()?).is_err());
    Ok(())
}

#[cfg(test)]
#[test]
fn raw_gpu_blocks_skip_tree_storage() -> Result<()> {
    use crate::{ByteOptions, EncodedBytes};
    let all: Vec<u8> = (0..=255).cycle().take(4096).collect();
    let encoded = EncodedBytes::encode(&all, ByteOptions::ph().with_block_size(256))?;
    let view = encoded.as_view();
    assert!((0..view.num_blocks()).all(|i| view.block_is_raw(i)));
    let plan = DecodePlan::new(view)?;
    assert_eq!(plan.symbols, []);
    assert_eq!(plan.nodes.len(), view.num_blocks());
    Ok(())
}

#[cfg(test)]
#[test]
fn gpu_tile_depth_excludes_bypassed_nodes() -> Result<()> {
    use crate::{ByteOptions, EncodedBytes, PivcoTree};

    // One chain of four splits. Skip the first split in block 1, the
    // terminal pair in block 2, and every split in the partial block.
    let tree = PivcoTree::from_bytes(&[1, 0, 0, 1, 0, 1, 1, 0, 2, 1, 0, 3, 0, 4])?;
    let input: Vec<u8> = (0..=4)
        .cycle()
        .take(1024)
        .chain((1..=4).cycle().take(1024))
        .chain((0..=3).cycle().take(1024))
        .chain([4; 71])
        .collect();
    for options in [ByteOptions::ph(), ByteOptions::pha()] {
        let encoded =
            EncodedBytes::encode_with_tree(&input, tree.clone(), options.with_block_size(1024))?;
        assert_eq!(encoded.decode()?, input);
        let plan = DecodePlan::new(encoded.as_view())?;
        assert_eq!(plan.tiles.len(), 1);
        assert_eq!(plan.tiles[0].out, 0);
        assert_eq!(
            plan.shallow_tiles
                .iter()
                .map(|tile| tile.out)
                .collect::<Vec<_>>(),
            [1024, 2048, 3072]
        );
        assert_eq!(plan.shallow_tiles[2].root, LEAF | 4);
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn gpu_batch_compacts_slices_and_rebases_jobs() -> Result<()> {
    use crate::{ByteOptions, EncodedBytes};

    let data: Vec<_> = (0..12289).map(|i| (i % 3) as u8).collect();
    let encoded = EncodedBytes::encode(
        &data,
        ByteOptions::ph()
            .with_block_size(4096)
            .with_allow_flat(false),
    )?;
    let view = encoded.as_view();
    let one = DecodePlan::new(view.slice_blocks(1..2)?)?;
    let (plan, spans) = DecodePlan::batch(&[
        view.slice_blocks(1..2)?,
        view.slice_blocks(2..2)?,
        view.slice_blocks(2..3)?,
    ])?;
    assert_eq!(spans, [view.block(1).body, view.block(2).body]);
    assert_ne!(one.words, 0);
    assert_eq!(plan.words, 2 * one.words);
    assert_eq!(plan.len, 8192);
    let id = plan.bitmaps[one.bitmaps.len()];
    assert_eq!(id as usize, one.nodes.len());
    let root = plan.nodes[id as usize];
    assert_eq!(root.rank, one.words);
    assert_eq!(root.src, plan.nodes[0].src + spans[0].len() as u32);
    assert_eq!(root.expected_right, one.nodes[0].expected_right);
    assert!(
        plan.tiles
            .iter()
            .chain(&plan.shallow_tiles)
            .any(|t| t.root == id && t.out == 4096 && t.pos == 0)
    );
    Ok(())
}

#[cfg(test)]
#[test]
fn gpu_batch_rejects_bad_padding_after_valid_input() -> Result<()> {
    use crate::{ByteOptions, EncodedBytes};

    let data: Vec<_> = (0..1025).map(|i| (i % 3) as u8).collect();
    let encoded = EncodedBytes::encode(&data, ByteOptions::ph().with_allow_flat(false))?;
    let mut bad = encoded.clone().into_parts();
    *bad.bodies.last_mut().unwrap() = 1;
    assert!(DecodePlan::batch(&[encoded.as_view(), bad.try_view()?]).is_err());
    Ok(())
}
