// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Static inputs for the device framing pass in gpu-support/plan.h.

use super::{LEAF, Node, Tile};
use crate::{BytesView, Error, PivcoTree, Result, error::pivco_ensure, tree::PivcoNode};
use alloc::vec::Vec;
use core::{mem::MaybeUninit, ops::Range};

/// Only newly supplied input implicitly selects the entire buffer.
/// Preparing a batch can partially overwrite the previous metadata.
pub enum Selection {
    Missing,
    WholeInput,
    Prepared,
}

impl Selection {
    pub fn needs_preparation(&self) -> Result<bool> {
        match self {
            Self::Missing => Err(Error::InvalidArgument(
                "Provide GPU input or prepare a valid batch first".into(),
            )),
            Self::WholeInput => Ok(true),
            Self::Prepared => Ok(false),
        }
    }
}

/// One block's input bounds and disjoint device workspace. Mirrors `PlanBlock` in `plan.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanBlock {
    header: u32,
    header_end: u32,
    body: u32,
    body_end: u32,
    shape: u32,
    count: u32,
    base: u32,
    rank: u32,
    rank_end: u32,
    tile: u32,
    out: u32,
    len: u32,
}

const _: () = assert!(size_of::<PlanBlock>() == 48);

/// Required element counts for writing metadata into shared allocations.
#[repr(C)]
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetadataSize {
    /// Directory records.
    pub blocks: usize,
    /// Static tree descriptors.
    pub shapes: usize,
    /// Alphabet bytes.
    pub symbols: usize,
}

impl MetadataSize {
    /// Whether all required records fit into the corresponding allocations.
    #[must_use]
    pub fn fits(self, capacity: Self) -> bool {
        self.blocks <= capacity.blocks
            && self.shapes <= capacity.shapes
            && self.symbols <= capacity.symbols
    }
}

// Fixed outputs keep counting past capacity so the caller can grow every
// undersized buffer together. No partially written layout is dispatchable.
struct Fixed<'a, T> {
    dst: &'a mut [MaybeUninit<T>],
    len: usize,
}

impl<'a, T: Copy> Fixed<'a, T> {
    fn new(dst: &'a mut [MaybeUninit<T>]) -> Self {
        Self { dst, len: 0 }
    }
    fn emit(&mut self, value: T) {
        if let Some(slot) = self.dst.get_mut(self.len) {
            slot.write(value);
        }
        self.len += 1;
    }
    fn extend_slice(&mut self, values: &[T]) {
        let end = self.len + values.len();
        if let Some(dst) = self.dst.get_mut(self.len..end) {
            for (slot, &value) in dst.iter_mut().zip(values) {
                slot.write(value);
            }
        }
        self.len = end;
    }
}

#[derive(Clone, Copy)]
struct Template {
    shape: u32,
    count: u32,
    splits: u32,
    depth: u32,
}

/// Directory and tree templates for GPU parsing. No block header or bitmap is
/// interpreted on the host. Backends construct this internally from checked
/// views and must never accept caller-edited buffers as trusted device input.
#[derive(Default)]
pub struct DeviceLayout {
    // Reused across containers. Only the directory and templates reach the device.
    trees: Vec<PivcoTree>,
    // Each segment tree may recur in disjoint runs. Compile it only once per view.
    templates: Vec<Option<Template>>,
    /// True when each block can have a bitmap only at its root.
    pub root_only: bool,
    /// Number of descriptor and bitmap job slots.
    pub nodes: u32,
    /// Upper bound on the number of bitmap words.
    pub words: u32,
    /// Number of output tiles.
    pub tiles: u32,
    /// Decoded byte length.
    pub len: usize,
}

fn advance(start: u32, bytes: usize) -> Result<u32> {
    u32::try_from(bytes)
        .ok()
        .and_then(|n| start.checked_add(n))
        .ok_or_else(|| Error::LimitExceeded("GPU planning offset exceeds 32 bits".into()))
}

impl DeviceLayout {
    /// Build metadata directly into backend storage. A short buffer is a
    /// sizing pass. Only dispatch when all three returned counts fit.
    pub fn parse_into(
        &mut self,
        wire: &[u8],
        containers: &[Range<usize>],
        blocks: &mut [MaybeUninit<PlanBlock>],
        shapes: &mut [MaybeUninit<Node>],
        symbols: &mut [MaybeUninit<u8>],
    ) -> Result<MetadataSize> {
        pivco_ensure!(wire.len() <= u32::MAX as usize - 16, "GPU input too large");
        let mut blocks = Fixed::new(blocks);
        let mut trees = Templates {
            shapes: Fixed::new(shapes),
            symbols: Fixed::new(symbols),
            raw: None,
        };
        let (mut nodes, mut words, mut tiles, mut out) = (0u32, 0u32, 0u32, 0u32);
        self.root_only = true;

        // Repeated ranges share the same immutable bytes. Parse their
        // directory and compile their trees once, then rebase output slots.
        for group in containers.chunk_by(|a, b| a == b) {
            let range = &group[0];
            let bytes = wire
                .get(range.clone())
                .ok_or_else(|| Error::InvalidArgument("GPU container out of bounds".into()))?;
            let view = BytesView::parse_for_gpu(bytes, &mut self.trees)?;
            if view.is_empty() {
                continue;
            }
            self.templates.clear();
            self.templates.resize(view.trees().len(), None);
            // ContainerView validated both trailing streams and all offsets.
            let header_base = (range.end - view.headers().len()) as u32;
            let body_base = header_base - view.bodies().len() as u32;
            for _ in group {
                let (mut header, mut body) = (header_base, body_base);
                for i in 0..view.num_blocks() {
                    let len = view.block_len(i) as u32;
                    let header_end = header_base + view.block_header_offset(i + 1);
                    let body_end = body_base + view.block_body_offset(i + 1);
                    let end = advance(out, len as usize)?;
                    let t = trees.for_block(view, i, &mut self.templates)?;
                    self.root_only &= t.splits <= 1;
                    // Populations at a depth sum to at most len. Reserve
                    // one extra word per split for its partial last word.
                    let capacity = len.div_ceil(32) * t.depth + t.splits;
                    let rank_end = advance(words, capacity as usize)?;
                    pivco_ensure!(t.count < LEAF - nodes, "GPU node index overflow");
                    blocks.emit(PlanBlock {
                        header,
                        header_end,
                        body,
                        body_end,
                        shape: t.shape,
                        count: t.count,
                        base: nodes,
                        rank: words,
                        rank_end,
                        tile: tiles,
                        out,
                        len,
                    });
                    nodes += t.count;
                    tiles += len.div_ceil(Tile::BYTES);
                    (header, body, words, out) = (header_end, body_end, rank_end, end);
                }
            }
        }
        self.nodes = nodes;
        self.words = words;
        self.tiles = tiles;
        self.len = out as usize;
        Ok(MetadataSize {
            blocks: blocks.len,
            shapes: trees.shapes.len,
            symbols: trees.symbols.len,
        })
    }
}

struct Templates<'a> {
    shapes: Fixed<'a, Node>,
    symbols: Fixed<'a, u8>,
    raw: Option<Template>,
}

impl Templates<'_> {
    fn for_block(
        &mut self,
        view: BytesView<'_>,
        i: usize,
        cache: &mut [Option<Template>],
    ) -> Result<Template> {
        if view.block_is_raw(i) {
            return Ok(*self.raw.get_or_insert_with(|| {
                let shape = self.shapes.len as u32;
                self.shapes.emit(Node {
                    kind: 9,
                    ..Node::default()
                });
                Template {
                    shape,
                    count: 1,
                    splits: 0,
                    depth: 0,
                }
            }));
        }
        let index = view.block_tree_index(i);
        if let Some(t) = cache[index] {
            return Ok(t);
        }
        let t = self.compile(&view.trees()[index])?;
        cache[index] = Some(t);
        Ok(t)
    }

    fn compile(&mut self, tree: &PivcoTree) -> Result<Template> {
        let shape = self.shapes.len as u32;
        let alphabet = self.symbols.len as u32;
        advance(alphabet, tree.rank_to_sym.len())?;
        self.symbols.extend_slice(&tree.rank_to_sym);
        let mut splits = 0;
        // Preorder puts parents before children. For warp-sized trees,
        // plan_group reads the parent lane from the unused population slot.
        let mut parents = [0; 32];
        for (i, node) in tree.nodes.iter().enumerate() {
            let mut desc = Node::from_tree(node, 0, alphabet);
            if matches!(node, PivcoNode::Internal { .. }) {
                splits += 1;
                desc.kind = 16;
                if tree.nodes.len() <= 32 {
                    if desc.left < LEAF {
                        parents[desc.left as usize] = i as u32;
                    }
                    if desc.right < LEAF {
                        parents[desc.right as usize] = i as u32 + 32;
                    }
                }
            }
            desc.n = parents.get(i).copied().unwrap_or_default();
            self.shapes.emit(desc);
        }
        Ok(Template {
            shape,
            count: tree.nodes.len() as u32,
            splits,
            depth: u32::from(tree.max_internal_depth()),
        })
    }
}

#[cfg(test)]
#[test]
fn shared_ranges_miri() -> Result<()> {
    let wire = include_bytes!("../../tests/golden/v1/block_32768.pvco");
    let mut layout = DeviceLayout::default();
    let both = wire.repeat(2);
    let ranges = [wire.len()..both.len(), 0..wire.len()];
    let mut blocks = [MaybeUninit::uninit(); 4];
    let size = layout.parse_into(&both, &ranges, &mut blocks, &mut [], &mut [])?;
    assert_eq!(layout.len, 4 * crate::BYTE_BLOCK_SIZE);
    assert_eq!(size.blocks, blocks.len());
    // SAFETY: the pass wrote every directory entry, even with no template capacity.
    let [first, second, last, _] = blocks.map(|b| unsafe { b.assume_init() });
    assert_eq!(first.header - last.header, wire.len() as u32);
    assert_eq!(first.body - last.body, wire.len() as u32);
    assert_eq!(last.out, first.len + second.len);
    assert_eq!(last.base, first.count + second.count);
    assert_eq!(last.rank, second.rank_end);
    assert_eq!(second.header_end as usize, both.len());
    let storage = layout.trees.as_ptr();
    assert!(
        layout
            .parse_into(wire, &ranges, &mut blocks, &mut [], &mut [])
            .is_err()
    );
    layout.parse_into(&both, &ranges, &mut blocks, &mut [], &mut [])?;
    assert_eq!(storage, layout.trees.as_ptr());
    assert_eq!(
        layout.parse_into(wire, &[], &mut blocks, &mut [], &mut [])?,
        MetadataSize::default()
    );
    assert_eq!(layout.len, 0);
    Ok(())
}

#[cfg(test)]
#[test]
fn mapped_metadata_miri() -> Result<()> {
    let wire = include_bytes!("../../tests/golden/v1/depth11_flats_256.pvco");
    let ranges = [0..wire.len(), 0..wire.len()];
    let mut layout = DeviceLayout::default();
    let one = layout.parse_into(wire, &ranges[..1], &mut [], &mut [], &mut [])?;
    let mut blocks = alloc::vec![MaybeUninit::uninit(); 2 * one.blocks];
    let mut shapes = alloc::vec![MaybeUninit::uninit(); one.shapes];
    let mut symbols = alloc::vec![MaybeUninit::uninit(); one.symbols];
    let size = MetadataSize {
        blocks: blocks.len(),
        ..one
    };
    assert_eq!(
        layout.parse_into(
            wire,
            &ranges,
            &mut blocks[..size.blocks - 1],
            &mut shapes[..size.shapes - 1],
            &mut symbols[..size.symbols - 1]
        )?,
        size
    );
    assert_eq!(
        layout.parse_into(wire, &ranges, &mut blocks, &mut shapes, &mut symbols)?,
        size
    );
    // SAFETY: the second pass filled both sets of block records.
    let (a, b) = unsafe { (blocks[0].assume_init(), blocks[one.blocks].assume_init()) };
    assert_eq!(a.shape, b.shape);
    assert_eq!(a.header, b.header);
    assert_eq!(a.body, b.body);
    assert_ne!(a.base, b.base);
    assert_ne!(a.out, b.out);
    Ok(())
}
