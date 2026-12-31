// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Static inputs for the device framing pass in gpu-support/plan.h.

use super::{LEAF, Tile};
use crate::{
    BYTE_BLOCK_SIZE, Error, PivcoTree, Result,
    bytes::ContainerView,
    error::pivco_ensure,
    tree::{ChildSpec, PivcoNode},
};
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

/// Prefixes shared by consecutive blocks using the same tree. Each GPU group
/// looks up its own pair of offsets in the original, validated wire directory.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanRun {
    first: u32,
    directory: u32,
    body: u32,
    header: u32,
    base: u32,
    rank: u32,
    tile: u32,
    out: u32,
    remaining: u32,
    tree: Template,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Template {
    shape: u32,
    alphabet: u32,
    count: u16,
    splits: u8,
    depth: u8,
}

const _: () =
    assert!(size_of::<PlanRun>() == 48 && BYTE_BLOCK_SIZE == 32768 && Tile::BYTES == 1024);

/// Required element counts for writing metadata into shared allocations.
#[repr(C)]
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetadataSize {
    /// Runs of blocks with a common template.
    pub runs: usize,
    /// Static tree descriptors.
    pub shapes: usize,
    /// Alphabet bytes.
    pub symbols: usize,
}

impl MetadataSize {
    /// Whether all required records fit into the corresponding allocations.
    #[must_use]
    pub fn fits(self, capacity: Self) -> bool {
        self.runs <= capacity.runs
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

/// Directory and tree templates for GPU parsing. No block header or bitmap is
/// interpreted on the host. Backends construct this internally from checked
/// views and must never accept caller-edited buffers as trusted device input.
#[derive(Default)]
pub struct DeviceLayout {
    // Reuse just the small index, never a parsed PivcoTree per segment.
    templates: Vec<Template>,
    /// Total number of GPU block jobs across all runs.
    pub blocks: u32,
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
        runs: &mut [MaybeUninit<PlanRun>],
        shapes: &mut [MaybeUninit<u32>],
        symbols: &mut [MaybeUninit<u8>],
    ) -> Result<MetadataSize> {
        pivco_ensure!(wire.len() <= u32::MAX as usize - 16, "GPU input too large");
        let mut runs = Fixed::new(runs);
        let mut shapes = Fixed::new(shapes);
        let mut symbols = Fixed::new(symbols);
        let mut tree = PivcoTree::single_symbol(0);
        let mut raw = None;
        let (mut blocks, mut nodes, mut words, mut tiles, mut out) = (0u32, 0u32, 0u32, 0u32, 0u32);
        self.root_only = true;
        for group in containers.chunk_by(|a, b| a == b) {
            let range = &group[0];
            let bytes = wire
                .get(range.clone())
                .ok_or_else(|| Error::InvalidArgument("GPU container out of bounds".into()))?;
            let view = ContainerView::parse(bytes, &mut ())?;
            let (directory, body, header) = view.stream_offsets(range.end as u32);
            // Mark referenced trees before streaming through the tree section.
            // Unused and raw-only trees still have to pass validation.
            self.templates.clear();
            self.templates.resize(view.num_trees, Template::default());
            for i in 0..view.num_blocks() {
                if !view.block_is_raw(i) {
                    self.templates[view.block_tree(i)].count = 1;
                }
            }
            for (slot, bytes) in self.templates.iter_mut().zip(view.trees()) {
                tree.parse_for_decode_into(bytes)?;
                if slot.count != 0 {
                    *slot = compile(&tree, &mut shapes, &mut symbols)?;
                }
            }
            for _ in group {
                let end = advance(out, view.len)?;
                let mut previous = None;
                for i in 0..view.num_blocks() {
                    let t = if view.block_is_raw(i) {
                        *raw.get_or_insert_with(|| {
                            let shape = shapes.len as u32;
                            shapes.emit(9);
                            Template {
                                shape,
                                count: 1,
                                ..Template::default()
                            }
                        })
                    } else {
                        self.templates[view.block_tree(i)]
                    };
                    if previous != Some(t.shape) {
                        runs.emit(PlanRun {
                            first: blocks,
                            directory: directory + 8 * i as u32,
                            body,
                            header,
                            base: nodes,
                            rank: words,
                            tile: tiles,
                            out,
                            remaining: end - out,
                            tree: t,
                        });
                        previous = Some(t.shape);
                    }
                    let len = (end - out).min(BYTE_BLOCK_SIZE as u32);
                    self.root_only &= t.splits <= 1;
                    let capacity = len.div_ceil(32) * u32::from(t.depth) + u32::from(t.splits);
                    words = advance(words, capacity as usize)?;
                    pivco_ensure!(u32::from(t.count) < LEAF - nodes, "GPU node index overflow");
                    nodes += u32::from(t.count);
                    tiles += len.div_ceil(Tile::BYTES);
                    out += len;
                    blocks += 1;
                }
            }
        }
        self.blocks = blocks;
        self.nodes = nodes;
        self.words = words;
        self.tiles = tiles;
        self.len = out as usize;
        Ok(MetadataSize {
            runs: runs.len,
            shapes: shapes.len,
            symbols: symbols.len,
        })
    }
}

// One word per tree node. Low byte is the opcode, then six parent bits
// (lane + right edge) and two nine-bit children (index or tagged literal).
// Terminals reuse the left field for the symbol or local alphabet offset.
// See expand_shape in gpu-support/plan.h.
fn compile(
    tree: &PivcoTree,
    shapes: &mut Fixed<'_, u32>,
    symbols: &mut Fixed<'_, u8>,
) -> Result<Template> {
    let mut t = Template {
        shape: shapes.len as u32,
        alphabet: symbols.len as u32,
        count: tree.nodes.len() as u16,
        splits: 0,
        depth: tree.max_internal_depth(),
    };

    let mut parents = [0u32; 32];
    for (i, node) in tree.nodes.iter().enumerate() {
        let mut child = |edge, side| match edge {
            ChildSpec::Leaf(sym) => 256 | u32::from(sym),
            ChildSpec::Node(index) => {
                if tree.nodes.len() <= 32 {
                    parents[usize::from(index)] = i as u32 | side;
                }
                u32::from(index)
            }
        };
        let code = match *node {
            PivcoNode::SingleLeaf { sym } => u32::from(sym) << 14,
            PivcoNode::Flat {
                depth,
                base_rank,
                vertical,
            } => {
                // Literal edges already carry their symbol. Only flat lookups
                // need an alphabet, packed in traversal order within the tree.
                let start = usize::from(base_rank);
                let count = 1usize << depth;
                let offset = symbols.len as u32 - t.alphabet;
                advance(symbols.len as u32, count)?;
                symbols.extend_slice(&tree.rank_to_sym[start..start + count]);
                u32::from(depth) | (u32::from(vertical) << 7) | (offset << 14)
            }
            PivcoNode::Internal {
                left_child,
                right_child,
                ..
            } => {
                t.splits += 1;
                16 | (child(left_child, 0) << 14) | (child(right_child, 32) << 23)
            }
        };
        shapes.emit(code | (parents.get(i).copied().unwrap_or_default() << 8));
    }
    Ok(t)
}

#[cfg(test)]
#[test]
fn shared_ranges_miri() -> Result<()> {
    let wire = include_bytes!("../../tests/golden/v1/block_32768.pvco");
    let mut layout = DeviceLayout::default();
    let both = wire.repeat(2);
    let ranges = [wire.len()..both.len(), 0..wire.len()];
    let mut runs = [MaybeUninit::uninit(); 2];
    let size = layout.parse_into(&both, &ranges, &mut runs, &mut [], &mut [])?;
    assert_eq!(layout.len, 4 * crate::BYTE_BLOCK_SIZE);
    assert_eq!(layout.blocks, 4);
    assert_eq!(size.runs, runs.len());
    assert_eq!(size.shapes, 4); // Two split nodes per container.
    assert_eq!(size.symbols, 0);
    // SAFETY: both runs fit even with no template capacity.
    let [first, last] = runs.map(|r| unsafe { r.assume_init() });
    assert_eq!(first.header - last.header, wire.len() as u32);
    assert_eq!(first.body - last.body, wire.len() as u32);
    assert_eq!(first.directory - last.directory, wire.len() as u32);
    assert_eq!(last.out, first.remaining);
    assert_eq!(last.base, 2 * u32::from(first.tree.count));
    assert_eq!(last.first, 2);
    let storage = layout.templates.as_ptr();
    assert!(
        layout
            .parse_into(wire, &ranges, &mut runs, &mut [], &mut [])
            .is_err()
    );
    layout.parse_into(&both, &ranges, &mut runs, &mut [], &mut [])?;
    assert_eq!(storage, layout.templates.as_ptr());
    assert_eq!(
        layout.parse_into(wire, &[], &mut runs, &mut [], &mut [])?,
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
    let mut runs = alloc::vec![MaybeUninit::uninit(); 2 * one.runs];
    let mut shapes = alloc::vec![MaybeUninit::uninit(); one.shapes];
    let mut symbols = alloc::vec![MaybeUninit::uninit(); one.symbols];
    let size = MetadataSize {
        runs: runs.len(),
        ..one
    };
    assert_eq!(
        layout.parse_into(
            wire,
            &ranges,
            &mut runs[..size.runs - 1],
            &mut shapes[..size.shapes - 1],
            &mut symbols[..size.symbols - 1]
        )?,
        size
    );
    assert_eq!(
        layout.parse_into(wire, &ranges, &mut runs, &mut shapes, &mut symbols)?,
        size
    );
    // SAFETY: the second pass filled both sets of run records.
    let (a, b) = unsafe { (runs[0].assume_init(), runs[one.runs].assume_init()) };
    assert_eq!(a.tree, b.tree);
    assert_eq!(a.header, b.header);
    assert_eq!(a.body, b.body);
    assert_ne!(a.base, b.base);
    assert_ne!(a.out, b.out);
    Ok(())
}
