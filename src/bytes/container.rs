// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Container framing, tree sections, validated block directories and raw spans.
use super::BYTE_BLOCK_SIZE;
use crate::codec::ByteBlock;
use crate::codec::DecodeWorkspace;
use crate::error::Error;
use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::error::pivco_err;
use crate::format::FormatFeatures;
use crate::format::FormatVersion;
use crate::inspect::Field;
use crate::inspect::Trace;
use crate::tree::PivcoTree;
use crate::wire::BLOCK_OFFSET_MASK;
use crate::wire::ContainerHeader;
use crate::wire::RAW_BLOCK_BIT;
use alloc::vec::Vec;

/// Two little-endian u32 offsets, each relative to its own buffer.
pub(super) const ENTRY_SIZE: usize = 8;

pub(super) fn directory_size(blocks: usize) -> Result<usize> {
    blocks
        .checked_add(1)
        .and_then(|n| n.checked_mul(ENTRY_SIZE))
        .ok_or_else(|| Error::LimitExceeded("Pivco block directory length overflow".into()))
}

pub(super) fn directory_entries(
    offsets: &[u8],
) -> impl ExactSizeIterator<Item = (u32, u32)> + Clone + '_ {
    offsets
        .as_chunks::<ENTRY_SIZE>()
        .0
        .iter()
        .map(|entry| (le_u32_at(entry, 0), le_u32_at(entry, 1)))
}

#[inline]
pub(super) fn body_entry(offsets: &[u8], i: usize) -> u32 {
    le_u32_at(offsets, 2 * i + 1)
}

#[inline]
pub(super) fn block_at<'a>(
    offsets: &[u8],
    headers: &'a [u8],
    bodies: &'a [u8],
    i: usize,
) -> ByteBlock<'a> {
    let pair = &offsets[i * ENTRY_SIZE..(i + 2) * ENTRY_SIZE];
    let h0 = le_u32_at(pair, 0) as usize;
    let h1 = le_u32_at(pair, 2) as usize;
    let b0 = (le_u32_at(pair, 1) & BLOCK_OFFSET_MASK) as usize;
    let b1 = (le_u32_at(pair, 3) & BLOCK_OFFSET_MASK) as usize;
    ByteBlock {
        headers: &headers[h0..h1],
        body: &bodies[b0..b1],
    }
}

/// Validate both streams, allowing sliced directories to retain absolute offsets.
pub(super) fn validate_block_offsets(
    offsets: &[u8],
    headers: &[u8],
    bodies: &[u8],
    len: usize,
    exact: bool,
) -> Result<()> {
    let mut prev = 0u32;
    let mut hdr = 0u32;
    pivco_ensure!(offsets.len() >= ENTRY_SIZE, "Missing Pivco block directory");
    for (i, (next, raw_entry)) in directory_entries(offsets).enumerate() {
        let is_raw = (raw_entry & RAW_BLOCK_BIT) != 0;
        let off = raw_entry & BLOCK_OFFSET_MASK;
        pivco_ensure!(
            next >= hdr && next as usize <= headers.len(),
            "Invalid Pivco header offset at {i}"
        );
        if i == 0 {
            pivco_ensure!(
                !exact || next == 0,
                "First Pivco header offset must be zero"
            );
            pivco_ensure!(!exact || off == 0, "First Pivco body offset must be zero");
            pivco_ensure!(!exact || !is_raw, "First Pivco block offset has raw flag");
        } else {
            pivco_ensure!(!is_raw || next == hdr, "Pivco raw block has node headers");
            pivco_ensure!(
                off >= prev,
                "Pivco block_offsets not monotonic at {i} ({prev} > {off})"
            );
        }
        pivco_ensure!(
            off.is_multiple_of(4),
            "Pivco block offset {off} at {i} must be 4-byte aligned"
        );
        pivco_ensure!(
            off as usize <= bodies.len(),
            "Pivco body offset {off} at {i} exceeds the body buffer"
        );
        if i > 0 && is_raw {
            let b = i - 1;
            let blen = (len - b * BYTE_BLOCK_SIZE).min(BYTE_BLOCK_SIZE);
            let expected = blen.next_multiple_of(4);
            pivco_ensure_eq!(
                (off - prev) as usize,
                expected,
                "Pivco raw block {b} byte span ({}) != padded block_len ({expected})",
                off - prev
            );
            pivco_ensure!(
                bodies[prev as usize + blen..off as usize]
                    .iter()
                    .all(|&pad| pad == 0),
                "Pivco raw block {b} has non-zero alignment padding"
            );
        }
        hdr = next;
        prev = off;
    }
    pivco_ensure!(
        hdr <= BLOCK_OFFSET_MASK - prev,
        "Pivco byte payload exceeds 2 GiB offset limit"
    );
    if exact {
        pivco_ensure_eq!(
            hdr as usize,
            headers.len(),
            "Pivco final header offset must equal header length"
        );
    }
    Ok(())
}

/// Index of the tree that codes block `block_idx`, given one little-endian `u16` tree index per
/// block (or none, when every block uses tree `0`).
#[inline]
pub(super) fn block_tree_index(block_trees: &[u8], block_idx: usize) -> usize {
    block_trees
        .get(2 * block_idx..2 * block_idx + 2)
        .map_or(0, |c| usize::from(u16::from_le_bytes([c[0], c[1]])))
}

/// Reads the little-endian `u32` at index `i` of `words`.
#[inline]
pub(super) fn le_u32_at(words: &[u8], i: usize) -> u32 {
    let c = &words[4 * i..4 * i + 4];
    u32::from_le_bytes([c[0], c[1], c[2], c[3]])
}

#[derive(Clone, Copy)]
pub(super) struct TreePlanRef<'a> {
    pub(super) trees: &'a [PivcoTree],
    /// Little-endian `u16` tree index per block, or empty when there is one tree.
    pub(super) block_trees: &'a [u8],
}

impl<'a> TreePlanRef<'a> {
    #[inline]
    pub(super) fn tree_of(self, block_idx: usize) -> &'a PivcoTree {
        &self.trees[block_tree_index(self.block_trees, block_idx)]
    }

    pub(super) fn features(self) -> FormatFeatures {
        if self.trees.len() > 1 {
            FormatFeatures::SEGMENT_TREES
        } else {
            FormatFeatures::NONE
        }
    }

    /// The oldest format version that can read every tree and feature of the stream.
    pub(super) fn version(self) -> FormatVersion {
        self.trees
            .iter()
            .map(PivcoTree::version)
            .fold(self.features().since(), FormatVersion::max)
    }

    /// Header, trees and directory alignment. Empty streams omit the directory and padding.
    pub(super) fn prefix_len(self, len: usize) -> usize {
        let bytes = ContainerHeader::BYTES + self.trees[0].serialized_len() + self.section_len();
        if len == 0 {
            bytes
        } else {
            bytes.next_multiple_of(4)
        }
    }

    /// Both direct encoding and serialization of independent buffers use this framing.
    pub(super) fn write_prefix(self, len: usize, out: &mut Vec<u8>) -> Result<()> {
        let start = out.len();
        let tree_start = start + ContainerHeader::BYTES;
        out.resize(tree_start, 0);
        self.trees[0].write_to(out);
        let tree_len = u16::try_from(out.len() - tree_start)
            .map_err(|_| Error::LimitExceeded("PivcoTree metadata exceeds u16::MAX".into()))?;
        self.write_section_to(out)?;
        let header = ContainerHeader {
            version: self.version(),
            features: self.features(),
            len: len as u64,
            tree_len,
        };
        out[start..tree_start].copy_from_slice(&header.to_bytes()?);
        if len != 0 {
            out.resize(start + (out.len() - start).next_multiple_of(4), 0);
        }
        Ok(())
    }

    /// Exact byte length that [`Self::write_section_to`] appends, without allocating.
    fn section_len(self) -> usize {
        if self.trees.len() <= 1 {
            return 0;
        }
        let extra_trees_len: usize = self.trees[1..].iter().map(|t| 2 + t.serialized_len()).sum();
        2 + extra_trees_len + self.block_trees.len()
    }

    /// Appends the `SEGMENT_TREES` section that follows the first tree: the number of extra trees
    /// (`u16`), each as a `u16` length and its bytes, then one `u16` tree index per block.
    /// Writes nothing when there is one tree.
    fn write_section_to(self, out: &mut Vec<u8>) -> Result<()> {
        if self.trees.len() <= 1 {
            return Ok(());
        }
        let extra = u16::try_from(self.trees.len() - 1).map_err(|_| {
            Error::LimitExceeded("Pivco byte container has more than 65,536 trees".into())
        })?;
        out.extend_from_slice(&extra.to_le_bytes());
        for tree in &self.trees[1..] {
            let len_pos = out.len();
            out.extend_from_slice(&[0, 0]);
            let tree_start = out.len();
            tree.write_to(out);
            let len = u16::try_from(out.len() - tree_start)
                .map_err(|_| Error::LimitExceeded("PivcoTree metadata exceeds u16::MAX".into()))?;
            out[len_pos..len_pos + 2].copy_from_slice(&len.to_le_bytes());
        }
        out.extend_from_slice(self.block_trees);
        Ok(())
    }
}

/// A validated [`crate::compress`] container that borrows its block offsets and payload.
pub(crate) struct ContainerView<'a> {
    pub(super) first_tree: &'a [u8],
    /// Consecutive length-prefixed trees, excluding the tree count and block indices.
    extra_trees: &'a [u8],
    pub(crate) num_trees: usize,
    pub(crate) len: usize,
    /// One little-endian `u16` tree index per block, or empty when the stream has one tree.
    pub(super) block_trees: &'a [u8],
    /// Validated pairs of node header and body offsets.
    pub(super) offsets: &'a [u8],
    pub(super) headers: &'a [u8],
    pub(super) bodies: &'a [u8],
}

/// Reads a little-endian `u16` at `*pos`, advancing it.
fn read_u16(bytes: &[u8], pos: &mut usize) -> Result<u16> {
    let end = pos
        .checked_add(2)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| pivco_err!("Truncated Pivco byte container tree section"))?;
    let v = u16::from_le_bytes([bytes[*pos], bytes[*pos + 1]]);
    *pos = end;
    Ok(v)
}

impl<'a> ContainerView<'a> {
    /// Validate the framing and tree lengths. Callers parse the trees they need.
    pub(crate) fn parse(bytes: &'a [u8], trace: &mut impl Trace) -> Result<Self> {
        let header = ContainerHeader::parse_traced(bytes, trace)?;
        let len = usize::try_from(header.len)
            .map_err(|_| pivco_err!("Pivco byte length {} exceeds usize", header.len))?;
        let tree_len = usize::from(header.tree_len);

        let tree_start = ContainerHeader::BYTES;
        let tree_end = tree_start
            .checked_add(tree_len)
            .ok_or_else(|| Error::LimitExceeded("Pivco tree length overflow".into()))?;
        pivco_ensure!(
            tree_end <= bytes.len(),
            "Truncated Pivco byte container tree metadata"
        );
        let first_tree = &bytes[tree_start..tree_end];
        let mut extra_trees: &[u8] = &[];
        // Every opcode this crate parses is in the latest version, so only a container that
        // declares an older version needs its trees checked against it.
        let check_tree = |tree: &[u8]| -> Result<()> {
            if header.version < FormatVersion::LATEST {
                header
                    .version
                    .ensure_supports(crate::tree::validate_tree_bytes(tree)?)?;
            }
            Ok(())
        };
        check_tree(first_tree)?;
        let mut num_trees = 1usize;
        let num_blocks = len.div_ceil(BYTE_BLOCK_SIZE);

        let mut pos = tree_end;
        if len == 0 {
            pivco_ensure!(
                header.features.is_empty(),
                "Empty Pivco byte container must not set feature bits"
            );
            pivco_ensure_eq!(
                pos,
                bytes.len(),
                "Empty Pivco byte container must not have trailing payload bytes"
            );
            return Ok(Self {
                first_tree,
                extra_trees,
                num_trees,
                len: 0,
                block_trees: &[],
                offsets: &[],
                headers: &[],
                bodies: &[],
            });
        }

        let mut block_trees: &[u8] = &[];
        if header.features.contains(FormatFeatures::SEGMENT_TREES) {
            let extra = read_u16(bytes, &mut pos)?;
            trace.field(pos - 2, pos, Field::ExtraTrees(extra));
            pivco_ensure!(
                extra > 0,
                "Segmented Pivco byte container has no extra trees"
            );
            let extra_start = pos;
            for _ in 0..extra {
                let n = usize::from(read_u16(bytes, &mut pos)?);
                trace.field(
                    pos - 2,
                    pos,
                    Field::ExtraTreeLen {
                        tree: num_trees as u16,
                    },
                );
                let end = pos
                    .checked_add(n)
                    .filter(|&e| e <= bytes.len())
                    .ok_or_else(|| pivco_err!("Truncated Pivco byte container tree metadata"))?;
                check_tree(&bytes[pos..end])?;
                num_trees += 1;
                pos = end;
            }
            extra_trees = &bytes[extra_start..pos];
            let idx_end = num_blocks
                .checked_mul(2)
                .and_then(|n| n.checked_add(pos))
                .filter(|&e| e <= bytes.len())
                .ok_or_else(|| pivco_err!("Truncated Pivco byte container block tree indices"))?;
            block_trees = &bytes[pos..idx_end];
            for (b, c) in block_trees.as_chunks::<2>().0.iter().enumerate() {
                let t = usize::from(u16::from_le_bytes(*c));
                pivco_ensure!(
                    t < num_trees,
                    "Pivco block {b} names tree {t} of {num_trees}"
                );
                trace.field(
                    pos + 2 * b,
                    pos + 2 * b + 2,
                    Field::BlockTree {
                        block: b,
                        tree: t as u16,
                    },
                );
            }
            pos = idx_end;
        }

        let offsets_pad = (4 - (pos & 3)) & 3;
        let offsets_start = pos
            .checked_add(offsets_pad)
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| pivco_err!("Truncated Pivco byte container offsets pad"))?;
        pivco_ensure!(
            bytes[pos..offsets_start].iter().all(|&b| b == 0),
            "Non-zero Pivco byte container offsets pad byte"
        );
        if offsets_pad > 0 {
            trace.field(pos, offsets_start, Field::OffsetsPad);
        }
        pos = offsets_start;

        let offsets_bytes = directory_size(num_blocks)?;
        let payload_start = pos
            .checked_add(offsets_bytes)
            .ok_or_else(|| pivco_err!("Pivco payload offset overflow"))?;
        pivco_ensure!(
            payload_start <= bytes.len(),
            "Truncated Pivco byte container block_offsets"
        );

        let offsets = &bytes[pos..payload_start];
        let payload = &bytes[payload_start..];
        for (i, (offset, raw_entry)) in directory_entries(offsets).enumerate() {
            let end = pos + (i + 1) * ENTRY_SIZE;
            trace.field(
                end - ENTRY_SIZE,
                end - 4,
                Field::HeaderOffset { entry: i, offset },
            );
            trace.field(
                end - 4,
                end,
                Field::BlockOffset {
                    entry: i,
                    offset: raw_entry & BLOCK_OFFSET_MASK,
                    is_raw: (raw_entry & RAW_BLOCK_BIT) != 0,
                },
            );
        }
        let body_len = (body_entry(offsets, num_blocks) & BLOCK_OFFSET_MASK) as usize;
        let (bodies, headers) = payload
            .split_at_checked(body_len)
            .ok_or_else(|| pivco_err!("Truncated Pivco block bodies"))?;
        validate_block_offsets(offsets, headers, bodies, len, true)?;
        Ok(Self {
            first_tree,
            extra_trees,
            num_trees,
            len,
            block_trees,
            offsets,
            headers,
            bodies,
        })
    }

    // These lengths and bounds have already been checked by parse.
    fn extra_tree(&self, offset: usize) -> &'a [u8] {
        let data = &self.extra_trees[offset..];
        let len = u16::from_le_bytes([data[0], data[1]]);
        &data[2..2 + usize::from(len)]
    }

    pub(crate) fn trees(&self) -> impl Iterator<Item = &'a [u8]> {
        let mut offset = 0;
        core::iter::once(self.first_tree).chain((1..self.num_trees).map(move |_| {
            let tree = self.extra_tree(offset);
            offset += 2 + tree.len();
            tree
        }))
    }

    pub(super) fn workspace_bytes(&self) -> usize {
        if self.len == 0 {
            return 0;
        }
        crate::codec::scratch_capacity(BYTE_BLOCK_SIZE.min(self.len))
    }

    // The alignment prefix fits 256 offsets even after rounding down by 63 bytes.
    // Both the number of extra trees and each tree's length are u16, so the
    // entire length-prefixed region fits in u32 (65535 * 65537 bytes).
    const INDEX_SLOTS: usize = 256;

    fn index_stride(&self) -> usize {
        (self.num_trees - 1).div_ceil(Self::INDEX_SLOTS)
    }

    pub(super) fn index_extra_trees(&self, ws: &mut DecodeWorkspace) -> Result<()> {
        const BYTES: usize = ContainerView::INDEX_SLOTS * size_of::<u32>();
        const _: () = assert!(BYTES <= crate::codec::ROOT_SYM_OFFSET - 63);
        let slots = ws.buffer(BYTES).as_chunks_mut::<4>().0;
        let stride = self.index_stride();
        let mut offset = 0usize;
        for i in 0..self.num_trees - 1 {
            if i.is_multiple_of(stride) {
                slots[i / stride] = (offset as u32).to_ne_bytes();
            }
            let tree = self.extra_tree(offset);
            // The decoder tracks validation of the first 64 trees in a bitset.
            if i + 1 >= 64 {
                crate::tree::validate_tree_bytes(tree)?;
            }
            offset += 2 + tree.len();
        }
        Ok(())
    }

    pub(super) fn tree_bytes(&self, t: usize, ws: &DecodeWorkspace) -> &'a [u8] {
        if t == 0 {
            return self.first_tree;
        }
        // Direct lookup for up to 256 extra trees. For larger containers
        // skip at most 255 length prefixes when switching trees.
        let stride = self.index_stride();
        let slot = ws.scratch.as_chunks::<4>().0[(t - 1) / stride];
        let mut offset = u32::from_ne_bytes(slot) as usize;
        for _ in 0..(t - 1) % stride {
            offset += 2 + self.extra_tree(offset).len();
        }
        self.extra_tree(offset)
    }

    #[inline]
    pub(crate) fn num_blocks(&self) -> usize {
        (self.offsets.len() / ENTRY_SIZE).saturating_sub(1)
    }

    /// Index of the tree that codes block `block_idx`.
    #[inline]
    pub(crate) fn block_tree(&self, block_idx: usize) -> usize {
        block_tree_index(self.block_trees, block_idx)
    }

    #[inline]
    pub(crate) fn block(&self, i: usize) -> ByteBlock<'a> {
        block_at(self.offsets, self.headers, self.bodies, i)
    }

    #[inline]
    pub(super) fn all_blocks_raw(&self) -> bool {
        self.num_blocks() != 0 && (0..self.num_blocks()).all(|b| self.block_is_raw(b))
    }

    #[inline]
    pub(crate) fn block_is_raw(&self, block_idx: usize) -> bool {
        (body_entry(self.offsets, block_idx + 1) & RAW_BLOCK_BIT) != 0
    }
}

/// Copies an all-raw container after validating every tree, including unused segment trees.
/// `ContainerView` already checked each raw span and its zero alignment padding.
pub(super) fn decompress_raw_container(view: &ContainerView<'_>, out: &mut [u8]) -> Result<usize> {
    for tree in view.trees() {
        crate::tree::validate_tree_bytes(tree)?;
    }
    // Full blocks are aligned, so only the final block can have padding.
    out.copy_from_slice(&view.bodies[..view.len]);
    Ok(view.len)
}
