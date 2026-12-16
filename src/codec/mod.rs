// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! The symbol codec: one block of leaf ranks in, one wavelet-tree payload out, and back. It
//! knows nothing about what the symbols mean.

#![forbid(unsafe_code)]
#![expect(clippy::cast_possible_truncation)]

mod bits;
mod decode;
mod encode;
mod node_wire;
mod plan;
mod spine;

use alloc::vec;
use alloc::vec::Vec;

use num_traits::float::FloatCore;

pub(crate) use bits::PackedBits;

pub(crate) use decode::decode_symbol_at_block;
pub(crate) use encode::MAX_STACK_DEPTH;
pub(crate) use encode::encode_block_ranks;
pub(crate) use encode::encode_block_symbols_spine;
pub(crate) use encode::encode_two_leaf_block_trusted;
pub use spine::RankPredicate;

use crate::bitmap_rans::estimate_node_bitmap_bits;
use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::error::pivco_err;
use crate::simd::MERGE_OVERREAD;
use crate::tree::ChildSpec;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;

const _: () = assert!(crate::bytes::MAX_BYTE_BLOCK_SIZE <= u16::MAX as usize);

/// Maximum bytes in one block's bitmap (`32,768 / 8 = 4,096`).
pub(crate) const MAX_BM_BYTES: usize = crate::bytes::MAX_BYTE_BLOCK_SIZE / 8;

#[expect(clippy::too_many_arguments)]
pub(crate) fn estimate_subtree_bits(
    tree: &PivcoTree,
    node_idx: u16,
    lo_rank: usize,
    hi_rank: usize,
    rank_counts: &[u64],
    total_rows: usize,
    block_len: usize,
    pha_enabled: bool,
) -> f64 {
    let total_sample: u128 = rank_counts.iter().map(|&c| u128::from(c)).sum();
    if total_sample == 0 || total_rows == 0 {
        return 0.0;
    }
    let row_scale = (total_rows as f64) / (total_sample as f64);
    estimate_subtree_bits_scaled(
        tree,
        node_idx,
        lo_rank,
        hi_rank,
        rank_counts,
        total_rows,
        block_len,
        row_scale,
        pha_enabled,
    )
}

#[expect(clippy::too_many_arguments)]
fn estimate_subtree_bits_scaled(
    tree: &PivcoTree,
    node_idx: u16,
    lo_rank: usize,
    hi_rank: usize,
    rank_counts: &[u64],
    total_rows: usize,
    block_len: usize,
    row_scale: f64,
    pha_enabled: bool,
) -> f64 {
    let n_sample: u128 = rank_counts[lo_rank..hi_rank]
        .iter()
        .map(|&c| u128::from(c))
        .sum();
    if n_sample == 0 {
        return 0.0;
    }
    let n_est = (n_sample as f64) * row_scale;
    match &tree.nodes[usize::from(node_idx)] {
        PivcoNode::SingleLeaf { .. } => 0.0,
        PivcoNode::Flat { depth, .. } => n_est * f64::from(*depth),
        PivcoNode::Internal {
            tree_depth,
            pivot_rank,
            left_child,
            right_child,
        } => {
            let piv = usize::from(*pivot_rank);
            let k_left_sample: u128 = rank_counts[lo_rank..piv]
                .iter()
                .map(|&c| u128::from(c))
                .sum();
            let k_right_sample = n_sample - k_left_sample;
            let both_leaves = matches!(left_child, ChildSpec::Leaf(_))
                && matches!(right_child, ChildSpec::Leaf(_));
            let depth = usize::from(*tree_depth);
            let root_hdr_bits = if node_idx == 0 { 16usize } else { 0usize };

            let num_blocks = if total_rows > block_len {
                (total_rows as f64) / (block_len as f64)
            } else {
                1.0
            };
            let max_in_block = total_rows.min(block_len);
            let n_block =
                FloatCore::round(n_est / num_blocks).clamp(1.0, max_in_block as f64) as usize;
            let k_right_block = if k_right_sample == 0 {
                0
            } else if k_right_sample == n_sample {
                n_block
            } else {
                FloatCore::round(((k_right_sample as f64) / (n_sample as f64)) * (n_block as f64))
                    .clamp(1.0, n_block.saturating_sub(1).max(1) as f64) as usize
            };
            let bm_bits = ((root_hdr_bits
                + estimate_node_bitmap_bits(
                    n_block,
                    k_right_block,
                    depth,
                    both_leaves,
                    pha_enabled,
                )) as f64)
                * num_blocks;

            let l_bits = match left_child {
                ChildSpec::Leaf(_) => 0.0,
                ChildSpec::Node(l_idx) => estimate_subtree_bits_scaled(
                    tree,
                    *l_idx,
                    lo_rank,
                    piv,
                    rank_counts,
                    total_rows,
                    block_len,
                    row_scale,
                    pha_enabled,
                ),
            };
            let r_bits = match right_child {
                ChildSpec::Leaf(_) => 0.0,
                ChildSpec::Node(r_idx) => estimate_subtree_bits_scaled(
                    tree,
                    *r_idx,
                    piv,
                    hi_rank,
                    rank_counts,
                    total_rows,
                    block_len,
                    row_scale,
                    pha_enabled,
                ),
            };
            bm_bits + l_bits + r_bits
        }
    }
}

/// A borrowed block. A separate header slice replaces the inline length and padding.
#[derive(Clone, Copy)]
pub(crate) struct Block<'a> {
    pub(crate) headers: Option<&'a [u8]>,
    pub(crate) bytes: &'a [u8],
}

impl<'a> Block<'a> {
    pub(crate) fn local(bytes: &'a [u8]) -> Self {
        Self {
            headers: None,
            bytes,
        }
    }

    #[inline]
    pub(crate) fn split(self) -> Result<(&'a [u8], &'a [u8])> {
        match self.headers {
            Some(h) => Ok((h, self.bytes)),
            None => split_internal_block(self.bytes),
        }
    }

    #[inline]
    fn split_traced(
        self,
        trace: &mut impl crate::inspect::Trace,
    ) -> Result<(&'a [u8], &'a [u8], usize)> {
        use crate::inspect::Field;
        let (hdr, body) = self.split()?;
        let b0 = self.bytes.len() - body.len();
        if self.headers.is_none() {
            trace.field(0, 2, Field::HdrLen(hdr.len() as u16));
            if b0 > 2 + hdr.len() {
                trace.field(2 + hdr.len(), b0, Field::HeaderPad);
            }
        }
        Ok((hdr, body, b0))
    }
}

/// Splits an internal-root block payload into `(node_headers, body)`, validating `hdr_len`,
/// `b0 = (2 + hdr_len + 3) & !3 <= wire.len()`, and zero header pad bytes `wire[2 + hdr_len..b0]`.
#[inline]
pub(crate) fn split_internal_block(wire: &[u8]) -> Result<(&[u8], &[u8])> {
    pivco_ensure!(
        wire.len() >= 2,
        "Truncated PIVCO internal block header ({} bytes)",
        wire.len()
    );
    let hdr_len = usize::from(u16::from_le_bytes([wire[0], wire[1]]));
    let hdr_end = 2 + hdr_len;
    let b0 = (hdr_end + 3) & !3;
    pivco_ensure!(
        b0 <= wire.len(),
        "Truncated PIVCO block node_headers (b0={b0} > wire_len={})",
        wire.len()
    );
    for &pad in &wire[hdr_end..b0] {
        pivco_ensure_eq!(pad, 0, "Non-zero PIVCO block header pad byte {pad:#04x}");
    }
    Ok((&wire[2..hdr_end], &wire[b0..]))
}

/// Validates that `wire[used..]` has `< 4` trailing pad bytes and that every pad byte is `0`.
#[inline]
pub(super) fn verify_zero_tail_pad(wire: &[u8], used: usize) -> Result<()> {
    let trailing = wire.len().checked_sub(used).ok_or_else(|| {
        pivco_err!(
            "PIVCO block cursor {used} exceeds slice length {}",
            wire.len()
        )
    })?;
    pivco_ensure!(
        trailing < 4,
        "PIVCO block payload has unexpected trailing bytes ({trailing})"
    );
    for &pad in &wire[used..] {
        pivco_ensure_eq!(pad, 0, "Non-zero PIVCO block trailing pad byte {pad:#04x}");
    }
    Ok(())
}

/// Reads one little-endian `u16` from `hdr[*hcur..]` and advances `*hcur`.
#[inline]
pub(super) fn read_hdr_u16(hdr: &[u8], hcur: &mut usize) -> Result<u16> {
    let end = hcur
        .checked_add(2)
        .filter(|&e| e <= hdr.len())
        .ok_or_else(|| pivco_err!("Truncated PIVCO block node_headers u16"))?;
    let val = u16::from_le_bytes([hdr[*hcur], hdr[*hcur + 1]]);
    *hcur = end;
    Ok(val)
}

/// L1-resident reusable in-place ping-pong scratch buffers for multi-block `pivco` decoding and
/// spine predicate pushdown.
///
/// Larger children decode in-place into `out`'s tail while smaller children ping-pong through
/// `scratch`, bounding both symbol buffers to `2 * block_values + MERGE_OVERREAD` regardless of
/// tree alphabet width (bytes past `block_values` are never touched on valid streams, while the
/// extra slack lets SIMD merges take their unchecked fast path).
pub struct DecodeWorkspace {
    /// Decoded root symbol buffer (`2 * block_values + MERGE_OVERREAD`).
    pub(super) root_syms: Vec<u8>,
    /// Ping-pong partner symbol scratch buffer (`2 * block_values + MERGE_OVERREAD`).
    pub(super) scratch: Vec<u8>,
}

/// Odd 64-byte-multiple base offsets (`pivco_huffman_common.h:139-150`) so `base + 16,384` sits
/// mid-page on 16 KiB-page hosts (avoiding ~25-cycle page-split SIMD tail over-reads on Apple
/// Silicon) and `root_syms`, `scratch`, and `caller_out` never 4K/16K-alias in L1D.
pub(super) const ROOT_SYM_OFFSET: usize = 64 * 19;
pub(super) const SCRATCH_SYM_OFFSET: usize = 64 * 39;

#[inline]
const fn workspace_sym_cap(block_len: usize) -> usize {
    block_len * 2 + MERGE_OVERREAD
}

impl DecodeWorkspace {
    /// Creates an empty workspace that allocates nothing until a decode grows it.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            root_syms: Vec::new(),
            scratch: Vec::new(),
        }
    }

    /// Allocates an L1-resident workspace sized tightly to `tree` and `block_values`.
    #[must_use]
    pub fn for_tree(tree: &PivcoTree, block_values: usize) -> Self {
        let sym_cap = workspace_sym_cap(block_values);
        Self {
            root_syms: vec![0u8; ROOT_SYM_OFFSET + sym_cap],
            scratch: if tree.has_vec_vec {
                vec![0u8; SCRATCH_SYM_OFFSET + sym_cap]
            } else {
                Vec::new()
            },
        }
    }

    /// Total heap bytes reserved across the ping-pong symbol scratch buffers.
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        self.root_syms.len() + self.scratch.len()
    }

    /// Grows the buffers a block of `block_len` values under `tree` needs: `root_syms` only when
    /// the block decodes into it (`into_root`), and `scratch` only when the tree has a `VecVec`
    /// internal node.
    #[inline]
    pub(crate) fn ensure_for_tree(&mut self, tree: &PivcoTree, block_len: usize, into_root: bool) {
        let sym_cap = workspace_sym_cap(block_len);
        if into_root && self.root_syms.len() < ROOT_SYM_OFFSET + sym_cap {
            self.root_syms.resize(ROOT_SYM_OFFSET + sym_cap, 0);
        }
        if tree.has_vec_vec && self.scratch.len() < SCRATCH_SYM_OFFSET + sym_cap {
            self.scratch.resize(SCRATCH_SYM_OFFSET + sym_cap, 0);
        }
    }
}
