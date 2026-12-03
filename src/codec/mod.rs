// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Core `Pow2-Bin + PIVCO` block wire layout, encoder, and shared compression-ratio estimator.

#![expect(clippy::cast_possible_truncation)]

mod encode;

use alloc::vec;
use alloc::vec::Vec;

use num_traits::float::FloatCore;

pub use encode::EncodedPivcoBuffers;
pub use encode::Validity;
pub use encode::encode_primitive_slice;

use crate::bitmap_rans::estimate_node_bitmap_bits;
use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::error::pivco_err;
use crate::pow2_bin::EBITS_TABLE;
use crate::pow2_bin::MAX_SYMS;
use crate::tree::ChildSpec;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;
use crate::tree::PivcoTreeMode;

/// Minimum supported `log2(block_values)` (`2^10 = 1,024`).
pub const MIN_BLOCK_SHIFT: u8 = 10;

/// Default `log2(block_values)` (`2^12 = 4,096`).
pub const DEFAULT_BLOCK_SHIFT: u8 = 12;

/// Maximum supported `log2(block_values)` (`2^13 = 8,192`).
pub const MAX_BLOCK_SHIFT: u8 = 13;

/// Maximum number of elements per block (`8,192`).
pub const MAX_BLOCK_VALUES: usize = 1 << MAX_BLOCK_SHIFT;

/// Maximum bytes in one block's bitmap (`8,192 / 8 = 1,024`).
pub(super) const MAX_BM_BYTES: usize = MAX_BLOCK_VALUES / 8;

/// Byte size of one `block_headers` sentinel entry when `!has_extra_bits` (`[tree_byte_offset: u32]`).
pub const BLOCK_HEADER_BYTES_NO_EXTRA: usize = 4;

/// Byte size of one `block_headers` sentinel entry when `has_extra_bits`
/// (`[tree_byte_offset: u32, raw_word_offset: u32]`).
pub const BLOCK_HEADER_BYTES_WITH_EXTRA: usize = 8;

/// Returns the byte stride of each entry in `block_headers` (`4` without extra bits, `8` with extra bits).
#[inline]
#[must_use]
pub const fn block_header_stride(has_extra_bits: bool) -> usize {
    if has_extra_bits {
        BLOCK_HEADER_BYTES_WITH_EXTRA
    } else {
        BLOCK_HEADER_BYTES_NO_EXTRA
    }
}

/// Encoder configuration for `vortex-pivco`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PivcoOptions {
    /// Tree construction mode (`Huffman` or `OrderPreserving`).
    pub tree_mode: PivcoTreeMode,
    /// Enable skewed per-node bitmap compression (`PHA`: sparse indices + 32-lane static byte-rANS).
    pub pha_enabled: bool,
    /// Enable equal-depth flat-subtree (`D in 2..=6`) SIMD packing.
    pub allow_flat: bool,
    /// `log2(block_values)` in `10..=13` (`1,024..=8,192`), or `0` for `DEFAULT_BLOCK_SHIFT` (12, 4,096 rows).
    pub block_shift: u8,
}

impl Default for PivcoOptions {
    fn default() -> Self {
        Self::pha()
    }
}

impl PivcoOptions {
    /// Raw wavelet-tree bitmaps + flat subtrees (`PH` mode: maximum decode speed, zero rANS).
    #[must_use]
    pub const fn ph() -> Self {
        Self {
            tree_mode: PivcoTreeMode::Huffman,
            pha_enabled: false,
            allow_flat: true,
            block_shift: DEFAULT_BLOCK_SHIFT,
        }
    }

    /// Adaptive skewed-bitmap wavelet tree (`PHA` mode: breaks Huffman's `1.0 bpv` floor).
    #[must_use]
    pub const fn pha() -> Self {
        Self {
            tree_mode: PivcoTreeMode::Huffman,
            pha_enabled: true,
            allow_flat: true,
            block_shift: DEFAULT_BLOCK_SHIFT,
        }
    }

    /// Order-preserving alphabet tree + adaptive skewed-bitmap coding (`OP-PHA` mode: enables
    /// direct `<` / `<=` / `>` / `>=` predicate pushdown on node bitmaps).
    #[must_use]
    pub const fn op_pha() -> Self {
        Self {
            tree_mode: PivcoTreeMode::OrderPreserving,
            pha_enabled: true,
            allow_flat: true,
            block_shift: DEFAULT_BLOCK_SHIFT,
        }
    }

    /// Overrides `block_shift` (`10..=13`, or `0` for `DEFAULT_BLOCK_SHIFT`).
    #[must_use]
    pub const fn with_block_shift(mut self, block_shift: u8) -> Self {
        self.block_shift = block_shift;
        self
    }
}

/// Estimates total compressed payload bits (wavelet-tree bitmaps + flat codes + raw extra bits)
/// for `total_valid` elements with `Pow2-Bin` symbol histogram `counts` encoded at `block_len`
/// elements per block using `options`.
///
/// If `counts.iter().sum::<u64>() < total_valid as u64`, the remaining positions are null-filled
/// into the most frequent exact symbol in `0..32`, matching the encoder's null-fill policy.
///
/// Returns `(estimated_bits, is_order_preserving)`, where `is_order_preserving` is `true` iff the
/// compiled tree's leaf order is strictly sorted (enabling range predicate pushdown).
pub fn estimate_compressed_bits(
    counts: &[u64; MAX_SYMS],
    total_valid: usize,
    block_len: usize,
    options: PivcoOptions,
) -> Result<(usize, bool)> {
    pivco_ensure!(
        (1..=MAX_BLOCK_VALUES).contains(&block_len),
        "Pivco block_len {block_len} must be in 1..={MAX_BLOCK_VALUES}"
    );
    let hist_sum = counts
        .iter()
        .copied()
        .try_fold(0u64, u64::checked_add)
        .ok_or_else(|| pivco_err!("Pivco histogram sum overflow"))?;
    let total_u64 = total_valid as u64;
    if total_valid == 0 {
        pivco_ensure_eq!(
            hist_sum,
            0,
            "Non-zero histogram counts for total_valid == 0"
        );
        return Ok((0, true));
    }
    pivco_ensure!(
        hist_sum <= total_u64,
        "Pivco histogram sum ({hist_sum}) exceeds total_valid ({total_valid})"
    );

    let mut sym_counts = *counts;
    if hist_sum < total_u64 {
        let mut fill_sym = 0usize;
        let mut best_exact = 0u64;
        for (sym, &cnt) in sym_counts[..32].iter().enumerate() {
            if cnt > best_exact {
                best_exact = cnt;
                fill_sym = sym;
            }
        }
        sym_counts[fill_sym] += total_u64 - hist_sum;
    }

    let tree = PivcoTree::build(&sym_counts, options.tree_mode, options.allow_flat);
    let mut rank_counts = vec![0u64; tree.rank_to_sym.len()];
    for (rank, &sym) in tree.rank_to_sym.iter().enumerate() {
        rank_counts[rank] = sym_counts[usize::from(sym)];
    }

    let mut raw_extra_bits = 0u128;
    for (sym, &cnt) in sym_counts.iter().enumerate() {
        let extra = EBITS_TABLE[sym];
        if extra > 0 && cnt > 0 {
            raw_extra_bits += u128::from(cnt) * u128::from(extra);
        }
    }

    let tree_bits = estimate_subtree_bits(
        &tree,
        0,
        0,
        tree.rank_to_sym.len(),
        &rank_counts,
        total_valid,
        block_len,
        options.pha_enabled,
    );
    let total_bits = FloatCore::ceil(tree_bits + (raw_extra_bits as f64)) as usize;
    Ok((total_bits, tree.is_order_preserving))
}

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
    let n_sample: u64 = rank_counts[lo_rank..hi_rank].iter().sum();
    if n_sample == 0 {
        return 0.0;
    }
    match &tree.nodes[usize::from(node_idx)] {
        PivcoNode::SingleLeaf { .. } => 0.0,
        PivcoNode::Flat { depth, .. } => (n_sample as f64) * f64::from(*depth),
        PivcoNode::Internal {
            tree_depth,
            pivot_rank,
            left_child,
            right_child,
        } => {
            let piv = usize::from(*pivot_rank);
            let k_left_sample: u64 = rank_counts[lo_rank..piv].iter().sum();
            let k_right_sample = n_sample - k_left_sample;

            let bm_bits = if total_rows > block_len {
                let num_blocks = (total_rows as f64) / (block_len as f64);
                let n_block = FloatCore::round((n_sample as f64) / num_blocks)
                    .clamp(1.0, block_len as f64) as usize;
                let k_right_block = if k_right_sample == 0 {
                    0
                } else if k_right_sample == n_sample {
                    n_block
                } else {
                    FloatCore::round(
                        ((k_right_sample as f64) * (n_block as f64)) / (n_sample as f64),
                    )
                    .clamp(1.0, n_block.saturating_sub(1).max(1) as f64)
                        as usize
                };
                (estimate_node_bitmap_bits(
                    n_block,
                    k_right_block,
                    usize::from(*tree_depth),
                    pha_enabled,
                ) as f64)
                    * num_blocks
            } else {
                estimate_node_bitmap_bits(
                    n_sample as usize,
                    k_right_sample as usize,
                    usize::from(*tree_depth),
                    pha_enabled,
                ) as f64
            };

            let l_bits = match left_child {
                ChildSpec::Leaf(_) => 0.0,
                ChildSpec::Node(l_idx) => estimate_subtree_bits(
                    tree,
                    *l_idx,
                    lo_rank,
                    piv,
                    rank_counts,
                    total_rows,
                    block_len,
                    pha_enabled,
                ),
            };
            let r_bits = match right_child {
                ChildSpec::Leaf(_) => 0.0,
                ChildSpec::Node(r_idx) => estimate_subtree_bits(
                    tree,
                    *r_idx,
                    piv,
                    hi_rank,
                    rank_counts,
                    total_rows,
                    block_len,
                    pha_enabled,
                ),
            };
            bm_bits + l_bits + r_bits
        }
    }
}

/// Sentinel offset entry stored in `block_headers` (`(num_blocks + 1)` entries total).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PivcoBlockOffset {
    /// Byte offset (before subtracting `tree_base_offset`) into `tree_payload`.
    pub tree_byte_offset: u32,
    /// `u64`-word offset (before subtracting `raw_base_word_offset`) into `raw_bits` (`0` when `!has_extra_bits`).
    pub raw_word_offset: u32,
}

impl PivcoBlockOffset {
    /// Reads sentinel entry `entry_idx` (`0..=num_blocks`) from host `block_headers`.
    #[inline]
    #[must_use]
    pub fn read_at(headers_bytes: &[u8], entry_idx: usize, has_extra_bits: bool) -> Self {
        if has_extra_bits {
            let base = entry_idx * BLOCK_HEADER_BYTES_WITH_EXTRA;
            let hdr = &headers_bytes[base..base + BLOCK_HEADER_BYTES_WITH_EXTRA];
            Self {
                tree_byte_offset: u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]),
                raw_word_offset: u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]),
            }
        } else {
            let base = entry_idx * BLOCK_HEADER_BYTES_NO_EXTRA;
            let hdr = &headers_bytes[base..base + BLOCK_HEADER_BYTES_NO_EXTRA];
            Self {
                tree_byte_offset: u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]),
                raw_word_offset: 0,
            }
        }
    }

    #[inline]
    pub(super) fn write_into(self, has_extra_bits: bool, dst: &mut Vec<u32>) {
        dst.push(self.tree_byte_offset.to_le());
        if has_extra_bits {
            dst.push(self.raw_word_offset.to_le());
        }
    }
}
