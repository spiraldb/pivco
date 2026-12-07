// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! The integer codec: the `Pow2-Bin` binning on top of the symbol codec.
//!
//! Every value splits into a small symbol, coded by the wavelet tree, and verbatim low bits,
//! stored in row order in `raw_bits` with a word offset per block. Nothing outside this module
//! knows about `Pow2-Bin` or raw bits: the symbol codec only offers per-symbol weight queries
//! ([`NodeWeights`]) that this module fills with raw widths.

#![expect(clippy::cast_possible_truncation)]

mod decode;
mod encode;
pub(crate) mod pow2_bin;
pub(crate) mod simd;
mod spine;

use alloc::vec;
use alloc::vec::Vec;

use num_traits::float::FloatCore;

pub use encode::EncodedPivcoBuffers;
pub use encode::Validity;
pub use encode::encode_primitive_slice;
pub use encode::encode_primitive_slice_with_cached_tree;

use crate::codec::MAX_BLOCK_SHIFT;
use crate::codec::MAX_BLOCK_VALUES;
use crate::codec::estimate_subtree_bits;
use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::error::pivco_err;
use crate::format::FormatFeatures;
use crate::tree::MAX_SYMBOLS;
use crate::tree::NodeWeights;
use crate::tree::PivcoTree;
use crate::tree::PivcoTreeMode;
use pow2_bin::EBITS_TABLE;
use pow2_bin::MAX_SYMS;

/// `Pow2-Bin` raw width of every byte symbol; symbols `>= MAX_SYMS` have none.
const RAW_WIDTHS: [u8; MAX_SYMBOLS] = {
    let mut w = [0u8; MAX_SYMBOLS];
    let mut s = 0;
    while s < MAX_SYMS {
        w[s] = EBITS_TABLE[s];
        s += 1;
    }
    w
};

/// Builds the tree for `Pow2-Bin` symbol counts (`0..MAX_SYMS`) with explicit `block_values`.
pub(crate) fn build_tree_with_options_and_block(
    counts: &[u64; MAX_SYMS],
    opts: PivcoOptions,
    block_values: usize,
) -> PivcoTree {
    let mut full = [0u64; MAX_SYMBOLS];
    full[..MAX_SYMS].copy_from_slice(counts);
    PivcoTree::from_histogram_bounded(
        &full,
        opts.tree_mode,
        opts.allow_flat,
        crate::tree::MAX_CODE_LEN,
        opts.joint_effort,
        opts.pha_enabled,
        block_values,
        MAX_SYMS,
    )
    .expect("MAX_CODE_LEN is always valid")
}

/// Builds the tree for `Pow2-Bin` symbol counts (`0..MAX_SYMS`).
pub(crate) fn build_tree_with_options(counts: &[u64; MAX_SYMS], opts: PivcoOptions) -> PivcoTree {
    let block_values = 1usize
        << if opts.block_shift == 0 {
            DEFAULT_BLOCK_SHIFT
        } else {
            opts.block_shift
        };
    build_tree_with_options_and_block(counts, opts, block_values)
}

/// Builds the tree for `Pow2-Bin` symbol counts (`0..MAX_SYMS`).
pub(crate) fn build_tree(
    counts: &[u64; MAX_SYMS],
    mode: PivcoTreeMode,
    allow_flat: bool,
) -> PivcoTree {
    let mut full = [0u64; MAX_SYMBOLS];
    full[..MAX_SYMS].copy_from_slice(counts);
    PivcoTree::from_histogram(&full, mode, allow_flat)
}

/// Computes `max_ebits` across all leaf symbols of `tree`.
#[must_use]
pub fn compute_tree_max_ebits(tree: &PivcoTree) -> u8 {
    tree.rank_to_sym()
        .iter()
        .map(|&s| RAW_WIDTHS[usize::from(s)])
        .max()
        .unwrap_or(0)
}

/// A wavelet tree over `Pow2-Bin` symbols, with the raw width of every node precomputed for
/// point access. Derefs to the [`PivcoTree`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntTree {
    tree: PivcoTree,
    raw_widths: NodeWeights,
    max_ebits: u8,
}

impl IntTree {
    /// Wraps `tree`. Symbols `>= MAX_SYMS` count as having no raw bits.
    #[must_use]
    pub fn new(tree: PivcoTree) -> Self {
        let raw_widths = NodeWeights::new(&tree, &RAW_WIDTHS);
        let max_ebits = compute_tree_max_ebits(&tree);
        Self {
            tree,
            raw_widths,
            max_ebits,
        }
    }

    /// Parses serialized tree bytes, rejecting symbols outside the `Pow2-Bin` alphabet.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Ok(Self::new(PivcoTree::from_bytes_bounded(bytes, MAX_SYMS)?))
    }

    /// Re-parses serialized tree bytes into `self` without allocating or moving the tree, as
    /// [`PivcoTree::parse_into`] does, and refreshes the derived raw widths.
    ///
    /// # Errors
    /// Returns an error if the bytes are malformed or hold a symbol outside the `Pow2-Bin`
    /// alphabet. `self` then holds [`PivcoTree::single_symbol`]`(0)`.
    pub fn parse_into(&mut self, bytes: &[u8]) -> Result<()> {
        let result = self.tree.parse_into(bytes, MAX_SYMS);
        self.raw_widths = NodeWeights::new(&self.tree, &RAW_WIDTHS);
        self.max_ebits = compute_tree_max_ebits(&self.tree);
        result
    }

    /// The wavelet tree.
    #[must_use]
    pub const fn tree(&self) -> &PivcoTree {
        &self.tree
    }

    /// Largest raw width of any leaf symbol.
    #[must_use]
    pub const fn max_ebits(&self) -> u8 {
        self.max_ebits
    }

    /// Whether any leaf symbol has raw bits, so that `raw_bits` and 8-byte block headers exist.
    #[must_use]
    pub const fn has_extra_bits(&self) -> bool {
        self.max_ebits > 0
    }

    pub(crate) const fn raw_widths(&self) -> &NodeWeights {
        &self.raw_widths
    }
}

impl core::ops::Deref for IntTree {
    type Target = PivcoTree;

    fn deref(&self) -> &PivcoTree {
        &self.tree
    }
}

/// Minimum supported `log2(block_values)` (`2^10 = 1,024`).
pub const MIN_BLOCK_SHIFT: u8 = 10;

/// Default `log2(block_values)` (`2^12 = 4,096`).
pub const DEFAULT_BLOCK_SHIFT: u8 = 12;

/// Byte size of one `block_headers` sentinel entry when `!has_extra_bits` (`[tree_byte_offset: u32]`).
const BLOCK_HEADER_BYTES_NO_EXTRA: usize = 4;

/// Byte size of one `block_headers` sentinel entry when `has_extra_bits`
/// (`[tree_byte_offset: u32, raw_word_offset: u32]`).
const BLOCK_HEADER_BYTES_WITH_EXTRA: usize = 8;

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

/// Returns the encoded element count of block `block_idx` in a chunk with `num_blocks` blocks.
#[inline]
#[must_use]
const fn block_len_for(
    block_idx: usize,
    num_blocks: usize,
    block_values: usize,
    last_block_len: u16,
) -> usize {
    if block_idx + 1 < num_blocks {
        block_values
    } else {
        last_block_len as usize
    }
}

/// Encoder configuration for `vortex-pivco`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PivcoOptions {
    /// Tree construction mode (`Huffman` or `OrderPreserving`).
    pub tree_mode: PivcoTreeMode,
    /// Enable skewed per-node bitmap compression (`PHA`: sparse indices + 32-lane static byte-rANS).
    pub pha_enabled: bool,
    /// Enable equal-depth flat-subtree (`D in 2..=8`) SIMD packing.
    pub allow_flat: bool,
    /// `log2(block_values)` in `10..=13` (`1,024..=8,192`), or `0` for `DEFAULT_BLOCK_SHIFT` (12, 4,096 rows).
    pub block_shift: u8,
    /// Optional joint flat-shape / shallow-skeleton effort (`Plain`, `Swift`, `Turbo`, `Hyper`,
    /// `Flat`, `Auto`, `Exact`).
    pub joint_effort: crate::JointEffort,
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
            joint_effort: crate::JointEffort::Plain,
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
            joint_effort: crate::JointEffort::Plain,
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
            joint_effort: crate::JointEffort::Plain,
        }
    }

    /// Overrides `block_shift` (`10..=13`, or `0` for `DEFAULT_BLOCK_SHIFT`).
    #[must_use]
    pub const fn with_block_shift(mut self, block_shift: u8) -> Self {
        self.block_shift = block_shift;
        self
    }

    /// Overrides `joint_effort` (e.g. `Swift`, `Turbo`, `Hyper`, `Flat`).
    #[must_use]
    pub const fn with_joint_effort(mut self, effort: crate::JointEffort) -> Self {
        self.joint_effort = effort;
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

    let tree = build_tree_with_options_and_block(&sym_counts, options, block_len);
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
    pub(crate) fn write_into(self, has_extra_bits: bool, dst: &mut Vec<u32>) {
        dst.push(self.tree_byte_offset.to_le());
        if has_extra_bits {
            dst.push(self.raw_word_offset.to_le());
        }
    }
}

/// Host-pinned view over encoded PIVCO buffers and metadata used by block decode, point access,
/// and spine predicate pushdown.
#[derive(Clone, Copy)]
pub struct BlockReader<'a> {
    /// Chunk-level wavelet tree with its `Pow2-Bin` raw widths.
    pub tree: &'a IntTree,
    /// Raw little-endian bytes of `block_headers`.
    pub headers_bytes: &'a [u8],
    /// Each block's wavelet-tree payload in the split block layout (`FORMAT.md`), concatenated.
    pub tree_payload: &'a [u8],
    /// Contiguous little-endian `u64` words of verbatim extra bits.
    pub raw_bits: &'a [u8],
    /// Base byte offset subtracted from each header's `tree_byte_offset`.
    pub tree_base_offset: u32,
    /// Base `u64`-word offset subtracted from each header's `raw_word_offset`.
    pub raw_base_word_offset: u32,
    /// `log2(block_values)` in `10..=13`.
    pub block_shift: u8,
    /// In-block starting element offset of this slice.
    pub offset: u16,
    /// Logical element length of this slice.
    pub len: usize,
    /// Encoded element count of the final block.
    pub last_block_len: u16,
}

impl<'a> BlockReader<'a> {
    /// Builds a validated [`BlockReader`] over encoded integer buffers and host metadata.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - `features` sets any bit unsupported by the integer codec ([`FormatFeatures::from_bits_for_int`]),
    /// - `block_shift` is outside `MIN_BLOCK_SHIFT..=MAX_BLOCK_SHIFT`,
    /// - `offset`, `len`, or `last_block_len` are inconsistent with `block_shift`, or
    /// - `headers_bytes` fails [`validate_block_headers`].
    #[expect(clippy::too_many_arguments)]
    pub fn try_new(
        tree: &'a IntTree,
        features: u64,
        headers_bytes: &'a [u8],
        tree_payload: &'a [u8],
        raw_bits: &'a [u8],
        tree_base_offset: u32,
        raw_base_word_offset: u32,
        block_shift: u8,
        offset: u16,
        len: usize,
        last_block_len: u16,
    ) -> Result<Self> {
        let _ = FormatFeatures::from_bits_for_int(features)?;
        pivco_ensure!(
            (MIN_BLOCK_SHIFT..=MAX_BLOCK_SHIFT).contains(&block_shift),
            "Pivco block_shift {block_shift} must be in {MIN_BLOCK_SHIFT}..={MAX_BLOCK_SHIFT}"
        );
        let block_values = 1usize << block_shift;
        let expected_blocks = if len == 0 {
            pivco_ensure_eq!(offset, 0, "Empty Pivco BlockReader must have offset == 0");
            pivco_ensure_eq!(
                last_block_len,
                0,
                "Empty Pivco BlockReader must have last_block_len == 0"
            );
            0
        } else {
            let offset_usize = usize::from(offset);
            let last_len_usize = usize::from(last_block_len);
            pivco_ensure!(
                offset_usize < block_values,
                "Pivco BlockReader offset ({offset}) must be < block_values ({block_values})"
            );
            pivco_ensure!(
                (1..=block_values).contains(&last_len_usize),
                "Pivco BlockReader last_block_len ({last_block_len}) must be in 1..={block_values}"
            );
            let end = offset_usize
                .checked_add(len)
                .ok_or_else(|| pivco_err!("Pivco BlockReader offset + len overflow"))?;
            let blocks = end.div_ceil(block_values);
            let total_encoded = (blocks - 1)
                .checked_mul(block_values)
                .and_then(|v| v.checked_add(last_len_usize))
                .ok_or_else(|| pivco_err!("Pivco BlockReader total encoded length overflow"))?;
            pivco_ensure!(
                end <= total_encoded,
                "Pivco BlockReader slice end ({end}) exceeds encoded block capacity ({total_encoded})"
            );
            blocks
        };
        validate_block_headers(
            headers_bytes,
            tree_payload.len(),
            raw_bits.len(),
            tree_base_offset,
            raw_base_word_offset,
            expected_blocks,
            tree.has_extra_bits(),
        )?;
        Ok(Self {
            tree,
            headers_bytes,
            tree_payload,
            raw_bits,
            tree_base_offset,
            raw_base_word_offset,
            block_shift,
            offset,
            len,
            last_block_len,
        })
    }

    /// Returns the number of elements per full block (`1 << block_shift`).
    #[inline]
    #[must_use]
    pub const fn block_values(&self) -> usize {
        1usize << self.block_shift
    }

    /// Returns the number of blocks covered by this view.
    #[inline]
    #[must_use]
    pub const fn num_blocks(&self) -> usize {
        if self.len == 0 {
            0
        } else {
            (self.offset as usize + self.len).div_ceil(1usize << self.block_shift)
        }
    }

    /// Returns the encoded element count of block `block_idx`.
    #[inline]
    #[must_use]
    pub const fn block_len(&self, block_idx: usize) -> usize {
        block_len_for(
            block_idx,
            self.num_blocks(),
            self.block_values(),
            self.last_block_len,
        )
    }

    #[inline]
    pub(crate) fn block_tree_slice(&self, block_idx: usize) -> &'a [u8] {
        let start_hdr =
            PivcoBlockOffset::read_at(self.headers_bytes, block_idx, self.tree.has_extra_bits());
        let end_hdr = PivcoBlockOffset::read_at(
            self.headers_bytes,
            block_idx + 1,
            self.tree.has_extra_bits(),
        );
        let base = self.tree_base_offset as usize;
        let rel_start = (start_hdr.tree_byte_offset as usize) - base;
        let rel_end = (end_hdr.tree_byte_offset as usize) - base;
        &self.tree_payload[rel_start..rel_end]
    }

    #[inline]
    pub(crate) fn block_raw_slice(&self, block_idx: usize) -> &'a [u8] {
        let start_hdr = PivcoBlockOffset::read_at(self.headers_bytes, block_idx, true);
        let end_hdr = PivcoBlockOffset::read_at(self.headers_bytes, block_idx + 1, true);
        let base = self.raw_base_word_offset as usize;
        let rel_start = ((start_hdr.raw_word_offset as usize) - base) * 8;
        let rel_end = ((end_hdr.raw_word_offset as usize) - base) * 8;
        &self.raw_bits[rel_start..rel_end]
    }
}

/// Validates all `(expected_blocks + 1)` sentinel entries in `block_headers` against
/// `tree_payload_len`, `raw_bits_len`, `tree_base_offset`, `raw_base_word_offset`, and
/// `has_extra_bits`.
pub fn validate_block_headers(
    headers_bytes: &[u8],
    tree_payload_len: usize,
    raw_bits_len: usize,
    tree_base_offset: u32,
    raw_base_word_offset: u32,
    expected_blocks: usize,
    has_extra_bits: bool,
) -> Result<()> {
    if expected_blocks == 0 {
        pivco_ensure!(
            headers_bytes.is_empty(),
            "Empty PivcoArray must have empty block_headers"
        );
        pivco_ensure_eq!(
            tree_payload_len,
            0,
            "Empty PivcoArray must have empty tree_payload"
        );
        pivco_ensure_eq!(raw_bits_len, 0, "Empty PivcoArray must have empty raw_bits");
        pivco_ensure_eq!(
            tree_base_offset,
            0,
            "Empty PivcoArray must have tree_base_offset == 0"
        );
        pivco_ensure_eq!(
            raw_base_word_offset,
            0,
            "Empty PivcoArray must have raw_base_word_offset == 0"
        );
        return Ok(());
    }

    pivco_ensure!(
        tree_base_offset.is_multiple_of(4),
        "Pivco tree_base_offset ({tree_base_offset}) must be 4-byte aligned"
    );

    let stride = block_header_stride(has_extra_bits);
    let expected_headers_len = expected_blocks
        .checked_add(1)
        .and_then(|n| n.checked_mul(stride))
        .ok_or_else(|| pivco_err!("Pivco block_headers byte length overflow"))?;
    pivco_ensure_eq!(
        headers_bytes.len(),
        expected_headers_len,
        "Pivco block_headers byte length mismatch"
    );

    let first = PivcoBlockOffset::read_at(headers_bytes, 0, has_extra_bits);
    pivco_ensure!(
        first.tree_byte_offset.is_multiple_of(4),
        "Pivco hdr[0].tree_byte_offset ({}) must be 4-byte aligned",
        first.tree_byte_offset
    );
    pivco_ensure!(
        first.tree_byte_offset >= tree_base_offset,
        "Pivco hdr[0].tree_byte_offset ({}) precedes tree_base_offset ({tree_base_offset})",
        first.tree_byte_offset
    );
    if has_extra_bits {
        pivco_ensure!(
            raw_bits_len.is_multiple_of(8),
            "Pivco raw_bits byte length ({raw_bits_len}) must be a multiple of 8"
        );
        pivco_ensure!(
            first.raw_word_offset >= raw_base_word_offset,
            "Pivco hdr[0].raw_word_offset ({}) precedes raw_base_word_offset ({raw_base_word_offset})",
            first.raw_word_offset
        );
    } else {
        pivco_ensure_eq!(
            raw_base_word_offset,
            0,
            "Pivco raw_base_word_offset must be 0 when !has_extra_bits"
        );
        pivco_ensure_eq!(
            raw_bits_len,
            0,
            "Pivco raw_bits must be empty when !has_extra_bits"
        );
    }

    let mut prev = first;
    for b in 0..expected_blocks {
        let next = PivcoBlockOffset::read_at(headers_bytes, b + 1, has_extra_bits);
        pivco_ensure!(
            next.tree_byte_offset.is_multiple_of(4),
            "Pivco hdr[{}].tree_byte_offset ({}) must be 4-byte aligned",
            b + 1,
            next.tree_byte_offset
        );
        pivco_ensure!(
            prev.tree_byte_offset <= next.tree_byte_offset,
            "Pivco block {b} tree_byte_offset not monotonic ({} > {})",
            prev.tree_byte_offset,
            next.tree_byte_offset
        );
        if has_extra_bits {
            pivco_ensure!(
                prev.raw_word_offset <= next.raw_word_offset,
                "Pivco block {b} raw_word_offset not monotonic ({} > {})",
                prev.raw_word_offset,
                next.raw_word_offset
            );
        }
        prev = next;
    }

    let needed_tree_len = (prev.tree_byte_offset - tree_base_offset) as usize;
    pivco_ensure!(
        needed_tree_len <= tree_payload_len,
        "Pivco hdr[B].tree_byte_offset - tree_base_offset ({needed_tree_len}) exceeds tree_payload length ({tree_payload_len})"
    );

    if has_extra_bits {
        let needed_raw_words = (prev.raw_word_offset - raw_base_word_offset) as usize;
        let needed_raw_bytes = needed_raw_words
            .checked_mul(8)
            .ok_or_else(|| pivco_err!("Pivco raw_bits byte length overflow"))?;
        pivco_ensure!(
            needed_raw_bytes <= raw_bits_len,
            "Pivco (hdr[B].raw_word_offset - raw_base_word_offset) * 8 ({needed_raw_bytes}) exceeds raw_bits length ({raw_bits_len})"
        );
    }

    Ok(())
}
