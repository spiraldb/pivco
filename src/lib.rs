// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Rust implementation of the PIVCO-Huffman wavelet-tree compression codec.
//!
//! Combines `Pow2-Bin + Raw-Bits` outer value decomposition (`150` bounded symbols + parallel `u64`
//! `raw_bits` stream) with Marcin Żukowski's bottom-up SIMD wavelet-tree symbol codec (`PH` raw
//! bitmaps + `PHA` skewed-bitmap compression + equal-depth flat-subtree SIMD unpack) and optional
//! `OrderPreserving` alphabet trees for direct `<` / `<=` / `>` / `>=` bitmap predicate pushdown.
//!
//! # Attribution
//!
//! The bottom-up SIMD wavelet-tree codec, `SABD` two-table merge, and equal-depth flat-subtree
//! design are based on Marcin Żukowski's Apache-2.0 licensed [`pivco-huffman`] C implementation
//! (commit `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, Copyright 2026 Marcin Żukowski) and
//! accompanying paper, Marcin Żukowski, *"PivCo-Huffman"* (`arXiv:2606.05765`, v1.0, 2026-06-04).
//!
//! [`pivco-huffman`]: https://github.com/MarcinZukowski/pivco-huffman

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

mod bitmap_rans;
mod codec;
mod error;
mod pow2_bin;
mod simd;
mod tree;

pub use codec::BlockReader;
pub use codec::DEFAULT_BLOCK_SHIFT;
pub use codec::DecodeWorkspace;
pub use codec::EncodedPivcoBuffers;
pub use codec::MAX_BLOCK_SHIFT;
pub use codec::MAX_BLOCK_VALUES;
pub use codec::MIN_BLOCK_SHIFT;
pub use codec::PivcoBlockOffset;
pub use codec::PivcoOptions;
pub use codec::RankPredicate;
pub use codec::Validity;
pub use codec::block_header_stride;
pub use codec::encode_primitive_slice;
pub use codec::estimate_compressed_bits;
pub use codec::validate_block_headers;
pub use error::Error;
pub use error::Result;
pub use pow2_bin::EBITS_TABLE;
pub use pow2_bin::MAX_SYMS;
pub use pow2_bin::encode_pow2_bin;
pub use pow2_bin::max_nonneg_u64;
pub use pow2_bin::pow2_sym_and_ebits;
pub use pow2_bin::sym_max_value;
pub use tree::EMPTY_TREE_BYTES;
pub use tree::PivcoTree;
pub use tree::PivcoTreeMode;
pub use tree::compute_tree_max_ebits;

#[cfg(test)]
mod tests;
