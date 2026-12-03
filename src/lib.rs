// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Rust implementation of the PIVCO-Huffman wavelet-tree compression codec.
//!
//! This version defines the wire format only: see `FORMAT.md` for the byte layout and
//! extension rules, [`FormatFeatures`] for the stream feature bits, and [`TreeOpcode`],
//! [`BitmapMarker`] and [`ContainerHeader`] for the fields whose unlisted values are reserved.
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
mod format;
mod pow2_bin;
#[allow(
    dead_code,
    reason = "the codec added later in the stack calls these kernels"
)]
mod simd;
mod tree;
mod wire;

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
pub use format::FormatFeatures;
pub use pow2_bin::EBITS_TABLE;
pub use pow2_bin::MAX_SYMS;
pub use pow2_bin::encode_pow2_bin;
pub use pow2_bin::max_nonneg_u64;
pub use pow2_bin::pow2_sym_and_ebits;
pub use pow2_bin::sym_max_value;
pub use tree::EMPTY_TREE_BYTES;
pub use tree::MAX_CODE_LEN;
pub use tree::MAX_SYMBOLS;
pub use tree::PivcoTree;
pub use tree::PivcoTreeMode;
pub use tree::accumulate_histogram;
pub use tree::compute_tree_max_ebits;
pub use tree::histogram;
pub use wire::BitmapMarker;
pub use wire::ContainerHeader;
pub use wire::TreeOpcode;

#[cfg(test)]
mod tests;
