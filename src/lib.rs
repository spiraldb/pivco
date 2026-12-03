// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Rust implementation of the PIVCO-Huffman wavelet-tree compression codec for arbitrary byte
//! streams (`0..=255`) and `Pow2-Bin + PIVCO` integer columns.
//!
//! - **General 256-symbol byte codec** ([`EncodedBytes`], [`ByteEncoder`], [`ByteDecoder`],
//!   [`compress_bytes`], [`decompress_bytes`]): length-limited (`<= 11`) flat-aware Huffman trees
//!   (`PH` raw bitmaps + `PHA` skewed-bitmap compression + equal-depth flat-subtree SIMD unpack)
//!   and optional `OrderPreserving` trees for direct `<` / `<=` / `>` / `>=` bitmap predicate
//!   pushdown and `O(depth)` point random access ([`decode_symbol_at`]).
//! - **`Pow2-Bin + PIVCO` integer codec** ([`encode_primitive_slice`], [`BlockReader`],
//!   [`PivcoOptions`]): outer `Pow2-Bin + Raw-Bits` bijection (`150` bounded symbols + parallel
//!   `u64` `raw_bits` stream) layered over the same wavelet-tree engine.
//!
//! `FORMAT.md` defines the wire format and its extension rules. [`FormatFeatures`] holds a
//! stream's feature bits, and [`TreeOpcode`], [`BitmapMarker`] and [`ContainerHeader`] parse the
//! fields whose unlisted values are reserved.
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
mod bytes;
mod codec;
mod error;
mod format;
pub mod inspect;
mod int;
mod simd;
mod tree;
mod wire;

pub use bytes::ByteDecoder;
pub use bytes::ByteEncoder;
pub use bytes::ByteOptions;
pub use bytes::BytePredicate;
pub use bytes::DEFAULT_BYTE_BLOCK_SIZE;
pub use bytes::EncodedBytes;
pub use bytes::MAX_BYTE_BLOCK_SIZE;
pub use bytes::compress_bytes;
pub use bytes::compress_bytes_into;
pub use bytes::decode_symbol_at;
pub use bytes::decompress_bytes;
pub use bytes::decompress_bytes_into;
pub use bytes::decompressed_len;
pub use bytes::estimate_byte_compressed_bits;
pub use codec::DecodeWorkspace;
pub use codec::MAX_BLOCK_SHIFT;
pub use codec::MAX_BLOCK_VALUES;
pub use codec::RankPredicate;
pub use error::Error;
pub use error::Result;
pub use format::FormatFeatures;
pub use int::BlockReader;
pub use int::DEFAULT_BLOCK_SHIFT;
pub use int::EncodedPivcoBuffers;
pub use int::IntTree;
pub use int::MIN_BLOCK_SHIFT;
pub use int::PivcoBlockOffset;
pub use int::PivcoOptions;
pub use int::Validity;
pub use int::block_header_stride;
pub use int::compute_tree_max_ebits;
pub use int::encode_primitive_slice;
pub use int::estimate_compressed_bits;
pub use int::pow2_bin::EBITS_TABLE;
pub use int::pow2_bin::MAX_SYMS;
pub use int::pow2_bin::encode_pow2_bin;
pub use int::pow2_bin::max_nonneg_u64;
pub use int::pow2_bin::pow2_sym_and_ebits;
pub use int::pow2_bin::sym_max_value;
pub use int::validate_block_headers;
pub use tree::EMPTY_TREE_BYTES;
pub use tree::MAX_CODE_LEN;
pub use tree::MAX_SYMBOLS;
pub use tree::PivcoTree;
pub use tree::PivcoTreeMode;
pub use tree::accumulate_histogram;
pub use tree::histogram;
pub use wire::BitmapMarker;
pub use wire::ContainerHeader;
pub use wire::TreeOpcode;

#[cfg(test)]
mod tests;
