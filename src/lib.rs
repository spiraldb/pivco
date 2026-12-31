// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Rust implementation of the PIVCO-Huffman wavelet-tree compression codec for arbitrary byte
//! streams (`0..=255`).
//!
//! Use [`compress`] with a [`Strategy`] to write a standalone container, and
//! [`decompress`] to read one. A [`Compressor`] reuses scratch across calls.
//! A [`CompressionTree`] is immutable and can be shared by several compressors.
//!
//! ```
//! use pivco::{compress, decompress, Strategy};
//! let wire = compress(b"banana", Strategy::Balanced)?;
//! assert_eq!(decompress(&wire)?, b"banana");
//! # Ok::<(), pivco::Error>(())
//! ```
//!
//! - **Zero-copy borrowed view** ([`BytesView`]): use [`EncodedBytes::as_view`] for
//!   decoding, ranges, scalar access, and predicates. [`EncodedBytes::into_parts`]
//!   transfers the buffers to a host that chooses their alignment and placement.
//!
//! `FORMAT.md` defines the wire format and its extension rules. [`FormatFeatures`] holds a
//! stream's feature bits, and [`TreeOpcode`], [`BitmapMarker`] and [`ContainerHeader`] parse the
//! fields whose unlisted values are reserved.
//!
//! # Wire format
//!
//! <div class="warning">
//!
//! The wire format is not stable yet, and it will likely change. While the format is under active
//! development, releases carry a `SemVer` prerelease tag (`0.1.0-unstable.1`, `0.1.0-unstable.2`,
//! …). Any `-unstable.N` release may change the bytes it writes, and a new release may be unable
//! to read data written by an older one. Store only data that you can encode again from its
//! source. Once the wire format is frozen, the `-unstable.N` suffix will be dropped.
//!
//! </div>
//!
//! Every multi-byte integer is little-endian on every target. Every bit-packed stream (node
//! bitmaps and flat-subtree codes) is LSB-first: bit `b` of a byte slice is
//! `(bytes[b / 8] >> (b % 8)) & 1`.
//!
//! ```text
//!  Byte container, self-contained
//!  ┌──────────────────────────────────┐
//!  │ header (24 B, 8B aligned)        │
//!  │ tree (+ optional segment trees)  │
//!  │ pad 0..3 (to 4B alignment)       │
//!  │ (header, body) offsets × (B + 1) │
//!  │ block bodies (4B aligned)        │
//!  │ node headers for all blocks      │
//!  └──────────────────────────────────┘
//! ```
//!
//! - **Tree.** A tree serializes in pre-order, and every node starts with a [`TreeOpcode`]: a leaf
//!   and its symbol, an internal node and its two children, or a flat subtree of depth `2..=8`
//!   and its `2^depth` symbols. The tree is at most `11` levels deep, and each symbol appears at
//!   most once. Pivco chooses the packing layout when fitting a tree. The opcode tells readers
//!   whether to unpack each flat subtree horizontally or in 64 vertical lanes.
//! - **Byte container.** A [`ContainerHeader`], the trees and a directory of paired byte offsets
//!   precede two contiguous streams. The first holds the four-byte-aligned bodies. The second
//!   holds all blocks’ node headers. Two adjacent directory entries locate both
//!   spans of a [`ByteBlock`] without reading another block.
//! - **Block data.** Each active internal node writes a [`BitmapMarker`] and any counts or rANS
//!   length to the headers in preorder. Bitmap bytes and flat codes go into the body. A leaf
//!   root needs no data. Raw blocks store their bytes directly in the body.
//!
//! ## Extending the format
//!
//! These rules describe how the format will evolve once it is stable. Until then, a release may
//! break them.
//!
//! Every value the format does not list is reserved, and readers reject it instead of guessing.
//! That covers tree opcodes, bitmap markers, rANS variants and feature bits. A value, once
//! assigned, keeps its meaning. Readers check all of them once, when a stream or a block is
//! loaded, so the per-value loops never branch on format options.
//!
//! | Change | Mechanism | Old reader on new data |
//! | --- | --- | --- |
//! | New tree node kind | New [`TreeOpcode`] | Rejects: unknown opcode |
//! | New bitmap codec | New [`BitmapMarker`] | Rejects: unknown marker |
//! | Different rANS lanes or tables | New rANS variant | Rejects: unknown variant |
//! | Anything an old reader would misread | New [`FormatFeatures`] bit | Rejects: unsupported feature |
//!
//! A writer sets a feature bit only when the stream depends on it, so data that uses no new
//! feature stays readable by every older reader.
//!
//! [`FORMAT.md`] specifies every byte, including the rANS bitmap framing and its static tables.
//! [`EXAMPLES.md`] walks through the encoding of small inputs, byte by byte.
//!
//! [`FORMAT.md`]: https://github.com/spiraldb/pivco/blob/develop/FORMAT.md
//! [`EXAMPLES.md`]: https://github.com/spiraldb/pivco/blob/develop/EXAMPLES.md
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

/// Low-level encoder controls for codec experiments, tooling and custom trees.
/// Most applications should use [`crate::Strategy`] and [`crate::Compressor`].
pub mod advanced {
    pub use crate::budget::BudgetChoice;
    pub use crate::budget::compress_bytes_budgeted;
    pub use crate::budget::compress_bytes_budgeted_into;
    pub use crate::bytes::ByteEncoder;
    pub use crate::bytes::ByteOptions;
    pub use crate::bytes::compress_bytes;
    pub use crate::bytes::compress_bytes_into;
    pub use crate::bytes::estimate_byte_compressed_bits;
    pub use crate::joint::JointEffort;
    pub use crate::joint::ShallowDepth;
    pub use crate::joint::joint_optimize_lengths;
    pub use crate::tree::PivcoTreeMode;
}
#[cfg(test)]
use advanced::{
    BudgetChoice, PivcoTreeMode, compress_bytes, compress_bytes_budgeted,
    compress_bytes_budgeted_into, estimate_byte_compressed_bits, joint_optimize_lengths,
};
use advanced::{ByteEncoder, ByteOptions, JointEffort, ShallowDepth};

mod bitmap_rans;
mod budget;
mod bytes;
#[cfg(feature = "candidates")]
pub mod candidates;
mod codec;
mod compression_tree;
mod compressor;
pub mod cost;
mod error;
mod format;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod inspect;
mod joint;
mod search;
mod simd;
mod strategy;
mod tree;
mod vertical;
mod wire;

pub use budget::SizeBudget;
pub use bytes::BYTE_BLOCK_SIZE;
pub use bytes::ByteDecoder;
pub use bytes::ByteParts;
pub use bytes::BytePredicate;
pub use bytes::BytesView;
pub use bytes::EncodedBytes;
pub use bytes::decompress_bytes as decompress;
pub use compression_tree::CompressionTree;
pub use compressor::{Compressor, compress};
pub use strategy::Strategy;

pub use bytes::decode_symbol_at;
#[cfg(test)]
use bytes::decompress_bytes;
pub use bytes::decompress_bytes_into;
pub use bytes::decompressed_len;
pub use codec::ByteBlock;
pub use codec::DecodeWorkspace;
pub use codec::RankPredicate;
pub use error::Error;
pub use error::Result;
pub use format::FormatFeatures;
pub use format::FormatVersion;
pub use tree::EMPTY_TREE_BYTES;
pub use tree::MAX_CODE_LEN;
pub use tree::MAX_SYMBOLS;
pub use tree::PivcoTree;
pub use tree::accumulate_histogram;
pub use tree::histogram;
pub use wire::BitmapMarker;
pub use wire::ContainerHeader;
pub use wire::TreeOpcode;

#[cfg(test)]
mod tests;
