// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Rust implementation of the PIVCO-Huffman wavelet-tree compression codec for arbitrary byte
//! streams (`0..=255`).
//!
//! - **General 256-symbol byte codec** ([`EncodedBytes`], [`ByteEncoder`], [`ByteDecoder`],
//!   [`compress_bytes`], [`decompress_bytes`]): length-limited (`<= 11`) flat-aware Huffman trees
//!   (`PH` raw bitmaps + equal-depth flat-subtree unpack) and optional `OrderPreserving` trees for direct `<` / `<=` / `>` / `>=` bitmap predicate
//!   pushdown and `O(depth)` point random access ([`decode_symbol_at`]).
//! - **Zero-copy borrowed view** ([`BytesView`]): every [`EncodedBytes`] read, served from trees,
//!   block offsets and a payload that a host such as a columnar array stores in buffers of its own.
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
//! bitmaps, flat-subtree codes and Pow2-Bin extra bits) is LSB-first: bit `b` of a byte slice is
//! `(bytes[b / 8] >> (b % 8)) & 1`.
//!
//! The format has two containers. They share one tree, one block payload layout and one set of
//! bitmap encodings:
//!
//! ```text
//!  Byte container, self-contained                   Integer codec, embedded in a host such as Vortex
//!  ┌──────────────────────────────────┐             ┌──────────────────────────────────────────────┐
//!  │ header (24 B, 8B aligned)        │             │ host metadata: tree bytes, features (u64),   │
//!  │ tree (+ optional segment trees)  │             │   block_shift, last_block_len                │
//!  │ pad 0..3 (to 4B alignment)       │             ├──────────────────────────────────────────────┤
//!  │ block offsets (u32 × (B + 1))    │             │ block_headers  (u32 words, B + 1 entries)    │
//!  │ block payloads (4B aligned)      │             │ tree_payload   (block payloads, back to back)│
//!  └──────────────────────────────────┘             │ raw_bits       (u64 words, Pow2-Bin low bits)│
//!                                                   └──────────────────────────────────────────────┘
//! ```
//!
//! - **Tree.** A tree serializes in pre-order, and every node starts with a [`TreeOpcode`]: a leaf
//!   and its symbol, an internal node and its two children, or a flat subtree of depth `2..=8`
//!   and its `2^depth` symbols. The tree is at most `11` levels deep, and each symbol appears at
//!   most once.
//! - **Block payload.** A leaf root writes an empty block, and a flat-subtree root writes one
//!   `depth`-bit code per value padded to `4` bytes. When the root is an internal node, the active
//!   pre-order walk splits into a `u16` header length (`hdr_len`), compact `node_headers` padded to
//!   `4` bytes, and a `body` of bitmaps and flat-subtree codes padded to `4` bytes. Each internal
//!   node with `n > 0` values writes a [`BitmapMarker`] in `node_headers` — plus `n_right: u16` for
//!   non-constant markers when at least one child is not a leaf, and any sparse count or rANS
//!   length — and writes its bitmap bytes in `body`. To skip a left subtree, a reader walks only
//!   its `node_headers` entries and advances its `body` cursor arithmetically.
//! - **Byte container.** A [`ContainerHeader`] holds the magic, version, feature bits, block size,
//!   decoded length and tree length. The tree, the `u32` offsets of the `B` blocks and the block
//!   payloads follow it.
//! - **Integer codec.** The host stores the tree, the feature word and the block geometry. The
//!   codec writes three buffers: per-block offsets into the other two, the block payloads of the
//!   Pow2-Bin symbols, and the raw low bits of each value.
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

mod bitmap_rans;
mod bytes;
mod codec;
mod error;
mod format;
pub mod inspect;
mod int;
mod joint;
mod simd;
mod tree;
mod wire;

pub use bytes::ByteDecoder;
pub use bytes::ByteEncoder;
pub use bytes::ByteOptions;
pub use bytes::BytePredicate;
pub use bytes::BytesView;
pub use bytes::DEFAULT_BYTE_BLOCK_SIZE;
pub use bytes::EncodedBytes;
pub use bytes::MAX_BYTE_BLOCK_SIZE;
pub use bytes::TreeCache;
pub use bytes::compress_bytes;
pub use bytes::compress_bytes_into;
#[cfg(feature = "std")]
pub use bytes::compress_bytes_parallel;
#[cfg(feature = "std")]
pub use bytes::compress_bytes_parallel_into;
#[cfg(feature = "std")]
pub use bytes::compress_bytes_with_tree_parallel_into;
pub use bytes::decode_symbol_at;
pub use bytes::decompress_bytes;
pub use bytes::decompress_bytes_into;
#[cfg(feature = "std")]
pub use bytes::decompress_bytes_parallel;
#[cfg(feature = "std")]
pub use bytes::decompress_bytes_parallel_into;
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
pub use int::encode_primitive_slice_with_cached_tree;
pub use int::estimate_compressed_bits;
pub use int::pow2_bin::EBITS_TABLE;
pub use int::pow2_bin::MAX_SYMS;
pub use int::pow2_bin::encode_pow2_bin;
pub use int::pow2_bin::max_nonneg_u64;
pub use int::pow2_bin::pow2_sym_and_ebits;
pub use int::pow2_bin::sym_max_value;
pub use int::validate_block_headers;
pub use joint::JointEffort;
pub use joint::ShallowDepth;
pub use joint::joint_optimize_lengths;
pub use tree::EMPTY_TREE_BYTES;
pub use tree::HistogramSampling;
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
