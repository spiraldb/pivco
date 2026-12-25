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
//!   block offsets, headers and bodies. [`EncodedBytes::into_parts`] transfers the buffers to a
//!   host that chooses their alignment and physical placement.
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

// Crate structure, bottom up. Everything is `no_std` + `alloc` unless `std` is enabled.
//
//   wire, format, error   Field parsers and feature bits for the container (FORMAT.md).
//   tree, joint, vertical Tree fitting and serialization; flat-subtree packing layouts.
//   bitmap_rans           Node bitmap codecs: raw, sparse and static rANS, with size estimates.
//   simd                  Kernels, one `arch_*` file per target, selected by a runtime `Level`.
//   codec                 One block of symbols <-> one wavelet-tree payload. Safe code only.
//   bytes, budget         The public byte container: blocks, segments, views, size budgets.
//   cost, inspect         CPU cost model, and the byte-level layout as the decoder reads it.
//   candidates (feature)  Offline pools of whole encodings for the CPU and GPU selectors.
//   gpu (feature)         Device decode plans built from a `BytesView`; no device code.
//
// CPU and GPU read the same streams. There is one encoder and one wire format; a GPU reader is
// another consumer of `BytesView`, never a second format. The two sides meet in `codec::plan`:
// one recursive traversal parses and checks a block's framing, and a fold decides what to do at
// each node. The CPU fold decodes symbols with the `simd` kernels. The `gpu` fold decodes
// nothing and records flat descriptors, which the separate `pivco-cuda` crate uploads and
// executes. So a framing rule is implemented once, and a stream the CPU rejects for its framing
// cannot be planned for a device either.
//
// Gating is by Cargo feature for optional API (`candidates`, `gpu`, `gpu-cost`, `oracle`), by
// target architecture inside `simd` only (a test keeps it out of every other file), and by the
// custom cfgs declared in `[lints.rust]` (`codspeed`, `pivco_bless`) for benches and golden
// files. Nothing in this crate is gated on a GPU toolchain.
#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

mod bitmap_rans;
mod budget;
mod bytes;
#[cfg(feature = "candidates")]
pub mod candidates;
mod codec;
pub mod cost;
mod error;
mod format;
// Host-side planning only, so it builds on any target, including ones with no GPU.
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod inspect;
mod joint;
mod simd;
mod tree;
mod vertical;
mod wire;

pub use budget::BudgetChoice;
pub use budget::SizeBudget;
pub use budget::compress_bytes_budgeted;
pub use budget::compress_bytes_budgeted_into;
pub use bytes::ByteDecoder;
pub use bytes::ByteEncoder;
pub use bytes::ByteOptions;
pub use bytes::ByteParts;
pub use bytes::BytePredicate;
pub use bytes::BytesView;
pub use bytes::DEFAULT_BYTE_BLOCK_SIZE;
pub use bytes::EncodedBytes;
pub use bytes::MAX_BYTE_BLOCK_SIZE;
pub use bytes::TreeCache;
pub use bytes::compress_bytes;
pub use bytes::compress_bytes_into;
pub use bytes::decode_symbol_at;
pub use bytes::decompress_bytes;
pub use bytes::decompress_bytes_into;
pub use bytes::decompressed_len;
pub use bytes::estimate_byte_compressed_bits;
pub use codec::ByteBlock;
pub use codec::DecodeWorkspace;
pub use codec::RankPredicate;
pub use error::Error;
pub use error::Result;
pub use format::FormatFeatures;
pub use format::FormatVersion;
pub use joint::JointEffort;
pub use joint::ShallowDepth;
pub use joint::joint_optimize_lengths;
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
