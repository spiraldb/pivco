// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Rust implementation of the PIVCO-Huffman wavelet-tree compression codec.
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
#![allow(
    dead_code,
    reason = "the block codec, which lands later in the stack, uses these items"
)]

extern crate alloc;

mod bitmap_rans;
mod error;
mod format;
mod simd;
mod tree;
mod wire;

pub use error::Error;
pub use error::Result;
pub use format::FormatFeatures;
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
