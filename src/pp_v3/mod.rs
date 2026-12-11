// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! PIVCO++ v3 wavelet-tree compression codec.
//!
//! Combines three orthogonal upgrades over baseline PIVCO-Huffman while
//! preserving `O(depth)` point random access and `no_std` + `alloc` portability:
//!
//! 1. **Maximal `Flat(D = 2..=6)` subtree collapsing**: uniform-depth Huffman
//!    subtrees at depth `>= 2` collapse into a single bit-packed `D`-bit lookup
//!    node, avoiding per-level bitmap merges.
//! 2. **Dual Plain / Gray-Tile RRR-15 bitmaps** ([`rrr`]): each internal node
//!    bitmap picks the smallest of `AllZero`, `AllOne`, `Raw`, `RrrGray`
//!    (Gray-coded 15-bit tiles for run-structured bitmaps), and `RrrPlain`
//!    (standard 15-bit RRR tiles for sparse/skewed bitmaps) with compressed
//!    class headers (`AllZero`, `BitPack1..=4`, `Rice0..=2`).
//! 3. **Adaptive 1-level `ctx1` Order-1 root**: when adjacent root bits are
//!    correlated, the root bitmap splits by 1-bit context across 8 independent
//!    1024-value lanes (`O1_LANES = 8`), enabling parallel reconstruction and
//!    bounded-work random access.
//!
//! # Wire format
//!
//! Every multi-byte integer is little-endian and every bit-packed stream is
//! LSB-first.
//!
//! - **Byte container (`PV3B`)**:
//!   `magic[4] = "PV3B"`, `version: u8 = 3`, `rrr_variant_id: u8 = 1`,
//!   `len: u32`, followed (if `len > 0`) by the canonical Huffman tree
//!   (`(n_active - 1): u8` + `(sym, len)` pairs), and (if the root is not a
//!   single leaf) `block_offsets: [u32; num_blocks]`, `payload_len: u32`, and
//!   `payload`. Each block starts with a mode byte (`0` = Order-0, `1` =
//!   Order-1 root).
//! - **Integer container (`PV3I`)**:
//!   `magic[4] = "PV3I"`, `version: u8 = 3`, `flags: u8` (`1` = direct `u8`,
//!   `0` = `Pow2-Bin` + extra bits), `len: u32`, `syms_wire_len: u32`,
//!   embedded `PV3B` symbol stream, and (when `flags == 0 && len > 0`)
//!   `raw_block_offsets: [u32; num_blocks]`, `raw_bits_len: u32`, and
//!   per-block LSB-first extra bits.
//!
//! # Safety invariants
//!
//! [`PivcoPpBytes::from_bytes`] and [`PivcoPpU32::from_bytes`] validate every
//! header field, Kraft sum, block offset, RRR-15 class/offset range, and
//! Order-1 lane cursor boundary up-front before returning `Ok(...)`. Because
//! validated instances hold owned, checked buffers, all subsequent
//! [`PivcoPpBytes::decode_into`], [`PivcoPpBytes::get`],
//! [`PivcoPpU32::decode_into`], and [`PivcoPpU32::get`] calls are memory-safe
//! and panic-free.
//!
//! # Planned upstream PR split
//!
//! This module serves as the staging integration for three focused follow-up
//! PRs into the core `pivco` wire format:
//!
//! - **PR1**: `Flat(D = 2..=6)` subtree collapsing + Dual Plain/Gray RRR-15
//!   bitmap marker.
//! - **PR2**: 1-level `ctx1` Order-1 root bitmap framing with 8 independent
//!   lanes.
//! - **PR3**: Integer palette / `RiceSplit` framing for high-skew integer
//!   columns.

pub(crate) mod pack;
pub(crate) mod rrr;
mod wavelet_pp;

pub use wavelet_pp::BLOCK_LEN;
pub use wavelet_pp::O1_LANE_LEN;
pub use wavelet_pp::O1_LANES;
pub use wavelet_pp::PivcoPpBytes;
pub use wavelet_pp::PivcoPpConfig;
pub use wavelet_pp::PivcoPpU32;
pub use wavelet_pp::PpDecodeWorkspace;
pub use wavelet_pp::PpEncodeWorkspace;
pub use wavelet_pp::RRR_VARIANT_ID_DUAL15;
pub use wavelet_pp::decode_bytes;
pub use wavelet_pp::decode_bytes_into;
pub use wavelet_pp::decode_u32;
pub use wavelet_pp::decode_u32_into;
pub use wavelet_pp::encode_bytes;
pub use wavelet_pp::encode_bytes_with_config;
pub use wavelet_pp::encode_bytes_with_workspace;
pub use wavelet_pp::encode_u32;
pub use wavelet_pp::encode_u32_with_config;
pub use wavelet_pp::encode_u32_with_workspace;
