// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! PIVCO++ v3 wavelet-tree compression codec.
//!
//! Combines three orthogonal upgrades over baseline PIVCO-Huffman while
//! preserving bounded-work point random access and `no_std` + `alloc`
//! portability:
//!
//! 1. **Maximal `Flat(D = 2..=6)` subtree collapsing**: uniform-depth Huffman
//!    subtrees at depth `>= 2` collapse into a single bit-packed `D`-bit lookup
//!    node, avoiding per-level bitmap merges.
//! 2. **Dual Plain / Gray-Tile RRR-15 bitmaps** (internal `rrr` module): each
//!    internal node bitmap picks the smallest of `AllZero`, `AllOne`, `Raw`,
//!    `RrrGray` (Gray-coded 15-bit tiles for run-structured bitmaps), and
//!    `RrrPlain` (standard 15-bit RRR tiles for sparse/skewed bitmaps) with
//!    compressed class headers (`AllZero`, `BitPack1..=4`, `Rice0..=2`). Decode
//!    uses a single 64 KiB `decode_plain` LUT and computes `inv_gray15`
//!    arithmetically (4 shifts + 4 XORs).
//! 3. **Adaptive 1-level `ctx1` Order-1 root**: when adjacent root bits are
//!    correlated, the root bitmap splits by 1-bit context across 8 independent
//!    1024-value lanes (`O1_LANES = 8`), enabling parallel reconstruction and
//!    bounded-work random access.
//!
//! # Complexity
//!
//! - **Parsing / validation (`from_bytes`)**: eager `O(n)` up-front validation
//!   of every block header, bitmap stream, Order-1 lane cursor, and (for
//!   `PV3I`) per-block `raw_bits` byte span. Streams larger than
//!   [`MAX_STREAM_LEN`] are rejected.
//! - **Point random access (`get`)**: `O(depth)` on `Raw`, `AllZero`, `AllOne`,
//!   and `Flat` nodes; `O(block)` worst-case (bounded by `BLOCK_LEN = 8_192`
//!   and `O1_LANE_LEN = 1_024`) when traversing Gray-coded RRR-15 bitmaps or
//!   `ctx1` Order-1 roots (not pure `O(depth)`).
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
//! [`PivcoPpBytes::from_bytes`] and [`PivcoPpU32::from_bytes`] eagerly validate
//! every header field, stream length (`<= MAX_STREAM_LEN`), Kraft sum, block
//! offset, RRR-15 class/offset range, Order-1 lane cursor boundary, and
//! per-block `PV3I` raw-bit byte span up-front before returning `Ok(...)`.
//! Because validated instances hold owned, checked buffers, all subsequent
//! [`PivcoPpBytes::decode_into`], [`PivcoPpBytes::get`],
//! [`PivcoPpU32::decode_into`], and [`PivcoPpU32::get`] calls are memory-safe
//! and panic-free.
//!
//! # Planned upstream integration into core `pivco`
//!
//! This module serves as a staging prototype for integrating these techniques
//! into the core `pivco` wire format (`FORMAT.md`):
//!
//! - **Reserved [`crate::BitmapMarker`] framing (no [`crate::FormatFeatures`]
//!   bit needed)**: both `Rrr15Plain`/`Rrr15Gray` and `Ctx1Root` fit inside
//!   `FORMAT.md`'s existing `node_headers`/`body` layout using reserved
//!   [`crate::BitmapMarker`] values (`0x05..=0x7F`). Older readers already
//!   reject unknown `BitmapMarker` values, so no new feature bit is required.
//! - **Block geometry alignment**: core `pivco` uses `16 KiB` / `32 KiB`
//!   blocks (`DEFAULT_BYTE_BLOCK_SIZE` / `MAX_BYTE_BLOCK_SIZE`) rather than
//!   this module's `BLOCK_LEN = 8_192`; upstream integration will align tile
//!   and lane counts with core `pivco` block sizes.
//! - **Apples-to-apples benchmarking**: follow-up PRs will benchmark `RRR-15`
//!   and `ctx1` directly on core `pivco` flat-aware trees against `pha`
//!   (`sparse` + 32-lane static byte-rANS) before promoting markers into the
//!   stable wire format.

pub(crate) mod pack;
pub(crate) mod rrr;
mod wavelet_pp;

pub use wavelet_pp::BLOCK_LEN;
pub use wavelet_pp::MAX_STREAM_LEN;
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
