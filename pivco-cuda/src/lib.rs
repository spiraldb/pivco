// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Compare complete Pivco byte streams for GPU decoding.
//!
//! # Layers
//!
//! ```text
//!  pivco (core crate)            pivco-cuda (this crate)
//!  ──────────────────            ───────────────────────────────────────────────
//!  encoder, BytesView      ──▶   every input here is an ordinary encoded stream
//!  pivco::gpu::DecodePlan  ──▶   cuda.rs      safe wrapper over the C ABI   [cuda]
//!                                device.cu    kernels, dispatch, graphs     [cuda]
//!  pivco::gpu::cost        ──▶   profile.rs   work counts from a plan       [cost, selector]
//!  pivco::candidates       ──▶   selector.rs  rank encodings per target     [selector]
//! ```
//!
//! The core crate decides what a stream means and plans it; this crate only executes plans and
//! compares streams. Nothing here encodes, and a device never sees a format of its own: the
//! body bytes are uploaded as written, and the CPU decoder stays the reference that the device
//! tests compare against.
//!
//! # Features
//!
//! The library is `no_std` with `alloc` under every feature. The split is about what must be
//! installed. `candidates` and `selector` are host arithmetic over encoded streams and build
//! anywhere, including targets with no operating system. `cuda` and `cost` need the toolkit at
//! build time and a device at run time. Each item below is compiled only under the feature
//! that needs it, so a portable build contains no `extern "C"` declaration to link.

#![no_std]

extern crate alloc;

#[cfg(feature = "candidates")]
pub use pivco::candidates;

#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
pub use cuda::*;

// Shared by both halves: `cost` reads the device work counts, `selector` the host features.
#[cfg(any(feature = "cost", feature = "selector"))]
mod profile;
#[cfg(feature = "selector")]
pub use profile::features;
#[cfg(feature = "selector")]
pub mod selector;
