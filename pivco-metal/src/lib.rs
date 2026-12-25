// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Optional Metal execution of existing Pivco byte streams.
#![no_std]

#[cfg(all(feature = "metal", target_os = "macos"))]
extern crate alloc;

#[cfg(all(feature = "metal", target_os = "macos"))]
mod device;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub use device::MetalDevice;

#[cfg(all(feature = "metal", target_os = "macos"))]
mod decoder;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub use decoder::MetalDecoder;
