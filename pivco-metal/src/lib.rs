// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Optional Metal execution of existing Pivco byte streams.
#![cfg_attr(all(feature = "metal", target_os = "macos"), doc = include_str!("../README.md"))]
#![no_std]

#[cfg(all(feature = "metal", any(test, target_os = "macos")))]
extern crate alloc;

#[cfg(all(feature = "metal", any(test, target_os = "macos")))]
mod schedule;

#[cfg(all(feature = "metal", target_os = "macos"))]
mod device;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub use device::MetalDevice;

#[cfg(all(feature = "metal", target_os = "macos"))]
mod bulk;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod decoder;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub use decoder::{MetalDecoder, MetalWorkspace, Submission};
