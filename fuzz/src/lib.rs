// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Fuzz targets for `pivco`. The `fuzz_targets/` binaries are thin `libfuzzer-sys` wrappers
//! around the functions here, so that `cargo test` can run every target on stable without
//! libFuzzer. See `README.md` for what each target checks and how to run it.

pub mod bytes;
pub mod generate;
pub mod int;
pub mod parse;
pub mod spec;

use pivco::__fuzz::KernelCap;

/// Caps this thread's SIMD kernels for one input, and restores the native kernels when dropped,
/// so that a failing input does not leak its cap into the next one.
pub struct KernelCapGuard;

impl KernelCapGuard {
    #[must_use]
    pub fn set(cap: KernelCap) -> Self {
        pivco::__fuzz::set_kernel_cap(cap);
        Self
    }
}

impl Drop for KernelCapGuard {
    fn drop(&mut self) {
        pivco::__fuzz::set_kernel_cap(KernelCap::Native);
    }
}
