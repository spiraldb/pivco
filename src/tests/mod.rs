// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::panic,
    clippy::similar_names,
    clippy::unwrap_used,
    clippy::use_debug
)]

mod bytes;
mod format;
mod int;
mod rans;
mod simd;
mod tree;

use crate::Result;

/// Runs `f` with every SIMD kernel level this machine has: on `x86_64`, with every kernel, then
/// without AVX-512 so the AVX2 kernels run, then with the scalar fallbacks.
fn with_each_simd_level(f: impl Fn() -> Result<()>) -> Result<()> {
    f()?;
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    for cap in [
        crate::simd::KernelCap::NoAvx512,
        crate::simd::KernelCap::Scalar,
    ] {
        crate::simd::set_kernel_cap(cap);
        let result = f();
        crate::simd::set_kernel_cap(crate::simd::KernelCap::Native);
        result?;
    }
    Ok(())
}
