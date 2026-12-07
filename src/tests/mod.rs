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
#[cfg(feature = "std")]
mod bytes_parallel;
mod bytes_view;
mod format;
mod int;
mod rans;
mod simd;
mod tree;

use crate::Result;

/// Runs `f` with every SIMD kernel level this machine has: on `x86_64`, once with AVX-512 (when
/// present) and once with it disabled, so the AVX2 kernels run too; on `aarch64`, with SVE when
/// available, with SVE disabled to exercise NEON, and with NEON disabled to cross-check scalar.
fn with_each_simd_level(f: impl Fn() -> Result<()>) -> Result<()> {
    f()?;
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    if crate::simd::test_only::has_avx512() {
        crate::simd::test_only::set_avx512_disabled(true);
        let result = f();
        crate::simd::test_only::set_avx512_disabled(false);
        result?;
    }
    #[cfg(all(target_arch = "aarch64", feature = "std"))]
    {
        crate::simd::test_only::set_sve_disabled(true);
        let result = f();
        crate::simd::test_only::set_sve_disabled(false);
        result?;
        crate::simd::test_only::set_neon_disabled(true);
        let result = f();
        crate::simd::test_only::set_neon_disabled(false);
        result?;
    }
    Ok(())
}
