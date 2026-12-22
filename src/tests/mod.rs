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
mod bytes_view;
mod cost;
#[cfg(feature = "std")]
mod cost_runs;
mod format;
mod golden;
mod guide;
mod rans;
mod simd;
mod tree;

use crate::Result;

/// Runs `f` with every SIMD kernel level this machine has: on `x86_64`, once with AVX-512 (when
/// present), once with it disabled, so the AVX2 kernels run too, and once with AVX2 disabled as
/// well, so the scalar kernels run; on `aarch64`, once with NEON and once with NEON disabled so
/// the scalar kernels are cross-checked too.
fn with_each_simd_level(f: impl Fn() -> Result<()>) -> Result<()> {
    f()?;
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        use crate::simd::test_only::set_avx2_disabled;
        use crate::simd::test_only::set_avx512_disabled;
        if crate::simd::test_only::has_avx512() {
            set_avx512_disabled(true);
            let result = f();
            set_avx512_disabled(false);
            result?;
        }
        if crate::simd::test_only::has_avx2() {
            set_avx512_disabled(true);
            set_avx2_disabled(true);
            let result = f();
            set_avx2_disabled(false);
            set_avx512_disabled(false);
            result?;
        }
    }
    #[cfg(all(target_arch = "aarch64", feature = "std"))]
    {
        crate::simd::test_only::set_neon_disabled(true);
        let result = f();
        crate::simd::test_only::set_neon_disabled(false);
        result?;
    }
    Ok(())
}
