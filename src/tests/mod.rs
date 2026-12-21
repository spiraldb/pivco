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

/// Runs `f` at every SIMD kernel level this machine has, from the highest down to scalar, so each
/// level's kernels are checked against the others.
fn with_each_simd_level(f: impl Fn() -> Result<()>) -> Result<()> {
    #[cfg(feature = "std")]
    for lvl in crate::simd::test_only::levels() {
        crate::simd::test_only::with_level(lvl, &f)?;
    }
    #[cfg(not(feature = "std"))]
    f()?;
    Ok(())
}
