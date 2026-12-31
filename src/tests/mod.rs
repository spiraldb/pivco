// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

mod budget;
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
use alloc::vec::Vec;

/// Test sizes: `full` natively, or the few in `miri` under Miri, which is thousands of times slower.
/// Pick `miri` to enter each loop and tail and to land on its bounds checks.
pub(crate) fn sizes<T: Copy>(full: impl IntoIterator<Item = T>, miri: &[T]) -> Vec<T> {
    if cfg!(miri) {
        miri.to_vec()
    } else {
        full.into_iter().collect()
    }
}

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
