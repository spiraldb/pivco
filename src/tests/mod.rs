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
    clippy::too_many_lines,
    clippy::unwrap_used,
    clippy::use_debug
)]

mod format;
mod simd;
mod tree;

use crate::Result;

/// Runs `f` once for each SIMD kernel level this machine has. Only the scalar kernels exist so
/// far, so it runs `f` once; the SIMD backends add a pass per level.
fn with_each_simd_level(f: impl Fn() -> Result<()>) -> Result<()> {
    f()
}
