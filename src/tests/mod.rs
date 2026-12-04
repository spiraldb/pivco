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
mod simd;
mod tree;

use crate::Result;

fn with_each_simd_level(f: impl Fn() -> Result<()>) -> Result<()> {
    f()
}
