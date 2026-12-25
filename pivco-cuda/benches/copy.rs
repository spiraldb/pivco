// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

#[path = "../tests/support/copy.rs"]
mod copy;

fn main() {
    // Keep the working set larger than L2 on A10G and GH200.
    const BYTES: u32 = 256 * 1024 * 1024;
    const REPEATS: u32 = 32;
    let ms = copy::time_copy(BYTES / 16, REPEATS);
    assert!(ms.is_finite() && ms > 0.);
    let gb_s = f64::from(BYTES) * f64::from(REPEATS) / (f64::from(ms) * 1e6);
    println!(
        "CUDA copy graph: {gb_s:.1} GB/s output, {:.1} GB/s read + write",
        gb_s * 2.
    );
}
