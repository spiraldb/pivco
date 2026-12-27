// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

#[path = "../tests/support/copy.rs"]
mod copy;

#[cfg(codspeed_build)]
#[path = "../../gpu-support/benches/report.rs"]
mod report;

fn main() {
    // Keep the working set larger than L2 on A10G and GH200.
    const BYTES: u32 = 256 * 1024 * 1024;
    const REPEATS: u32 = 32;
    let mut times = [0.; 5];
    for ms in &mut times {
        let total = copy::time_copy(BYTES / 16, REPEATS);
        assert!(total.is_finite() && total > 0.);
        *ms = f64::from(total) / f64::from(REPEATS);
    }
    #[cfg(codspeed_build)]
    report::report_ms("copy_cuda", &times, REPEATS);
    times.sort_by(f64::total_cmp);
    let gb_s = f64::from(BYTES) / (times[2] * 1e6);
    println!(
        "CUDA copy graph: {gb_s:.1} GB/s output, {:.1} GB/s read + write",
        gb_s * 2.
    );
}
