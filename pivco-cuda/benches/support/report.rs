// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use codspeed::utils::{build_uri, caller_file_path, get_git_relative_path};
use codspeed::walltime_results::WalltimeBenchmark;

/// The device timers return milliseconds per operation. CodSpeed takes the
/// total nanoseconds and iteration count of each round, including graph replays.
#[track_caller]
pub fn report_ms(name: &str, samples: &[f64], repeats: u32) {
    let path = get_git_relative_path(caller_file_path());
    let ns = samples
        .iter()
        .map(|ms| (ms * f64::from(repeats) * 1e6).round() as u128)
        .collect();
    WalltimeBenchmark::collect_raw_walltime_results(
        "gpu",
        name.into(),
        build_uri(&[&path.to_string_lossy(), name]),
        vec![u128::from(repeats); samples.len()],
        ns,
        None,
    );
}
