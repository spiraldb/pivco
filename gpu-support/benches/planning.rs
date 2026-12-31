// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use super::bench::{Path, rounds, summarize};

/// Measure through validation. Check every output outside the timer.
pub fn run(
    input: &[u8],
    encoded: &pivco::EncodedBytes,
    host: impl Fn(&mut [u8]) -> pivco::Result<()>,
    mut shared: impl FnMut(bool) -> pivco::Result<std::time::Duration>,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::{hint::black_box, time::Instant};
    let mut output = vec![0; input.len()];
    let mut paths = [
        Path::new("CPU plan only", "", 1),
        Path::new("Host plan + decode + copy", "", 1),
        Path::new("Shared, parse + GPU plan + decode", "", 1),
        Path::new("Shared, GPU plan + decode", "", 1),
    ];
    for (round, i) in rounds(paths.len()) {
        let elapsed = match i {
            0 => {
                let start = Instant::now();
                drop(black_box(pivco::gpu::DecodePlan::new(encoded.as_view())?));
                start.elapsed()
            }
            1 => {
                output.fill(0xa5);
                let start = Instant::now();
                host(&mut output)?;
                let elapsed = start.elapsed();
                assert_eq!(output, input);
                elapsed
            }
            _ => shared(i == 2)?,
        };
        paths[i].record_ms(round, elapsed.as_secs_f64() * 1000.);
    }
    summarize(paths, input.len());
    Ok(())
}
