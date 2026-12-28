// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Matched decode measurements for GPU backends.
pub mod input;
#[cfg(codspeed_build)]
mod report;

pub use input::load;

pub const REPEATS: u32 = 8;
const WARMUP: usize = 3;
const SAMPLES: usize = 21;

pub struct Path {
    label: &'static str,
    #[cfg(codspeed_build)]
    series: &'static str,
    pub repeats: u32,
    ms: [f64; SAMPLES],
}

impl Path {
    pub fn new(label: &'static str, _series: &'static str, repeats: u32) -> Self {
        Self {
            label,
            #[cfg(codspeed_build)]
            series: _series,
            repeats,
            ms: [0.; SAMPLES],
        }
    }

    pub fn record_ms(&mut self, round: usize, ms: f64) {
        assert!(ms.is_finite() && ms > 0.);
        if round >= WARMUP {
            self.ms[round - WARMUP] = ms;
        }
    }
}

/// Rotate the first path each round to spread clock and temperature changes.
pub fn rounds(paths: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..WARMUP + SAMPLES)
        .flat_map(move |round| (0..paths).map(move |offset| (round, (round + offset) % paths)))
}

#[track_caller]
pub fn summarize<const N: usize>(paths: [Path; N], decoded: usize) {
    println!("{SAMPLES} samples after {WARMUP} warmups.\n");
    println!("| Path | Median GB/s | Median ms | p10–p90 ms | Relative MAD |");
    println!("|---|---:|---:|---:|---:|");
    for path in paths {
        let mut ms = path.ms;
        #[cfg(codspeed_build)]
        report::report_ms(path.series, &ms, path.repeats);
        ms.sort_by(f64::total_cmp);
        // With 21 observations p10, p50 and p90 land on exact indices.
        const { assert!(SAMPLES == 21) };
        let (lo, median, hi) = (ms[2], ms[10], ms[18]);
        let mut deviations = ms.map(|x| (x - median).abs());
        deviations.sort_by(f64::total_cmp);
        let noise = 100. * deviations[SAMPLES / 2] / median;
        let gbps = decoded as f64 / (median * 1e6);
        let label = path.label;
        println!("| {label} | {gbps:.2} | {median:.3} | {lo:.3}–{hi:.3} | {noise:.1}% |");
    }
}
