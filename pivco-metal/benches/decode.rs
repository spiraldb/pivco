// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

#[cfg(target_os = "macos")]
#[path = "../../pivco-cuda/benches/support/input.rs"]
mod input;

#[cfg(all(target_os = "macos", codspeed_build))]
#[path = "../../pivco-cuda/benches/support/report.rs"]
mod report;

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("Metal decoding requires macOS");
}

#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use pivco::BytesView;
    use pivco_metal::MetalDevice;
    use std::time::Instant;

    const REPEATS: u32 = 8;
    const WARMUP: usize = 3;
    const SAMPLES: usize = 21;
    let device = MetalDevice::system_default()?.ok_or("No Metal device")?;
    let (name, input, encoded) = input::load("PIVCO_METAL_INPUT")?;
    let wire = encoded.to_bytes()?;
    let mut decoder = device.prepare(encoded.as_view())?;
    let mut output = vec![0; input.len()];
    let labels = [
        "CPU, one thread",
        "Metal, fresh",
        "Metal, reuse",
        "Metal, resident GPU",
    ];
    let mut times = [[0.; SAMPLES]; 4];

    for round in 0..WARMUP + SAMPLES {
        // Rotate which path goes first. All comparisons are outside the timer.
        for offset in 0..labels.len() {
            let path = (round + offset) % labels.len();
            let mut trees = Vec::new();
            let start = Instant::now();
            let seconds = match path {
                0 => {
                    BytesView::parse(&wire, &mut trees)?.decode_into(&mut output)?;
                    let elapsed = start.elapsed().as_secs_f64();
                    assert!(output == input);
                    elapsed
                }
                1 => {
                    let view = BytesView::parse(&wire, &mut trees)?;
                    let mut fresh = device.prepare(view)?;
                    let bytes = fresh.decode_shared()?;
                    let elapsed = start.elapsed().as_secs_f64();
                    assert!(bytes == input);
                    elapsed
                }
                2 => {
                    let view = BytesView::parse(&wire, &mut trees)?;
                    decoder = decoder.restage_batch(&[view])?;
                    let bytes = decoder.decode_shared()?;
                    let elapsed = start.elapsed().as_secs_f64();
                    assert!(bytes == input);
                    elapsed
                }
                _ => {
                    let seconds = decoder.time_device(REPEATS, &mut output)?;
                    assert!(output == input);
                    seconds
                }
            };
            assert!(seconds.is_finite() && seconds > 0.);
            if round >= WARMUP {
                times[path][round - WARMUP] = seconds * 1000.;
            }
        }
    }

    #[cfg(codspeed_build)]
    {
        report::report_ms("decode_cpu_macos", &times[0], 1);
        report::report_ms("decode_metal_fresh", &times[1], 1);
        report::report_ms("decode_metal_reuse", &times[2], 1);
        report::report_ms("decode_metal_resident", &times[3], REPEATS);
    }

    println!("### Metal decode on {}\n", device.name());
    println!(
        "{name}, {} bytes decoded, {} stored, SIMD {}, {SAMPLES} samples after {WARMUP} warmups.\n",
        input.len(),
        wire.len(),
        decoder.uses_simd()
    );
    println!("| Path | Median GB/s | Median ms | p10–p90 ms | Relative MAD |");
    println!("|---|---:|---:|---:|---:|");
    for (label, mut ms) in labels.into_iter().zip(times) {
        ms.sort_by(f64::total_cmp);
        // With 21 observations p10, p50 and p90 land on exact indices.
        let (lo, median, hi) = (ms[2], ms[10], ms[18]);
        let mut deviations = ms.map(|x| (x - median).abs());
        deviations.sort_by(f64::total_cmp);
        let noise = 100. * deviations[SAMPLES / 2] / median;
        let gbps = input.len() as f64 / (median * 1e6);
        println!("| {label} | {gbps:.2} | {median:.3} | {lo:.3}–{hi:.3} | {noise:.1}% |");
    }
    println!(
        "\nFresh and reuse include parsing, staging and waiting for shared output. Resident measures GPU time per decode in a command with eight repeats."
    );
    Ok(())
}
