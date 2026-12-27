// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

#[cfg(target_os = "macos")]
#[path = "../../gpu-support/benches/mod.rs"]
mod bench;

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("Metal decoding requires macOS");
}

#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use bench::{Path, REPEATS};
    use pivco::BytesView;
    use pivco_metal::MetalDevice;
    use std::time::Instant;

    let device = MetalDevice::system_default()?.ok_or("No Metal device")?;
    let (name, input, encoded) = bench::load("PIVCO_METAL_INPUT")?;
    let wire = encoded.to_bytes()?;
    let mut decoder = device.prepare(encoded.as_view())?;
    let mut output = vec![0; input.len()];
    let mut paths = [
        Path::new("CPU, one thread", "decode_cpu_macos", 1),
        Path::new("Metal, fresh", "decode_metal_fresh", 1),
        Path::new("Metal, reuse", "decode_metal_reuse", 1),
        Path::new("Metal, resident GPU", "decode_metal_resident", REPEATS),
    ];

    for (round, path) in bench::rounds(paths.len()) {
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
                let seconds = decoder.time_device(paths[path].repeats, &mut output)?;
                assert!(output == input);
                seconds
            }
        };
        paths[path].record_ms(round, seconds * 1000.);
    }

    println!("### Metal decode on {}\n", device.name());
    print!(
        "{name}, {} bytes decoded, {} stored, SIMD {}, ",
        input.len(),
        wire.len(),
        decoder.uses_simd()
    );
    bench::summarize(paths, input.len());
    println!(
        "\nFresh and reuse include parsing, staging and waiting for shared output. Resident measures GPU time per decode in a command with {REPEATS} repeats."
    );
    Ok(())
}
