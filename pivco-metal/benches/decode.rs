// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

#[cfg(target_os = "macos")]
#[path = "../../gpu-support/benches/mod.rs"]
mod bench;
#[cfg(all(target_os = "macos", not(codspeed_build)))]
#[path = "../../gpu-support/benches/planning.rs"]
mod planning;

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("Metal decoding requires macOS");
}

#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use bench::{Path, REPEATS};
    use pivco::{BytesView, DecodeWorkspace, EncodedBytes, PivcoTree};
    use pivco_metal::MetalDevice;
    use std::time::Instant;

    let device = MetalDevice::system_default()?.ok_or("No Metal device")?;
    let (name, input, encoded) = bench::load("PIVCO_METAL_INPUT")?;
    #[cfg(not(codspeed_build))]
    if std::env::var_os("PIVCO_GPU_PLANNING").is_some() {
        let mut shared = pivco_metal::MetalWorkspace::new(&device);
        let wire = encoded.to_bytes()?;
        shared.input_mut(wire.len())?.copy_from_slice(&wire);
        return planning::run(
            &input,
            &encoded,
            |out| device.prepare(encoded.as_view())?.decode_into(out),
            |refresh| {
                let start = std::time::Instant::now();
                if refresh {
                    shared.prepare_batch(std::slice::from_ref(&(0..wire.len())))?;
                }
                let result = shared.decode_shared()?;
                let elapsed = start.elapsed();
                assert_eq!(result, input);
                Ok(elapsed)
            },
        );
    }
    let wire = encoded.to_bytes()?;
    let mut decoder = device.prepare(encoded.as_view())?;
    let mut output = vec![0; input.len()];
    let mut workspace = DecodeWorkspace::empty();

    enum Case {
        Cpu,
        CpuPrepared,
        Fresh,
        FreshCopy,
        Reuse,
        Resident,
    }
    use Case::*;
    let mut cases = [
        (Cpu, Path::new("CPU, one thread", "decode_cpu_macos", 1)),
        (
            CpuPrepared,
            Path::new("CPU, pre-parsed", "decode_cpu_macos_preparsed", 1),
        ),
        (Fresh, Path::new("Metal, fresh", "decode_metal_fresh", 1)),
        (
            FreshCopy,
            Path::new("Metal, fresh + copy", "decode_metal_fresh_copy", 1),
        ),
        (Reuse, Path::new("Metal, reuse", "decode_metal_reuse", 1)),
        (
            Resident,
            Path::new("Metal, resident GPU", "decode_metal_resident", REPEATS),
        ),
    ];

    for (round, index) in bench::rounds(cases.len()) {
        let (case, path) = &mut cases[index];
        let mut trees = Vec::new();
        // A previous path may have left the entire expected result here.
        if matches!(case, Cpu | CpuPrepared | FreshCopy | Resident) {
            output.fill(0xa5);
        }
        let start = Instant::now();
        let seconds = match case {
            Cpu | CpuPrepared => {
                if matches!(case, CpuPrepared) {
                    encoded
                        .as_view()
                        .decode_into_with_workspace(&mut workspace, &mut output)?;
                } else {
                    BytesView::parse(&wire, &mut trees)?.decode_into(&mut output)?;
                }
                let elapsed = start.elapsed().as_secs_f64();
                assert!(output == input);
                elapsed
            }
            Fresh | FreshCopy => {
                let view = BytesView::parse(&wire, &mut trees)?;
                let mut fresh = device.prepare(view)?;
                let bytes = if matches!(case, FreshCopy) {
                    fresh.decode_into(&mut output)?;
                    &output[..]
                } else {
                    fresh.decode_shared()?
                };
                let elapsed = start.elapsed().as_secs_f64();
                assert!(bytes == input);
                elapsed
            }
            Reuse => {
                let view = BytesView::parse(&wire, &mut trees)?;
                decoder = decoder.restage_batch(&[view])?;
                let bytes = decoder.decode_shared()?;
                let elapsed = start.elapsed().as_secs_f64();
                assert!(bytes == input);
                elapsed
            }
            Resident => {
                let seconds = decoder.time_device(path.repeats, &mut output)?;
                assert!(output == input);
                seconds
            }
        };
        path.record_ms(round, seconds * 1000.);
    }

    println!("### Metal decode on {}\n", device.name());
    print!(
        "{name}, {} bytes decoded, {} stored, SIMD {}, ",
        input.len(),
        wire.len(),
        decoder.uses_simd()
    );
    bench::summarize(cases.map(|(_, path)| path), input.len());
    println!(
        "\nCPU and fresh + copy decode serialized input into a caller buffer. \
         Fresh and reuse stop at shared output. Pre-parsed CPU reuses its workspace. \
         Resident measures GPU time per decode in a command with {REPEATS} repeats."
    );

    if name == "skew-5" {
        // The standard tree is one split over a literal and a flat. Force
        // four splits on the same bytes to exercise a staged child and a
        // window merge over 65,536 root tiles.
        let tree = PivcoTree::from_bytes(&[1, 0, 0, 1, 0, 1, 1, 0, 2, 1, 0, 3, 0, 4])?;
        let staged = EncodedBytes::encode_with_tree(&input, tree, bench::input::options())?;
        let mut decoder = device.prepare(staged.as_view())?;
        let mut path = Path::new("Metal, resident GPU", "decode_metal_staged", REPEATS);
        for (round, _) in bench::rounds(1) {
            let seconds = decoder.time_device(REPEATS, &mut output)?;
            assert!(output == input);
            path.record_ms(round, seconds * 1000.);
        }
        println!("\n### Metal staged merges\n");
        print!(
            "{name}, four splits, {} bytes decoded, {} stored. ",
            input.len(),
            staged.serialized_len()
        );
        bench::summarize([path], input.len());
    }
    Ok(())
}
