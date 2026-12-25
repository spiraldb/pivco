// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

#[cfg(all(feature = "metal", target_os = "macos"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use pivco::{ByteOptions, DecodeWorkspace, EncodedBytes};
    use pivco_metal::{MetalDecoder, MetalDevice};
    use std::{env, fs, hint::black_box, time::Instant};

    let device = MetalDevice::system_default()?.ok_or("no Metal device")?;
    let input = if let Some(path) = env::var_os("PIVCO_METAL_INPUT") {
        fs::read(path)?
    } else {
        let mut state = 73u32;
        (0..64 * 1024 * 1024)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                if state.is_multiple_of(10) {
                    1 + ((state >> 16) & 3) as u8
                } else {
                    0
                }
            })
            .collect()
    };
    if input.is_empty() {
        return Err("empty benchmark input".into());
    }
    let encoded = EncodedBytes::encode(&input, ByteOptions::pha().with_block_size(32768))?;
    let view = encoded.as_view();
    let start = Instant::now();
    let mut decoder = MetalDecoder::new(&device, view)?;
    let prepare_ms = start.elapsed().as_secs_f64() * 1000.;
    let mut output = vec![0xa5; input.len()];
    let mut workspace = DecodeWorkspace::empty();
    view.decode_into_with_workspace(&mut workspace, &mut output)?;
    decoder.decode_into(&mut output)?;
    assert_eq!(output, input);
    let mut cpu = [0.; 5];
    let mut gpu = [0.; 5];
    let mut end_to_end = [0.; 5];
    for i in 0..5 {
        let start = Instant::now();
        view.decode_into_with_workspace(&mut workspace, black_box(&mut output))?;
        cpu[i] = start.elapsed().as_secs_f64();
        assert_eq!(output, input);
        output.fill(0xa5);
        gpu[i] = decoder.time_device(3, &mut output)?;
        assert_eq!(output, input);
        let start = Instant::now();
        let mut fresh = MetalDecoder::new(&device, view)?;
        fresh.decode_into(&mut output)?;
        end_to_end[i] = start.elapsed().as_secs_f64();
        assert_eq!(output, input);
    }
    for row in [&mut cpu, &mut gpu, &mut end_to_end] {
        row.sort_by(f64::total_cmp);
    }
    let gb = input.len() as f64 / 1e9;
    println!(
        "device={:?} decoded_bytes={} stored_bytes={} block_size=32768 prepare_ms={prepare_ms:.3}",
        device.name(),
        input.len(),
        encoded.serialized_len()
    );
    println!(
        "CPU_GBs={:.3} Metal_resident_GBs={:.3} Metal_end_to_end_GBs={:.3}",
        gb / cpu[2],
        gb / gpu[2],
        gb / end_to_end[2]
    );
    Ok(())
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
fn main() {
    eprintln!("The Metal benchmark requires macOS and the metal feature");
    std::process::exit(1);
}
