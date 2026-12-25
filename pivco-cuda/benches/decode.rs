// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use pivco::{ByteOptions, EncodedBytes, PivcoTree};
use pivco_cuda::{CudaDecoder, Kernel};
use std::{env, fs};

fn measure(name: &str, input: &[u8], encoded: &EncodedBytes) -> pivco::Result<()> {
    let mut decoder = CudaDecoder::new(encoded.as_view())?;
    let mut output = vec![0; input.len()];
    for kernel in [Kernel::General, Kernel::Specialized] {
        let mut times = [0.; 5];
        for ms in &mut times {
            *ms = decoder.time_device_graph(kernel, 8, &mut output)?;
            assert!(ms.is_finite() && *ms > 0.);
            assert!(output == input, "incorrect {kernel:?} output for {name}");
        }
        times.sort_by(f64::total_cmp);
        let gb_s = input.len() as f64 / (times[2] * 1e6);
        println!(
            "{name} {kernel:?} {} decoded bytes, {} stored bytes, {gb_s:.1} GB/s",
            input.len(),
            encoded.serialized_len(),
        );
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let opts = ByteOptions::pha().with_block_size(32768);
    if let Some(path) = env::var_os("PIVCO_CUDA_INPUT") {
        let input = fs::read(path)?;
        if input.is_empty() {
            return Err("empty benchmark input".into());
        }
        let encoded = EncodedBytes::encode(&input, opts)?;
        return Ok(measure("column", &input, &encoded)?);
    }

    // Keep the output larger than L2. Force the layout so encoder changes
    // cannot silently remove the entropy split from the benchmark.
    let mut state = 73u32;
    let input: Vec<_> = (0..64 * 1024 * 1024)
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
        .collect();
    let tree = PivcoTree::from_bytes(&[1, 0, 0, 2, 1, 2, 3, 4])?;
    let encoded = EncodedBytes::encode_with_tree(&input, tree, opts)?;
    Ok(measure("skew-5", &input, &encoded)?)
}
