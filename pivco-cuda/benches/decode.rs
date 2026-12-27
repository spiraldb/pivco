// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use pivco::EncodedBytes;
use pivco_cuda::{CudaDecoder, Kernel};

#[path = "support/input.rs"]
mod input;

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
    let (name, input, encoded) = input::load("PIVCO_CUDA_INPUT")?;
    Ok(measure(name, &input, &encoded)?)
}
