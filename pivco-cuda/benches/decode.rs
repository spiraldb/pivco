// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

#[path = "../../gpu-support/benches/mod.rs"]
mod bench;

use bench::{Path, REPEATS};
use pivco_cuda::{CudaDecoder, Kernel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (name, input, encoded) = bench::load("PIVCO_CUDA_INPUT")?;
    let mut decoder = CudaDecoder::new(encoded.as_view())?;
    let mut output = vec![0; input.len()];
    let mut paths = [
        Path::new("CUDA, general", "decode_cuda_general", REPEATS),
        Path::new("CUDA, specialized", "decode_cuda_specialized", REPEATS),
    ];
    for (round, i) in bench::rounds(paths.len()) {
        let kernel = [Kernel::General, Kernel::Specialized][i];
        let ms = decoder.time_device_graph(kernel, paths[i].repeats, &mut output)?;
        assert!(output == input, "incorrect {kernel:?} output for {name}");
        paths[i].record_ms(round, ms);
    }

    println!("### CUDA decode\n");
    print!(
        "{name}, {} bytes decoded, {} stored, {REPEATS} decodes per graph. ",
        input.len(),
        encoded.serialized_len(),
    );
    bench::summarize(paths, input.len());
    Ok(())
}
