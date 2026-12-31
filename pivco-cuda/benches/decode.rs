// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

#[path = "../../gpu-support/benches/mod.rs"]
mod bench;
#[cfg(not(codspeed_build))]
#[path = "../../gpu-support/benches/planning.rs"]
mod planning;

use bench::{Path, REPEATS};
use pivco_cuda::{CudaDecoder, Kernel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (name, input, encoded) = bench::load("PIVCO_CUDA_INPUT")?;
    #[cfg(not(codspeed_build))]
    if std::env::var_os("PIVCO_GPU_PLANNING").is_some() {
        let mut shared = pivco_cuda::CudaWorkspace::new()?;
        let wire = encoded.to_bytes()?;
        shared.input_mut(wire.len())?.copy_from_slice(&wire);
        return planning::run(
            &input,
            &encoded,
            |out| CudaDecoder::new(encoded.as_view())?.decode_into(out, Kernel::Specialized),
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
