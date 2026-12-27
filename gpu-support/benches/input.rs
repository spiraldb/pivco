// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Identical fixed corpus and encoding for the CUDA and Metal decode benchmarks.
use pivco::{ByteOptions, EncodedBytes, PivcoTree};

type Input = (&'static str, Vec<u8>, EncodedBytes);

// Pin both dimensions so platform defaults cannot change the measured stream.
pub fn options() -> ByteOptions {
    ByteOptions::pha()
        .with_block_size(32768)
        .with_segment_blocks(4)
}

pub fn load(input_var: &str) -> Result<Input, Box<dyn std::error::Error>> {
    let opts = options();
    if let Some(path) = std::env::var_os(input_var) {
        if cfg!(codspeed_build) {
            return Err(format!("{input_var} is for local cargo bench runs only").into());
        }
        let input = std::fs::read(path)?;
        if input.is_empty() {
            return Err("empty benchmark input".into());
        }
        let encoded = EncodedBytes::encode(&input, opts)?;
        return Ok(("column", input, encoded));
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
    Ok(("skew-5", input, encoded))
}
