// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Prints the compression ratio of `pivco` and, when it is built, the C `pivco-huffman` for every
//! byte input, as a Markdown table. The benchmarks measure speed only.
//!
//! ```bash
//! cargo run --release -p pivco-bench --example ratios
//! ```

use pivco::ByteOptions;
use pivco_bench::byte_inputs;

fn ratio(input: usize, encoded: usize) -> String {
    format!("{:.3}", input as f64 / encoded as f64)
}

fn main() {
    if cfg!(pivco_c) {
        println!("| input | bytes | pivco ph | pivco pha | C ph | C pha |");
        println!("|---|---:|---:|---:|---:|---:|");
    } else {
        println!("| input | bytes | pivco ph | pivco pha |");
        println!("|---|---:|---:|---:|");
    }
    for input in byte_inputs() {
        let n = input.data.len();
        let ours_ph = pivco::compress_bytes(&input.data, ByteOptions::ph())
            .unwrap()
            .len();
        let ours_pha = pivco::compress_bytes(&input.data, ByteOptions::pha())
            .unwrap()
            .len();
        let row = format!(
            "| {} | {n} | {} | {} ",
            input.name,
            ratio(n, ours_ph),
            ratio(n, ours_pha)
        );
        #[cfg(pivco_c)]
        let row = {
            use pivco_bench::c;
            let mut row = row;
            let mut out = vec![0u8; c::compress_bound(n)];
            for pha in [false, true] {
                row += &format!("| {} ", ratio(n, c::compress(&input.data, pha, &mut out)));
            }
            row
        };
        println!("{row}|");
    }
}
