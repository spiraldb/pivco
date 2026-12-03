// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Prints the compression ratio of `pivco` and, when it is built, the C `pivco-huffman` for every
//! byte input, as a Markdown table. The benchmarks measure speed only.
//!
//! ```bash
//! cargo run --release -p pivco-real-bench --example ratios
//! ```

#![allow(clippy::cast_precision_loss, clippy::unwrap_used)]

use pivco::ByteOptions;
use pivco_real_bench::byte_inputs;

fn ratio(input: usize, encoded: usize) -> String {
    format!("{:.3}", input as f64 / encoded as f64)
}

fn main() {
    let c = cfg!(pivco_c);
    if c {
        println!("| input | bytes | pivco ph | C ph | pivco pha | C pha |");
        println!("|---|---:|---:|---:|---:|---:|");
    } else {
        println!("| input | bytes | pivco ph | pivco pha |");
        println!("|---|---:|---:|---:|");
    }
    for input in byte_inputs() {
        let n = input.data.len();
        let mut row = format!("| {} | {n} ", input.name);
        for (opts, pha) in [(ByteOptions::ph(), false), (ByteOptions::pha(), true)] {
            let ours = pivco::compress_bytes(&input.data, opts).unwrap().len();
            row += &format!("| {} ", ratio(n, ours));
            #[cfg(pivco_c)]
            {
                use pivco_real_bench::c;
                let mut out = vec![0u8; c::compress_bound(n)];
                row += &format!("| {} ", ratio(n, c::compress(&input.data, pha, &mut out)));
            }
            let _ = pha;
        }
        println!("{row}|");
    }
}
