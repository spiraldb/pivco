// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Runs a target over corpus files without libFuzzer or sanitizers, and reports where the time
//! goes: total and mean time per input, and the slowest inputs.
//!
//! ```sh
//! cargo run --release --no-default-features --example replay -- valid_bytes corpus/valid_bytes
//! ```

use std::time::Duration;
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let target = args
        .next()
        .expect("usage: replay <target> <dir or file>...");
    let run: fn(&[u8]) -> bool = match target.as_str() {
        "valid_bytes" => pivco_fuzz::bytes::valid_bytes,
        "bytes_roundtrip" => pivco_fuzz::bytes::bytes_roundtrip,
        "valid_int" => pivco_fuzz::int::valid_int,
        "int_roundtrip" => pivco_fuzz::int::int_roundtrip,
        "corrupt_bytes" => pivco_fuzz::parse::corrupt_bytes,
        "parse" => |d| {
            pivco_fuzz::parse::parse(d);
            true
        },
        t => panic!("unknown target {t}"),
    };
    let mut files = Vec::new();
    for path in args {
        let path = std::path::PathBuf::from(path);
        if path.is_dir() {
            for e in std::fs::read_dir(&path).expect("read dir") {
                files.push(e.expect("entry").path());
            }
        } else {
            files.push(path);
        }
    }
    let mut times: Vec<(Duration, std::path::PathBuf, bool)> = Vec::new();
    for f in files {
        let data = std::fs::read(&f).expect("read");
        let t = Instant::now();
        let kept = run(&data);
        times.push((t.elapsed(), f, kept));
    }
    times.sort_by_key(|t| std::cmp::Reverse(t.0));
    let total: Duration = times.iter().map(|t| t.0).sum();
    let n = times.len().max(1) as u32;
    println!(
        "{target}: {} inputs, {} kept, total {total:?}, mean {:?}, median {:?}",
        times.len(),
        times.iter().filter(|t| t.2).count(),
        total / n,
        times.get(times.len() / 2).map(|t| t.0).unwrap_or_default()
    );
    let top: Duration = times.iter().take(times.len() / 20 + 1).map(|t| t.0).sum();
    println!(
        "slowest 5% of inputs take {:.0}% of the time",
        100.0 * top.as_secs_f64() / total.as_secs_f64().max(1e-9)
    );
    for (d, f, _) in times.iter().take(8) {
        println!("  {d:>12?}  {}", f.display());
    }
}
