// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Builds the C `pivco-huffman` that `scripts/fetch-bench-data.sh` downloads, and sets
//! `cfg(pivco_c)` when it is there. Without it, only the `pivco` benchmarks are built.

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo::rerun-if-env-changed=PIVCO_BENCH_DATA");
    println!("cargo::rerun-if-env-changed=PIVCO_BENCH_REQUIRE_C");

    println!("cargo::rerun-if-env-changed=PIVCO_BENCH_CI");
    if env::var_os("PIVCO_BENCH_CI").is_some() {
        return;
    }

    let data = env::var_os("PIVCO_BENCH_DATA").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.bench-data"),
        PathBuf::from,
    );
    let src = data.join("pivco-huffman");
    let marker = src.join(".fetched");
    println!("cargo::rerun-if-changed={}", marker.display());

    if !marker.exists() {
        assert!(
            env::var_os("PIVCO_BENCH_REQUIRE_C").is_none(),
            "PIVCO_BENCH_REQUIRE_C is set, but {} is missing: run scripts/fetch-bench-data.sh",
            src.display()
        );
        println!(
            "cargo::warning=C pivco-huffman not found at {}; building the pivco benchmarks only. \
             Run scripts/fetch-bench-data.sh to compare against C.",
            src.display()
        );
        return;
    }

    // The library alone: its tests, benchmarks and tools need more than a C toolchain.
    // Setting the flags ourselves keeps the cmake crate from adding the Rust target features
    // (`-mavx2`, `-mavx512f`, ...), so the C side is built as it ships: an SSE4.1 floor with its
    // AVX2, AVX-512 or NEON kernels picked at run time. A global `-mavx2` also breaks its build.
    let dst = cmake::Config::new(&src)
        .define("CMAKE_C_FLAGS", "")
        .define("CMAKE_CXX_FLAGS", "")
        .define("CMAKE_POSITION_INDEPENDENT_CODE", "ON")
        .define("BUILD_TESTS", "OFF")
        .define("BUILD_BENCH", "OFF")
        .profile("Release")
        .build_target("pivco_huffman")
        .build();
    println!(
        "cargo::rustc-link-search=native={}",
        dst.join("build").display()
    );
    println!("cargo::rustc-link-lib=static=pivco_huffman");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo::rustc-link-lib=m");
        println!("cargo::rustc-link-lib=pthread");
    }
    println!("cargo::rustc-cfg=pivco_c");
}
