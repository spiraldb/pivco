// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use std::{env, path::PathBuf, process::Command};

// Compiles the device code with `nvcc` into a static library and links it with the CUDA
// runtime. Cargo features reach the C++ as preprocessor defines, so a Rust `#[cfg(feature)]`
// on an `extern "C"` declaration and the `#ifdef` around its definition stay in step:
//
//   feature `cost`   -> -DPIVCO_COST    (`pivco_cuda_work` and its counters)
//   feature `oracle` -> -DPIVCO_ORACLE  (`pivco_cuda_uuid`)
fn main() {
    // Without `cuda` there is nothing to compile or link. The portable features must build on
    // machines with no toolkit, which CI checks with `CUDA_HOME=/no-cuda`.
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=PIVCO_CUDA_ARCH");
    println!("cargo:rerun-if-changed=src");
    let cuda = PathBuf::from(env::var_os("CUDA_HOME").unwrap_or_else(|| "/usr/local/cuda".into()));
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let arch = env::var("PIVCO_CUDA_ARCH").unwrap_or_else(|_| "native".into());
    let mut nvcc = Command::new(cuda.join("bin/nvcc"));
    if env::var_os("CARGO_FEATURE_COST").is_some() {
        nvcc.arg("-DPIVCO_COST");
    }
    if env::var_os("CARGO_FEATURE_ORACLE").is_some() {
        nvcc.arg("-DPIVCO_ORACLE");
    }
    // The two translation units. `device.cu` includes the `.cuh` kernel headers; `src` as a
    // whole is watched above, so editing a header rebuilds.
    let status = nvcc
        .args([
            "-O3",
            "-std=c++17",
            "-lineinfo",
            "-Xcompiler=-fPIC",
            "-arch",
        ])
        .arg(arch)
        .args(["--lib", "src/copy.cu", "src/device.cu", "-o"])
        .arg(out.join("libpivco_cuda.a"))
        .status()
        .expect("the cuda feature requires nvcc in CUDA_HOME/bin");
    assert!(status.success(), "CUDA compilation failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!(
        "cargo:rustc-link-search=native={}",
        cuda.join("lib64").display()
    );
    println!("cargo:rustc-link-lib=static=pivco_cuda");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
