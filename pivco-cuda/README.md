# CUDA for Pivco

This standalone crate has no default features. Use `candidates` to build
tree candidates or `selector` to rank them with a [calibration](../tools/oracle/GPU.md).
Both run without the CUDA toolkit.

The `cuda` feature enables CUDA compilation and links the runtime. Set
`CUDA_HOME` to the toolkit directory (default `/usr/local/cuda`). Builds
target the installed device by default. For cross-compilation set
`PIVCO_CUDA_ARCH` to the target, for example `sm_90`.

From the repository root, run the portable check or the GPU tests and copy
benchmark. The GPU workflow uses a G5 runner for same-repository changes.
Forks run the portable job only.

```sh
CUDA_HOME=/no-cuda cargo test --locked --manifest-path pivco-cuda/Cargo.toml --features selector
cargo test --locked --release --manifest-path pivco-cuda/Cargo.toml --features cuda
cargo bench --locked --manifest-path pivco-cuda/Cargo.toml --features cuda --bench copy
```

The copy benchmark checks device bandwidth using a warmed graph with
256 MiB per copy. Output GB/s counts bytes written. Read plus write GB/s
counts both directions. CUDA events exclude setup and host transfers.
The host checks all bytes after timing.
