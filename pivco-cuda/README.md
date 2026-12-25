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

## Reference decode

Construct `CudaDecoder::new(encoded.as_view())` once, keep its device
current and call `decode_into(&mut output, Kernel::General)` to materialize
the column. The decoder owns the uploaded stream and workspace. The
`cost` feature exposes work counts. Use the `oracle` feature to
[time candidate trees on the device](../tools/oracle/GPU.md).

```sh
cargo bench --locked --manifest-path pivco-cuda/Cargo.toml --features cuda --bench decode
PIVCO_CUDA_INPUT=column.u8 cargo bench --locked --manifest-path pivco-cuda/Cargo.toml --features cuda --bench decode
```

The default benchmark uses 64 MiB of skewed five-symbol data with a
fixed PHA tree. The file option encodes all input bytes with PHA.
Each sample averages eight warmed GPU decodes and checks the final
output. The median of five samples excludes setup, upload and readback.
