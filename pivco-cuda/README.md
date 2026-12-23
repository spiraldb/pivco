# CUDA for Pivco

This standalone crate has no default features. The root workspace and its
all-features builds do not depend on the NVIDIA toolkit.

Run `cargo test --manifest-path pivco-cuda/Cargo.toml --features cuda --release --locked`
on a CUDA host. Set `CUDA_HOME` to the toolkit directory (default
`/usr/local/cuda`). The build targets the installed GPU by default.
Set `PIVCO_CUDA_ARCH` to an explicit target such as `sm_90` for cross-builds.
The GPU workflow uses a G5 runner for same-repository changes. Forks run the
portable job only.

With the CUDA feature enabled, construct `CudaDecoder::new(encoded.as_view())`
once and call `decode_into(&mut output, Kernel::General)` with a buffer as
large as the original input. The decoder owns the uploaded stream and
workspace. Keep the same CUDA device selected until the decoder is dropped.
`time_device_graph` measures repeated GPU work with setup and readback
outside the CUDA events. Verify the returned bytes against CPU decode.

Enable `cost` to inspect logical GPU work, or `oracle` to compare candidate
streams on replay. See [GPU oracle](../tools/oracle/GPU.md) for usage.
