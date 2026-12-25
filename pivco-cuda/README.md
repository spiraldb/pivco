# CUDA for Pivco

This standalone crate has no default features. The root workspace and its
all-features builds do not depend on the NVIDIA toolkit.

Run `cargo test --manifest-path pivco-cuda/Cargo.toml --features cuda --release --locked`
on a CUDA host. Set `CUDA_HOME` to the toolkit directory (default
`/usr/local/cuda`). The build targets the installed GPU by default.
Set `PIVCO_CUDA_ARCH` to an explicit target such as `sm_90` for cross-builds.
The GPU workflow uses a G5 runner for same-repository changes. Forks run the
portable job only.
