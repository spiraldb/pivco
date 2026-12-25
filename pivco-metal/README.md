# Metal for Pivco

The standalone crate has no default features. Enable `metal` on macOS to
compile the Apple bindings and link Metal and CoreGraphics. Core Pivco and
the Rust backend library use `no_std` with `alloc`. The Apple runtime and
an application allocator remain required.

Create a `MetalDevice` once and reuse it across columns. Device discovery
returns `None` if the host exposes no GPU. Shader compilation failures are
errors. Run the device and descriptor ABI probe on a Mac with Metal support.

```sh
cargo run --locked --manifest-path pivco-metal/Cargo.toml --features metal --example probe
```

CI checks Linux feature isolation and macOS compilation. The probe exits 77
when the runner has no device. This is recorded as an execution skip.
Use the workflow's `require_device` input on a GPU runner to reject skips.
