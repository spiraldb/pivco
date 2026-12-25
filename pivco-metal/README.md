# Metal for Pivco

The standalone crate has no default features. Enable `metal` on macOS to
compile the Apple bindings and link Metal and CoreGraphics. Core Pivco remains `no_std` with `alloc`. The backend source also uses
`core` and `alloc`, but the current `objc2` framework bindings enable Rust
`std` transitively. Device execution requires those bindings and the Apple
runtime. The disabled feature has no Apple dependencies.

Create a `MetalDevice` once and reuse it across columns. Device discovery
returns `None` if the host exposes no GPU. Shader compilation failures are
errors. Run the device and descriptor ABI probe on a Mac with Metal support.

```sh
cargo run --locked --manifest-path pivco-metal/Cargo.toml --features metal --example probe
```

CI checks Linux feature isolation and macOS compilation. The probe exits 77
when the runner has no device. This is recorded as an execution skip.
Use the workflow's `require_device` input on a GPU runner to reject skips.

`MetalDecoder::new(&device, encoded.as_view())` uploads a view and keeps its
buffers alive. `decode_into(&mut output)` prepares bitmaps and traverses the
tiles, then waits and checks errors before copying output. Errors leave the
caller’s output unchanged. The scalar reference advances all 32 rANS states
in wire order. It establishes parity for later parallel kernels.

`time_device(repeats, &mut output)` reports GPU seconds per decode in one
command buffer. Reset and output poisoning finish before that command.
Submission, staging and readback are excluded. Device tests also exercise
the timed path and verify output and sentinel bytes after completion.

```sh
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 cargo test --locked --release \
    --manifest-path pivco-metal/Cargo.toml --features metal -- --ignored --nocapture
```
