# Metal byte decoding

`pivco-metal` is a standalone crate for macOS. Enable the `metal` feature in an
application that depends on both local crates. The default build has no Metal
dependencies. The library uses `alloc` and the Apple bindings can pull in `std`.

## Decode a batch

Reuse one `MetalDevice` across calls on the same thread. Creating it compiles
the shader library and builds the pipelines. A machine without an exposed
Metal device returns `Ok(None)`, so the application can choose the CPU decoder.

```rust
use pivco::{EncodedBytes, Result, Strategy};
use pivco_metal::MetalDevice;

fn example() -> Result<()> {
    let Some(device) = MetalDevice::system_default()? else {
        return Ok(());
    };
    let a = EncodedBytes::encode(b"banana", Strategy::Balanced)?;
    let b = EncodedBytes::encode(b"apple", Strategy::Fast)?;
    let mut batch = device.prepare_batch(&[a.as_view(), b.as_view()])?;
    assert_eq!(batch.decode_shared()?, b"bananaapple");

    batch = batch.restage_batch(&[b.as_view()])?;
    let mut out = [0; 5];
    batch.decode_into(&mut out)?;
    assert_eq!(&out, b"apple");
    Ok(())
}
```

`prepare` handles one view. `prepare_batch` accepts slices, empty views and
independent columns. It validates framing and copies the selected bodies.
The decoder owns its buffers and retains no input borrow. Decoded output
and combined payload each need to fit in 32-bit offsets and individual
allocations must fit the device limit.

* `decode_shared` waits for completion and returns a borrowed slice in input
  order. Its lifetime prevents reusing that storage while the slice is live.
* `decode_into` also copies the result into caller storage. It leaves that
  storage unchanged on error. A bad input invalidates the whole batch.
* `restage_batch` consumes a decoder, rebuilds its plan and reuses buffers
  with sufficient capacity. This avoids repeated Metal allocation for a
  stream of batches.
* For a GPU consumer, unsafe `encode` returns a submission bound to the
  supplied command buffer. Follow the method's safety requirements. The
  consumer must tolerate arbitrary bytes until `Submission::validate`
  succeeds. Discard all derived results on error.

## How execution works

The CPU traversal behind `pivco::gpu::DecodePlan` supplies the same node
and tile descriptors used by CUDA. Both backends use `pivco::gpu::rans_tables`.
`DecodePlan::batch` rebases sliced inputs and output offsets as it walks
the blocks. Metal groups contiguous tiles by split depth. The original
descriptors remain available for a scalar Metal reference decode.

On Apple silicon the fast path uses 32-lane SIMD groups. Preparation checks
sparse positions, entropy states, stream consumption and bitmap counts.
Raw bitmaps stay in the compressed input. Sparse and rANS maps expand in
4 KiB of threadgroup memory per group, then pass through a device buffer
to the merge kernels. Large batches store one exclusive rank per 64 bits.
The window kernel shares each even lane's bitmap word with its odd neighbor.
Other merge kernels use SIMD prefix sums for aligned 256-bit stripes.

Deep subtrees can write temporary runs for later merges. The scheduler caps
these runs at one output length, or 1.5 output lengths when staging three
levels. It allocates only the space used, including alignment. Bitmap and
rank arenas are separate. Independent queues can overlap within a pass, with
buffer barriers between dependent passes. The scalar pipelines also handle
devices without suitable SIMD pipelines. Check
`simd_unavailable_reason` to diagnose this fallback.

## Decode directly from shared storage

`MetalWorkspace` uses Metal shared storage. The GPU reads the same
allocation the producer filled and writes the result directly into a
second shared buffer. Temporary descriptors, bitmaps and ranks stay in
private storage. The GPU reads block offsets from the serialized directory.
Shared buffers hold one 48-byte record per run of blocks sharing a tree,
four bytes per tree node and the flat symbol tables.
SIMD stages share one encoder and binding set. The Apple Paravirtual
GPU uses separate scalar GPU passes for planning, preparation and decoding.

The standalone `submit` method creates and commits a command buffer.
To integrate with an existing pipeline, use unsafe `MetalWorkspace::encode`
to append one or more decodes to a caller-owned command buffer. This
returns `None` for an empty batch. Keep each workspace exclusively
reserved through completion, as required by the method's safety contract.
After completion, `Submission::validated_bytes` checks command and
stream status and borrows the exact output range without a wait or copy.

```rust,no_run
use std::io::Read;
use pivco_metal::MetalWorkspace;

fn read_batch(workspace: &mut MetalWorkspace, mut source: impl Read, stored: usize)
    -> Result<&[u8], Box<dyn std::error::Error>>
{
    source.read_exact(workspace.input_mut(stored)?)?;
    Ok(workspace.decode_shared()?)
}
```

Initialize with `MetalWorkspace::new(&device)`. For several serialized
containers in one allocation, call `workspace.prepare_batch(&ranges)?`
after filling it. Ranges select complete containers in output order.
The workspace reuses metadata until the input or selection changes.
The first batch and growth can allocate and block.

For asynchronous decoding, call `submit()?` and continue other work.
Use `try_finish()?` to poll or `finish()?` to wait for validated output.
Use one workspace per in-flight batch. The returned slice borrows the
workspace, so consume it before reusing the buffers.

The CPU reads the directory and trees. The [shared GPU parser](../gpu-support/plan.h)
checks block framing and builds the inputs to the specialized kernels.
For a local benchmark with and without metadata refresh, run

```sh
PIVCO_GPU_PLANNING=1 cargo bench --locked --manifest-path pivco-metal/Cargo.toml --features metal --bench decode
```

## Checks

From this directory, run host tests with `cargo test --locked --features metal`.
On a Mac with a device, run the ABI probe and validation suite.

```sh
cargo run --locked --release --features metal --example probe
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 cargo test --locked --release --features metal -- --include-ignored --test-threads=1
```

The device tests exercise the accelerated and scalar paths against CPU
results, including golden streams, malformed input and partial tiles.
`time_device` reports average GPU seconds for repeated decodes of a prepared
batch. For end-to-end timing include parsing, staging, submission, validation
and any output copy required by the caller.

## Measure throughput and noise

Run `cargo bench --locked --features metal --bench decode` on macOS.
The default input matches the CUDA decode benchmark's fixed 64 MiB
five-symbol column. Both benchmarks share the generator and encoding.
To supply a raw byte column instead, set `PIVCO_METAL_INPUT` to its path.

The benchmark rotates six paths over three warmups and 21 measured rounds.
It checks every output against the input outside the timer.

| Path | Starts with | Ends with |
| --- | --- | --- |
| CPU, one thread | Serialized bytes | Caller buffer |
| CPU, pre-parsed | Parsed view and reusable workspace | Caller buffer |
| Metal, fresh | Serialized bytes, new buffers | Validated shared output |
| Metal, fresh + copy | Serialized bytes, new buffers | Caller buffer |
| Metal, reuse | Serialized bytes, existing buffers | Validated shared output |
| Metal, resident GPU | Prepared data | GPU completion, averaged over eight decodes |

Compare the first and fourth rows for the same input and output contract.
Compare the two fresh rows to see the cost of copying shared output. Reuse
still includes parsing, rebuilding the plan, staging and waiting for completion.

The default run also encodes the same values with four nested splits. This
separate resident measurement exercises staging and the window merge kernel.
Its compressed size differs from the single-split stream used above.

Read the median alongside the 10th to 90th percentile latency range.
Relative MAD is the median absolute deviation from the median latency
divided by that median, expressed as a percentage. It describes variation
within one run. Repeat on the same machine to check variation across runs.
CI records the table in the Metal job summary when a device is available.
Virtual GPU results are informational and have no performance threshold.
