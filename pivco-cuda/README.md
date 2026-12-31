# CUDA for Pivco

This standalone crate has no default features. Use `candidates` to build
tree candidates or `selector` to rank them with a [calibration](../tools/oracle/GPU.md).
Both run without the CUDA toolkit.

The Rust library uses `no_std` with `alloc`, including the CUDA bindings,
cost counters and selector. The application supplies a global allocator.
Device execution still requires a CUDA host with the driver, CUDA runtime
and C++ runtime. The build script, command-line tools and benches use Rust
`std`. CI checks the portable selector and its Pivco dependencies on
`aarch64-unknown-none` without linking a device runtime.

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
256 MiB per copy. It reports the median of five samples of 32 copies.
Output GB/s counts bytes written. Read plus write GB/s
counts both directions. CUDA events exclude setup and host transfers.
The host checks all bytes after timing.

## Decode a column

Construct `CudaDecoder::new(encoded.as_view())` once, keep its device
current and call `decode_into(&mut output, Kernel::General)` to materialize
the column. The decoder owns the uploaded stream and workspace. The
`cost` feature exposes work counts. Use the `oracle` feature to
[time candidate trees on the device](../tools/oracle/GPU.md).

```sh
cargo bench --locked --manifest-path pivco-cuda/Cargo.toml --features cuda --bench decode
PIVCO_CUDA_INPUT=column.u8 cargo bench --locked --manifest-path pivco-cuda/Cargo.toml --features cuda --bench decode
```

Both kernels decode the same compressed file. The default benchmark uses 64 MiB of skewed five-symbol data with a
fixed PHA tree. The file option encodes all input bytes with PHA.
The benchmark rotates the two kernels over three warmups and 21 measured
rounds. Each sample averages eight GPU decodes and checks the final output.
The median, p10–p90 and relative MAD exclude setup, upload and readback.

Use `Kernel::Specialized` for automatic dispatch. Within one column, direct
binary blocks can run on a second stream while the main stream handles
other blocks. The decoder resets its error flag before the fork and joins
before readback. This also works inside a captured graph. The stream count
in `CudaBatch` controls the number of independent column queues. A single
column queue may still overlap work within each column.

## Decode directly from shared storage

`CudaWorkspace` uses CUDA mapped pinned memory. The GPU reads the input
and writes the output over the host interconnect. Bandwidth depends on
the device and platform. One device arena holds descriptors, ranks and
block runs. The GPU reads block offsets from the serialized directory.
A second mapped allocation holds one 48-byte record per run of blocks
sharing a tree, four bytes per tree node and the flat symbol tables.
Preparation checks a device-local error flag. Only failures write the
mapped report word. Successful submissions need no status transfer.
A blocking event lets the caller sleep until the result is ready.

```rust,no_run
use std::io::Read;
use pivco_cuda::CudaWorkspace;

fn read_batch(workspace: &mut CudaWorkspace, mut source: impl Read, stored: usize)
    -> Result<&[u8], Box<dyn std::error::Error>>
{
    source.read_exact(workspace.input_mut(stored)?)?;
    Ok(workspace.decode_shared()?)
}
```

Initialize with `CudaWorkspace::new()?`. For several serialized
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
PIVCO_GPU_PLANNING=1 cargo bench --locked --manifest-path pivco-cuda/Cargo.toml --features cuda --bench decode
```

## Decode independent columns together

Use `CudaBatch` with the `cuda` feature to overlap specialized decodes on
one GPU. Give it one decoder and one output slice per column, in the same
order. Choose between one stream and the number of columns. Four streams
worked well for large columns on GH200.

```rust
// decoders is a Vec<CudaDecoder> with at least four independent columns.
// outputs is a Vec<&mut [u8]> with room for each complete column.
let mut batch = pivco_cuda::CudaBatch::new(&mut decoders, 4)?;
batch.decode_into(&mut outputs)?;
let ms_per_batch = batch.time_device_graph(8, &mut outputs)?;
```

The batch borrows the decoders and reuses their device buffers. Each
replay joins all streams before validating and copying results back.
Discard the entire batch on any error. For decoded GB/s, divide the total
uncompressed byte count by `ms_per_batch * 1_000_000.0`. The timer includes
the join and excludes setup, warmup, validation and host transfers.

## Choosing a tree for GPU decode

For calibrated GPU selection, start with the default `balanced` policy.
It caps each complete file at 110% of the smallest candidate. Use `compact`
for a 105% cap or `0` to keep only minimum-size candidates. Among files
within 1% of the best predicted GPU time under the cap, the smallest wins.
These policies apply to the offline selector. Ordinary byte encoding and
decoding keep their existing defaults.

For an optional second pass, [tune the layout on the GPU](../tools/oracle/GPU.md#tuning-a-single-gpu-pick).
It can replace the selected file only with an equally small or smaller one.

For large byte columns without a calibration, try `ByteOptions::pha().with_joint_effort(JointEffort::Shallow(ShallowDepth::D2))` alongside
the normal encoder. Compare the serialized sizes and measure both streams.
D1 often favors throughput. D2 can retain more compression.

`Kernel::Specialized` recognizes blocks with one or two routing levels above
packed groups, symbol pairs or literals. It unpacks the groups in shared
memory. On aligned blocks, each thread reuses one rank to merge two
eight-byte windows into one 16-byte store. Deeper or unaligned merges
use eight-byte windows. Both horizontal and vertical Pivco codes work.
Two merge levels use 65,664 bytes of dynamic
shared memory per thread block. One level uses 32,832 bytes and can
reserve another 8 KiB to scan raw root bitmaps during decode. The fused
scan runs when at least half the roots in the group launch are raw.

For a group of full blocks with a literal on the left
and a horizontal group or raw pair on the right, the decoder can fuse
rANS with the merge. One warp expands the bitmap in parallel with three
warps unpacking the right child. The block reuses its lookup table for
prefix counts, validates the total and writes the result directly. These
root ranks stay in shared memory and do not count toward the global rank
traffic reported by `work()`. The whole group must meet the alignment and layout requirements.

For large batches with rANS bitmaps, the decoder groups jobs by length
and table. It aligns each group to four warps so all warps in a block
can share a single lookup table. The padding lives in the GPU job list
and leaves the encoded file unchanged. Binary roots expand directly
using a warp-local table and the same buffered rANS reader.

For throughput, also try the following existing settings. PH stores
raw bitmaps, so a single split over packed codes can run in one kernel.
Measure the size increase before selecting it, especially for skewed data.

```rust
use pivco::{ByteOptions, JointEffort, ShallowDepth};

let opts = ByteOptions::ph()
    .with_segment_blocks(16)
    .with_joint_effort(JointEffort::Shallow(ShallowDepth::D1));
```

For an unordered column with a known histogram, another option is to
build a tree with `PivcoTree::from_bytes` and use
`EncodedBytes::encode_with_tree`. For example, sort the 256 possible
bytes by descending frequency. Put the first eight in a 3-bit group,
the next 16 in a 4-bit group and the next 128 in a 7-bit group. Use a
root split between the first group and a split over the other two.
This covers at most 152 distinct values. Unused slots must contain
distinct unused symbols. Frequency order does not preserve symbol order,
so use ordered trees for ordered range queries.
