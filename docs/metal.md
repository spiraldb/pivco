<!-- SPDX-License-Identifier: Apache-2.0 -->
# Metal byte decode on Apple silicon

Decode the same serialized columns as the CPU and CUDA readers. Start with a
correct resident decoder on macOS. Keep the wire format and CPU defaults intact.

## 1. Share planning and isolate Metal

- Add a standalone `pivco-metal` crate with an opt-in `metal` feature. Gate
  Apple bindings, framework linkage and shader builds on the feature and target.
  Keep `pivco` and its host planner usable with `no_std` and `alloc`.
- Use [`DecodePlan::new`](../src/gpu/mod.rs) and the existing recursive fold.
  Upload the original bodies, symbols, bitmap jobs, nodes, both tile lists
  and `rans_tables()`. Check Rust and Metal field offsets and strides for
  `Node` (32 bytes) and `Tile` (16 bytes) with a device round trip.
- Cache pipelines and tables per device. Let a prepared decoder own its buffers
  through completion. Expose a synchronous decode first, then allow a caller to
  encode work into a command buffer and consume the output on the GPU.

## 2. Establish a checked reference

Prepare bitmaps and exclusive ranks, then traverse the tiles in a second
dispatch. Cover fill, copy, horizontal and vertical codes, bypasses and deep
splits. Validate sparse indices, rANS state and word consumption, and expected
populations. Bound every load and store even on corrupt input. Reset the
device error flag for every decode and report failures before returning output.

Compare every byte with the CPU using golden streams, partial tiles, empty
columns, unaligned slices, every entropy table and both polarities. Check
guard bytes and malformed streams. Run shader validation on an actual Apple
GPU. Linux CI can check feature isolation and host tests.

## 3. Optimize the paths that real columns use

Start with direct fills, copies and packed roots. Then fuse binary expansion
with bitmap decode. Try register gathers for shallow trees and tiled merges
for deeper ones. Keep the reference path for unsupported shapes and tails.

- Choose [threadgroup sizes](https://developer.apple.com/documentation/metal/calculating-threadgroup-and-grid-sizes)
  from each pipeline's execution width and thread limit. The 32 rANS states
  belong to the format. Map them explicitly to SIMD lanes.
- Budget static and dynamic scratch against the [device limit](https://developer.apple.com/documentation/metal/mtldevice/maxthreadgroupmemorylength).
  Split oversized merges. Ensure all lanes reach each threadgroup barrier.
- Compare [shared and private buffers](https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus).
  Batch independent columns and measure submission overhead before adding
  concurrent queues. Avoid a CPU wait between preparation and traversal.

## 4. Measure speed at a fixed size

Use identical files for kernel comparisons. Include ClickBench flags and
enums, DNA, prose and synthetic deep or skewed trees. Use columns larger than
cache. Report warmed decoded GB/s from completed command buffers separately
from wall time including planning, staging, synchronization and readback.
Record chip, OS, compiler, block size, compressed bytes and peak scratch.

Reuse the [oracle protocol](../tools/oracle/GPU.md) and candidate encoder.
Fit Metal weights on separate training inputs. On held-out columns report
the smallest complete file found, then the fastest picks within 5% and 10%
of it. Freeze choices before replay. Keep a specialization only when real
columns exercise it and repeated comparisons show a gain at unchanged size.
