<!-- SPDX-License-Identifier: Apache-2.0 -->
# GPU byte decode oracle

Use a quiet NVIDIA GPU, a CUDA toolkit, `sha256sum` and `nvidia-smi`. Set the
architecture for your GPU and run from the repository root. Use a new output
directory for each input. The executable keeps a decoder and a compressed file
for each distinct stream, so choose inputs that fit in device memory and on disk.

```sh
PIVCO_CUDA_ARCH=sm_90 cargo build --manifest-path pivco-cuda/Cargo.toml \
    --release --features oracle --bin oracle
bin=pivco-cuda/target/release/oracle
"$bin" column-a /tmp/ph-a ph 32768 8 20 --sweep
"$bin" column-b /tmp/ph-b ph 32768 8 20 --sweep
python3 tools/oracle/gpu.py /tmp/ph-a /tmp/ph-b
```

Arguments after the input and directory are bitmap family (`ph` or `pha`),
block size, even round count and CUDA graph repetitions per timing.
The default seven presets include shallow and joint tree builders.
`--sweep` tries seven efforts at six segment lengths, including one tree for
the entire column. Use separate reports for each family, block size and sweep.

Every preset has two CPU encode timings, including serialization. Identical
containers share one GPU measurement. The executable checks both GPU paths
against the original bytes, verifies the result after each timed graph
and records the time per specialized decode in nanoseconds. It excludes
host planning, transfers, setup, capture and verification from the events.

The first half of the rounds selects the fastest median decode within
0, 1, 5, 20 and 50 percent of the minimum serialized size. The second
half measures these frozen choices. The report also ranks the smallest
1, 5, 10 and 20 distinct streams using screening times for selection.
A missing tier means there were too few distinct streams.

The fit uses nonnegative relative-error least squares on screening times.
The six coefficients are nanoseconds per unit of `pivco::gpu::cost::Work`.
They apply only to this device, executable and execution boundary. With
multiple inputs the report also holds each input out of training in turn.
`model_vs_screen_pick` gives the median paired speed ratio of the model pick
to the screened pick on replay. A value below one means the model was slower.
No calibration is installed automatically.
