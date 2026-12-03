<!--
SPDX-License-Identifier: CC-BY-4.0
SPDX-FileCopyrightText: Copyright the Vortex contributors
-->

# Benchmarking

`pivco` uses Divan microbenchmarks for its encode, decode, point access and predicate entry
points. They live in `benches/` (`bytes.rs` for the byte container) and use seeded synthetic inputs.
The `pivco-bench/` crate measures the same entry points on real data, side by side with the C
[`pivco-huffman`](https://github.com/MarcinZukowski/pivco-huffman). CI runs all of them on CodSpeed.

## Microbenchmarks

Run the benchmarks:

```bash
cargo bench
```

Add `RUSTFLAGS='-C target-cpu=native'` so the build uses the host CPU's instruction set.

Pass a filter after `--` to run only the matching cases, such as `-- decode`.

### Separate setup from measured work

Use `with_inputs` to construct fixtures outside the timed closure:

```rust
bencher
    .with_inputs(|| (encoded.clone(), vec![0u64; LEN]))
    .bench_refs(|(encoded, output)| decode_into(encoded, output));
```

### Exclude destruction when it is not part of the operation

Divan drops the closure's return value after timing stops. Return the result instead of discarding
it inside the closure:

```rust
bencher
    .with_inputs(|| values.clone())
    .bench_values(|values| encode(values));
```

Use `bench_refs` when the operation writes into an input. Divan keeps the input alive until the
sample ends, so its destruction is outside the timed region.

Other values dropped inside the closure contribute to the measurement. Keep those drops only when
they are part of the cost being measured.

### Prevent the compiler from removing work

The compiler can fold or remove work when it knows the inputs. Divan black-boxes inputs from
`with_inputs` and the closure's return value to prevent that optimization. Captured values do not
receive that protection:

```rust
let values = make_values();
bencher.bench(|| encode(&values));
```

Pass the input through `with_inputs`, or black-box it:

```rust
bencher.bench(|| encode(divan::black_box(&values)));
```

Inside a manual loop, such as the scattered point lookups, black-box each result so the compiler
cannot discard earlier iterations.

### Choose reproducible inputs

Use a fixed-seed generator for random data, as the files in `benches/` do with
`StdRng::seed_from_u64`. Unseeded random data can change the tree, and so the measured work,
between runs even when the code stays the same.

Choose inputs whose distribution exercises the path you measure. A uniform input builds a flat tree
and skips the merges; a skewed input builds a deeper tree and exercises the merges and sparse
bitmaps.

Keep each iteration below 1 ms so the suite remains practical to run. This is the cost of one
closure invocation, not the total time of the benchmark binary. Check the per-iteration `HEAD`
value in the CodSpeed report before merging a new benchmark. Reduce the input size, split a larger
workload into parameterized cases, or keep it local if it cannot fit this budget.

For CPU kernels, keep the working set within the runner's L2 cache unless memory bandwidth is the
intended measurement.

### Parameterize workloads

Use Divan's `args` for distinct workloads, and keep shared parameter lists in named constants when
several benchmarks share them. The byte-container benchmarks take a `Mode` argument (`ph`) so new
modes can join the list without renaming existing series.

A benchmark name identifies its history in CodSpeed. Renaming a benchmark starts a new history.

## Real data against C

`pivco-bench/` is a separate, unpublished crate in the workspace, so the C toolchain it needs never
reaches users of `pivco`. Its inputs and the C source are downloaded on demand into `.bench-data/`
(about 140 MB, ignored by Git):

```bash
scripts/fetch-bench-data.sh
cargo bench -p pivco-bench
cargo run --release -p pivco-bench --example ratios   # compression ratios, as a table
```

The fetch script needs Python 3 and Git, and uses `uv` when it is installed. It pins every download
by SHA-256, and builds nothing itself: `pivco-bench/build.rs` builds the C library with CMake when
its source is present. Without it, only the `pivco` benchmarks are built and a warning says so. Set
`PIVCO_BENCH_REQUIRE_C=1` to make that an error, as CI does.

| Benchmark | What it runs |
|---|---|
| `bytes_encode`, `bytes_decode` | `compress_bytes_into` / `decompress_bytes_into` |
| `c_bytes_encode`, `c_bytes_decode` | `pivcohuf_compress_ex` / `pivcohuf_decompress` on the same input |

Each case is named `<input>/<mode>`, with `ph` or `pha`. All inputs are real data:

| Inputs | Source |
|---|---|
| `ref.*` (10) | The C repository's `extras/datasets/`: web HTML, a JPEG, JSON, C source, Apache logs, FASTA, CSV, Chinese text, Calgary `pic`, and gzip output as a near-uniform case |
| `silesia.*` (8) | The [Silesia corpus](https://sun.aei.polsl.pl/~sdeor/index.php?page=silesia): prose, executables, images, a chemical database, a star catalog, source and XML |
| `hits.<column>` (4) | ClickBench `hits_0.parquet` string columns, one value per line |
| `hits.<column>.u8` (6) | ClickBench integer columns whose range after frame-of-reference fits a byte: a skewed flag, a binary column, two skewed enums, a near-constant sorted column and a near-full byte alphabet. They are byte inputs so that C can decode them. |

Each input covers a distribution shape the others do not; `scripts/fetch_bench_data.py` says why
each one is there and which near-duplicates were left out. Add an input only when it brings a
new shape: a byte input adds four benchmarks per mode to every CodSpeed leg.

Inputs are cut to 512 KiB so that one iteration of the
slowest case stays under 1 ms. Set `PIVCO_BENCH_MAX_BYTES` to change the cut, or to `0` for everything the
fetch script stores (8 MiB per byte input), when you compare locally. Use `PIVCO_BENCH_DATA` to keep the data somewhere else.

The C library is built as it ships, with an SSE4.1 floor and its AVX2, AVX-512 or NEON kernels
chosen at run time, whatever `RUSTFLAGS` says. Force a C tier with `PIVCO_PRIMS`, for example
`PIVCO_PRIMS=x86_avx2_intel`.

### Separate setup from measured work

Use `with_inputs` to construct fixtures outside the timed closure:

```rust
bencher
    .with_inputs(|| (encoded.clone(), vec![0u64; LEN]))
    .bench_refs(|(encoded, output)| decode_into(encoded, output));
```

### Exclude destruction when it is not part of the operation

Divan drops the closure's return value after timing stops. Return the result instead of discarding
it inside the closure:

```rust
bencher
    .with_inputs(|| values.clone())
    .bench_values(|values| encode(values));
```

Use `bench_refs` when the operation writes into an input. Divan keeps the input alive until the
sample ends, so its destruction is outside the timed region.

Other values dropped inside the closure contribute to the measurement. Keep those drops only when
they are part of the cost being measured.

### Prevent the compiler from removing work

The compiler can fold or remove work when it knows the inputs. Divan black-boxes inputs from
`with_inputs` and the closure's return value to prevent that optimization. Captured values do not
receive that protection:

```rust
let values = make_values();
bencher.bench(|| encode(&values));
```

Pass the input through `with_inputs`, or black-box it:

```rust
bencher.bench(|| encode(divan::black_box(&values)));
```

Inside a manual loop, such as the scattered point lookups, black-box each result so the compiler
cannot discard earlier iterations.

### Choose reproducible inputs

Use a fixed-seed generator for random data, as the files in `benches/` do with
`StdRng::seed_from_u64`. Unseeded random data can change the tree, and so the measured work,
between runs even when the code stays the same.

Choose inputs whose distribution exercises the path you measure. A uniform input builds a flat tree
and skips the merges; a skewed input exercises the merges and the rANS bitmaps.

Keep each iteration below 1 ms so the suite remains practical to run. This is the cost of one
closure invocation, not the total time of the benchmark binary. Check the per-iteration `HEAD`
value in the CodSpeed report before merging a new benchmark. Reduce the input size, split a larger
workload into parameterized cases, or keep it local if it cannot fit this budget.

For CPU kernels, keep the working set within the runner's L2 cache unless memory bandwidth is the
intended measurement.

### Parameterize workloads

Use Divan's `args` for distinct workloads, and keep shared parameter lists in named constants. The
codec benchmarks take a distribution and a mode (`ph`, `pha`, `op_pha`) as one argument.

A benchmark name identifies its history in CodSpeed. Renaming a benchmark starts a new history.

## CodSpeed

[`.github/workflows/codspeed.yml`](.github/workflows/codspeed.yml) runs two kinds of job:

- **Simulation** builds with `-C target-feature=+avx2,+popcnt` and runs under
  [CPU simulation](https://codspeed.io/docs/instruments/cpu), which estimates cycles from one
  execution's instruction trace, including cache and memory access costs. Valgrind cannot execute
  AVX-512, so simulation builds for AVX2. Divan's sampling settings have no effect.
- **Walltime** runs on metal hosts, one per CPU feature set (AVX-512 on Sapphire Rapids, NEON on
  Graviton3). `PIVCO_BENCH_SUFFIX` appends the feature set to every benchmark name, so each host
  reports into its own series. Pull requests run walltime only when they change the benchmarks or
  carry the `bench/codspeed` label.

### Give short benchmarks enough measured work

Simulation has a fixed harness cost, so most of a very short benchmark's reported time can come from
that cost. Aim for at least a few microseconds of useful work per iteration, for example by probing
many positions per iteration, as `bytes_get` does.

### Keep incompatible benchmarks out of automatic runs

Simulation excludes system-call time and measures one cold iteration. Use automatic reports to track
maintained `pivco` entry points. Keep reference implementations available for local comparisons,
gated with `#[cfg(not(codspeed))]`.

Use `#[cfg(not(codspeed))]` for a benchmark that cannot produce useful CodSpeed measurements. When
only one input case is unreliable, filter the benchmark's argument list instead. Record the reason
beside the exclusion and keep the supporting measurements in the PR. Keep CI commands independent of
individual benchmark names.

### Investigate reports on unchanged code

Check the exact base and head commits before attributing a change. An old comparison base can
include unrelated changes. Inspect the callgraph for changes in measured work or allocation.
Simulation avoids clock noise, but changes in code placement or allocation can still change the
instruction trace on unchanged code.

Record the base and head commits, hardware, commands, and environment with the results. If a case
remains noisy after fixing setup, exclude it from automatic runs with the evidence in the PR. Do not
raise the regression threshold to hide noise.

## Attribution

Adapted from the Vortex
[benchmarking guide](https://github.com/vortex-data/vortex/blob/develop/docs/developer-guide/benchmarking.md),
Copyright the Vortex contributors, licensed under
[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), by way of the
[FastLanes](https://github.com/spiraldb/fastlanes/blob/develop/BENCHMARKING.md) guide. Changes:
kept the microbenchmark and CodSpeed sections, added the walltime jobs, and replaced the examples
with `pivco` ones.
