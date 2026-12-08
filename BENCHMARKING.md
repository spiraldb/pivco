<!--
SPDX-License-Identifier: CC-BY-4.0
SPDX-FileCopyrightText: Copyright the Vortex contributors
-->

# Benchmarking

`pivco` uses Divan microbenchmarks for its encode, decode, point access and predicate entry
points. They live in `benches/` (`bytes.rs` for the byte container) and use seeded synthetic
inputs. The `pivco-bench/` crate measures the same byte entry points on real data, side by side
with the C [`pivco-huffman`](https://github.com/MarcinZukowski/pivco-huffman). CI runs the `pivco`
benchmarks on CodSpeed, and compares with C only on request (see [Comparing with C in a pull
request](#comparing-with-c-in-a-pull-request)).

## Microbenchmarks

Run the benchmarks:

```bash
cargo bench
```

Add `RUSTFLAGS='-C target-cpu=native'` so the build uses the host CPU's instruction set.

Pass a filter after `--` to run only the matching cases, such as `-- decode`.

## Local CodSpeed CLI

Install the CLI version pinned by the `codspeed` package in `Cargo.lock` (currently 6.1.0).
Fetch the inputs once, then build the local walltime suite:

```bash
cargo install cargo-codspeed --version 6.1.0 --locked
scripts/fetch-bench-data.sh
cargo codspeed build --locked -m walltime --profile bench
cargo codspeed run -m walltime -- --list
```

Divan’s `--list` prints benchmark groups. Use `--test` to print every input and mode and run
each once. To select an individual case, including one outside CI, pass a regex against the
benchmark name. For example, this selects the mixed-input Exact decoder:

```bash
cargo codspeed run -m walltime -- --test
cargo codspeed run -m walltime --bench bytes -- --test 'bytes_decode.*pha-exact'
cargo codspeed run -m walltime --bench bytes 'bytes_decode.*pha-exact'
```

Set `PIVCO_BENCH_INPUTS=all` on the **run** command to include all 28 real inputs.
To reproduce the CI selection, set `PIVCO_BENCH_CI=1` on the **build** command and list
again. Rebuild with the variable unset to restore the full local suite.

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
`PIVCO_BENCH_REQUIRE_C=1` to make that an error, as the comparison workflow does.

| Benchmark | What it runs |
|---|---|
| `bytes_encode`, `bytes_decode` | `compress_bytes_into` / `decompress_bytes_into` |
| `c_bytes_encode`, `c_bytes_decode` | `pivcohuf_compress_ex` / `pivcohuf_decompress` on the same input |

Local walltime builds include the C twins when the reference is present. Both CodSpeed CI
builds set `PIVCO_BENCH_CI` to select the Rust cases and skip building the C reference.

Each `pivco` case is named `<input>/<mode>`, across `ph`, `pha`, `op-ph`, `op-pha`, `pha-auto`
(`JointEffort::Auto`), and `pha-exact` (`JointEffort::Exact`); the C twins and `examples/vs_c.rs`
cover every mode the C library supports (`ph`, `pha`, `pha-auto`, `pha-exact`; C has no
order-preserving trees). All inputs are real data:

| Inputs | Source |
|---|---|
| `ref.*` (10) | The C repository's `extras/datasets/`: web HTML, a JPEG, JSON, C source, Apache logs, FASTA, CSV, Chinese text, Calgary `pic`, and gzip output as a near-uniform case |
| `silesia.*` (8) | The [Silesia corpus](https://sun.aei.polsl.pl/~sdeor/index.php?page=silesia): prose, executables, images, a chemical database, a star catalog, source and XML |
| `hits.<column>` (4) | ClickBench `hits_0.parquet` string columns, one value per line |
| `hits.<column>.u8` (6) | ClickBench integer columns whose range after frame-of-reference fits a byte: a skewed flag, a binary column, two skewed enums, a near-constant sorted column and a near-full byte alphabet |

The fetch script also stores integer columns for the integer codec's benchmarks, which land with
it. Each input covers a distribution shape the others do not; `scripts/fetch_bench_data.py` says
why each one is there and which near-duplicates were left out. Add an input only when it brings a
new shape.

Local Divan runs default to the five inputs in `DEFAULT_BYTE_INPUTS`
(`pivco-bench/src/lib.rs`), chosen to span the set's compression ratios from 1.2x to 62x.
Set `PIVCO_BENCH_INPUTS=all` to run every fetched input:

```bash
PIVCO_BENCH_INPUTS=all cargo bench -p pivco-bench
```

Add an input to that list only when a shape it covers regresses without CodSpeed noticing.

Inputs are capped at 512 KiB by default. Set
`PIVCO_BENCH_MAX_BYTES` to change the cut, or to `0` for everything the fetch script stores (8 MiB
per byte input), when you compare locally. Use `PIVCO_BENCH_DATA` to keep the data somewhere else.

The C library is built as it ships, with an SSE4.1 floor and its AVX2, AVX-512 or NEON kernels
chosen at run time, whatever `RUSTFLAGS` says. Force a C tier with `PIVCO_PRIMS`, for example
`PIVCO_PRIMS=x86_avx2_intel`.

## Comparing with C in a pull request

Add the `bench/vs-c` label to a pull request to run `.github/workflows/bench-vs-c.yml`. It times
`pivco` and C on every input, whole, on AVX2, AVX-512 and NEON hosts, and updates the reports on each
later push while the label stays. Each column is `pivco` ÷ C: compression ratio (above 1 is
better), encode time and decode time (below 1 is faster). The comment opens with geometric means
per mode, for integer columns and for text and binary inputs apart, and the cases furthest behind
C. It keeps every case in a collapsed table. The base branch is measured on the same host in the
same job, in its own columns. Remove the label to stop the runs.

The same table locally:

```bash
PIVCO_BENCH_INPUTS=all PIVCO_BENCH_MAX_BYTES=0 \
  cargo run --release -p pivco-bench --example vs_c > vs_c.tsv
python3 scripts/vs_c_report.py vs_c.tsv
```

`examples/vs_c.rs` alternates batches of `pivco` and C calls on the same input and keeps the
median of 21 samples (`PIVCO_VS_C_SAMPLES`), so drift on the host hits both sides alike.
Decode fixtures and output slices use identical page offsets for both libraries, independently
of allocations made during encoding. They default to offset zero; set `PIVCO_VS_C_SRC_OFFSET`
and `PIVCO_VS_C_DST_OFFSET` to values in `0..4096` to test other alignments. The runner reports
the requested offsets on stderr and checks the actual addresses. Allocations, fixture copies
and roundtrip validation happen outside the timed decode calls; encoded bytes are unchanged.
For a focused retest, `PIVCO_VS_C_INPUTS` and `PIVCO_VS_C_MODES` accept comma-separated
existing names (for example `hits.Title` and `pha`). Unknown or empty selections fail.
These filters leave the default sweep and benchmark names unchanged.

For a base/head comparison that uses the same physical input/output buffers, build both
unchanged source trees under private package names and link the paired driver:

```bash
python3 tools/build_paired_versions.py --base-source /path/to/develop --head-source . \
  --out target/paired
PIVCO_PAIRED_RAW=1 target/paired/paired_versions .bench-data/bytes \
  > paired.tsv 2> paired-samples.tsv
python3 tools/report_paired_versions.py paired.tsv --out paired-summary.json
```

For longer confirmation, retest every flagged input plus the nine historical outlier inputs
kept in `tools/confirm_paired_versions.py`:

```bash
python3 tools/confirm_paired_versions.py --binary target/paired/paired_versions \
  --table paired.tsv --data .bench-data/bytes --out paired-confirmation
```

This keeps all ten policies for those inputs, uses 15 alternating samples targeting
50ms per batch, and retains every raw observation.

The driver compares actual encoded bytes and checks both roundtrips before timing. Each
encoder reuses one output `Vec`; both decoders share one encoded slice and output slice.
It alternates batches and retains all per-case flags. Build metadata records source hashes,
compiler versions, flags and the linked binary hash. CPU flags control code generation;
runtime dispatch still follows the host. Local v3 evidence uses capped source snapshots;
Milan CI uses the actual AVX2 CPU. No CodSpeed workload or name changes.

The paired driver keeps its default ten policies. For a local ordered-policy sweep,
set `PIVCO_VS_C_MODES=op-ph,op-pha`; those policies have no C counterpart. The driver
still checks actual stream equality and both roundtrips for each selected case.

## Writing benchmarks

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
several benchmarks share them. The byte-container benchmarks take a `Mode` argument (`ph`, `pha`) so
new modes can join the list without renaming existing series.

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

Draft pull requests require the explicit `bench/codspeed` label. This runs the normal
PR comparison against develop; a manual branch run can instead compare with the previous
run on that branch.

### Give short benchmarks enough measured work

Simulation has a fixed harness cost, so most of a very short benchmark's reported time can come from
that cost. Aim for at least a few microseconds of useful work per iteration, for example by probing
many positions per iteration, as `bytes_get` does.

### Keep incompatible benchmarks out of automatic runs

Simulation excludes system-call time and measures one cold iteration. CI measures the 22 Rust
workloads listed in [AGENTS.md](AGENTS.md). Use the same cases in simulation and on each metal host so architecture-specific regressions remain visible.
Keep additional mode/input combinations available for local diagnosis. Use `bench/vs-c` for
paired reference measurements.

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
