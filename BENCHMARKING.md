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

## Limited tree oracle

The oracle answers one question: with today's wire format and decode kernels,
which tree decodes a column fastest within a byte limit? Both stay fixed, so any
faster tree it finds is speed the encoder could reach by choosing differently.
Its results serve three purposes:

- Measure the encoder. The gap between a preset's tree and the best tree at the
  same size shows how much the preset's choice leaves behind, and why.
- Check the cost model. `pivco::cost` predicts decode time from a tree's shape,
  and the oracle uses it to propose candidates. Measured times show where its
  rankings are wrong and provide the data to refit it.
- Steer kernel work. The operations and shapes that dominate the best trees are
  the ones worth optimizing. A kernel for a shape that no best tree uses cannot
  help real data.

Kernel and CPU changes move the answer, so repeat the search after either.

Use the [Python driver](tools/oracle/README.md) for cached searches, batch
comparisons and immutable targets. Single-column runs need only the binary.

Build the standalone binary and pass a raw byte column. It prints the
smallest projected block and the fastest estimated decode time for each
symbol order. Those two estimates can come from different trees.

```sh
cargo build --release -p pivco-oracle
target/release/pivco-oracle .bench-data/bytes/hits.AdvEngineID.u8
target/release/pivco-oracle .bench-data/bytes/hits.AdvEngineID.u8 --output target/trees.jsonl
```

The defaults are PHA and 16 KiB blocks. Choose the model with `--backend`
(`neon`, `avx2` or `avx512`), bitmap policy with `--mode` (`ph` or `pha`),
and block size in bytes with `--block`. Use `--orders frequency,exact,fast,natural`
to include Fast, or `--variants full,horizontal` to compare both layout policies.
Duplicate orders are skipped.

The optional output is JSON Lines with one object per candidate: `order`, `layout`,
unpadded block `bytes`, estimated `decode_ns`, `model_bytes` and `model_decode_ns`
after rescoring with `Model::estimate`, and the candidate `tree` in hex. Choose a new
output path.

The dynamic program retains the size and decode tradeoffs for each fixed
order under an additive cost model. It projects a histogram onto one block
and excludes cross-node fusion during pruning. Container overhead, actual
bitmap costs and CPU timings can change the winner. A model frontier is
a starting set of candidates, with no guarantee of hardware optimality.

Add `--measure` to compress the column, check round trips and time full
decode. The backend must be available on the host. The first half of the
rounds selects a tree at each size budget and the second half reports
throughput. The speed pick has no size constraint.

```sh
target/release/pivco-oracle .bench-data/bytes/hits.AdvEngineID.u8 --measure
target/release/pivco-oracle .bench-data/bytes/hits.AdvEngineID.u8 --measure \
    --trees target/trees.jsonl --rounds 32 --output target/times.jsonl
```

Automatic search samples up to `--limit 32` new trees alongside Fast and
Exact. Use `--limit 0` for every model candidate. `--trees` replays every
row of a saved search, or JSON Lines objects with a hex `tree` and an optional
`label`. All encoded streams must fit in memory. Each measurement row holds
`labels`, the `tree` in hex, container `bytes`, projected block `model_decode_ns`,
and `times_ns`, one whole-column latency in nanoseconds per round.

Add `--include-default` or `--presets ph,pha,fast,fast-pha,pha-exact` to time
segmented encoder policies in the same schedule. Each keeps its own segmentation
and bitmap mode and gets one row with `tree` `@<name>` and a null
`model_decode_ns`. With `--presets`, a second table reports the fastest stream
within +1%, +5%, +20% and +50% of the smallest timed stream and each policy's
`gap`, the speedup of the fastest stream no larger than the policy. Its speeds
are medians of per-round ratios to `pha`, so drift shared by a round cancels.

Every row also sums the model over the stream's blocks, each with its own tree
and histogram: `model_ns`, decode `ops` in nanoseconds, `steps` with `ns`, `inst`
and `bytes` per operation and node context (such as `TwoVectors@root[twovec]`
or `H4@d1L[flat4]<root[twovec]`), `trees_used`, skipped `raw_blocks`, and the
`root` context of the first coded block. These shares use the unrefit rates,
not a profile.

## Byte cost model

Add the `bench/byte-cost` label to a same-repository PR to run the Intel and
Graviton benchmarks. Pushes and reopens refresh one PR comment while the label
is present. Remove it to stop future automatic runs. The comment links to the
full tables and includes speedups when the base has the benchmark. Manual
workflow runs publish only to Actions.

Run the same 90 synthetic blocks with both horizontal and vertical layouts.
Choose `avx2`, `avx512` or `neon` on a compatible host. The test
checks SIMD dispatch, verifies round trips and compares raw block lengths
with the model. It times checked block calls with reusable buffers.

```bash
mkdir -p target/cost
export PIVCO_COST_TARGET=neon PIVCO_COST_SEED=210 PIVCO_COST_START=0
for i in {1..8}; do
  PIVCO_COST_OUTPUT="target/cost/head-$i.csv" cargo test --locked -p pivco \
    --release --features std --lib tests::cost_runs::sweep -- --ignored --exact
  sleep 2
done
python3 scripts/byte_cost_report.py target/cost
```

Each sweep crosses widths 2–7 and 8, 16 and 32 KiB blocks with five input
patterns. Flat roots and raw splits use PH. Sparse, skewed and clustered
splits use adaptive bitmaps. The CSV records the actual root marker, estimated
and measured bytes, and nanoseconds per block. Keep the seed and add 90 to
the start position for the next batch. A seed and position reproduce the
same input independently of the machine.

The Byte cost model workflow uses one Intel runner for AVX2 and AVX-512
and one Graviton3 runner for NEON with SVE disabled and enabled. Both Arm
builds use the NEON kernels and estimates. The `neon-sve` build also permits
SVE autovectorization. It does not measure a hand-written SVE backend.

All builds finish before timing. Each host pins the sweeps to one logical
CPU and alternates instruction sets, revisions and layout order over eight
rounds with two seconds between processes. Each operation gets a warmup and
at least 1 ms of timed work. The report shows relative median absolute
deviation (MAD) across runs. It pairs base and head by round number and
reports both layouts at each width so kernel changes have a matched control.
Compare speedups with this noise level.
The workflow saves per-run CSVs, CPU identity, cache and build information
for 14 days. The model needs no profiling on the reader.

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
| `fast_root_decode_into` | Fast PHA on fixed 512 KiB prefixes of URL and Dickens at 16 and 32 KiB per block, with automatic layout selection |
| `dickens_flat_decode_into` | Pre-parsed Dickens PHA decode on the same tree with horizontal or vertical flat codes and 32 KiB blocks |
| `ph_d3_decode_into` | `EncodedBytes::decode_into` on a pre-parsed PH Shallow D3 array, one tree with 32 KiB blocks |
| `c_bytes_encode`, `c_bytes_decode` | `pivcohuf_compress_ex` / `pivcohuf_decompress` on the same input |

The `bench/all` report includes the matching `bytes-32k/ph-d3` container size and encode
and decode throughput. To run just that suite locally, use
`PIVCO_BENCH_ALL_SUITES=bytes-32k cargo run --release -p pivco-bench --example bench_all`.
The `view-32k` and `view-256k` rows measure `EncodedBytes::encode` and
`decode_into` on the first 32 KiB and 256 KiB of each input, respectively, with parsing
outside the timed loop. Compare `ph-d3` (fresh workspace per call) with `ph-d3-reuse`
(one warmed workspace per input). Both rows share the same encoded array and encode
measurement. Each decode still processes every block.

The `bench/all` PR comment compares each row with its PR base on the same runner.
CI builds both revisions in parallel with separate target directories. After both
builds finish, six pairs of fresh processes run sequentially on the same CPU. The PR runs first in odd pairs and the base runs first in even pairs.
Each process calibrates and times one batch per input and operation. The 2 ms target
allows many iterations of fast operations and at least one iteration of longer ones.
For a longer local comparison, set `PIVCO_BENCH_ALL_SAMPLES=7` when collecting
each TSV to take the median of seven batches inside each process.

Within a process, throughput is total input bytes divided by total elapsed time.
The report shows median PR throughput and the median of the six paired speedups.
For each pair, +10% means 1.10 times the base throughput. The Actions summary shows
the median and the 25th and 75th percentiles of the paired changes.
Each architecture's report artifact includes the numbered TSVs. To reproduce the
report, run `python3 scripts/bench_all_report.py results/head-*.tsv --base results/base-*.tsv`.
An unpaired run uses one process with 11 samples.

Size compares total encoded bytes, so −10% means
10% fewer bytes. The report uses unrounded measurements and skips the comparison
if any input in the row is missing from the base or has a different byte count.
Green marks faster or smaller results and red marks slower or larger results.
Only color a speed change when at least 75% of pairs (five of six in CI) show
a change of at least 2% in the same direction. This is a repeatability check.
An uncolored median can still be large if the measurements disagree. Size changes
are deterministic and displayed independently of this rule.
Expand the linked Actions summary for payload sizes, geometric means, preset
comparisons and per-input results.

CodSpeed measures pre-parsed D3 decode on `hits.AdvEngineID.u8` separately from container parsing.

Run `PIVCO_BENCH_ALL_SUITES=flat3-32k cargo run --release -p pivco-bench --example bench_all`
to compare both layouts on the left child of the same Fast PHA tree. This uses the first
512 KiB of Dickens and 32 KiB blocks. Encode includes cloning the tree and building
the container. Fitting is outside the timing loop. Each layout must round-trip and
produce a distinct payload of the same size.

The CodSpeed Dickens pair exercises the flat readers even when the automatic writer favors one layout.
Setup encodes both trees, checks equal sizes and different payloads, and verifies each round trip.
Only decode is timed. Compare the two walltime cases on the same runner for layout cost.
The ordinary Dickens workload continues to measure the automatic writer and reader.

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
| `hits.<column>.u8` (6) | ClickBench columns stored as `u8` after subtracting each column’s minimum, including a skewed flag, a binary column, two skewed enums, a near-constant sorted column and a near-full byte alphabet |

Each input covers a distribution shape the others do not; `scripts/fetch_bench_data.py` says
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
`pivco` and C on every input, whole, on AVX-512 and NEON hosts, and updates the reports on each
later push while the label stays. Each column is `pivco` ÷ C: compression ratio (above 1 is
better), encode time and decode time (below 1 is faster). The comment opens with geometric means
per mode and highlights the cases furthest behind C. The breakdown separates byte columns
from text and binary inputs. Expand the table to see every case. The same job measures the
base branch on the same host and reports it in separate columns. Remove the label to stop the runs.

The same table locally:

```bash
PIVCO_BENCH_INPUTS=all PIVCO_BENCH_MAX_BYTES=0 \
  cargo run --release -p pivco-bench --example vs_c > vs_c.tsv
python3 scripts/vs_c_report.py vs_c.tsv
```

`examples/vs_c.rs` alternates batches of `pivco` and C calls on the same input and keeps the
median of 21 samples (`PIVCO_VS_C_SAMPLES`), so drift on the host hits both sides alike.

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

### Give short benchmarks enough measured work

Simulation has a fixed harness cost, so most of a very short benchmark's reported time can come from
that cost. Aim for at least a few microseconds of useful work per iteration, for example by probing
many positions per iteration, as `bytes_get` does.

### Keep incompatible benchmarks out of automatic runs

Simulation excludes system-call time and measures one cold iteration. CI measures the 29 Rust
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
