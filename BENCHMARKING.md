<!--
SPDX-License-Identifier: CC-BY-4.0
SPDX-FileCopyrightText: Copyright the Vortex contributors
-->

# Benchmarking

The retained source is `candidate-kmask-all-v21`. Actual Root validation, final
measurements and pinned PR comparisons are complete. The latest five-PR refresh
includes separate default and sampling settings; see
[Native mask registers and 32-bit modal staging](#native-mask-registers-and-32-bit-modal-staging-integrated-2026-12-07).
The 4x overall and 2x-C-at-the-same-compression goals remain unmet.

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
`pivco` and C on every input, whole, on AVX-512 and NEON hosts, and updates the reports on each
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

## Profiling x86 kernels

For fixed-work profiles, the `profile` example runs one input and mode, checks a round trip,
warms up 32 calls, and times exactly the requested number of encode or decode calls. It prints
the file, mode, operation, input size, compressed size, iteration count, nanoseconds per call,
and an FNV-1a hash of the encoded bytes. The cap is the same `PIVCO_BENCH_MAX_BYTES` used by the
other real-data benchmarks. Its measured loop contains no C calls or benchmark sampling.

```bash
RUSTFLAGS='-C force-frame-pointers=yes' CARGO_PROFILE_RELEASE_DEBUG=1 \
  cargo build --release -p pivco-bench --example profile
taskset -c 4 target/release/examples/profile \
  .bench-data/bytes/silesia.dickens ph encode 20000
perf stat -r 3 -e cycles:u,instructions:u,branches:u,branch-misses:u,cache-misses:u -- \
  taskset -c 4 target/release/examples/profile \
  .bench-data/bytes/silesia.dickens ph encode 20000
perf record -o target/encode.data -e cycles:u -F 1999 --call-graph fp -- \
  taskset -c 4 target/release/examples/profile \
  .bench-data/bytes/silesia.dickens ph encode 20000
perf script -i target/encode.data | stackcollapse-perf.pl | flamegraph.pl > target/encode.svg
objdump -d -C -M intel target/release/examples/profile > target/profile.asm
```

The flamegraph pipeline uses Brendan Gregg's [FlameGraph scripts](https://github.com/brendangregg/FlameGraph).
Run comparisons sequentially on the same core, after compilation and other CPU-heavy work has
finished. Keep the same compiler, build flags, inputs, and iteration counts on both sides.
`perf stat` includes process setup and warm-up, so use enough calls to make those costs negligible.

To compare a scalar reference and the production AVX2 and AVX-512 partitions with a 256-bit VBMI2 experiment,
compile the standalone probe. It checks outputs outside timing and gates SIMD calls on CPUID;
the library's public API and runtime dispatch stay unchanged.

```bash
rustc --edition=2024 -O scripts/bench-x86-kernels.rs -o target/bench-x86-kernels
taskset -c 4 target/bench-x86-kernels .bench-data/bytes/silesia.dickens
```

`PIVCO_KERNEL_ITERS` sets calls per sample (default 1,000); the probe reports the median of
11 samples. Inspect the whole codec as well as the probe: a faster isolated prototype can fail
to improve real encode time. Test `-C target-cpu=native` separately from the portable build,
whose x86 SIMD kernels already dispatch at runtime.

### Xeon 6975P-C measurements, 2026-12-04

Compared against `7589093` (the complete vertical/RawQuad x86 branch, including point-access,
planning, histogram, and register-resident small-DP fixes). The additional alphabetic tree DP
comes from `50c1d81`; the narrower rANS scoring adapts `768cf70` to the current 16-bit fractional
costs. New sampling kernels preserve the original slices, scaling, and run-correlation guard.

On this Intel Xeon, Rust 1.100.0 / LLVM 23.1.5, pinned to CPU 4, the portable build improved
encode throughput **1.193x geometrically** over 28 inputs in all six modes (168 encode cases).
Decode's geometric speedup was **0.999x**. Inputs were capped at 512 KiB. Divan used the bench
profile, frame pointers, debug symbols, and 0.08–0.16 seconds per case; compilation finished
before timing. Both binaries were selected from Cargo's `compiler-artifact.executable` output.

| Encode case | Before | After | Speedup |
|---|---:|---:|---:|
| `hits.IsRefresh.u8/ph` | 28.96 µs | 13.75 µs | 2.11x |
| `hits.CounterID.u8/ph` | 45.47 µs | 23.84 µs | 1.91x |
| `silesia.dickens/ph` | 162.0 µs | 150.6 µs | 1.08x |
| `silesia.dickens/op-ph` | 741.0 µs | 577.3 µs | 1.28x |
| `silesia.mozilla/op-ph` | 3.270 ms | 2.209 ms | 1.48x |
| `ref.gzip_random.gz/op-ph` | 265.9 µs | 23.91 µs | 11.12x |

The fixed-work release-profile comparison independently measured 7.2% fewer cycles and 8.6%
fewer instructions on Dickens PH encode (20,000 calls), and 54.4% fewer cycles and 46.0% fewer
instructions on binary-flag PH encode (100,000 calls), using three `perf stat` repetitions.
The generic `cache-misses` event returned zero on this host, so it supplies no useful cache
evidence. The later cache-tiled investigation validates responsive L1-specific events with
working-set controls; the zero generic event does not establish that all cache events fail.
Flamegraphs identified scalar sample counting as the main target; assembly exposed `memcpy`
calls and register spills in partial bitmap stores, which masked SIMD stores remove.

The partition probe favored 512-bit VBMI2 over AVX2 and 256-bit VBMI2. A two-vector unroll was
rejected after failing to improve whole-codec performance. Five alternating fixed-work samples
also showed that `target-cpu=native` helped PH text and flags but slowed the tested Mozilla OP
case; it is not forced in the crate's build configuration.

All 168 encoded sizes and hashes matched the baseline. Both versions round-tripped every
input/mode. C comparisons covered all 112 PH/PHA/auto/exact cases at the cap and again on whole
files. Validation included workspace tests with `std`, tests without it, both Clippy
configurations, formatting, and the Rust 1.91 library check. The local raw tables, counters,
assembly, source hashes, and before/after flamegraphs are under `target/x86-study/`.

### x86 v3/v4 comparisons, 2026-12-06

The retained implementation (`candidate-avx2-popcount` in the local results) combines AVX2 slot-DP
and byte-rANS encode/decode, audited baseline-v4 dispatch, a 32-byte four-way AVX2 merge with
specializations for common zero-, one- and two-vector shapes, direct packed root predicates, and batched raw-byte
predicate comparisons, with bounded word/SIMD carry appends for non-word-aligned predicate
blocks. Larger bitmap population counts use the measured AVX2 nibble/SAD path when
native VPOPCNT is unavailable. The integer API from develop includes the narrow AVX2 decoder
from #97 and the faster wide scalar loop from `c99e7a1`, retaining SIMD for narrow values.
Integer decode validates ranges and destination lengths before entering the pointer kernels.
The nonbreaking format-audit fixes from #81 are included too. OP planning prices tree metadata
before expensive wide-alphabet solves, caps covered segment costs at raw-block fallback, and
retains the original policy for narrow or majority-symbol layouts. For alphabets above 16
symbols, Garsia-Wachs finds an exact unconstrained alphabetic optimum using stack arrays. If
its depth exceeds the limit, the byte writer tries a bounded-cost interval/depth search before
the exact height-limited fallback. Large, sufficiently dense alphabets now use an exact slot DP
with contiguous AVX2/base-v4 transitions, while narrower cases use the interval solver.
Public histogram constructors remain exact. Smaller
alphabets keep the original DP's tie-breaking. The unconstrained algorithm follows the phases described in
[Filliatre's paper, section 2](https://usr.lmf.cnrs.fr/~jcf/publis/gw-wml08.pdf).

The comparison pins all **19 currently open PR heads**, their merge bases, current `develop`
(`f9ad9011`), older `develop` (`58ce3fd9`), and the working tree at the start of the 4x effort.
It uses Rust 1.100.0, CPU 4 on the same Xeon, 28 byte inputs capped at 512 KiB, six modes,
and both operations. The library builds use their default feature set (`no_std`). Every process verifies its fixture's round trip before timing. Each
result is the median of three fixed-work samples.

The current comparison (`all-final`) contains **116,928 samples across 58 versions**. Its latest
**10,080-sample** paired batch compares the retained candidate, its predecessor, goal-start,
and both develop revisions over all 168 cases, both operations,
both tiers and three samples. Historical PR samples remain unscaled in their recorded batches;
fresh control drift is recorded separately in the phase reports.
Earlier candidates and superseded PR heads remain as phase history.

The preceding refresh found #82, #90, #94, #102 and #106 closed or merged; their
measurements remain available. #73 advanced to `90c997f7`; its changed
`src/joint.rs` blob matches the previously measured #82 at `172d138f`. #1 advanced to
`9b5c85e3` on current develop `f9ad9011`. Its source was reconstructed from the pinned
merge base and the develop/release diffs, with every changed blob checked against its Git
SHA. Both refreshed heads and current develop were built and measured locally. All 19 heads
were rechecked unchanged at 08:49 UTC on December 6. The branch-name refresh observes 102 remote names;
that count does not mean every branch's contents were benchmarked.

The predicate/integer table contains **7,452 samples across 57 versions**, including all
19 current PR heads wherever the APIs exist. The final paired candidate batch contains
**660 samples** across five versions. The pinned inventory, reconstruction provenance, source audits, all raw
samples and complete per-case regressions are under `target/x86-prs/`.

Every process uses the same `argv[0]`, `pivco-x86-bench`. Rust copies the executable name when
collecting arguments, even when the runner then skips it. Different version-name lengths
can therefore perturb allocator size classes and buffer alignment. A controlled same-binary
check found a few-percent effect on an unchanged binary-data case. The new runners pin their
parent to CPU 4 and execute each binary with a common argument zero; result rows record it,
and resuming a file with the old convention is rejected. The current tables use only this
fresh comparison, without drift normalization. Historical phase runs remain in their original
files and `legacy-argv0-all-final.jsonl`. Earlier phase speedups and counters below retain
their original process names, except the explicitly refreshed pipeline, raw-block policy, lazy-tree and exact-DP
comparisons; they are profiling evidence, not additional normalized PR-table measurements.

`x86-64-v3` builds disable runtime AVX-512 dispatch as well as AVX-512 libc selection.
`x86-64-v4` builds retain normal runtime detection, including this host's optional VBMI/VBMI2
extensions. These are local ISA-tier comparisons on one Intel CPU, not measurements on the
Milan and Sapphire Rapids CI runners. The strict v4-minimum experiments in `target/x86-fourx`
are separate and must not be presented as the full-runtime v4 result.

Geometric means across 168 cases per operation:

| Local tier | Baseline | Encode speedup | Decode speedup |
|---|---|---:|---:|
| v3 | start of 4x effort | 1.798x | 1.367x |
| v4 with host extensions | start of 4x effort | 1.728x | 1.132x |
| v3 | develop at `f9ad9011` | 2.008x | 1.524x |
| v4 with host extensions | develop at `f9ad9011` | 2.101x | 1.227x |
| v3 | develop at `58ce3fd9` | 2.048x | 1.532x |
| v4 with host extensions | develop at `58ce3fd9` | 2.103x | 1.227x |

Against each pinned open PR head (a value above 1 favors the retained implementation):

| PR | v3 encode | v3 decode | v4 encode | v4 decode |
|---|---:|---:|---:|---:|
| #109 | 2.049x | 1.499x | 2.100x | 1.191x |
| #108 | 2.045x | 1.532x | 2.099x | 1.229x |
| #107 | 2.037x | 1.533x | 2.083x | 1.226x |
| #105 | 1.936x | 1.535x | 2.093x | 1.228x |
| #104 | 2.042x | 1.492x | 2.103x | 1.233x |
| #101 | 1.833x | 1.366x | 1.974x | 1.118x |
| #100 | 2.059x | 1.539x | 2.102x | 1.232x |
| #99 | 2.041x | 1.534x | 2.099x | 1.233x |
| #97 | 2.045x | 1.532x | 2.101x | 1.227x |
| #95 | 1.917x | 1.530x | 2.098x | 1.231x |
| #92 | 2.047x | 1.528x | 2.098x | 1.229x |
| #91 | 2.041x | 1.448x | 2.104x | 1.232x |
| #89 | 2.050x | 1.527x | 2.093x | 1.228x |
| #85 | 2.056x | 1.505x | 2.101x | 1.190x |
| #84 | 2.047x | 1.506x | 2.093x | 1.206x |
| #80 | 2.374x | 1.685x | 2.137x | 1.287x |
| #77 | 2.058x | 1.541x | 2.064x | 1.236x |
| #73 | 1.778x | 1.366x | 1.935x | 1.113x |
| #1 | 2.008x | 1.525x | 2.103x | 1.229x |

The selected 10-case predicate suite improves **10.23x on v3 / 10.72x on v4** geometrically.
Binary root predicates improve about 20–24x, and the Mozilla mixed raw/wavelet range query improves
9.0x / 12.1x. A raw gzip range-predicate probe drops from about 171 microseconds to 3.06 / 2.51
microseconds (55x / 68x). Three `perf stat` repetitions independently measure 55.9x / 68.5x
fewer cycles per call and 82.6x / 124.6x fewer instructions per call on that probe. Assembly
shows direct 64-byte AVX-512 comparison masks written as packed words, with dispatch outside
the word loop. Deeper predicates retain the spine evaluator and are roughly unchanged.

The 12-case integer decode suite improves **1.51x on v3 / 1.08x on v4** versus develop at `58ce3fd9`. Its
three-buffer size metric shows no growth; that metric excludes the host metadata and serialized
tree. The separate wide-loop experiment was slower on narrow values, so the retained dispatch
uses AVX2 there and the unrolled scalar loop for wider values on non-AVX-512 x86.

Profiles found 94% of the slow v3 DNA decode in the original four-way merge. The wider,
specialized kernel reduces PH decode from about 122 to 63 microseconds (1.94x). OP tree
construction accounted for about 71% of the original profiled Title encode. Metadata pricing
more than halves that encode time. In the separate 56-case OP comparison, replacing the wide
unconstrained DP with Garsia-Wachs further improves encode by 1.13x / 1.19x, including 2.14x /
3.46x on x-ray PH, with essentially unchanged decode and at most 0.006% size growth. Tests
compare weighted costs against a brute-force height-limited DP, including tied and extreme
weights. A further cutoff sweep favors retaining the original DP below 17 symbols.
Three fixed-work `perf stat` repetitions confirm 2.16x / 3.52x fewer cycles and 2.14x / 4.93x
fewer instructions on x-ray OP-PH encode versus the preceding retained version. The new v4
flamegraph shifts the largest share to copying (34%) and partitioning; the tree builder's own
instructions account for 14%.

That profile led to a framing-copy improvement: on this Xeon, libc takes about 4.7 microseconds
to move 18 KiB left by 16 bytes, versus 0.1–0.3 microseconds for the tested SIMD loops. A guarded
AVX2/base-v4 forward copy handles left overlaps shorter than 64 bytes when the body exceeds
16 KiB. Smaller moves and larger distances retain libc. Every one of the 168 encoded streams
is byte-identical to the preceding candidate. The full codec gains another 1.016x / 1.032x
in encode, with selected v4 OP encodes improving by up to 1.51x. Tests cover overlap distances,
unaligned starts and vector tails under all three kernel caps.
Fixed-work x-ray OP-PH counters independently show 1.15x / 1.30x fewer cycles for this copy
change. Instruction counts are essentially unchanged. Its v4 flamegraph reduces libc copying's
share from 34% to 11%, leaving partitioning and tree building as the largest functions.

The bounded OP writer planner reuses optimal unconstrained subtrees wherever their heights
fit. Otherwise it explores the original split and two weighted-median neighbors, memoizing
interval/depth states. It caps expanded states at 4,096 and probe chains at 64; failure falls
back to the exact builder. That phase accepted a tree only when its raw histogram bit cost was at most
1.005 times the unconstrained optimum, also a lower bound on the height-limited optimum.
That is a modeled-bit bound, not a universal bound on the final container size. Independent
exact-DP tests check the accepted candidates and fallback. The 0.2% trial rejected too many
expensive solves; that phase's retained 0.5% trial improves the 56 OP encodes by 1.18x / 1.34x versus the
preceding candidate. Maximum additional size is 0.275% in that comparison. Title OP-PH fixed-
work counters confirm 1.48x / 2.12x fewer cycles and 1.51x / 2.67x fewer instructions.

The AVX-512 two-vector-child merge now loads two 64-byte chunks before either store, retaining
the original bounded tail. It improves the 168 v4 decode cases by 1.035x. The separate
constant-plus-vector unroll regressed small alphabets and is not retained. Chinese OP-PH
counters show 1.08x fewer cycles and 1.12x fewer instructions on v4; v3 is unchanged.

Further encode profiles put 45% of Counter PH on v3 in one-sided partitioning and 20% in
unseen-symbol detection. The AVX2 partition writes each 16-bit bitmap mask with one unaligned
store after an upfront bounds check. For long one-sided partitions, sixteen samples select a
sparse loop only when at least fifteen have an empty emitted side. Mixed inputs reject it
after two misses. The sparse AVX2 loop compares 64 ranks with two 256-bit loads, writes one
bitmap word for an empty chunk, and otherwise delegates to the ordinary exact partition.
The AVX-512 variant skips compression and stores for empty emitted vectors. Sampling selects
the implementation only; all input ranks still receive exact comparisons. Small-alphabet
unseen detection uses comparison masks for one to four initially known symbols, preserving
input-order early stopping and repeated counts of newly seen symbols.

Across all 168 cases, these sparse-loop and unseen-scan changes improve encode by another
1.067x on v3 / 1.008x on v4 versus `candidate-joint-flat8`, with unchanged decode and all streams
byte-identical. Counter PH encode improves 1.93x / 1.12x and IsRefresh PH 1.29x / 1.08x.
Three fixed-work counter repetitions measure 1.83x / 1.10x fewer Counter cycles and
2.55x / 1.22x fewer instructions. Its new v3 flamegraph reduces partitioning's share from 45%
to 14%, leaving rank mapping at 29% and the unseen scan at 22%. The paired counters, assembly
and flamegraphs are in `target/x86-prs/sparse64-*`.

The three-leaf AVX2 merge now deposits child bits into the parent mask with BMI2 PDEP and
expands two masks in parallel for 32 outputs per step. Child reads clamp to available bytes;
missing bits remain zero as in the scalar corrupt-input path. The ordinary shuffle kernel
remains for small outputs and CPUs outside the fast-PDEP policy. Cached detection enables
the new kernel only with AVX2, POPCNT and BMI2 on Intel or AMD family 19h and newer. The
policy follows [Intel's instruction tables](https://cdrdv2-public.intel.com/821614/356477-Software-Optimization-Manual_V2.pdf#page=140)
and LLVM's [Zen 2](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/X86/X86ScheduleZnver2.td)
and [Zen 3](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/X86/X86ScheduleZnver3.td)
scheduling models. AMD throughput is not measured on this host.

The AVX-512 slot-DP sweep keeps medium rows in two, four or eight ZMM registers rather than
partially storing each update and reloading overlapping ranges. It visits register groups in
descending order, so every source belongs to the row before that chunk power's update.
Shifted masked loads read only initialized DP columns. Arithmetic order, strict comparison,
and path bits match the scalar model exactly; the existing memory sweep handles larger or
nonstandard-stride rows. Differential tests cover every row width through 139, non-finite
costs and shuffled chunk orders. The complete DP strides, including unused padding, are
initialized before forming typed float slices.

Together the register sweep and three-leaf kernel add 1.025x in v4 encode and 1.018x in v3
decode across all 168 cases, with no case more than 5% slower than the preceding candidate.
All encoded hashes match. The separate padding-initialization check is performance-neutral.
Counter PH decode improves 1.31x on v3 and Title Exact encode improves 1.33x on v4.
Three fixed-work counter repetitions measure 1.30x fewer cycles and 1.89x fewer instructions
for Counter decode; Title encode has 1.32x fewer cycles and essentially unchanged instruction
count. Its DP sweep's profile share drops from 44% to 26%, consistent with fewer load stalls.
The counters, assembly and flamegraphs are in `target/x86-prs/register-*`.

The AVX2 vector/vector and constant/vector merges now prepare eight 32-output groups before
storing their 256 outputs. Each group interleaves mask/control preparation with its source
loads, exposing independent work without spilling vectors to the stack in the inspected
assembly. Conservative full-block availability guards bound every source load, including
corrupt masks. The existing 32/16-output loops and bounded scalar tail handle short or
truncated inputs. Tests include 255/256/257, 511/512/513 and 1,025 outputs with truncated child
counts, as well as disjoint and overlapping merges across all dispatch tiers.

This compact pipeline adds **1.147x v3 decode speed** across all 168 cases versus
`candidate-register-dp-init`. Encode and native-v4 decode are unchanged; no case is more than
5% slower in this comparison. All 168 encoded hashes match on both tiers. Explicit 128/64
intermediate loops were slower overall and regressed Calgary OP-PHA by about 7% in short
samples. Their longer fixed-work counters were nearly neutral, so both results remain in the
artifacts. Keeping the original short loops reduced that loss to 4% in the original short-sample
run and improved the geometric mean. The fresh normalized comparison has no case more than
5% slower. Three longer fixed-work counter repetitions measure
1.25x fewer cycles / 1.35x fewer instructions on Title PH decode, and 1.28x / 1.36x on Dickens
PH decode. Calgary OP-PHA uses 1.02x fewer cycles / 1.13x fewer instructions in those longer
runs, while branch misses increase. The refreshed comparison is `normalized-phase-summary.json`;
paired counters, assembly and flamegraphs are in `target/x86-prs/pipeline-final-*`.

The byte-container writer now keeps a compressed block only when its actual padded payload
saves more than `raw_padded / 64` bytes. Otherwise it uses the existing raw-block flag and
payload. This avoids substantial decode work for tiny savings. It changes five of 168 streams;
163 remain byte-identical to the preceding implementation. Maximum additional measured growth
is 0.1044% (444 bytes), and unchanged tree planning adds no new metadata. For arbitrary inputs,
each changed block grows by at most `1 / 63` (about 1.59%) relative to keeping its compressed
payload; that is a per-block bound, separate from the measured full-container growth.

The normalized full-suite decode gain from this rule is 1.0074x on v3 / 1.0047x on v4, with
unchanged encode speed and no case more than 5% slower than the preceding implementation.
A separate comparison decodes old and new fixtures with the **same reader and output buffer**,
alternating five fixed-work samples to isolate the stored-data choice from executable layout.
JPEG OP-PHA improves 3.17x / 2.11x for 172 additional bytes. Mozilla PHA/Auto improves about
1.46x / 1.24x for 404–416 bytes; Exact improves 1.30x / 1.15x for 444 bytes. Samba PH improves
1.12x / 1.07x for 396 bytes. The unchanged Calgary control is within 0.4%.

Three paired counter repetitions use the same current reader, a common argv[0], and equal-length
fixture paths. JPEG uses 3.16x / 2.12x fewer cycles and 9.22x / 4.36x fewer instructions; Mozilla
Auto uses 1.45x / 1.23x fewer cycles and 1.63x / 1.46x fewer instructions. Before/after flamegraphs,
assembly and raw counters are in `target/x86-prs/raw-margin-*`; `raw-margin-fixture-pairs.json`
records the same-reader comparison. The mixed-block test verifies that near-raw blocks switch
to raw while a strongly compressible neighbor remains compressed, including an unaligned final
block, range and point access, packed predicates, and the payload-growth bound.

Raw blocks now skip compilation of unused tree tables. A bounded preorder validator still
checks every tree used only by raw blocks or unreferenced segmented entries, including depth,
leaf uniqueness, opcodes and trailing bytes. Canonical metadata uses its existing parser.
This preserves all 168 writer outputs and adds another **1.0089x v3 / 1.0069x v4 decode speed**
across the suite versus `candidate-raw-margin`, with no case over 5% slower and unchanged encode.
JPEG OP-PH and OP-PHA decode improve 1.47–1.49x in this phase. Directly compared with goal-start,
JPEG OP-PHA is 6.27x faster on v3 / 3.69x on v4; these are selected-case results, separate from
the full-suite means. Differential metadata tests cover truncations, duplicates, depth limits,
malformed flat/canonical trees and seeded mutations. Raw-only files exercise all four public
read APIs, stack and heap paths, more than 64 trees, and decoder reuse after errors.

Three paired counter repetitions use identical compressed fixtures and a common argv[0].
JPEG uses 1.480x / 1.482x fewer cycles, 2.069x / 2.071x fewer instructions and about 11x fewer
branch misses. Samba OP-PH uses 1.029x / 1.047x fewer cycles. The JPEG v3 flamegraph moves from
59% copying plus 30% recursive node construction to 86% copying plus 13% strict validation.
Raw counters, assembly and before/after flamegraphs are in `target/x86-prs/lazy-tree-*`.

An ordered-symbol validation shortcut and coalescing adjacent raw blocks did not improve the
suite and were rejected. A whole-file raw-copy shortcut improved JPEG/gzip by roughly 3–5%,
but its full-suite effect was negligible and mixed; it was also left out. Those probes retain
the same writer bytes and remain comparison-only snapshots.

Robotness OP-PH encode spends 81% in the exact height-limited alphabetic planner and under 3%
in the bounded memo search. An earlier exact-planner change omitted redundant bounds checks only inside
its proven upper-triangle cell loop. Split search, arithmetic order and tie-breaking are
unchanged. All 168 writer outputs and 2,208 serialized histogram trees match the preceding
implementation, covering alphabet widths 3–256, tight/11-bit depth limits, flat/nonflat trees,
and u32/u64/u128 cost paths. The histogram corpus also passes AddressSanitizer.

The full-suite encode gain is 1.0023x on v3 / 1.0038x on v4, versus
`candidate-lazy-raw-tree`; per-case regressions remain in `exact-cells-phase-summary.json`.
Longer five-sample, 80 ms comparisons measure about 5% / 9% faster Robotness OP encode and
5% / 8% faster cat-wiki OP encode. Two unrelated Huffman outliers in the short run disappear
in that longer comparison, which has no case over 5% slower. Counter repetitions, assembly
annotations and before/after flamegraphs are in `target/x86-prs/exact-cells-*`.

Three paired counter repetitions confirm 1.058x / 1.092x fewer cycles for Robotness and
1.057x / 1.089x for cat-wiki. Robotness executes 1.210x / 1.288x fewer instructions and
2.056x / 2.151x fewer branches; branch misses are roughly unchanged. These fixed-work runs
use the common argv[0] and CPU 4. The v4 planner still occupies about 85% of Robotness encode,
so it remains a target for further work.

The exact planner subsequently switched to two row-major cost triangles. A 256-byte in-place
anti-diagonal stores the Knuth neighbor bounds. The unused cost buffer becomes the final
column view once, for the prefix/suffix solve. Cost scratch is halved: 257 KiB instead of
514 KiB for 256 symbols with u32 costs. Including the unchanged split tables at depth 11,
the common DP allocation falls from 771 KiB to 514 KiB. Arithmetic, tie-breaking and all
2,208 varied serialized histogram trees remain identical; the corpus also passes ASAN. A
permanent test compares tight/adjacent depth limits and all three cost widths with the
independent cubic solver, exercising both buffer parities and partial final bands.

In the fresh 18-version run, the combined row-storage and unused-metadata changes improve
full-suite encode by 1.0057x on v3 / 1.0070x on v4 and decode by
1.0017x / 1.0057x versus `candidate-exact-op-cells`, with no case over 5% slower.
Robotness OP encode improves 14–16%, cat-wiki 9–13%, and MR 12–16%. Fixed-work counters measure
1.109x / 1.124x fewer Robotness cycles and 1.070x / 1.100x fewer cat-wiki cycles. Instructions
fall about 4–6%; branches increase while misses stay roughly unchanged. Counter repetitions,
assembly annotations and flamegraphs are in `target/x86-prs/op-row-raw-*`. The exact planner
still occupies about 80% / 84% of Robotness encode.

A separate 24-case public histogram benchmark covers 65–256 symbols, tight/11-bit depth limits
and u32/u64/u128 cost paths. Geometric gains are 1.12x / 1.14x for u32, 1.27x / 1.23x for u64,
and 1.30x / 1.30x for u128; the largest measured gain is 1.53x. No case is over 5% slower.
These micros are separate from the byte-codec means (`op-histogram-performance.json`).

When every block is raw, large or segmented fitted tree metadata now uses the existing
singleton form and clears unused segmented-tree entries and indices. Single small/canonical
trees keep their framing, and caller-supplied trees are retained. Exactly two corpus streams
change: JPEG OP-PH and OP-PHA each shrink by 621 bytes, from a 623-byte tree to two bytes.
Their offsets and payload are byte-identical. JPEG decode gains another 12–14%; its encode
cost increases about 1–3.3% from compacting the framing in place. Same-reader, equal-path-length
counter pairs independently show 1.12–1.13x fewer cycles and about 12x fewer instructions.
The resulting JPEG flamegraphs spend about 98% in copying. Measurements and before/after
flamegraphs are in `target/x86-prs/raw-tree-*`.

Tests cover one/three-byte blocks, raw padding, canonical-first and preorder segmented files,
append prefixes, encoder reuse, point/range access and all six predicates. Another 27 fixture
cross-reads use goal-start, the preceding implementation and the new implementation across
all those read operations, including raw values absent from the singleton metadata. The
constructed segmented files drop 65/129 trees and their index maps to one unused tree;
`raw-unused-interop.json` records their headers and sizes. No new format interpretation is
introduced. An explicit scalar carry of the diagonal neighbor was slower and was rejected.

A separate alignment probe replaced the two-byte unused tree with a legal 70-byte tree to
align the JPEG payload to 64 bytes. One reader/process reused the same output buffers across
16 source/destination alignments, one or eight rotating outputs, five samples and both tiers.
It produced no material gain: hot-buffer geometric speed was 0.992x / 0.991x, and rotating
buffers 0.999x / 0.996x. That extra metadata was rejected; the retained writer uses the
singleton (`raw-alignment-summary.json`, 640 samples).

The OP memo audit observes at most 1,678 occupied entries out of 8,192 in 68 calls. Packing
entries from 16 to 8 bytes produces no material full-suite gain and was rejected. Computing
all unconstrained interval optima to prune exact DP cells slows Robotness by about 15%; a
single-split early return loses about 5% on v4 fallback cases. Neither experiment was adopted.

For a complete byte alphabet, an admissible Flat(8) root has the minimum modeled decode time.
The joint planner tests its existing raw-bit, effective-bit and time guards before sorting or
the slot DP. All 112 tested Huffman streams are byte-identical to the preceding implementation.
JPEG Exact encode improves 8.71x / 6.12x; counters independently show 8.37x / 6.04x fewer cycles
and 8.27x / 6.66x fewer instructions. Other Huffman cases remain in the geometric mean.

These results do **not** establish a 4x byte-codec-wide improvement. Some inherited Huffman
Exact paths remain slower than develop, including v4 Title encode. Chinese Auto decode on v4 remains
about 0.90x goal-start speed despite a smaller stream. The new AVX2 pipeline recovers the
previous v3 Chinese Auto and x-ray Exact regressions; no v3 decode case is now over 5% slower
than goal-start. No encode case on either tier is over 5% slower than that anchor in the
fresh all-PR run. Develop still wins individual cases, including Title Exact encode and
x-ray OP decode.
Every case remains in the full report and geometric mean. The new Title OP encode on v4
spends 25% in the bounded search and 17% in partitioning.

The fitted coding-tree choices differ in 58 of 168 cases (26 Huffman and 32 OP). The raw-block
rule changes five streams, one already changed by those tree choices. Unused-tree compaction
changes two streams, one already affected by raw fallback, for **63 changed streams** overall;
the other 105 hashes match goal-start. Maximum measured growth remains 0.495% (2,020 bytes
on x-ray Auto). The new metadata choices only shrink files. **672 cross-version reads** verify
both directions of compatibility with the goal-start reader/writer, on both tiers and all
inputs/modes, in addition to the 27 constructed fixture checks above. The inherited layout
differences from develop are listed in [FORMAT.md](FORMAT.md#format-impact-of-the-x86-optimization-work).

All PRs were built and exercised locally on the shared byte operations. The exact draft #80
head does not compile on x86 because it defines two helpers twice. A separately labeled copy
removes one of each byte-identical duplicate; the original failure remains in the build log.
#89 and #97 additionally have predicate and integer workloads. A byte encode/decode timing
alone would not test those changes. The rANS-encode, arena-sizing, and wide-value branches
without an open PR were also built and compared locally.

Binary-root ISA-width probes show why the widest instruction is not always fastest. A
four-chunk AVX-512 leaf/leaf loop improves IsRefresh by about 5%, but its full-suite decode
mean is only 1.002x. Replacing that kernel globally with AVX2 improves IsRefresh by about
1.40x while regressing SAO OP modes by 7–8%; the full-suite mean is only 1.003x. Eight
256-bit AVX-512 mask blends improve IsRefresh by about 18% but likewise yield only 1.003x
across all cases. These probes are not retained. Standalone production-kernel checks compare
32 through 32,768 outputs, four output alignments, and one versus eight rotating buffers.
At 32,768 outputs the ordinary AVX-512 loop is about 1.6–2x faster than AVX2 for one hot buffer;
AVX2 is about 1.4–1.6x faster for eight rotating buffers with unaligned output. Future dispatch
work must account for the output working set, not just ISA availability. Raw results are
`cstcst512-full.jsonl`, `cstcst-width-full.jsonl`, `cstcst-width-summary.json`, and
`cstcst-alignment.{rs,tsv}` in `target/x86-prs/`.

Smaller default byte blocks were also rejected. Keeping a 128 KiB segment span, 16 KiB blocks
run at 0.957x / 0.977x encode speed and 0.928x / 0.952x decode speed versus 32 KiB across all
168 cases. Eight KiB blocks fall to 0.877x / 0.882x encode and 0.807x / 0.808x decode.
Maximum absolute size increases are 8,336 and 24,256 bytes at the 512 KiB cap. Small constant
streams have larger relative header growth. The default remains 32 KiB on x86; these temporary
probes introduce no retained policy or layout change. Results are in `byte-blocks-summary.json`.

Rejected experiments include four-chunk AVX-512 vector merges, parallel expand/OR and explicit
expand-load variants (all slower over the full decode suite), a chunk-streamed constant/flat
fusion (about 15% slower on Title PH), custom AVX2/AVX-512 fill loops (libc remained faster on the
relevant working sets), a bounded-read AVX-512 three-leaf tail (no full-suite gain), full-vector
memory DP loops and shifted-load single-register DP (no material gain), an unconditional empty-partition shortcut (mixed cases slowed
by up to 20%) and a small-alphabet nibble-hash rank mapper (no full-suite gain), expanded AVX2 shuffle-control tables, a BMI2 PDEP merge,
unconditionally exact OP histograms, a wide-alphabet exact-histogram/raw-cutoff variant, and
alternative Auto/Exact lambda values 0.095, 0.125 and 0.15.
The latter variants sped up selected OP encodes but lost on other inputs or caused large
decode regressions for tiny size savings. The retained encoder keeps the existing
sampling policy and the 0.105 wide lambda. Raising the lambda recovered some Chinese decode
speed but increased size by up to 1.2% relative to the 0.105 candidate and slowed some encodes,
so the global retuning was rejected. The PDEP
merge was slower than AVX2 shuffles at every tested size from 128
through 16,384 values.

A separate packed-spine PDEP probe checks both sides, four bitmap distributions and boundary
lengths 63 through 16,384. Large merges improve about 1.4x on v3 but run about twice as slowly
on v4, and several short tails regress. It remains a probe; the production spine path is
unchanged beyond the root-only optimization.

Validation: 103 tests with std, 101 without it, four doctests, both Clippy configurations, Rust
1.91 library checks with/without std, rustdoc with warnings denied, formatting, and the viewer
test pass. AddressSanitizer passes all 103 tests and four doctests; leak detection is disabled because this sandbox
cannot run LeakSanitizer. These checks cover full host SIMD, baseline-v4, and AVX2 dispatch in
the std tests.

Reproduce the snapshots and fixed-work runs with `scripts/compare-open-prs.py`, the query/integer
runs with `scripts/compare-x86-extra.py` and `scripts/summarize-x86-extra.py`, and cross-version checks with
`scripts/check-x86-compat.py`. The pinned inventory, isolated builds, source/binary hashes,
raw measurements, per-PR comparisons and regressions are in `target/x86-prs/`.
`all-final-summary.json`, `extra-final-summary.json`, and `compatibility.json` summarize them.
The before/after AVX2 pipeline and DNA flamegraphs, raw-predicate flamegraph and updated x-ray OP flamegraph,
counters and assembly are in that directory too.
The bounded-Title and current Counter encode profiles identify remaining work. Counter PH
decode now spends 34% in the wider three-leaf merge and 47% in memset (`register-counter-v3-after`).
Annotation confirmed that the earlier Counter merge used its SIMD loop; the proposed scalar-tail
explanation was not supported. The fill probe did not beat libc for its relevant working set.
Title Exact encode on v4 spends 26% in the register/memory DP sweep and 20% in its scalar solver
(`register-title-v4-after`). The Flat(8)-JPEG, two-vector Chinese, sparse-loop and register-DP
counters verify the retained changes. The runner now rejects
unknown versions and failed selected builds instead of silently timing only the available
anchors. Use a fresh `--result` name for new normalized timing runs; old-convention files cannot
be resumed. The extra runner also accepts `--result` and `--versions`. `--allow-build-failures` explicitly records known historical build failures when needed.
Earlier histogram/partition probes remain in `target/x86-study/`.

## Attribution

Adapted from the Vortex
[benchmarking guide](https://github.com/vortex-data/vortex/blob/develop/docs/developer-guide/benchmarking.md),
Copyright the Vortex contributors, licensed under
[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), by way of the
[FastLanes](https://github.com/spiraldb/fastlanes/blob/develop/BENCHMARKING.md) guide. Changes:
kept the microbenchmark and CodSpeed sections, added the walltime jobs, and replaced the examples
with `pivco` ones.

The subsequent PR audit rejects two x86 kernel imports after isolated comparisons against the
retained implementation. PR #99's four-lane wide integer gather decoder yields 0.899x across
12 v3 integer cases; a two-table shuffle variant yields 0.814x. The current unrolled scalar
wide decoder remains. PR #100's encoder yields 0.951x across 112 v3 PHA encode cases with all
streams identical; the earlier packed-reciprocal encoder remains. Native v4 routing is unchanged
in both experiments. PR #101 changes ARM code only, so no ARM speedup is inferred from this x86
host. PR #102's broader Flat8 guard changes no corpus streams, but synthetic changing-block
alphabets grow by up to 12.23% (233,735 to 262,327 bytes), despite passing its modeled 1.5% guard.
That broader shortcut is not retained. The isolated raw data is in `target/x86-prs/pr99-kernel-probes*`,
`pr100-kernel-probe*`, `pr102-kernel-probe*`, and `near-alphabet-probe*`.

The subsequent exact OP planner batches independent u32 cells of an anti-diagonal: eight with
AVX2 and sixteen with baseline AVX-512. Each lane evaluates its first two feasible splits,
then wider candidate ranges are repaired by scanning remaining splits in their original order.
Unsigned costs and strict comparisons preserve the smallest-split tie. AVX2 gathers the packed
child row bases; AVX-512 computes their triangular indices with integer multiplication, which
beats its row-base gathers in the measured workload. Byte optima are stored separately from
u32 cost scatters. Alphabets below 32 symbols, wider cost types, and unsupported ISAs keep the
scalar band solver. This adds no heap allocation or wire-format change.

The final paired 168-case byte run adds **0.72% / 0.65% in encode** (v3 / v4), with decode
within 0.11% of its preceding control and no case over 5% slower in either operation. The
expensive Robotness OP encodes improve **18.7% / 20.5–21.1%**; cat-wiki improves **13.3–13.7% /
21.4–22.1%**. All 168 sizes and hashes remain identical to the row-storage candidate. The
10-case predicate suite measures 0.992x / 1.003x versus its fresh control; integer decode
measures 0.978x / 1.003x, including a 0.950x v3 wide56 OP-PHA case. These short-sample changes
are reported even though the retained change only replaces tree-planning code.

A permanent exhaustive reference test checks all feasible costs and exact split choices for
both kernels at 15 widths around 8/16-lane boundaries, every height 2 through 10, ties, u32
costs above 2^31, and untouched padding around both destination tables. Another 2,208 varied
histogram trees remain byte-identical under ASAN. Validation passes 104 std / 102 no_std tests,
four doctests, both Clippy configurations, MSRV 1.91, docs, workspace and viewer checks, plus
672 goal-start cross-version reads. Raw results, kernel assembly and before/after flamegraphs
are under `target/x86-prs/op-batch-*`. The overall 4x encode/decode target remains unmet.

Three fixed-work `perf stat` repetitions confirm the SIMD planner's gains: Robotness uses
**1.202x / 1.220x fewer cycles** and **1.685x / 2.047x fewer instructions** (v3 / v4), while
cat-wiki uses **1.136x / 1.221x fewer cycles**. Robotness branches are almost unchanged on
v3 and increase about 7.3% on v4, despite the cycle reduction. Fresh public histogram
microbenchmarks improve **1.471x / 1.520x** across eight u32 cases per tier; wider costs are
within 2% geometrically and retain their scalar solver. The after flamegraphs put 72.34% /
77.08% of Robotness samples in the new band kernels, so exact DP remains the main unresolved
planner cost. Kernel-specific assembly and source annotations are saved separately from the
parent planner annotations.

PR #104 was added after the SIMD-planner validation, with its exact head reconstructed onto
its pinned parent and all 81 repository blobs verified against the head Git tree. Its 4,032
paired byte samples and 264 extra samples compare against the retained implementation. Three
isolated decoder imports on the retained code—wider natural-flat unpackers, the 32-byte constant
merge blend, and both—yield **0.998x / 0.999x**, **0.993x / 0.996x**, and **0.992x / 0.996x**
across all 168 decode cases (v3 / v4), respectively. The combined import has two v3 cases more
than 5% slower. No import changes encoded bytes.

A follow-up natural-flat experiment replaces overreading chunk loads with overlapping bounded
loads and decodes the final 16-code group with exact 6/10/12-byte reads. Across 11 actual tail
lengths (16–127), two input alignments and five samples, it improves the isolated D=2/3/5/6
AVX2 kernels by **1.18x / 2.38x / 1.95x / 1.99x** versus the retained kernels. These are private
kernel measurements, not full-codec gains. The full byte suite measures **0.992x / 0.998x**
for that experiment, including one v4 case more than 5% slower. The natural layout serves
short tails in the current hybrid format; large flats already use vertical SIMD. All four
variants remain experiments, and the retained decoder is unchanged. Sources, raw measurements
and summaries are in `target/x86-prs/pr104-*` and `natural-flat-pr104*`.

The subsequent masked-candidate planner tests more than two feasible splits in SIMD. AVX2
continues while at least two lanes remain, then drains the last lane with scalar loads;
AVX-512 continues until every lane is complete. Adjacent packed right-child row bases differ
by `n-split-2`, so one initial row lookup supplies successive candidate indices. Every cost
comparison is unsigned and strict, preserving the original smallest-split tie. Masked-off
indices may leave the initialized band but never read memory. Exhaustive band tests now also
include a single heavy central symbol, forcing long candidate ranges and sparse masks.

The PR #105 partition import is restricted to nodes that emit both child buffers (or neither).
Its 32-byte comparison and p16 tables are 1.043x faster across the v3 encode suite in isolation,
with no case over 5% slower; applying them to every side combination was 1.031x but regressed
AdvEngine by 5–8%. The one-sided and sparse paths retain their existing policy. A 32-byte input
load precedes all output stores, and each 16-byte store ends before the input consumed so far,
including in-place left compaction. No output-slack increase is needed. The kernel explicitly
requires AVX2+POPCNT, checked in the production dispatcher and standalone probe. Its additional
p16 tables occupy 12 KiB of static data.

The retained combination adds **4.86% / 1.36% in encode** versus the preceding SIMD candidate,
across all 168 cases (v3 / v4), with no encode case over 5% slower. Decode measures **0.998x /
0.999x**. Three v3 CounterID PHA cases are 5.3–5.8% slower (about 0.4 microseconds); long
fixed-work counters confirm 0.945x cycles for Auto with identical instruction counts. A
controlled stored-fixture check reduces but does not remove that difference (0.965x). This
remains a measured regression, despite the retained changes being confined to encode paths.
The root/tree choices, all 168 sizes/hashes, and all 2,208 serialized histogram trees remain
identical to the preceding implementation.

Three fixed-work counter repetitions measure **1.212x / 1.401x fewer cycles** for Robotness
OP-PH encode and **1.095x / 1.161x** for cat-wiki. Robotness instructions fall by **1.091x /
1.279x**, branches by **1.276x / 1.606x**, and branch misses by **1.514x / 3.195x**. Dickens PH
encode uses 1.098x fewer cycles and 1.218x fewer instructions on v3. AdvEngine PH stays within
1% in cycles, confirming the two-sided restriction avoids the broad import's regression.

Validation passes **105 std / 103 no_std tests**, four doctests, both Clippy configurations,
ASAN, Rust 1.91 checks, docs, workspace, viewer, formatting and the standalone ISA probe.
The new partition test exhausts all 65,536 pairs of byte masks at unaligned 32/33-byte inputs,
with distinct rank values, in-place compaction and untouched buffer/bitmap guards. The
histogram corpus passes ASAN unchanged, and all 672 goal-start cross-version reads pass.
Raw results, assembly, counters and flamegraphs are in `target/x86-prs/maskloop-*`.

Fresh retained-kernel histogram measurements yield **1.002x / 1.098x** across eight u32 cases
per tier, versus the preceding two-candidate SIMD solver; wider costs remain within 0.3%
geometrically. Robotness after-profiles still spend **66.99% / 68.91%** in the band kernels.
The generic-target standalone binary's partition assembly contains hardware POPCNT and AVX2
shuffles, confirming the target-feature annotation is effective without global v3 codegen.

The alphabetic package-merge investigation follows
[Larmore and Przytycka's algorithm](https://epubs.siam.org/doi/10.1137/S0097539792231167)
and the author's [technical report, section 3](https://escholarship.org/content/qt0hk698gj/qt0hk698gj.pdf).
The slow reference matches exact costs and dyadic order in 4,350 cases. Several heap/tournament,
packed-key, skew-heap and small-tail implementations then passed independent cubic-cost checks.
The fastest common-byte variant still measured 0.946x / 0.902x encode on the eight expensive OP
cases. Public histograms showed large regressions for u32/u64 and inconsistent u128 gains.
Those implementations remain experimental; the retained SIMD DP is faster on these workloads.
Artifacts are `apm-*-screen*`, `apm-public-histogram-performance.json` and the isolated sources.

### Exact alphabetic coding near the depth capacity

For an alphabet of n symbols and depth limit L, a leaf at depth L-k is an aligned interval
of width 2^k in C=2^L slots. Relative to one slot per leaf, it consumes 2^k-1 extra slots and
saves k times its weight in the objective. An exact DP over the n leaves and C-n+1 deficit
states therefore finds the optimum without the triangular height tables. The retained
implementation selects it after Garsia-Wachs only for n>=32 and C<=2n. A full-capacity
alphabet (n=C) has a unique complete binary shape, which is constructed directly regardless
of weights. The wider-limit byte path keeps the SIMD height DP.

The 90-case dispatch-boundary experiment covers 11 alphabet widths, three cost widths, both
ISA tiers, and the feasible tight/one-level-wider limits. Every measured tree matches the
preceding serialized bytes. Excluding the full-capacity shortcut, geometric means are
**3.656x / 3.535x** over 33 cases per tier, with minimum gains **1.535x / 1.390x**. The complete
shape shortcut ranges from 5.5x to over 500x on these skewed histogram constructors; those
numbers are not full-codec gains. The usual 168-case byte suite measures **0.998x / 1.001x
encode** and **0.996x / 1.000x decode**, all streams byte-identical. One v3 AdvEngine OP-PH
decode case is 6% slower in this run; its cause remains unproven and the result is retained.

The new solver is safe Rust. Independent cubic-reference tests cover 1,440 histogram/limit
combinations, narrow costs where valid, u64, and saturated large weights with u128 costs.
They check optimal weighted cost, aligned alphabetic intervals, Kraft equality and maximum
depth. Full-capacity tests include sparse symbols and u64::MAX weights. The existing 2,208-tree
corpus is byte-identical normally and under ASAN. Validation passes 107 std / 105 no_std tests,
four doctests, both Clippy configurations, ASAN, MSRV 1.91, docs, workspace, viewer and 672
cross-version reads. Raw results are `slot-tight-*`, `tight-slots-*` and `slot-wide-cubic-tests.log`.
The overall 4x target remains unmet.

The subsequent PR refresh includes #106 (ARM merges), #107 (AVX-512 flat packing/root fusion),
#108 (direct raw bitmaps/partition arenas) and #109 (sparse scatter and one-op decode allocation).
The retained implementation beats each compared head geometrically on both operations and tiers.
The #107 packer was adapted only to the natural tail of the retained hybrid vertical format;
rewriting larger flat blocks to the PR's natural layout would change the existing wire bytes.
Its 60-case encode screen measures 1.002x / 0.999x. Adapting #108's direct raw writes to the
retained in-place encoder measures 1.001x / 1.000x, with a 5% v3 IsRefresh PHA regression.
Both adaptations pass 107 tests and preserve all screened bytes, but show no overall gain and
remain experimental. The retained decoder already has one-op symbol-workspace skipping and
constant-to-constant sparse scatter. The remaining small-vector sparse scatter was adapted to the retained planner and measured
separately, as described below. Results and source audits are `new-pr-*` and `pr106-109-*`.

### Small-vector sparse scatter on AVX2

The retained decoder adds a narrow variant of #109's vector scatter idea: when a constant
majority has at most 64 minority symbols in a vector child, plan the child directly at the
end of its existing symbol buffer, fill the majority and scatter the decoded minority bytes
at the validated sparse positions. In-place execution first saves at most 64 bytes on the
stack. It avoids expanding the sparse positions into a dense bitmap. The existing sparse
reader validates bounds and strictly increasing indices before execution. No new unsafe
code or wire fields are needed.

An unrestricted experiment improves CounterID PHA decode by 11–13% on v3 but slows it by
13–14% on v4. Collapsing uniform rare children does not remove that difference. The retained
runtime dispatch therefore uses this path on AVX2 x86 without base AVX-512, keeping the fused
AVX-512 merge on v4 and the existing policy on other architectures. The final paired 168-case
comparison is **0.999x / 1.000x encode** and **1.009x / 0.999x decode** (v3 / v4), with no case
more than 5% slower. All 168 sizes and hashes match the preceding candidate. CounterID's four
PHA variants improve by 11.0–12.6% on v3; v4 Auto is 1.4% slower in this run.

Three fixed-work `perf stat` repetitions confirm **1.112x / 1.125x fewer cycles** for v3
CounterID Auto / OP-PHA decode, **5.627x / 5.678x fewer instructions** and about **2.49x fewer
branches**. PH control instructions are unchanged. v4 Auto cycles measure 0.986x with
essentially unchanged instructions. The v3 profile shifts from 31.9% in the fused AVX2 merge
to the existing majority fills; memset is now 77.7% of sampled cycles. The helper's disassembly
contains a fill followed by checked u16-index byte stores. The v4 fused merge remains selected.
The profile/disassembly export handles that merge being inlined into its wrapper in v4.
Artifacts are `sparse-slots-counters*`, `sparse-slots-counter-auto-*.svg/.asm` and
`sparse-slots-profile-finish.log`.

Validation now passes **108 std / 106 no_std tests**, four doctests, Clippy, ASAN, MSRV 1.91,
docs, workspace, viewer and 672 cross-version reads. New tests force every available SIMD tier,
both sparse directions, flat and nested vector children, 1/2 rare values, 64/65-byte dispatch
boundaries, multiple blocks and guarded exact output. Duplicate, descending and out-of-range
indices return errors before touching caller output. The constructor code is unchanged from
the preceding phase, which also matches 3,664 additional random/skew/wide-weight trees exactly.
The source audit verifies every root Rust file against the measured snapshot after removing
the documented benchmark dispatch wrapper. The broad 4x encode/decode target remains unmet;
one retained v4 Chinese Auto decode is still 14.5% slower than goal-start while using 1.0%
fewer encoded bytes. The paired phase gains do not hide that older policy tradeoff.

### OP repair allowance and fill-kernel investigation

The retained byte writer permits **2% modeled-bit excess** over the exact unconstrained
alphabetic optimum, replacing the earlier 0.5% allowance. This changes writer choices only;
public histogram constructors retain the exact height-limited optimum. The allowance bounds
the raw histogram objective, not compressed container size. An untimed audit of Robotness,
cat-wiki, Chinese and MR finds cost-budget rejections rather than search/probe-limit failures.
Useful depth repairs require roughly 0.7–1.7% above the unconstrained lower bound. Raising
the allowance avoids exact DP for those repairs. A 3% trial produces no additional streams
or material speedup over 2%; the 1.0/1.5/1.6% alternatives miss some encode gains. A 1.6%
alternative preserves MR's preceding decode speed; 2% is retained for its larger aggregate
encode gain, with the decode tradeoff reported below.

The 56 OP cases improve **1.135x / 1.181x encode** in the threshold sweep. The final paired
168-case suite improves **1.043x / 1.057x encode** and **1.002x / 1.002x decode** (v3 / v4),
with no >5% regression in that batch. The repeated focused runs show **4.8x / 6.4–6.6x**
Robotness encode, about **2.0x / 2.5x** cat-wiki, **1.5x / 1.9x** Chinese and **1.4x / 1.5x**
MR. MR OP decode is about 4–6% slower in repeated probes. That measured tradeoff is accepted
for the larger encode gains; it is not hidden by the overall decode mean.

Three fixed-work counter repetitions measure **4.821x / 6.599x fewer cycles** for Robotness
OP-PH encode, **3.688x / 4.466x fewer instructions**, **3.857x / 3.380x fewer branches** and
**8.367x / 8.889x fewer branch misses**. Cat-wiki cycles improve 2.089x / 2.559x, Chinese
1.500x / 1.870x and MR 1.406x / 1.514x. Robotness decode cycles improve 1.076x / 1.134x;
MR decode cycles measure 0.957x / 0.955x. Robotness after-profiles put 18.4% in histogramming,
15.2% in the bounded search and 13.2% in rank mapping on v3; on v4, the bounded search is
21.7% and histogramming 17.3%. The exact height-DP hotspot is removed on this input.
Counters, before/after flamegraphs and planner disassemblies are `op-budget20-*`.

**158/168 streams remain byte-identical** to the preceding implementation. Five inputs
change in both OP modes: Robotness, cat-wiki, Chinese, Mozilla and MR. The largest additional
growth is **0.3353%** (Robotness OP-PHA, +403 bytes); four cases shrink. Relative to goal-start,
101 streams match and maximum measured growth is **0.6059%**. All comparisons cap each input
at 512 KiB. No new fields, markers, padding, version or byte interpretation is introduced.
`FORMAT.md` records this allowance and the earlier wire changes separately.

Validation passes **108 std / 106 no_std tests**, four doctests, both Clippy configurations,
ASAN, MSRV 1.91, docs, workspace, viewer and 672 cross-version reads. The cost tests now cover
both 0.5% and 2% budgets; small cases check the stronger unconstrained lower bound against an
independent cubic solver. A separate ASAN release run encodes and decodes all 168 corpus
fixtures and verifies each size and hash against the measured native v4 binary. All root
Rust files match the measured snapshot apart from the documented benchmark dispatch wrapper.

The fill investigation compares libc, u64 stores, REP STOSQ, aligned/unaligned AVX2 and
AVX-512 loops, four/eight-vector unrolling, and non-temporal stores with per-block or deferred
fences. **9,324 timed samples** include single fills and repeated 16/32 KiB block fills over
256 KiB–8 MiB working sets, aligned and unaligned buffers, zero/nonzero values and guard checks.
Libc essentially matches the best aligned vector loop at common 32 KiB blocks. Non-temporal
stores are about 2.4x slower on cached 256 KiB–1 MiB working sets, even with deferred fences,
and remain slower at 8 MiB. No fill replacement is retained. The 36 disassemblies verify the
experimental vector-store loops remain present. Artifacts are `fill-kernels*`,
`fill-striped-kernels*` and `fill-kernel-assembly-index.json`.

A second rejected experiment exposes complete alphabetic subtrees whenever their modeled
cost does not increase, updating cached heights and keeping public constructors untouched.
Both bounded-only and all-fast-writer variants pass 109 tests, but all 56 OP streams already
match their outputs. The extra pass adds overhead (up to 1.2% geometrically), so it is not
retained. See `fast-equalflat-full*` and the isolated `probe-fast-equalflat-*` sources.

The final inventory refresh still has 24 open PRs; #109 advanced from `715c72e8` to
`bd4baad6`. Its new workspace check matches a condition the retained decoder already handles.
All 81 repository blobs of the new head are verified against its Git tree before adding the
common harness. Its full byte and extra-API results are `pr109-bd4baad6-*`, with older-head
results preserved as history. The broad 4x encode/decode target remains unmet.

### Histogram scratch and narrow mixed-run sampling

The positional AVX-512 histogram no longer allocates and clears a 64 KiB heap buffer on
each full or sampled call. It uses `MaybeUninit<u8>` scratch in an out-of-line 64 KiB stack
frame, so scalar and AVX2 callers do not reserve that frame. Each compress store writes a
complete 64-byte vector before advancing its cursor; every consumed prefix is initialized,
and the consumer initializes its rounded tail before reading it. Bin draining preserves
this invariant across rounds and overlapping samples. Existing CPU feature gates remain.
The public accumulator also keeps its saturating behavior near `u64::MAX`: inputs without
sufficient counter headroom use the scalar path, fixing a preexisting SIMD wrapping edge case.

The byte writer now permits sampling mixed-run segments only when its 1.5 KiB octant probe
contains at most **four symbols**. Wider mixed-run probes retain exact histogramming. The
full stratified sample, unseen-symbol scan/fallback and tree-gain guard remain. The conservative
sampler and public exact tree constructors keep their previous behavior. This avoids exact
counting on AdvEngineID while retaining the fallback on MobilePhoneModel, Robotness and OS.
The limit is based on the probe, not a promise about the input's complete alphabet.

The final 8,064-sample paired run improves full-corpus encode **1.0093x / 1.0528x**
and decode **1.0016x / 1.0044x** over `candidate-op-budget20` (v3 / v4), with no measured
case more than 5% slower in that batch.
**All 168 streams are byte-identical** to that predecessor in both tiers. This phase changes
no wire fields, markers, padding, version or interpretation and adds no measured size growth.
Historical PR samples remain from their recorded batches, without normalization; the fresh
controls and elapsed-time drift are saved in `hist-stack-narrow4-control-drift.json`.

Three fixed-work counter repetitions measure AdvEngineID PH encode cycle gains of
**1.236x / 1.569x** and instruction gains
**1.206x / 1.582x**.
Robotness OP-PH encode cycle ratios measure **0.986x / 1.020x**; v3 instructions are
unchanged and this small cycle variation does not establish a v3 improvement.
Eight before/after flamegraphs cover those inputs and both tiers; disassemblies cover the
histogram wrappers and sampler. See `hist-stack-narrow4-*` under `target/x86-prs/`.

Validation passes **109 std / 107 no_std tests**, four doctests, both Clippy configurations,
ASAN, Rust 1.91, docs, workspace, viewer and 672 cross-version reads. New tests compare naive
saturating counts across vector tails, bin drains and `u16` round boundaries, and independently
check both sampling policies around the four/five-symbol boundary and the mixed-run guard.
A standalone MemorySanitizer probe, built with an instrumented Rust standard library using
`-Zbuild-std`, passes uninitialized heap and stack scratch, five distributions, 15 boundary
lengths and overlapping samples. The ASAN release corpus passes all 168 encode/decode fixtures
and matches measured native-v4 hashes and sizes. Root sources match the frozen measured snapshot.

Rejected trials remain available: three compact original-interval lookup tables pass 109 tests
but lose roughly 3–6% encode in the OP screen versus the dense table; packed 32-bit-cost memo
entries halve memo storage but show no material v3 gain and only a small v4 gain. Combining
packed memo with stack scratch does not establish a separate whole-corpus improvement, so the
planner representation is retained. Heap uninitialized scratch gains only about 1% in its
36-case v4 screen; stack scratch gains about 3.7%. Unconditionally relaxing mixed-run rejection
regresses Robotness 7–13% and grows some streams by up to 0.8154%. An eight-symbol limit passes
the 72-case screen but regresses MobilePhoneModel v3 encode 6–12% in the full corpus. The retained
four-symbol limit removes that regression. Probe sources and raw results remain for review.

The refreshed inventory still contains the same 24 pinned open PR heads. The retained candidate
beats every head geometrically on both operations and tiers. The broad 4x target remains unmet.

### Partitioning a root leaf before mapping

For trusted byte-container blocks whose root has one leaf and one non-leaf child, the encoder
now compares original bytes directly with the leaf symbol, writes the root bitmap and compacts
only the other child's bytes. It maps that smaller child into ranks before using the existing
recursive encoder. The root leaf's bytes never enter the rank buffer. This works for arbitrary
byte values and either child side. The AVX2 path uses 32-byte equality masks and shared P16REV
shuffle tables; the AVX-512 path uses 64-byte equality masks and VBMI2 compression. Runtime CPU
gates remain, and the untrusted public block API keeps its checked mapping path. New kernels
and framing code are in separate modules; the codec still forbids unsafe code.

The 8,064-sample paired run improves full-corpus encode **1.0441x / 1.0349x**
over `candidate-hist-stack-narrow4` (v3 / v4), with no measured encode case more than 5% slower.
Decode measures **0.9981x / 0.9981x**. The new path changes encoding only,
but the v3 IsRefresh PHA-Exact decode row measures 0.947x, and focused repeats/counters find
roughly 3–5% loss on IsRefresh. Decoder instruction counts and function sizes are unchanged;
module placement changes these timings, consistent with binary-layout sensitivity. This is a
measured runtime tradeoff. MobilePhoneModel OP decode counters measure 0.985x / 0.993x.
The initially embedded kernel variant lost 5–6% MobilePhoneModel v3 decode; separate modules
reduce the repeated loss to about 1–2%, while retaining its large encode gain.

**All 168 streams are byte-identical** to the predecessor in both tiers. No wire fields,
markers, padding, version, tree choice or interpretation changes. The independent wire oracle
also compares both child sides, mixed/dense inputs, vector and vertical-pack boundaries,
binary depth 1 and every flat depth 2–7. Its buffers use different poison values from the
reference. **4,200 payload comparisons pass normally and under MemorySanitizer**, across
Native, minimum-v4 and AVX2 dispatch. The root source matches the frozen measured snapshot.

Three fixed-work repetitions measure MobilePhoneModel PH encode cycle gains of
**1.405x / 1.147x**, AdvEngineID
**1.303x / 1.368x**, Calgary pic
**1.378x / 1.114x**, and CounterID OP-PH
**1.383x / 1.438x**. MobilePhoneModel
instructions improve 1.325x / 1.061x.
V3 MobilePhoneModel's mapping share falls from 31.52% to 4.84%; the new partition path is
18.57%, and histogram/probe/unseen scans now account for much of the remaining work. On v4
AdvEngineID, mapping is down to 1.94%, while leaf partitioning is 31.73% and the unseen scan
13.15%. Eight before/after flamegraphs and disassemblies are `leaf-first-*`.

Validation passes **111 std / 109 no_std tests**, four doctests, both Clippy configurations,
full ASAN, MSRV 1.91, documentation, workspace, viewer and 672 cross-version reads. The two
new encoder tests pass under MemorySanitizer with an instrumented Rust standard library;
the separate flat-depth wire oracle passes too. A full MSAN-suite pass is **not claimed**:
this local compiler's AVX-512 scatter intrinsic does not update sanitizer shadow memory. A
minimal 16-element reproducer writes every element, passes native validation, then reports
uninitialized values under MSAN. The full-suite report occurs in the preexisting exact-DP
scatter path; production DP and its native/reference tests are unchanged. Reproducer and
logs are `msan-scatter-repro*`, `msan-leaf-first*` and `leaf-wire-oracle*`. All 168 ASAN release
corpus fixtures round-trip and match measured native-v4 hashes and sizes.

Two rejected investigations preceded this change. Seven smaller-bin/masked-tail histogram
variants pass 109 tests each and preserve all 168 streams in 4,032 v4 encode samples; their
geometric speed ratios range 0.9937–1.0022, so the existing 16 KiB bins and tail fill remain.
A fused narrow-LUT mapper/partition passes 110 tests and preserves every stream but improves
encode only 0.9991x / 1.0162x. Partitioning the raw leaf first applies to all byte alphabets and
provides the larger measured gain. Sources and raw results remain in `hist-bins-screen*`,
`fused-leaf-screen*`, `fused-leaf-refine*` and `leaf-modules-refine*`.

The latest inventory still contains the same 24 pinned open PR heads. Historical PR timings
remain unscaled; fresh control elapsed ratios differ by less than 0.1% from the recorded
controls geometrically. The retained candidate beats each head geometrically on both
operations and tiers. The broad 4x target remains unmet.

### Aligning bitmap expansion and simplifying child compaction

The binary-leaf decoder now aligns bulk output stores while retaining exact output bounds.
AVX2 prepares eight independent 32-byte groups, tracks bitmap bytes separately and handles a
16-byte vector tail. Its inline hint preserves the original dispatcher's inlining: without
it, NCI PH/PHA decoding lost about 5% in the full screen; the focused inline rerun removes
that loss. AVX-512 peels a masked prefix when the output address permits byte-aligned bitmap
access, then runs the existing 64-byte loop. Arbitrary output alignments keep a bounded path.

The AVX2 leaf-first partition uses the shared shuffle tables' zero-selected child prefix
directly, removing the subsequent reverse shuffle from each 16-byte half. Table sizes and
the other child's ordering stay unchanged. AVX-512 rANS skips word loading and expansion
when its renormalization mask is empty. Lane grouping, final states, truncated-input checks
and exact output lengths are preserved. **All 168 encoded streams are byte-identical** to
`candidate-leaf-first-root` in both tiers; this iteration has no format changes.

The 8,064-sample paired run measures encode **1.0022x / 0.9990x**
and decode **1.0020x / 1.0155x** against that predecessor (v3 / v4).
The complete 20 ms report retains its MR PH v4 encode row at 0.798x: two samples were slow,
while the third returned to the preceding level. Three longer 80 ms repetitions measure
1.001x on that case, and independent fixed-work counters measure
1.010x; no row in the 24-case longer recheck is over 5% slower.
The original result remains in the aggregate. Three fixed-work counter repetitions measure IsRefresh OP-PH decode
**1.163x / 1.421x** in cycles,
and **1.667x / 0.912x**
in instructions. Mozilla PHA decode measures
**1.013x / 1.003x** in cycles.
Counters, eight before/after flamegraphs and disassemblies are `aligned-streams-*`.
The v3 leaf dispatcher drops from eight to four static PSHUFB instructions and has no
AVX-512 instructions. V3 binary expansion executes 1.67x fewer instructions; v4 uses about
9.7% more instructions while its aligned stores reduce cycles.

A separate indirect-call kernel probe checks 48 length/buffer/alignment combinations per
tier. With eight rotating 32 KiB buffers, v3 measures 1.44–1.46x at all four offsets; v4
measures 1.43–1.45x at offsets 16/32/48 and 1.00x when already cache-line aligned. Short
expansions can be slower: v3 32–128-byte cases measure 0.74–0.94x; v4 128-byte rotating
cases measure 0.76–0.87x. These are isolated indirect-call timings, separate from the complete
decode result. A length-based choice of the preceding small loop is the next experiment.
Raw data is `aligned-streams-rotating-kernels.tsv`.

Profiles of the preceding candidate put vector/vector merges at 54.9–76.5% of Chinese/wiki
decode time. An untimed bitmap census rejects caching shuffle controls: a recent-four cache
would hit only about 0.1–0.4% there. Two-/four-gather AVX2 rANS prototypes and paired AVX-512
state groups pass their tests but produce little whole-corpus gain. The original state-group
loop with the empty-mask skip is retained. A simple AVX2 alignment peel without the explicit
bulk loop lost about 20% on IsRefresh; additional vector tails alone and vector/vector peels
did not provide a useful overall gain. Raw data and snapshots remain in
`decode-alignment-screen*`, `prefix-align512-screen*`, `cst8-screen*`, `rans-pair-screen*`,
`rans-avx2-screen*`, `cst-rans-refine*` and `merge-mask-census*`.

Validation passes **113 std / 110 no_std tests**, four doctests, both Clippy configurations,
full ASAN, MSRV 1.91, documentation, workspace, viewer and 672 cross-version reads. New scalar
oracles cover all 64 output byte offsets, vector/tail boundaries, four rANS table shapes,
both XOR masks, lane states and truncated word prefixes. Four targeted tests pass under
MSAN with an instrumented standard library, across Native, minimum-v4 and AVX2 dispatch.
The full MSAN-suite limitation documented above still applies. All 168 ASAN release corpus
fixtures round-trip and match measured native-v4 hashes and sizes. Root Rust sources match
the frozen measured candidate. The same 24 open PR heads were rechecked; their pinned local
results remain unscaled, with fresh control drift recorded separately. The broad 4x target
remains unmet.

### SIMD classification of histogram probes

The stratified sampler's initial octant probe now collects up to five distinct symbols and
counts equal adjacent eight-byte words with AVX2 or baseline AVX-512 comparisons. It skips
scalar histogram updates that the complete SIMD sampler would discard. A fifth symbol is
enough to select the wide histogram path. If this CPU would instead need a scalar full-sample
histogram, probing returns early and the preceding scalar probe builds those counts once.
If the complete sample finds symbols absent from a narrow probe, its existing fallback
reconstructs the deferred probe counts before counting the remaining slices.

The scalar fallback also aggregates repeated eight-byte words and four-byte patterns into
fewer counter updates. The initial alphabet, repeated-word guard statistic, all sample
offsets and counts, scaling, unseen-byte checks and tree-gain guard are preserved. **All 168
streams are byte-identical** to `candidate-aligned-streams` in both tiers. This iteration adds
no fields, markers, padding, version or wire-interpretation changes and no size growth.

The 8,064-sample paired candidate/control/goal/develop run measures encode
**1.0147x / 1.0254x** and decode
**1.0060x / 0.9994x** over that predecessor (v3 / v4).
The full per-case report, including every slowdown over 5%, is
`simd-sampling-final-phase-summary.json`. Three fixed-work repetitions measure MobilePhoneModel
PH encode cycle gains of **1.176x / 1.035x**,
and AdvEngineID **1.042x / 1.113x**.
Mobile instruction ratios are 1.039x / 1.025x.
CounterID OP-PH cycle ratios are 1.103x / 1.126x.
Counters, eight before/after flamegraphs and disassemblies are `simd-sampling-*`.

The initial 168-case prototype comparison measured encode 1.0140x / 1.0222x and decode
1.0070x / 1.0021x for the selective version. A Mozilla PH v4 encode row at 0.814x did not
repeat: longer 100 ms samples measured 1.013x and three fixed-work counter repetitions
1.014x. JPEG PHA measured 1.020x in that recheck and 1.020x in counters, while its PHA-Exact
row measured 0.931x. Those raw results remain in `sample-simd-full*`, `sample-simd-recheck*`
and `sample-probe-recheck-counters*`; they are separate from the final polished candidate.
Simpler probe-only and repeated-word variants remain alongside it for comparison.

Length-based short/bulk binary-expansion kernels at thresholds 512 and 1024 were neutral
across all 168 decode cases and were rejected. A separate AVX-512 bitmap-byte cursor and
native word-compression stores were neutral in the 60-case screen. Word-expansion loads
reduced v4 decode to 0.9872x, including 6–7% losses on AdvEngineID and Calgary PHA cases, so
the existing rANS load/expand sequence stays. Each experiment passed its 113-test suite;
the new sample-probe variants passed 114. Their raw data remains in `cst-hybrid-screen*`,
`cst-rans-word-screen*`, `sample-repeats-screen*`, `sample-simd-screen*` and `sample-simd-full*`.

Validation passes **114 std / 111 no_std tests**, four doctests, both Clippy configurations,
full ASAN, MSRV 1.91, documentation, workspace, viewer and 672 cross-version reads. Six
targeted tests pass under MSAN with an instrumented standard library, across Native,
minimum-v4 and AVX2 dispatch. The new scalar oracle checks repeated-word counts and distinct
probe symbols for alphabets 1/2/4/5/8/256, high byte values, runs and unaligned sample offsets;
the existing independent complete-sampling reference checks both writer/public guard policies.
The full MSAN-suite scatter limitation documented above still applies. All 168 ASAN release
corpus fixtures round-trip and match measured native-v4 hashes and sizes. The 42 root Rust
files match the frozen measured snapshot. The same 24 open PR heads were rechecked; their
local rows remain unscaled, with fresh control drift recorded separately. The broad 4x
target remains unmet.

### Further SIMD experiments and the narrow-sampling size check

Before the final leaf/boolean optimization below, production Rust remained
`candidate-simd-sampling`: all 42 files matched its validated source hash. Its current/control
rows were refreshed from that phase's paired run,
and #82 at `172d138f` was added with full byte and extra-API results. Historical PR rows
remain unscaled. `narrow-research-final-audit.json` records the source, current inventory,
aggregate counts and fresh control drift. A branch-name refresh observes 102 remote branches;
that phase's local performance table covered all 24 then-open PR heads.

A writer-only quarter sample was initially positive across repeated full-corpus runs. It
retained all eight initial octant windows, selected every fourth original 192-byte window,
and included the original final window. The public sampler, full unseen-symbol scan and
tree-gain guard were preserved. In the 8,064-sample paired run, encode measured
1.0059x / 1.0065x and decode
1.0003x / 1.0001x (v3 / v4), with all 168 streams identical.
Fixed-work cycle gains include AdvEngineID 1.042x / 1.063x, CounterID OP-PH 1.051x / 1.021x,
and IsRefresh 1.084x / 1.097x. Counters, eight before/after flamegraphs and disassembly are
`narrow-sampling-*`. These are measurements of a rejected candidate, not an adopted change.

A separate changing-distribution check rejects it: three-symbol data with a different
frequency mix between selected windows grows from **4,510 to 7,866 bytes (+74.4%)** for
32 KiB PH, and **17,214 to 32,110 (+86.5%)** for 128 KiB PH. The full unseen scan guarantees
alphabet coverage, not representative frequencies. This violates the small size-growth
constraint despite ordinary-corpus identity. The complete writer sample is retained.
`scripts/check-x86-narrow-size.py` generates the fixtures and checks six modes on both tiers:

```bash
python3 scripts/check-x86-narrow-size.py --after candidate-boolean-leaf64 --result boolean-leaf64-narrow-size
python3 scripts/check-x86-narrow-size.py --after candidate-narrow-sampling-indexed --result narrow-size-rejected
```

The first command passes 36 round trips with zero growth. The second deliberately exits 1:
four cases exceed the default 1% limit, with maximum growth 86.534%. Reports are
`boolean-leaf64-narrow-size.json` and `narrow-size-rejected.json`. Future sampling-policy experiments
must run this check in addition to the ordinary corpus. Exact small-alphabet counting was
then investigated in the experiments below.

An iterator rewrite of the selected-offset copy also caused roughly 8–11% losses in several
wider-alphabet v3 cases. Restoring the indexed loop recovered the winning prototype's
normalized sampler instruction sequence in both tiers: 3,345 bytes for v3 and 3,653 for v4,
versus 3,390 / 3,693 for the iterator version. The slower build's partial data is preserved
as `narrow-sampling-iterator-*`; `narrow-sampling-loop-assembly.json` records the audit.
Half-sized and nine-window samples did not improve on the quarter sample across both tiers.
Computing selected offsets with a variable-stride loop also lost up to about 10% on wider v3
alphabets. None of these sampling changes is retained. Raw data is `narrow-sampling-full*`,
`narrow-flat-full*` and `narrow-direct-full*`. Widening the early Flat(8) shortcut to more than
128 active symbols changed no corpus streams and provided no useful gain over the existing
full-alphabet shortcut.

Other instruction-level alternatives were measured and rejected. Unconditional leaf stores
and memory `VPCOMPRESSB` stores regress; guarded register compression and full stores remain.
AVX2 saturating-add/PSHUFB membership, native GFNI three-symbol classification, 128-entry
VBMI tables and four-vector unseen-scan batches passed their scalar oracles but provided
little whole-corpus gain. Direct three-symbol parent/child bitmaps using `PEXT` also failed
to improve both tiers. Raw results are `leaf-stores-screen*`, `unseen-*` and
`three-bitmaps-*`.

An untimed decode census found both children flat in only 2.8% of vector/vector bytes, but a
flat left child in about 95% of Chinese PH/PHA merge bytes and 74–76% of wiki bytes. Two
native fusion prototypes preserve the wire and pass 114 tests, yet lose performance:
a two-row register cache gives v4 decode 0.8771x geometrically; an optimized 512-symbol rolling
buffer gives 0.9079x. Chinese/wiki losses reach about 17–33%. The existing separate flat
decoder and vector/vector merge stay. Evidence is `flat-flat-census*`, `flat-vec-full*` and
`flat-cache-full*`; repeating these designs without a new reason is unlikely to help.

The rejected quarter candidate passes 115 std / 112 no_std tests, four doctests, both Clippy
configurations, full ASAN, MSRV 1.91, documentation, workspace, viewer, 672 cross-version
reads and 168 ASAN release corpus/native-hash comparisons. Its added sampling oracle covers
two-/three-/four-symbol probes followed by new symbols in later selected windows and the
final window, with poisoned counters and both segment sizes. Seven targeted tests pass under
MSAN with an instrumented standard library across Native, minimum-v4 and AVX2 dispatch.
The existing full-suite MSAN scatter limitation still applies. These correctness passes do
not override the size failure. The rejected sampling/fusion experiments add no retained production,
wire or writer-policy change. The following iteration adopts separately measured exact counting and leaf changes.

### Exact boolean histograms and 64-byte AVX2 leaf compaction

The retained `candidate-boolean-leaf64` adds three changes to `candidate-simd-sampling`:

- For writer segments of at least 32 KiB containing only zero and one, an exact SIMD pass
  replaces sampled histogram construction. Eight short octant windows cheaply reject other
  distributions; success still validates every byte. AVX2 uses `VPTEST` plus `VPSADBW`, and
  baseline AVX-512 uses unsigned comparison masks plus `VPSADBW`. The sum is the exact number
  of ones. Public histogram constructors, the sampling API and all other sampling paths stay
  unchanged.
- The AVX2 leaf-child loop processes 64 bytes with two YMM loads and one parent-bitmap word.
  Each 32-byte child mask keeps its own empty-mask guard and the existing direct prefix
  shuffles. The original 32-byte and scalar tails remain.
- Both AVX2 and AVX-512 derive the parent right count from the final compacted-child length,
  eliminating redundant population counts. The AVX-512 tail now contributes to that length.
  Register `VPCOMPRESSB` followed by a full store remains faster than the measured memory
  compress-store alternatives on this machine.

The final **14,112-sample** paired run measures encode **1.0276x / 1.0100x** and decode
**1.0009x / 1.0027x** over the predecessor (v3 / v4), with no case over 5% slower. All 168
ordinary corpus streams match exactly. Another **288** zero/one fixtures spanning 32/128/512
KiB, eight distributions, six modes and both tiers match the predecessor's bytes and round
trip. All **36** changing-distribution checks pass with zero growth. This iteration adds no
fields, markers, padding, version or wire-interpretation changes. Maximum measured growth
since goal-start stays **0.6059%**, and 101 of 168 goal-start streams remain byte-identical.
All inherited format differences are listed in `FORMAT.md`.

There are **108 fixed-work counter records** and **16 before/after flamegraphs** for AdvEngineID,
MobilePhoneModel, IsRefresh and OS, with counters also covering CounterID, Chinese, Mozilla,
SearchEngineID and a decode control. Three-repetition cycle speedups include:

| Encode case | v3 cycles | v4 cycles | v3 instructions | v4 instructions |
|---|---:|---:|---:|---:|
| AdvEngineID PH | 1.262x | 1.008x | 1.163x | 1.041x |
| MobilePhoneModel PH | 1.050x | 0.997x | 1.087x | 1.025x |
| CounterID OP-PH | 1.065x | 1.027x | 1.107x | 1.130x |
| IsRefresh PH | 1.293x | 1.248x | 1.583x | 1.509x |
| OS PH | 1.019x | 1.026x | 1.059x | 1.006x |

AdvEngineID v3 has 11.66x fewer branch misses. Assembly confirms the AVX2 bulk loop reduces
population counts per 64 bytes from ten to eight and contains no ZMM/opmask instructions
in the v3 build. Both boolean counters use `VPSADBW`. The native AVX-512 leaf functions shrink
from 666/737 to 623/669 bytes. Evidence is `boolean-leaf64-counters.json`,
`boolean-leaf64-assembly-audit.json`, the disassemblies and `boolean-leaf64-*.svg`.

More general exact two-/three-/four-symbol counters were rejected after full 168-case runs.
Variants using POPCNT, SAD, 1 KiB verification batches, adaptive symbol discovery and native-only
specialization did not consistently improve both tiers. Some wider-alphabet v3 cases slowed
even though they never entered the new counter. A fixed-work OS OP-PH comparison measured
unchanged instructions/branches but about five times as many branch misses, demonstrating
sensitivity to code layout. Histogram strides 273/275/279 also failed to improve on 272.
Raw results are `exact-*-full*`, `exact-layout-counters*` and `hist-strides-full*`. The simpler
zero/one shortcut combined with the new leaf loop avoids these regressions in the final run.

Validation passes **115 std / 112 no_std tests**, four doctests, both all-target Clippy
configurations, full ASAN, MSRV 1.91 std/no_std, documentation with warnings denied, workspace,
viewer and formatting. Seven targeted MSAN tests pass with an instrumented standard library
across Native, minimum-v4 and AVX2 dispatch. The new scalar oracle covers zero/one counts,
invalid bytes, unaligned slices, poisoned surrounding bytes and vector/1 KiB/segment boundaries.
The existing independent leaf oracle covers child order, parent masks and counts. Full-suite
MSAN is not claimed: the previously reproduced AVX-512 scatter shadow-write limitation remains.
All **672** goal-start cross-version reads pass; all **168** ASAN release corpus encodes/decodes
match measured native-v4 hashes and sizes. The **42** root Rust files exactly match the frozen
measured snapshot, recorded in `boolean-leaf64-final-audit.json`.

The broad **4x target remains unmet**. Current geometric speedups since that effort began are
1.764x encode / 1.326x decode on v3 and 1.692x / 1.073x on v4 with host extensions.

### Exact arbitrary-constant histograms

The retained `candidate-constant-histogram` extends the exact zero/one shortcut to segments
containing one repeated byte above one. The writer first checks eight word-sized windows,
then validates the complete segment with four-vector XOR/OR reductions. AVX2 uses `VPTEST`;
the baseline AVX-512 kernel also needs no optional VBMI extension. Successful validation
sets the sole symbol's exact count to the segment length. A failed probe or validation
keeps the previous histogram path. The shortcut is limited to flat-enabled x86 writer
segments of at least 32 KiB; public histogram constructors remain unchanged.

The final **10,080-sample** paired run over all 168 cases measures encode
**1.0040x / 1.0052x** and decode **0.9984x / 0.9996x** over `candidate-boolean-leaf64`
(v3 / v4), with no case over 5% slower. The earlier full-corpus prototype measured
1.0057x / 1.0032x encode and improves CounterID's six encode modes by 11–12% on v3 and
8.6–9.3% on v4. Checking only the first/last words provides a weaker whole-corpus result
and is rejected. Raw data is `constant-full*`; final data is `constant-histogram-final*`.

All **168** corpus streams and **720** additional fixtures match the predecessor byte for
byte and round trip. The latter compare actual encoded buffers, covering 32/128/512 KiB
constant symbols 2/21/128/255, one differing byte in the middle or an unsampled late gap,
and the earlier eight zero/one distributions, in six modes on both tiers. The **36**
changing-distribution size checks also show zero growth. This iteration adds no fields,
markers, padding, version or wire-interpretation changes. Exact counts can remove the
sampling overfit margin on a constant segment; these tested output identities do not claim
universal writer byte identity. Maximum measured growth since goal-start remains **0.6059%**.

Three fixed-work counter repetitions measure CounterID OP-PH encode cycle gains of
**1.125x / 1.087x**, instruction ratios **1.212x / 1.237x**, and branch ratios
**1.313x / 1.288x**. The unchanged OS OP-PH path measures 1.010x / 0.986x cycles with
essentially identical instructions. Chinese/wiki decode instructions are also unchanged;
cycle ratios are 0.993x/0.991x on v3 and 1.000x/1.003x on v4. The **60** counter records,
**12** before/after flamegraphs and disassemblies are `constant-histogram-*`. The v3 constant
wrapper and bulk equality kernel are 387 and 205 bytes; neither contains ZMM/opmask
instructions. `constant-histogram-assembly-audit.json` records both tiers.

Four separate vector/vector decoder changes were measured and rejected. Hoisting two child
bounds into one conservative bulk prefix yields decode **0.9923x / 0.9989x**. Independent
AVX-512 zero-masked expansions plus OR yield **0.9852x** on v4; assembly confirms the extra
ORs remained. Their combination yields **0.9926x / 0.9913x**. Outlining the bounded bulk loop
into a five-argument helper yields **0.9964x / 1.0019x**. All four pass 115 tests and preserve
all 168 streams, but none consistently improves both tiers. Evidence is `merge-limit-full*`,
`merge-outlined-full*` and `merge-limit-asm-audit.json`. Every complete research variant is
also compared with all 19 locally measured PR heads in `constant-merge-research-vs-current-prs.json`;
those historical PR rows remain unscaled and are not contemporaneously paired trials.

An untimed census reconstructs the tree from public DFS ranks/code lengths and uses actual
non-raw block histograms. At a modeled bit-excess budget of 0.1/0.2/0.5/1% of container size,
non-overlapping power-of-two flattening candidates remove only **0.94/1.69/2.91/3.96%** of
logical binary merge-byte work across the corpus. Chinese PH/PHA has no candidate; Chinese
Auto removes 1.47%, wiki PH/PHA 0.79%, and wiki Auto none at 0.5%. Chinese OP is a possible
target at 25.6%. This is an optimistic work estimate: existing fused merges and lost rANS
savings are not modeled, so it proves neither speedup nor encoded-size bounds. The census
limits the case for a broad writer rewrite. Evidence is `flat-budget-census.rs/.tsv/.json`.

Validation passes **116 std / 113 no_std tests**, four doctests, both all-target Clippy
configurations, full ASAN, MSRV 1.91 std/no_std, documentation, workspace, viewer and formatting.
Eight targeted MSAN tests pass with an instrumented standard library across Native,
minimum-v4 and AVX2 dispatch. The new scalar oracle covers unaligned constant slices,
vector/segment boundaries, poisoned surroundings and differing first/middle/last bytes.
The previously reproduced full-suite AVX-512 scatter MSAN limitation remains; no full MSAN
pass is claimed. All **672** goal-start cross-version reads pass; all **168** ASAN release
corpus results match native-v4 hashes and sizes. The **42** root Rust files exactly match
the measured snapshot, SHA-256 `e6c9674dafce9651f8911f537661b66978f77baecc17422ee63c6189a15953ed`.

The broad **4x target remains unmet**. Current geometric gains since goal-start are
**1.771x encode / 1.324x decode** on v3 and **1.698x / 1.072x** on v4 with host extensions.

### Writer flat budgets and a wide-alphabet size guard

The census led to three writer-only OP prototypes that replace non-overlapping power-of-two
subtrees with existing `Flat` nodes. A greedy extra-bit/removed-work score stays within
0.1/0.2/0.5% of the original weighted-bit cost. Rebuilding through the existing raw-tree arena
preserves DFS symbol order and the depth limit; public histogram constructors stay exact,
and all segment decisions use the resulting code lengths. All three pass **117 tests**,
including independent cost/order/depth/serialization checks and a non-vacuous four-symbol
flattening case. Their full **8,064-sample** run gives:

| Modeled bit budget | v3 encode | v3 decode | v4 encode | v4 decode | Maximum corpus growth |
|---|---:|---:|---:|---:|---:|
| 0.1% | 1.000x | 1.004x | 0.990x | 1.007x | 0.258% |
| 0.2% | 1.003x | 1.009x | 0.992x | 1.010x | 0.258% |
| 0.5% | 1.007x | 1.014x | 0.994x | 1.015x | 0.802% |

**All three are rejected.** A wide-frequency stress hides a different frequency mix outside
all original sample windows. Every symbol remains visible to the full unseen scan, yet a
512 KiB OP-PHA container grows from **111,893 to 393,367 bytes (+251.6%)**. Even the 0.1%
modeled budget fails. Sampling-based weighted costs do not bound actual byte growth, and PHA
also loses bitmap compression when a subtree becomes flat. Ordinary-corpus size checks and
all 36 narrow-alphabet checks missed this failure.

`scripts/check-x86-flat-size.py` preserves nine 32/128/512 KiB fixtures with 64 symbols and
checks both OP modes and x86 tiers (36 round trips per candidate). These commands pass with
zero growth and deliberately fail with 251.6% growth, respectively:

```bash
python3 scripts/check-x86-flat-size.py --before candidate-constant-histogram --after candidate-cpuid-layout --result cpuid-layout-flat-size
python3 scripts/check-x86-flat-size.py --after probe-op-flat-budget1 --result flat-size-rejected
```

Thirty of 36 rejected-prototype cases exceed 1%. `flat-wide-size.json` records all three
candidates (108 comparisons); `flat-size-retained.json` / `flat-size-rejected.json` and
`op-flat-budget-full*` preserve the evidence. No flattening writer policy is retained.

### Profile-guided compilation and compiler controls

Rust 1.100.0 uses LLVM 23.1.5; the installed LLVM 15 profile merger rejects its raw profile
format. The matching official LLVM-tools archive was downloaded into `/tmp` and verified
against the pinned Rust manifest (SHA-256
`2c84cada1aef73339b1a2d101a35cd78d71072c8f6a3921bf1abb852c3f42ad3`).
The matching merger passes a generated-profile smoke check. No system toolchain is replaced.

Training uses the last 512 KiB of eight files whose timed inputs are their first 512 KiB,
plus seven synthetic distributions. The ranges are disjoint, and the other 20 input files
are entirely held out. Profiles are merged separately for v3/v4. The PGO build retains
release's 16 codegen units; a separate Thin-LTO/one-codegen-unit control measures that combined
configuration. The full **6,048-sample** comparison with `candidate-constant-histogram` gives:

| Build | v3 encode | v3 decode | v4 encode | v4 decode |
|---|---:|---:|---:|---:|
| PGO, all 168 cases | 1.0324x | 1.0155x | 1.0158x | 1.0210x |
| PGO, 120 cases from entirely held-out files | 1.0267x | 1.0182x | 1.0151x | 1.0219x |
| Thin LTO + one codegen unit, all cases | 1.0148x | 1.0117x | 1.0011x | 1.0056x |

These compiler settings are not enabled by default. PGO v4 DNA PH/OP-PH decode falls to
0.919x / 0.912x, with several PHA cases around 0.948–0.952x. Thin LTO slows v3 AdvEngineID
PH/OP-PH encode to about 0.876x and v4 Chinese OP-PHA to 0.908x. All 168 streams still match
exactly. A public-API oracle linked against the actual profile-use library checks **46,080**
unaligned/vector-tail round trips and truncated containers per tier/build, for **184,320**
checks across baseline/PGO and both tiers. The four encoded-corpus hashes agree.

The exact driver, training ranges/hashes, build flags and profiles are preserved as
`pgo-study.py`, `pgo-training-manifest.json`, `pgo-build-metadata.json` and `pgo-profiles/` under
`target/x86-prs/`; results are `pgo-layout-full*`, `pgo-heldout-summary.json`,
`thin-lto-heldout-summary.json` and `pgo-public-oracle.json`. They describe the preceding
source snapshot; the retained source change below requires retraining before combining PGO.

### Inlined cached feature checks and cold initialization

The retained `candidate-cpuid-layout` adds three attributes in `src/simd/x86.rs`:
`#[inline]` on the cached `no_std` feature read, and `#[cold]` / `#[inline(never)]` on its
first-use detector. Callers can test the flag bits they need without constructing the full
feature struct at an out-of-line call. CPU detection, cache ordering, kernel dispatch and
public APIs are unchanged. The `std` feature implementation is unchanged too.

The final **10,080-sample** paired run measures encode **1.0053x / 1.0116x** and decode
**1.0130x / 1.0111x** (v3 / v4). One v4 Sao OP-PH decode row is **0.9495x**. Longer 100 ms
samples measure **0.9586x**, and three fixed-work counter repetitions **0.9632x**. It uses
1.059x fewer instructions but has about **1.93x more branch misses**. This localized slowdown
is retained alongside the overall gains; raw results remain in `cpuid-layout-final*` and
`cpuid-sao-recheck*`.

Three source variants were tested across all cases: inlining alone, inlining with cold
initialization, and those hints with compile-time known ISA flags. The retained cold variant
has the best v4 means with the smallest source change. All variants preserve all 168 streams.
The prototype-only results are `cpuid-layout-full*` and `cpuid-{inline,cold,compiled}-phase-summary.json`.
Every complete prototype in this iteration is compared against all 19 locally measured open
PR heads in `flat-pgo-cpuid-research-vs-current-prs.json`; historical PR samples remain unscaled.

There are **72 fixed-work counter records**, **16 before/after flamegraphs**, and six separate
Sao recheck counter records. Selected cycle/instruction speedups are:

| Case | v3 cycles | v4 cycles | v3 instructions | v4 instructions |
|---|---:|---:|---:|---:|
| AdvEngineID PH encode | 1.006x | 1.008x | 1.009x | 1.013x |
| Title OP-PH encode | 1.013x | 1.013x | 1.021x | 1.028x |
| Chinese Auto decode | 1.014x | 1.018x | 1.020x | 1.039x |
| Wiki PHA decode | 1.013x | 1.007x | 1.017x | 1.034x |
| Mozilla PHA decode | 1.007x | 1.013x | 1.018x | 1.032x |

Assembly shows the old 683-byte cached-feature function is inlined into its callers, while
the 506-byte detector remains separate. Selected v3 cache/merge/partition functions contain
no ZMM/opmask instructions. Evidence is `cpuid-layout-assembly-audit.json`, disassemblies,
`cpuid-layout-counters.json` and `cpuid-layout-*.svg`.

Validation passes **116 std / 113 no_std tests**, four doctests, both all-target Clippy
configurations, full ASAN in both feature configurations, MSRV 1.91 std/no_std, documentation,
workspace, viewer and formatting. Eight targeted MSAN tests pass with `std` across Native,
minimum-v4 and AVX2 dispatch; seven pass with `no_std` and native dispatch, using an instrumented
standard library. The rANS oracle is std-only and is not counted as a no_std test. The known
full-suite AVX-512 scatter MSAN limitation remains; no full MSAN pass is claimed.

All **672** goal-start cross-version reads pass. All **168** ASAN release corpus encodes/decodes
match measured native-v4 hashes and sizes. The **720** constant/boolean fixtures match actual
encoded buffers exactly; **72** narrow/wide frequency-change size checks show zero growth.
No format field, marker, padding, version or wire interpretation changes. The **42 library
Rust source files** match the frozen measured snapshot, SHA-256
`e3002a987dba17d9de5873cd2f91e90a299a1cd88b15c0615d573bb9fe2b3598`.

The broad **4x target remains unmet**. Since goal-start, the retained build measures
**1.783x encode / 1.342x decode** on v3 and **1.719x / 1.084x** on v4 with host extensions.


### Wide-alphabet exact slot DP and SIMD transitions

MR OP encode spent 45.0% / 47.5% of sampled cycles in the gathered height-limited interval
solver (v3 / v4). An untimed census found no bounded-planner state/hash exhaustion on the
28-file corpus. MR's rejected bounded choices exceeded the existing 2% cost allowance;
retaining completed choices after a later search-budget failure therefore gave no corpus gain.
Forced-inline feature-cache variants and a std atomic-bitset cache were neutral too.
The std cache was compared with a matched std control and is not retained.

The retained change broadens the exact alphabetic slot DP after the unconstrained optimum
exceeds the height limit. The tight `n>=32, C<=2n` path keeps its scalar recurrence. A new
`n>=128, C<=9n` path uses scalar u64/u128 costs or contiguous SIMD u32 updates. AVX2 updates
width-2 intervals; baseline AVX-512 F/BW/VL updates widths 2, 4 and 8. For AVX2 u32 costs,
`C<=6n` or `n>=224` avoids the slower smaller-alphabet region. Unsigned strict comparisons,
reachable-state markers, alphabetic alignment and scalar tails retain the exact objective
and tie choices. Public constructors remain exact; the writer's cost allowance is unchanged.

Blind `C<=16n/32n` expansion made some public histogram constructors 2–5x slower. Testing all
feasible depths led to the measured dispatch above. Three SIMD transition cutoffs favor
width 2 on AVX2 and widths 2/4/8 on AVX-512; using more vector transitions is not always faster.
The 192-case public constructor suite per tier measures **1.272x / 1.337x** overall.
Seven small/tight constructor cases are still 5–8% slower in 100 ms rechecks. Those execute
the preceding solver; their cause remains unproven. Both raw and longer results are preserved
in `wide-op-slots-public-performance.json`, `wide-op-slots-public-summary.json` and
`wide-op-slots-public-recheck.json`.

The final **10,080-sample**, five-version byte comparison gives these gains over the preceding
`candidate-cpuid-layout`:

| Workload | v3 | v4 with host extensions |
|---|---:|---:|
| All 168 encode cases | 1.0066x | 1.0044x |
| All 168 decode cases | 1.0032x | 0.9988x |
| MR OP-PH encode | 1.3211x | 1.7214x |
| MR OP-PHA encode | 1.3109x | 1.7125x |

The raw v4 CSV Auto encode row is **0.7904x**: two of three samples were slower. Nine alternating
100 ms repetitions give **0.9981x**, and five fixed-work counter repetitions give **0.9996x**
for cycles and **1.0001x** for instructions. Sporadic long samples occur in both versions.
The original row is retained, without rescaling or substitution; the precise cause remains
unproven. Evidence is `wide-op-slots-csv-recheck*`.

There are **72 fixed-work counter records** and **eight before/after flamegraphs**. MR OP-PH
uses **1.252x / 1.590x fewer cycles**, with **2.80x / 2.01x fewer branch misses**. V3 executes
about 7.5% more instructions; v4 executes about 14% fewer. Disassembly shows contiguous loads,
AVX2 masked cost stores and trace-byte blends, or AVX-512 masked cost/trace-byte stores, without
gather/scatter in the new kernel. The selected v3 function contains no ZMM/opmask instructions.
The planner's self share falls to 35.3% / 29.5%; histogram sampling and Garsia-Wachs become
larger remaining shares. Results are `wide-op-slots-counters.json`, `wide-op-slots-*.svg`,
`wide-op-slots-assembly-audit.json`, assembly indexes and disassemblies.

Validation passes **117 std / 114 no_std tests**, four doctests, both all-target Clippy
configurations, full ASAN in both feature configurations, MSRV 1.91 std/no_std, docs,
workspace, viewer and formatting. **19 targeted MSAN tests** pass (10 std / 9 no_std), including
the new scalar/SIMD cubic oracle and public dispatch-boundary cost tests. Std exercises Native,
minimum-v4 and AVX2. The previously reproduced full-suite AVX-512 scatter shadow-marking
limitation remains; no full MSAN pass is claimed.

All **168 ordinary streams**, **720 constant/boolean fixtures**, **2,208 established histogram
trees**, and **10,800 wider histogram trees** match the preceding bytes exactly. The wider
corpus covers every alphabet width 32–256, eight distributions, tight/one-wider/11-bit limits,
three cost widths and both flat settings, checking the weighted optimum too. All **672**
goal-start cross-reads and **168** ASAN native-hash round trips pass; **72** changing-distribution
fixtures show zero growth. No new fields, markers, padding, version or wire interpretation.

All 14 default-feature research/candidate variants are compared with the same 19 locally
measured open PR heads on their common cases in `cache-slot-research-vs-current-prs.json`.
Slot screening has 56 OP cases; full batches have 168. These comparisons retain historical PR
samples unscaled and are not contemporaneous paired PR runs. Std-only cache experiments were
rejected against their matched std control rather than mixed into the default-feature PR table.
The generic build tools now honor feature metadata and the summarizer accepts a selected
inventory, so future std PR comparisons can be matched explicitly.

The **42 library source files** match the frozen measured snapshot, SHA-256
`0ecfb62fc775c6d47d29be315d1aadc45da2f9de51ebb30e84010f4b994da57a`.
`wide-op-slots-final-audit.json` records source, tests, size checks and comparison provenance.
The broad **4x target remains unmet**. Since goal-start, the retained build measures
**1.793x encode / 1.345x decode** on v3 and **1.724x / 1.082x** on v4 with host extensions.


### Paired RawQuad merges and smaller x86 scratch buffers

Sixteen fresh decode profiles of the preceding wide-slot source put two-vector merges at
56–77% of English/Wiki/Chinese decode, and RawQuad merging at **89% / 85%** of DNA PH decode
(v3 / native v4). The native RawQuad kernel now selects separate loops for no vector child
or one vector child. In the latter case, only three leaf constants matter: expansion overwrites
the vector positions, so two blends construct the constants. It prepares two 64-output groups
before storing either. AVX2 similarly prepares two 32-output groups. Every paired loop bounds
both bitmap reads and worst-case child loads; all loads precede potentially overlapping stores.
The existing short and clamped tail loops remain.

The native specialization alone improves DNA PH decode about 1.40x; using two constant blends
reaches 1.46x; pairing groups reaches about 1.60x before reducing scratch. Two AVX2 groups give
about 1.09x. Four AVX2 groups are slower overall and regress Calgary OP-PHA to 0.934x, so they
are rejected. An AVX2 two-blend experiment loses about 3% on DNA PH. General five-leaf PDEP
fusion passes the existing tests and preserves streams, but measures 0.995x / 0.987x full-suite
decode with several OP losses of 5–12%; none of that fusion code is retained. The compiled DNA
trees also show that the first segment includes a larger rare-symbol subtree.

The x86 decoder's trailing symbol guard is now `min(block_len,256)`, covering its largest SIMD
batch. Each half retains its 64-byte merge slack and 512-byte page-shift headroom. Actual source
capacities still guard full loads and clamp tails. Other architectures keep the full-block guard.
The first allocation prototype exposed a separate predicate requirement in eleven existing
tests: spine evaluation needs two full byte buffers. The retained code reserves those explicitly,
independently of decoding's shorter slack. After that fix, all three 128/256/512-byte guard
experiments pass std/no_std tests and preserve all streams. The 256-byte choice covers the
largest x86 batch, with geometric decode gains of 1.010x / 1.016x over the native-specialized
control. The rejected initial failure log is `decode-guard128-pre-spine-failure.log`.

Public `DecodeWorkspace::for_tree` measurements at 32,768 values show:

| Symbol workspace | Before | Retained | Initialized bytes saved |
|---|---:|---:|---:|
| One half | 66,112 | 33,600 | 32,512 |
| Two halves | 99,456 | 66,944 | 32,512 |

`quad-pipeline-memory.json` contains 24 measurements, including small blocks that keep their
preceding allocation size. The byte decode path avoids zeroing the removed guard on each fresh
workspace; reused workspaces retain their usual growth behavior.

The final **10,080-sample**, five-version byte comparison gives these gains over
`candidate-wide-op-slots`:

| Workload | v3 | v4 with host extensions |
|---|---:|---:|
| All 168 encode cases | 0.9976x | 1.0006x |
| All 168 decode cases | 1.0139x | 1.0323x |
| DNA PH decode | 1.1014x | 1.6404x |
| DNA PHA decode | 1.0838x | 1.3956x |
| DNA OP-PH decode | 1.1031x | 1.3304x |

No ordinary byte case is more than 5% slower in this paired run. V3 encode is about 0.24%
slower geometrically. The auxiliary native-v4 `uniform31 op-pha` integer row is **0.9043x**
in the raw short run. Nine alternating 100 ms samples give **0.9738x**; five fixed-work counter
repetitions give **1.0061x** for cycles and **0.9999x** for instructions. Branch misses are
about **2.51x higher**. Long samples occur in both versions, and the precise cause is unproven.
This remaining integer tradeoff is retained and documented; the original row is not replaced
or rescaled. Evidence is `quad-pipeline-int-recheck*`.

There are **72 fixed-work counter records** and **twelve before/after flamegraphs**. DNA PH
cycle speedups are **1.105x / 1.630x**, instruction speedups **1.190x / 1.760x**, and branch
count speedups **1.744x / 7.526x**. Branch misses are about 20% higher on v3 and 2% higher on v4;
the lower instruction and branch totals still win. Wiki cycle gains are 1.010x / 1.019x and
Mozilla 1.015x / 1.023x. Disassembly confirms paired AVX2 shuffle groups and native masked byte
expansion/stores, with no ZMM/opmask instructions in the selected v3 kernels. The native kernel
uses the existing VBMI2 feature gate; the minimum-v4 test cap exercises AVX2. Counter, assembly
and flamegraph artifacts are `quad-pipeline-counters.json`, `quad-pipeline-*.svg`, assembly
indexes and `quad-pipeline-assembly-audit.json`.

Validation passes **118 std / 115 no_std tests**, four doctests, both all-target Clippy
configurations, full ASAN in both feature configurations, MSRV 1.91 std/no_std, docs, workspace,
viewer and formatting. **25 targeted MSAN tests** pass (13 std / 12 no_std), covering Native,
minimum-v4 and AVX2 where std caps are available. The previously reproduced full-suite AVX-512
scatter shadow-marking limitation remains; no full MSAN pass is claimed.

The mixed-leaf RawQuad oracle now derives expected bytes directly from the original ranks,
including truncated child capacities, instead of using the native merge as the reference.
Its matrix covers all 16 child masks, zero leaf symbols and lengths through 32 KiB. A separate
in-place oracle covers every active child, early/late/all-child sequences, misaligned outputs,
canaries and vector-boundary tails. All **168 ordinary streams**, **720 constant/boolean
fixtures**, **2,208 serialized histogram trees**, **672** goal-start cross-reads and **168** ASAN
native-hash round trips pass. **72** changing-distribution checks show zero size growth. The
192-case public constructor suite per tier is neutral (0.9993x / 1.0002x), with no new >5% row.
No format field, marker, padding, version, writer cost allowance or wire interpretation changes.

All 13 research/candidate variants are compared with the 19 locally measured open PR heads
for their measured operations in `quad-research-vs-current-prs.json`. Each operation covers
168 common cases per tier with three samples. Decode screens do not claim encode measurements.
Historical PR rows stay unscaled; these are not contemporaneous paired PR runs. All 19 heads
were refreshed unchanged on December 6 at 00:58 UTC.

The **42 library source files** match the frozen measured snapshot, SHA-256
`429103d1f2f9bef30f0d695fc9700ab70b5a30004c189f992812b46e48641b19`.
`quad-pipeline-final-audit.json` records source, tests, memory and comparison provenance.
The broad **4x target remains unmet**. Since goal-start, the retained build measures
**1.788x encode / 1.363x decode** on v3 and **1.728x / 1.118x** on v4 with host extensions.

### RawQuad counts from bitplane marginals

The one-vector-child RawQuad loops now maintain the active stream count and the two
bitplane population totals. The other three quadrants are leaves, so they need final counts
rather than running source cursors. The four exact quadrant counts are reconstructed before
the existing short and clamped tail loops. AVX2 uses eight instead of ten POPCNT instructions
per paired 64-output group; native AVX-512 uses six instead of eight per 128 outputs.
Original bitmap/source bounds, load-before-store ordering and corrupted-count validation remain.
No encoder, writer policy, marker, header, padding or serialized field changes in this phase.

The AVX2 specializations are kept in separate functions. The first inlined marginal prototype
gave DNA PH about 1.06x fewer cycles, but Calgary OP-PHA about 0.964x and over twice the branch
misses. Outlining removes that measured Calgary loss while retaining the DNA gain. Outlining
the native kernel loses part of its DNA improvement, so the retained native path stays inlined.

Rejected AVX2 alternatives include nibble-table vector popcounts (0.954x full-suite decode),
vector prefix scans (0.902x), scalar prefix preparation (0.912x), and padded high-shuffle table
rows (0.943x). The padded table removes instructions but slows the codec. Each prototype
passed 118 std and 115 no_std tests before timing. Its initial build rejected one now-unused
import; that import was removed before any padded-table timing. The complete comparisons
against all 19 unchanged PR heads are in `marginal-shuf-research-vs-current-prs.json`; historical
PR rows remain unscaled, and decode-only screens do not claim encode measurements.

The final 10,080-sample five-version comparison against `candidate-quad-pipeline` gives:

| Workload | v3 | v4 with host extensions |
|---|---:|---:|
| All 168 encode cases | 0.9981x | 0.9991x |
| All 168 decode cases | 0.9994x | 1.0056x |
| DNA PH decode | 1.0816x | 1.1841x |
| DNA PHA decode | 1.0551x | 1.1070x |
| DNA OP-PH decode | 1.0373x | 1.1171x |
| DNA OP-PHA decode | 1.0294x | 1.0673x |

Complete per-case regressions remain in `quad-marginals-final-phase-summary.json`. The broad
4x aggregate goal remains unmet. All 168 ordinary corpus streams and 720 constant/boolean
stress buffers match the preceding bytes exactly; all 672 goal-start cross-reads pass.

Five alternating fixed-work counter repetitions measure:

| Decode workload | Tier | Cycle speedup | Instruction speedup |
|---|---|---:|---:|
| DNA PH | v3 | 1.0813x | 1.0697x |
| DNA PH | v4 | 1.1772x | 1.2243x |
| DNA PHA | v3 | 1.0578x | 1.0588x |
| DNA PHA | v4 | 1.0990x | 1.1712x |
| Calgary OP-PHA | v3 | 0.9927x | 1.0000x |
| Calgary OP-PHA | v4 | 1.0041x | 1.0004x |

`quad-marginals-counters.json` contains 120 final fixed-work records. Twelve before/after
flamegraphs and the selected kernel assembly sit beside it. The earlier 160 exploratory
counter records are preserved separately in `quad-marginal-probe-counters.json`. The v3
selected functions contain no ZMM or opmask instructions. Native v4 uses this host's VBMI2
extensions under the existing runtime gate; it is not a strict minimum-v4 timing claim.

Validation of the exact retained source passes 118 std / 115 no_std tests plus four doctests,
both Clippy configurations, full AddressSanitizer suites in both feature configurations,
Rust 1.91 checks, docs, workspace checks and formatting. Six targeted MemorySanitizer tests
actually execute: independent original-rank RawQuad reference, in-place/canary tails and
malformed RawQuad API, each under std and no_std. Std caps exercise native, minimum-v4 and
AVX2. The previously reproduced AVX-512 scatter shadow limitation still prevents a claimed
full-suite MSAN pass. All 168 current-source ASAN corpus round trips match native hashes.

Public constructor, writer-size and workspace allocation code is unchanged in this phase.
Its previous 2,208 serialized-constructor, 72 size-guard and 32,512-byte workspace-saving
measurements remain prior-phase evidence, not fresh measurements of this phase. The measured
snapshot matches all 42 library Rust files; source SHA-256 without the benchmark wrapper:
`98ec049e62242a070faf9bae00e60031908b496c9fb57674f87117255a241d86`.


Short-run outliers are preserved in the raw tables. Nine alternating 100 ms samples
and five fixed-work counter repetitions give these additional checks (before/after ratios):

| Case | Raw timing | Longer timing | Cycles | Instructions |
|---|---:|---:|---:|---:|
| v4 hits.OS.u8 pha-auto encode | 0.8302x | 1.0011x | 0.9991x | 1.0000x |

These checks do not replace or rescale the short-run observations. Detailed samples and
branch-miss counters remain in `quad-marginals-outlier-rechecks.json`.

### Two-vector RawQuad kernels and rejected PGO/fusion experiments

The retained change adds separate kernels for existing RawQuad masks `5`, `6`, `9` and `10`
at lengths of at least 256. Each parent half has one vector grandchild and one leaf. A single
blend selects between the two leaf values, followed by expansion of the two vector streams.
Only the two active cursors and plane0 population total run through the bulk loop; the two
leaf counts are recovered before the original generic short/tail kernel resumes with advanced
pointers and remaining capacities. AVX2 prepares two 32-output groups; native prepares two
64-output groups. Every paired source load precedes either store, and the original source
capacity checks and corrupted-count validation remain. No encoder, tree policy or wire layout changes.

The final 10,080-sample five-version comparison against `candidate-quad-marginals` gives:

| Workload | v3 | v4 with host extensions |
|---|---:|---:|
| All 168 encode cases | 1.0024x | 0.9988x |
| All 168 decode cases | 1.0056x | 1.0050x |
| Dickens OP-PH decode | 1.1184x | 1.1128x |
| Dickens OP-PHA decode | 1.1156x | 1.0956x |
| Apache log OP-PH decode | 1.0972x | 1.0865x |
| Numeric CSV OP-PH decode | 1.0820x | 1.0675x |

The auxiliary predicate suite measures 1.0035x / 1.0056x; integer decode
measures 0.9917x / 0.9924x against the preceding build. That approximately 0.8% integer
aggregate loss is retained alongside the byte-decoder wins. No measured byte, predicate or
integer phase case is more than 5% slower; every raw auxiliary row is preserved.

All 168 ordinary streams and 720 constant/boolean stress buffers match the preceding bytes
exactly. All 672 cross-reads against goal-start pass. The original short-run rows and complete
regressions remain in `quad-pair-final-phase-summary.json`; the overall 4x goal is still unmet.

Five alternating fixed-work counter repetitions measure:

| Decode workload | Tier | Cycle speedup | Instruction speedup |
|---|---|---:|---:|
| Dickens OP-PH | v3 | 1.1146x | 1.1321x |
| Dickens OP-PH | v4 | 1.0968x | 1.1656x |
| Dickens OP-PHA | v3 | 1.1041x | 1.1284x |
| Dickens OP-PHA | v4 | 1.0969x | 1.1584x |
| DNA PH | v3 | 0.9927x | 0.9999x |
| DNA PH | v4 | 0.9949x | 1.0149x |

`quad-pair-counters.json` contains 120 final records. Twelve before/after flamegraphs and
selected SIMD assembly are stored beside it. The selected v3 functions contain no ZMM or
opmask instructions. Native v4 uses the existing runtime gate for host VBMI2; these remain
host-extension measurements rather than a strict minimum-v4 claim.

The independent new two-stream oracle constructs the bitplanes and expected output directly,
uses exact-length source buffers without overread padding, and checks all four masks, zero and
truncated capacities, full-vector boundaries, tails, output offsets 1/15/63 and prefix/suffix
canaries. Current-source validation passes 119 std / 116 no_std tests plus four doctests, both
Clippy configurations, full ASAN suites, Rust 1.91 checks, docs, workspace and formatting.
Eight targeted MSAN tests actually execute (four per feature configuration), including the
new oracle. Std caps cover native, minimum-v4 and AVX2. The previously reproduced AVX-512
scatter-shadow limitation still prevents a claimed full MSAN suite pass. All 168 ASAN corpus
round trips match native hashes. Clippy initially rejected three decimal bitmask literals;
binary notation was fixed and a fresh snapshot prepared before any candidate timing.

Five fresh LLVM23 PGO variants were tested on the preceding marginal-count source. Training
uses disjoint last-512-KiB regions of eight files and nine synthetic inputs, including
five-symbol DNA and periodic FASTA-like headers/newlines. Twenty files (120 timed cases)
are entirely held out. The balanced profile adds queries and integers with a different seed
and length; a third profile covers six equality values and four OP-only range thresholds.
The initial training harness incorrectly requested PH/Lt; that invalid query was rejected,
the incomplete extra profile archived and excluded, and corrected queries trained afresh.
Disabling LLVM PGSO was also measured against the exact preserved profiles.

PGO aggregate ratios against the unchanged default source are:

| Build | Tier | Byte encode | Byte decode | 10 predicates | 12 integer decodes |
|---|---|---:|---:|---:|---:|
| Byte only | v3 | 1.0316x | 1.0141x | 0.4928x | 1.0082x |
| Byte only | v4 | 1.0047x | 1.0224x | 0.4839x | 1.0049x |
| Balanced | v3 | 1.0306x | 1.0121x | 0.6157x | 0.9846x |
| Balanced | v4 | 1.0063x | 1.0072x | 0.5964x | 1.0220x |
| More query outcomes | v3 | 1.0129x | 1.0057x | 0.6214x | 1.0032x |
| More query outcomes | v4 | 0.9985x | 1.0002x | 0.6057x | 1.0121x |
| Byte only, PGSO off | v3 | 1.0298x | 1.0138x | 0.4922x | 1.0035x |
| Byte only, PGSO off | v4 | 1.0049x | 1.0205x | 0.4895x | 1.0049x |
| Balanced, PGSO off | v3 | 1.0256x | 1.0097x | 0.6165x | 1.0011x |
| Balanced, PGSO off | v4 | 1.0064x | 1.0136x | 0.5980x | 0.9921x |

All PGO byte outputs match the same 168 hashes, and the measured predicate/integer runners
check their complete results. None of these profiles is enabled by default. Root predicates
remain roughly four to seven times slower. Thirty-six fixed-work query counter records and
six flamegraphs confirm the loss: the packed-copy path executes about eleven times as many
instructions, and byte-only PGO removes its vector copy instructions. Broader training and
PGSO-off do not fix it. The full-query profile inlines the path into a much larger function.
The precise compiler mechanism remains unproven; source zip loops or an explicit vector copy
are follow-up hypotheses, not retained changes. See `pgo-quad-query-*` and the training manifest.

Three isolated writer policies also allowed existing RawQuad nodes with three/four vector
grandchildren, at lengths 2048/8192 or PH only. Their encoder arena grows from two to four
strides. The wire-equality test initially compared different scratch capacities; after matching
the manual oracle to four strides, the equality assertion and all 118 std / 115 no_std tests
pass for every prototype. All 216 distribution-change size checks pass, but corpus encode
and decode are slower on both tiers. These writer and allocation changes are rejected.

All eleven prototype variants and the retained candidate are compared against every one of
the 19 unchanged locally measured PR heads in `pgo-pair-research-vs-current-prs.json`. Each
operation covers all 168 cases per tier with three samples. Historical PR rows remain unscaled;
these are separate measured batches rather than contemporaneous paired PR runs.

Public constructor, writer-size and workspace allocation code is unchanged in the retained
source. Prior-phase constructor and size-guard measurements remain prior evidence. All 42
library Rust files match the frozen measured snapshot, SHA-256 without benchmark wrapper:
`675c517ab40d1b4368c079a162f6f2180d255b8e9a5494f4099ce43a22c051fe`.

### Packed predicate output: explicit AVX2 copy and batched comparisons

The retained `candidate-packed-bits` changes packed predicate output only. Aligned bitmap
appends use an explicit AVX2 copy/XOR kernel with four 32-byte groups per bulk iteration,
then bounded vector, word and byte tails. The safe wrapper checks destination capacity and
runtime AVX2 support, with a portable word-copy fallback. It writes through `MaybeUninit`
without reading the destination. The source and destination borrows are disjoint.
Boolean-byte appends batch at least two full words through the existing byte comparison
packer, amortizing feature dispatch and vector setup; small inputs keep the previous path.
The accumulator prefix, final partial word and unused-high-bit behavior remain unchanged.

A fresh 10,080-sample five-version byte comparison and 588-sample auxiliary comparison
against `candidate-quad-pair` give:

| Workload | v3 | v4 with host extensions |
|---|---:|---:|
| 168 byte encode cases | 1.0014x | 0.9988x |
| 168 byte decode cases | 1.0008x | 0.9988x |
| 10 predicate cases | 1.0342x | 1.0767x |
| 12 integer decode cases | 1.0056x | 1.0215x |
| 300 public constructor cases per tier | 1.0023x | 1.0048x |

All 168 ordinary streams, 720 constant/boolean stress streams and all 300 serialized
public-constructor trees per tier match the predecessor. No encoder, tree policy, wire field,
marker, padding or size changes are introduced in this phase. All 672 cross-reads against
goal-start pass. The broad 4x objective remains unmet. Original short-run regressions remain
in the phase reports; earlier retained integer and small-constructor tradeoffs remain history.

Five alternating fixed-work counter repetitions measure:

| Predicate | Tier | Cycle speedup | Instruction speedup |
|---|---|---:|---:|
| Root PH Eq1 | v3 | 1.0123x | 1.1546x |
| Root PH Eq1 | v4 | 0.9903x | 1.1548x |
| Dickens PHA Eq32 | v3 | 1.0645x | 1.1069x |
| Dickens PHA Eq32 | v4 | 1.2143x | 1.1669x |
| Mozilla OP-PHA Lt128 | v3 | 1.0270x | 1.0581x |
| Mozilla OP-PHA Lt128 | v4 | 1.0659x | 1.0719x |

`packed-bits-counters.json` contains 120 final counter records. Twelve before/after
predicate flamegraphs, raw perf data and selected assembly are stored beside it. The selected
v3 functions contain no ZMM or opmask instructions. LLVM inlines the AVX2 copy into its
safe wrapper; the explicit bulk loop uses YMM XOR/load/store on both tiers. The native
wrapper also contains compiler-generated ZMM/opmask tail setup. Native byte comparison
packing retains existing feature-gated host SIMD.

Sixteen isolated default/PGO prototypes preceded the retained snapshot. Every prototype is
compared locally against all 19 current pinned PR heads in
`packed-bits-research-vs-current-prs.json`, including byte and available predicate/integer APIs.
Historical PR medians are unscaled and were not measured contemporaneously with these batches;
fresh unchanged controls record drift separately. Source hashes, exact PGO build flags,
profile files and training manifests are preserved in `pgo-packed-*-*` artifacts.

| Prototype | Tier | Byte encode | Byte decode | Predicates | Integer decode |
|---|---|---:|---:|---:|---:|
| `copy-wordzip` | v3 | 0.9996x | 1.0005x | 1.0029x | 0.9968x |
| `copy-wordzip` | v4 | 0.9988x | 0.9986x | 0.9992x | 1.0213x |
| `copy-bytezip` | v3 | 0.9997x | 0.9998x | 0.9982x | 1.0010x |
| `copy-bytezip` | v4 | 1.0001x | 1.0001x | 1.0029x | 0.9990x |
| `copy-split` | v3 | 0.9993x | 0.9996x | 0.9974x | 0.9996x |
| `copy-split` | v4 | 0.9997x | 1.0003x | 0.9735x | 0.9963x |
| `pgo-copy-control` | v3 | 1.0312x | 1.0118x | 0.4957x | 1.0082x |
| `pgo-copy-control` | v4 | 1.0076x | 1.0258x | 0.4825x | 1.0228x |
| `pgo-copy-wordzip` | v3 | 1.0322x | 1.0118x | 0.7683x | 1.0081x |
| `pgo-copy-wordzip` | v4 | 1.0083x | 1.0256x | 0.7266x | 1.0256x |
| `pgo-copy-bytezip` | v3 | 1.0315x | 1.0122x | 0.3377x | 1.0100x |
| `pgo-copy-bytezip` | v4 | 1.0092x | 1.0259x | 0.3180x | 1.0159x |
| `pgo-copy-split` | v3 | 1.0320x | 1.0109x | 0.3892x | 1.0091x |
| `pgo-copy-split` | v4 | 1.0087x | 1.0262x | 0.3629x | 1.0212x |
| `pack01-batch` | v3 | 1.0014x | 1.0002x | 1.0293x | 1.0031x |
| `pack01-batch` | v4 | 1.0000x | 1.0000x | 1.0665x | 1.0044x |
| `packed-copy256` | v3 | 1.0027x | 0.9998x | 1.0006x | 1.0045x |
| `packed-copy256` | v4 | 0.9966x | 0.9985x | 0.9924x | 1.0115x |
| `packed-copy512` | v3 | 1.0020x | 0.9995x | 0.9994x | 1.0059x |
| `packed-copy512` | v4 | 1.0008x | 1.0046x | 0.9686x | 1.0166x |
| `packed-copy-batch` | v3 | 1.0027x | 0.9991x | 1.0319x | 1.0031x |
| `packed-copy-batch` | v4 | 1.0013x | 1.0039x | 1.0467x | 1.0041x |
| `pgo-packed-copy256` | v3 | 1.0329x | 1.0098x | 0.9048x | 1.0147x |
| `pgo-packed-copy256` | v4 | 1.0077x | 1.0294x | 0.8544x | 1.0001x |
| `pgo-packed-copy512` | v3 | 1.0329x | 1.0094x | 0.9060x | 1.0153x |
| `pgo-packed-copy512` | v4 | 1.0058x | 1.0292x | 0.8289x | 1.0168x |
| `pgo-packed-copy-batch` | v3 | 1.0344x | 1.0099x | 1.0294x | 1.0169x |
| `pgo-packed-copy-batch` | v4 | 1.0066x | 1.0278x | 1.0152x | 1.0028x |
| `packed-copy256-batch` | v3 | 1.0004x | 1.0007x | 1.0348x | 1.0024x |
| `packed-copy256-batch` | v4 | 0.9952x | 0.9980x | 1.0745x | 1.0013x |
| `pgo-packed-copy256-batch` | v3 | 1.0182x | 1.0135x | 1.0280x | 1.0098x |
| `pgo-packed-copy256-batch` | v4 | 1.0050x | 1.0283x | 1.0467x | 1.0267x |

The safe word-zip rewrite partly reduces the PGO root-copy regression, but byte-zip
and split copy/invert loops make it worse. The explicit AVX2 copy restores root predicate
performance even with byte-only training, whose packed-copy function profile is zero.
Batching comparison packing also avoids most deeper predicate losses. This supports an
explicit loop-shape/code-generation fix; it does not establish a complete LLVM mechanism.
Broader training and disabling PGSO had already failed in the preceding phase.

The AVX-512 copy variants lose about 9–10% on native root queries and are rejected.
The cause of that width-dependent loss is unproven. The combined 256-bit copy/batch source
wins the selected default predicate suite and preserves the byte layout.

Fresh PGO profiles use eight disjoint file tails plus nine synthetic fixtures; timed file
prefixes do not overlap training and 20 source files are entirely held out. The new PGO
combined variant still loses on several encode fixtures, including roughly 8–15% on small
enumerated columns. A separate public constructor audit finds
0.9275x on v3 / 0.9457x on v4 across 300 cases per tier,
with 195 / 167 cases slower by more than 5%.
All constructor tree bytes match. PGO is not enabled by default.

The independent new copy oracle uses exact-length initialized sources, uninitialized
destinations, XOR masks 0/255/90, misalignment and prefix/suffix guards. The packed-writer
oracle covers every accumulator bit offset, mixed constant/boolean/packed appends, inverted
streams, dirty unused source bits and exact uninitialized outputs with canaries.
Current validation passes 121 std / 118 no_std tests plus four doctests, full ASAN suites
in both configurations, both Clippy configurations, Rust 1.91 checks, docs, workspace and
formatting. Twelve targeted MSAN tests actually execute, six per feature configuration.
The previously reproduced AVX-512 scatter-shadow limitation prevents a full MSAN claim.
All 168 ASAN corpus round trips match native hashes. Clippy initially rejected a helper
after a test module and a test bitmask expression; these were corrected before fresh final
timing. The final source audit caught reuse of the pre-fix snapshot label; that entire run
was archived as `packed-bits-pre-clippy-*` with its exact source in
`candidate-packed-bits-pre-clippy-measured`. A new snapshot was checked against every Root
Rust file before the complete validation, timing and profiling pipeline was rerun.
The prepare command now rejects an existing label whose Rust source differs from Root;
a controlled stale-label check verifies the rejection.

Short-run outliers from both the prototype and final candidate are retained. Nine
alternating 100 ms samples and five fixed-work counter repetitions additionally measure:

| Case | Short-run ratio(s) | Longer timing | Cycles | Instructions |
|---|---:|---:|---:|---:|
| v4 byte hits.URL ph encode | 0.9496x | 1.0095x | 0.9979x | 1.0000x |
| v4 int wide56 ph | 0.9443x | 1.0237x | 1.0344x | 1.0000x |
| v4 int wide56 pha | 0.7852x | 1.0133x | 1.0152x | 1.0000x |

These checks do not replace or rescale the short-run archive. Detailed records remain in
`packed-bits-outlier-rechecks.json`. Public constructor regressions, if any, remain in
`packed-bits-public-summary.json`.

Additional public constructor rechecks use the same nine longer samples and five
fixed-work counter repetitions; the original short runs remain unchanged:

| Tier / symbols / width / depth | Short timing | Longer timing | Cycles | Instructions |
|---|---:|---:|---:|---:|
| v3 / 32 / 0 / 10 | 0.9454x | 1.0035x | 1.0024x | 1.0000x |
| v4 / 32 / 1 / 11 | 0.9486x | 0.9578x | 0.9704x | 1.0000x |

Full records are in `packed-bits-public-outlier-rechecks.json`. The native 32-symbol,
width-1/depth-11 case retains a roughly 4% elapsed-time loss (about 3% more cycles),
with unchanged instruction counts and more branch misses. This is a retained tradeoff;
the public constructor suite aggregate remains slightly faster.

All 42 library Rust files match the frozen measured snapshot, SHA-256 without the benchmark
wrapper: `fcadf88225e18d88de640ae3db47e12127a815dc3199a49642af9c3680a9461d`.

### AVX2 rank compaction: one shuffle across both lanes

The retained `candidate-rank-ymm` uses a single 32-byte AVX2 shuffle for the two 16-byte
rank lanes, with one optional lane-wise reversal for the right child. It combines the
existing P16REV controls before shuffling the input and uses the same loop for one or two
enabled outputs. The sparse-output sampler/shortcut and bounded 16-byte/scalar tail remain
unchanged. All input loads precede stores, keeping left in-place compaction safe; disabled
output pointers are never advanced or dereferenced. No additional ISA feature is required.

The P16REV tables already total 12 KiB: 4096 bytes for TABA and 8192 for TABB0. A saved
follow-up hypothesis incorrectly described them as 1 MiB; current-source inspection corrected
that note before implementation. This change targets instruction scheduling and code size,
rather than a claimed large-table cache bottleneck.

The fresh 10,080-sample five-version comparison against `candidate-packed-bits` gives:

| Workload | v3 | v4 with host extensions |
|---|---:|---:|
| 168 byte encode cases | 1.0044x | 1.0024x |
| 168 byte decode cases | 0.9993x | 1.0055x |
| Title PH encode | 1.0110x | 1.0000x |
| Dickens OP-PH encode | 1.0103x | 1.0028x |
| NCI PHA encode | 1.0072x | 0.9895x |
| 10 predicate cases | 1.0006x | 1.0035x |
| 12 integer decode cases | 1.0015x | 0.9962x |
| 300 public constructor cases per tier | 1.0002x | 1.0001x |

The 588-sample auxiliary comparison and all original per-case rows remain in
`rank-ymm-extra-final.jsonl` and the phase reports. All 168 ordinary streams, 720 actual
constant/boolean stress streams and all 300 serialized public-constructor trees per tier
match the predecessor. All 672 cross-reads against goal-start pass. No wire fields, markers,
padding, tree policy or allocation changes are introduced in this phase. The broad 4x
encode/decode objective remains unmet; earlier retained constructor/integer tradeoffs remain
documented history.

Five alternating fixed-work counter repetitions measure:

| Encode case | Tier | Cycle speedup | Instruction speedup |
|---|---|---:|---:|
| Title PH | v3 | 1.0094x | 1.0250x |
| Title PH | v4 | 1.0012x | 1.0000x |
| Dickens OP-PH | v3 | 1.0054x | 1.0226x |
| Dickens OP-PH | v4 | 1.0025x | 0.9997x |
| NCI PHA | v3 | 1.0237x | 1.0126x |
| NCI PHA | v4 | 0.9940x | 1.0000x |

The final source has 120 fixed-work counter records, twelve before/after encoder
flamegraphs and selected partition disassembly under `rank-ymm-*`. The selected v3 functions
contain no ZMM or opmask instructions. Native v4 still prefers its unchanged VBMI2 partition;
its observed timing changes must not be attributed to executing the new AVX2 bulk loop.

A fresh predecessor profile first measured 24 counters and eight encoder flamegraphs. Rank
partitioning accounts for roughly 24–33% of Title v3 encoding, while binary plus quad
partitioning accounts for about half of Dickens v3. Leaf compaction accounts for 21–29%
of NCI/CounterID v3. The four initial and three follow-up prototypes give:

| Prototype | Tier | Byte encode | Byte decode | Predicates | Integer decode |
|---|---|---:|---:|---:|---:|
| `partition-pext` | v3 | 0.9349x | 1.0030x | 0.9946x | 1.0068x |
| `partition-pext` | v4 | 1.0042x | 1.0014x | 0.9965x | 0.9852x |
| `leaf-pext` | v3 | 0.9782x | 0.9999x | 0.9988x | 0.9988x |
| `leaf-pext` | v4 | 1.0011x | 0.9997x | 1.0001x | 0.9909x |
| `partition-ymm` | v3 | 1.0054x | 0.9999x | 1.0022x | 1.0053x |
| `partition-ymm` | v4 | 1.0028x | 1.0054x | 0.9973x | 0.9910x |
| `leaf512-unroll4` | v3 | 0.9997x | 1.0005x | 1.0026x | 1.0006x |
| `leaf512-unroll4` | v4 | 1.0032x | 0.9997x | 0.9989x | 0.9924x |
| `leaf-ymm` | v3 | 0.9983x | 1.0000x | 0.9949x | 0.9997x |
| `leaf-ymm` | v4 | 1.0037x | 1.0004x | 1.0016x | 1.0043x |
| `partition-ymm-pair` | v3 | 1.0051x | 0.9999x | 1.0012x | 1.0003x |
| `partition-ymm-pair` | v4 | 1.0009x | 1.0011x | 1.0041x | 1.0102x |
| `ymm-compaction` | v3 | 1.0024x | 0.9992x | 1.0014x | 1.0006x |
| `ymm-compaction` | v4 | 1.0043x | 0.9998x | 1.0018x | 0.9868x |

BMI2 PEXT prototypes extract selected bytes through a 2 KiB mask table, under the
existing fast-PDEP CPU policy. They preserve byte order and source loads precede stores,
but both rank and leaf variants lose throughput on v3. Fixed-work research counters show
the rank variant executes more instructions and loses cycles on Dickens and Title. The
smaller table does not justify retaining the BMI2 implementation. The 96 research counter
records, eight before/after flamegraphs and disassemblies are `partition-bits-research-*`.

Pairing two AVX2 groups grows the measured v3 two-child function from 803 to 1332 bytes
and adds almost no aggregate encode gain over the single-group loop. Wider AVX2 leaf
packing is slightly slower on v3. Native four-group leaf unrolling adds only about 0.3%
aggregate encode gain and has mixed case results. These changes are not retained.

Every one of the seven prototypes and the final candidate is compared with all 19 unchanged
current PR heads in `partition-bits-research-vs-current-prs.json`. Each byte operation uses
168 cases per tier and three samples; auxiliary comparisons cover the available APIs.
Historical locally measured PR medians remain unscaled and were not measured contemporaneously
with these batches. Fresh unchanged controls report drift separately.

All four initial prototypes pass 121 std / 118 no_std tests in the AVX2-capped snapshots,
plus 121 std tests with native-capable compilation and three targeted ASAN oracles each.
The native leaf unroll also passes 118 no_std tests with native dispatch. The three follow-up
prototypes pass 121 std / 118 no_std tests. A missing/new unused intrinsic import in the
private leaf experiment was corrected before timing; the failed build log and original
unmeasured source hashes are preserved.

Final Root validation passes 121 std / 118 no_std tests plus four doctests, full ASAN in both
configurations, both Clippy configurations, Rust 1.91 checks, docs, workspace and formatting.
Eighteen targeted MSAN tests actually execute, nine per feature configuration: the prior six
RawQuad/packed-writer oracles plus scalar partition, sparse/in-place tails and exhaustive
16-bit-mask guards. The LLVM23 AVX-512 scatter-shadow limitation still prevents a claimed
full MSAN pass. All 168 ASAN corpus round trips match native hashes. The fresh source snapshot
matches every Root Rust file before builds and at the final audit; stale-label reuse is rejected.

Byte/integer/query outliers retain their original short-run rows. Nine alternating 100 ms samples
and five fixed-work counter repetitions additionally measure:

| Case | Short timing | Longer timing | Cycles | Instructions |
|---|---:|---:|---:|---:|
| v4 int wide56 pha | 0.9374x | 1.0124x | 0.9994x | 1.0000x |
| v4 int uniform31 op-pha | 0.9123x | 0.9768x | 0.9800x | 1.0000x |

These checks do not replace or rescale the short-run archive. Full recheck records are
stored beside the final audit.

The native integer aggregate is about 0.4% slower in the short-run archive. Its uniform31
OP-PHA outlier rechecks to about 2.4% slower elapsed time and 2% more cycles, with unchanged
instruction counts and more branch misses. This remains a retained tradeoff.

All 42 Root library Rust files match the measured snapshot. Only `src/simd/x86.rs` differs
from the predecessor. SHA-256 without the benchmark wrapper:
`e48c60ae7fa3abd4be439679dfcc48cc70f987d8e98882db3b2f03e06b03a831`.

### Binary merge fusion and four-stream SIMD experiments

The retained source remains `candidate-rank-ymm`. Fourteen additional decoder prototypes
are rejected; no production Rust, writer policy, workspace allocation or wire format changes
from this investigation are retained. The broad 4x target remains unmet.

An untimed census reads actual decode plans for all 168 input/mode cases per ISA tier.
Its 336 size/hash checks match the frozen retained writer. Dynamic programming selects
nonoverlapping triples of ordinary dense binary merges, excluding existing RawQuad,
three-leaf and sparse-scatter fusions. At a 256-symbol threshold, replacing two binary
levels could remove about 18.06% of weighted symbol writes. Root-only opportunities
cover 59 of 168 cases and about 11.03% of writes. This accounting excludes composition
overhead; it is neither a speed prediction nor a bound on achievable performance.

The first four prototypes compose a second bitplane with BMI2 PDEP and feed the four
grandchild streams directly to the quad merge. The root output is separate from the
source arena; the two skipped child merges retain their grandchildren's original layouts.
Exact bitmap counts, tail padding, source bounds and malformed-input checks remain.
The initial composition kernel contains three memcpy calls per complete 64-output group.
Direct bounded word loads/stores remove that problem in the next four variants.

A ninth prototype derives four AVX2 shuffle controls from three prefix controls and uses
count conservation to save two population counts. Its 65,536-pattern scalar proof passes.
Two native variants instead compose child bits in registers and use four independent
zero-masked byte expands, sharing child bit cursors with the stream counts. They avoid
the temporary plane and separate population-count prepasses. Neither wins overall.

The complete fresh batches contain 40,320 byte samples and 2640 query/integer samples,
including unchanged controls. Each prototype is measured locally against all 19 unchanged
open PR heads in `binary-fusion-research-vs-current-prs.json`. Byte comparisons cover 168
cases per operation per tier, with three samples. Historical locally measured PR medians
remain unscaled; they were not collected contemporaneously with these batches. Fresh
control drift and all per-case regressions remain in the reports. The inventory was
checked at 2026-12-06 05:32:05 UTC; develop remains `f9ad9011e32b99fc30c8decdb72d44aaa9884874`.

Decode speedups relative to the unchanged control in each fresh batch:

| Prototype | v3 | v4 with host extensions |
|---|---:|---:|
| `root-quad-generic` | 0.7890x | 0.7605x |
| `root-quad-mask15` | 0.7952x | 0.7608x |
| `root-quad-independent` | 0.7947x | 0.7624x |
| `root-quad-native` | 0.9964x | 0.7608x |
| `root-quad-fast-generic` | 0.8435x | 0.8947x |
| `root-quad-fast-mask15` | 0.8497x | 0.8983x |
| `root-quad-fast-independent` | 0.8496x | 0.8954x |
| `root-quad-fast-native` | 0.9960x | 0.8976x |
| `root-quad-derived` | 0.8710x | 0.8905x |
| `root-direct15-native` | 1.0017x | 0.9076x |
| `root-direct15-mixed` | 0.8509x | 0.8749x |
| `quad15-const` | 1.0012x | 1.0004x |
| `quad15-independent` | 1.0011x | 0.9971x |
| `quad15-derived` | 1.0036x | 0.9997x |

The last three variants isolate the four-vector reader without binary-tree fusion or
writer changes. They are essentially neutral on output from the current writer. A separate
4032-sample comparison feeds four readers identical frozen output from the previously
rejected `probe-wide-quad8192` writer. Each runner independently validates decoded bytes
against the original input; all fixture sizes and hashes match the historical writer
archive. It gives:

| Reader | v3 | v4 with host extensions |
|---|---:|---:|
| `quad15-const` | 1.0130x | 1.0056x |
| `quad15-independent` | 1.0131x | 0.9907x |
| `quad15-derived` | 1.0374x | 1.0008x |

The shared AVX2 controls recover about 3.7% on those wider streams. Independent native
expands regress about 0.9%, with nine cases more than 5% slower. This isolates an existing
reader shape and does not establish a faster full codec with a wider writer policy.
These branches are not used by the current ordinary writer, and none is retained.

There are 120 fixed-work counter records, twenty decoder flamegraphs and 134 disassembled
functions. Static assembly instruction counts are not dynamic instruction counts. The
selected v3 AVX2 functions contain no ZMM or opmask instructions. Hardware counters show
that the bad fused paths execute substantially more instructions, rather than merely
suffering timing drift. For Title PH native decode, fast composition alone accounts for
about 33% of samples and the generic quad merge about 35%; decode speedup is about 0.57x
the control. On Sao OP-PH, direct native fusion requires about 1.31x the cycles and 1.25x the
instructions, and the direct kernel takes about 34% of sampled cycles. Saving a symbol
buffer pass does not offset this scalar bookkeeping and four-stream merge work.

All first-stage variants pass 123 std / 120 no_std tests, with native-capable std and
three actual targeted native ASAN tests each. The fast composition variants also pass
the native-capable no_std suite. Shared-control and direct fusion variants pass 124 std /
121 no_std tests and three/four targeted ASAN tests respectively. The isolated constant
and independent readers pass 121 std / 118 no_std tests; the derived reader passes
122 / 119. Each isolated reader executes four targeted ASAN tests, including scalar
all-shape comparisons, guard/tail cases and corrupt RawQuad inputs. All fourteen models
produce identical encoded sizes and hashes in all 168 ordinary cases per tier.

The existing retained-source validation remains authoritative; no new full MSAN pass is
claimed. `binary-fusion-final-audit.json` records source/binary hashes, test counts and
artifact provenance. Drivers are saved in `drivers-binary-fusion`. All 42 Root library
Rust files still match the measured retained snapshot, SHA-256 without the benchmark
wrapper: `e48c60ae7fa3abd4be439679dfcc48cc70f987d8e98882db3b2f03e06b03a831`.

### Rejected prefix controls and larger byte blocks

The retained source is still `candidate-rank-ymm`. Four table-free AVX2 control variants
and four byte-block range/default variants are rejected. The complete batches contain
20,160 byte samples and 1320 auxiliary query/integer samples, including unchanged controls.
Each variant is compared locally with all 19 unchanged open PR heads in the separate
`scan-controls-research-vs-current-prs.json` and `large-blocks-research-vs-current-prs.json`
reports. Historical PR medians remain unscaled; fresh control drift is recorded separately.

Binary vector merges take about 57–62% of sampled v3 decode cycles on Title PH and NCI
OP-PH. A table-free control builder expands bitmap flags, performs four dependent byte
prefix stages per 16-byte lane, and recovers complementary shuffle ranks arithmetically.
Every 16-bit mask passes an independent scalar rank proof. The variants use the builder
for vector/vector alone or both binary vector shapes, at eight/four/two groups per loop.

| Prefix control variant | v3 decode | Native v4 decode |
|---|---:|---:|
| `scan-vv8` | 0.8902x | 0.9948x |
| `scan-all8` | 0.8388x | 1.0000x |
| `scan-all4` | 0.8346x | 0.9984x |
| `scan-all2` | 0.8207x | 0.9998x |

Ninety fixed-work counter records and six decoder flamegraphs confirm the loss.
For Title PH, the eight-group combined variant needs about 1.32x the cycles and 1.03x
the instructions. The dependent prefix stages add serial SIMD work; reducing unrolling
does not recover throughput. Normal native dispatch uses the unchanged AVX-512 merges,
so native timing changes must not be attributed to executing the new AVX2 loop.

The larger-block experiment keeps the existing `u16 block_size` field and the 20-byte
plan entries, but extends the accepted maximum from 32,768 to 65,535. The max-only control
keeps the existing default. Other variants use defaults of 49,152, 65,280 or 65,535 bytes.
Segment counts retain floor quantization against 128 KiB, so those defaults produce
98,304 / 130,560 / 131,070-byte segment spans. This is a private format-range and writer
policy experiment: older readers reject sizes above 32,768.

A compile-time guard correctly rejects the first naive maximum extension: 32-bit bitmap
cost scores can overflow on larger bitmaps. Revised prototypes retain the exact original
32-bit loop through 4096 bitmap bytes and use exact 64-bit scores above it, checked against
a 128-bit reference. Bitmap scratch sizes use ceiling division. All 65,536 header-size
encodings are checked: only zero is rejected. Bare-block round trips, point access,
predicates and output guards exercise sizes through 65,535. Initial compile/test failures
and source revisions are preserved; none of those failed revisions was timed.

| Block variant | v3 encode | v3 decode | Native v4 encode | Native v4 decode |
|---|---:|---:|---:|---:|
| `block-maxonly-final` | 1.0001x | 0.9993x | 0.9989x | 0.9999x |
| `block-48k-final` | 0.9080x | 0.9712x | 0.8957x | 0.9589x |
| `block-65280-final` | 0.9795x | 1.0039x | 0.9574x | 0.9747x |
| `block-65535-final` | 0.9966x | 0.9909x | 0.9789x | 0.9462x |

The max-only control offers no material throughput gain. Larger defaults do not improve
both operations and tiers. The 65,535-byte default also makes the ordinary predicate suite
roughly eight times slower because packed appends at nonzero bit offsets use the old
one-bit-at-a-time path. That separate existing-API issue is investigated independently.

A further 360 scalar-verified round trips test alternating constant runs near the old
32 KiB block boundaries. For a 512 KiB stream alternating 32,768 zeros and ones, PH encoding
grows from 155 bytes to 61,555 / 65,379 / 65,635 bytes with the larger defaults. The old
blocks are uniform; the new blocks combine both runs. These are size increases of roughly
39,613–42,245%, contradicting the small-size-change requirement. No larger default or
accepted-range extension is retained. The source and raw size evidence remain in
`large-blocks-locality-size.json` and the private `EXPERIMENT_FORMAT.txt` files.

Each prefix variant passes 122 std / 119 no_std tests and two targeted v3 ASAN tests.
Each final block variant passes 123 std / 120 no_std native-capable tests, its native ASAN
large-block oracle, and two v3 ASAN tests including the wide-score reference. The benchmark
harness strips development dependencies; the first post-build sanitizer attempt failed
for missing rand. Its log is preserved, development dependencies were restored, and every
reported sanitizer test actually executes after that correction.

All 42 Root library Rust files remain unchanged, SHA-256:
`e48c60ae7fa3abd4be439679dfcc48cc70f987d8e98882db3b2f03e06b03a831`. No new full MSAN pass is claimed, and the broad 4x target remains unmet.

### Packed predicate appends at arbitrary bit offsets

The retained `candidate-unaligned-packed` removes the per-bit fallback when a packed
predicate block starts with 1–63 bits already pending in the output accumulator. This
occurs with existing non-word-aligned block sizes. The writer merges complete source words
with the pending carry, returns the high carry for the next word, then appends the bounded
partial tail. It writes directly into uninitialized output without reading old output bytes.

Scalar fallback uses bounded source/destination word slices. AVX2 processes four words
with variable 64-bit shifts, a lane permutation and a carry blend. The native AVX-512F
kernel processes eight words. Source/output sizes and shift ranges are checked before
unsafe dispatch; all loads and stores stay inside exact initialized/writable slices.
No whole-word dispatch occurs for an empty prefix. The measured Xeon policy uses scalar
below 32 packed bytes, AVX2 from 32 bytes, and AVX-512 for spans of 256 through 2047 whole
packed bytes under the existing base-feature gate. Both existing runtime caps remain valid.

Four prototypes compare a per-word scalar loop, bounded local-state scalar loop, AVX2 and
AVX2 plus native AVX-512. Their normal byte/query/integer runs contain 12,096 byte and 792
auxiliary samples including unchanged controls. All preserve the encoded streams. Each
prototype and the final candidate is compared with all 19 unchanged current PR heads in
`unaligned-packed-research-vs-current-prs.json`, using unscaled locally measured PR medians.

An additional identical standalone caller measures all 19 PRs afresh, the retained predecessor
and the four prototypes. It uses the same library features, release profile, CPU tier,
frame pointers and common argv[0]. These external caller projects leave the original main
and auxiliary binaries untouched. Every invocation checks its query against an independent
scalar bitmask before timing. Each new implementation produces the predecessor's identical
compressed fixture size and hash.

The 5760-sample research batch covers ten query cases, block sizes 8191 / 16383 / 32767 /
32768, both tiers, and three alternating samples of at least 25 ms per version. The last
block size is an aligned control. The final source has a further 480-sample paired run.
All final per-case timings and baseline drift remain in `unaligned-odd-final-summary.json`.

| Query block size | v3 speedup | v4 with host extensions |
|---|---:|---:|
| 8191 | 6.1431x | 6.5710x |
| 16383 | 6.6598x | 6.9402x |
| 32767 | 6.8429x | 7.0333x |
| 32768 | 1.0020x | 0.9971x |
| All 40 cases per tier | 4.0925x | 4.2289x |

No final case is more than 5% slower than the paired predecessor. Minimum geometric gains
across any of the current PRs are 3.8942x v3 / 2.6103x native v4 on this additional suite.
The PR rows remain unscaled; they come from the same-caller research batch, while the final
paired predecessor is measured again. Original per-case losses and drifts are not replaced.

These query gains do not establish the broad 4x byte-codec target. Default 32 KiB blocks
are word aligned and do not enter the new fallback. The normal fresh five-version batch
contains 10,080 byte samples and 660 query/integer samples:

| Existing workload | v3 | v4 with host extensions |
|---|---:|---:|
| 168 byte encode cases | 1.0000x | 1.0027x |
| 168 byte decode cases | 1.0004x | 1.0005x |
| 10 default query cases | 0.9974x | 0.9979x |
| 12 integer cases | 1.0043x | 1.0035x |
| 300 public constructors | 0.9995x | 0.9997x |

No standard byte, query or integer case is more than 5% slower in this batch. The default
query aggregate is about 0.2–0.3% lower; these aligned calls do not execute the new path.
Every one of 300 serialized public-constructor trees per tier matches the predecessor.
The two constructor outliers retain their original short-run rows. Nine alternating 100 ms
samples and five fixed-work counter repetitions measure:

| Constructor tier / symbols / width / depth | Short timing | Longer timing | Cycles | Instructions |
|---|---:|---:|---:|---:|
| v3 / 5 / 0 / 7 | 0.9323x | 1.0010x | 1.0075x | 1.0000x |
| v4 / 32 / 0 / 10 | 0.9508x | 0.9919x | 0.9682x | 0.9999x |

The native 32-symbol case retains about 0.8% slower elapsed time and about 3.3% more cycles,
with essentially unchanged instructions and more branch misses. This remains a measured
code-layout tradeoff; no constructor algorithm changed. The raw short archive is not rescaled.

Query counters use a separate controlled region: perf starts disabled, the caller completes
fixture setup and warmup and sends READY, then the controller enables events and acknowledges
before releasing the query loop. DONE is followed by disabling events before process exit.
Normalized counts include fixed handshake/timestamp/status overhead, amortized by repeated
queries. Per-version iteration counts keep the fast implementation's measured region long
enough; fixture encoding is excluded. The initial smoke test detected perf's NUL-terminated
acknowledgement; the preserved corrected smoke run verifies the protocol before any counters
are claimed. There are 120 prototype and 48 final query counter records.

| Final controlled query | Tier | Elapsed speedup | Cycle speedup | Instruction reduction |
|---|---|---:|---:|---:|
| flag-odd | v3 | 256.56x | 258.37x | 294.60x |
| enum-odd | v3 | 15.12x | 15.12x | 24.44x |
| flag-odd | v4 | 256.36x | 257.10x | 289.79x |
| enum-odd | v4 | 19.71x | 19.68x | 55.32x |

A further 240-row native width sweep checks two cases at eight odd block sizes and five
samples per variant. AVX-512 is slower for small spans and the largest flag bitmap, while
medium spans benefit; that evidence sets the bounded dispatch above. Eight final query
flamegraphs and seven disassembled functions are indexed under `odd-query-*`. Selected v3
bodies contain no ZMM or opmask instructions. Sampled flamegraphs amortize once-only setup
with about one second of repeated queries; the separate controlled counters exclude setup.

Final Root validation passes 122 std / 119 no_std tests and four doctests, full ASAN in both
configurations, both Clippy configurations, Rust 1.91 checks, docs, workspace and formatting.
Twenty targeted MSAN tests actually execute, ten per configuration: the previous nine plus
the new long-input packed-append oracle. The new test covers all 64 pending-word offsets,
input/output misalignments, word/vector/dispatch boundaries, inversion, mixed streams,
uninitialized output, canaries and exact tails, with native/minimum-v4/AVX2 caps under std.
The prior LLVM23 AVX-512 scatter-shadow issue still prevents a claimed full MSAN pass.

All 168 ASAN byte fixtures match native sizes/hashes; 720 actual encoded constant/boolean
stress comparisons match the predecessor byte for byte; 672 goal-start cross-version reads
pass. Eighty additional ASAN query cases execute the scalar oracle through the integrated
API on both tiers and match native fixture sizes/hashes. No writer, allocation, stream-size,
field, marker, padding, version or interpretation changes are introduced.

Fresh paired gains against the goal-start implementation and current develop are:

| Baseline | Tier | Encode | Decode |
|---|---|---:|---:|
| goal-start | v3 | 1.8036x | 1.3695x |
| goal-start | v4 | 1.7322x | 1.1345x |
| base-f9ad9011 | v3 | 2.0112x | 1.5262x |
| base-f9ad9011 | v4 | 2.1070x | 1.2317x |

These remain aggregate byte-codec gains below 4x. All 19 PR heads and develop were checked
at 2026-12-06 06:58:17 UTC.
All historical PR rows remain unscaled; default selectors now use the retained candidate.
Full evidence is `unaligned-final-audit.json` and the archived `drivers-unaligned` scripts.
All 42 Root library Rust files match the frozen measured snapshot. Only the four byte/SIMD
files listed in the audit differ from the predecessor. SHA-256 without the benchmark wrapper:
`b18f7add71438477e8eeb24030fa9d67d30d570abb3128a8ea65258d225d8c48`.

### Rejected cache-tiled plan execution

The retained source remains `candidate-unaligned-packed`. Four additional private decoder
models execute the existing 32 KiB wire blocks in output tiles of 1024, 2048, 4096 or 8192
symbols. All four are rejected. No production Rust, writer, allocation policy or format
change from this investigation is retained, and the broad 4x objective remains unmet.

The generic `cache-references` and `cache-misses` events still report zero. A randomized
pointer-chase control with one million dependent loads over 32 KiB / 2 MiB / 64 MiB records
3620 / 1,028,822 / 3,869,164 L1 miss events. L1 load events and raw event `r08d1` also respond
to the working-set changes. These whole-process controls include initialization; they
establish responsive telemetry, without proving exact retired-demand-load semantics for
the generic L1 names or the raw event. They do not justify a precise cache-miss ratio for
the pointer-chase loop. `tile-pmu-control.json` preserves all event counts and statuses.

A fresh retained-source profile records 36 counters across six decode cases and both
tiers, plus four L1-event sampled profiles. For Title PH, vector/vector merges account for
about 65% of sampled L1 events on both tiers. This identifies a place to investigate;
sample attribution alone does not establish that cache misses dominate its cycle cost.

An untimed census reads the actual plans for all 168 cases per tier. All 336 fixture
sizes and hashes match the retained writer. Ordinary large binary-root plans cover about
38% of all planned symbol writes. Permitting RawQuad and both sparse forms raises that
accounting to about 74%; these counts describe eligible work, not achievable speedup.
Root RawQuad is also supported by the tested models. The complete census and its narrower
eligibility definitions remain in `tile-plan-census-summary.json`.

The models derive fixed child indices from the existing preorder plan, keep per-node bit
cursors and counts, and realign logical bitmap windows into bounded temporary wire storage.
They remap outputs into compact frames inside the existing symbol workspace. Flat streams
are decoded once with the original hybrid packing rules, then copied by interval into each
tile. Sparse positions are translated into local indices; RawQuad retains its original
four-child count validation. Original padding is checked before realignment, and accumulated
counts are checked after all tiles. Unsupported workspace/capacity cases fall back to the
original executor. The borrowed-slice decoder keeps its original path; this experiment
changes only exact-output plan execution.

The first prototype fails compilation because `codec` forbids unsafe code. It was never
timed. The four measured `probe-tiled-*-v2` sources preserve that restriction and use checked,
fixed eight-byte slice copies. Their RawQuad prepass counts complete words rather than
individual bytes. No result from the uncompiled first version is presented as a measurement.

All four models pass 125 std / 122 no_std tests each, followed by three actual targeted
native ASAN tests per model. The new tests independently verify every bitmap start offset,
exact source bounds, canaries, large-plan outputs, native/minimum-v4/AVX2 dispatch under std,
and 640 corrupted/truncated blocks against the original executor. The output test asserts
that the tiled path actually runs. These are targeted ASAN checks for rejected models,
not full ASAN or MSAN passes. Earlier retained-source validation remains authoritative.

The paired batch contains 10,080 byte samples and 660 query/integer samples, with three
samples per case. Every ordinary encoded size and hash matches the retained writer.
All four models are compared locally with all 19 unchanged open PR heads in
`tiled-research-vs-current-prs.json`. Historical PR medians remain unscaled and were not
measured simultaneously with this batch. The unchanged byte control's elapsed-time drift
relative to the retained archive is 1.00101 v3 / 1.00150 native v4.

| Tile symbols | v3 decode speedup | v4 with host extensions |
|---|---:|---:|
| 1024 | 0.2494x | 0.2017x |
| 2048 | 0.3546x | 0.2988x |
| 4096 | 0.4802x | 0.4073x |
| 8192 | 0.5929x | 0.4991x |

Fresh profiling adds 180 fixed-work counter records, 24 before/after flamegraphs and 43
disassembled functions. Counter loops run for about 250 ms per version, with three
alternating repetitions; they include amortized process startup and fixture encoding.
The table gives control counts divided by counts for the least-slow 8192-symbol model:

| Decode case | Tier | Elapsed speedup | Cycle speedup | Instruction speedup | L1 miss-event ratio |
|---|---|---:|---:|---:|---:|
| Title PH | v3 | 0.6889x | 0.6865x | 0.7528x | 0.4513x |
| Title PH | v4 | 0.5509x | 0.5485x | 0.5822x | 0.6487x |
| NCI OP-PH | v3 | 0.3834x | 0.3781x | 0.5244x | 0.6322x |
| NCI OP-PH | v4 | 0.3343x | 0.3313x | 0.3473x | 0.9252x |
| Sao OP-PH | v3 | 0.2776x | 0.2693x | 0.4099x | 0.3063x |
| Sao OP-PH | v4 | 0.1814x | 0.1765x | 0.2513x | 0.4192x |

Smaller tiles can reduce L1 events on some inputs, while still losing badly in cycles and
instructions. For example, NCI's 1024-symbol model has L1 ratios 1.3457 v3 / 2.3180 native,
but cycle speedups only 0.1049x / 0.0799x. Reduced cache traffic is insufficient here.

On Title PH at 4096 symbols, native samples attribute about 15% to tile execution itself,
11% to bitmap window appending and 9% to bitmap counting, alongside extra copies and clears.
The main merge kernels still consume substantial cycles. Assembly shows plan/flat copies
and workspace clearing calls. The complete-word unaligned bitmap loop uses direct loads,
shifts and stores, including AVX2 vectorization; its one memcpy call belongs to the
byte-aligned copy path. The earlier variable-copy code-generation problem is not an
adequate explanation for these losses. Selected v3 assembly contains no ZMM or opmask
instructions. Static instruction counts are kept separate from dynamic counters.

All counters and flamegraphs completed before assembly export encountered an overlong
mangled filename. An assembly-only recovery uses short SHA-256 names and completes all
43 exports; no timing samples were replaced or rerun. Provenance, source/binary hashes,
test logs and the rejection decision are in `tiled-final-audit.json`; reproduction drivers
are archived in `drivers-tiled`. The same 19 PR heads and develop `f9ad9011` were rechecked
at 2026-12-06 07:32:24 UTC. All 42 Root library Rust files still match the retained measured
snapshot, SHA-256 without the benchmark wrapper:
`b18f7add71438477e8eeb24030fa9d67d30d570abb3128a8ea65258d225d8c48`.

### Rejected native vector-popcount merge indices

Two private models replace full-vector binary byte expands with direct two-source byte
permutation. Qword population counts compute the rank before each bitmap byte; byte
population counts compute the rank within it. These produce all 64 left/right source
indices in registers. Assembly contains `VPOPCNTQ`, `VPOPCNTB` and VBMI `VPERMI2B`.
The models process one or two groups per iteration, retain the original bounded tail,
and use the existing `avx512_hist && avx512_vpopcnt` gate. Minimum-v4 and v3 paths remain.

Both models are rejected. The independent oracle checks 327,680 control masks, logical
child bounds, lengths through 32768, output misalignment, canaries, in-place children and
malformed counts. Each model passes 123 std / 120 no_std tests and one actual targeted native
ASAN test. A further standalone ASAN oracle supplies physically exact boxed child slices,
including shortened corrupt inputs, and checks both identical private kernels without
changing the frozen measured sources. No MSAN pass is claimed for these rejected models.

The kernel screen contains 864 samples: four kernels, lengths 128/2048/32768, four bitmap
patterns, three output offsets, one/eight rotating output buffers and three repetitions.
Both new kernels lose every one of their 72 cells against the production AVX-512 expand.
Geometric speedups by length are 0.7636/0.5740/0.7365 for the single-group model and
0.7352/0.6147/0.7404 for the paired model. AVX2 is also measured as a reference.

The full batch adds 6048 byte samples and 396 query/integer samples. Each model is compared
locally with all 19 unchanged open PR heads in `popcnt-merge-research-vs-current-prs.json`.
PR timings remain historical, unscaled local medians. Fresh unchanged-control elapsed
ratios to the retained archive are 1.00048 v3 / 1.00003 native v4. Every ordinary encoded
size and hash matches the retained writer.

| Model | v3 decode | Native v4 decode | Native integer decode |
|---|---:|---:|---:|
| `probe-popcnt-merge64` | 0.9985x | 0.8545x | 0.9376x |
| `probe-popcnt-merge128` | 0.9988x | 0.8588x | 0.9520x |

Another 108 fixed-work counter records, 24 sampled flamegraphs and 29 disassembled
functions preserve the mechanism. Counters include amortized startup and fixture encoding,
with roughly 250 ms of repeated decode per version. On native Title PH, the single-group
model uses about 1.44x the instructions and 1.23x the cycles despite about 44% fewer L1 miss
events. The paired model still requires about 1.27x the instructions and 1.22x the cycles.
The single-group merge consumes about 67% of sampled cycles. The inspected v3 bodies
contain no ZMM or opmask instructions. Static instruction listings are not dynamic counts.

The follow-up actual-plan census finds only 225 vector/vector operations shorter than
16 outputs, totaling 2052 of 112,923,276 binary-merge writes per tier. No short-merge
implementation is made from that hypothesis. These are counts, not measured cycle shares.
`short-merge-plan-census.json` preserves all operation types at 16/64/256 thresholds.

No production Rust, writer, allocation policy or format changes are retained. The source
still matches all 42 files in `candidate-unaligned-packed`, SHA-256
`b18f7add71438477e8eeb24030fa9d67d30d570abb3128a8ea65258d225d8c48`.
The broad 4x target remains unmet. Full evidence is `popcnt-merge-final-audit.json` and
`drivers-popcnt-merge`; the 19 PR heads and develop `f9ad9011` were checked again at
2026-12-06 07:44:44 UTC.

### Rejected bounded source prefetch in binary merges

Three private models add T0 read-prefetch hints to existing bulk AVX2 and native AVX-512
constant/vector and vector/vector merges. The nearer/farther policies hint one source line;
the third hints both. Every pointer stays strictly inside an existing readable source guard:
AVX2 offsets 127/255 within 256 bytes, native vector/vector 63/127 within 128 bytes, and
native constant/vector 31/63 within 64 bytes. There is no new source-range or CPU-feature
requirement, and no new fallback or writer behavior.

All three are rejected. Each passes 122 std / 119 no_std tests and three actual targeted
native ASAN checks: scalar merge comparisons, malformed child counts, and alignment/tail
oracles. The paired batch contains 8064 byte samples and 528 query/integer samples. Each
variant is compared locally with all 19 unchanged open PR heads in
`merge-prefetch-research-vs-current-prs.json`; historical PR medians remain unscaled.
Fresh unchanged-control elapsed ratios are 1.00024 v3 / 1.00156 native v4. All ordinary
encoded sizes and hashes match the retained writer.

| Policy | v3 decode | Native v4 decode | Native predicates | Native integer decode |
|---|---:|---:|---:|---:|
| nearer line | 0.9972x | 0.9967x | 0.9847x | 0.9964x |
| farther line | 0.9967x | 0.9978x | 0.9899x | 0.9813x |
| both lines | 0.9992x | 0.9931x | 0.9795x | 0.9778x |

There are 144 additional fixed-work counter records, 32 sampled flamegraphs and 36
disassembled functions. Every variant/tier's selected kernel bodies contain the expected
prefetch instructions; inspected v3 bodies contain no ZMM or opmask instructions. Counters
include amortized startup and fixture encoding, with about 250 ms of repeated decode per
version and three alternating repetitions. On native Sao OP-PH, both-line hints reduce L1
miss events by about 47%, but require about 6.9% more instructions and 4.3% more cycles.
On v3 Title PH the three cycle ratios are 0.9965/0.9978/0.9993 despite fewer L1 events.
These results do not support adding the hints to the retained kernels.

The audit is `merge-prefetch-final-audit.json`, with reproduction scripts in
`drivers-merge-prefetch`. All 42 Root library Rust files still match the measured retained
source `candidate-unaligned-packed`, SHA-256
`b18f7add71438477e8eeb24030fa9d67d30d570abb3128a8ea65258d225d8c48`.
No production Rust, writer, allocation policy or format changes are retained. Earlier
retained validation remains authoritative; no full MSAN pass is claimed. The broad 4x
goal remains unmet. The 19 PR heads and develop `f9ad9011` were checked at
2026-12-06 07:55:56 UTC.

The branch refresh at 07:56:55 UTC finds 102 names and 100 distinct heads.
`current-branches-source-coverage.json` records exact-head cached samples, local commit
presence, ancestry and source-path differences. Ancestry alone covers little here because
the branch histories diverge; it does not prove that alternatives are absent or merged.
`current-branches-routine-inventory.json` inspects the selected byte/tree/bitmap/codec/x86/
integer source paths at all 100 heads. Ninety-nine contain selected sources; one older
wire-only head has none. It verifies 237 unique local Git blobs, and missing local commits
use hash-checked frozen comparison sources. The initial inventory assertion rejected the
wire-only case; the corrected run records that absence explicitly without inventing code.
Fifteen x86 routine-name differences are review leads, not proof of missing functionality
or a claim that every alternative body was benchmarked. Histogram load/fold helpers match
the retained closures, and the #107 natural-flat alternative has the earlier measured
format-compatible adaptation above. The older general AVX2 nibble-popcount routine remains
a distinct lead for scoped investigation.

### General AVX2 bitmap population counts

The retained `candidate-avx2-popcount` imports the general nibble/SAD popcount from
`claude/project-thread-gbte5q` at `2d40354a`, with a measured 512-bit dispatch threshold.
It closes the distinct routine lead from the branch audit. Native AVX-512 population counts
remain first. Otherwise AVX2 plus POPCNT processes complete pairs of 32-byte vectors with
two nibble lookups per vector, adds byte counts, and reduces them with SAD. Existing word,
byte and masked-bit tails stay bounded by the exact initialized source. Smaller inputs
retain the existing POPCNT/scalar paths. No new CPU-feature flag or allocation is added.

Two standalone screens contain 972 and 1296 timing samples. They compare the four-accumulator
POPCNT baseline, the branch AVX2 kernel, a carry-save experiment, and a separately guarded
native VPOPCNT reference. All kernels pass independent exact-allocation/dirty-tail scalar
oracles, including ASAN. The AVX2 screen uses v3 code generation; the explicitly labeled
native reference calls its own AVX-512 target-feature function on this capable host.
At 2048 / 32768 bits the nibble kernel measures about 1.55x / 1.36x the scalar-word baseline.
Carry-save reaches about 1.70x at 32768 bits, but its larger whole-codec model is rejected.
Native VPOPCNT remains substantially faster and is preserved.

Three private policies test nibble lookup from 512 or 2048 bits and carry-save from 8192
bits with the 512-bit nibble prefix. They pass 123 std / 120 no_std tests and two targeted
native ASAN checks each. The initial nibble-only release builds reject unused test helpers;
fresh v2 sources restrict those helpers to tests and preserve the warning policy. Test-only
`rand` dependencies are restored after the snapshot builder strips them. No failed release
snapshot is timed. The prototype batch has 8064 byte and 528 auxiliary samples, plus a
960-sample odd/aligned query run using the identical external caller.

Each prototype and the final candidate is compared locally with all 19 unchanged PR heads
in `general-popcount-research-vs-current-prs.json` and the corresponding odd-query reports.
PR medians remain historical and unscaled; they were not collected simultaneously with
these batches. Final unchanged byte-control elapsed ratios to its archive are 1.00123 v3 /
1.00061 native v4. The retained final source has another 10,080 byte, 660 auxiliary and
480 odd/aligned query samples. All ordinary encoded sizes/hashes match the predecessor.

| Final paired workload | v3 | v4 with host extensions |
|---|---:|---:|
| Byte encode | 0.9991x | 0.9985x |
| Byte decode | 1.0006x | 0.9993x |
| Ten default query cases | 1.0078x | 0.9971x |
| Forty odd/aligned query cases | 1.0107x | 1.0016x |
| Twelve integer cases | 0.9990x | 0.9971x |
| Three hundred public constructors | 0.9989x | 1.0018x |

These are small v3 query gains, not a broad codec gain or completion of the 4x objective.
The native provider is unchanged; native timing differences must not be attributed to
executing the new AVX2 kernel. The source change is retained with the small measured
aggregate tradeoffs above. All 300 constructor trees per tier match byte-size/hash checks.

There are 96 prototype and 48 final controlled query counter records, with events disabled
during fixture setup, enabled after READY and disabled after DONE. Fixed handshake/timestamp
overhead is amortized by repeated queries. Eight final flamegraphs and fourteen disassembled
functions accompany the sixteen prototype graphs and thirty prototype functions. Selected
v3 bodies contain no ZMM or opmask instructions. Final v3 enum-odd queries measure 1.0096x
elapsed / 1.0087x cycle / 1.0156x instruction speedup; text-odd measures 1.0331x / 1.0311x /
1.0096x. Counts and profiles support the affected query improvement; ordinary decode samples
had shown general popcount to be only a small fraction of total runtime.

Raw short-run outliers remain in their archives. Additional alternating measurements give:

| Recheck | Short timing | Longer timing | Cycle ratio | Instruction ratio |
|---|---:|---:|---:|---:|
| Native DNA OP-PHA encode | 0.9412x | 0.9950x | 0.9979x | 1.0000x |
| v3 constructor 32 / width 0 / depth 10 | 0.9484x | 0.9980x | 0.9988x | 1.0000x |
| Native constructor 3 / width 0 / depth 3 | 0.9501x | 1.0152x | 1.0036x | 0.9974x |

Constructor/encode rechecks use nine 100 ms timings and five fixed-work counter repetitions.
The DNA case retains about 0.5% slower elapsed time and 0.2% more cycles, with unchanged
instructions. Nine further controlled 250 ms repetitions recheck the unaffected aligned
flag query: 1.0058x v3 / 0.9961x native elapsed, with essentially identical instructions.
Its original three-sample counter ratios 0.9716x / 0.9877x remain available. No raw samples
are replaced or normalized. Rechecks are in `general-popcount-*-rechecks.json`.

Clippy test-placement/literal fixes precede the frozen final snapshot. Root validation
passes 123 std / 120 no_std tests, four doctests, full ASAN in both configurations, both
Clippy configurations, MSRV 1.91, docs, workspace and formatting. Twenty-two targeted MSAN
tests actually execute, eleven per configuration, including the new physically exact
popcount oracle under native/minimum-v4/AVX2 caps in std. The prior LLVM23 AVX-512 scatter
shadow limitation still prevents a claimed full MSAN pass.

All 168 ASAN byte fixtures match native sizes/hashes; 720 actual constant/boolean streams
match the predecessor byte for byte; 672 goal-start cross-version reads pass; eighty actual
ASAN query cases pass the independent scalar oracle and match native fixture sizes/hashes.
No wire, marker, padding, version, writer, allocation or encoded-size change is introduced.

The fresh paired goal-start gains are 1.8011x encode / 1.3679x decode on v3 and 1.7301x /
1.1335x on native v4. Against develop `f9ad9011`, they are 2.0084x / 1.5255x and 2.1040x /
1.2301x. The broad 4x target remains unmet. All 19 PR heads and develop were rechecked at
2026-12-06 08:49:30 UTC. The main archive now has 116,928 rows across 58 versions, and the
auxiliary archive 7452 rows across 57 versions; historical rows are preserved unscaled.
The five default selectors now use the retained candidate.

`general-popcount-final-audit.json` records the validation, source/binary identity, timings,
tradeoffs and provenance; reproduction scripts are in `drivers-general-popcount`. All 42
Root library Rust files match the measured snapshot. Only `src/simd/mod.rs` and
`src/simd/x86.rs` differ from the predecessor. SHA-256 without the benchmark wrapper:
`2173a568bbffce21e831ddaedc7321d435ab39c451eb142cdc98cd75d85ba9a0`.

### Ordered raw-symbol encoding without changing streams

The retained `candidate-ordered-symbols` partitions original bytes on trusted ascending-symbol
trees when AVX2 is available and the full native AVX-512 LUT mapper is unavailable. Each
pivot rank becomes its original symbol, so binary and RawQuad classifiers produce the same
bits and counts. Sorted, contiguous Flat spans pack `symbol - first_symbol` directly; gapped
Flat spans keep the original global LUT mapping. The existing one-leaf root shortcut remains.
A runtime flag shares the recursive encoder; a separate helper keeps ordered setup out of
the general encoder's stack frame. Public checked encoding still rejects nonmembers and
invalid lengths without appending partial output.

This changes no writer policy, tree fitting, header, marker, padding, version or wire
interpretation. **336 ordinary full-stream comparisons and 720 constant/boolean comparisons
are byte-identical** to `candidate-avx2-popcount`. Both tiers pass all 36 narrow-alphabet and
36 wide-frequency-change size checks with zero growth. The reusable bitmap scratch may grow
from `2 * ceil(n / 8)` to `n` bytes for local Flat mapping: up to **24 KiB more** at the existing
32,768-byte maximum. This allocation change is retained; no larger block size is introduced.

The diagnostic census observes 38 eligible cases, 562 block attempts and 18,129,650 symbols
per tier, with 17,906,612 potential symbol mappings avoided. These counts include compressed
attempts before possible raw fallback and are not a speedup prediction. The frozen candidate
measures **1.1382x** across those eligible encode cases. Census artifacts are
`ordered-symbol-census.json` and `ordered-symbol-census-summary.json`.

Five prototype designs and the cleaned final source were measured on all 168 byte cases per
operation and tier, with three samples. Ratios against fresh unchanged controls are:

| Design | v3 encode | v3 decode | Native v4 encode | Native v4 decode |
|---|---:|---:|---:|---:|
| `probe-ordered-raw-v2` | 1.0196x | 0.9995x | 0.9959x | 0.9953x |
| `probe-ordered-isolated` | 1.0277x | 0.9989x | 0.9986x | 0.9957x |
| `probe-ordered-gated` | 1.0183x | 1.0004x | 0.9927x | 0.9973x |
| `probe-ordered-runtime` | 1.0303x | 1.0009x | 0.9959x | 0.9947x |
| `probe-ordered-inline` | 1.0194x | 1.0015x | 0.9935x | 0.9959x |
| `candidate-ordered-symbols` | 1.0317x | 1.0007x | 0.9970x | 0.9950x |

The duplicated isolated encoder avoids the initial generic DNA regression, but duplicates
the recursive writer. The runtime flag retains that gain with shared source. Outlining and
forced inlining do not rescue the const-generic variant's 6–8% DNA loss. The initial prototype
also replaced the native mapper; native results did not justify keeping that dispatch.
The final default-dispatch comparison has **10,080 byte samples, 660 auxiliary samples and
480 odd/aligned predicate samples**. The five prototype pairs add 20,160 byte and 1,320
auxiliary samples. Every candidate is compared locally against all 19 unchanged open PR
heads in `ordered-raw-research-vs-current-prs.json`. Historical PR medians are unscaled and
were not measured contemporaneously with these batches; fresh control drift stays separate.

A separate **2,016-sample minimum-v4 pair** disables optional VBMI/VBMI2, GFNI, BITALG and
VPOPCNT dispatch using the existing compile-time cap. It measures **1.0140x encode /
1.0007x decode**, all 168 streams matching the native hashes and sizes. These results are
separate from native v4, which uses this host's optional extensions. The build flags and
binary hashes are in `ordered-raw-min-v4-builds.json`.

Fixed-work counters and sampled profiles confirm the V3 instruction reduction:

| Encoder case | Elapsed speedup | Cycle speedup | Instruction speedup |
|---|---:|---:|---:|
| v3 os | 1.2700x | 1.2697x | 1.1748x |
| v3 dickens | 1.2075x | 1.2100x | 1.1275x |
| v3 nci | 1.1495x | 1.1502x | 1.1142x |
| v3 dna | 1.0114x | 1.0112x | 1.0000x |
| v4 dickens | 0.9917x | 0.9910x | 0.9972x |

There are 72 final counter records, sixteen cycle/L1-event flamegraphs and 68 disassembled
functions, plus 72 prototype counters and sixteen prototype flamegraphs. Selected V3 bodies
contain no ZMM/opmask instructions. L1 event names are generic PMU cache events, not claimed
to count only retired demand reads. On Dickens V3, global mapping falls from 18.92% of sampled
cycles to a small local fallback. Evidence is `ordered-raw-final-counters.json`,
`ordered-raw-final-flame-index.json` and `ordered-raw-final-assembly-index.json`.

**Measured regressions remain.** Ten longer rechecks retain all original short rows:
Calgary OP-PHA V3 decode is 0.9358x elapsed / 0.9609x cycles; an identical external fixture
still gives 0.9603x / 0.9586x. Removing writer setup therefore does not remove that loss.
Mozilla OP-PH native encode rechecks at 0.9713x / 0.9699x. The native uniform31 PHA integer
outlier recovers from 0.8615x to 0.9911x / 0.9984x. Six native constructor rechecks range
0.9463–0.9981x elapsed, despite essentially identical instruction counts and serialized trees.
The 40-case odd/aligned query suite is 0.9929x V3 / 1.0036x native. Mozilla OP-PHA Lt128 at
block size 32,767 remains 0.9220x elapsed in nine controlled ROI repetitions, while cycles are
0.9933x and instructions 0.9995x; the cause of the elapsed/counter gap is unproven. This is
not treated as a cleared regression. See `ordered-raw-outlier-rechecks.json` and
`ordered-raw-layout-rechecks.json`. The tradeoff is the V3 and minimum-v4 encode gain against
small aggregate native losses and these individual query/constructor/decode losses.

Fresh comparisons with the original goal-start and current develop are:

| Tier | Baseline | Encode speedup | Decode speedup |
|---|---|---:|---:|
| v3 | `goal-start` | 1.8615x | 1.3690x |
| v3 | `base-f9ad9011` | 2.0744x | 1.5262x |
| v4 | `goal-start` | 1.7251x | 1.1274x |
| v4 | `base-f9ad9011` | 2.0990x | 1.2237x |

The broad **4x objective remains unmet**. Maximum ordinary encoded-size growth since
goal-start remains 0.6059%; this iteration adds zero. The retained candidate beats each
of the 19 locally measured current PR heads geometrically on both byte operations and tiers;
it does not win every individual case. The branch inventory remains 102 names / 100 heads.
The previous selected-hotpath routine inventory still applies; this does not claim that
all branches were benchmarked or every function body reviewed.

Validation of the exact frozen source passes **125 std / 122 no_std tests**, four doctests,
both Clippy configurations, full ASAN in both feature configurations, Rust 1.91 checks,
docs, workspace and formatting. All **336 ASAN corpus round trips** match native hashes;
all 672 goal-start cross-reads and 80 ASAN odd-query scalar oracles pass. All 300 public
constructor trees per tier match. **26 actual targeted MSAN tests pass**, including both
new encoder oracles under Native/minimum-v4/AVX2 caps in std. Their test-tree weights are
scaled exactly by 2^32 to select the supported scalar u64 constructor and preserve exact
alphabetic splits: the first MSAN run hit the previously reproduced u32 AVX-512 DP
scatter-shadow issue before reaching encoding. No sanitizer suppression or production
constructor change is used, and no full MSAN-suite pass is claimed. The initial report is
preserved in `msan-ordered-raw-initial-constructor-shadow-failure.log`.

The first prototype missed the integer caller's new argument and did not compile. A copied
snapshot later lacked its stripped test-only rand dependency; it was restored, and all four
follow-up prototypes passed 124 std / 121 no_std tests. Initial Clippy diagnostics were fixed
before freezing. Test-only MSAN recovery uses a fresh final label; earlier sources and raw
results remain immutable. Root's 42 Rust files match the measured snapshot, SHA-256 without
the benchmark wrapper: `3bc6b5233889c6c89ca078cbf7391c0fa4309339d5fbdb6023ab98ead39a7d44`.

`ordered-raw-final-audit.json` records provenance. Archives now contain 118,944 byte rows
and 7,584 auxiliary rows; prior archive prefixes are preserved byte for byte. Five default
comparison/check selectors use the new candidate. Reproduction drivers are archived in
`target/x86-prs/drivers-ordered-raw`. No PGO or LTO default is introduced.

## RawQuad writer cursor counts and paired C baselines (2026-12-06)

This iteration retains `candidate-quad-writer`, an execution-only RawQuad encoder change. The new AVX2 backend classifies 32 input bytes at once and uses existing eight-byte stable shuffle tables to compact active output streams. The native backend uses 64-byte AVX-512 byte compression. Eight production emit-mask specializations recover all four exact quadrant counts from the active stream cursors and one or two bitplane totals. AVX2 handles a remaining 16-byte group inline, then at most 15 scalar bytes; native AVX-512 handles its partial final group with bounded masked loads and bitmap stores. Unsupported masks, short inputs and unavailable features retain the existing kernels. No new CPU feature requirement is imposed on the general API.

The count identity is exact: single-active-stream shapes need that cursor plus both bitplane totals; the supported two-active-stream shapes need the two cursors plus the first bitplane total. This removes redundant per-quadrant population counts without changing stable stream order, pivot comparisons, padding, tree decisions or encoded bytes. Existing distinct output allocations and 64-byte trailing slack are retained. The codec module still forbids unsafe code; intrinsics remain in SIMD modules.

The untimed writer census measured 4,841 actual RawQuad calls and 9,546,572 symbols per ISA tier across 69 of 168 cases, including attempts later rejected for binary/raw fallback. Only masks 1, 2, 4, 8, 5, 6, 9 and 10 occurred; about 56% of the symbol traffic used one active stream. This diagnostic snapshot was never used as a timing result.

Two isolated microbenchmark batches contain 4,320 and 5,040 rows. Independent scalar oracles checked 230,400 and 268,800 calls, including unaligned sources, physical-end boundaries, output canaries and all masks; the refined batch also passed ASAN and instrumented-std MSAN. Sparse eight-byte compaction looked strongest in the synthetic tests (3.81x kernel geomean), but its guards lost to unconditional eight-byte compaction in the actual codec. Synthetic lengths were multiples of 32/64; full-codec results exposed the importance of bounded inline tails. No kernel-only speedup is presented as an end-to-end gain.

All five whole-codec prototypes and the final candidate were compared locally against all 19 pinned open PRs, using the existing immutable PR measurements without rescaling them. Their heads and develop were checked again at 2026-12-06 10:50:23 UTC. They are unchanged. The earlier branch inventory remains 102 names / 100 heads; this does not claim that every branch was benchmarked or every function body reviewed. Fresh prior-candidate controls record drift separately.

| Model | v3 encode | v3 decode | native v4 encode | native v4 decode |
| --- | ---: | ---: | ---: | ---: |
| probe-quad-writer-marg8 | 1.027216x | 1.000482x | 0.997927x | 0.999905x |
| probe-quad-writer-sparse8 | 1.024678x | 1.000234x | 0.998581x | 0.999686x |
| probe-quad-writer-native | 1.000489x | 0.999716x | 0.999563x | 1.002315x |
| probe-quad-writer-combined | 1.025736x | 0.999047x | 1.001855x | 1.000844x |
| probe-quad-writer-inline-tails | 1.028369x | 0.999074x | 1.006772x | 1.000069x |
| candidate-quad-writer | 1.029269x | 0.999276x | 1.004922x | 1.000430x |

The prototype batches contain 18,144 byte rows and 1,188 auxiliary rows. The final paired batch contains 10,080 byte rows and 660 auxiliary rows, with 168 byte cases per operation per tier, 10 predicates and 12 integer cases. Inputs, 512-KiB cap, six byte modes, 32,768-byte blocks and 131,072-byte segments remain unchanged. CPU4 is pinned; builds, timings and profiles are sequential. Rust 1.100.0 / LLVM 23.1.5, default release codegen units, frame pointers, no default PGO or LTO. v3 masks native AVX-512 dispatch and libc AVX-512. Native v4 retains optional host features; strict minimum-v4 is measured separately.

| Comparison | v3 encode | v3 decode | native v4 encode | native v4 decode |
| --- | ---: | ---: | ---: | ---: |
| goal-start | 1.914451x | 1.368348x | 1.731863x | 1.128615x |
| base-f9ad9011 | 2.133149x | 1.524913x | 2.108877x | 1.223810x |
| Slowest geometric comparison among current PRs | 1.893018x | 1.367603x | 1.938988x | 1.108929x |

The final auxiliary geomeans are v3 predicates 0.999966x / integers 0.997350x, and native v4 predicates 1.001224x / integers 0.992350x. The separate 40-case odd-block suite is 1.000900x v3 / 1.001503x v4. Strict minimum-v4 is 1.034954x encode / 1.000004x decode against the prior candidate. These are geometric comparisons, not wins on every case.

Hardware validation contains 72 fixed-work counter records, 16 cycle/L1 flamegraphs and 77 selected disassemblies. The selected v3 functions contain no ZMM or mask-register instructions. Generic aggregate cache events were previously observed returning zero, but L1-specific events were validated as responsive; the L1 event names do not prove exclusive retired-demand-load semantics. Counter runs include amortized process/fixture setup, and sampled profiles are not controlled encode-only regions.

| Fixed-work encode case | v3 cycles speedup | v3 instructions speedup | native v4 cycles speedup | native v4 instructions speedup |
| --- | ---: | ---: | ---: | ---: |
| os | 1.140438x | 1.220616x | 1.014237x | 1.045704x |
| nci | 1.016857x | 1.009030x | 1.011725x | 1.001295x |
| title | 1.012796x | 1.000206x | 0.989409x | 0.999753x |
| dickens | 1.146867x | 1.265596x | 1.012987x | 1.038331x |
| dna | 1.442720x | 1.741567x | 1.071711x | 1.185597x |
| mozilla | 1.021599x | 1.043553x | 1.005156x | 1.005888x |

Every final byte/auxiliary/odd/constructor/minimum-v4 case slower by more than 5% received nine alternating >=100-ms repetitions and five >=250-ms fixed-work counter samples. Calgary OP-PHA decoding was included even if absent from the short outlier list. Raw short results are retained. Rechecks use the same frozen source; a favorable longer result never overwrites an earlier measurement.

| Recheck | elapsed speedup | cycles speedup | instructions speedup |
| --- | ---: | ---: | ---: |
| v3 constructor {'symbols': 32, 'width': 1, 'depth': 10} | 0.958062x | 0.955371x | 1.000000x |
| v3 constructor {'symbols': 160, 'width': 1, 'depth': 8} | 0.943289x | 0.946391x | 0.999997x |
| v4 int ['wide56', 'op-pha'] | 0.994369x | 0.994765x | 1.000000x |
| v4 constructor {'symbols': 5, 'width': 2, 'depth': 3} | 0.974963x | 0.968238x | 1.000000x |
| v4 constructor {'symbols': 128, 'width': 1, 'depth': 8} | 0.967908x | 0.964328x | 1.000000x |
| v4 constructor {'symbols': 160, 'width': 1, 'depth': 8} | 0.952499x | 0.946751x | 0.999966x |
| v3 byte ref.calgary_pic op-pha decode | 0.993358x | 0.995966x | 1.000021x |
| v3 Mozilla OP-PHA Lt128 block32767 | 0.994787x | 0.993425x | 1.000000x |
| v3 Calgary OP-PHA decode fixedexternalfixture | 0.998750x | 1.001823x | 0.999913x |

The extra Mozilla odd-block query check excludes setup using the perf READY/DONE handshake; its elapsed time and counters come from the same ROI runs. The extra Calgary check decodes one identical external fixture to remove version-dependent encoder setup. Persistent losses or elapsed/counter discrepancies remain tradeoffs; they are not discarded as noise.

The new paired C runner compares the four shared Huffman modes (PH, PHA, auto and exact). C has no equivalent alphabetic OP mode, so OP is excluded only from C comparisons. The C source is the repository-pinned `MarcinZukowski/pivco-huffman` commit `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, verified at HEAD with no tracked edits. Initial CMake builds silently used GCC 11.5 despite the upstream GCC 14 recommendation. Those results remain archived but are superseded by explicit `/usr/bin/gcc14-gcc` 14.2.1 / gcc14-c++ builds, with actual CMake compiler paths verified. C Release/O3 uses its own per-kernel ISA flags; C profiling, PGO and LTO are disabled. The runner checks the actual C primitive name through FFI.

Both implementations run in one process on the same inputs, alternate first side in three paired >=25-ms samples per operation, and verify independent complete round trips. Output allocation capacity is amortized on both sides. Raw samples, encoded hashes, actual container sizes, compiler flags and binary hashes are retained. Encoded byte identity between C and Rust is not assumed. The C tables are `x86_avx2_intel` for v3 and `avx512_spr_gnr` for native v4. Strict minimum-v4 caps Rust to F/BW/DQ/VL and uses the C AVX2 backend because the C native table needs VBMI2.

| C comparison, final candidate | encode speedup | decode speedup | Rust/C encoded size, geomean | cases with Rust size <= C |
| --- | ---: | ---: | ---: | ---: |
| 512-KiB cap, v3, all 112 | 2.296711x | 1.759421x | 0.929079 | 44/112 |
| 512-KiB cap, v3, text/binary 88 | 1.913153x | 1.568316x | 0.995405 | 23/88 |
| 512-KiB cap, v4, all 112 | 1.830958x | 1.615328x | 0.929079 | 44/112 |
| 512-KiB cap, v4, text/binary 88 | 1.710526x | 1.380543x | 0.995405 | 23/88 |
| whole files, v3, all 112 | 2.214584x | 1.714588x | 0.929190 | 37/112 |
| whole files, v3, text/binary 88 | 1.830799x | 1.518210x | 0.995556 | 16/88 |
| whole files, v4, all 112 | 1.777711x | 1.599145x | 0.929190 | 37/112 |
| whole files, v4, text/binary 88 | 1.645881x | 1.364641x | 0.995556 | 16/88 |
| whole files, minimum-v4, all 112 | 2.588054x | 1.783747x | 0.929190 | 37/112 |
| whole files, minimum-v4, text/binary 88 | 2.158639x | 1.576605x | 0.995556 | 16/88 |

Whole-file comparisons use the same 28 original inputs, including files up to 8 MiB. These complement the standard capped corpus. Integer columns materially improve the all-input size/speed geomeans; the text/binary subset is reported separately. Maximum individual Rust-over-C size growth is 1.641148%. The retained SIMD writer preserves all preceding Rust bytes, so it introduces none of this size difference. The two-times-C objective at the same compression is still unmet: decoder geomeans are below 2x and some streams are larger. Native PHA-exact SearchPhrase/URL/JSON decoding is a useful near-size-matched next profiling target.

Validation of the exact source passes **126 std / 123 no_std tests**, four doctests, both Clippy configurations, full ASAN in both feature configurations, Rust 1.91 checks, docs, workspace and formatting. All 336 ASAN corpus round trips match native hashes; all 672 goal-start cross-reads and 80 ASAN odd-query scalar oracles pass. All 300 public constructor trees per tier match. **28 actual targeted MSAN tests pass**, including the new independent RawQuad oracle. No full MSAN-suite pass is claimed because of the independently reproduced LLVM 23 u32 AVX-512 DP scatter-shadow issue described above; no sanitizer suppression is used.

All 1,056 ordinary/stress wire comparisons are byte-identical to the prior candidate, and 72 distribution-change guards show zero growth. This phase changes no format fields, markers, padding, writer policy or allocation policy. Maximum ordinary size growth since goal-start remains 0.605883%. The broad 4x objective remains unmet.

Initial Clippy diagnostics in the extracted prototype modules were corrected before freezing, without suppressing lints. A temporary helper filename mismatch was repaired while the final sequential pipeline continued; no measured Rust source was changed or active benchmark restarted. The exact 44 Root Rust files match the immutable candidate snapshot, SHA-256 without its benchmark wrapper: `433c11562c6163ebff7f1c47e069d528a79d9f89965f06b27edd1117287a6667`.

`quad-writer-final-audit.json` records provenance. Archives now contain 120,960 byte rows and 7,716 auxiliary rows; prior prefixes are preserved byte for byte. Six comparison/check selectors use this candidate. Reproduction drivers are archived in `target/x86-prs/drivers-quad-writer`.

```bash
source /tmp/pivco-study-env
python3 scripts/compare-c-baseline.py --versions candidate-quad-writer --tiers v3 v4 --max-bytes 524288 --result FRESH-C-PREFIX
python3 scripts/compare-c-baseline.py --versions candidate-quad-writer --tiers v3 v4 minimum-v4 --max-bytes 0 --result FRESH-C-WHOLE
```

## Native decode windows, branch-free child bits, and C allocation controls (2026-12-06)

This iteration retains `candidate-decode-window`. Native two-stream merging uses a physical-capacity window to move source bounds checks out of the hot 128-output loop. Each cursor advances by at most one byte per output, so a window bounded by the remaining output, left-source and right-source capacities bounds every full source load independently of the bitmap contents. Windows contain at least four batches (512 outputs); the original bounded 128/64-output loops and clamped tail handle short runs and the end. All source loads still precede the possibly overlapping stores of their batch. The decoder still verifies the exact returned bitmap count and tail padding.

The fused three-leaf backend reads the same guarded nine-byte child window, represents it as a u128, shifts by the child bit offset, and truncates to u64. LLVM emits SHRD, removing the alignment-dependent branch and paired shifts. The existing AVX-512 feature gates, BMI2 deposit, count checks and bounded scalar tail remain. The AVX2 parent-first-blend and AVX2 capacity variants are not retained. No PGO, LTO, format, writer-policy or allocation-policy change is introduced.

Fresh C/Rust decoder profiles use the original paired runner's identical encoded fixture hashes. Counter measurements and sampled profiles are disabled during fixture loading, verification and warm-up, enabled after READY, then disabled after DONE. Fixed handshake/timestamp/status overhead is amortized. The initial study contains 60 controlled counter records, 84 longer controlled records, 16 cycle/L1 frame-pointer flamegraphs and three supplemental C DWARF flamegraphs. C Release omits frame pointers; the DWARF profiles use a 16-KiB stack dump and can truncate above large parent frames. Flat self samples identify the native two-stream merge at about 54–57% of Rust text decoding, with the three-leaf merge about 20% on SearchPhrase.

The apparent wall-time/user-cycle disagreement was investigated instead of rescaling either result. In the fixed-fixture process, C incurs about 15 minor page faults per JSON decode and 20 per SearchPhrase decode; Rust is near zero. A separate process-time check measures JSON C at 0.79 s user + 0.19 s system versus Rust at 0.98 s user + approximately zero system. Kernel PMU access is restricted by perf_event_paranoid=2, and ptrace of the tracing process's own child is unavailable; task-clock, page-fault counters and /usr/bin/time provide independent evidence. These restrictions do not block the user-only hardware measurements.

Applying `glibc.malloc.mmap_threshold=33554432:glibc.malloc.trim_threshold=33554432` equally to both sides removes those repeated C faults. This is a diagnostic allocator control, not a production or benchmark-default setting. It explains why a fresh fixed-fixture harness differs from the original paired runner's allocation history. The original C baselines and all short/long results remain unchanged.

| Allocator control | Rust ns/decode | C ns/decode | C minor faults/decode |
| --- | ---: | ---: | ---: |
| json / default | 39872.4 | 51208.9 | 15.000149 |
| json / heap-reuse | 39993.5 | 35675.1 | 0.000825 |
| search / default | 191583.2 | 203063.7 | 20.000578 |
| search / heap-reuse | 192494.7 | 174066.6 | 0.002047 |

Thirteen immutable prototypes were investigated, plus a repeated measurement of the minimal SHRD model. The isolated three-leaf study tries branch-free extraction, parent-first blends, both together, and paired groups. The first capacity study checks once whether both physical input capacities cover the entire operation, trying native 128/256-output batches and AVX2 256-output batches. That requirement is conservative; AVX2 also loses about 0.4% over the suite. Adaptive windows retain the existing batch sizes and amortize bounds checks over a bounded run. Finally, the native window and SHRD changes are combined, with and without the AVX2 blend reorder.

The prototype batches contain 36,288 byte rows and 2,376 auxiliary rows. Every prototype is locally compared to all 19 pinned open PRs using their unscaled historical medians. Current PR heads and develop are rechecked at 2026-12-06 12:07:34 UTC. Fresh retained-candidate controls report drift separately. All 102 branch names / 100 heads were rechecked at 2026-12-06 11:58:44 UTC and remain unchanged. The prior selected-hotpath routine inventory applies; this does not claim that every branch was benchmarked or every function body reviewed.

| Model | v3 encode | v3 decode | native v4 encode | native v4 decode |
| --- | ---: | ---: | ---: | ---: |
| probe-threeleaf-shrd | 0.999590x | 0.999602x | 0.999980x | 1.004364x |
| probe-threeleaf-parent-first | 0.999092x | 1.000007x | 0.999366x | 0.999605x |
| probe-threeleaf-shrd-parent | 0.999852x | 0.999686x | 1.001027x | 1.004178x |
| probe-threeleaf-pair-shrd-parent | 0.999580x | 0.999519x | 1.002934x | 1.005475x |
| probe-merge-capacity-128 | 0.999586x | 0.998836x | 0.997587x | 1.004547x |
| probe-merge-capacity-256 | 1.000600x | 1.000114x | 0.995695x | 1.001233x |
| probe-merge-capacity-avx2 | 0.999433x | 0.995816x | 0.999652x | 1.003509x |
| probe-merge-capacity-both | 0.999747x | 0.995579x | 1.001802x | 1.003606x |
| probe-merge-window-native | 0.999986x | 0.999493x | 1.000783x | 1.005827x |
| probe-merge-window-avx2 | 0.997627x | 0.998735x | 0.999140x | 1.002644x |
| probe-merge-window-both | 0.999014x | 0.999078x | 1.000432x | 1.004685x |
| probe-decode-window-shrd | 1.000985x | 0.999760x | 1.001175x | 1.008461x |
| probe-decode-window-shrd-avx2 | 1.000881x | 1.000395x | 1.001308x | 1.007672x |
| candidate-decode-window | 1.000087x | 1.000019x | 1.000966x | 1.008281x |

The final batch contains 10,080 byte rows and 660 auxiliary rows, with 168 byte cases per operation per tier, 10 predicates and 12 integer cases. The standard corpus, 512-KiB cap, six byte modes, 32,768-byte blocks and 131,072-byte segments are unchanged. Rust 1.100.0 / LLVM 23.1.5, default release codegen units, debug1 and frame pointers; CPU4 is pinned and CPU-heavy work is sequential. v3 masks native AVX-512 dispatch and libc AVX-512. Native v4 keeps host optional extensions; strict minimum-v4 is measured separately.

| Fresh comparison | v3 encode | v3 decode | native v4 encode | native v4 decode |
| --- | ---: | ---: | ---: | ---: |
| goal-start | 1.914492x | 1.367957x | 1.732429x | 1.137122x |
| base-f9ad9011 | 2.135520x | 1.526702x | 2.113215x | 1.234266x |
| Minimum geometric speedup over any current PR | 1.890966x | 1.366110x | 1.939298x | 1.116807x |

Strict minimum-v4 versus the predecessor is 1.000119x encode / 1.002690x decode. Predicate/integer geomeans are v3 0.998969x / 1.000769x and native v4 1.003873x / 0.997258x. The separate 40-case odd-block suite is 0.999779x / 0.999936x. These are geometric comparisons, not individual-case guarantees.

The four-version prototype control uses 120 setup-excluded counter records. On native text, windows reduce instructions by about 7–10%, but cycles are mostly flat outside SearchPhrase. The minimal SHRD change alone gives about 3% fewer SearchPhrase cycles in that harness. The combined final source therefore receives its own controlled measurement: 72 records, 16 cycle/L1 flamegraphs and 100 selected disassemblies. Selected v3 Rust functions contain no ZMM or mask-register instructions. The index also includes unused C AVX-512 reference functions from the linked C executable; its v3 runtime table is independently checked as AVX2. L1-specific events are responsive, but their names do not prove exclusive retired-demand-load semantics. Sampled execution times are not used as speed claims.

| Final controlled decode | v3 cycles speedup | v3 instructions speedup | native v4 cycles speedup | native v4 instructions speedup |
| --- | ---: | ---: | ---: | ---: |
| search | 0.999994x | 1.000000x | 1.025809x | 1.135215x |
| url | 0.999714x | 0.999980x | 1.002074x | 1.103099x |
| json | 0.998328x | 1.000000x | 1.007131x | 1.096575x |
| dickens | 0.996586x | 1.000000x | 0.995645x | 1.072483x |
| title | 0.998132x | 1.000017x | 0.998976x | 1.082651x |
| dna | 0.998808x | 1.000000x | 1.001052x | 0.999988x |

Every final byte, auxiliary, odd-block, constructor or minimum-v4 case slower by more than 5% receives nine alternating >=100-ms repetitions plus five >=250-ms fixed-work counter samples. Original short rows are retained. The known Calgary case is checked even when it is absent from short outliers. Additional Mozilla query ROI and Calgary fixed-external-fixture checks use the same frozen source.

| Longer recheck | elapsed speedup | cycles speedup | instructions speedup |
| --- | ---: | ---: | ---: |
| v3 constructor {'symbols': 8, 'width': 0, 'depth': 9} | 1.004225x | 1.013110x | 1.000000x |
| v3 byte ref.calgary_pic op-pha decode | 0.994844x | 0.995301x | 1.000000x |
| v3 Mozilla OP-PHA Lt128 block32767 | 1.004869x | 1.004848x | 1.000000x |
| v3 Calgary OP-PHA decode fixedexternalfixture | 0.992688x | 0.992975x | 0.999854x |

The C comparison uses the unchanged repository pin `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, verified tracked-clean; explicit GCC 14.2.1 / gcc14-c++ and actual CMake compiler paths, profiling OFF, Release/O3 with per-kernel flags and no PGO/LTO. Four shared PH/PHA/auto/exact modes use the same-process paired runner, alternating first side in three >=25-ms samples per operation and verifying both complete round trips. C has no alphabetic OP mode. C tables are x86_avx2_intel for v3 and avx512_spr_gnr for native v4. Strict minimum-v4 caps Rust to F/BW/DQ/VL and uses C AVX2 because the native C table requires VBMI2. All final C runs use the default allocator; the diagnostic heap tunable above is not applied.

| Final C comparison | encode speedup | decode speedup | Rust/C size geomean | Rust size <= C |
| --- | ---: | ---: | ---: | ---: |
| 512-KiB cap / v3 / all112 | 2.298932x | 1.761811x | 0.929079 | 44/112 |
| 512-KiB cap / v3 / text/binary88 | 1.916908x | 1.572388x | 0.995405 | 23/88 |
| 512-KiB cap / v4 / all112 | 1.840972x | 1.602479x | 0.929079 | 44/112 |
| 512-KiB cap / v4 / text/binary88 | 1.731624x | 1.378804x | 0.995405 | 23/88 |
| whole files / v3 / all112 | 2.220087x | 1.705701x | 0.929190 | 37/112 |
| whole files / v3 / text/binary88 | 1.832655x | 1.517568x | 0.995556 | 16/88 |
| whole files / v4 / all112 | 1.778826x | 1.606438x | 0.929190 | 37/112 |
| whole files / v4 / text/binary88 | 1.645185x | 1.369438x | 0.995556 | 16/88 |
| whole files / minimum-v4 / all112 | 2.564324x | 1.784600x | 0.929190 | 37/112 |
| whole files / minimum-v4 / text/binary88 | 2.133157x | 1.578658x | 0.995556 | 16/88 |

Whole files include the same 28 original inputs up to 8 MiB. Integer columns materially affect the aggregate size/speed means; the text/binary subset is reported separately. Maximum individual Rust-over-C size growth remains 1.641148%. The retained decoder changes introduce none of that difference: all 1,056 ordinary/stress wire comparisons are byte-identical to the predecessor, and all 72 distribution-change guards show zero growth.

Validation of the exact source passes **127 std / 124 no_std tests**, four doctests, both Clippy configurations, full ASAN in both feature configurations, Rust 1.91 checks, docs, workspace and formatting. All 336 ASAN corpus round trips match native hashes; all 672 goal-start cross-reads and 80 ASAN odd-query scalar oracles pass. All 300 public constructor trees per tier match. **32 actual targeted MSAN tests pass**, including the new source-capacity/overlap oracle and the changed three-leaf path. No full MSAN-suite pass is claimed because of the independently reproduced LLVM 23 u32 AVX-512 DP scatter-shadow issue described above; no sanitizer suppression or production constructor workaround is used.

The scalar oracle covers capacities k-1/k/k+64, physical source ends, offsets 0/63, complete vector and tail boundaries, all-zero/all-one/mixed/skewed masks, two in-arena overlap orientations and every byte outside the exact output. Capacity-verification copies are proven identical to their measured library sources except for an appended cfg-test oracle. Initial prototype ASAN compilation stopped after the common builder stripped test dependencies; test-only rand was restored and the required tests actually ran. Initial Root Clippy found two inclusive-range style issues, fixed before freezing without relaxing lints.

The exact 44 Root Rust files match the immutable measured snapshot. SHA-256 without its benchmark wrapper: `4d4876402e6ab1c8095731dc8790470b52363723ebe25dd73eec7e90274f751e`. This phase changes no format fields, markers, padding, writer policy or allocation policy. Maximum ordinary size growth since goal-start remains 0.605883%. **The broad 4x and two-times-C-at-the-same-compression goals remain unmet.**

`decode-window-final-audit.json` records provenance. Archives now contain 122,976 byte rows and 7,848 auxiliary rows, preserving earlier prefixes byte for byte. Six comparison/check selectors use this candidate. Reproduction drivers are archived in `target/x86-prs/drivers-decode-window`.

## Stream-cursor prefixes and serialized-subtree census (2026-12-06)

Four native two-stream prototypes precompute exclusive right-stream cursors as u16 offsets,
using either scalar POPCNT or eight-lane VPOPCNTQ and a vector prefix scan. The merge then
processes two or four independent 64-output groups. The bounded prefix array occupies 1,026
bytes, or 1,040 bytes including struct alignment. Short physical sources use the retained
clamped kernel. The logical bitmap tail is masked independently of extra initialized bytes.

All four are rejected. The 1,750-row isolated comparison gives geometric speedups of
0.8790x / 0.8188x / 0.8839x / 0.8197x for scalar2/vector2/scalar4/vector4. The independent
scalar oracle checks 10,080 calls in each of ordinary, ASAN and instrumented-std MSAN builds,
covering exact physical ends, k-1/k/k+64 capacities, extra bitmap bytes, offsets, canaries and
both in-arena overlap orientations. All pass. The extra bitmap pass and prefix loads still
cost more than the retained cursor dependencies.

The paired whole-codec batch contains 10,080 byte rows and 660 auxiliary rows. Native decode
speedups are 0.945779x / 0.940180x / 0.944799x / 0.941648x; v3 is effectively unchanged.
All ordinary encoded hashes and sizes match the retained writer. Each complete model is
compared locally with all 19 unchanged open PR heads using their unscaled historical medians,
with fresh retained controls reported separately. Evidence is `prefix-cursor-models*`,
`prefix-cursor-micro*`, `prefix-cursor-research-vs-current-prs.json` and
`prefix-cursor-research-audit.json`. No prefix-cursor change is retained.

An untimed inspector census measures actual serialized descendant fields and logical symbol
spans in all 168 retained corpus encodings, verifying identical sizes and hashes. Replacing
eligible ragged subtrees with fixed-width ranks is only a cost/work estimate; no new marker,
writer or reader is implemented. With power-of-two leaf counts 4..128 and zero estimated
growth, selected non-overlapping nodes remove 0.312% of conceptual trace outputs, or 0.209%
with a 12-byte per-node alignment allowance. Allowing non-power-of-two leaf counts 3..128
and a 0.5% estimated container budget selects 1,953 nodes and removes 2.643% on average;
limiting spans to 512 values reduces that estimate to 0.510%.

The latter selection charges positive byte costs plus 12 bytes per selected node, without
crediting estimated savings. Weighted interval DP with a Lagrange penalty finds feasible
selections; it does not prove a maximum. Conceptual trace outputs include existing fused
paths and are neither executed kernel work nor speedup estimates. A real writer would need
an actual whole-block size guard including alignment, explicit feature negotiation and
validation of unused rank codes. This census does not rule out other formats. Evidence is
`subtree-flat-census-v3.tsv`, `subtree-flat-census-summary.json` and
`subtree-flat-budget-summary.json`. No format change follows from this diagnostic.

## Bounded periodic lookup tables for native 512-value flat groups (2026-12-06)

This iteration retains `candidate-flat-periodic512`. Only the native 512-value vertical decoder changes. For flat depths 2..5 it repeats the `2^d` valid symbols throughout a 64-byte lookup table. VPERMB observes only the low six index bits, so the repeated tables make bits above the code irrelevant. Depth 6 uses the original complete table; depth 7 uses two tables and VPERMI2B ignores bit 7. Native 128-value groups and horizontal tails keep their preceding implementations.

Full-code masks are omitted only immediately before the 512-group lookups. Partial cross-byte masks and field composition remain unchanged. No explicit ternary field rewrite is retained. The existing F/BW/VL/VBMI gates and exact source/output bounds remain. No format, writer, allocation, PGO, LTO or default block-size change is introduced.

The isolated seven-model lookup comparison has 8,232 timing rows. The periodic-only 512-value kernel is 1.053902x faster geometrically in that study. The combined ternary variant reaches 1.100454x across all measured layouts, but is rejected below. Normal, ASAN and instrumented-std MSAN each pass 12,096 independent scalar-oracle calls across all seven lookup models, including exact source ends, offsets 0/63, dirty unused bits, arbitrary complete symbol tables and output canaries. These isolated gains do not predict the whole-codec result.

The original 512-value native function occupies 2,235 bytes in the probe binary, versus 2,075 with periodic tables. Its static AND count falls from 42 to 16. The rejected explicit-ternary variant reaches 1,863 bytes and zero ANDs, illustrating why fewer instructions alone do not decide retention. Static counts sum all depth branches and are not dynamic instruction counts. Prototype controlled counter records and 52 cycle/L1 flamegraphs cover native lookup, AVX2 compact-shuffle studies and the rejected full-source candidate. The controlled predicate studies are reported separately. Fresh final-source profiles below provide the retained measurements.

Twenty-three complete models span cursor prefixes, small-table VPSHUFB, periodic lookups, compact AVX2 shuffle controls, ternary fields, 128/256-bit VPEXPANDB and table construction inside depth branches. Seven prototype batches plus a rejected full-source candidate contain 72,576 byte rows and 4,752 auxiliary rows. Each model is compared locally against all 19 unchanged pinned open PR heads with unscaled historical medians. Fresh retained controls report drift separately. Metadata was rechecked at 2026-12-06 14:18:39 UTC. All 102 branch names / 100 heads remain unchanged; this does not claim that every branch was benchmarked or every function reviewed.

| Model | v3 encode | v3 decode | native v4 encode | native v4 decode |
| --- | ---: | ---: | ---: | ---: |
| probe-prefix-cursor-scalar2 | 1.000780x | 0.999960x | 1.000717x | 0.945779x |
| probe-prefix-cursor-vector2 | 1.000257x | 1.000428x | 0.997767x | 0.940180x |
| probe-prefix-cursor-scalar4 | 1.000278x | 0.999360x | 0.998461x | 0.944799x |
| probe-prefix-cursor-vector4 | 1.000418x | 1.000144x | 0.999494x | 0.941648x |
| probe-flat-shuffle-512-v2 | 0.999981x | 0.999384x | 0.998145x | 0.998591x |
| probe-flat-shuffle-tail128-v2 | 1.000221x | 0.999546x | 0.999219x | 0.999671x |
| probe-flat-shuffle-all-v2 | 0.999826x | 0.998513x | 1.000615x | 1.000036x |
| probe-flat-periodic-512-v3 | 0.998735x | 0.999846x | 1.000241x | 1.003579x |
| probe-flat-periodic-tail128-v3 | 0.999743x | 1.000407x | 0.998931x | 1.000112x |
| probe-flat-periodic-all-v3 | 0.999391x | 1.000289x | 0.998911x | 1.004381x |
| probe-shuf-compact-unpack-v2 | 1.000429x | 1.001301x | 1.000189x | 0.999114x |
| probe-shuf-compact-shift-v2 | 1.000820x | 1.002057x | 0.999513x | 1.000812x |
| probe-shuf-compact-insert-v2 | 1.000597x | 1.001884x | 1.000293x | 1.000211x |
| probe-flat-ternary-512-v2 | 1.000639x | 0.999860x | 1.000300x | 1.002679x |
| probe-flat-ternary-128-v2 | 1.001056x | 1.000226x | 0.999858x | 1.004561x |
| probe-flat-ternary-all-v2 | 1.001081x | 1.000397x | 0.998548x | 1.004911x |
| probe-expand-width256-g4 | 1.000630x | 0.998501x | 1.000020x | 0.826441x |
| probe-expand-width256-g8 | 1.001305x | 0.999534x | 0.998843x | 0.827095x |
| probe-expand-width128-g8 | 1.000463x | 0.999731x | 1.000331x | 0.608776x |
| probe-expand-width128-g16 | 1.000387x | 0.999633x | 1.000225x | 0.605925x |
| probe-flat-periodic-local | 1.000480x | 1.004074x | 0.999155x | 1.003591x |
| probe-flat-ternary-local | 1.000146x | 1.003737x | 0.999408x | 1.002096x |
| candidate-flat-lookup | 0.999552x | 0.999836x | 0.997287x | 1.005535x |
| candidate-flat-periodic512 | 0.999993x | 1.000712x | 0.998963x | 1.002877x |

The fully validated combined candidate `candidate-flat-lookup` improves whole native decode by 0.55%, but two odd-block predicates regress in controlled ROI: CounterID OP-PHA Lt1 block8191 gives 0.944799x elapsed / 0.945184x cycles, and Dickens OP-PH Lt109 block8191 gives 0.946291x / 0.946906x. Each uses nine alternating >=350-ms repetitions, excluding setup, with identical encoded hashes and essentially identical instruction counts. Those cycle losses are real for the measured caller and are not excused as noise. No combined-candidate source, default selector or archive promotion is retained.

Periodic tables across every layout reduce those two losses to about 1.6% and 3.1%. Restricting the change to 512-value groups is selected for validation. Its exact final binaries pass the 40-case predicate guard on both tiers with no >5% regression; controlled CounterID and Dickens checks give 0.998078x / 0.997593x and 0.991044x / 0.991179x elapsed/cycles. Original short, longer whole-process and controlled measurements remain available.

Narrow VPEXPANDB is rejected on this machine: 256-bit variants achieve about 0.56x isolated / 0.83x whole native decode, and 128-bit variants about 0.28x / 0.61x. Their independent scalar and ASAN oracles each pass 10,080 calls. Compact AVX2 variants achieve only 1.0013x..1.0021x whole v3 decode and slightly lose in isolation; controlled cycles show no consistent gain, so none is retained. The retained AVX2 code is unchanged.

The final five-version batch contains 10,080 byte rows and 660 auxiliary rows. It retains the original 28 inputs, 512-KiB cap, six byte modes, 32,768-byte blocks and 131,072-byte segments. Rust 1.100.0 / LLVM 23.1.5, default release codegen units, debug1 and frame pointers; CPU4 is pinned and CPU-heavy work is sequential. v3 masks native AVX-512 and libc AVX-512. Native v4 uses this host's optional extensions; strict minimum-v4 is measured separately.

| Fresh comparison | v3 encode | v3 decode | native v4 encode | native v4 decode |
| --- | ---: | ---: | ---: | ---: |
| goal-start | 1.913180x | 1.368636x | 1.732035x | 1.140539x |
| base-f9ad9011 | 2.135378x | 1.525366x | 2.108011x | 1.237509x |
| Minimum geometric speedup over any current PR | 1.893652x | 1.367918x | 1.940572x | 1.121469x |

Final predecessor speedups are v3 encode 0.999993x / decode 1.000712x, v4 encode 0.998963x / decode 1.002877x. Strict minimum-v4 is 0.999437x / 0.999805x.

Predicate/integer geomeans are v3 0.999625x / 0.998280x, v4 0.999847x / 0.999259x. Odd-block predicates give v3 0.998901x, v4 0.997675x. All 300 public constructor trees per tier match. These geometric comparisons are not individual-case guarantees.

The final source receives 72 setup-excluded counter records, 16 cycle/L1 flamegraphs and 62 selected disassemblies. Selected v3 Rust functions contain no ZMM or mask-register instructions. L1-specific events are responsive, but event names do not prove exclusive retired-demand-load semantics. Sampled execution times are not speed claims. Every >5% short regression receives nine alternating >=100-ms timings and five fixed-work >=250-ms counter samples. Original short rows remain unchanged.

| Longer recheck | elapsed speedup | cycles speedup | instructions speedup |
| --- | ---: | ---: | ---: |
| {"input": "silesia.dickens", "kind": "byte", "mode": "pha", "op": "encode", "short_speedup": 0.944380718538865, "tier": "v4"} | 0.993436x | 1.009561x | 0.999937x |
| {"depth": 8, "kind": "constructor", "short_speedup": 0.9030194949945285, "symbols": 244, "tier": "v4", "width": 1} | 1.013098x | 0.976258x | 1.000000x |
| {"input": "hits.MobilePhoneModel", "kind": "byte", "mode": "pha-exact", "op": "encode", "short_speedup": 0.7203174710320117, "tier": "minimum-v4"} | 1.002836x | 1.001711x | 0.999998x |
| {"input": "ref.calgary_pic", "kind": "byte", "mode": "op-pha", "op": "decode", "reason": "Repeated prototype loss; verify exact finalsource.", "tier": "v3"} | 1.002456x | 0.997673x | 1.000000x |
| v3 Mozilla OP-PHA Lt128 block32767 | 1.001457x | 1.000166x | 1.000000x |
| v3 Calgary OP-PHA decode fixedexternalfixture | 1.001908x | 1.002627x | 1.000119x |

C remains pinned at 16b48fcfcbd5cd71d945eb48e2702eec398bb36b and tracked-clean. Explicit GCC 14.2.1/gcc14-c++, CMake compiler paths, profiling OFF, Release/O3 per-kernel flags and no PGO/LTO are verified. Four shared PH/PHA/auto/exact modes use the same-process paired runner, alternating first side in three >=25-ms samples per operation and verifying both complete round trips. C has no OP mode. Backend tables are x86_avx2_intel on v3 and avx512_spr_gnr on native v4. Strict minimum-v4 uses Rust F/BW/DQ/VL and C AVX2 because native C requires VBMI2. The diagnostic allocator tunable from the preceding study is not applied.

| Final C comparison | encode speedup | decode speedup | Rust/C size geomean | Rust size <= C |
| --- | ---: | ---: | ---: | ---: |
| 512-KiB cap / v3 / all112 | 2.289046x | 1.771924x | 0.929079 | 44/112 |
| 512-KiB cap / v3 / text/binary88 | 1.909000x | 1.581338x | 0.995405 | 23/88 |
| 512-KiB cap / v4 / all112 | 1.859856x | 1.617510x | 0.929079 | 44/112 |
| 512-KiB cap / v4 / text/binary88 | 1.739471x | 1.384271x | 0.995405 | 23/88 |
| whole files / v3 / all112 | 2.223250x | 1.714828x | 0.929190 | 37/112 |
| whole files / v3 / text/binary88 | 1.836941x | 1.518083x | 0.995556 | 16/88 |
| whole files / v4 / all112 | 1.776825x | 1.611334x | 0.929190 | 37/112 |
| whole files / v4 / text/binary88 | 1.644843x | 1.375052x | 0.995556 | 16/88 |
| whole files / minimum-v4 / all112 | 2.542275x | 1.796744x | 0.929190 | 37/112 |
| whole files / minimum-v4 / text/binary88 | 2.111762x | 1.580628x | 0.995556 | 16/88 |

Whole files include the same 28 original inputs up to 8 MiB. Integer columns materially affect aggregate size/speed means, so text/binary results are separate. Maximum individual Rust-over-C size growth remains 1.641148%. This decoder change introduces none of it: all 1,056 ordinary/stress wire comparisons are byte-identical to the predecessor and all 72 distribution-change guards show zero growth.

Validation passes 128 std / 125 no_std tests, four doctests, both Clippy configurations, full ASAN in both feature configurations, Rust 1.91 checks, docs, workspace and formatting. All 336 ASAN corpus round trips match native hashes; 672 goal-start cross-reads and 80 ASAN odd-query scalar oracles pass. All 38 actual targeted MSAN tests pass, including the new dirty-tail/table/output-guard test and public vertical point/predicate paths. No full MSAN-suite pass is claimed because of the independently reproduced LLVM 23 u32 AVX-512 DP scatter-shadow issue described above; no sanitizer suppression is used.

Initial prototypes failed on missing or newly unused imports; fresh labels preserve failed sources. A standalone MSAN manifest needed an empty workspace table. Root Clippy requested inclusive test ranges; these were corrected before freezing without relaxing lints. A profiling-helper extraction error executed part of the old C profile driver and overwrote one raw TSV before its field-count assertion. The original 60-record JSON and all benchmark summaries remain intact. The accidental TSV is quarantined and the old path contains a provenance notice; flat-native-profile-extraction-recovery.json identifies the exact original JSON record. The unfinished new counter stage then completed under fresh output names. No intended benchmark sample was replaced.

The 44 Root Rust files match the immutable measured snapshot, SHA-256 without its benchmark wrapper: `0822bdb24917c98211b1fe5b8fb0d43cbec456f26db2a85f54495710fe0f3b03`. This phase changes no format fields, markers, padding, writer policy or allocation policy. Maximum ordinary size growth since goal-start remains 0.605883%. The broad 4x and two-times-C-at-the-same-compression goals remain unmet.

flat-conservative-final-audit.json records provenance. Archives contain 124992 byte rows and 7980 auxiliary rows, preserving earlier prefixes byte for byte. Six comparison/check selectors use this candidate. Reproduction drivers are archived in target/x86-prs/drivers-flat-conservative.

## Rejected AVX-512BW merges and direct-symbol dyadic rANS (2026-12-06)

This iteration retains the identical `candidate-flat-periodic512` library. Its 44-file
Rust source SHA-256 without the benchmark feature wrapper remains
`0822bdb24917c98211b1fe5b8fb0d43cbec456f26db2a85f54495710fe0f3b03`.
It introduces no production code, format, writer, allocation, block-size or build-policy
changes. The 4x v3/v4 and 2x-C-at-the-same-compression goals remain unmet.

Four private AVX-512BW merge variants reconstruct 64 outputs using four lane-local
128-bit PSHUFB tables, complement masks and OR. They use the existing 6-KiB tables,
popcount-derived source prefixes, bounded 128/256-output batches and retained AVX2
tails. They require F/BW/VL, AVX2 and POPCNT, without VBMI/VBMI2. The private dispatcher
forces each ahead of native VEXPANDB so the comparison exercises the proposed path.
The pack2/pack4 variants assemble controls using lane insertion; gather4 gathers
table halves, and pair4 packs two existing AVX2 controls into a ZMM register.

| BW merge model | Isolated vs AVX2 | Native whole decode | Minimum-v4 whole decode |
| --- | ---: | ---: | ---: |
| pack2 | 0.835431x | 0.662880x | 0.938776x |
| pack4 | 0.803717x | 0.643863x | 0.900393x |
| gather4 | 0.817692x | 0.649393x | 0.916333x |
| pair4 | 0.500451x | 0.538235x | 0.773050x |

All four are rejected. The isolated study contains 2,520 timings across 70 cases;
normal and ASAN scalar oracles each pass 12,096 calls, covering exact source capacities,
both aliases, offsets 0/63, mask padding and output guards. Three actual library merge
tests pass for each fresh v2 snapshot. The native/v3 whole batch contains 10,080 byte
rows and 660 auxiliary rows, with all encoded lengths and hashes unchanged. The separate
minimum-v4 batch adds 5,040 byte rows. All four variants are compared locally with all
19 unchanged pinned open PR heads in `bw-merge-research-vs-current-prs.json`, using
unscaled historical medians and a separately reported fresh retained control. Native
v4 uses optional host extensions; minimum-v4 is a separately capped F/BW/DQ/VL run.
Initial private snapshots failed compilation because insertion at `mod x86` transferred
its visibility to the new module. They remain preserved; only fresh `*-v2` labels have
completed whole-codec timings.

The next private diagnostic encodes whole blocks with 32-lane dyadic rANS. Frequencies
are `2^(11-code_length)` from the existing tree, with a 2,048-entry packed symbol/shift/CDF
table. States use a 15-bit lower bound and 16-bit renormalization words. The modeled
136-byte per-block envelope includes 128 bytes of states plus framing/alignment allowance;
the actual word stream is rounded to four bytes. This is a feasibility estimate, not
an implemented container layout. No feature negotiation, point access or predicate
paths for a new format are implemented.

All 2,214 eligible scalar blocks round-trip, and all 168 original retained container
sizes/hashes match. Restricting selection to mixed code lengths and at least 16 symbols,
a greedy disjoint selection can cover a mean 54.932% of rows in 120/168 cases within a
0.5% modeled container-growth budget. It charges positive extras without crediting
savings and does not prove a maximum. Zero growth covers 10.081%; a 1% budget covers
61.315%. Coverage is neither executed-work savings nor a speedup estimate.

Private SIMD decoders use AVX2 gathers, variable shifts, PSHUFB byte packing and an
8-KiB lane-expansion table on v3; minimum-v4 kernels use 16-lane gathers, masked expansion
and bounded masked word loads. Both validate exact word exhaustion and final states.
The second version prepares four AVX2 or two native state groups before advancing the
word cursor, with a guarded fast loop and the original bounded tail. Each version's
independent scalar oracle passes 3,680 calls normally and another 3,680 under ASAN,
including exact word ends, truncation, lengths through 32,768 and output canaries at
offsets 0/1/31/63. The initial oracle failed on unused imports/metadata; a fresh v2
oracle removes unused imports and checks the metadata, without relaxing production lints.

| Private hybrid decoder vs retained parsed API | v3 | native v4 |
| --- | ---: | ---: |
| Original SIMD, prebuilt tables | 0.512743x | 0.342190x |
| Original SIMD, tables rebuilt per call | 0.508602x | 0.338863x |
| Pipelined SIMD, prebuilt tables | 0.556813x | 0.402844x |
| Pipelined SIMD, tables rebuilt per call | 0.551814x | 0.398028x |

Both diagnostics are rejected. Each tier/version contains 1,512 timing rows, with three
rotating model-order samples of at least 25 ms over 168 cases. The baseline parses an
`EncodedBytes` once and calls `decode_into` using preallocated output; its actual decoder
workspace allocations remain inside each call. The hybrid precomputes real payloads,
uses selected direct blocks and the public `ByteDecoder` for uncovered blocks. This
scope excludes container parsing and must not be equated with the earlier whole-container
PR or C measurements. All these runners reuse output buffers; the original PR/C Rust
runner calls `decompress_bytes_into` and includes container/tree parsing and decoder
workspaces, not output-buffer allocation. There is no new C performance claim.

Forty setup-excluded, alternating >=350-ms counter records confirm the loss. On JSON/XML,
retained/new cycles ratios are 0.280867/0.283799 on v3 and 0.183823/0.184698 on native v4;
instructions ratios are 0.687407/0.700421 and 0.470000/0.473130 respectively. The new
gather/refill loop executes more instructions and consumes substantially more cycles.
The preparation helpers inline in the selected assembly. These measurements reject the
tested implementation, not every possible direct-symbol coding design.

Evidence includes `bw-merge-live.json`, `bw-merge-micro-summary.json`,
`bw-merge-min-v4-summary.json`, `dyadic-block-census-summary.json`,
`dyadic-hybrid-summary-reproduced.json`, `dyadic-pipeline-summary-reproduced.json`
and `dyadic-profile-counters.json` under `target/x86-prs`.

A fresh common parsed-API comparison builds std binaries for all 19 pinned PR heads
and the retained version, producing 20,160 raw timing rows over the same 28 inputs,
six modes and two tiers. Each case parses once, reuses output, verifies the complete
decoded bytes and emits three internally calibrated samples targeting 10 ms. Version
order rotates across cases, not across the three samples within a process. Calibration
does not guarantee the target duration: 563/20,160 samples are below 9 ms and the minimum
is 3.311 ms. PR #80 uses the previously documented duplicate-helper-only build repair.
All 40 builds succeed. The common runner retains the original option defaults: 32,768-byte
blocks, four blocks per segment and a 512-KiB input cap. CPU4, Rust 1.100.0/LLVM 23.1.5,
release/default codegen units, debug1/frame pointers, fixed argv0 and v3 libc/native
AVX-512 masking match the other studies. CPU-heavy operations remain sequential.

| Parsed API aggregate | v3 | native v4 |
| --- | ---: | ---: |
| Retained / strongest current PR aggregate | 1.408186x (#101) | 1.160436x (#73) |
| Original dyadic, prebuilt tables / PR range | 0.725056x..0.879794x | 0.398249x..0.448784x |
| Pipelined dyadic, prebuilt tables / PR range | 0.788691x..0.957009x | 0.468006x..0.527393x |

Both private dyadic variants lose to every current PR aggregate. The diagnostic
baseline elapsed/fresh-retained ratios are 0.995839/0.997089 for original v3/v4 and
0.994176/0.998864 for pipelined v3/v4. These drifts are reported, without rescaling any
timing. Every diagnostic's original retained encoded size/hash matches the corresponding
fresh std fixture. All PR compression sizes/hashes and modeled diagnostic sizes are
recorded separately. Retained/strongest-PR size geomean is 0.999572 and maximum individual
growth 0.577245%; each strongest-PR comparison has one case slower by more than 5%.
These are geometric aggregate comparisons, not individual-case or equal-size guarantees.

Eight further setup-excluded cycle/L1 flamegraphs cover retained versus pipelined
JSON decoding on both tiers. The new decode loop accounts for 100.00% of sampled v3
cycles and 99.93% of sampled native-v4 cycles. Selected disassembly confirms that
preparation helpers inline and the v3 direct decoder uses no ZMM/mask-register instructions.
Two saved `perf annotate` reports show samples around table-result shifts, state arithmetic
and refill work. Cycle samples are not precise instruction-cost attribution: skid and
dependencies prevent assigning those percentages exclusively to the listed instruction.
Sampled times are not speed claims. Evidence is `dyadic-flame-index.json`,
`dyadic-assembly-sampling-summary.json` and `parsed-api-prs-summary.json`.

The final inventory still has 19 open PR heads and develop
`f9ad9011e32b99fc30c8decdb72d44aaa9884874`; all are unchanged. The branch inventory remains
102 names / 100 heads. This preserves the earlier selected-hotpath review coverage;
it does not claim full review or benchmarks of every branch. Reproduction drivers are
in `target/x86-prs/drivers-bw-dyadic`, with `bw-dyadic-final-audit.json` and
`bw-dyadic-continuation.json` recording the rejected research and unchanged retained source.
The earlier C results remain tied to that exact source and are not rerun or rescaled here.

## Independent-block rANS interleaving and merge-run census (2026-12-06)

This iteration retains the identical `candidate-flat-periodic512` production library,
44 Rust files with source SHA-256 without its benchmark wrapper
`0822bdb24917c98211b1fe5b8fb0d43cbec456f26db2a85f54495710fe0f3b03`.
There are no production code, writer, allocation, compiler-policy or format changes.
The 4x and 2x-C-at-the-same-compression goals remain unmet.

The preceding setup-excluded JSON profiles place 68.51% of sampled v3 cycles and
54.49% of native-v4 cycles in vector/vector merging. An untimed private dispatcher
census counts all complete 32/64/128-output bitmap chunks over 168 original encodings
per tier. All 336 original encoded size/hash checks match the common parsed-API corpus.
The observed bitmap counts agree across tiers.

| Complete output chunk | Uniform mask | Monotone mask | At most two transitions |
| --- | ---: | ---: | ---: |
| 32 values | 3.511% | 4.610% | 5.461% |
| 64 values | 1.951% | 2.528% | 2.978% |
| 128 values | 1.025% | 1.259% | 1.459% |

These are fractions of logical merged chunks, not measured cycle savings or fast-path
eligibility. They limit the aggregate opportunity for an unconditional per-chunk
run specialization; no such fast branch is adopted or benchmarked here. Selective
specialization is not ruled out. The first private clone omitted its workspace-member
manifest and failed before Rust compilation. A fresh v2 clone contains the required
workspace tree; the original failed clone remains preserved. Evidence is
`run-census-v2-{v3,v4}.tsv` and `run-census-summary.json`.

The next diagnostic interleaves independent 32-lane rANS blocks. Six generated kernels
cover batch factors 2/4/8 on AVX2 and minimum-v4. Every block retains its own states,
word cursor, table and exact output length. All state groups are prepared before
the refill stage, exposing independent gathers and cursors to the processor. A fast
iteration requires 32 output slots and 32 remaining physical words in every block;
when any block reaches that boundary, the preceding bounded single-block decoder
finishes each remaining span. Output spans are disjoint, and the hybrid batches only
selected blocks. Remainders use smaller batches and then single-block fallback.

The private payload model remains unchanged: current-tree dyadic frequencies,
136-byte modeled envelope, actual 16-bit words and four-byte rounding. There is still
no serialized new format, feature negotiation, point access or predicate implementation.
The modeled positive-growth budget remains 0.5%, without crediting savings. It selects
the same 120/168 cases and covers 54.932% of rows on average. This does not prove a
maximum or imply equivalent speed coverage.

The independent scalar oracle passes 10,952 calls normally and another 10,952 under
ASAN. It tests mixed trees, unequal lengths through 32,768, exact word ends, truncated
streams, offsets 0/1/31/63 and output guards for all batch factors and both ISA families.
An initial private oracle build failed on an unused `mut` in the timing closure; a
fresh v2 example removes it without relaxing lints or changing the kernels. The
432-row isolated study uses 72 cases, three rotating-order 5-ms-target samples,
4,096/32,768 values, low-renormalization and mixed-symbol inputs, and mixed code trees.
Its control decodes the same blocks sequentially with the preceding pipelined decoder.
A second 432-row screen explicitly masks libc AVX-512 for both models and both kernel
families. The table below uses that screen; original unmasked raw rows and summary
remain preserved. Both screens compile the common runner for v3 and invoke the
explicitly feature-annotated AVX2 or minimum-v4 kernels on this capable host.

| Batch factor | Isolated AVX2 / sequential | Isolated min-v4 / sequential |
| --- | ---: | ---: |
| 2 | 1.374377x | 1.652126x |
| 4 | 1.404743x | 1.819953x |
| 8 | 1.364903x | 1.799590x |

The full hybrid study uses the unchanged 28-input corpus, 512-KiB cap, six byte modes,
32,768-byte blocks and four-block segments. Nine models include retained decoding,
previous single-block hot/cold decoding, and batch2/4/8 with prebuilt or rebuilt tables.
All nine models first pass the full 168-case corpus under ASAN. Complete output bytes
are checked for every model before timing. Each tier then contributes 4,536 timing
rows, three rotating model-order 25-ms-target samples per case. Rust 1.100.0/LLVM 23.1.5,
std, release/default codegen units, debug1/frame pointers, CPU4, fixed argv0 and v3
native/libc AVX-512 masking match the prior parsed-API study. CPU-heavy operations
remain sequential. Native-v4 fallback uses host optional extensions; the new batch
kernels themselves need only F/BW/VL/POPCNT.

| Hybrid model / retained parsed API | v3 | native v4 |
| --- | ---: | ---: |
| Previous single, prebuilt tables | 0.558091x | 0.404229x |
| Batch2, prebuilt tables | 0.667457x | 0.539994x |
| Batch4, prebuilt tables | 0.666909x | 0.561430x |
| Batch8, prebuilt tables | 0.655376x | 0.546365x |
| Batch2, rebuilt tables | 0.660080x | 0.530533x |
| Batch4, rebuilt tables | 0.659236x | 0.550756x |
| Batch8, rebuilt tables | 0.648648x | 0.536016x |

All six batch models are rejected for production. The best v3 aggregate is batch2,
1.195966x the preceding single-block diagnostic but 0.667457x retained decoding;
selected cases alone are 0.567391x. Native v4 prefers batch4, 1.388890x the preceding
diagnostic but 0.561430x retained; selected cases alone are 0.445827x. Increasing to
eight blocks does not improve the aggregate on either tier.

Every model is compared locally to all 19 unchanged pinned open PR heads using the
common parsed-API medians, without rescaling. Fresh retained elapsed/prior-retained
ratios are 0.996368 on v3 and 1.002682 on native v4. Best-batch/PR geometric speedups
range 0.943330x..1.144651x on v3 and 0.649760x..0.732210x on native v4. Thus v3 beats
some older PR aggregates but loses to the strongest one; native v4 loses to every PR
aggregate. Actual PR compression sizes/hashes and proposed diagnostic sizes remain
separate. All original retained fixture sizes/hashes and modeled proposed sizes match
the ASAN and preceding diagnostics exactly. This is parsed `EncodedBytes::decode_into`
with preallocated output, excluding parsing but including decoder workspaces. The original
PR/C Rust runner also reuses output; its difference is container/tree parsing. These
timings must not be equated to whole-container PR or C results.

Sixty alternating setup-excluded 350-ms-target counter records compare retained, single
and best-batch decoders on JSON/XML. Batch/single cycle speedups are 1.360890/1.360047
on v3 and 1.825222/1.823682 on native v4. Corresponding instruction speedups are
0.870568/0.870635 and 0.926322/0.926655: batching consumes more instructions while
reducing cycles, consistent with hiding dependencies. Relative to retained decoding,
best-batch cycle speedups are only 0.381077/0.385517 on v3 and 0.330224/0.332641 on
native v4. Actual timed spans are 323.581..351.269 ms. Fixed
handshake/timestamp/status overhead is included and amortized.

Twelve setup-excluded cycle/L1 flamegraphs cover all three models on JSON. The best
batch loop accounts for 99.14% of sampled v3 cycles and 98.64% of native-v4 cycles;
bounded tails account for another 0.73%/1.02%. Eight selected disassemblies confirm
inlined preparation/refill helpers and no ZMM/mask-register instructions in the selected
v3 kernels. Static vector stack-memory references grow from 49/132/292 across AVX2
batch2/4/8 and 18/38/94 across native batch2/4/8. Those include setup/tail/state copies
and are not dynamic spill counts or an exclusive cause attribution. Sampled execution
times and event names are not speed or retired-demand-load claims.

Evidence is `dyadic-batch-micro-summary-reproduced.json`,
`dyadic-batch-micro-libc-masked-summary.json`,
`dyadic-batch-hybrid-summary.json`, `dyadic-batch-counters.json`,
`dyadic-batch-flame-index.json` and `dyadic-batch-assembly-index.json` under
`target/x86-prs`. Final PR/develop inventory remains unchanged; no new C comparison
is warranted for the identical retained source. The earlier C results and compression
limits remain in force. Reproduction drivers, final audit and continuation state are
`drivers-dyadic-batch`, `dyadic-batch-final-audit.json` and `dyadic-batch-continuation.json`.

## Rejected multi-symbol Huffman prefix decoders (2026-12-06)

The retained production library remains `candidate-flat-periodic512`, exactly 44 Rust
files with SHA-256 without its benchmark wrapper
`0822bdb24917c98211b1fe5b8fb0d43cbec456f26db2a85f54495710fe0f3b03`.
No production code, format, writer, allocation, compiler policy or dispatch changes
are retained. The 4x v3/v4 and 2x-C-at-the-same-compression goals remain unmet.

This diagnostic tests direct Huffman decoding with lookup entries that emit up to
three symbols. Existing tree code lengths determine reversed canonical codewords;
no additional frequency table is proposed. The input is divided into 8/16/32/64
contiguous substreams. An 11/12/13-bit prefix indexes an 8/16/32-KiB table. Each u32
entry packs three output bytes, total consumed bits and symbol count. An independent
bit-at-a-time trie decoder checks the streams; it does not use this multi-symbol LUT.

The word-window kernels gather four source bytes per active lane, shift by the lane's
bit offset, gather a lookup entry and advance the lane's bit/output cursors. AVX2
writes through bounded scalar u32 stores; native minimum-v4 uses masked dword scatter.
A lane runs only with at least four output slots remaining, so its temporary fourth
metadata byte stays inside its own output span and is overwritten by later output or
the bounded scalar finish. Input words have three initialized padding bytes per
substream; exact bit exhaustion and unused high bits are checked.

The reservoir kernels cache 64 input bits per lane and accumulate output bytes before
flushing four bytes. They gather a new source window when fewer lookup bits remain,
and need seven initialized padding bytes per substream. The initial implementation
conditionally refills and flushes. A later revision uses masked refills/flushes and
AVX2 stores whenever a lane is active. In that case the next unflushed position has
at least four physical output slots: it is decoded-position minus pending-count,
and an active lane has at least four undecoded symbols. Temporary partial bytes stay
inside that span and are overwritten before successful completion. The revision
removes those refill/flush branches; it is not a claim that the entire decoder has
no branches. All kernels retain bounds and exact final-state checks.

These are private payloads, not serialized PIVCO extensions. The modeled envelope is
eight framing bytes plus a u16 bit length per stream, actual rounded-up bitstream
bytes, and three/seven padding bytes per stream; the whole block is rounded to four
bytes. At the existing block maximum, eight streams need at most 45,056 bits each,
which fits u16. Lookup width does not alter encoded codewords or lengths. Feature
negotiation, actual container markers, point access and predicate paths are not
implemented. A small modeled envelope does not establish that this would be a small
production format change or an acceptable API tradeoff.

Four oracle stages pass 338,688 actual calls normally and another 338,688 under ASAN:
56,448 word-window, 56,448 fixed-padding reservoir, 112,896 combined-layout, and
112,896 revised-reservoir calls. These counts include repeated scenarios across
revisions. They cover all three lookup widths, four stream counts, both ISA families,
three code trees, lengths 0..32,768 at vector/tail thresholds, four symbol patterns,
offsets 0/1/31/63, truncated bit lengths and exact output guards. The first combined
oracle omitted its synthetic-tree constructor helper and failed compilation; a fresh
v2 example adds it, preserving the failed source and changing no kernel or lint.

The real-corpus size census scalar/SIMD-checks 8,856 actual word payloads: four stream
counts over 2,214 eligible blocks. All 168 original retained encoded sizes/hashes match
the common parsed-API corpus. Adding four padding bytes per stream gives the exact
reservoir size change, including the same four-byte alignment. Full hybrid validation
then constructs those selected reservoir payloads and checks their actual sizes.

| Streams | Word row coverage, 0.5% modeled budget | Reservoir row coverage, same budget |
| --- | ---: | ---: |
| 8 | 59.791% | 57.247% |
| 16 | 56.065% | 45.408% |
| 32 | 40.913% | 24.986% |
| 64 | 21.205% | 11.263% |

Selection permits mixed code lengths with at least 16 symbols, charges only positive
extras, and never credits savings. Greedy disjoint cost/row selection is feasible,
not an optimality proof. Coverage is neither executed-work savings nor speedup.

Instruction screens contain 29,772 timing rows: 1,872 initial word-window rows,
3,600 combined conditional-reservoir rows, 3,600 revised-reservoir rows and 20,700
real-block rows. Synthetic controls decode the same original tree/body with a reused
public ByteDecoder, using 4,096/32,768 values, low-renormalization/mixed patterns and
three trees. Three rotating model-order samples target five milliseconds. The initial
synthetic selection favored 11-bit tables; its mixed-symbol sigma17 results do not
establish the best configuration for wider real alphabets.

The real-block screen instead times all 24 family/stream/lookup configurations against
retained decoding of the first eligible compressed block in each corpus case. There
are 138 eligible cases and 30 explicit skips per tier, with three rotating two-ms-target
samples. Complete outputs are checked before timing. It chooses 13-bit tables on both
tiers: 64 streams for word windows and 16 for reservoirs. Their geometric speedups
over the real-block control are 0.337017x/0.183383x for word v3/v4 and
0.117671x/0.073858x for reservoir v3/v4. This is a kernel screen, not a whole-container
or parsed-API claim. The first-block sample and finite parameter set do not prove a
global optimum.

Two full hybrid batches test the synthetic-selected and then real-block-selected
configurations. Each batch contains 5,040 timings: 168 cases, two tiers, five models
and three rotating model-order 25-ms-target samples. Each first passes 336 ASAN corpus
cases across both ISA selections, checking all five models against complete original
bytes. The retained baseline parses EncodedBytes once and reuses output, with actual
decoder workspaces inside the call. Selected private blocks use the proposed kernels;
uncovered blocks use the public ByteDecoder or raw copying. Cold models rebuild tables
per call. Their current prototype constructor also builds the independent oracle trie;
these measured cold costs are not a minimum production table-build cost. Rejection
does not depend on them, because even prebuilt tables lose substantially.

| Real-block-selected hybrid / retained parsed API | v3 | native v4 |
| --- | ---: | ---: |
| Word, prebuilt tables | 0.756075x | 0.595691x |
| Reservoir, prebuilt tables | 0.323562x | 0.246297x |
| Word, rebuilt tables | 0.542312x | 0.418968x |
| Reservoir, rebuilt tables | 0.283953x | 0.214501x |

All eight batch/model combinations across the two studies are rejected for production.
For the final word configuration, 112/168 cases select blocks, with mean row coverage
21.205%; selected cases alone decode at 0.657347x/0.459702x retained speed on v3/v4.
The reservoir configuration selects 117 cases and covers 45.408% of rows; selected
cases alone are 0.197836x/0.133690x. Maximum modeled container growth stays within
0.5% in every case. The first batch's word/reservoir hot results were
0.589408x/0.125732x on v3 and 0.575539x/0.218985x on native v4. Changes in lookup width,
stream count, selected blocks and branch policy prevent attributing the full-batch
difference exclusively to one kernel rewrite.

Every model in both batches is compared locally to all 19 unchanged pinned PR heads
using unscaled common parsed-API medians. Final word/PR geometric speedups range
1.067103x..1.294840x on v3 and 0.692583x..0.780466x on native v4. It beats every PR
aggregate on v3 but still loses to the retained library. Final reservoir/PR ranges are
0.456666x..0.554126x and 0.286358x..0.322694x. Fresh retained elapsed/prior-retained
ratios are 0.997743/0.998091 in the final batch; the original batch gives
0.997871/0.993611. Actual original sizes/hashes and proposed sizes are recorded
separately. These parsed-API timings exclude container parsing and must not be equated
to the earlier whole-container PR or C results. Both scopes reuse output buffers;
the original PR/C Rust runner includes container/tree parsing and decoder workspaces.

The studies use std, Rust 1.100.0/LLVM 23.1.5, release/default codegen units,
debug1/frame pointers, CPU4, fixed argv0, the unchanged 28 inputs, a 512-KiB cap,
32,768-byte blocks and four-block segments. v3 masks native/libc AVX-512. Native-v4
fallback uses this host's optional extensions; the new kernels require AVX2 or the
minimum-v4 F/BW/VL set plus AVX2 for reservoir table gathers. CPU-heavy operations
are sequential. Sample durations are calibrated targets, not guaranteed minima.

Hardware follow-up has 84 setup-excluded counter records, 28 cycle/L1 flamegraphs
and 40 ISA-family disassemblies across the two profile batches. The final profiles
compare retained, word, revised reservoir and preceding conditional reservoir using
identical final tables/payloads for the last two. They have three alternating
350-ms-target samples per JSON/XML/tier/model. Setup is excluded through READY/DONE
control; fixed handshake/timestamp/status overhead is included and amortized.

| Previous / revised reservoir, fixed final payload | JSON | XML |
| --- | ---: | ---: |
| v3 elapsed speedup | 3.452673x | 3.197316x |
| v3 cycles speedup | 3.457082x | 3.197148x |
| v3 instructions speedup | 0.918962x | 0.927815x |
| native-v4 cycles speedup | 1.091087x | 0.994128x |
| native-v4 instructions speedup | 1.057151x | 1.054349x |

Removing the refill/flush branches sharply reduces measured branch misses and improves
v3 cycles despite more instructions. Native-v4 cycles are mixed. Both remain far behind
retained decoding. Final revised-reservoir/retained cycles speedups are only
0.116105x/0.138055x on v3 and 0.088660x/0.100518x on native v4. Selected v3 kernels
contain no ZMM/mask-register instructions. Static stack references include setup/tail
copies and are not dynamic spill counts. Sampled execution times and event names are
not speed or exclusive retired-demand-load claims. Counter target spans were
308.685..470.587 ms initially and 302.452..381.134 ms finally.

Evidence is `huffman-prefix-census-summary.json`, `huffman-reservoir-size-summary.json`,
`huffman-real-micro-summary.json`, `huffman-hybrid-summary.json`,
`huffman-hybrid-v2-summary.json`, `huffman-v2-counters.json` and
`huffman-v2-flame-index.json` under `target/x86-prs`. Final PR/develop and 102-name /
100-head branch inventories are unchanged. This preserves the earlier selected-hotpath
review coverage; it does not claim complete review or benchmarks of every branch.
The pinned C checkout remains tracked-clean at 16b48fcf; the prior C results and size
limits remain tied to the identical retained source. No private-layout C speed claim
or new C run follows from these losing diagnostics. Reproduction drivers and final
state are `drivers-huffman-prefix`, `huffman-prefix-final-audit.json` and
`huffman-prefix-continuation.json`.

## Rejected full-block AVX2 count prefixes (2026-12-06)

The retained library is still `candidate-flat-periodic512`, exactly 44 Rust files with
SHA-256 without its benchmark wrapper
`0822bdb24917c98211b1fe5b8fb0d43cbec456f26db2a85f54495710fe0f3b03`.
No production code, format, heap allocation, writer or default compiler policy changes
are retained. The 4x v3/v4 and 2x-C-at-the-same-compression goals remain unmet.

The initial continuation suggested a full-block native prefix scan. Inspecting the
actual saved source corrected that premise: the earlier native `prefix-cursor-*`
experiments already scan the whole block into a 513-entry u16 array and lose. They
are not repeated. The new experiment targets AVX2, whose preceding prefix variants
computed counts within each 256-output batch. It first scans the entire logical bitmap
and then removes both per-32-output-group population counts from the shuffle loop.

The first representation stores exclusive right-stream cursors every 16 outputs in
2,049 MaybeUninit u16 slots: 4,098 array bytes, with 32-byte struct alignment. A group
loads its initial and halfway cursor, derives both child addresses, and uses the same
6-KiB PSHUFB tables as retained AVX2. Scalar precomputation uses POPCNT; vector
precomputation uses nibble PSHUFB, MADDUBS and a 16-bit prefix scan with a carry across
128-bit halves. Logical tail bits are masked independently of extra initialized bytes.

The second representation stores 1,025 u16 start cursors and 1,024 u8 halfway counts,
3,074 array bytes with 32-byte struct alignment. The vector scan packs alternate
prefixes and low-half counts separately. This reduces scratch traffic but adds packing
and cursor arithmetic. Neither representation allocates heap memory or changes wire
bytes. These per-call stack scratch policies are experimental and are not retained.

All variants require AVX2/POPCNT, enter at 512 outputs, and fall back above 32,768.
The full prepass computes the actual total and verifies each physical source has its
actual consumption plus 16 initialized bytes before speculative loads. Otherwise the
retained bounded kernel handles the whole merge. Four/eight-group batches load every
source before any output store, preserving the existing in-place overlap contract.
The final short logical tail uses the retained kernel. Corrupt counts remain bounded
and their actual count is returned so callers can reject the stream.

The first array-loop version was inlined into the microbenchmark dispatcher. Its
eight-group variants give only 0.465568x/0.512482x scalar/vector isolated speed. A fresh
revision explicitly schedules every group and keeps the prefix function out of line;
its scalar/vector eight-group results are 0.773687x/0.926602x. Four-group scalar/vector
results are 0.753185x/0.886698x. Compact four-group results are 0.754740x/0.830225x and
compact eight-group results 0.805790x/0.880257x. These are independent screens, not an
attribution of their difference exclusively to unrolling: outlining also changes
dispatcher stack/code layout.

Three screens contain 5,250 timing rows over 70 cases each: seven lengths 512..32,768,
five bitmap patterns, one/eight output buffers and five rotating model-order
two-ms-target samples. Each screen's independent scalar/physical-end/alias oracle
passes 10,080 calls normally and another 10,080 under ASAN, for 30,240 in each mode.
It covers offsets 0/63, k-1/k/k+64 source capacities, exact ends, extra bitmap bytes,
dirty unused bits, both overlap orientations and every byte outside exact output.
Instrumented-std MSAN additionally passes 10,080 outlined and 10,080 compact calls.
This is a standalone-kernel MSAN result, not a new full-library MSAN-suite claim.

The first helper used nested pub(super) visibility and failed re-export compilation;
a fresh v2 snapshot uses pub(crate). A shell replacement then duplicated `-v2` in the
input path and failed before Rust compilation. Its missing-input log is preserved;
the corrected script ran before any measured v2 source was changed. Fresh v3 and
compact labels preserve subsequent scheduling/layout edits. No production lint is
relaxed. Three actual library merge tests run on each of eight complete variants,
24 passes total under v3 dispatch, including corrupted counts and arena overlap.

Two complete five-version batches contribute 10,080 decode-only byte rows and 1,320
query/integer rows. Separate capped minimum-v4 batches contribute 5,040 decode rows.
Each byte comparison contains all 168 original input/mode cases and three alternating
version-order 25-ms-target samples. Ordinary encoded sizes/hashes match the fresh
retained writer throughout; the retained fixtures also match their historical archive.
Encoding speed is not measured or claimed in this decoder-only iteration.

| Complete variant | v3 decode | Native v4 decode | Capped minimum-v4 decode |
| --- | ---: | ---: | ---: |
| Full scalar4 | 0.895062x | 0.999182x | 0.901171x |
| Full vector4 | 0.948792x | 0.999285x | 0.958531x |
| Full scalar8 | 0.899962x | 0.997870x | 0.874611x |
| Full vector8 | 0.956086x | 0.998231x | 0.921271x |
| Compact scalar4 | 0.903812x | 0.998795x | 0.910201x |
| Compact vector4 | 0.929035x | 0.999247x | 0.952008x |
| Compact scalar8 | 0.906102x | 0.999185x | 0.885419x |
| Compact vector8 | 0.937222x | 0.998930x | 0.920257x |

All eight are rejected. Native v4 selects the preceding VEXPANDB path before AVX2,
so these kernels do not run there; near-unit native timings are not a new kernel win.
Minimum-v4 on this same host caps optional VBMI/VBMI2/GFNI/BITALG/VPOPCNT dispatch and
uses the compiler's v4 baseline; libc AVX-512 is additionally masked for this pair.
Those measurements are not performance guarantees for a different v4 processor.
V3 query geomeans span 0.998433x..1.007122x and integer geomeans 0.959184x..0.984646x.
No auxiliary result justifies retaining the losing byte decoder.

All eight complete variants are compared locally with all 19 unchanged pinned PR
heads, using unscaled historical medians and separately reported fresh retained drift.
PR #80 keeps the previously documented duplicate-helper-only build repair. Full-vector8
PR speedup ranges are 1.306519x..1.612006x on v3 and 1.118275x..1.292918x on native v4;
compact-vector8 ranges are 1.281471x..1.581101x and 1.119584x..1.294431x. They can beat
PR aggregates while losing to the retained library. Fresh retained elapsed/archive
ratios are 1.001017/1.001081 in the full v3/native batch and 1.000447/1.000612 in the
compact batch. The minimum-v4 pairs compare against fresh controls, without assigning
historical PR results a different CPU cap.

Scope clarification: the original PR runner and the Rust side of the paired C runner
call `decompress_bytes_into` with reused output. They include container/tree parsing
and decoder workspaces, not output-buffer allocation. The later parsed EncodedBytes
runner also reuses output and excludes parsing. Earlier wording that could imply an
output-allocation difference is corrected above. Raw rows and speed calculations are
unchanged. This phase uses the original public runner and matches that PR scope.

The runs keep the same 28 inputs, 512-KiB cap, six byte modes, 32,768-byte blocks,
four-block segments, Rust 1.100.0/LLVM 23.1.5, release/default codegen units, debug1,
frame pointers, fixed argv0 and CPU4. The v3 wrapper and libc tunable mask AVX-512.
CPU-heavy builds, tests, timings, sanitizer runs and profiles remain sequential.
Calibrated sample targets are not minimum-duration guarantees.

Controlled follow-up chooses the best full and compact aggregate per tier: vector8
for v3 and vector4 for minimum-v4. It has 36 alternating setup-excluded
350-ms-target counter records, 12 cycle/L1 frame-pointer flamegraphs and ten selected
disassemblies. The actual counter spans are 341.758..377.144 ms. Setup is excluded
through READY/DONE control; fixed handshake/timestamp/status overhead is amortized.

| Controlled public decode | v3 full cycles | v3 compact cycles | Min-v4 full cycles | Min-v4 compact cycles |
| --- | ---: | ---: | ---: | ---: |
| JSON PHA-exact | 0.927778x | 0.899186x | 0.939092x | 0.906802x |
| XML PHA-exact | 0.960218x | 0.920689x | 0.936659x | 0.902906x |

Instruction speedups on JSON/XML are 0.991341x/0.992357x for v3 full and
0.955681x/0.955702x for v3 compact. Minimum-v4 full gives 0.955120x/0.955196x and
compact 0.955905x/0.955704x. The counting pass and prefix loads do not pay for
themselves in these implementations. Selected v3 kernels contain no ZMM/mask-register
instructions. Sampled execution times and event names are not speed or exclusive
retired-demand-load claims.

An untimed instrumented clone checks whether the global physical-padding test merely
rejects real calls after the prepass. Across all 168 original encodings, every one
of 14,626 eligible calls passes that guard: zero whole-merge fallbacks out of
111,800,546 logical merged bytes, with 111,593,888 bytes entering vector groups.
Only ordinary short tails remain. All output bytes are checked; original encoded
sizes/hashes match the uninstrumented full-vector8 dataset. These counters measure
logical path coverage, not cycle savings. They rule out whole-call fallback as the
explanation for the measured slowdown on this corpus.

Evidence is `avx2-fullprefix-vs-current-prs.json`, the two `*-min-v4-summary.json`
files, `avx2-fullprefix-counters.json`, `avx2-fullprefix-flame-index.json` and
`fullprefix-capacity-census-summary.json` under `target/x86-prs`. Final PR/develop
and 102-name/100-head branch inventories remain unchanged. This preserves the earlier
selected-hotpath review coverage, not a claim that every branch was fully reviewed or
benchmarked. The pinned C checkout and earlier C comparisons remain tied to the
identical retained source. No new C run or private-prototype C speed claim is made.
Reproduction drivers and final state are `drivers-avx2-fullprefix`,
`avx2-fullprefix-final-audit.json` and `avx2-fullprefix-continuation.json`.

## Four-group AVX2 rank partitioning (2026-12-06)

The retained implementation is `candidate-rank-batch128`, following
`candidate-flat-periodic512`. All 44 Root library Rust files match the frozen
snapshot after removing the benchmark-only feature wrapper. Their SHA-256 is
`f956e65dc6d718ca5f5b47fd2d3a049d6e85dfd9479e4a9a90f9e3fd113b40fa`.
The 4x v3/v4 and 2x-C-at-the-same-compression goals remain unmet.

The AVX2 rank partitioner loads four complete 32-byte vectors before writing either
child, computes their independent masks and population counts, then emits the
existing masks and stable child streams with sequential cursors. A local macro
avoids repeating the shuffle/store implementation four times. The existing sparse
sampler, 32/16-byte/scalar tails, disabled-output handling and required slack remain
unchanged. No allocation, ISA requirement, format field, marker, padding, version,
writer policy or encoded-size change is introduced. Native v4 still selects its
existing AVX-512 byte-compression partitioner; the new AVX2 batch is unselected there.

### Measurements and retained tradeoffs

All short rows remain unchanged. Ratios are predecessor time divided by candidate
time; values above one are faster. Prefix runs use the original 28 files capped at
512 KiB, six modes, three alternating 20 ms target samples, fixed argv[0], CPU 4,
default release codegen and frame pointers. The v3 runtime and libc AVX-512 paths
are disabled. Native v4 uses this host's optional extensions. Minimum v4 masks
VBMI/VBMI2/GFNI/BITALG/VPOPCNT dispatch and libc AVX-512; it is a dispatch experiment
on this Xeon, not a result from separate minimum-v4 hardware.

| Model | v3 encode | v3 decode | Native v4 encode | Native v4 decode | Minimum v4 encode | Minimum v4 decode |
|---|---:|---:|---:|---:|---:|---:|
| Two groups, sequential cursors | 1.0015x | 1.0009x | 1.0024x | 1.0009x | 1.0140x | 0.9992x |
| Two groups, prefix cursors | 1.0031x | 1.0001x | 1.0014x | 0.9979x | 1.0006x | 0.9972x |
| Four groups, sequential cursors | 1.0096x | 1.0024x | 1.0017x | 1.0001x | 1.0175x | 0.9964x |
| Four groups, prefix cursors | 1.0124x | 1.0030x | 1.0011x | 0.9968x | 1.0143x | 0.9931x |
| Retained four-group macro | 1.0086x | 1.0031x | 0.9995x | 0.9991x | 1.0161x | 0.9933x |

The macro source is measured as `probe-rank-batch4-macro`. Its normalized library
source is identical to `candidate-rank-batch128`; the only raw Rust-source difference
is whitespace in the appended benchmark feature wrapper. Their registered source
hashes differ accordingly. The final candidate is additionally measured directly
on whole files, against C, on constructors and in the external query caller.

A separate paired whole-file sweep uses all original files without the 512 KiB cap:

| Operation | v3 | Native v4 |
|---|---:|---:|
| Encode | 1.0081x | 0.9991x |
| Decode | 1.0022x | 0.9997x |

No whole-file case is more than 5% slower in that sweep. Default predicate/integer
GMs for the macro are 0.9978x/1.0040x on v3 and 1.0112x/0.9954x on native v4.
Forty aligned/odd-block predicates per tier give 1.0048x/1.0001x, with independent
scalar oracles, identical encoded hashes and no case more than 5% slower.

Three rotating controlled runs targeting 350 ms confirm useful v3 cycle reductions.
The original sequential prototype gives 1.0250x on Dickens OP-PH and 1.0138x on NCI
PHA; the macro gives 1.0160x and 1.0163x. JSON PHA-exact is nearly neutral at 1.0019x
for the macro. The prefix-cursor prototype's short Dickens advantage does not
survive controlled timing: 0.9984x cycles, despite fewer instructions. It is not
selected. The both-output AVX2 function grows from 803 to 1,796 bytes, with no static
vector stack operands in the selected disassembly. All 42 selected v3 disassemblies
contain neither ZMM nor mask-register operands.

One retained tradeoff remains: minimum-v4 CounterID PHA-auto gives 0.9582x elapsed
and 0.9558x cycles in nine longer timings plus five whole-process counter runs:
4.36% more time and 4.62% more cycles. The reason is not established. The large
short-run native integer and minimum-v4 Chinese decoder outliers clear in those
longer checks. The original minimum-v4 decode GM of 0.9933x is preserved, rather
than replaced or rescaled by the rechecks.

### Constructor feature audit

The first public-constructor sweep showed 0.9860x on v3 and 0.9980x on native v4,
with several longer rechecks also slower. It was not a comparison of identical
build features. A freshly prepared candidate still had Divan/Rand dev dependencies;
the predecessor's ordinary benchmark build had stripped them. Cargo's actual
fingerprint graph shows the first constructor executable linked num-traits with
`default,std`, whereas the matching stripped manifests link it without features.
The library's own feature list alone did not expose this difference.

The matching-manifest rerun covers all 300 constructor cases per tier and gives
0.9994x on v3 / 0.9992x on native v4, with all 600 serialized trees identical.
Both remaining short outliers receive three alternating 100 ms timings and three
250 ms target counter runs; their cycle ratios are 0.9995x and 0.9962x. The initial
sweep and all 44 initial long rechecks remain archived, but are not attributed to
the rank-partition change. `rank-batch128-constructor-linked-features.json` resolves
the actual executable-to-library-to-dependency fingerprints. Future standalone
performance runs must normalize manifests before building and inspect dependency
features as well as the library's own features.

### Tree-fitting census and PR coverage

Existing planning already deduplicates accepted plain trees and shapes only the
surviving trees. At the extra Huffman-fit gate, the corrected census finds 260 fit
attempts at the 512 KiB cap and 2,596 at the 8 MiB cap, per encode across the suite.
None has an exact histogram match with any preceding segment. An exact-histogram
reuse shortcut is therefore not implemented. Raw logs count both the fixture encode
and one measured invocation; the totals are twice these values. The first diagnostic
had logging disabled by default features and is not evidence for zero fit attempts.

All five complete models are compared locally with all 19 unchanged pinned open PRs
using the original public API scope: reused output, real encoding/decoding workspaces,
and parsing/tree reconstruction on decode. Historical medians are unscaled. For the
retained macro, fresh-control elapsed/archive drift is 1.0035x/1.0016x for v3
encode/decode and 1.0022x/1.0012x for native v4. The retained per-PR GM ranges are:

| Tier | Encode versus each PR | Decode versus each PR |
|---|---:|---:|
| v3 | 1.9033x–2.5415x | 1.3700x–1.6903x |
| Native v4 | 1.9354x–2.1379x | 1.1190x–1.2938x |

These are aggregate comparisons, not guarantees for every case. The existing PR 80
comparison-only duplicate-helper build fix remains explicit. The final inventory,
checked at 2026-12-06 17:42:24 UTC, contains the same 102 branch names / 100 distinct
heads and 19 PR heads. Prior selected-hotpath inspection remains available; this
does not claim every branch was fully reviewed or benchmarked.

### Fresh C comparison and verification

C remains pinned and tracked-clean at
`16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, GCC 14.2.1, Release/O3, profiling off.
The same-process runner alternates Rust/C first, uses preallocated output, validates
both decoders and records three 25 ms target samples per shared mode/input. Native
C uses its Sapphire Rapids/GNR kernel; v3 and the minimum-v4 comparison use C AVX2.
The four shared Huffman modes have no OP counterpart in C.

| Input scope / tier | Encode versus C | Decode versus C |
|---|---:|---:|
| 512 KiB cap / v3 | 2.3034x | 1.7585x |
| 512 KiB cap / native v4 | 1.6751x | 1.6198x |
| Whole files / v3 | 2.2404x | 1.7044x |
| Whole files / native v4 | 1.7429x | 1.5959x |
| Whole files / minimum v4 with C AVX2 | 2.6283x | 1.7973x |

Whole-file encoded-size GM is 0.929190x C, maximum growth 1.641148%, and only 37/112
cases are equal or smaller than C. Prefix figures are 0.929079x, the same maximum,
and 44/112 cases. Compression is unchanged from the preceding Rust implementation.
Neither 2x decoding nor equal-or-smaller compression in every case is achieved.

Validation passes 128 std / 125 no_std library tests, four doctests per configuration,
both full ASAN suites, both Clippy configurations, MSRV 1.91, docs, workspace and
formatting. Six targeted tests actually execute under instrumented-std MSAN; this
is not a full MSAN-suite claim. Five models pass 30 normal/ASAN partition test
executions and 840 ASAN corpus cases with predecessor sizes and hashes. All ordinary,
whole-file and odd-query byte comparisons match their preceding writers exactly.

The phase preserves 18,144 prefix/whole byte timing rows, 7,056 minimum-v4 rows,
924 auxiliary rows, 480 odd-query rows, two 3,600-row constructor sweeps, 87 controlled
ROI counter records, 30 flamegraphs and 42 selected disassemblies. Untimed initial
compiler failures from duplicate unused population-count bindings are preserved;
fresh labels hold the corrected sources, without relaxing warnings.

The authoritative record is `target/x86-prs/rank-batch128-final-audit.json`.
`rank-batch128-source-audit.json` verifies all 26 comparison snapshots.
Drivers and their hashes are preserved in
`target/x86-prs/drivers-rank-batch128/manifest.json`; raw measurements, flamegraphs,
disassembly, feature fingerprints and all rechecks remain alongside them.


## Fused native mapping and root partitioning (2026-12-06)

The retained source is `candidate-mapped-root-inline`, following `candidate-rank-batch128`.
All 46 library Rust files match the frozen snapshot after removing the benchmark-only
feature wrapper, SHA-256 `c1c7c0716c892e2bce8fc6a600f2f7677d2e10fbd2ec9c34ea59f09cf628b826`.
The 4x v3/v4 and 2x-C-at-the-same-compression goals remain unmet.

The native AVX-512 encoder combines trusted original-byte lookup and the first binary
partition. It loads four 64-byte inputs, maps their symbols through the existing
64/128/256-entry lookup, then emits the original root bitmap and stable rank streams.
Every tree shape that could select `RawQuad` stays on the preceding writer path,
including shapes whose later PHA guard might reject that marker. The common binary
header/child tail is factored with an inline helper. The codec's `forbid(unsafe_code)`
remains; target intrinsics stay in SIMD code behind feature and buffer checks.

There is no new workspace allocation, portable ISA requirement, format field, feature
bit, marker, padding, version, writer policy or encoded-size change. The existing
64-byte output slack is checked explicitly. V3 and minimum-v4 dispatch do not select
the new kernel; their execution uses the existing fallback.

### Stage probes and actual coverage

The existing narrow fused mapper handled a single live child and was already rejected
in favor of raw leaf-first compaction. This investigation targets the remaining
both-child roots, rather than repeating that experiment. The initial general-path
census finds no flat roots here because earlier container fast paths handle them.
Its atomics measure coverage, not time; all 336 diagnostic sizes/hashes match the
retained predecessor.

An isolated same-binary comparison uses the actual retained mapper plus in-place
partitioner, the same physical output buffers, five rotating 2 ms target samples,
three symbol bounds, four distributions, five lengths and one/eight buffer sets.
One/two/four-vector fusion gives 1.3529x/1.3685x/1.4163x geometric stage speedups.
The independent full/packed-store screen has 4,200 rows: full stores give
1.3922x/1.4067x/1.4195x, while packed compress stores give only
0.6738x/0.7327x/0.7373x. Packed stores are rejected at this partial-stage screen.
The two oracle batches execute 63,360 calls each normally and under ASAN, covering
lookup bounds, all tail lengths represented in the matrix, pivots, source offsets,
exact source allocations, both stable output streams and surrounding canaries.
These are stage results, not full-codec gains.

The final coverage census records 1,402 fused native roots / 45,386,954 input bytes,
400 roots using the 128-entry lookup and 1,002 using all 256 entries. All 88 potential
RawQuad roots / 2,737,856 bytes retain the existing mapper/writer. The sum reconciles
exactly with the 48,124,810 previously mapped root bytes. V3 records zero fused calls
and the same 29,995,160 remaining mapped bytes. All 336 final diagnostic streams
match their uninstrumented sizes/hashes.

### Full codec and integration choice

All complete variants are compared locally with all 19 unchanged pinned PRs using
the original public API scope: reused output, actual internal workspaces, and
parsing/tree reconstruction on decode. Historical PR medians are unscaled. Timings
use CPU 4, fixed argv[0], the original 28 files, six modes, three alternating 20 ms
target samples, default release 16 CGU, debug level 1 and frame pointers. V3 runtime
and libc AVX-512 are disabled; native v4 may use the host's optional extensions.
Minimum-v4 additionally masks optional VBMI/VBMI2/GFNI/BITALG/VPOPCNT dispatch and
libc AVX-512. It is not a measurement on separate minimum-v4 hardware.

| Full codec variant | v3 encode | Native v4 encode | Native v4 decode |
|---|---:|---:|---:|
| One-vector fusion, separate modules | 1.0000x | 1.0285x | 0.9993x |
| Two-vector fusion, separate modules | 1.0000x | 1.0268x | 1.0000x |
| Four-vector fusion, separate modules | 1.0005x | 1.0293x | 0.9999x |
| Retained integration in existing modules | 0.9985x | 1.0312x | 0.9992x |

The first checked four-vector source, `candidate-mapped-root`, confirms roughly
2.95% native prefix / 2.73% native whole-file encode gains. However, matched-feature
constructor sweeps show 0.9891x v3 / 0.9851x native v4. The actual executable-to-library
fingerprints confirm num-traits without features in both versions, unlike the preceding
phase's dev-dependency confound. Keeping the same helper items in existing modules,
without changing compiler flags, restores constructor GMs to 0.9997x / 0.9987x, with
all 600 trees identical. We observe the module-placement effect; no more specific
compiler cause is claimed. Both source integrations and every raw result remain.

Prefix and constructor data for the retained source are measured as
`probe-mapped-root-same-module`. All 46 normalized library files are identical to
`candidate-mapped-root-inline`; only whitespace in the appended benchmark feature
wrapper differs. Whole files, minimum-v4, C, odd queries and final profiles measure
the final candidate directly. No timing rows are renamed or rescaled.

| Scope / operation | v3 | Native v4 | Minimum v4 |
|---|---:|---:|---:|
| Prefix encode | 0.9985x | 1.0312x | 1.0003x |
| Prefix decode | 1.0003x | 0.9992x | 0.9992x |
| Whole-file encode | 0.9975x | 1.0307x | — |
| Whole-file decode | 0.9991x | 0.9994x | — |

Native controlled encode-only ROI runs, three rotating repetitions targeting 350 ms,
confirm cycle ratios of 1.0731x on Dickens OP-PH, 1.0458x on JSON PHA-exact and
1.0468x on Chinese OP-PH. Instructions improve by 1.0646x/1.0384x/1.0564x.
Cycles and L1-event flamegraphs and selected assembly remain alongside raw counters.
The final source contains the same register-compress/full-store kernel selected by
the stage screen; packed compress stores are not adopted.

### Query, integer and outlier guards

Default query/integer short GMs are
1.0003x/0.9949x on v3 and
1.0036x/0.9792x on native v4.
All 24 integer cases receive three alternating 100 ms timings and three whole-process
250 ms target counter runs. Elapsed GMs are 0.9975x / 0.9940x; instructions are
unchanged geometrically. A slower native uniform31 OP-PHA case and a wall/counter
mismatch on wide56 OP-PHA receive a separate common controlled decode-only caller,
with eight warmups, matching encoded fixture hashes and five alternating 350 ms
samples. Uniform31 gives 0.9891x elapsed / 0.9888x cycles; wide56 gives 1.0810x /
1.0814x. This different controlled caller supports its own within-caller comparison;
it does not replace the original short rows or whole-process counters.

Forty aligned/odd-block predicates per tier give 0.9944x /
0.9989x, with scalar oracles and identical encoded hashes.
A retained v3 Dickens PHA equality-32 query at block size 8191 gives 0.9532x elapsed /
0.9534x whole-process cycles in nine longer timings plus five counter runs: about
4.91% more time and 4.88% more cycles, with unchanged instruction counts. The cause
is unproven. The native whole-file Apache PHA short row is 0.9020x; the same longer
protocol gives 1.0854x elapsed / 1.0934x cycles. Both original rows remain unchanged.

### C, inventories and verification

C remains tracked-clean and pinned at `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`,
GCC 14.2.1, Release/O3, profiling off. The common same-process caller alternates the
first side, reuses output, checks both round trips and records three 25 ms target
samples in the four shared Huffman modes. C has no OP counterpart. Native C selects
its SPR/GNR implementation; v3 and the minimum-v4 comparison use C AVX2. These are
fresh absolute C ratios, not a rescaling of the predecessor's C runs.

| C comparison | Encode | Decode |
| 512 KiB cap / v3 | 2.2912x | 1.7580x |
| 512 KiB cap / v4 | 1.8938x | 1.6205x |
| Whole files / v3 | 2.2337x | 1.7137x |
| Whole files / v4 | 1.8360x | 1.5991x |
| Whole files / minimum-v4 | 2.6224x | 1.7829x |

Whole-file size GM remains 0.929190x C, maximum growth 1.641148%, with 37/112 cases
equal or smaller; capped figures are 0.929079x and 44/112. No compression change is
introduced relative to the preceding Rust writer. The speed targets remain unmet.

Against each open PR, encode GM ranges are
1.9016x–2.5392x on v3 and
1.9960x–2.2048x on native v4;
decode ranges are 1.3694x–1.6896x and
1.1176x–1.2922x. These are aggregate
comparisons, not per-case guarantees. The inventory checked at 2026-12-06 19:25:44 UTC
still has 19 PRs and 102 branch names / 100 heads. Prior selected-hotpath review is
preserved; this does not claim every branch was fully reviewed or benchmarked.

The selected source passes 129 std / 126 no_std library tests, four doctests per
configuration, both full ASAN suites, both Clippy configurations, MSRV 1.91, docs,
workspace and formatting. Eight tests actually execute under instrumented-std MSAN,
including the new direct fused-root wire/bounds test; no full MSAN-suite pass is claimed.
That test covers both tree modes, flat/nonflat trees, skewed/constant/varied data,
root-shape fallback, lengths around vector/block boundaries, source offsets, minimal
workspaces, canaries and decoder equality. It requires both successful fused calls
and RawQuad fallbacks and checks disabled-feature paths too.

All ordinary, whole-file and diagnostic byte size/hash comparisons are identical to
the predecessor. Five complete source/integration timing cohorts preserve their raw
rows; the partial instruction screens are kept separate. The audit records 840 ASAN
corpus cases across prototypes and final sources, 72 native encoder ROI records,
20 controlled integer ROI records, 16 flamegraphs and 63 selected disassemblies.
Compiler/lint failures and their immutable source labels are preserved; fixes do not
relax the codec's unsafe ban or global warning policy.

The authoritative record is `target/x86-prs/mapped-inline-final-audit.json`, with
`mapped-inline-source-audit.json` verifying all 29 comparison snapshots.
Drivers and hashes are preserved in `target/x86-prs/drivers-mapped-inline/manifest.json`.

## Direct three-symbol bitmaps (2026-12-06)

The retained source is `candidate-three-symbol-hybrid`, following
`candidate-mapped-root-inline`. All 48 library Rust files match the frozen snapshot after
removing its benchmark feature wrapper; normalized SHA-256
`243dd45385b2173994548de744c76b57594644b58da1c43ade57b4fd95ad94f5`. The 4x v3/v4 and
2x-C-at-the-same-compression goals remain unmet.

Trusted three-symbol leaf chains now generate their two existing binary bitmaps directly from
original bytes. AVX2 or AVX-512BW equality masks build the root bitmap. BMI2 PEXT packs the
child bitmap from the surviving source positions, with a bounded 64-bit carry. AVX2 counts child
ones inline. Native AVX-512 loads two source chunks before emitting either, then counts the
completed child bitmap using the existing SIMD popcount routine. Full chunks use explicit
eight-byte stores; only the tail uses a bounded copy. The first prototype accidentally emitted a
memcpy call per root word, visible in its disassembly. Separating full chunks and the tail
removes that call from the hot loop.

The codec keeps its unsafe-code ban. Target intrinsics remain in SIMD code, included in existing
modules; no compiler-policy change or new helper module is introduced. Dispatch checks AVX2,
BMI2 under the existing fast-PDEP CPU policy, and POPCNT explicitly. AVX-512 dispatch uses the
existing F/BW/DQ/VL baseline gate; VBMI/VBMI2 are unnecessary for this path. Inputs and both
bitmap planes have exact bounds, including partial bytes.

The direct route runs before general rank/partition workspace growth. An empty encoder therefore
avoids those buffers for this shape. It preserves both serialized binary nodes and calls the
existing bitmap writer and frame finisher. **No field, feature bit, marker, padding, version,
writer policy or encoded-size change is introduced.** Ordinary, whole-file and minimum-v4
sizes/hashes match the preceding writer in every case.

### Coverage and rejected candidates

The diagnostic census records 574 one-child roots / 18,583,484 bytes per tier across the capped
corpus. Complete three-symbol chains account for 48 roots / 1,572,864 bytes, with only 90 bytes
entering their first child. Complete five-symbol chains account for another 48 roots / 1,572,864
bytes, with 45,972 child bytes. The census is coverage evidence, not timing; it verifies all 336
capped tier/input/mode size/hash pairs.

The general two-to-four-bitmap experiment was narrowed after the five-symbol case remained
slower. Eight complete stage variants plus the first three-symbol variant and final hybrid
source are each compared locally with all 19 unchanged pinned open PRs using full original-API
measurements. Historical PR medians remain unscaled; fresh control drift is recorded separately.
Test/lint-only intermediate snapshots are not presented as additional performance variants.

| Variant | V3 encode | Native v4 encode |
|---|---:|---:|
| `probe-encode-spine-v1` | 0.9696x | 0.9675x |
| `probe-encode-spine-v2` | 0.9750x | 0.9612x |
| `probe-encode-spine-v3` | 0.9869x | 0.9742x |
| `probe-encode-spine-v4` | 0.9966x | 0.9873x |
| `probe-three-symbol-carry64` | 1.0041x | 1.0002x |
| `probe-three-symbol-phflags` | 1.0058x | 0.9992x |
| `probe-three-symbol-postcount` | 1.0043x | 1.0026x |
| `probe-three-symbol-hybrid2` | 1.0030x | 1.0014x |
| `probe-encode-spine-three` | 1.0047x | 1.0011x |
| `candidate-three-symbol-hybrid` | 1.0025x | 1.0036x |

Replacing the 128-bit accumulator with a 64-bit carry improved the sparse cases. A PH-only
zero/one-flag specialization was rejected. Moving the terminal popcount to the completed bitmap
helped native AVX-512, while AVX2 retained the faster inline count. The two-chunk native
schedule removed the earlier large moderately sparse regressions in the synthetic sweep.
Final-source synthetic and long rechecks remain authoritative.

### Measured results and limits

All paired Rust results below compare with the preceding retained source, with reused output,
actual parsing/workspace costs, CPU4, fixed argv0 and alternating sample order. Ordinary
snapshots strip dev-dependencies; linked fingerprint markers and actual binary hardlinks verify
matching library features `["default"]` and num-traits features `[]` for both versions and
tiers. Release remains 16 CGU with debug information and frame pointers, without PGO/LTO. Native
v4 may use optional host extensions elsewhere.

| Scope | V3 encode | V3 decode | Native v4 encode | Native v4 decode |
|---|---:|---:|---:|---:|
| 512 KiB cap | 1.0025x | 0.9981x | 1.0036x | 0.9999x |
| Whole files | 1.0039x | 0.9992x | 1.0039x | 1.0016x |

Minimum-v4 capped encode/decode are 1.0081x / 1.0025x. Original short rows remain intact; no
broad gain is inferred by replacing outliers with longer checks.

Controlled encode-only measurements use eight warmups and five alternating 350 ms target
samples, enabling counters after setup and disabling them before teardown. Size/hash pairs
match.

| Tier / case | Elapsed speedup | Cycle speedup | Instruction ratio |
|---|---:|---:|---:|
| v3 / counter-ph | 1.1249x | 1.1249x | 0.9878x |
| v3 / counter-pha | 1.1182x | 1.1190x | 0.9883x |
| v3 / adv-ph | 0.9897x | 0.9899x | 0.9980x |
| v3 / mobile-op | 1.0016x | 1.0018x | 0.9987x |
| v4 / counter-ph | 1.1855x | 1.2206x | 0.9117x |
| v4 / counter-pha | 1.1750x | 1.2103x | 0.9163x |
| v4 / adv-ph | 1.0052x | 1.0060x | 0.9962x |
| v4 / mobile-op | 1.0123x | 1.0124x | 0.9986x |

Instruction ratios use old/new counts; fewer cycles can accompany more retired instructions. The
two unselected control columns are measured with the same caller. Eight cycle/L1-miss
flamegraphs and 20 selected disassemblies accompany 80 controlled ROI records.

| Guard | V3 | Native v4 |
|---|---:|---:|
| Default queries | 1.0013x | 1.0002x |
| Integer decode | 0.9993x | 0.9775x |
| 40 odd/aligned queries | 1.0014x | 1.0012x |
| 300 public constructors | 0.9999x | 0.9974x |
| 320 synthetic three-symbol cases | 1.1929x | 1.1379x |

Synthetic cases cover balanced/skewed inputs, a dominant middle symbol, short and full blocks,
four modes, and cold/reused encoders; all 640 old/new size/hash pairs match. Every
public-constructor tree matches. Material short regressions are rechecked with nine >=100 ms
timings and five fixed-work whole-process >=250 ms counter samples, without rewriting the
original records.

| Rechecked case | Longer elapsed | Whole-process cycles |
|---|---:|---:|
| v3 / hits.OS.u8 / op-pha decode / 512 KiB cap | 0.9981x | 0.9914x |
| v3 / ref.calgary_pic / op-pha decode / 512 KiB cap | 0.9323x | 0.9635x |
| v3 / ref.calgary_pic / op-pha decode / whole | 0.9362x | 0.9652x |
| v4 / int / uniform31 ph | 1.0025x | 0.9981x |
| v4 / int / uniform31 pha | 1.0145x | 1.0210x |
| v4 / int / wide56 ph | 1.0293x | 1.0225x |
| v4 / int / wide56 op-pha | 1.0096x | 1.0021x |
| v4 / hits.Robotness.u8 / pha encode / whole | 0.9915x | 1.0104x |
| v4 / ref.dna_fasta.fa / pha encode / whole | 1.0030x | 1.0011x |
| v3 / constructor 5 symbols, width 1, depth 4 | 0.9989x | 0.9999x |
| v4 / constructor 96 symbols, width 2, depth 7 | 0.9631x | 0.9634x |
| v4 / constructor 128 symbols, width 0, depth 9 | 0.9618x | 0.9671x |
| v4 / constructor 224 symbols, width 2, depth 8 | 0.9294x | 0.9337x |

The retained tradeoffs include Calgary OP-PHA decode (about 7% more elapsed time and 4% more
whole-process cycles) and the native 224-symbol/width-2/depth-8 constructor (about 8% more
elapsed time and 7% more cycles). Instructions remain nearly identical in these callers; branch
misses increase. The cause is not established. These individual losses remain visible alongside
the aggregate encoder and three-symbol gains.

### C and verification

C remains tracked-clean at `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, GCC 14.2.1, Release/O3,
profiling off. The paired caller alternates first side, reuses output and checks both round
trips. Three 25 ms target samples cover four shared Huffman modes; C has no OP equivalent. C
uses SPR/GNR kernels for native v4 and AVX2 for v3/minimum-v4. The C runner retains its
established benchmark dependency configuration; these absolute ratios do not replace paired Rust
old/new evidence.

| C comparison | Encode | Decode |
|---|---:|---:|
| 512 KiB cap / v3 | 2.3173x | 1.7532x |
| 512 KiB cap / v4 | 1.9138x | 1.6231x |
| Whole files / v3 | 2.2413x | 1.7103x |
| Whole files / v4 | 1.8524x | 1.6012x |
| Whole files / minimum-v4 | 2.6224x | 1.7955x |

Against individual pinned open PRs, encode GMs range from 1.9075x to 2.5472x on v3 and 2.0102x
to 2.2205x on native v4. Decode ranges are 1.3684x to 1.6884x and 1.1201x to 1.2950x. These are
aggregate comparisons, not per-case guarantees.

Whole-file size GM is 0.929190x C, maximum growth 1.641148%, with 37/112 cases equal or smaller.
No size change follows from this round. The final inventory at 2026-12-06 20:49:24 UTC has 19
PRs and 102 branch names / 100 heads. Prior selected-hotpath coverage is preserved; every branch
is not claimed to have been fully reviewed or benchmarked.

The exact source passes 130 std / 127 no_std library tests, four doctests per configuration,
full ASAN suites, both Clippy configurations, MSRV 1.91, docs, workspace and formatting checks.
The new direct and trusted wire/bounds oracle makes 69,120 comparisons per complete std+no_std
run, including input alignments, bitmap guards, constant children, every relevant boundary and
native/minimum-v4/AVX2 dispatch. The targeted test also actually runs under instrumented-std
MSAN in both feature configurations. A full MSAN-suite pass is not claimed because of the
independently reproduced LLVM AVX-512 u32-DP scatter shadow issue.

Reproduction drivers: `target/x86-prs/drivers-three-symbol-hybrid/manifest.json`. Raw data,
source identities, all-PR comparisons, counter/flamegraph indexes, synthetic results and final
audit remain in `target/x86-prs/three-symbol-hybrid-*`. An odd-query build first failed in the
Rustup proxy; pinning the existing installed toolchain resolved it. Failed logs remain archived.
The v2 post-run stops intentionally after its whole-file round when dispatch was tightened to
check POPCNT explicitly; final hybrid measurements use a fresh immutable snapshot.

## Compact runtime trees and predicate scratch (2026-12-06)

The retained source is `candidate-compact-spine-v2`, following `candidate-three-symbol-hybrid`.
All 48 library Rust files match the immutable snapshot after removing its benchmark CPUID
wrapper. Normalized SHA-256: `8a512c20d1497a64712b000f4c1b2e679564b4f3f4e5749d8db4cdd3733158af`.
The broad 4x v3/v4 and 2x-C-at-the-same-compression goals remain unmet.

Compiled child indices now use `u8`: a 256-symbol binary tree needs at most 255 internal nodes.
A compile-time capacity assertion and existing checked insertion bounds protect every
conversion. Raw construction arenas still use `u16` indices and up to 512 raw nodes; public
inspection/trace IDs remain unchanged through explicit widening adapters. `ChildSpec` shrinks
from 4 to 2 bytes, each runtime node from 10 to 6 bytes, and `PivcoTree` from 3,338 to 2,314
bytes (30.7% smaller). The raw-node layout is unchanged. Tree compilation initializes the final
object fields directly, avoiding intermediate full-capacity buffer copies.

In the selected native `compile_raw_tree::<512>` disassembly, function text shrinks from 1,417
to 1,105 bytes and explicit stack reservations from 6,712 to 2,600 bytes. The final memcpy
remains: its size falls from 3,338 to 2,314 bytes. Intermediate aggregate copies are removed;
final return copying is not claimed to disappear.

Predicate evaluation uses one output-sized byte arena on x86, plus the existing bounded SIMD
guard and page-shift headroom. Every active child is placed in its parent output tail, so its
end stays at the block end through recursion. All x86 merge kernels already check readable
capacities. Non-x86 targets retain the former full-block guard. Bitmap scratch is bounded by the
requested predicate path rather than the deepest unrelated branch; fused RawQuad paths can only
reduce the required slots. Root-only raw and constant bitmaps borrow the wire and need no
materialized bitmap allocation. The codec unsafe-code ban remains in force.

**No wire format, field, marker, feature bit, padding, writer policy, tree choice or
encoded-size change is introduced.** Capped, whole-file and minimum-v4 old/new encoded sizes and
hashes match in all 168 cases per tier. All 600 public-constructor serialized trees match. The
new all-threshold skewed-tree oracle covers adaptive/raw bitmaps, flat/binary trees, equality
and ordered ranges, and odd block boundaries. Its explicit construction weights are scaled above
the u32 dispatch threshold so the predicate path also runs under native instrumented-std MSAN;
it does not change production sampling.

### Measurements and rejected variants

Timings use CPU 4, a common argv[0], alternating order, medians of three target-20-ms samples,
ordinary release 16 CGU with debug information/frame pointers, and no PGO or LTO. V3 disables
runtime and libc AVX-512; native v4 permits optional host instructions. Minimum-v4 separately
disables VBMI/VBMI2, GFNI, BITALG and VPOPCNT dispatch. The linked ordinary binaries have pivco
default features and num-traits features `[]`; the C runner retains its established benchmark
dependency configuration.

| Scope | V3 encode | V3 decode | Native v4 encode | Native v4 decode |
|---|---:|---:|---:|---:|
| 512 KiB cap | 1.0067x | 1.0023x | 1.0053x | 1.0029x |
| Whole files | 1.0052x | 1.0019x | 1.0062x | 1.0028x |

Minimum-v4 capped encode/decode are 1.0053x / 1.0017x.

| Guard | V3 | Native v4 |
|---|---:|---:|
| 10 default queries | 1.0433x | 1.0658x |
| 12 integer cases | 1.0009x | 1.0042x |
| 40 odd/aligned queries | 1.0396x | 1.0286x |
| 300 public constructors | 1.0241x | 1.0299x |

Thirteen private performance variants plus the retained source are each compared with all 21
pinned open PRs using original-API byte operations. Historical PR medians remain unscaled; every
experimental cohort also contains a fresh current control. Test/lint-only intermediate snapshots
are not additional performance variants.

| Variant | V3 encode | V3 decode | Native v4 encode | Native v4 decode |
|---|---:|---:|---:|---:|
| `probe-spine-sigma-guard` | 1.0030x | 0.9997x | 1.0023x | 0.9976x |
| `probe-spine-ranklen-guard` | 1.0015x | 1.0049x | 0.9972x | 1.0004x |
| `probe-ranklen-only` | 1.0039x | 1.0009x | 1.0009x | 0.9988x |
| `probe-tree-compile-direct-fields` | 1.0051x | 1.0008x | 1.0016x | 0.9976x |
| `probe-compact-child-index-v7` | 1.0023x | 1.0047x | 1.0048x | 1.0063x |
| `probe-tree-direct-inline` | 1.0003x | 0.9996x | 1.0034x | 0.9999x |
| `probe-compact-direct-fields` | 1.0050x | 1.0009x | 1.0058x | 1.0048x |
| `probe-compact-node8` | 1.0043x | 1.0091x | 1.0026x | 1.0039x |
| `probe-spine-one-buffer` | 0.9998x | 1.0002x | 0.9982x | 0.9998x |
| `probe-compact-spine-one-buffer` | 1.0046x | 1.0018x | 1.0061x | 1.0043x |
| `probe-spine-bounded-scratch` | 1.0048x | 1.0018x | 1.0055x | 1.0040x |
| `probe-spine-predicate-depth-v2` | 1.0089x | 1.0030x | 1.0062x | 1.0035x |
| `probe-guarded-shallow` | 0.8761x | 1.0062x | 0.8107x | 1.0014x |
| `candidate-compact-spine-v2` | 1.0067x | 1.0023x | 1.0053x | 1.0029x |

The sigma guard and inherent rank-length getters had mixed sub-percent results. An eight-byte
aligned runtime node also passes tests and preserves the wire, but its tree occupies 2,832 bytes
and its tradeoffs did not justify the larger footprint. The six-byte layout plus direct field
construction is retained.

The guarded shallow-tree transplant from PR #111 accepts a candidate only below 0.5% modeled
raw/effective-bit growth and with a modeled decode gain. It changes only the capped Chinese
PH/PHA cases (+296 bytes, +0.0809%) but slows aggregate encode to 0.8761x on v3 and 0.8107x on
native v4. Its expensive extra shape search is rejected. Fresh-tree Swift/Turbo/Hyper/Flat modes
are also tested separately; they are not adopted as default substitutes. The TreeCache API is
not timed in this round.

The separate shallow-mode sweep pins PR #111 at `5c9477bc`. The subsequent refreshed heads
(`58bf8fe9` for #110 and `b0cb477c` for #111) change the unseen-symbol scan and PH destination
writing; the tree/shape files are identical. Their updated default API is benchmarked in a fresh
cohort with the retained source. Root already has full-alphabet AVX2 coverage and direct
destination writing for general blocks, including PHA. No additional library code is imported
after that refresh.

| Whole-file shallow mode vs retained predecessor | Encode | Decode | Size GM | Maximum growth |
|---|---:|---:|---:|---:|
| v3 / swift | 0.6704x | 0.8205x | 1.04373x | 37.153% |
| v3 / turbo | 0.7380x | 0.6328x | 1.09106x | 87.874% |
| v3 / hyper | 1.0620x | 0.9753x | 1.25828x | 185.941% |
| v3 / flat | 1.4689x | 1.2499x | 2.03064x | 25168.462% |
| v4 / swift | 0.5045x | 0.9960x | 1.04373x | 37.153% |
| v4 / turbo | 0.6318x | 0.9074x | 1.09106x | 87.874% |
| v4 / hyper | 0.7737x | 1.0908x | 1.25828x | 185.941% |
| v4 / flat | 0.9205x | 1.6766x | 2.03064x | 25168.462% |

### Allocation, counters and regressions

The first compact candidate regressed the v3 Mozilla OP-PHA `<128` query by about 8% elapsed
while user cycles/instructions barely changed. Whole-process software counters found roughly
42,000 minor faults per new run versus roughly 500 for the predecessor. An explicit equal-heap
diagnostic removes that gap. This is a real allocator interaction, not discarded timing noise;
all default-policy measurements remain intact. The retained predicate-path bound reduces the
Mozilla query workspace from 111,168 to 62,272 bytes in the resource oracle, without changing
production allocator settings.

| Controlled caller | Elapsed speedup | User-cycle speedup | Instruction ratio |
|---|---:|---:|---:|
| mozilla-query | 1.1128x | 1.0305x | 0.9986x |
| counter-query | 1.1647x | 1.1648x | 0.9891x |
| ctor224 | 0.9984x | 0.9989x | 1.0010x |
| ctor128 | 0.9944x | 0.9945x | 1.0487x |
| samba-decode | 0.9970x | 0.9983x | 0.9987x |
| calgary-decode | 1.0352x | 1.0361x | 1.0032x |

Sixty controlled ROI records enable perf after setup and disable it before teardown. Twelve
cycle/L1-miss flamegraphs and selected disassemblies accompany them. Caller-specific results
stay separate: the controlled odd-query caller and public default query need not have identical
allocation histories. The older Calgary and constructor losses in the preceding section remain
historical evidence; a different caller does not erase them.

Every final-source short >5% regression is rechecked with nine alternating >=100-ms samples and
five fixed-work >=250-ms whole-process counter pairs. Original rows are retained.

| Rechecked case | Longer elapsed | Counter-run elapsed | User cycles |
|---|---:|---:|---:|
| v4 / silesia.mr / pha-auto encode / cap | 1.0018x | 1.0259x | 1.0246x |
| v3 / constructor 127, width 1, depth 7 | 1.0158x | 1.0203x | 1.0200x |
| v3 / constructor 224, width 2, depth 8 | 0.9207x | 0.9217x | 0.9222x |
| v3 / constructor 227, width 2, depth 8 | 0.9613x | 0.9676x | 0.9659x |
| v4 / constructor 32, width 0, depth 9 | 1.0134x | 1.0153x | 1.0156x |
| v4 / constructor 160, width 0, depth 8 | 0.9724x | 0.9692x | 0.9692x |
| v4 / constructor 239, width 0, depth 8 | 1.0016x | 1.0315x | 1.0371x |

The v3 224-symbol/width-2/depth-8 public constructor remains 0.9207x in longer timings and
0.9222x in cycles. Instructions/branches are nearly unchanged, while branch misses increase
about 4.6x. This retained individual loss is separate from the 1.0241x v3 constructor GM and the
near-neutral native controlled constructor. Its cause is not established. The other six final
>5% short losses are within 5% in longer checks.

A final controlled Mozilla software-counter diagnostic measures about two minor faults per query
for the predecessor and essentially zero for the retained source. Default-policy
elapsed/user-cycle speedups are 1.1167x/1.0327x; an explicit equal-heap diagnostic yields
1.0259x/1.0266x. These caller-specific diagnostics remain separate from the default query suite,
and production allocator tunables are unchanged.

### C, inventory and verification

C is tracked-clean at `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, GCC 14.2.1, Release/O3,
profiling off. The paired caller alternates first side, reuses output and checks both round
trips. Three 25-ms target samples cover four shared Huffman modes; C has no OP equivalent.
Native C uses SPR/GNR kernels; v3/minimum-v4 use AVX2. These absolute ratios do not replace
paired Rust old/new evidence.

| C comparison | Encode | Decode |
|---|---:|---:|
| 512 KiB cap / v3 | 2.3221x | 1.7424x |
| 512 KiB cap / v4 | 1.9001x | 1.6221x |
| Whole files / v3 | 2.2546x | 1.7125x |
| Whole files / v4 | 1.8488x | 1.6164x |
| Whole files / minimum-v4 | 2.6394x | 1.7961x |

Whole-file size GM is 0.929190x C, maximum growth 1.641148%, with 37/112 cases equal or smaller.
Size is identical to the predecessor.

Against individual pinned open PRs, encode GMs range 1.8953x–2.5643x on v3 and 1.7798x–2.2252x
on native v4. Decode ranges are 1.3714x–1.6920x and 1.1225x–1.2978x. These are aggregate
comparisons, not per-case guarantees.

The final inventory at 2026-12-06 22:59:18 UTC contains 21 open PRs and 104 branch names / 102
distinct heads. The two new PRs (#110 and #111) are benchmarked at pinned heads; their source
trees were reconstructed from verified Git blobs. All branch names are inventoried and earlier
selected-hotpath review is retained; not every branch body is claimed to have been fully
reviewed or benchmarked.

The exact source passes 131 std / 128 no_std library tests, four doctests per feature, full
ASAN, both Clippy configurations, MSRV 1.91 checks, docs, workspace and formatting. The
direct-three-symbol and new predicate oracles each actually pass native instrumented-std MSAN
with/without std. A full MSAN-suite pass is not claimed because of the independently reproduced
LLVM AVX-512 u32-DP scatter shadow issue. The first predicate-depth snapshot needed Rustdoc
backticks; the first final snapshot needed two test-helper semicolons. Immutable corrected
labels preserve the original logs and source identities.

Reproduction drivers: `target/x86-prs/drivers-compact-spine/manifest.json`. Retained raw
results, all-PR comparisons, source/binary identities, counters, flamegraphs, assembly and audit
are `target/x86-prs/compact-spine-*`. The shallow-mode experiments and verified Git import are
separate under `pr111-shallow-modes*` and `incoming-prs/`. The retained source remains ordinary
release, without a format change or allocator tuning.

The default `scripts/summarize-x86-prs.py` comparison reads `compact-spine-all-prs.jsonl`:
52,416 unchanged raw lines from 26 version labels. The merged provenance records each original
source without rescaling. Its retained and refreshed-PR samples use the fresh refresh cohort;
the phase old/new comparisons remain separate.

## Bounded u128 slot arithmetic and merge instruction trials (2026-12-07)

The retained source is `candidate-u128-slot-bounded`, normalized library SHA-256
`215f29e0a7c6b8758e5d75a3d44dfd6603c20b6d00a3bdce55d93fee87630bef` (48 Rust files).
It inherits the compact runtime tree and predicate workspace. The only new production change
is a scoped `DpWeight::slot_add`: the default uses the previous addition, while u128 uses
ordinary addition in the two scalar slot-DP update loops. Other DP additions remain saturating.

The slot solver has at most 256 leaves, depth at most 11, and u64 input weights. Accumulated
savings plus the reachable-state marker are bounded by `256 * 11 * u64::MAX + 1 < 2^76`.
Unreachable slot states are zero, with no infinity sentinel. Thus the u128 candidate addition
cannot overflow. The strict comparison and earlier-choice tie behavior are unchanged. No
unsafe code or assembly is added to the retained source in this round. There is no format,
encoded-size, tree-policy or allocator-policy change. All 600 public-constructor serialized
trees match; capped, whole-file and minimum-v4 old/new encoded bytes match.

### Retained paired results

Each ordinary byte suite uses the original API, three alternating 20-ms samples per case,
CPU 4 and a fixed argv0. V3 disables AVX-512 in runtime dispatch and libc. Native v4 may use
optional host extensions; minimum-v4 separately caps dispatch to that architecture. Builds
retain 16 codegen units, debug information and frame pointers, without PGO or LTO. Actual
linked fingerprints establish the library's `default` feature and `num-traits` with no features
in all four ordinary candidate/predecessor binaries. C-linked callers keep their separately
recorded dependency configuration.

| Paired suite vs compact predecessor | v3 | Native v4 |
|---|---:|---:|
| 512-KiB encode | 0.9995x | 1.0001x |
| 512-KiB decode | 1.0002x | 1.0005x |
| Whole-file encode | 0.9999x | 0.9996x |
| Whole-file decode | 0.9995x | 0.9999x |
| Queries | 0.9989x | 0.9975x |
| Integer operations | 1.0013x | 1.0036x |
| Odd queries | 0.9989x | 1.0008x |
| Public constructors | 1.0077x | 1.0070x |

Minimum-v4 whole-file encode/decode are 0.9991x / 1.0001x.
The ordinary encode/decode paths are essentially unchanged. The constructor gain is scoped
to the wider cost path; it is not presented as a broad byte-codec gain.

The prior v3 224-symbol/width-2/depth-8 public constructor loss was reproduced. Normalized
slot-DP assembly and the main OP builder were identical between the earlier three-symbol and
compact candidates, while the compact caller changed return copies. A controlled caller
reversed the public caller's result (about 1.100x vs 0.918x), so it did not resolve that loss.
Public branch-miss profiles placed 92.19% of the compact candidate's misses in slot DP versus
47.51% for its predecessor. Relocation normalization does not prove relocated data identical.
These observations motivated reducing arithmetic work instead of selecting binary padding.

With the retained bounded addition, the same v3 case improves as follows relative to the
compact predecessor. Elapsed and counters are old/new ratios; public measurements include the
whole process, while controlled measurements bracket only the initialized ROI.

| Caller | Elapsed | User cycles | Instructions | Branch misses |
|---|---:|---:|---:|---:|
| public | 1.1531x | 1.1543x | 1.0526x | 3.2186x |
| controlled | 1.0815x | 1.0808x | 1.0530x | 1.1149x |

Twenty counter records and four cycle/branch-miss flamegraphs retain the caller distinction.
Every final-source short >5% loss was rerun with nine alternating >=100-ms samples and five
fixed-work >=250-ms whole-process counter pairs. All three are within 5% in longer timings;
the original rows remain in place.

| Rechecked final-source case | Longer elapsed | Counter elapsed | User cycles |
|---|---:|---:|---:|
| v3 / constructor 8, width 1, depth 6 | 0.9936x | 1.0074x | 1.0084x |
| v3 / constructor 128, width 2, depth 7 | 0.9966x | 0.9887x | 0.9889x |
| v4 / constructor 96, width 0, depth 7 | 1.0028x | 1.0006x | 1.0014x |

### Rejected alternatives and machine instructions

Seven private measured variants and the retained source are each compared with all 21 pinned
open PRs. Each experimental cohort contains a fresh compact-predecessor control. Cached PR
results are never timing-rescaled. Test/lint-only intermediate labels are not additional
performance variants.

| Variant | V3 encode | V3 decode | Native v4 encode | Native v4 decode |
|---|---:|---:|---:|---:|
| `probe-u128-slot-mask-v2` | 1.0004x | 0.9996x | 0.9990x | 1.0000x |
| `probe-u128-slot-bounded-add-v2` | 0.9974x | 1.0000x | 0.9988x | 0.9999x |
| `probe-u128-slot-mask-bounded-v2` | 0.9994x | 0.9997x | 0.9992x | 0.9997x |
| `probe-slot-u128-bounded` | 1.0007x | 1.0004x | 0.9984x | 1.0000x |
| `probe-native-merge-masked` | 1.0013x | 0.9989x | 0.9988x | 1.0035x |
| `probe-native-merge-masked-d8` | 1.0011x | 0.9997x | 0.9986x | 1.0031x |
| `probe-native-merge-masked-four` | 1.0000x | 1.0003x | 1.0001x | 0.9956x |
| `candidate-u128-slot-bounded` | 0.9995x | 1.0002x | 1.0001x | 1.0005x |

A reference-based update hook tested masked selection, ordinary addition, and both together.
Their public constructor GMs were respectively 0.9555x/0.9568x, 0.9959x/0.9921x and
0.9624x/0.9642x (v3/native v4). It disturbed the default-width path as well as u128. These
variants are rejected. The narrower value-returning addition preserves the loop and the other
cost widths. Its private probe and retained source match in all library Rust files. The first
boolean-mask snapshot passed tests but failed Clippy; its corrected label and original log
remain separate.

Fresh same-process C/Rust decode profiles use verified equal fixtures and the pinned current
C source. Sixty ROI counter records and 16 cycle/instruction flamegraphs show that native
Search/URL/JSON still spend roughly 75–82% of decode in vector and vertical merges. For native
URL, C/Rust elapsed/cycle ratios are 0.9501x/0.9314x. This weak case remains visible. These
profiles pin the compact predecessor; they are not relabeled as the new source's profiles.

The C merge uses two merge-masked `VPEXPANDB` instructions per group and explicit displacement
encoding. Private SIMD assembly probes tested that form with ordinary addressing and forced
`{disp8}`, initializing the destination to zero before the pair. Both retain the checked
512-byte bulk window and exact tail. Disassembly verifies 12 expand instructions with only one
zeroing expand in the tail, versus six zeroing expands in the baseline. The helper grows from
984 to 1,010 bytes. Full native decode GMs of 1.0035x/1.0031x do not justify retaining the
assembly. A four-group version gives 0.9956x native decode and is also rejected. All three
assembly probes pass std tests, Clippy and full std ASAN, but none is imported into Root.

These trials are separate from earlier rejected four-chunk intrinsic merges, PDEP binary
fusion, rANS gather batching, and Huffman-LUT alternatives. Repeating those forms is not an
unexplored optimization.

### C, branch inventory and verification

C remains tracked-clean at `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, GCC 14.2.1, Release/O3,
profiling off. The paired caller alternates the first side, reuses output and checks round trips
for four shared Huffman modes; there is no C OP equivalent. Three 25-ms target samples cover
112 cases per tier. Native C uses SPR/GNR kernels; v3/minimum-v4 use AVX2.

| C comparison | Encode | Decode |
|---|---:|---:|
| 512-KiB cap / v3 | 2.3197x | 1.7545x |
| 512-KiB cap / v4 | 1.9126x | 1.6278x |
| Whole files / v3 | 2.2497x | 1.7107x |
| Whole files / v4 | 1.8505x | 1.5938x |
| Whole files / minimum-v4 | 2.6592x | 1.7965x |

Whole-file size GM is 0.929190x C, maximum growth 1.641148%, with 37/112 cases equal or smaller.
This preserves the predecessor's exact bytes. Absolute C-ratio drift between jobs is separate
from the paired Rust old/new evidence, which shows unchanged byte-codec speed. It is not
evidence that this constructor change regressed native decoding.

Against individual pinned PRs, v3 encode GMs range 1.8969x–2.5665x; decode ranges 1.3728x–1.6937x.
Against individual pinned PRs, v4 encode GMs range 1.7818x–2.2277x; decode ranges 1.1244x–1.3000x.
These are aggregate comparisons, not per-case guarantees. Against the goal-start version,
v3 encode/decode are 1.9435x / 1.3745x.
v4 encode/decode are 1.8008x / 1.1430x.
The requested broad 4x and C 2x-decode targets remain unmet.

The inventory checked at 2026-12-06 23:50:44 UTC contains 21 open PRs, 104 branch names and
102 distinct heads, unchanged from the previous refresh. PR #110 is pinned at `58bf8fe9` and
#111 at `b0cb477c`. All branch names are inventoried and prior selected-hotpath review is
preserved; not every branch body is claimed to have been fully reviewed or benchmarked.

The exact retained source passes 131 std / 128 no_std library tests, four doctests per feature,
full ASAN with both feature settings, both all-target Clippy settings, MSRV 1.91 checks, docs,
workspace and formatting. Direct-three-symbol, predicate-scratch and slot-DP reference oracles
each actually pass native instrumented-std MSAN both with and without std. The slot oracle
compares cubic/dyadic solutions. A full MSAN-suite pass is not claimed because of the known
independently reproduced LLVM AVX-512 u32-DP scatter shadow issue. The codec's
`#![forbid(unsafe_code)]` remains intact.

Reproduction drivers are archived in `target/x86-prs/drivers-slot-bounded/manifest.json`.
`slot-bounded-*` preserves raw paired rows, all-PR reports, source/binary identity, counters,
flamegraphs and the final audit. `slot-update-*`, `slot-add-*`, `merge-masked-*` and
`compact-current-c-decode-*` preserve the distinct investigation cohorts. The default
`scripts/summarize-x86-prs.py` reads `slot-bounded-all-prs.jsonl`: 52,416 original lines from
26 version labels, with per-source SHA/provenance and no timing rescaling. The latest candidate
and compact control come from the final prefix cohort; the two refreshed PRs use their refresh
cohort; the other 19 PRs and three historical baselines retain their earlier cached samples.

## PR #112 refresh and integer-encode experiments (2026-12-07)

Root remains `candidate-u128-slot-bounded`, normalized Rust source SHA-256
`215f29e0a7c6b8758e5d75a3d44dfd6603c20b6d00a3bdce55d93fee87630bef`. No new production or
format changes from the following experiments have been retained yet.

The 00:12:21 UTC inventory finds 22 open PRs, 105 branch names and 103 distinct heads. The new
PR #112 is pinned at `c4645d92ac9b6d368c2186e510fa06f91dba13d2`. Its eight changed files are
retrieved as Git blobs; SHA-1 verification covers every library Rust file in the reconstructed
snapshot, including unchanged files inherited from #111. The normalized v3 dispatch wrapper
is the only benchmark adaptation to its Rust sources. Its raw snapshot SHA-256 is
`530c96716d78aafd481a388bacb250eeeb5e1bbeddea9ba529cbb1aadd5495ac`.

A fresh original-API byte comparison gives PR #112 0.5277x encode / 0.6228x decode on v3 and
0.5617x / 0.7756x on native v4 relative to the retained implementation. Its added parallel and
cached-tree APIs are not represented by these default single-core numbers. They are separate
APIs, not adopted substitutes for the ordinary benchmark. The new default all-PR report is
`pr112-retained-all-prs.jsonl`: 54,432 original rows from 27 version labels. The retained source
and #112 use their fresh paired cohort, with prior PR samples preserved unscaled. The 21-PR
reports above remain dated historical results.

The new integer-encode harness measures the allocating public encoder itself, checks decoded
values at every valid position and hashes serialized trees, headers, payload and raw words.
Forty-eight cases per tier combine six distributions, three modes, all-valid and offset-3
nullable masks, with additional signed uniform16/uniform31 inputs. Each uses 262,144 values,
three alternating >=20-ms samples, CPU 4 and fixed argv0. This fresh integer-encode comparison
covers the retained source, #112 and isolated imports; it does not claim that all 22 PRs have
been compared through this new integer-encode harness. The established auxiliary suite still
measures integer decoding and predicates.

| Private import vs retained | V3 integer encode | Native v4 integer encode | Identical streams per tier |
|---|---:|---:|---:|
| `probe-pr112-pack-u128` | 1.0089x | 1.0107x | 48/48 |
| `probe-pr112-small4-hist` | 1.0383x | 1.0184x | 48/48 |
| `probe-pr112-pack-hist` | 1.0336x | 1.0212x | 48/48 |

The first import copies the local u128 spare-capacity packing loop and small-quad shortcut,
while preserving the retained nullable writer and Pow2-Bin formula. The second isolates the
small-quad histogram shortcut; the third combines them. The 48-case mean mixes all-valid and
nullable paths. On all-valid inputs alone, the histogram-only import is 1.0770x / 1.0385x;
the combined import is 1.0667x / 1.0465x. The packing import's native skewed mean is only
0.9193x, so these results do not justify retaining that loop unconditionally. Whole PR #112
integer encode is 0.9201x / 0.9372x relative to the already optimized Root and matches 24/48
streams. Its title's 2.2x result is not a measurement against this Root.

All three measured imports pass std tests and library Clippy. The packing imports add an
independent bit-by-bit raw packing oracle, including existing word prefixes, nonidentity rank
tables, all-small/wide/mixed data and lengths through 8192. They pass 132 tests plus four
doctests; the histogram-only import passes the existing 131 plus four. The fresh byte suite
adds 8064 rows and its query/integer-decode suite adds 528. Their byte encode/decode means are
within about 0.2% of the fresh control, with identical bytes. Each is compared with all 22
pinned PRs in `pr112-models-summary.json`. No Root validation is relabeled as validation of a
new retained candidate.

The leaf-chain plan census separately checks all 168 retained corpus encodings against their
size/hash references. Four-leaf fusion could remove only 716,376 of 198,868,391 symbol writes
(0.3602%); its best case is about 1.87%. Longer chain candidates overlap. These are counts,
not speed predictions, and no new chain fusion is implemented. Earlier constant/flat and
flat/vector fusion rejections remain applicable.

An isolated AVX-512 leading-zero histogram screen tests `VPLZCNTQ` classification followed by
scalar histogram updates or disjoint striped gather/scatter. Its edge oracle covers zero,
u64 maxima, power-of-two boundaries and unaligned slice starts. Normal and ASAN runs pass.
The 180 timing rows per run use lengths 1024/262144, six distributions and five alternating
50-ms repetitions for three models. At 262144 values, scalar histogram updates after SIMD
classification give about 1.24–1.25x on wide-value inputs but only 0.6985x on small5 and
0.6691x on skewed input. Gather/scatter is slower on wide inputs and also loses on small/skewed
input. Neither screen kernel is imported. A hybrid follow-up and additional whole-codec
packing/formula trials remain pending; their results must not be inferred from this screen.

Raw data and exact import provenance are `pr112-*`, `incoming-prs/pr112-*`, `leafchain-*` and
`pow2-count-simd*` under `target/x86-prs`. The active continuation records the actual pending
session and immutable labels. The broad 4x and twice-C targets remain unmet. Most older branch
heads still have selected-source review rather than direct full performance coverage.

## Exact wide-value SIMD histogram (2026-12-07)

Root now retains `candidate-pow2-wide-hist`, normalized library SHA-256
`c1bfbe63ea369ec5c31420140f7def09f562b2e63456d6fe13d55cbdff9993dc` (49 Rust files).
It combines PR #112's unsigned four-small-values histogram shortcut with a new AVX-512 F/CD
classifier. The generic unsigned all-valid path uses SIMD only for at least 1024 values when
its first eight converted values are at least 32. Runtime baseline detection, OS register-state
support and an explicit cached CPUID CD check guard the call. Signed/nullable inputs and
unavailable SIMD retain scalar counting. The v3 benchmark's existing dispatch cap disables this
new native path.

SIMD classifies eight u64 lanes with `VPLZCNTQ`, variable shifts and integer arithmetic, then
updates four disjoint scalar u32 histograms. A mixed/small group uses the exact four-value
scalar recurrence. Every value is counted; the first-eight test selects execution only and is
not a frequency sample. Segments contain at most 2^28 values, so even the conservative bound
of 2^28 increments in one u32 counter cannot overflow. The folded u64 counts, null fill policy,
tree weights and raw-bit packing are unchanged.

The native lane predicate guarantees values at least 32. Thus `e = 62 - leading_zeros(value)`
lies in 4..=62, the shifted high bits are 2 or 3, and the derived symbol lies in 32..=149. This
bounds the unchecked histogram update. All vector loads read a fully initialized eight-lane
array derived from complete input chunks. Short tails retain scalar reads. Unsafe code stays
in the integer SIMD module; the shared codec's `#![forbid(unsafe_code)]` remains intact.

The 1024-value adaptive-density alternative is rejected. It gives 1.0482x native integer-encode
GM but regresses all-valid small5 PH/PHA/OP-PHA to 0.8511x/0.8646x/0.8586x. First-eight selection
keeps the faster scalar implementation for this input. The first native screen's scalar
updates after SIMD classification beat striped gather/scatter; neither unconditional version
was retained. The final hybrid screen passes the independent edge oracle and ASAN, with 240
rows per run. Its wide-value histogram gains are about 1.31–1.33x at 262144 values and
1.55–1.56x at 1024; these are isolated histogram measurements.

| Private full integer-encode model vs preceding Root | V3 | Native v4 |
|---|---:|---:|
| Scalar four-small histogram | 1.0363x | 1.0188x |
| First-eight SIMD policy | 1.0360x | 1.0667x |
| 1024-value adaptive policy | 1.0375x | 1.0482x |

Each covers 48 cases per tier with three alternating >=20-ms samples on CPU 4. Every stream
matches the predecessor. The first-eight policy's all-valid means are 1.0735x / 1.1328x. It has
no original short >5% regression in this integer suite. These are prototype measurements;
final-source paired runs remain separate and are in progress. V3's gain comes from the scalar
shortcut, not executing AVX-512.

All three models have 8064 fresh byte rows and 528 auxiliary rows with an unchanged control,
and comparisons against all 22 pinned open PRs in `pow2-vector-vs-all-prs.json`. There are
1152 integer-encode rows. Historical PR medians remain unscaled; this is not a new integer
encoder comparison of all 22 PRs. The preceding seven imports plus PR #112 are summarized
separately in `pr112-all-research-summary.json`. The refreshed inventory at 00:29:14 UTC still
contains 22 PRs, 105 branch names and 103 distinct heads.

Eighty controlled ROI records and sixteen cycle/branch-miss flamegraphs support the winning
prototype. Native uniform16/wide64 PHA encode improves 1.2799x/1.2980x in user cycles and
1.2776x/1.2265x in instructions. V3 skewed PHA improves 1.3211x in cycles while executing about
7% more instructions. Native skewed improves 1.0671x in cycles while executing about 6.6% more
instructions. Nullable skewed controls retain essentially identical instruction counts and
about 1% slower elapsed/cycles. Counter ratios include the complete public encode call, with
perf disabled during fixture setup and teardown. Exact-source counter runs are reported below;
the prototype counters remain separate.

The Root production code matches the winning frozen probe. Only an appended cfg-test oracle
adds u8/u16/u32/u64 conversions, source offsets, changing distributions and nonzero initial
histogram counts. The exact final snapshot is
`e8ace452aea090735d121e4c7214e0f2f50fa8a564207ca437d4d31d8c71e00c` including the v3 wrapper.
It passes 133 std / 130 no_std tests, four doctests per feature, full ASAN with both feature
settings, both all-target Clippy settings, MSRV 1.91 checks, docs, workspace and formatting.
Five targeted native instrumented-std MSAN tests actually execute per feature: the two
histogram oracles, integer wire golden, direct-three-symbol and predicate-scratch tests.
A full MSAN-suite pass is still not claimed because of the independently reproduced LLVM
AVX-512 u32-DP scatter shadow limitation in the older DP path.

The first prepared vector sources were unbuilt; a corrected source then exposed CPUID's
Rust-1.91/1.100 unsafe-signature difference. The compatibility attribute is scoped to that
single call with the same reason as the existing detector. Another immutable adaptive-policy
snapshot failed a redundant `&& true` Clippy check and was corrected before measurement.
Original failure logs and source identities remain separate. A later support-driver label
substitution rejected an unknown predecessor before any final timing; it is corrected, with
the failure log and state entry preserved. There was no Rust edit after the validated freeze.

The final prefix, whole-file, minimum-v4, integer, query, constructor and C comparisons completed
sequentially under `pow2-hist-*`; their results and guards are below. The retained target remains
ordinary release with 16 codegen units, without PGO/LTO. No stream fields, markers, padding, tree policy or
encoded-size changes are introduced. Reproduction drivers and current continuation are
`drivers-pow2-hist/manifest.json` and `pow2-hist-continuation.json` under `target/x86-prs`.
The broad 4x and twice-C targets remain unmet; other branch heads still have selected-source
review rather than a claimed full performance sweep.

### Final retained measurements and guards

The complete retained-source run confirms the integer improvement. These numbers replace no
prototype rows; all original cohorts remain available with their own fresh controls.

| Final paired suite vs u128-slot predecessor | V3 | Native v4 |
|---|---:|---:|
| Capped byte encode | 1.0002x | 0.9966x |
| Whole byte encode | 1.0001x | 0.9982x |
| Capped byte decode | 0.9997x | 1.0006x |
| Whole byte decode | 0.9995x | 0.9999x |
| Query suite | 1.0007x | 0.9934x |
| Integer decode suite | 1.0033x | 1.0142x |
| Odd queries | 1.0022x | 1.0039x |
| Public constructors | 0.9999x | 0.9947x |
| Integer encode (48 cases) | 1.0400x | 1.0684x |
| Integer encode all-valid | 1.0804x | 1.1367x |

Minimum-v4 byte encode/decode are 1.0007x / 1.0002x.
Its integer-encode GM is 1.0669x, with 1.1312x on all-valid cases.
The minimum-v4 caller disables optional VBMI/VBMI2/GFNI/BITALG/VPOPCNT dispatch and libc
AVX-512, while the histogram's baseline F/CD path remains available. All 48 streams per tier,
all capped/whole/minimum-v4 byte streams and all 600 public-constructor trees match exactly.

The final source has 80 controlled ROI counter records and sixteen cycle/branch-miss
flamegraphs. These pin its own source/binary identity, rather than relabeling prototype traces.

| PHA integer encode case | Tier | Elapsed | User cycles | Instructions |
|---|---|---:|---:|---:|
| uniform16-all | v3 | 1.0574x | 1.0620x | 0.9691x |
| wide64-all | v3 | 1.0745x | 1.0749x | 0.9739x |
| skewed-all | v3 | 1.3090x | 1.3115x | 0.9350x |
| skewed-mask3 | v3 | 0.9910x | 0.9917x | 1.0000x |
| uniform16-all | v4 | 1.2420x | 1.2728x | 1.2776x |
| wide64-all | v4 | 1.2975x | 1.3019x | 1.2265x |
| skewed-all | v4 | 1.0618x | 1.0609x | 0.9384x |
| skewed-mask3 | v4 | 1.0031x | 1.0030x | 0.9981x |

Ratios are old/new; instruction and cycle ratios are not percentages of work removed. The
native wide cases remove instructions, while v3's scalar shortcut gains cycles despite more
instructions. Nullable controls remain separate from all-valid improvements.

Disassembly verifies `VPLZCNTQ` in native and minimum-v4 histogram dispatchers. Selected v3
public integer encoder bodies contain no ZMM, opmask-register or VPLZCNTQ instructions. Static
instruction listings are separate from dynamic counts; the assertion does not cover every
unrelated function in each binary. Linked fingerprint and actual example-binary checks verify
own/default and featureless num-traits in all twelve ordinary/minimum-v4 byte/integer examples.
The C caller retains its separately recorded dependency configuration.

Every final-source short >5% regression, including minimum-v4 integer encoding, is rechecked
with nine alternating >=100-ms timings and five fixed-work >=250-ms whole-process counter
pairs. Original short rows remain unchanged.

| Original short outlier | Longer elapsed | Counter elapsed | User cycles |
|---|---:|---:|---:|
| v4 / byte / hits.URL op-pha decode | 0.9453x | 0.9625x | 0.9613x |
| v4 / byte / ref.chinese_text.txt pha-auto encode | 0.9997x | 0.9958x | 0.9945x |
| v4 / byte / ref.cat-image.jpg ph encode | 0.9895x | 0.9888x | 0.9880x |
| v4 / byte / ref.cat-wiki.html op-pha decode | 0.9535x | 0.9490x | 0.9475x |
| v3 / constructor / 16 / width 1 / depth 10 | 1.0018x | 1.0028x | 1.0033x |
| v4 / constructor / 3 / width 2 / depth 2 | 0.9597x | 0.9804x | 0.9816x |
| v4 / constructor / 8 / width 1 / depth 5 | 0.9557x | 0.9513x | 0.9519x |
| v4 / constructor / 16 / width 2 / depth 5 | 0.9600x | 0.9620x | 0.9608x |
| v4 / constructor / 128 / width 0 / depth 9 | 0.9479x | 0.9490x | 0.9514x |
| v4 / constructor / 129 / width 0 / depth 9 | 0.9600x | 0.9518x | 0.9533x |
| v4 / constructor / 224 / width 0 / depth 10 | 0.9557x | 0.9665x | 0.9657x |

The native URL OP-PHA decoder and 128-symbol/width-0/depth-9 constructor remain about 5.8%
and 5.5% slower in longer elapsed measurements. Their instruction and branch counts are
essentially unchanged, with more branch misses; the cause is not established. Wiki OP-PHA
decode is within 5% in longer elapsed measurements but uses about 5.5% more user cycles.
These individual tradeoffs remain visible alongside the aggregate integer gain.

| Final C comparison | Encode | Decode |
|---|---:|---:|
| 512-KiB cap / v3 | 2.3246x | 1.7532x |
| 512-KiB cap / v4 | 1.9142x | 1.6142x |
| Whole files / v3 | 2.2476x | 1.7108x |
| Whole files / v4 | 1.8468x | 1.6130x |
| Whole files / minimum-v4 | 2.6575x | 1.7897x |

C stays tracked-clean at `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, GCC 14.2.1 Release/O3,
profiling off, with three alternating 25-ms target samples and reused output. The 112 shared
cases cover four Huffman modes; C has no OP mode. Whole-file size GM remains 0.929190x C,
maximum growth 1.641148%, with 37/112 equal or smaller. This phase changes none of those bytes.
These are byte-container comparisons, distinct from the new typed integer-encode suite.

Against the 22 pinned PRs, v3 encode GMs range 1.8946x–2.5660x; decode ranges 1.3724x–1.6933x.
Against the 22 pinned PRs, v4 encode GMs range 1.7767x–2.2240x; decode ranges 1.1249x–1.3006x.
The final 00:54:30 UTC inventory has 22 PRs, 105 branch names and 103 distinct heads, unchanged
from the pre-promotion inventory. Selected-source branch coverage remains distinct from a
full benchmark/review of every branch body. The broad 4x and twice-C targets remain unmet.

The default all-PR report now reads `pow2-hist-all-prs.jsonl`: 56,448 original rows from 28 version
labels. Final retained and predecessor rows come from the fresh prefix pair; all 22 cached PRs,
three historical goal baselines and the compact-spine baseline remain unscaled. Earlier merged
files and complete per-source provenance remain intact. Default selectors name the new retained
candidate. Final audit, assembly, fingerprints, all-PR/phase comparisons, raw rows, guard
rechecks and exact-source profiles are under `pow2-hist-*`; drivers are archived in
`drivers-pow2-hist/manifest.json`.

### Follow-up: public regression profiles and exact one-pass integer encoding

The three retained native regressions were reproduced with the original public callers,
five alternating fixed-work runs of at least 500 ms, CPU 4 and fixed argv[0]. These are fresh
measurements, not corrections to the earlier rows. Ratios remain predecessor/current.

| Public case | Elapsed | User cycles | Instructions | Branch misses |
|---|---:|---:|---:|---:|
| URL / OP-PHA decode / 512-KiB cap | 0.9518x | 0.9512x | 1.0000x | 0.5151x |
| Wiki / OP-PHA decode / whole file | 0.9475x | 0.9473x | 1.0000x | 0.7381x |
| Constructor / 128 symbols / width 0 / depth 9 | 0.9476x | 0.9466x | 1.0000x | 0.4617x |

All wire hashes match. Branch counts also match, and L1 load misses are essentially unchanged.
The 30 counter records and twelve cycle/branch-miss flamegraphs are `pow2-regression-*`.
In URL branch-miss samples, the two fused three-leaf specializations together rise from
23.65% to 47.20%; in the constructor, `slot_depths_u32` rises from 71.56% to 86.39%.
Eleven inspected hot functions have identical normalized instructions and sizes, including
the two byte merges, raw-tree compilers and scalar/SIMD slot solvers. Byte functions move by
80 bytes and constructor functions by 96 bytes. Normalization removes relocated addresses,
not registers, immediates or local branch offsets; this does not prove relocated data equal.
Code layout/predictor interactions are a plausible explanation, not an established cause.
No address-padding or linker-order workaround is retained.

Two private one-pass integer encoder prototypes cache exact Pow2 symbols and block-aligned
raw words while building the histogram, then map symbols to final tree ranks with the existing
bounded SIMD LUT. Signed, nullable and small-prefix inputs keep the existing path. The native
variant additionally uses AVX-512F/CD `VPLZCNTQ` classification; its scalar stores and bit packing
outweigh that classification saving. Both pass 134 std tests plus four doctests and library
Clippy, including an independent bit-by-bit raw-word oracle. No sanitizer or no-std result is
claimed for these private prototypes at this stage.

| Initial one-pass prototype vs retained histogram | V3 integer encode | Native v4 integer encode |
|---|---:|---:|
| Scalar / all 48 cases | 1.0730x | 1.0653x |
| Scalar / all-valid cases | 1.1255x | 1.1246x |
| Native classification / all 48 cases | 1.0670x | 0.9728x |
| Native classification / all-valid cases | 1.1182x | 0.9327x |

All 48 streams per tier are identical for both prototypes. The scalar version's unsigned
uniform16 cases improve about 1.50–1.58x, but unchanged v3 skewed fallbacks lose 8–10%; it is
not promoted. The native variant is rejected. Both reserve a maximum raw-word capacity before
the histogram is known, potentially wasting memory on a wide prefix followed by small values.
Follow-up probes separate staged encoding into its own function and compare a growing raw
buffer. The retained library remains `candidate-pow2-wide-hist`.

`prebin-models.jsonl` has 6,048 original byte rows, `prebin-extra.jsonl` has 396 query/integer
decode rows, and `prebin-int-encode-models.jsonl` has 864 typed integer encoder rows. Byte GMs
stay within 0.2% of the paired control. `prebin-summary.json` also compares both prototypes
with all 22 pinned PRs using their original API byte rows and unscaled medians; typed integer
encode is a separate three-label comparison, not a claim about all PR integer APIs. Neither
prototype changes the format. No new prototype has been promoted by this subsection.

Separating staged encoding into a non-inlined helper removes the extra staged-path branch
from the existing block loop. Two further immutable probes compare maximum raw reservation
with an initial one-block reservation and geometric growth. They each pass 134 std tests,
four doctests and library Clippy, and match all 48 typed integer streams per tier.

| Separate staged helper | V3 / 48 cases | Native v4 / 48 cases | V3 / all-valid | Native v4 / all-valid |
|---|---:|---:|---:|---:|
| Maximum raw reservation | 1.0710x | 1.0558x | 1.1414x | 1.1157x |
| One-block raw reservation | 1.0484x | 1.0388x | 1.0933x | 1.0790x |

Fallback code layout still matters: signed uniform16 v3 cases lose about 6–7%, and native
skewed all-valid fallbacks lose about 5–8%. Byte encode/decode GMs remain within 0.21% of the
fresh control. `prebin-split-summary.json` includes both probes against all 22 PR byte callers,
with 6,048 byte, 396 auxiliary and 864 integer-encode raw rows in its separate cohorts.

A counting allocator measures requested live/peak bytes during one public encode, after
fixture allocation. This is allocator-requested memory, not RSS. It counts every successful
allocation/reallocation and checks serialized hashes across four primitive widths, four
distributions and four lengths: 256 observations in `prebin-alloc-records.json`.

| u64 fixture / 1,048,576 values | Retained histogram peak / returned bytes | Maximum-reservation peak / returned bytes | One-block-reservation peak / returned bytes |
|---|---:|---:|---:|
| uniform16 | 2,523,500 / 2,510,316 | 10,259,044 / 9,195,228 | 3,965,540 / 2,901,724 |
| wide64 | 8,811,892 / 8,798,708 | 10,255,996 / 9,192,180 | 10,253,948 / 9,190,132 |
| Eight wide values, then zero | 152,522 / 139,338 | 9,591,698 / 8,527,882 | 1,233,810 / 169,994 |

These observations rule out retaining maximum reservation as-is. The large raw capacity
survives in the returned vector even when almost no raw bits are needed. Follow-up quarter
reservation and exceptional-only trimming probes address this; shrinking every raw buffer
loses heavily on wide data and is rejected. The new public-buffer oracle compares all
serialized components to the existing all-one-validity fallback, across u8/u16/u32/u64,
all four block sizes, flat on/off, three modes, empty/tail cases and a wide prefix followed
by small values. Both initial quarter-reservation probes pass 135 std tests plus four
doctests and library Clippy; performance/memory selection remains experimental here.

The two separate decoder probes bound a run by remaining physical child-bit capacity, using
the fact that the child cursor advances at most one bit per output. A 64-byte inner loop or
a two-group 128-byte inner loop then amortizes the nine-byte child-load bounds check. Original
guarded loops and clamped tails handle short/truncated inputs. This differs from earlier
paired-three-leaf probes: the physical-capacity window is the new work reduction.

| Decoder window vs retained histogram | V3 capped decode | Native capped decode | V3 whole decode | Native whole decode |
|---|---:|---:|---:|---:|
| 64-byte loop | 1.0000x | 1.0030x | 1.0008x | 1.0013x |
| 128-byte loop | 1.0000x | 1.0017x | 1.0005x | 1.0002x |

Both probes pass 133 std tests, four doctests and library Clippy, plus three focused ASAN
oracles each, including the independent short/truncated/misaligned child-bitmap and output
canary oracle. Capped and whole cohorts each contain 6,048 byte rows, with all bytes identical;
the 396-row auxiliary cohort is also recorded. Both capped candidates are compared against
all 22 pinned PR original byte APIs in `threeleaf-bitwindow-summary.json`.

Forty longer public counter observations (five alternating >=500-ms runs for four versions
on two cases) and eight cycle/branch-miss flamegraphs confirm the targeted effect. Against
the retained histogram, the simpler loop gives URL 1.0428x elapsed / 1.0467x cycles /
1.8672x branch-miss ratio, and whole Wiki 1.0238x / 1.0245x / 1.1439x. Against the older
u128-slot predecessor, elapsed is 0.9953x URL and 0.9716x Wiki: the prior URL regression is
nearly recovered, while part of the Wiki regression remains. Ratios are old/new; 1.8672x
does not mean 86.72% fewer misses. Whole native SearchEngineID OP-PHA encode has a 0.9272x
short outlier with the 64-byte probe, absent in its capped cohort; it requires a longer guard
before retention. No decoder or integer prototype in this follow-up is yet the retained
library. Inventory at 01:23:22 UTC remains 22 PRs, 105 branch names and 103 distinct heads.

The longer SearchEngineID encode guard clears the isolated short loss: nine alternating
>=100-ms elapsed runs give 0.9916x, and five >=500-ms counter pairs give 0.9976x. All hashes
match; its original 0.9272x short row remains unchanged. The 28 observations are
`threeleaf-window-guard-records.json`.

The exceptional-only trim probe starts with `ceil(len/4)` raw words, grows as needed, and
shrinks only when actual word length is less than one eighth of capacity. It preserves all
48 streams per tier and passes 135 std tests, four doctests and library Clippy. Its original
48-case caller gives 1.0446x v3 / 1.0403x native GM, and 1.0914x / 1.0833x all-valid GM.
V3 skewed fallbacks still lose 8–13%, signed uniform16 about 6%, and native skewed about 7%.
These losses are retained in `prebin-trim-summary.json`, together with the separate capped
6,048-row byte and 396-row auxiliary cohorts and comparisons to all 22 PR byte callers.
Byte GMs remain within 0.07% of the fresh control. This is still a private probe.

A separate typed caller explicitly forces the first eight values of wide fixtures to be
at least 32, so every primitive width exercises the staged dispatch. Small5 and skewed
fixtures keep their original values. This is a new synthetic suite, not a rescaling of the
original 48-case caller. It covers four widths, three lengths (1,024 / 8,192 / 262,144), six
distributions and three modes, with three alternating >=20-ms samples per case. All
serialized hashes and valid round-trip values match the retained histogram. The 3,888 raw
rows include the retained control, quarter reservation and exceptional-only trim.

| Exceptional-only trim / unsigned typed caller | V3 / 54 cases per width | Native v4 / 54 cases per width |
|---|---:|---:|
| u8 | 1.1388x | 1.2391x |
| u16 | 1.1194x | 1.1215x |
| u32 | 1.1302x | 1.1442x |
| u64 | 1.1236x | 1.1302x |

All three tested lengths improve on aggregate for every width. Two native u32 skewed cases
lose 5–7%; all other width/tier groups have no >5% short loss. The different caller changes
the observed fallback losses, so it does not erase the original u64 caller regressions.
`prebin-typed-summary.json` keeps all per-case results and the forced-prefix fixture policy.

The trim's separate 192-row allocator cohort preserves the original 256- and later 384-row
cohorts under distinct filenames. For 1,048,576 u64 values, uniform16 peak/returned bytes are
3,965,540 / 2,901,724; wide64 is 10,253,948 / 9,190,132. A wide prefix followed by zero is
3,147,784 / 137,290, compared with untrimmed quarter reservation's 3,298,194 / 2,234,378.
The returned over-allocation is fixed in that case; peak scratch remains substantially above
the old 152,522-byte baseline. This memory cost remains a material part of the selection.
Records are `prebin-trim-alloc-records.json`.

A new, unmeasured combined candidate, `probe-prebin-window-clean`, pairs this scalar stage
with the 64-byte decoder window. It removes the former AVX-512 histogram module: staging
subsumes its unsigned/all-valid/length/first-eight input eligibility and returns before
the histogram call, making that dispatch obsolete. The independent prebin and public
wire oracles remain. This is a fresh immutable source, not a relabeling of prior timings;
its std/no-std tests, full ASAN, counters/flames and performance matrix are pending. The
retained Root library remains the earlier histogram candidate, with no format change.

The combined private source subsequently passes 133 std / 130 no-std tests, four doctests
per feature, both library Clippy configurations, and full native ASAN suites for both
features (including doctests). Its byte and integer release callers build for both tiers.
Its performance/counter matrix is running; these validations do not establish that the
combination should be promoted. `prebin-window-audit.json`, source identities, all original
rows, and `drivers-prebin-window/manifest.json` preserve this phase. The active continuation
is `prebin-window-continuation.json`; broad 4x and twice-C targets remain unmet.

### Direct raw-word writes and the integrated staged encoder

The completed combined probe gives 1.0539x v3 / 1.0350x native integer-encode GM against
the retained histogram, with all-valid 1.1078x / 1.0830x. Its 4,032 byte and 264 auxiliary
rows remain near the control, and all 48 integer streams per tier match. Its own typed
cohort has 2,592 rows, allocation cohort 128 observations, and controlled profiles 80
counter observations plus sixteen flames. Native cycle samples put 82.48% (uniform16)
and 90.61% (wide64) in the containing `encode_prebinned_unsigned` function. That function
also includes inlined setup; these shares do not isolate the raw writer alone.

Three subsequent packers reserve a worst case of one word per block value, borrow the
vector's spare capacity, write initialized words, and set its length once per block.
The bound follows from at most 62 raw bits per value. Classification, exact four-stripe
histograms, symbol cache, block starts and exceptional-only capacity trim are unchanged.
One packer stores the pending low word on every positive-width value and selects its
carry with a mask; another uses a u128 accumulator; the third retains the original
64-bit conditional carry arithmetic and removes the per-word `Vec::push` capacity check.

| Original 48-case integer caller / fresh four-label screen | V3 GM | Native v4 GM | V3 all-valid | Native all-valid |
|---|---:|---:|---:|---:|
| Safe staged writer control | 1.0546x | 1.0355x | 1.1091x | 1.0847x |
| Unconditional-store/carry mask | 1.0198x | 1.0385x | 1.0384x | 1.0845x |
| Conditional u128 spare writer | 1.0317x | 1.0292x | 1.0578x | 1.0640x |

These two general replacements are rejected. The separate 5,184-row typed screen shows
large losses on narrower values despite some native wide-value gains. The 8,064 byte and
528 auxiliary rows, all-PR comparisons and per-case results are `prebin-spare-*`. Both
pass 133 std / 130 no-std tests and four doctests per feature, both library Clippy modes,
full native ASAN for both features, and the independent bit-by-bit packing oracle under
instrumented-std native MSAN for each feature. MSAN is a focused oracle, not a full-suite
claim. The first carry source passed std tests but failed strict `inline_always` Clippy;
fresh v2 labels use ordinary `#[inline]`. The failed source and log are preserved.

Eight selected function listings confirm that the raw helpers inline. The carry loop
uses scalar SHLX/SHRX, a store, shifted carry count and mask selection, without a conditional
word-emission branch. Its source-level branch reduction is therefore present in assembly.
Eighty controlled counter observations and sixteen flames show why this is insufficient:
native uniform16 has a 17.67x old/new branch-miss ratio but only 1.0261x elapsed, while
wide64 has 22.87x and 1.2184x. Relative to the safer staged writer, it adds work on short
fields; fewer branch misses alone do not establish an overall gain. Ratios are old/new,
not percentages of misses removed.

Two separate width screens cover u64 widths 32..64 at lengths 1,024 / 8,192 / 262,144
(1,458 rows), then widths 52/56/60/64 at lengths 32,768 / 65,536 / 131,072 (648 rows).
They reuse exact binaries for the crossover screen and verify all serialized hashes and
round-trip values. Carry masking loses across v3; native gains start on larger wide chunks.
The u128 writer gives modest wide gains but loses below the crossover. These are exploratory
screens, not a selected width-sampling policy or a change to the format.

The third packer is a stronger replacement. In its fresh three-label screen, integer GM
is 1.0885x v3 / 1.0930x native, and all-valid GM 1.1835x / 1.2001x. All 96 tier/case streams
match the control by byte hash and size. V3 PHA wide56/wide64 give 1.498x / 1.557x; native
gives 1.524x / 1.499x. Its standard 48-case caller has no short >5% regression in that
cohort, although the separate 3,888-row typed caller retains v3 u64 and native u16 skewed
fallback losses. Byte/auxiliary rows (6,048 / 396), allocator observations (192), all-PR
comparisons, and every original loss are in `prebin-branch64-*`.

Its own eighty controlled records and sixteen flames corroborate the work reduction:
v3 wide64 is 1.5049x elapsed / 1.5085x cycles / 1.7463x instructions; native is
1.5285x / 1.5291x / 1.5061x. Native uniform16 is 1.2542x / 1.3401x / 1.3858x. Kernel and
allocation overhead are included in elapsed but excluded from user-cycle counts, so the
two ratios need not match. Branch counts and misses remain separately reported.

The caller discrepancy is real code generation variation. Twelve disassemblies compare
the original u64 and four-type callers: selected v3 bodies have identical normalized
instructions and sizes. Native v4 bodies differ, including baseline size 10,966 vs 11,081
bytes, safe staged helper 7,054 vs 5,823, and direct 64-bit helper 6,917 vs 5,554. Register,
stack and control-flow differences remain after relocation normalization. This does not
establish a single cause of the timing variation, and the two caller cohorts stay separate.

Outlining the bin-and-pack kernel from tree/block setup improves both callers. Its fresh
original-API integer GM is 1.0949x v3 / 1.0972x native, with all-valid 1.2029x / 1.2181x.
The original v3 skewed all-valid cases still lose about 10–13%; their rows are not replaced
by the better typed-caller results. Typed width GMs are:

| Outlined direct 64-bit packer / 54 cases per width | V3 | Native v4 |
|---|---:|---:|
| u8 | 1.2372x | 1.3742x |
| u16 | 1.2074x | 1.1821x |
| u32 | 1.2431x | 1.2303x |
| u64 | 1.2664x | 1.2613x |

All three lengths improve on aggregate in each width/tier group. The typed caller has no
v3 >5% short loss, with one native u16 and three native u32 skewed losses. Its 6,048 byte,
396 auxiliary, 864 original-integer, 3,888 typed and 192 allocation observations are separate
from the inlined screen; `prebin-outlined-summary.json` compares both versions to all 22
pinned PR byte APIs using unscaled medians. A fresh 01:54:03 UTC inventory confirms the same
22 PRs, 105 branch names and 103 distinct heads; full branch-body timing is not claimed.

This outlined implementation and the 64-byte decoder window are now applied to Root as
`candidate-prebin-bitwindow-v2`. The obsolete vector histogram module is removed because
staging subsumes its input guard. All 48 normalized library files match the frozen Root
snapshot; production code matches the outlined probe. V1 Root all-target Clippy caught
one ungrouped hexadecimal test seed. V2 changes only its spelling, preserves the value,
keeps strict lints, and retains the failed v1 snapshot/logs.

Root passes 133 std / 130 no-std tests, four doctests per feature, both all-target Clippy
configurations, full ASAN suites for both features, MSRV 1.91 checks, docs, workspace checks
and formatting. Four targeted instrumented-std native MSAN tests pass per feature: the
independent raw-word oracle, direct three-symbol encoder oracle, short/misaligned/truncated
three-leaf decoder oracle, and integer wire golden. No full-suite MSAN claim is made.
There is no format change. Additional symbol/start scratch and returned raw capacity remain
the measured allocation tradeoff; they are not serialized.

These remain prototype performance numbers. Fresh final Root prefix/whole/minimum-v4,
integer/typed/query/constructor, C, counter and regression-guard runs are in progress.
Report defaults still name the prior validated histogram candidate until the final evidence
is complete. The broad 4x and twice-C targets remain unmet.

### Final retained staged-encoder measurements

Fresh `candidate-prebin-bitwindow-v2` measurements now replace no prototype rows. The exact
48-file working source is frozen and all source/binary/feature proofs are recorded separately.

| Paired final suite vs histogram predecessor | V3 | Native v4 |
|---|---:|---:|
| Integer encode / all 48 cases | 1.0908x | 1.0980x |
| Integer encode / all-valid | 1.1959x | 1.2180x |
| Capped byte encode | 0.9995x | 0.9993x |
| Whole byte encode | 0.9994x | 1.0003x |
| Capped byte decode | 1.0011x | 1.0010x |
| Whole byte decode | 0.9997x | 1.0019x |
| Standard queries | 1.0008x | 0.9996x |
| Integer decode | 1.0025x | 1.0117x |
| Odd queries | 0.9999x | 0.9972x |
| Public constructors | 0.9994x | 1.0046x |

Minimum-v4 integer encoding gives 1.0721x GM / 1.1615x all-valid; minimum-v4 byte
encode/decode give 0.9964x / 0.9986x. All capped/whole/minimum-v4 byte streams, all 48 original
integer streams per tier and all 600 public-constructor trees match exactly. The separate
typed caller also matches every stream, with per-width GMs 1.2398x / 1.2087x / 1.2451x /
1.2647x for v3 u8/u16/u32/u64, and 1.3768x / 1.1812x / 1.2279x / 1.2686x for native.
Its first-eight forced-wide fixture policy remains explicit; these results do not replace
the original caller.

The final source has its own eighty controlled integer counter observations and sixteen
flamegraphs. Twelve disassemblies cover the original public encoder plus the new staged
parent and outlined kernel on ordinary v3/native and minimum-v4. The v3 kernel is 2,874 bytes;
native/minimum-v4 are 2,906 bytes. The selected v3 public, parent and kernel bodies have no
ZMM/opmask/VPLZCNTQ forms. The per-value raw helper inlines. These assertions are scoped to
selected bodies, not the entire binaries. Actual linked fingerprints and example inodes
verify own/default and featureless num-traits in all twelve ordinary/minimum-v4 byte/integer
callers. C dependency configuration remains separate.

Thirteen final short losses are rechecked with nine alternating >=100-ms timings and five
fixed-work >=250-ms whole-process counter pairs. Nine longer elapsed losses remain:

| Final retained outlier | Longer elapsed ratio | User-cycle ratio |
|---|---:|---:|
| Minimum-v4 Calgary picture / PH encode | 0.9315x | 0.9291x |
| Native odd gzip / OP-PH `<128` / block 16,383 | 0.9454x | 0.9223x |
| V3 original-u64 skewed / PH encode | 0.8539x | 0.8734x |
| V3 original-u64 skewed / PHA encode | 0.8680x | 0.8644x |
| V3 original-u64 skewed / OP-PHA encode | 0.9019x | 0.9014x |
| Native typed-u32 skewed / 8,192 values / PH | 0.9331x | 0.9302x |
| Native typed-u32 skewed / 8,192 values / PHA | 0.9321x | 0.9382x |
| Native typed-u32 skewed / 262,144 values / PHA | 0.9270x | 0.9197x |
| Native typed-u32 skewed / 262,144 values / OP-PHA | 0.9474x | 0.9590x |

Ratios are predecessor/current. Thus 0.8680x means about 15.2% longer elapsed time, not
an 86.8% speedup. The v3 skewed cases have essentially unchanged instructions and branches;
their cause is not established by these counters. The unrelated byte/query cases have more
branch misses. These individual tradeoffs remain visible beside the aggregate improvement.
A prepared fallback-histogram outlining probe will investigate them without changing the
staged writer or serialized data; it is not part of this retained source.

| Fresh retained comparison with pinned C | Encode | Decode |
|---|---:|---:|
| 512-KiB cap / v3 | 2.3166x | 1.7517x |
| 512-KiB cap / native v4 | 1.9457x | 1.6257x |
| Whole files / v3 | 2.2456x | 1.7098x |
| Whole files / native v4 | 1.8607x | 1.5998x |
| Whole files / minimum-v4 | 2.6607x | 1.7879x |

C remains tracked-clean at `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, GCC 14.2.1 Release/O3,
profiling off, with three alternating 25-ms samples and reused output. The 112 shared cases
cover four Huffman modes; C has no OP mode. Whole-file size GM remains 0.929190x C, maximum
growth 1.641148%, with 37/112 equal or smaller; capped size GM is 0.929079x, with 44/112 equal
or smaller. This execution change alters none of those sizes. These byte-container results
are separate from the improved typed integer encoder.

Against all 22 pinned original PR byte APIs, v3 encode GMs range 1.8934x–2.5644x and decode
1.3721x–1.6930x; native encode ranges 1.7722x–2.2183x and decode 1.1243x–1.2999x. The final
02:55:08 UTC inventory remains 22 PRs, 105 branch names and 103 distinct heads. Selected
branch-source review is not a full timing/review claim for every branch body.

The default all-PR report now reads `prebin-bitwindow-all-prs.jsonl`: 58,464 original rows
from 29 labels, including fresh retained/predecessor rows, all 22 PRs and historical goal
baselines. Every selected raw row remains verbatim and unscaled, with source-file SHA
provenance. Report and C default selectors name the new retained candidate. Source identity,
full validations, final profiles, assembly, features, all-PR comparisons and guard rechecks
are `prebin-bitwindow-*`; reproduction drivers are `drivers-prebin-bitwindow/manifest.json`.
There is no format change. The broad 4x and twice-C goals remain unmet and active.

Further histogram and cyclic-stream experiments (2026-12-07):

`probe-prebin-count-outlined` and `probe-prebin-count-v3-outlined` isolate the unchanged
fallback histogram, either everywhere or only for compilation without AVX-512F. Both
pass the complete std/no_std tests and doctests, strict library Clippy, full ASAN, and
the focused instrumented-std MSAN packing oracle in each feature configuration. Each
has fresh three-label integer, typed-integer, allocation, byte and auxiliary cohorts;
`prebin-count-outline-summary.json` and `prebin-count-v3-outline-summary.json` compare
their original byte APIs locally with all 22 pinned PRs. All serialized bytes match the
retained control. Neither experiment changes Root.

Unconditional outlining repairs the original v3 skewed cases but introduces native-v4
losses. Restricting it to v3 avoids that particular tradeoff, yet moves the v3 regression
to the separate typed-u64 caller. Nine alternating >=100-ms samples and five fixed-work
>=250-ms whole-process counter triples confirm the problem: original-u64 PH/PHA/OP-PHA
ratios recover to 0.9938x/0.9843x/0.9887x against the pre-staging histogram control, while
typed-u64 skewed PH/PHA at 262,144 values falls to 0.8686x/0.8788x, versus retained
1.0009x/1.0086x in that same fresh guard cohort. Instructions and branches remain nearly
equal. These results establish a caller-dependent performance tradeoff, not its cause.
The outlining changes are rejected; `prebin-count-v3-outline-guards.json` preserves all
three versions and both callers rather than choosing the favorable measurements.

The private `cyclic-prefix` decoder uses 32 cyclic canonical-Huffman bitstreams,
persistent per-lane reservoirs, contiguous 32-byte output stores, and AVX-512F/BW/VL.
It compares a full 11-bit gather table with a 6-bit register primary table using
VPERMI2W and masked secondary gathers. An independent trie oracle checks lengths 0..160,
1023/1024/1031/4095/4096/32768, four complete code trees and three input patterns, including
dirty physical guard bytes, misaligned output/canaries and malformed bounds. Release
and ASAN pass. The 432 native decoded-block observations exclude table construction and
encoding; their 48-cell geometric-mean speed ratios are only 0.09063x for the gather
model and 0.07371x for the register-primary model. Even their best cells lose
(0.6019x/0.4386x). This layout is rejected without a whole-codec claim. Its estimated
72-byte block header, three guard bytes per stream and changed payload exist only in
the private example: **no public format change is retained**. Sources, driver, raw
observations and rejection are archived under `drivers-prebin-bitwindow` and
`cyclic-prefix-*`.

Signed staging experiments and fallback regressions (2026-12-07):

`probe-prebin-signed-v1` extends exact staged encoding to signed, nonnegative,
all-valid inputs. Each quad validates the OR of its signed values before binning and
packing; the final tail validates each value. The original signed error messages,
rank mapping, raw-word alignment and every serialized component are preserved.
`probe-prebin-signed-v2` instead keeps the retained unsigned kernel and its original
return type unchanged, with a separate signed kernel returning `Result`. Neither
variant is adopted. The retained library remains `candidate-prebin-bitwindow-v2`,
normalized SHA256 `9c283fecd62bf0751357fe85a4d0e7a9883ba82cbcddeb68e32b40b6385b4217`.

Both prototypes pass 134 std / 131 no_std tests and four doctests per configuration,
strict library Clippy, full ASAN, and the focused native instrumented-std MSAN packing
oracle. V2 additionally passes the signed public-wire/late-negative oracle under MSAN
in both configurations, and strict library/test Clippy with only the appended benchmark
wrapper's artificial `items_after_test_module` lint exempted. No full-MSAN, prototype
minimum-v4 or prototype MSRV result is claimed. The signed wire oracle covers i8/i16/
i32/i64, block boundaries, late negatives and unsigned inputs interpreted as signed.

The final four-label cohort preserves 8,064 byte, 528 auxiliary, 1,152 original integer,
5,184 unsigned typed, 10,368 signed typed observations, and 256 observations in each of
the unsigned/signed allocation cohorts. Original byte APIs are compared locally with
all 22 pinned PRs in `prebin-signed-v2-summary.json`. The refreshed remote inventory is
unchanged at 22 PRs / 105 branch names / 103 distinct heads; selected branch hot-path
review is still not an all-branch timing claim. Comparisons with the retained version
use fresh paired observations rather than ratios assembled across runs. All integer
serialized hashes match. The signed-type suite masks each fixture to its signed MAX
and ORs 32 into the first eight values of wide fixtures; small/skewed prefixes remain
unchanged. This is a separate synthetic caller, not a replacement for the original
u64 or unsigned typed measurements.

| Signed nonnullable type GM against retained / 54 cases each | V1 v3 | V2 v3 | V1 native v4 | V2 native v4 |
|---|---:|---:|---:|---:|
| i8 | 1.2478x | 1.2181x | 1.3468x | 1.3432x |
| i16 | 1.1312x | 1.1183x | 1.1794x | 1.1667x |
| i32 | 1.1513x | 1.1632x | 1.2786x | 1.2748x |
| i64 | 1.3026x | 1.2960x | 1.2503x | 1.2565x |

The original 48-case integer suite improves 1.0436x/1.0551x for V1/V2 on v3 and
1.0498x/1.0468x on native v4 against retained. Its six signed all-valid cells improve
about 1.32x–1.59x. Byte aggregate performance stays near 1x. These favorable aggregates
hide fallback losses, so they do not justify adoption. Ten selected cases were checked
with nine alternating >=100-ms timing triples and five fixed-work >=250-ms whole-process
counter triples; this is not a claim that every short outlier received a long check.

| Long-check retained/prototype speed ratio | V1 | V2 |
|---|---:|---:|
| v3 unsigned u8 skewed, 262,144 values, PHA | 0.8466x | 0.8474x |
| native unsigned u8 skewed, 262,144 values, PHA | 0.8442x | 0.8415x |
| v3 signed i32 skewed, 262,144 values, PHA | 0.7987x | 0.8781x |
| native original u64 skewed, PH | 0.9905x | 0.9038x |

For example, 0.7987x means about 25.2% longer elapsed time. The u8 losses are about
18–19% longer elapsed. Dynamic instructions remain nearly equal on these fallback
cases; the counters do not establish the cause. The stage is ineligible for these
skewed fixtures. Merely preserving the unsigned kernel's source/return type does not
remove the caller-dependent tradeoff. Both variants are rejected as general replacements.

Eighty controlled ROI counter records and sixteen flamegraphs preserve the signed
gains and fallback behavior. Native signed uniform16/uniform31 PHA instruction ratios
are 1.7102x/1.7224x retained/prototype, about 42% fewer instructions in the new path.
Ten selected u64 kernel disassemblies retain the original unsigned sizes (2,874 bytes
v3 / 2,906 native), with signed kernels 3,459 / 3,443 bytes. No raw-word helper calls
remain; the selected v3 kernels have no ZMM/opmask usage. These are selected-symbol
claims. Thirty-two linked example binaries verify the actual default library and
`num_traits` without std, including dependency markers and executable hardlinks.

Staging also has a material scratch cost. At one million signed i64 values, uniform16
peak/returned requested allocation is 3,965,540/2,901,724 bytes versus retained
2,523,500/2,510,316; wide64 masked to i64 MAX is 10,253,198/9,189,382 versus
8,680,302/8,667,118. Eight wide prefix values followed by zero peak at 3,147,784 versus
152,522 bytes, returning 137,290 versus 139,338 after trimming. These counts exclude
fixtures and measure allocator requests, not RSS. Both prototypes have identical
allocation counts for these cases.

The complete source, row-count/hash, linked-feature, assembly, validation, counter and
decision audit is `prebin-signed-v2-phase-audit.json`; direct retained comparisons are
included for every original/unsigned/signed caller. Reproduction drivers are archived
in `drivers-prebin-bitwindow/manifest.json`. No format change is retained, and the
broad 4x / twice-C goals remain unmet. A separate, unmeasured follow-up isolates the
unchanged fallback histogram/tree/block loop from staged dispatch; it must pass the
same caller checks before any promotion.

Full fallback isolation and another native instruction screen (2026-12-07):

`probe-prebin-signed-fallback-outline-v2` moves the existing fallback histogram, tree
construction and block loop into one `inline(never)` helper, leaving signed staging
as in V1. It passes the same 134 std / 131 no_std tests, doctests, library/test Clippy
(only the appended wrapper lint exempted), full ASAN, and both focused native
instrumented-std MSAN oracles per configuration. Its four-label byte/integer/unsigned/
signed/allocation matrices, all-22-PR comparison, 80 ROI counter records, 16 flamegraphs,
32 linked dependency proofs and ten selected long guards are complete. Twelve selected
disassemblies cover ten prebin kernels and the two full fallback functions. Actual
source/row hashes and direct retained comparisons are in
`prebin-signed-fallback-phase-audit.json`.

Against retained, the original 48-case integer GM is 1.0419x v3 / 1.0483x native v4,
and the byte GMs remain near 1x. However, the ten long checks again reject a general
replacement. Native original-u64 skewed PH/PHA/OP-PHA ratios are
0.9185x/0.9240x/0.9263x; native typed-u8 skewed PHA at 262,144 values is 0.8362x.
That last result means about 19.6% longer elapsed time. The v3 typed-u8 and signed-i32
PHA cases improve over the V1 probe to 0.9678x / 0.9660x retained-relative, but unsigned
u16/u32 fall to 0.8801x / 0.8138x. Isolating the fallback's lifetime does not remove
the tradeoff across callers. This variant is not adopted; its bytes match for all
primitive-type fixtures tested. A subsequent independent custom-`AsPrimitive` oracle
verifies a compatibility gap in the unretained signed V1/fallback prototypes: their
signed staging uses the unsigned conversion for packing. Deliberately different cast
implementations produce 993 raw words versus the correct 73 in PH/PHA/OP-PHA. The
retained library and the newer small-quad candidate use the signed conversion and
match every component of the all-one-validity reference. This is a private-prototype
correction, not a retained-library bug; evidence is
`prebin-smallquad-custom-as-oracle.json`.

The standalone `threeleaf-expand-micro` compares the retained instruction idea
(BMI2 PDEP plus two AVX-512 byte blends) with one blend followed by VBMI2 byte expansion.
Both consume the same parent/child bitmaps. Independent per-symbol oracles, misaligned
output/canaries and ASAN pass over lengths 0/64/128/256/1024/32768, six child densities,
both bitmap inversions and two symbol sets. Its 576 pinned native observations produce
96 medians: aggregate alternative/current is 0.99464x. By 64/256/1024/32768 outputs the
ratios are 1.00467x / 0.98875x / 0.98104x / 1.00431x. There is no aggregate gain to pursue.
This is an instruction-sequence screen with a common per-64 bounds check and sixteen
initialized child guard bytes, not a whole-codec comparison or the retained physical-
capacity-window loop. It has no minimum-v4 claim and changes no serialized data or
library dispatch. Source, ASAN log and raw observations are `threeleaf-expand-micro-*`.

The next prepared experiment replaces repeated per-value classification with a direct
four-small-values path in staged encoding, enabling staging for every all-valid input
of at least 1,024 values. Prefix values affect only raw-vector capacity, not counts or
eligibility. Signed conversion consistency gets an additional independent wire oracle.
The candidate passes 135 std / 132 no_std tests plus doctests, library/test Clippy,
full ASAN and three focused instrumented-std MSAN oracles in each configuration.
The first original integer timings show 1.17x–1.25x gains on unsigned skewed inputs
against retained, but all-small and wide inputs lose substantially: unsigned small5
ratios are about 0.66x v3 / 0.78x native, and wide64 about 0.84x / 0.79x. The full
byte/typed/signed/query comparisons are still running; these are preliminary results,
not grounds for promotion. A prepared selective variant keeps the exact retained
unsigned-wide kernel, a corrected signed-wide kernel, and uses the small-quad path
only for mixed first-eight-value prefixes. All-small prefixes retain the old path;
prefix values only select an algorithm, while every histogram stays exact. That
selective variant has not been built or measured. The retained library, default
reports and C results remain unchanged; no format change is introduced.

The broad small-quad experiment is now complete and rejected as a general replacement.
Its 48-case integer GMs against retained are 0.97069x v3 / 0.98711x native v4. Unsigned
typed GMs across u8/u16/u32/u64 are 0.9046x/0.8587x/0.8714x/0.8800x on v3 and
0.9349x/0.9697x/0.9627x/0.9166x on native v4. The favorable skewed result cannot stand
in for these other inputs. Full four-label byte/integer/typed/signed/query matrices,
the local all-22-PR comparison, 256 unsigned allocation observations, 80 ROI counter
records, sixteen flamegraphs, ten selected kernel disassemblies and 32 linked feature
proofs are bound in `prebin-allvalid-smallquad-phase-audit.json`. No extra long
wide/small guard, signed allocation, minimum-v4 or MSRV result is claimed for this
rejected source. Its unsigned kernel grows from retained 2,874/2,906 bytes to
3,386/3,405 bytes on v3/native; static code size alone does not establish a cause.

The selective `probe-prebin-mixed-prefix-v1` is running under the same validation and
four-label protocol. It has passed 135 std / 132 no_std tests, doctests, library/test
Clippy, full ASAN, three focused native instrumented-std MSAN oracles per configuration,
and the custom conversion example. In the first complete original integer cohort,
retained-relative GMs improve 1.05558x v3 / 1.06773x native with no >5% short loss;
wide unsigned cases remain around 1x and skewed unsigned cases improve about
1.18x / 1.20x–1.24x. The completed unsigned typed cohort shows only two >5% short losses
against retained: native u8/uniform31/PH and u64/uniform16/PHA at 8,192 values. They
need longer checks if this candidate remains promising. These preliminary results
are not a promotion or a fourfold-speed claim.

Additional signed and natural-prefix cohorts are still running. The natural-prefix
caller leaves its first eight values unmodified, uses three random seeds, all eight
integer widths, 8,192/262,144 lengths, PHA and all-valid inputs, and six distributions
including a first-only or last-only wide outlier. It supplements the synthetic suites
that deliberately OR 32 into wide prefixes. All source/fixture hashes and comparisons
will remain separate. The 04:13:53 UTC remote inventory remains 22 open PR heads,
105 branch names and 103 distinct heads; the existing source-review scope still applies.

The first selective routing experiment is now complete and **not adopted**. Its natural-
prefix GMs are positive, but the wider check exposes fallback regressions with a single
wide value at the end of otherwise-zero input. Across all six cohorts, 43 short cases
lose more than 5% against fresh retained controls. Eleven worst cases, grouped by
tier/caller/type/validity, received nine alternating >=100-ms timing pairs and five
fixed-work >=250-ms whole-process counter pairs. All 43 short cases remain recorded;
this is not a claim that all 43 received a long check.

The two unsigned typed short losses clear in the longer checks (1.0041x and 0.9787x).
The natural cases do not: v3 u8/u16/u64/i64 trailing-outlier ratios are
0.9351x/0.9030x/0.8936x/0.8979x, native u16 is 0.8558x, and a native i8 skewed case is
0.9078x. For example, 0.8558x means about 16.8% longer elapsed time. Some instruction
counts are nearly equal and others change; these counters do not establish the cause.
The all-small prefix routes these cases to the fallback. Favorable aggregate or
mixed-prefix results cannot substitute for them.

`prebin-mixed-prefix-phase-audit.json` binds all source and raw-row hashes, the local
22-PR comparison, the 5,184-row three-seed natural cohort, all original and typed
cohorts, both 256-observation allocation cohorts, 80 ROI counter records, sixteen
flamegraphs, fourteen selected kernel disassemblies and 38 actual linked feature
proofs. Long encoder observations also retain identical serialized sizes and hashes.
The unsigned-wide kernel remains exactly the retained source and size (2,874 bytes
v3 / 2,906 native), but that alone does not ensure every caller keeps its performance.
Memory remains a tradeoff: at one million u8 values, a wide eight-value prefix followed
by zero requests 1,201,051 peak / 137,235 returned bytes versus retained
152,467 / 139,283. Natural u8 uniform16/wide64 peaks at 2,974,406 and returns 1,910,590
versus retained 1,499,942 / 1,486,758. These are allocator requests excluding fixtures,
not RSS. No format change is involved.

The new private `probe-prebin-mixed-legacy-abi-v1` keeps the original retained encoder
body and argument shape in a separate function and places routing outside it. Unlike
the earlier fallback-outline probe, it keeps the original empty/staged-dispatch code
and does not add a `block_shift` argument to the legacy function. Source text equality
was checked apart from its name, visibility and `inline(never)` attribute. This is a
test of source isolation, not a confirmed explanation for the regressions. It passes
the full 135 std / 132 no_std tests, doctests, library/test Clippy, full ASAN, three
focused MSAN oracles per configuration, and the conversion example. Its first original
integer cohort gains 1.05866x v3 / 1.06299x native against retained with no >5% short loss;
the natural-prefix test that motivated it is still pending. All comparisons retain
the previous selective variant as a fresh control. Root, C defaults and format remain
unchanged, and the full fourfold / twice-C objective remains unachieved.

## Provisional integration of the best aggregate integer path (2026-12-07)

Root now provisionally matches `candidate-mixed-prefix-v1`, normalized 48-file SHA256
`3376f28581b5562a2e46f5256e21a99f6bbcc21d1450abb7236cbcbfd8248de8`. The immutable
snapshot has raw SHA256 `09a60812d96353d479b49fdf60f7477be3444b657db9e0a68b7ac195b5c4619e`,
identical to `probe-prebin-mixed-legacy-abi-v1` after the benchmark dispatch wrapper is
accounted for. Only `src/int/encode.rs` changes relative to the preceding retained
library. No format change is introduced; `FORMAT.md` describes the exact execution
selection and unchanged wire contract.

This integration advances the best measured aggregate while retaining its individual
tradeoffs. The complete private comparison gains 1.05866x v3 / 1.06299x native in the
original 48-case integer suite; unsigned typed groups largely hold or improve, signed
and natural-prefix group GMs improve, and streams remain identical. Of sixteen short
losses, six worst groups received long timing/counter pairs. The byte and unsigned
typed suspicions clear; two material residuals remain: v3 signed-i8 skewed PHA at
262,144 values is 0.89176x retained-relative (about 12.1% longer elapsed), and v3 natural
u8 trailing-outlier PHA is 0.93994x (about 6.4% longer). A nullable signed-i8 case is
0.97004x. These losses are carried forward explicitly; there is no zero-regression
claim. The predecessor itself had documented fallback losses, so individual and
aggregate results must be read together. No prototype measurements are relabeled as
integrated-source results.

`prebin-mixed-legacy-phase-audit.json` binds the private four-label original/typed/
signed/byte/query matrices, three-label 5,184-row natural-prefix cohort, both allocation
cohorts, all 22 PR comparisons, 80 ROI records, sixteen flamegraphs, 22 selected
disassemblies and 38 linked feature proofs. Source equality alone did not remove every
loss: the selected original/legacy u64 bodies are 9,345/9,349 bytes on v3 and
10,766/10,795 native, with equal static branch counts. Neither their size nor the
dynamic counters establish a general cause across types and callers.

Actual Root validation passes 135 std / 132 no_std tests, four doctests per feature,
strict all-target Clippy in both configurations, full ASAN in both, six focused native
instrumented-std MSAN tests per feature, Rust 1.91 checks, docs, workspace and formatting.
The focused MSAN checks include independent raw bits, signed/public wire and custom
conversion behavior plus the retained decoder bounds/golden tests. No full-MSAN claim
is made. Evidence is `mixed-prefix-source-identity.json` and
`mixed-prefix-root-validation-audit.json`.

Fresh integrated-source capped/whole byte, minimum-v4 byte/integer, auxiliary,
original/typed/signed/natural integer, allocation and C comparisons are running under
`mixed-prefix-*`. Default report selectors still name the last fully measured
predecessor until this evidence finishes. The earlier twice-C numbers are not claimed
for this integration. The full fourfold and twice-C targets remain unmet and active.

The next prepared work-reduction probe uses the exact complete histogram to select a
legacy rank-population loop for at least 1,024 all-valid values with extra bits and at
least seven eighths below 32. Four small values map directly to ranks without redundant
Pow2-Bin/raw-bit calls. It adds no full symbol cache or unsafe code, and preserves the
old allocation estimate and all other population paths. Its independent rank/word and
public all-one-validity wire oracles are prepared but have not run. It is based on the
predecessor for isolation and must not overwrite this integrated source blindly.

## Integrated mixed-prefix source: completed measurements (2026-12-07)

`candidate-mixed-prefix-v1` is now the default report candidate. The exact Root and
snapshot hashes above remain unchanged. `mixed-prefix-final-audit.json` binds the
fresh raw matrices, 60,480 verbatim byte observations from 30 labels, all 22 pinned
open PR comparisons, validation, 80 ROI counter observations, sixteen flamegraphs,
39 selected u64 disassemblies and 24 actual linked feature proofs. The latter include
ordinary byte/integer/unsigned/signed/natural callers and minimum-v4 byte/integer
callers. V3 ISA assertions apply to the selected symbols, not the whole runtime-gated
binary. Public-constructor and odd-query timings were not rerun this phase; their
implementations are unchanged and predecessor evidence remains separate.

The original 48-case integer encode GM improves 1.05889x v3 / 1.06192x native over
the preceding retained source; all-valid subsets improve 1.11095x / 1.12768x. Strict
minimum-v4 improves 1.04794x overall. All 48 streams per tier are identical. The
capped byte encode/decode ratios are 1.00071x/1.00055x v3 and 1.00042x/1.00027x
native; whole-file ratios are 1.00007x/0.99790x and 1.00075x/1.00035x. Auxiliary
query/integer-decode averages remain within about 0.4%. No byte-speed improvement
is attributed to this integer change.

Against individual open PRs, byte encode/decode GM ranges are 1.89370–2.56478x /
1.37154–1.69223x v3 and 1.77561–2.22261x / 1.12557–1.30136x native. These use
original public APIs and unscaled pinned measurements, including the documented
PR80 duplicate-helper build repair. The remote inventory at 04:13:53 UTC was still
22 PRs, 105 branch names and 103 distinct heads. Branch inventory and selected
source review do not mean every branch body was directly timed.

Fresh whole-file C comparisons use the existing pinned C source, compiler and
alternating protocol:

| Rust execution tier | Encode / C | Decode / C |
| --- | ---: | ---: |
| x86-64-v3 | 2.24785x | 1.71254x |
| x86-64-v4 with host dispatch | 1.80496x | 1.61597x |
| Strict minimum x86-64-v4 | 2.65875x | 1.78479x |

These are geometric means over 112 shared cases. Encoded-size GM is 0.92919 of C,
but only 37/112 cases are equal or smaller and maximum growth is 1.64115%; this is
not a per-case same-compression claim. Both operations reach 2x with equal/smaller
size in 15 v3, 11 native and 15 minimum-v4 cases. The capped C encode/decode ratios
are 2.30854x/1.74315x v3 and 1.90499x/1.62093x native. C exposes a byte API here;
the integer improvements are not substituted for this comparison.

Every one of nineteen fresh short losses over 5% received nine alternating >=100-ms
timing pairs and five fixed-work >=250-ms whole-process counter pairs. Eleven
remain over 5%: six v3 signed-i8 skewed cases across PH/PHA/OP-PHA and lengths
8,192/262,144 have ratios 0.88933–0.90558x; five natural v3 u8 trailing-outlier
cases have 0.93871–0.95005x. These mean roughly 10.4–12.4% and 5.3–6.5% longer
elapsed time. The two byte suspicions clear, and unsigned typed and nullable signed
cases do not retain >5% losses. Counters do not establish a general cause.

The final allocation cohorts contain 128 unsigned, 128 signed and 64 unsigned
first/last-outlier observations, excluding fixtures and measuring allocator requests,
not RSS. At one million u8 uniform16 values, requested peak/returned bytes increase
from 1,499,942/1,486,758 to 2,974,406/1,910,590. A wide first value followed by
zero increases peak from 152,464 to 1,201,048 bytes while returned storage falls
from 139,280 to 137,232. A lone trailing wide value keeps 152,464/139,280. These
memory costs accompany the aggregate gains; no zero-regression claim is made.

All format changes in this phase: **none**. Broad 4x and twice-C decode at matched
compression remain unachieved. The next exact-histogram small-rank population probe
has begun validation on its frozen predecessor base; no result is claimed yet.

## Exact-histogram small-value population screen (2026-12-07)

The standalone screen is complete and not adopted as a whole. It uses the preceding
`candidate-prebin-bitwindow-v2` base, which lacks the current signed/mixed staging.
`probe-small-dominant-populate-v3`, raw SHA256
`7aead3525d879e1224e647afa89b2f4e66ea0e6638432eca9f5a6b165b8129b1`, adds only
the histogram-selected quad population path described above and two independent
rank/raw/public-wire tests. The frozen V2 failed E0689 because a test length was
ambiguous; V3 adds its explicit `usize` type, with identical production code.

Against fresh preceding-source controls, the 48-case encode GM is 1.00643x v3 /
1.00782x native, with no >5% short loss in that original cohort. Unsigned typed GMs
are 0.99596x / 1.00824x overall; v3 u32 has six >5% short losses. Signed typed GMs
including validity cases are 1.00076x / 1.01444x. All-valid signed-i8 is 0.98514x /
1.05677x, and its 262,144-value skewed cases are approximately 0.951–0.976x v3 and
0.947–0.956x native. Three-seed natural-prefix GMs are 1.01981x / 1.02542x overall,
but the native signed-i8 group is 0.94499x. V3 unsigned-u8 trailing-outlier cases
improve about 1–3%. These heterogeneous results support testing focused changes on
the current source, not reverting current signed staging to this older base.

`small-populate-phase-audit.json` binds all source identities, 8,064 byte / 528
auxiliary / 1,152 original encode / 5,184 unsigned typed / 10,368 signed typed raw
observations, and a separate 5,184-row three-label natural cohort. All paired streams
remain identical. Each measured variant is compared locally with all 22 pinned PR
byte APIs; the latest remote refresh at 05:34:38 UTC has unchanged 22 PR heads,
105 branch names and 103 distinct heads. The phase includes 256 unsigned allocator
observations, 80 ROI counter observations, sixteen flamegraphs and 38 actual linked
feature proofs. Validation passes 135 std / 132 no_std tests, four doctests each,
strict library/test Clippy, full ASAN both features and three focused instrumented-std
MSAN oracles per feature. No long-guard, minimum-v4, C or selected-assembly result is
claimed for this unretained screen.

Two current-source probes are now being validated separately: population alone
(`probe-mixed-small-populate-v1`, raw `8c8c9205f6d256ba27738884d6dc3655b0119a6df63ea3d3c72e319355525f6b`)
and population plus signed quad histogram classification
(`probe-mixed-small-count-v1`, raw `6b2f172ba3aa7f880fd3a47116ebe53b15fc4fadf88b202c9d3e3bcd778f892e`).
The latter applies the existing unsigned OR-of-four-small shortcut after the original
signed-negative check, with an independent nullable scalar histogram oracle. The
three-label timing phase will retain current signed/mixed staging in both variants.
Root and format remain unchanged; no performance result is claimed yet.

A separate unbuilt nullable probe, `probe-prebin-masked-v3`, raw
`72ba6293707dddccb3266d0caaa818996e9ca6a9855866b23e263800109620c3`, collects exact
counts, symbols and block-aligned raw words while traversing valid runs once. Internal
sentinel 150 lies outside the 0–149 Pow2-Bin alphabet and maps directly to the chosen
exact fill rank after the complete histogram; it is never serialized. An exact bitmap
range check routes all-null input to the original AllInvalid path without an N-byte
cache. Prepared tests compare original histogram/ranks/raw words and every public
wire component, poison invalid casts, dirty unused boundary bits and late negative
values. V1/V2 are unbuilt preparation parents. This probe adds no unsafe code or
format change, but its correctness, performance and allocation costs are still untested.

The current-source population/count study has completed ordinary tests and Clippy:
population-only is 137 std / 134 no_std, and count-plus-population is 138 / 135,
with four doctests each. A shared sanitizer build directory initially reused the
population-only binary for the count variant (137/134 ASAN tests and zero tests for
the new histogram MSAN filter). Those logs are retained as diagnostics and do not
validate the count source. Isolated per-source output directories now confirm full
count-source ASAN 138/135 and eight actual focused MSAN runs, including the new
histogram oracle; `mixed-small-count-isolated-sanitizer-audit.json` binds compile
paths, test counts, logs and binary hashes. Root's independent ASAN compile paths
and 135/132 counts, and the standalone/population-only source paths and named
oracles, were checked separately. Future probe drivers use per-source sanitizer
directories. No library source changed during this correction.

The first 864 original-integer and 7,776 signed-width observations completed before
an edit to a running shell wrapper interrupted it between stages. Their raw samples
remain intact. A fixed Python stage driver resumes only the remaining cohorts after
the isolated checks; final summaries and longer counter checks remain pending.

An additional prepared SIMD work-reduction probe, `probe-small-byte-lut-v1` (raw
SHA256 `f04db199c96dd3cc3dc9fa3a1e0e0f7d866a2754709ee2bf3c0a1bbc1e5d52f0`),
keeps the original scratch layout and specializes only exact `u8` or validated,
nonnegative signed `i8` primitive types. After the exact histogram selects an
all-valid, >=1,024-value, >=7/8-small input with raw bits, it uses existing SIMD
value-to-rank lookup and packed >=32 predicate kernels, then visits only set bits
to pack raw words. It adds no full-input symbol cache and keeps the original exact
capacity estimates and block alignment. Two localized unsafe operations are guarded
by exact TypeId/validated primitive representation and initialized predicate-output
bytes; custom `AsPrimitive` types and unsigned interpretations of negative `i8`
retain the original path. Prepared wire/raw boundary oracles compare the original
nullable implementation. This source is unbuilt and unmeasured; Root and format
remain unchanged.

## Current-source small-population/count study: completed (2026-12-07)

Neither current-source variant is adopted. The completed original-48 encode GMs
versus current Root are 0.99589x/0.99806x v3/native for population alone and
0.99753x/0.99929x with signed quad counting. Unsigned typed GMs are
1.00107x/0.99976x and 1.00030x/1.00008x; signed typed including validity cases
are 0.99873x/0.99968x and 0.99542x/1.00209x. Natural-prefix GMs improve
1.00466x/1.00664x and 1.00288x/1.00515x. These small, mixed aggregate results do
not establish a broad improvement over the retained source. Byte and auxiliary
averages remain close to 1x, and all observed serialized streams match.

Five alternating fixed-work >=250-ms ROI repetitions per variant/tier/caller
confirm the targeted tradeoff. On v3 signed-i8 skewed PHA at 262,144 values,
population alone gains 1.18033x and count-plus-population gains 1.06910x. The same
native caller is 0.94776x/0.97431x (about 5.5%/2.6% longer elapsed time). V3 u8
trailing-outlier PHA gains 1.09144x/1.08344x; native gains 1.02137x/1.02424x.
The v3 trailing-outlier instruction ratio is 1.16988x and branch ratio 1.83729x
for both variants. These are selected caller measurements, not a long recheck of
every short loss or a general causal explanation.

`mixed-small-populate-phase-audit.json` binds all three frozen sources, 6,048 byte /
396 auxiliary / 864 original encode / 3,888 unsigned typed / 7,776 signed typed /
5,184 natural raw observations, original-API comparisons to all 22 pinned PRs,
60 ROI records, twelve flamegraphs, eighteen selected legacy u64/i8/u8
disassemblies and thirty actual linked feature proofs. Both variants pass full
ASAN, ordinary tests, strict library/test Clippy and focused MSAN in both feature
configurations, with the corrected isolated count-source evidence described above.
V3 ISA assertions cover only the selected symbols. No allocator, minimum-v4, C,
or exhaustive long-guard result is claimed for these unretained sources. Root and
wire format remain unchanged. The separate byte-LUT/predicate probe has begun
validation using per-source sanitizer output directories.

The byte-LUT V1 passes 136 standard tests and four doctests but fails strict
Clippy on its empty-histogram `unwrap` and two constant `chunks_exact` calls.
It is preserved unmodified and has no sanitizer or timing claim. The active V2
uses an explicit internal error for an empty histogram and fixed-size `as_chunks`
arrays, raw SHA256
`a59593998ac4a2152ac7d75fd86fe69715101ac01c1d0f903944353426b1481b`.
Its standard/no_std tests (136/133), four doctests each, library/test Clippy, full
ASAN and three actual focused native instrumented-std MSAN tests per feature all
pass in source-specific sanitizer output directories. Both x86 tier builds are
complete and the performance matrix is running; no V2 performance or Root-integration
claim is made.

Preliminary V2 three-sample timings now show a clear targeted improvement, still
separate from Root: 262,144-value signed-i8 skewed PH/PHA/OP-PHA ratios are
1.44287x/1.42370x/1.38195x v3 and 1.42862x/1.42760x/1.45617x native. All-valid
signed-i8 54-case GMs are 1.03229x/1.04040x. Natural-prefix u8 trailing-outlier
cases improve on both tiers and all three seeds; 262,144-value ratios are
1.31251–1.42322x v3 and 1.41559–1.42417x native. Complete natural u8/i8 group
GMs are 1.03954x/1.05698x v3 and 1.04636x/1.08544x native. These are short
three-alternating-sample measurements; counters, selected assembly, allocator
measurements, residual-case long checks and full phase audit remain pending.

Several other short cases lose more than 5%, including one v3 i64/wide56 PHA
case near 0.774x and natural native i32 trailing-outlier cases near 0.940x.
They remain in the raw rows and require longer checks if this source advances.
No broad 4x, C, minimum-v4 or integrated-source claim follows from the targeted
gains. The 06:16:17 UTC repository refresh remains 22 unchanged PR heads,
105 branch names and 103 distinct heads.

The unbuilt `probe-small-byte-lut-hist-v1`, raw
`e2416626af4487d11822a8199725f9b03a6d0ae7b4b9c099f8ebaabc337d3cfe`, extends V2
with the existing exact byte histogram for >=8,192 all-valid values of exact `u8`
or signed `i8` type. It folds 256 value counts into the unchanged 150 Pow2-Bin
counts and preserves the exact fill-symbol tie rule. Signed-i8 bytes >=128 trigger
the existing negative-value error before encoding. The existing native GFNI/SIMD
or v3 striped/repeated-word histogram supplies the counts; no sampling or full-input
symbol cache is added. A separate nullable scalar-bin/sign oracle is prepared.
This adds a documented, exact-TypeId-checked representation read and changes no
wire field. A fresh three-label Root/V2/histogram comparison is prepared but has
not started. The running V2 shell driver must remain immutable until it exits.

## Byte-LUT/predicate V2 screen: completed (2026-12-07)

`small-byte-lut-phase-audit.json` closes the V2 private screen against current Root:
4,032 byte / 264 auxiliary / 576 original encode / 2,592 unsigned typed / 5,184
signed typed / 3,456 natural observations, all 22 pinned original PR byte APIs,
40 ROI records, eight flamegraphs, fourteen selected legacy/kernel disassemblies,
twenty actual linked feature proofs, 64 allocator observations and longer checks
for all fourteen short losses. The actual source, hashes, linked markers and every
paired serialized stream are checked. Validation is 136 std / 133 no_std plus four
doctests each, strict library/test Clippy, full ASAN both features and six actual
focused instrumented-std MSAN tests in source-specific output directories. No
full-MSAN, C, minimum-v4, MSRV or integrated-source claim is made for this private
source. V3 ISA assertions cover only the selected bodies.

Five alternating fixed-work >=250-ms ROI repetitions confirm signed-i8 skewed PHA
at 262,144 values improves 1.44099x v3 / 1.43407x native; cycles improve
1.44141x/1.43640x, instructions 1.54238x/1.84353x and branches
1.88069x/1.93348x. Natural-u8 trailing-outlier PHA improves 1.31213x/1.41609x;
instructions improve 2.02708x/2.17848x and branches 2.41398x/2.47076x. These
are caller-specific gains from the exact same wire data, not broad codec ratios.

Across all original encode cases, GMs are 0.99962x v3 / 1.00135x native;
unsigned typed 1.00211x/0.99768x, signed typed including validity
1.00122x/1.00591x, and natural-prefix 1.01128x/1.01483x. Combined byte
encode/decode GMs are 0.99886x/0.99834x, and auxiliary query/integer-decode
GMs 0.99664x/0.99670x. Every case remains in its cohort.

All fourteen short >5% losses received nine alternating >=100-ms timing pairs and
five fixed-work >=250-ms whole-process counter pairs. The apparent 0.774x v3 i64
loss clears (0.99119x longer-check ratio). Three elapsed losses remain above 5%:
v3 nullable signed-i8 wide64 PH at 8,192 values is 0.95148x; native natural-i32
trailing-outlier PHA at 262,144 values is 0.94286x/0.94061x for two seeds. The
third seed is 0.95983x by elapsed and 0.94584x under counters. Counters do not
establish a cause; unchanged algorithm intent does not erase these measurements.

All 32 paired allocator cases (u8/i8, four lengths, small5/first-outlier/last-outlier/
skewed) have exactly equal requested peak/returned bytes, allocation/reallocation
counts, total requested bytes, raw length/capacity, tree-payload length and wire hash.
Fixtures are excluded and this is not RSS. The new helper additionally uses a
256-byte rank LUT and 1,024-byte uninitialized mask array on the stack, excluded
from allocator counts. Selected byte-kernel bodies are 7,054 bytes v3 / 9,280 native;
legacy u64 bodies grow four/twenty bytes, which does not establish a timing cause.

V2 remains a promising private candidate while the exact-byte-histogram extension
is checked against fresh Root and V2 controls. The latter has passed its 137 standard
tests, doctests, strict Clippy, full standard-feature ASAN and four focused standard-
feature MSAN tests so far; no_std validation and the three-label performance phase
are running. No Root Rust source has changed from normalized SHA256 `3376f285…`.
All format changes in these screens: **none**. Broad 4x and twice-C goals remain unmet.

## Integrated byte histogram and SIMD rank population (2026-12-07)

Root now matches `candidate-small-byte-hist-v1`, normalized 48-file SHA256
`45d76ae0d1f0422c490b7b393abdc9685c2dd71ed689e91270209c46c21092ef`.
Its frozen snapshot has raw SHA256
`e2416626af4487d11822a8199725f9b03a6d0ae7b4b9c099f8ebaabc337d3cfe`, exactly
the measured `probe-small-byte-lut-hist-v1` source after benchmark-wrapper
normalization. Only `src/int/encode.rs` changes relative to the preceding library.
`bytehist-source-identity.json` verifies every projected file. No format change is
introduced, and no private measurement is relabeled as an integrated-source result.

The complete private three-label comparison, `small-byte-lut-hist-phase-audit.json`,
binds 6,048 byte / 396 auxiliary / 864 original encode / 3,888 unsigned typed /
7,776 signed typed / 5,184 natural observations, original public byte comparisons
to all 22 pinned PRs, sixty ROI records, twelve flamegraphs, 22 selected
disassemblies, thirty actual linked feature proofs and 96 allocator observations.
All 13 short >5% losses received nine alternating >=100-ms timing pairs and five
fixed-work >=250-ms whole-process counter pairs; none remains >5% slower by the
long elapsed medians. Counter/elapsed differences and all raw rows remain recorded.

Five alternating fixed-work >=250-ms ROI pairs confirm current-Root-relative
signed-i8 skewed PHA gains of 2.09070x v3 / 2.89014x native, with instruction
ratios 1.94224x/3.51757x and branch ratios 6.17892x/6.13816x. Natural-u8
trailing-outlier PHA gains 5.53340x/4.48687x, with instruction ratios
8.59201x/7.24808x. These are selected 262,144-value inputs, not broad codec
means. Three-seed natural u8/i8 group GMs improve 1.24290x/1.29313x v3 and
1.23184x/1.31109x native. All byte streams remain identical.

Across all signed typed cases including validity, private GMs improve
1.00751x/1.01393x; all-type natural GMs improve 1.06134x/1.05863x. Original
48-case encode is 0.99890x/0.99933x and unsigned typed 1.00168x/1.00055x.
Combined byte encode/decode is 0.99941x/0.99923x, and auxiliary query/integer
decode 0.99380x/0.99673x. These near-flat cohorts are preserved alongside the
targeted gains. All 32 histogram-vs-Root allocator pairs have exactly equal peak,
returned, allocation/reallocation counts, total requests, raw length/capacity,
tree-payload length and wire hash. The extra 256-value count table, rank LUT,
mask array and called histogram scratch use stack space, excluded from these
allocator requests and not presented as RSS.

Actual Root passes 137 std / 134 no_std tests, four doctests each, strict
all-target Clippy both ways, full ASAN both ways, eight actual focused native
instrumented-std MSAN tests per feature, Rust 1.91 checks, docs, workspace and
formatting. The new MSAN oracles cover byte value-count folding, sign rejection,
original nullable wire/raw bounds and custom casts; no full-MSAN claim is made.
`bytehist-root-validation-audit.json` binds log hashes and the exact Root hash.

The fresh seventeen-step `bytehist-*` integrated-source comparison is running,
including capped/whole bytes, original/typed/signed/natural integers, all pinned
PRs, allocations and whole/capped C. Minimum-v4 adds a separate 1,296-row
u8/i8 cohort covering all three modes, three seeds, two lengths and six natural
distributions, with optional GFNI/VBMI/VBMI2/BITALG/VPOPCNT dispatch disabled.
Default report selectors still name the last fully measured predecessor until
this evidence finishes. Prior C ratios are not attributed to the new source.
The full broad 4x / twice-C matched-compression goals remain unmet.

## Byte histogram final measurements (2026-12-07)

`bytehist-final-audit.json` closes the exact integrated source above. Root remains
normalized SHA256 `45d76ae0d1f0422c490b7b393abdc9685c2dd71ed689e91270209c46c21092ef`,
snapshot raw `e2416626af4487d11822a8199725f9b03a6d0ae7b4b9c099f8ebaabc337d3cfe`.
Report and C comparison defaults now select `candidate-small-byte-hist-v1`.
The report retains 62,496 verbatim byte observations from 31 labels, including
fresh predecessor and candidate rows and all 22 pinned original PR public APIs.
The 07:09:55 UTC refresh confirms unchanged 22 PR heads, 105 branch names and
103 distinct heads; most branch bodies were not individually benchmarked.

Actual-source five-pair >=250-ms ROI gains versus the predecessor are
2.09010x v3 / 2.88952x native for signed-i8 skewed PHA and 5.52793x/4.48647x
for natural-u8 trailing-outlier PHA, each at 262,144 values. All-valid signed-i8
54-case GMs improve 1.08001x/1.09441x. Three-seed natural u8/i8 GMs improve
1.24478x/1.29231x v3 and 1.23879x/1.31179x native. These measured subsets do
not establish broad 4x speed. The minimum-v4 u8/i8 216-case check covers three
modes, six distributions, three seeds and two lengths; GMs improve
1.27559x/1.31939x with identical bytes in every case and optional GFNI/VBMI/
VBMI2/BITALG/VPOPCNT dispatch disabled.

Capped byte encode/decode ratios versus the preceding source are
0.99887x/1.00029x v3 and 0.99711x/0.99972x native; whole-file ratios are
0.99853x/0.99934x and 0.99670x/0.99901x. Original 48-case integer encode is
0.99910x/1.00017x, with 48 identical streams per tier; minimum-v4 is 1.00467x.
Auxiliary query/integer-decode ratios are 0.99575x/0.99430x v3 and
1.00103x/1.00163x native. Constructor and odd-query timing was not rerun this
phase because their implementations are unchanged; predecessor data stays separate.

Fresh whole-file geometric C ratios over 112 shared cases are:

| Rust execution tier | Encode / C | Decode / C |
| --- | ---: | ---: |
| x86-64-v3 | 2.25442x | 1.71546x |
| x86-64-v4 with host dispatch | 1.84773x | 1.60565x |
| Strict minimum x86-64-v4 | 2.67459x | 1.79364x |

The C source/compiler/primitives and alternating method remain pinned. C uses AVX2
for v3/minimum-v4 and its SPR/GNR implementation for host dispatch. Encoded-size GM
is 0.92919 of C; 37/112 cases are equal or smaller, maximum growth is 1.64115%,
and both operations reach 2x at equal/smaller size in 15/11/16 cases respectively.
This does not satisfy twice-C decode at matched compression across the corpus.
Capped C encode/decode ratios are 2.32198x/1.76250x v3 and 1.91976x/1.63214x
native. The C runner exposes the byte API; integer gains are not substituted for it.

All 29 actual linked example binaries are checked: twenty ordinary, six minimum-v4
byte/integer/natural, and three C-paired examples. Pivco has `default` and no `std`
feature throughout. Ordinary examples use num_traits with no features; C-paired
examples retain the benchmark's Divan-induced num_traits `default,std` unification,
as in the preceding C method. Fingerprint markers and binary hardlinks verify each
actual linkage. `bytehist-c-wire-proof.json` independently checks all 560 C-paired
Rust hashes and sizes against the ordinary full/capped examples, including minimum-
v4. Feature/method differences remain recorded separately; wire equality is not a
claim of identical timing environments.

All nine fresh short losses over 5% received nine alternating >=100-ms timing
pairs and five fixed-work >=250-ms whole-process counter pairs across ten cohorts,
including minimum-v4 byte/integer/8-bit inputs. None remains over 5% slower by the
long elapsed medians. All raw short and long records remain, including counter/
elapsed differences. The original 80 ROI records/sixteen flamegraphs and target
forty records/eight flamegraphs, 21 selected legacy/kernel bodies across all three
tiers, 29 linked proofs, 128 unsigned / 128 signed / 64 targeted allocation records,
and minimum-v4 1,296-row small-input suite are bound in the final audit. V3 ISA
assertions concern selected bodies only, not the entire runtime-gated binary.

All 160 paired allocator cases have identical peak, returned, allocation/reallocation
counts, total requests, raw length/capacity, tree-payload length and wire hash.
Fixtures and stack scratch are excluded, and these are not RSS measurements.
Actual Root correctness remains 137 std / 134 no_std, four doctests each, strict
all-target Clippy both ways, full ASAN, sixteen focused native instrumented-std
MSAN checks, Rust 1.91 checks, docs, workspace and formatting. No full-MSAN claim
is made. All format changes in this phase: **none**.

The next separate native decoder screen keeps the long physical-capacity window
but checks the remaining 128/64-output batches against their exact active left/
right counts, using packed expand loads and retaining the original clamped malformed-
input tail. It is a private source, `probe-vecvec-tight-expand-v1`, raw
`5f6a116937844c9354e3123457b9cc4b8811f8aa2c43daece95856bf8dc71892`, and is
now fully screened and rejected: native byte decode GM is 0.99883x of retained
Root, with no established aggregate gain. The source passed 137 std / 134 no_std
tests, four doctests each, strict library/test Clippy, full ASAN both ways, and
eight focused native instrumented-std MSAN merge/corruption/capacity/alignment
checks. Its 4,032 byte and 264 auxiliary observations were compared locally with
all 22 pinned PRs; twelve actual linked feature proofs and both native assembly
bodies are archived in `vecvec-tight-phase-audit.json`. The merge body grew from
984 to 1,019 bytes. No ROI, flamegraph, long-guard, C or minimum-v4 timing claim is
made for this rejected screen. A preceding unbuilt explicit-memory-form proposal
was not pursued: the retained 984-byte native merge body already contains ten
memory-form VPEXPANDB instructions through LLVM load folding. Its disassembly is
`bytehist-native-vecvec-before-expandload.asm`; merely rewriting those intrinsics
does not identify a missing instruction. Root remains unchanged by the decoder
screen, and the full broad 4x / twice-C goal remains active and unmet.


## Parallel eight-value raw-bit packing screen (2026-12-07)

A separate x86-64-v4 standalone kernel classifies eight u64 values with VPLZCNTQ,
forms the exclusive raw-width prefix with three permute/add stages, combines
shifted fields using segmented vector OR, then VPCOMPRESSQ-stores completed raw
words. It supports initial bit offsets 0..63 and field widths 0..62. This needs
AVX512F/CD/BW/DQ/VL, with no GFNI/VBMI/VBMI2 dependency. Source SHA256 is
`a4de4908f36b41603b75e7a85f5d4d8051ec845ee6fc79f758edcc182066ff54`.
The independent bit-by-bit oracle and prefix/suffix/unwritten-word canaries pass
66,304 checks, repeated successfully under ASAN. No library source was changed.

`raw8-segment-summary.json` retains all 120 observations: four lengths, five
input distributions, three alternating 20-ms runs and two methods on CPU 4
with fixed argv0. Shared symbol histogram work is included. Aggregate GM is
0.97602x, small5 is 0.45..0.54x and mixed is 0.77..0.86x, while large uniform16,
uniform31 and wide64 cases improve 1.25..1.59x. This is a microbenchmark, not
whole-codec speed; it omits block alignment and public API work, and its mixed
scalar baseline lacks the retained quad-small shortcut. All paired hashes and
raw word counts match. A separate exact-u64 codec probe adds an early all-small
vector branch and uses the existing runtime AVX-512 base gate plus CPUID CD.
It remains private pending correctness and public-API measurements; Root stays
`candidate-small-byte-hist-v1`. All format changes in these screens: **none**.

The first public-API packing screen, immutable `probe-prebin-raw8-v2`
(`00b23a6e168588016e7a8e2842729f8ee98674331d09e27febc3232fc278d0fd`),
passes 138 std / 135 no_std tests, four doctests each and full source-isolated
ASAN both ways, including the direct scalar block comparison. Its 576 original
integer observations give 48-case GM 0.99837x v3 / 1.04323x native; all-valid
GM is 0.99824x/1.07825x. Native all-valid unsigned uniform31 improves
1.2215..1.2426x, wide56/64 improves 1.1797..1.2091x, over three modes. All 48
paired streams per tier are identical, and no integer case has a short loss
above 5%. Its 4,032 byte observations and 264 auxiliary observations are near
flat; the same original public byte API is compared locally to all 22 pinned
PRs in `raw8-codec-summary.json`. These are three-sample 20-ms screens; V2 has
no Clippy, MSRV, MSAN, ROI, minimum-v4 or fresh C claim and is not retained.

A fresh immutable `probe-prebin-raw8-v5`, SHA256
`4e8754570f6656ec8652dbf338a7e82e0ea7129079f0bf9435c82d5b41af7d3a`,
keeps that kernel and adds the CPUID unsafe block required by Rust 1.91, with
only the localized unused-unsafe allowance needed on newer Rust. It also uses
explicit intrinsic imports and corrected documentation syntax. V1's compile
failure and V4's Clippy findings remain preserved; V3's preparer stopped before
registration or build. V5 passed strict std library/test Clippy and is undergoing
its own full validation, fresh end-to-end cohorts and ROI counter/flamegraph
collection. No V2 observation is relabeled V5. Root is unchanged by these probes.

The V5 phase is complete and **not retained**. `raw8-v5-phase-audit.json` binds
138 std / 135 no_std tests, four doctests each, strict library/test Clippy both
ways, full source-isolated ASAN both ways, six actual focused instrumented-std
MSAN tests and Rust 1.91 checks both ways. It contains 4,032 original byte,
264 auxiliary, 576 original integer, 3,456 three-seed natural-input and 2,592
unsigned typed observations. All paired streams match. Twenty-six actual linked
feature proofs have Pivco `default` with `std` disabled and num_traits features
empty; five selected staging bodies are disassembled, and the vector run is
unlinked in v3. This is a selected-body assertion, not a whole-binary ISA proof.
All 64 paired allocator cases match in all nine recorded metrics. Stack scratch
and fixtures remain excluded from allocator totals.

Five alternating fixed-work >=250-ms ROI pairs per case/tier produce 80 counter
records and twenty flamegraphs. Native large uniform31 PHA improves 1.22405x,
with 1.51951x fewer instructions and 29.8213x fewer branch misses; wide64 improves
1.18030x, with 1.65828x fewer instructions and 21.2026x fewer branch misses.
The strict minimum-v4 original 48-case GM improves 1.03711x (all-valid 1.07581x),
with all 48 streams identical; it requires no optional VBMI/GFNI features.

However, the three-seed natural u64 GM is 0.98760x native, and the 54-case typed
u64 GM is 0.99942x despite the large wide-input wins. Every one of the 32 short
losses over 5% was rechecked with nine alternating >=100-ms elapsed pairs and
five fixed-work >=250-ms whole-process counter pairs. Twenty-four remain over
5% slower by elapsed medians. These include native 8,192-value uniform16/31/
wide cases, three native 262,144-value trailing-outlier cases outside the vector
path, and a few other unchanged fallback callers. In the first two 8K uniform16
checks, elapsed ratios are 0.85862x/0.85478x despite instruction-count ratios
1.40815x/1.40704x; lower instruction count does not guarantee lower latency.
The later trailing-outlier instruction ratio is 0.94010x. No root cause is
asserted from static code size or counters alone. All short and long rows stay
in the archive; no fresh C comparison is claimed for this rejected source.

The 07:59:42 UTC refresh confirms unchanged 22 open PR heads and 105 branch
names / 103 distinct heads. The retained Root remains normalized
`45d76ae0d1f0422c490b7b393abdc9685c2dd71ed689e91270209c46c21092ef`,
`candidate-small-byte-hist-v1`, with `bytehist-final-audit.json` authoritative.
V5 never reached Root. A separate immutable V6 changes only the threshold from
8,192 to 32,768 values, SHA256
`d7b4ed090066eee13ffb0cd751814deafdd93aa261a7e36dc4b0f2beb1bf0a32`.
It is prepared only and has no compile/timing/sanitizer claim; threshold changes
alone are not assumed to fix the other fallback losses. No V5 data is relabeled
V6. These experiments introduce **no format changes**. The broad 4x / twice-C
decode objective remains active and unmet.

## Higher-threshold raw packing and small-value u64 work (2026-12-07)

`probe-prebin-raw8-v6` changes only the native threshold to 32,768 values,
raw source `d7b4ed090066eee13ffb0cd751814deafdd93aa261a7e36dc4b0f2beb1bf0a32`.
Its complete source-bound phase is `raw8-v6-phase-audit.json`: 138 std / 135
no_std tests, four doctests each, strict library/test Clippy, full isolated ASAN,
six focused instrumented-std MSAN tests, Rust 1.91 checks, all 22 original PR
byte APIs, natural/typed inputs, allocator, linked features, assembly, eighty ROI
records and twenty flamegraphs. Every paired stream matches. Original 48-case
integer GM is 1.00021x v3 / 1.04356x native; strict minimum-v4 is 1.03503x.
Native three-seed natural u64 GM improves from V5's 0.98760x to 1.01169x, with
8K uniform16/wide crossover losses cleared. Large wide natural cases retain
1.216..1.225x gains. Five-pair ROI uniform31/wide64 PHA is 1.21673x/1.18839x.
Byte encode/decode remains near flat, 0.99927x/0.99985x v3 and
1.00229x/1.00033x native. No fresh C claim is made for this private source.

Every one of seventeen short losses over 5% was long-rechecked. Seven remain:
v3 Calgary pic OP-PHA decode 0.94889x; native u64 1024-value wide64 OP-PHA
0.95039x; two v3 u16 262144-value prefix-one cases 0.95133x/0.94910x; three
native u64 262144-value trailing-outlier cases 0.92751x/0.93078x/0.93328x.
The last family runs outside the new vector packer. V6 remains private pending
separate work reduction in the fallback, rather than adoption based only on the
wide-input wins. All original short and long rows remain in their own files.

The selected natural-caller u64 legacy function in V5 grew from 10,815 to
11,065 bytes and 2,097 to 2,137 static instructions on native, despite its unchanged
Rust body; v3 stays 9,353 bytes / 1,941 instructions. The normalized native diff
contains an extra reload of the input pointer in the per-value raw rank-population
loop. This agrees with the observed instruction increase on the large trailing-
outlier case, but it does not establish a general cause for other losses.
`raw8-v5-legacy-asm.json` and `raw8-v5-legacy-v4-normalized.diff` preserve the evidence.

A separate source, `probe-small-u64-lut-v4`, SHA256
`6e35741263f0bbc91c2e611cea75a08cc2b4241777a5abb959e4d829a1be85f6`,
starts from retained Root and adds an exact-u64 / validated-nonnegative-i64
fallback when the complete histogram is at least 7/8 small, AllValid, length
>=1024 and has raw bits. It maps eight low-byte ranks through native VBMI or
AVX2 PSHUFB tables, then classifies/writes only the wide-mask lanes, with a clamped
scalar tail and original BitWriter. It adds no chunk-sized symbol cache and keeps
original capacity estimates, tree/rank order and block alignment. Custom casts,
negative signed validation and nullable paths retain their existing handling.
It passes strict library/test Clippy and 139 std / 136 no_std tests plus four
doctests each, including direct SIMD/scalar rank/raw/canary comparisons and
full public-buffer equality with the all-one nullable fallback across six lengths,
five patterns, block sizes, flat modes and signedness. Full sanitizer/MSRV and
end-to-end measurement are underway; no performance or final-validation claim is
made yet. Earlier unbuilt parents and V3's Clippy-only findings remain preserved.
Root stays `candidate-small-byte-hist-v1`. All format changes in these sources:
**none**. Broad 4x / twice-C decode remains unmet.

## Small u64 rank lookup versus modal exceptions (2026-12-07)

The complete `small-u64-v4-phase-audit.json` closes the lookup screen. Native
262144-value PHA trailing-outlier ROI improves 1.25904x i64 / 1.25997x u64, but
AVX2 is 0.92480x/0.93409x, despite instruction-count ratios 1.20865x/1.20438x.
All 104 paired allocator cases (128 ordinary records plus 80 targeted records)
match in all nine metrics, including wire hash; fixture and stack costs are
excluded. It compares all 22 pinned original PR byte APIs and retains 4,032 byte,
264 auxiliary, 576 original integer, 3,456 three-seed natural and 2,592 typed
observations. Twenty-eight actual linked examples and six selected assembly
bodies are proved; forty ROI records and eight flamegraphs capture the targets.
The source is private, not promoted; no every-short-loss long guards, minimum-v4
or C comparison are claimed for this rejected general AVX2/native lookup design.

The first full native OP public-wire MSAN run stopped in the existing
`min_split_rows<u32>` / AVX-512 OP constructor before the new rank dispatch.
`diagnostic-small-u64-wire-baseline-v1` copies only the exact new wire test into
the retained production source; all other source bytes, and the original encoder
body after removal of that test, were checked identical. It reproduces MSAN exit
86 at the same old constructor. The independent initialized 16-element scatter
reproducer also returns 86. `small-u64-v4-msan-backend-isolation.json` binds those
sources, binaries and reports. The direct AVX2/native rank/raw oracle passes
MSAN, as do the other focused checks: six actual tests across both features.
A separate example verifies all native PH/PHA public buffers against nullable
reference buffers in 1,440 pairs per feature (2,880 total). Full ordinary and
ASAN suites include OP; full native OP public-wire MSAN remains explicitly
unpassed. No sanitizer suppression or production constructor change is used.

`probe-small-u64-modal-v2`, raw SHA256
`9db30adc5062ae6cc60709d8f92a6b8bcdcb28063c78d8736db7c8b782de3621`,
requires one exact small value to cover at least 7/8 of the complete histogram.
It fills the block ranks with that value's rank, reads 32 AVX2 or 64 minimum-
AVX-512 u64 values per mask, then classifies/writes only unequal values. This
removes per-value rank lookup and needs no GFNI/VBMI/VBMI2/CD. Scalar tails,
negative signed validation and original raw word alignment remain. Full public
wire oracles also cover nonzero modal values 7/16/31 and nonmodal small values.
It passes 139 std / 136 no_std tests, four doctests each, strict Clippy both ways,
full ASAN both ways, six focused MSAN tests, Rust 1.91 checks, and 2,304 native
PH/PHA public-wire pairs per feature (4,608 total); OP MSAN has the independently
reproduced common backend limitation above. All ordinary serialized pairs match.

Three-seed natural u64/i64 GMs improve 1.02771x/1.02398x v3 and
1.04689x/1.05993x native. Trailing-outlier subsets improve about 1.16..1.18x and
1.32..1.36x respectively. The full remaining measurements, ROI, minimum-v4 and
long guards are still being finalized; these short data are not final Root data.
A further immutable unbuilt `probe-small-u64-modal-count-v1`, SHA256
`340d8368268fff13b0c985ff190e391ccf584296e513608f2c9b2666d65a2821`,
uses a 64-value sample to select exact modal histogram counting at length >=32768
for exact u64/i64 only. Every value is still counted: SIMD matches add to the
modal frequency, exceptions are classified and sign-checked, and a mismatching
group switches the complete remainder to bounded four-stripe scalar counting.
There is no recursive retry. Its independent nullable histogram/sign oracle
covers false prefix predictions and changing modal runs. It is prepared only,
with no build, performance or sanitizer claim. Retained Root remains unchanged;
all format changes in these experiments: **none**. Broad 4x / twice-C decode
remains unmet.

## Exact modal histogram and single-pass staging follow-up (2026-12-07)

`small-u64-modal-count-v2-phase-audit.json` closes immutable
`probe-small-u64-modal-count-v2`, source
`3f9f5297a28f05b0fbc1ad78c1ff44e93f71879c17d14999010be8af78329f7c`.
It passes 140 std / 137 no_std tests, four doctests each, strict Clippy, full
isolated ASAN, eight focused instrumented-std MSAN tests, Rust 1.91 checks,
and 4,608 native PH/PHA public-wire pairs. Native OP public MSAN retains the
independently reproduced common constructor limitation; no suppression is used.
All paired streams match in the fresh three-label cohorts: 6,048 byte, 396
auxiliary, 864 original-integer, 5,184 natural-input and 3,888 typed observations.
All 22 pinned original PR byte APIs are compared locally. Forty-two actual
linked examples and selected assembly are bound in the audit. The 192 ordinary
and 120 targeted allocator records have 104 Root/new pairs identical in all
nine metrics, with fixtures and stack storage excluded.

Five alternating fixed-work >=250-ms ROI pairs per case/tier yield sixty counter
records and twelve flamegraphs. Versus retained Root, u64/i64 trailing-outlier
PHA at 262144 values improves 2.08068x/2.09428x v3 and 2.90705x/2.79590x native.
Instruction ratios are 3.80890x/3.77481x and 8.55383x/8.48970x. Fresh three-seed
natural u64/i64 GMs improve 1.07476x/1.07400x and 1.12232x/1.12600x. Original
48-case integer GMs remain 0.99655x/1.00073x; those forced-prefix cases generally
do not enter the new legacy histogram path. These subsets do not prove broad 4x.

Every eight short losses over 5% in the original five input cohorts received
long elapsed/counter checks; five remain. A separate 360-row three-label stress
cohort tests prefix64/prefix256 followed by wide values, changing modal runs,
all-modal values and regular 6% wide exceptions. Its outputs are decoded and
all paired wire hashes match. The exact counter loses roughly 10..17% on the
false wide-prefix predictions, while the rank-only control remains near flat;
these new stress losses have not been long-rechecked. They prevent promotion
based on the target wins. The source remains private, and no fresh C claim is
made. `probe-small-u64-modal-count-v3`, source
`f92ed6753db04c71d004ce1a7e4776237f5ab9780ee00deee2780f255561526a`,
changes only the adaptive scalar remainder to explicit four stripes, the original
all-small OR shortcut, and signed dispatch outside the loop. It is prepared only,
unbuilt and unmeasured; no improvement is assumed from this change.

`probe-small-u64-modal-stage-v1`, source
`76509ed0de567ca5f857533c9ca734ce410b85eaaa0e23104f2e4589f40dbda5`,
is a separate experiment starting from rank-only Modal V2. Before the old prefix
routing, exact u64/i64 AllValid slices of at least 32768 values can use a sampled
small modal value. A single SIMD-guided input scan counts every value, caches
symbols, validates signed exceptions and packs raw fields in block order. The
existing post-prebin tree/header/rank layout is preserved. Its raw-word vector
starts at capacity zero and grows only as needed. This trades an N-byte temporary
symbol cache for avoiding the second u64 input pass; memory must be measured,
including cases that previously used no N-byte cache and the old prefix-eight
case that reserved a quarter of N raw words. Nothing about its speed or memory
cost was assumed. The completed `small-u64-modal-stage-v1-phase-audit.json`
records 140 std / 137 no_std tests, four doctests each, strict Clippy, full ASAN,
eight focused MSAN tests, 4608 external PH/PHA public-wire pairs and Rust 1.91.
The independent u128 staging oracle covers symbols, raw words, block offsets,
histograms and signed errors. Sixty ROI counter observations and twelve
flamegraphs show u64/i64 speedups of 1.96401x/1.98198x on v3 and
3.91458x/3.87172x natively on the selected modal workloads. Natural-input GMs
are 1.12280x/1.12335x and 1.25120x/1.26642x respectively.

This is not a broadly retained improvement. A separate transition stress suite
finds changing 64-value small runs slow to 0.4036–0.4576x on v3 and
0.5313–0.6259x natively. False modal prefixes also regress. The N-byte cache is
a measured cost: at one million values, trailing-exception u64/i64 peaks grow
from 152464 to 1201072 bytes, although prefix-eight u64 peaks fall from 3147784
to 1201106 bytes by avoiding the old raw-word reserve. All paired encoded data
remains identical. Stage V2 adds a bounded zero-group SIMD shortcut; Stage V3
also processes full exception groups as plain quads with the existing all-small
OR shortcut, and uses the exact cached symbol bound. V2 has initial tests only;
V3 is prepared but unbuilt. Neither fix has a measured speed claim yet.
No modal source has been copied into Root. All format changes: **none**.
The broad 4x / twice-C decode objective remains active and unmet.

## Extending modal staging to 16-bit primitives (2026-12-07)

Stage V5's completed broad audit is
`small-u64-modal-stage-v5-phase-audit.json`. It records all 22 PR comparisons,
strict minimum-v4 natural u64/i64 GMs 1.20462x/1.20231x, 51 linked-feature proofs,
selected assembly, sixty ROI observations and twelve flamegraphs. The trailing
u64/i64 ROI improves 2.20706x/2.18751x on v3 and 3.99500x/4.04830x natively;
native instruction counts fall by factors 15.33580/15.08927. All fourteen short
losses receive longer timing/counter checks. Six remain: v3 picture OP-PHA decode
at 0.90245x, three v3 u16 first-outlier cases at 0.91976–0.92864x and two native
u16 first-outlier cases at 0.88127x/0.92515x. V5 has not been integrated.

A separate twenty-observation, four-flamegraph u16 profile confirms the first-
outlier slowdown at 0.91287x v3 / 0.89840x native. Dynamic instruction counts
are effectively unchanged; this does not prove a specific code-layout cause.
The scalar `prebin_mixed::<u16, false>` accounts for 87.28%/93.59% of sampled
cycles. The next experiment reduces that work with a narrow-value SIMD scan.

`probe-small-modal-stage-v7`, source
`e83536e7c7fb49527f62fdce9b837d101e0aa15a42d3cc375ce9cb397335f42e`,
adds modal staging for exact u16 and validated signed i16 at lengths >=32768.
It uses two AVX2 loads per 32 values, signed saturation to pack compare results
before movemask, or two AVX-512BW loads per 64 values with 16-bit comparison
masks. No BMI2 requirement is added. Distant selection, bounded zero-group OR,
dense quads, complete histograms, sign validation and raw-word order are preserved.
A u16 slice requested as signed retains its full 0..65535 range; unsigned i16 and
custom casts keep their original path. V6 remains frozen after two test-only
compile/import errors; V7 fixes those tests with production code unchanged.

V7 passes 144 std / 141 no_std tests, four doctests each, strict Clippy, full
native ASAN, fourteen focused native instrumented-std MSAN tests, 10752 external
native PH/PHA public-wire pairs and Rust 1.91. Its independent u128 staging oracle
and public wire tests cover signed conversions, unsigned full-range u16, tails,
block geometry and negative rejection. Separate forced-v3 sanitizer checks are
prepared so the AVX2 staging kernel is exercised directly by those oracles.

The initial 1440-row screen compares Root, V5 and V7 across u16/i16/u64/i64,
32768/262144 values and ten modal, false-prefix, transition and outlier patterns.
Every paired stream is identical. u16/i16 constant ratios are 5.3036–5.7349x on
v3 and 11.8464–15.0379x natively. First-outlier ratios are 3.9401–5.3833x and
4.9582–8.4083x; trailing-outlier ratios are 5.5164–7.1465x and 7.3399–11.2004x.
These are short workload-specific measurements. False-prefix/changing runs stay
near baseline. The broader natural-input suite shows u16/i16 GMs
1.34619x/1.35738x on v3 and 1.46065x/1.46048x natively; original-48 integer GMs
are 0.99358x/1.00162x, with no short >5% loss and all output identical.
The remaining typed, all-PR, allocator, counter, minimum-v4, real-column and long
guard work is underway. No modal experiment has been copied into Root. The
retained exact-bound implementation and its C comparison remain current.
All format changes: **none**. Broad 4x / twice-C goals remain unmet.

## Modal staging with distributed selection (2026-12-07)

`probe-small-u64-modal-stage-v3`, source
`84c674cd70cdb7ee9f5bcac199087b81741715791e369a94f761a714f32f64fd`,
passes 140/137 std/no_std tests, four doctests each and strict Clippy. Its separate
360-row transition screen compares retained exact-bound Root, Stage V1 and V3.
Dense exception groups improve substantially, but misleading prefixes remain
at 0.74718–0.82124x on v3 and 0.77720–0.81783x natively. Changing 64-value runs
range 0.84499–1.13419x and 0.76836–0.95440x. Constant streams reach
3.03339–3.56113x / 4.07192–4.98542x. These are three-sample stress measurements,
not long counter checks or a promotion.

Stage V4 adds three distant 64-value windows to the algorithm selector: each
must contain at least 56 matches to the prefix's small modal value before
allocating the N-byte cache. The encoder still counts and validates every value.
V4 fails strict Clippy on two test-only numeric literals and remains preserved.
The production-identical V5 fixes those literals, frozen source
`b5db6f32e1183ff98924d88186d4d713908e706c3305c364eaa2bdf24c55e10a`.
It passes 141/138 tests, four doctests each, strict Clippy, full isolated ASAN,
ten focused instrumented-std MSAN tests, 4608 external PH/PHA public-wire pairs
and Rust 1.91 checks. No full native OP/MSAN pass is claimed for the independently
documented backend issue.

V5's fresh 360-row screen compares Root, V3 and V5. False-prefix ratios are
1.00578–1.05756x on v3 and 1.00184–1.07988x natively; changing-run ratios are
0.98337–1.00850x / 0.98126–1.01319x. Constant streams retain
3.00777–3.59844x / 3.97093–4.92604x and 6%-wide exceptions retain
1.48511–1.50988x / 1.71360–1.83907x. Every compared stream is identical.
The full three-label byte/all-PR, integer, natural, typed, allocator and ROI study
is underway; these specific stress gains do not establish a broad fourfold gain.
The cache remains a real memory cost. Root is unchanged at the finalized
exact-bound implementation. All format changes: **none**.

## Exact staged-symbol lookup bound integrated (2026-12-07)

Root now contains the small exact-bound change, `candidate-prebin-exact-lut-v1`.
`exact-lut-source-identity.json` proves all 48 projected library files equal the
frozen measured source `probe-prebin-exact-lut-v1`, raw SHA256
`b1291b7e1026add429ad841c5d306374d5e814d8c4389e0022aed2aae5516446`.
Normalized Root SHA256 is
`4034aead1da6e30ecb788e6fa1208730918d455fd8ce1e4bf269675a5abfc1f1`.
Only `src/int/encode.rs` changes: take the last nonzero frequency in the complete
staging histogram and replace the old hardcoded `149` bound passed to the
existing SIMD rank mapper. Histogram and symbols came from the same complete
pass. The function interface, capacities, cache, tree construction, block geometry
and wire data are unchanged; no new unsafe code or ISA is introduced.

The exact frozen library passes 137 std / 134 no_std tests, four doctests each,
strict library/test Clippy, full source-isolated ASAN both ways, six actual focused
instrumented-std MSAN tests (including full cached/public-wire equality), and
Rust 1.91 checks. Its fresh original 48-case integer encode GM is 1.00948x v3 /
1.00176x native, with every paired stream identical and no short loss over 5%.
Unsigned typed GMs improve 1.04524x/1.03774x/1.03156x/1.01094x on v3
(u8/u16/u32/u64), and 1.00998x/1.00553x/0.99703x/1.00156x natively.
The final audit is `target/x86-prs/exact-lut-final-audit.json`. Actual Root passes
137 std / 134 no_std tests, four doctests each, strict all-target Clippy, full ASAN
both ways, 18 focused instrumented-std MSAN tests, Rust 1.91, docs, workspace and
formatting checks. Full native MSAN is not claimed; the independent AVX-512
scatter instrumentation issue described above remains separately documented.

Fresh final-candidate prefix and whole byte suites each contain 4032 rows;
original integer encoding has 576 and query/integer extras have 264. Fresh integer
encode GMs are 1.00903x v3 / 1.00184x native, with all 48 streams per tier identical.
The byte suites are effectively flat versus bytehist. The sole fresh short loss
over 5%, native whole numeric CSV OP-PHA encode, clears the longer check at
0.99972x. Typed, signed, natural, minimum-v4 integer and ROI data remain explicitly
attributed to the source-identical frozen probe; their rows were not relabeled.
Its strict minimum-v4 original integer GM is 1.00575x, all 48 streams identical.

All eight probe short losses were checked longer; six remain: v3 u8 small5 at
1024 values in PH/PHA, v3 u16 small5 at 1024 PH and 8192 PH/PHA, and native i8
natural skew at 262144 values. Speed ratios are 0.94762–0.95236x for the first
five and 0.92433x for the last. These are retained tradeoffs, not cleared losses.
The typed runner forces its first eight values wide only for distributions other
than small5 and skewed. Historical typed metadata describing every fixture as
forced-wide is too broad; the original runner and timing rows are preserved.
The small5 losses do not establish that the new staged mapper executes there.
Five-pair ROI counter measurements on uniform16 show v3 u64/i16 speed ratios
1.05146x/1.04981x with 1.03925x/1.03168x fewer instructions; native ratios are
1.00841x/1.00429x. Sixty counter observations, twelve flamegraphs, fourteen
selected assembly bodies and 29 actual linked-feature proofs are archived.
All nine allocator metrics match in all 64 source-equivalent probe pairs.

The new candidate is compared with all 22 pinned open PRs using their original
public byte API. Across PR baselines, encode/decode GM ranges are
1.88620–2.55462x / 1.37170–1.69243x on v3, and
1.76805–2.21315x / 1.12229–1.29756x natively. All 105 branch names and 103
distinct heads were inventoried; this does not mean every branch body was
benchmarked. `exact-lut-all-prs.jsonl` preserves 64512 unscaled original rows
under 32 labels, with source-file hashes and selection provenance. The reporting
and C runner defaults now select this finalized candidate.

Fresh whole-input C comparison, 112 byte input/mode cases per tier:

| Tier | Encode GM | Decode GM | Size GM relative to C |
| --- | ---: | ---: | ---: |
| x86-v3 | 2.25445x | 1.71834x | 0.92919 |
| Native dispatch | 1.85382x | 1.60826x | 0.92919 |
| Strict minimum-v4 | 2.65281x | 1.78258x | 0.92919 |

The C commit remains `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, tracked-clean,
GCC 14.2.1 Release/O3. Size is no greater than C in 37/112 whole-input cases,
with maximum growth 1.64115%; both operations reach 2x at no greater size in
15/11/16 cases respectively. Thus the same-compression twice-C target is not
met across the suite. C-paired builds retain num_traits default/std through
benchmark dependency unification; ordinary examples have no num_traits features.
All 560 paired Rust hashes and sizes match ordinary same-source full/capped data,
including minimum-v4 against ordinary native output. This proves wire equality,
not timing equivalence between the feature sets.

`probe-prebin-type-lut-v1` is prepared to replace the histogram-bound scan with
a constant lookup bucket only for exact u8/u16 or validated signed i8/i16.
Its source SHA256 is
`144b706ac95d6ca0aed2e885ff047979fe2fea4bb69e2c03478d3b96d3bee0ff`.
Other primitive/custom types retain the exact histogram scan. It is experimental;
it has not been copied into Root. Its completed
`prebin-type-lut-v1-phase-audit.json` records 137/134 std/no_std tests and four
doctests each, strict Clippy, full isolated ASAN, six focused MSAN tests, Rust
1.91, all 22 PR comparisons, the full byte/integer/typed/signed/natural cohorts,
64 identical allocator pairs, 60 ROI observations, twelve flamegraphs,
22 linked-feature proofs and fourteen selected assembly bodies. Original integer
GMs are 0.99938x v3 / 0.99838x native against exact-bound Root; byte results and
the selected dynamic instruction counts are effectively flat. Minimum-v4 integer
GM is 1.00131x with all 48 streams identical. All eight short losses received
long checks; four native i32 trailing-outlier cases remain at 0.93098–0.95091x.
The small signed-cohort gains do not justify promoting this source. C was not
rerun for this unretained variant; the retained Root C data above remains current.
No modal experiment has been copied into Root. All format changes: **none**.
The broad 4x / twice-C decode objective remains active and unmet.

## Current upstream refresh and combined SIMD probe (2026-12-07 12:05 UTC)

The remote inventory changed at 11:04:06 UTC. `inventory-current9.json` pins the
nine currently open PRs: #112 `5825aed6`, #111 `825b2859`, #110 `2eaa101d`,
#107 `a16a1ee5`, #101 `66d4d605`, #100 `50ad42de`, #95 `b0c57736`,
#92 `4bc5a94c` and #1 `8b82705c`. Eight heads changed. The previous 22-head
inventory and its measurements remain historical evidence, not current PR
comparisons. The remote also has 105 branch names at 103 distinct heads; the
changed non-PR pow2, rANS, parse, spine and stack branches, current develop
`922eb84e` and common base `0be04398` were imported and measured separately.

`incoming-prs/current16-source-provenance.json` binds all sixteen complete source
trees to Git tree and blob identities. Every fetched source blob was checked
against its Git SHA1. The `refresh-*-cap` snapshots adapt only the local benchmark
feature wrapper to upstream's actual fields. They preserve library production
code. `current16-refresh-models.jsonl` has 36288 fresh rows, 32 builds and eighteen
source labels, including retained exact-bound Root and private Stage V8. It uses
the original byte API, three alternating >=20ms samples, CPU4 and fixed argv0.
Stage V8's per-PR encode GM ranges are 1.78122–2.20715x v3 and
1.78452–2.20087x native; decode ranges are 1.37802–1.54134x and
1.13216–1.28292x. These ranges compare separate PR baselines, not a single 4x
aggregate. Refreshed guards retain the v3 picture decode loss at 0.89423x;
the other two short byte losses clear at 1.00231x and 0.99922x.

Stage V7's full audit and forced-v3 safety work are complete, superseding the
preliminary status above. Stage V8, frozen SHA256
`3382c541b21549b1b27712af15327bcb2843e8a5b74c480a03e090b807aca0e1`,
replaces the mandatory first-window threshold with an aggregate count across
four distributed 64-value windows. A modal symbol must occupy >=224/256 sampled
positions. Selection only chooses an algorithm; the encoder still validates and
counts every input value. The completed `small-modal-stage-v8-phase-audit.json`
records 146/143 std/no_std tests, four doctests each, strict Clippy, full ASAN,
18 focused native MSAN tests, 10752 external native PH/PHA MSAN wire pairs and
MSRV 1.91. Separate v3 checks add full ASAN, ten focused MSAN tests and another
10752 external PH/PHA pairs. Full native MSAN is not claimed.

Stage V8's six real UInt8 Hits columns are widened losslessly for the integer
API. Their u16/i16/u64/i64 encode GMs are 1.4764/1.4777/1.2481/1.2969x v3 and
1.8167/1.8242/1.5033/1.5081x native. They are not substitutes for C's byte API.
The real CounterID u16 ROI improves 4.98456x/12.01436x, with 9.41904x fewer
native instructions. Its full encoder profiles contain 180 ROI observations and
36 flamegraphs. Five of eight main short losses remain in long checks: picture
decode v3 0.88187x, and u64 Robotness/SearchEngine PH/PHA at 0.87147–0.93354x.
The N-byte cache is a measured cost: at one million values with one trailing
exception, peak tracked allocation grows from 152464 to 1201072 bytes.

Stage V11, frozen SHA256
`b3b3d73758830e7d0eb905a86edec3aed137d370a40a39283898f567486cec62`,
changes eligibility to >=192/256. The 146/143 tests, four doctests each and strict
Clippy pass. Its separate 1440-row transition and 864-row real-column screens
preserve all streams. Real u16/i16/u64/i64 GMs improve to
1.5296/1.5291/1.2818/1.2656x v3 and 2.0591/2.0462/1.5945/1.5789x native.
The former v3 u64 Robotness and SearchEngine losses narrow to 0.96061–0.99296x.

The updated PR112 AVX2 wide-pow2 gather function exactly matches previously
measured PR99 code; that variant lost to retained portable wide decode at
0.899x across twelve v3 cases, so it was not reimported. A useful new upstream
change is packed full-block integer predicate output. Stage V12 adopts it via
Root's existing validated packed helper while retaining the partial-block path.
An independent value/rank bitmap oracle checks complete blocks following an
unaligned prefix, both block shifts, predicates, negation and output guards.
Frozen V12 SHA256 is
`2fb7867e48c7bfd278f428242c3480d0dba690b3a6ba812a03f50b7721aec0a3`.
It passes 147/144 tests, four doctests each and strict Clippy. Its separate
324-row three-label predicate screen measures GMs of 4.96243x v3 / 4.05817x
native against Stage V8 on eighteen identical encoded streams per tier.
Current PR112 measures 4.21417x / 3.42226x against that same control.

Combined V13, SHA256
`f831f208f0c48a3532eaa7e42eff4e9f8807ffcff4c638da32b4061beb2e7c8f`,
combines V11 encoding and V12 predicates in a fresh frozen source. Initial
147/144 tests, four doctests each, strict Clippy, full ASAN both features,
20 focused native MSAN tests, 10752 external native PH/PHA pairs and MSRV 1.91
pass. The full performance study is still running at this timestamp; v3 safety,
strict minimum-v4, long regression guards, linked features and final audit are
prepared. No modal or packed integer predicate source has been copied to Root.
All format changes in these probes: **none**. Broad 4x and twice-C decode goals
remain unmet; the retained exact-bound Root C measurements remain current.

At 12:07:05 UTC the remote changed again: seven open PRs remain, six at new
heads. `inventory-current7.json` pins #112 `9cbed5e5`, #111 `6842fea8`,
#110 `798c91c5`, unchanged #107 `a16a1ee5`, #100 `c1ced0b7`,
#92 `f19c7fe8` and #1 `d5b50c6c`. There are now 106 branch names / 104 distinct
heads. `incoming-prs/latest13-branch-review.json` records all nine changed branch
heads; all their full source trees and two changed PR-base trees were fetched
and every Git blob verified. Twenty-four new blobs total 1.93 MB. Three extra
non-PR references have byte-identical complete library sources to another new
reference; their aliases are documented without relabeling timing rows.
The new eleven-source refresh has eight unique library sources. Its builds and
paired byte measurements are queued after the Combined V13 post checks.

The new upstream natural-flat AVX2 D=2/3/5/6 function bodies match the previously
tested PR104 wider unpackers after adapting the output-slice argument to Root's
raw-pointer interface (`latest13-pr104-function-review.json`). Their earlier full
codec and bounded-tail results above still apply as historical evidence; they
are not a new untested decoder lead. Latest references also change allocation
reserves and byte/tree planning, which are kept isolated pending measurement.

Combined V13's main study is complete: 6048 byte rows, 396 extras, 864 original
integer rows, 5184 natural rows, 3888 typed rows, 864 real-column rows, 1440
transition rows, 324 predicate rows, 432 allocation records, 180 encoder ROI
observations and 36 encoder flamegraphs. The predicate GMs against retained
exact Root are 4.92126x v3 / 4.07135x native, all eighteen serialized streams per
tier identical and no short loss >5%. Real u16/i16/u64/i64 encode GMs are
1.55399/1.55076/1.28842/1.27956x v3 and
2.06044/2.04561/1.59056/1.57978x native. Real CounterID u16 ROI improves
5.0352x/12.0125x with instruction factors 4.2683x/9.4191x. The natural signed
16-bit first-outlier ROI improves 5.0610x/7.6403x with factors 6.5618x/12.6644x
fewer instructions. All target stream hashes/sizes match. The one-million-value
trailing u64 outlier still costs 1201072 peak bytes versus Root's 152464;
that memory tradeoff remains. Post validation and current-seven comparisons
are in progress. No new Root integration or fresh C claim is implied.

## Combined 16/64-bit SIMD staging and integer predicates integrated (2026-12-07)

Root now contains `candidate-combined-x86-v13`. The final audit is
`target/x86-prs/combined13-final-audit.json`. All fifty projected library files
match measured frozen `probe-combined-x86-v13`, SHA256
`f831f208f0c48a3532eaa7e42eff4e9f8807ffcff4c638da32b4061beb2e7c8f`. Normalized Root SHA256 is
`4d720d05542bb19b0cb00aa7c50512930de5a2b3ccbd3dd04ced8d5dfa472e1e`. Four paths change: `src/int/encode.rs`,
`src/int/small_u16.rs`, `src/int/small_u64.rs` and `src/int/spine.rs`.

Exact u16 / validated signed i16 and u64 / i64 AllValid slices of at least
32768 values can use the SIMD modal scan. Four distributed 64-value windows
must contain at least 192 occurrences of one small symbol. Samples choose the
implementation only: all values are classified, histogrammed and sign-checked.
The AVX2 and AVX-512F/BW/DQ/VL paths retain complete raw-word order and tails.
Partial integer predicate blocks keep their existing path; complete blocks use
the existing packed helper, avoiding temporary byte-per-value predicate output.
The independent oracle covers unaligned prefixes, complete blocks, predicates,
negation, block shifts and output guards. The codec unsafe-code prohibition
remains. No new required ISA is added. All format changes: **none**.

Actual Root passes 147 std / 144 no_std tests and four doctests each, strict
all-target Clippy both ways, full isolated ASAN both ways, 34 focused native
instrumented-std MSAN tests, Rust 1.91, docs, workspace and formatting checks.
The matching private source also has forced-v3 full ASAN, twelve focused MSAN
tests and 10752 external PH/PHA MSAN pairs; native adds twenty focused tests
and 10752 external pairs. No full native MSAN pass is claimed; the previously
isolated AVX-512 scatter instrumentation issue remains separately documented.

| Fresh final comparison to exact-bound Root | x86_v3 | native v4 |
| --- | ---: | ---: |
| Byte prefix encode | 1.00010x | 1.00119x |
| Byte prefix decode | 1.00260x | 1.00216x |
| Byte whole encode | 1.00076x | 1.00346x |
| Byte whole decode | 1.00170x | 1.00020x |
| Original 48 integer encodes | 0.99435x | 1.00233x |
| 18 integer rank-predicate cases | 4.96890x | 4.06812x |

Every final byte and integer stream matches its predecessor. Typed, natural,
real-column, strict minimum-v4, 180 encoder ROI / 36 flamegraph and 60 predicate
ROI / 12 flamegraph data retain their original source-equivalent probe labels.
They are bound by source identity, not relabeled as fresh final measurements.
The roughly twelvefold CounterID u16 native ROI gain is workload-specific.

The one-million-value trailing-outlier cache raises peak tracked allocation
from 152464 to 1201072 bytes. Nine private short losses were long-checked; six
remain. Final named-candidate and latest-reference losses are separately listed
in the audit and guard JSON files. These are retained tradeoffs, not cleared
regressions. Stream equality alone does not establish timing equivalence.

The raw archive preserves 80640 original unscaled rows at forty labels, with
per-source SHA256 provenance. All seven PR heads pinned at 12:07:05 UTC have
168 common byte cases per operation/tier. Older nine- and twenty-two-head
cohorts remain historical. The branch review records 106 names / 104 distinct
heads and verifies every changed branch source; it does not claim timings for
all 104 branch heads.

| C whole-file shared Huffman modes, 112 cases | Encode | Decode | Size GM / C |
| --- | ---: | ---: | ---: |
| v3 | 2.25080x | 1.70999x | 0.929190 |
| v4 | 1.82551x | 1.61151x | 0.929190 |
| minimum-v4 | 2.66326x | 1.79617x | 0.929190 |

The pinned C source remains `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`,
GCC 14.2.1 Release/O3, profiling off. Three whole-file and two capped runs use
same-process paired batches and actual original byte APIs. Twenty-three final
linked-feature proofs distinguish ordinary NumTraits no-features from C-paired
NumTraits default/std. All 560 actual Rust C-paired stream hashes match the
ordinary executable. C has no OP equivalent. The strict minimum-v4 C side uses
AVX2 because its AVX-512 implementation requires VBMI2. Per-case growth and
equal-or-smaller counts remain in the full C reports; size GM is not a claim
that every case is no larger. Broad 4x and twice-C at the same compression
remain unmet. The future 32-bit modal V14 probe is prepared only and unmeasured.

## Isolated 32-bit modal SIMD extension (2026-12-07 12:53 UTC)

Root remains the finalized Combined13 implementation above. The separate
`probe-modal32-stage-v14` source, SHA256
`241fea183ee7de027daad6475cc2d6debbfcba08cb771a9ed01303c3d81cf1b0`,
has 51 Rust library files and extends the same complete-input staging method to
exact u32 and sign-validated i32 AllValid slices of at least 32768 values. AVX2
uses four eight-lane comparisons and movemask operations per 32 values; AVX-512F
uses four sixteen-lane masks per 64 values. The zero-group and dense-quad paths,
complete histograms, raw-word order and bounds remain. Unsigned i32 and custom
casts keep their original path; u32 requested as signed retains its full range.
The 192/256 sample threshold chooses an implementation, not encoded frequencies.

Initial tests pass 151 std / 148 no_std and four doctests each, with strict
library/test Clippy. `modal32-v14-safety-proof.json` records 54 passing steps:
full ASAN for both features at native v4 and forced v3, 26 native plus 18 forced-
v3 actual focused MSAN tests, 33792 external PH/PHA public-wire comparisons and
Rust 1.91 checks. Eleven type/signedness groups cover full-range u32, positive
and negative i32, prior 16/64-bit routes, validity offset, four block shifts and
both flat settings. Full native MSAN is not claimed. New staging is checked
against the independent u128 symbol/raw-word/count/block-offset oracle.

The initial natural32 / real-column32 / transition32 screens have 1296 / 432 /
720 rows. All paired streams match. Incremental natural u32/i32 GMs against
retained Combined13 are 1.24476/1.24382x v3 and 1.38421/1.38080x native; real
column GMs are 1.51397/1.49107x and 1.87629/1.85615x. Six Hits UInt8 columns are
widened losslessly for the original integer API; these are not C byte-API results.
The later full natural sweep preserves the gains at 1.24367/1.23961x and
1.37936/1.37567x; other widths' incremental GMs range 0.99249–1.00900x.
These are private measurements pending the full audit, not a promotion.

At 12:43:42 UTC, seven PRs and 106 branch names remain, with three new heads:
#112 `95c17eb4`, #111 `af85f23b` and #110 `bc0beedb`. The other four exact heads
are unchanged. `inventory-modal32-current7.json` pins them;
`incoming-prs/modal32-source-provenance.json` verifies all three complete trees
and seven new blobs. The updated public ByteOptions add `sampled_histograms`,
default false, so their default byte histogram is now exact. Separate immutable
`-sampled` benchmark variants explicitly opt into `with_sampled_histograms(true)`
with production library code unchanged. Default and sampling results, actual
sizes and stream hashes remain separate; no speed gain from changing reference
settings is silently counted as a SIMD implementation improvement.

The full nine-label byte comparison and fresh three-label integer, typed,
six-width real/transition, predicate, allocation and selected 32-bit ROI suites
are running. Strict minimum-v4, all eight cohorts' incremental >5% regression
rechecks, 77 linked-feature proofs and selected assembly are queued afterward.
No V14 source is copied into Root. All format changes in V14: **none**.
The finalized Combined13 C results remain current; broad 4x / twice-C goals
remain unmet.

The full V14 study and post audit are now complete
(`modal32-stage-v14-phase-audit.json`). Its 18144 byte rows include three updated
PR defaults and three explicit sampled-histogram variants. Extra / original
integer / natural / typed / real-six-width / transition-six-width / predicate
rows are 396 / 864 / 5184 / 3888 / 1296 / 2160 / 324. Strict minimum-v4 adds
1944 natural and 288 original-integer rows. The audit verifies 77 actual linked
feature chains, selected u32/i32 assembly, 552 allocation records, 180 encoder
ROI observations and 36 flamegraphs. New native CounterID u32/i32 ROI ratios
are 9.6100x/9.6218x versus exact-bound Root, with 8.5285x/8.4244x fewer
instructions. Native first/trailing outlier ratios are 6.1064–8.4107x, with
10.8891–20.7639x fewer instructions. Broad byte GMs against retained Combined13
stay 0.99796–1.00178x.

V14 is **not retained**. All seventeen incremental short losses over 5% received
longer paired timing/counter checks; eight remain. Native i8 uniform16/wide64 at
8192 values stays 0.94311x/0.94875x. V3 real u64 AdvEngineID/SearchEngineID PH
stays 0.95050x/0.93803x. Native real u64/i64 AdvEngineID PH/PHA remains
0.79952–0.85450x. These 64-bit cases execute effectively the same instruction
and branch counts, but suffer roughly four to seven times as many branch
misses. This suggests a code-layout effect, not a proven cause. Large 32-bit
wins do not justify hiding those losses.

Two fresh immutable controls change only inlining attributes: V15
`probe-modal32-outline64-v15`, SHA256
`64f8fd6ddea0224aaf689a4d6e6545842b2d3b1b820ee3a1492a0f764a2fc918`,
adds `inline(never)` to the 64-bit staging entry; V16
`probe-modal32-outline-all-v16`, SHA256
`80ce11b663a4a8dec7ac10332610b02c75c244293e6659d58f0658f7a0d4998a`,
adds it to all three staging entries. Both retain 51 library files. Their tests
and four-label, six-width real-column screen are underway. Neither has a speed
or full-safety claim yet. Root remains finalized Combined13; prepared V14
integration drivers must not be run on the strength of the completed audit.
All format changes in these experiments: **none**.

## Native mask-register assembly investigation (2026-12-07 13:54 UTC)

The V15/V16 outlining controls pass 151/148 tests and strict Clippy, but their
1728-row real-column screen does not remove V14's native 64-bit AdvEngineID
loss. A separate controlled native u64/PH profile excludes fixture setup and
records seven alternating >=300ms ROI pairs plus cycle/branch-miss flamegraphs
(`modal32-adv64-isolation-proof.json`). V14 is 0.84469x in elapsed time,
0.84406x in cycles, 1.00022x in instructions and 0.21777x in branch misses
versus Combined13. The extra misses are in `small_u64::stage`: 76.99% of V14
cycle samples and 88.26% of its branch-miss samples, versus 69.28%/47.23% for
Root. Source annotations show LLVM widening eight byte-sized comparison masks,
shifting lanes and reducing the vector back to a scalar mask.

V17 (`probe-modal32-kmask64-v17`, SHA256
`0ebf09b369d9d76e866f30a442f47e3697e654126ebd870748950b4d57e9fbc4`)
replaces that native mask construction with eight memory comparisons, seven
KUNPCK operations and one KMOVQ. AVX2/scalar paths and staging logic stay the
same. The existing AVX512F/BW/DQ/VL guard protects the new assembly. Its eight
64-byte reads cover exactly one initialized 64-u64 group. The assembly declares
register outputs, read-only memory, no stack access and preserved integer flags.
An independent u128 staging oracle checks every possible exception position.
V17 passes 152/149 tests, strict Clippy, four full ASAN runs, 48 focused MSAN
tests, 33792 external PH/PHA pairs, MSRV checks and actual Rust 1.91 native
oracle executables in both features. Its 1296-row real-column screen restores
native AdvEngineID u64/i64 PH/PHA to 1.07856–1.14286x Root; native real64 GMs
become 1.06884x/1.06811x. All streams match.

The 32-bit and 16-bit extensions use four/two memory comparisons, three/one
KUNPCK operations and one KMOVQ for their 64-value groups. The exact footprints
are 256/128 bytes, within each initialized array. V18 stops at strict Clippy
on a now-unused comparison import; V19 is preserved unbuilt. Fresh V20/V21
labels remove those unused imports without changing the assembly bodies.
V20 passes 153/150 tests; V21 passes 154/151, both with strict Clippy. Their
four-label, 1728-row real-column screen compares Root, V17, V20 and V21.
V20 improves native real32 but brings back a smaller native AdvEngineID loss;
V21 keeps that case positive and improves all three native primitive widths.

Selected V21 (`probe-modal32-kmask-all-v21`) has frozen SHA256
`cae50201b6e73d4f7d8febdf4a92d5a4485596753c72308f3f8cffb61b6b8100`
and 51 library files. Its native u16/i16/u32/i32/u64/i64 real-column screen GMs
against Root are 1.08018/1.08488/2.07040/2.09630/1.05743/1.07613x.
Native AdvEngineID u64/i64 PH/PHA ratios remain 1.06440–1.15945x. All compared
serialized streams match. V21 passes all 66 safety steps: four full ASAN runs,
56 actual focused MSAN tests, 33792 external PH/PHA pairs and Rust 1.91 checks.
Three mask-width oracles also execute successfully per feature on Rust 1.91.
Full native MSAN is not claimed. Source bounds are explicit: sanitizer
instrumentation cannot inspect memory operands inside inline assembly.

At 13:38:28 UTC seven PRs remain and branch names increase to 107. The moved
heads are #112 `633a6b81`, #111 `47c2465c`, #110 `56d60d38`, #1 `6dcefb9e`,
plus develop `9d95660f` and cleanup `9280e200`. Six complete trees and 25 new
blobs are Git-SHA1 verified in `incoming-prs/kmask-source-provenance.json`.
The three PR110/111/112 changes touch only `scripts/vs_c_report.py`: all library
and build-input blobs equal the previously measured heads. The inventory binds
those new heads to original measured default/sampling labels through
`kmask-library-equivalence.json`, with no timing-row relabeling or scaling.
New PR1/develop/cleanup share the same 37-file library and are measured via the
actual PR1 snapshot. `inventory-kmask-current7.json` pins the current comparison.

V21's full four-label byte and three-label integer/typed/natural/real/transition/
predicate/heap study is running, with 240 selected 16/32/64-bit ROI observations
and 48 flamegraphs queued. Strict minimum-v4, all eight cohorts' long regression
rechecks, 85 linked-feature proofs and selected assembly audits follow. The
full natural sweep keeps incremental u32/i32 GMs at 1.24586/1.24324x v3 and
1.38145/1.37230x native; other widths remain near flat. No V21 source has been
copied into Root. All format changes in these mask variants: **none**. Root and
its C results remain finalized Combined13; broad fourfold and twice-C goals
remain unmet.

## Native mask registers and 32-bit modal staging integrated (2026-12-07)

Root normalized library SHA256 is `3446ae6bb8a145ed27eee4cb869ef0ca581065436929a893687b1bedea06748d`. All 51 projected
library files match frozen `probe-modal32-kmask-all-v21`, SHA256
`cae50201b6e73d4f7d8febdf4a92d5a4485596753c72308f3f8cffb61b6b8100`. The final audit is
`target/x86-prs/kmask-final-v21-final-audit.json`.

Exact u32 and sign-validated i32 AllValid inputs of at least 32768 values now
join the retained 16/64-bit modal staging. Four distributed 64-value windows
choose the implementation when one small symbol appears at least 192 times.
Full-input histograms, sign validation, raw-word order and tails remain exact.
Unsigned i32 and custom conversion fallbacks keep their prior handling.

The native 16/32/64-bit stage constructs exception masks in AVX-512 mask
registers: 2/4/8 memory comparisons, 1/3/7 KUNPCK operations and one KMOVQ.
This replaces LLVM byte widening, vector shifts and horizontal mask reduction.
AVX512F/BW/DQ/VL runtime checks guard every entry. Each group reads exactly
128/256/512 initialized bytes; independent every-lane oracles verify bit order.
Assembly is pure/read-only/no-stack and preserves integer flags. Sanitizers
cannot instrument inline-assembly memory operands, so bounds are established
explicitly in the source. The codec unsafe prohibition remains.
All format changes in this phase: **none**.

Actual Root passes 154 std / 151 no_std tests and four doctests each, strict
all-target Clippy both ways, full isolated ASAN both ways, 46 focused native
instrumented-std MSAN tests, Rust 1.91 checks, docs, workspace and formatting.
The identical private source additionally has forced-v3/full-native ASAN,
56 focused MSAN tests, 33792 external PH/PHA pairs, six actual Rust 1.91
mask-oracle executions and 85 linked-feature proofs. No full native MSAN pass
is claimed. Final ordinary/C executables add 23 linked-feature proofs.

| Fresh final comparison to retained Combined13 | x86_v3 | native v4 |
| --- | ---: | ---: |
| Byte prefix encode | 1.00080x | 1.00505x |
| Byte prefix decode | 0.99694x | 0.99867x |
| Byte whole encode | 0.99947x | 1.00430x |
| Byte whole decode | 0.99915x | 1.00171x |
| Original 48 integer encodes | 1.00460x | 1.00002x |
| 18 integer rank-predicate cases | 0.99643x | 1.00833x |

All final byte and integer serialized streams match Combined13. Source-equivalent
private natural u32/i32 geometric means are 1.24586/1.24324x v3 and
1.38145/1.37230x native; real u32/i32 are 1.51189/1.49569x v3 and
2.05853/2.11612x native. Native real u16/i16/u64/i64 are
1.07808/1.07974/1.05820/1.05104x. These rows retain original probe labels.
The 240 ROI records and 48 flamegraphs show, against exact-bound Root,
9.82425x native u32 CounterID and 3.94187x u64 CounterID elapsed speedups,
with instruction-count reductions of 9.95816x and 8.38562x. The u16 CounterID
12.01698x ROI gain mostly predates this phase; it is not an incremental 12x gain.

All twelve private short losses were long-checked. Two remain: v3 AdvEngineID
u64 PH at 0.94962x and i64 PH at 0.94031x Combined13. Earlier retained
regression tradeoffs remain separately documented. Final named-candidate
long checks retain 0 confirmed losses; exact cases and counters are in
`kmask-final-v21-guards.json`. Rare one-million-value outliers still raise peak
tracked allocation from 152464 to 1201072 bytes through the N-byte symbol cache.

The 13:38:28 UTC inventory pins seven open PRs and records 107 branch names.
Six changed trees and 25 new blobs are fully verified. PR110/111/112 changed
only a reporting script; all library/build blobs match the prior measured heads.
Their original default and opt-in sampled-histogram rows remain unscaled and
unrelabeled. Fresh PR1 is measured separately; develop/cleanup share its library.
The final archive has 96768 verbatim rows at 48 labels. Historical closed or
superseded heads remain distinct; timings for every branch are not claimed.
All seven current defaults and three opt-in sampling settings are compared.

| Fresh C whole-file comparison, 112 shared-mode cases | Encode | Decode | Size GM / C |
| --- | ---: | ---: | ---: |
| v3 | 2.25634x | 1.71737x | 0.929190 |
| v4 | 1.84977x | 1.61282x | 0.929190 |
| minimum-v4 | 2.66188x | 1.79213x | 0.929190 |

Pinned C remains `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, GCC 14.2.1
Release/O3 with profiling off. Three whole-file and two capped comparisons use
original byte APIs and paired same-process batches. All 560 actual Rust wire
hashes match ordinary executables. Actual C binary hashes also match the linked
feature proofs. Ordinary NumTraits has no features; C-paired NumTraits uses
default/std through benchmark dependencies. No timing equivalence is inferred.
Strict minimum-v4 C uses AVX2 because its AVX-512 backend requires VBMI2.
C has no OP equivalent. Per-case growth and equal-or-smaller counts remain in
the reports; a size geometric mean does not establish equal compression for
every case. Broad 4x and twice-C at the same compression remain unmet.


## AVX2 follow-up and refreshed upstream inventory (2026-12-07 14:29 UTC)

Root remains finalized `candidate-kmask-all-v21`; the following experiments are
separate. `probe-avx2-pack16-v22`, SHA256
`98f323a2108fdf5aefe5cfecde9439fe64be6aa829c342a298fba94c4d80efff`,
packs two AVX2 u16 compare vectors together, permutes 64-bit groups with D8 and
extracts one ordered 32-bit mask. An independent direct-AVX2 oracle checks each
lane across two full groups and a scalar tail against u128 symbols/raw/counts.
It passes 155 std / 152 no_std tests and strict Clippy. Its full byte sweep is
flat (v3 encode/decode 0.99989/1.00063x; native 0.99997/0.99918x Root), with all
streams equal. Six-width real-column GMs are 1.04205/1.04476x for v3 u16/i16;
two-width natural GMs are 1.00160/1.00121x. Native stays near flat. Controlled
counters, flamegraphs, long checks and source-specific safety remain pending;
these initial measurements do not establish retention. The raw screen archive
has 98784 verbatim rows at 49 labels.

`probe-avx2-rans-noemit-v23`, SHA256
`77f81b7f1946c6d62952188794627f20808e783684329b6e69d5eeadc97f8cab`,
is prepared but unbuilt/unmeasured at this checkpoint. It skips reverse-word
packing and speculative stores for an AVX2 rANS step with zero emitting lanes.
The table, state recurrence, dispatch and output length are unchanged.
All format changes in these two experiments: **none**. Neither is integrated.

A connected GitHub refresh at 14:18:51 UTC finds five open PRs: #112 `45e46547`,
#111 `c238edb2`, #110 `f37ed537`, #92 `f19c7fe8`, #1 `a55d4909`. #100 and
#107 are closed. There are 107 branch names / 105 distinct heads; six branch
heads moved. Six complete trees and 21 new blobs are Git-SHA1 verified in
`incoming-prs/avx2-v22-source-provenance.json`. These include real library
changes, including AVX2 rANS encoding, so new reference binaries and timings
are required. Eighteen default/sampling/non-PR reference builds pass and the
fresh nine-label byte sweep is running. `inventory-avx2-current5.json` pins this
cohort; the finalized V21 seven-PR inventory remains historical at its stated
13:38 timestamp. Three fast sampled-histogram settings stay separate from the
new upstream exact defaults. Original labels/rows remain unscaled.

Current-Root C decoder profiles are queued after the two follow-up screens,
using actual streams checked against `kmask-final-v21-c-whole.json`. The old
`candidate-quad-writer` controlled profile is historical and cannot establish
current Root timing. Broad 4x and twice-C-at-the-same-compression goals remain
active and unmet.

## Five-PR refresh and current C decode profiles complete (2026-12-07)

Root remains finalized `candidate-kmask-all-v21`. The latest pinned reference
audit is `target/x86-prs/avx2-current5-refresh-retained-audit.json`. At 14:18:51
UTC five PRs are open and all six changed branch trees are fully imported with
21 new Git-SHA1-verified blobs. Eighteen fresh reference builds and 18144 actual
byte measurements pass. The archive preserves 116928 unscaled, verbatim rows
at 58 labels; all five default heads and the three separate opt-in sampling
settings have 168 common cases per operation/tier. Twenty-two actual retained/
reference example hardlink and linked-marker feature proofs pass. Reporting
defaults now select this five-PR inventory and retained Root21. Historical
seven-PR final/C results remain at their recorded timestamp.

| Against PR112 45e46547, 168 byte cases | v3 encode | v3 decode | native encode | native decode |
| --- | ---: | ---: | ---: | ---: |
| default | 1.91990x | 1.36991x | 2.18147x | 1.16494x |
| sampled_histograms=true | 1.55758x | 1.39774x | 1.64503x | 1.19249x |

Current Root21 C decoder profiles add 60 actual controlled ROI observations,
16 flamegraphs and two linked-feature proofs. Actual Rust and C input streams
are hash-bound to the final C reports. Native SearchPhrase puts 59.47% of cycle
samples in vector/vector merging and 14.92% in the fused three-leaf merge;
tree parsing is a small fraction. URL similarly puts 57.23% in vector/vector
merging. These are selected caller profiles, not new aggregate C timings.
Existing independent-expand/OR, memory-expand and prefetch experiments remain
historical rejected controls; fresh hotspot evidence alone does not establish
that those old variants should be retained. No format changes. Broad 4x and
twice-C-at-the-same-compression goals remain unmet.
