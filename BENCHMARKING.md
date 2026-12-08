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

## Attribution

Adapted from the Vortex
[benchmarking guide](https://github.com/vortex-data/vortex/blob/develop/docs/developer-guide/benchmarking.md),
Copyright the Vortex contributors, licensed under
[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), by way of the
[FastLanes](https://github.com/spiraldb/fastlanes/blob/develop/BENCHMARKING.md) guide. Changes:
kept the microbenchmark and CodSpeed sections, added the walltime jobs, and replaced the examples
with `pivco` ones.

## Locally measured x86 integration (2026-12-08)

The [new fresh-develop report](benchmarks/x86-2026-12-08/README.md) rebases onto
`ee4b849` (#126), preserves its iterative parser/raw-copy path, and adds a measured
native AVX-512 canonical-table parser. The final isolated 20-case screen improves
native decode 1.0125x; AVX2 remains neutral after excluding its experimental histogram.
Full 168-case-per-operation comparisons with fresh develop, 112 paired C cases per
tier, controlled counters, six cycle profiles and every remaining loss are included.
Six capped/native ASAN configurations and std/no-std checks pass. The 22 CodSpeed
cases and names are unchanged.

### December 7 measurements (historical)

The [remaining-decode follow-up](benchmarks/x86-2026-12-07/decode-burndown/README.md) records the
rebase onto `03b1a9f` (#122), the actual Milan/Sapphire losses, and 17 additional local prototypes.
None established a broad enough local improvement to enter production. Actual-CPU experiments
failed before starting jobs and were retried; no new CPU results are claimed.

The prior comparison measured develop `c8a7e3ec09277fcf6c44c6405cc2a7258852455b`
(#121); benchmark-only develop `03b1a9f` had identical library source. The [fresh-develop follow-up](benchmarks/x86-2026-12-07/loss-burndown/README.md)
records the new AVX2 register DP, isolated component measurements, counters, six
flamegraphs and the full local corpus results. Across 168 cases per operation,
encode/decode speedups over that base are 1.4894x/1.2132x for v3 and
1.6268x/1.1121x for native v4. Longer runs confirm 39 of 42 regression flags;
those cases remain visible alongside the averages.

Against pinned C, the local 112-case sweeps leave one encode / zero decode losses
on v3 and two encode / fourteen decode losses on native v4. These are Granite
Rapids observations; Milan/Sapphire Rapids CI is separate evidence. V44 is the
measured x86 source. Checkout V49 changes only the target-gated NEON unseen-symbol
scanner to preserve its exact early-stop prefix; all 336 corpus streams match V44
in the follow-up smoke check. Native ARM unit and ASAN CI subsequently passed; the
follow-up bundle preserves its earlier capture state.

### Earlier V35 measurements

The V35 measurement below used develop `20f63c1dc7fdc3f57972eeccbed5a88f039e9560`
(including the integer cache/options and AVX2 merges). The measured source is
`candidate-current-final-v35`, library SHA256
`432de08d5a47885263f04d4b0f856670e1d2236646c21bf878258b79ad9dfc14`.
The committed [evidence directory](benchmarks/x86-2026-12-07) contains the raw
samples, every per-case comparison, counter observations, 20 flamegraphs,
regression checks, source hashes and linked-feature proofs. This is a local
Granite Rapids result, not a claim about all x86 processors or CI runners.

Speedup below means baseline time / candidate time: larger is faster. Whole
inputs, 28 files, six modes, two operations and two ISA tiers yield 4,032
ordinary observations (three alternating samples per version). Each tier has
168 input/mode cases per operation. CPU 4 is pinned, argv[0] is fixed, each
sample targets 20 ms, and heavy work runs sequentially. Results use medians
per case and geometric means across paired cases. PH/PHA use each source's
actual defaults, including exact histograms (`sampled_histograms=false`).

| Baseline and scope | v3 encode | v3 decode | native v4 encode | native v4 decode |
| --- | ---: | ---: | ---: | ---: |
| develop `20f63c1`, 168 cases/operation | 1.4754x | 1.2141x | 1.6260x | 1.1148x |
| PR115 `c16fc048`, 52 shared cases/operation | 1.2122x | 1.3159x | 1.3167x | 1.1330x |
| PR116 `7b24ca9b`, 52 shared cases/operation | 1.1294x | 1.4262x | 1.2044x | 1.1197x |
| PR112 `6aabc76b`, 52 shared cases/operation | 1.2181x | 1.4289x | 1.3211x | 1.1235x |
| PR117 `43cf86ca`, 52 shared cases/operation | 1.2157x | 1.4335x | 1.3198x | 1.1295x |
| PR118 `da2ae661`, 52 shared cases/operation | 1.2223x | 1.4281x | 1.3219x | 1.1266x |

The five pinned PR-head comparisons (captured before the latest merges) use 13 selected files and the four shared Huffman
modes; they are not full-corpus six-mode results. Branch discovery found 112
names / 110 distinct heads, but timing every head is not claimed. The exact
fetched PR SHAs are in [inventory.json](benchmarks/x86-2026-12-07/inventory.json).
PR112 moved between API discovery and fetch; both observations are retained.
The raw archive has 11,808 rows at ten immutable labels, including earlier
candidates as separately named controls. All 168 V35 corpus streams per tier
match V34 in size and hash after the latest rebase.

### Why the retained components are present

| Component | Purpose and evidence | Limits and tradeoffs |
| --- | --- | --- |
| AVX2 merge pipeline, BMI2 three-leaf reconstruction, vertical flat kernels and popcounts | Reduce merge/plan overhead; whole-input URL PH decode is 1.62x faster than develop, with 1.63x fewer cycles and 1.73x fewer instructions. SAO PH is 1.44x faster with 1.46x fewer cycles. Independent scalar/lane, count, tail and malformed-input oracles cover the kernels. | BMI2 has a CPU policy; optional instructions stay behind feature checks. The gains include tree/layout and caller changes, so they are not an isolated gain from one intrinsic. |
| Native partitioning, CSA histograms and direct PH header writes | Reduce full-input counting, rank mapping and repeated metadata work. Native Dickens PH encode is 1.36x develop in the controlled region; SAO Auto is 1.39x. | These are full entry-point results. Exact default histogram counting remains a major encode cost. |
| Triangular joint DP, shared precomputation, single-lambda Fast path, radix Huffman and MaybeUninit InlineVec | Remove repeated tree-builder work and scratch initialization. Native SAO Exact encode is 1.49x develop with 1.21x fewer instructions; HTML Exact is 1.75x with 1.47x fewer instructions. | Exact mode still loses on several other text inputs. Unsafe initialized-prefix operations require the included differential tests and sanitizer checks. |
| Bucket sorting | Use insertion sort through 24 keys and standard unstable sort above that threshold. The isolated 13-file/four-mode/five-repeat screen improves native encoding 1.0206x; SAO Auto 1.0816x and X-ray Auto 1.0892x, with identical streams. | v3 is effectively flat (1.0016x). A more complex custom radix implementation did not beat the standard sort and is excluded. |
| Grouped identity Flat8 shortcut | Avoid solving a wide, near-uniform alphabet when the existing modeled budget permits identity Flat8. Native synthetic alphabets of 240/250 symbols improve Auto encode 2.01/2.12x and decode 1.75/1.79x at equal sizes. | Synthetic streams can differ in metadata. Natural-file comparisons are effectively flat and byte-identical. Exact effort and bounded alphabets retain missing-symbol guards; the modeled budget is not a universal bound on actual container growth. |
| Compact runtime trees, canonical nibble serialization, RawQuad and reusable decode/predicate plans | Reduce metadata, node walks and intermediate materialization. Canonical parsing, raw-only unused-tree validation, tree queries and malformed buffers have dedicated tests. The full sweep measures the combined effect. | These are a coupled codec architecture, not individually isolated wins in the final sweep. Wire compatibility changes and ordered-decode losses are explicit below. |
| Integer staged symbols, packed predicates and AVX-512 mask-register exception discovery | Keep exact histograms/raw order while avoiding repeated conversion and byte-mask widening. Earlier isolated u32/i32 natural-column screens improved encode about 1.24x v3 and 1.38x native; lane oracles check 16/32/64-bit mask order. The AVX2 u16 pack/permute/movemask extension has its own every-lane/tail oracle. | These integer measurements precede the final rebase and retain their original labels in the historical component archive. Modal staging can allocate an N-byte symbol cache: one million rare-outlier values raised tracked peak allocation from 152,464 to 1,201,072 bytes. Inline assembly memory operands are not sanitizer-instrumented; complete-group bounds are checked in code. |
| Portable and NEON implementations | Keep the shared extended layouts usable outside x86 and provide scalar references for differential tests. AArch64 cross-check passes. | This host supplies no ARM runtime or performance evidence; the large NEON diff is support for the retained architecture. |
| Byte Shallow D0–D3/TreeCache, integer joint-effort/cached-tree APIs and sampling options | Preserve the new develop APIs while using the retained writer. Cache equality, unseen-symbol fallback, nullable integer cache drift/sign validation and tree/header roundtrips pass; randomized byte options now include all Shallow depths and both histogram settings. | Cache reuse is caller-controlled. New API availability is compatibility work, not an isolated speedup claim. |

The [historical component archive](benchmarks/x86-2026-12-07/historical-component-evidence.json.gz)
contains original labels, component comparisons and known losses; its results
must not be relabeled as final-source timings. The current bucket-sort and Flat8
screens are archived separately. No-op shuffle barriers and alternate AVX2
shuffle constructions failed to provide a useful broad gain and are excluded.

### Counters, assembly and flamegraphs

Ten selected cases have five alternating controlled measurements of at least
250 ms per version: 100 counter observations. Fixture construction and warmup
precede `READY`; perf enables at `go` and disables at `DONE`. Each version also
has a cycle profile of at least 1.5 seconds, giving 20 flamegraphs. Counters are
normalized by actual iteration counts. These profiles compare actual candidate
and baseline streams, which may differ.

The final URL PH v3 profile spends 66.82% of cycle samples in vector/vector
merging and 17.65% in vertical flat merging; develop spends 69.59% in its
vector/vector merge and 10.87% in plan execution. Native SAO Auto spends 30.81%
in histogram counting and 6.03% in the joint solver, versus develop's 27.23% and
13.42%. These are sample shares, not directly comparable absolute cycle counts.
Actual counter ratios are in
[counters-summary.json](benchmarks/x86-2026-12-07/counters-summary.json).

Native integer exception masks use 2/4/8 memory comparisons, 1/3/7 KUNPCK
operations and one KMOVQ for 16/32/64-bit stages. Runtime F/BW/DQ/VL checks guard
entry; groups cover exactly 128/256/512 initialized bytes and tails stay scalar.
Every-lane independent oracles establish bit order. The v3 u16 path packs two
comparison vectors, permutes 64-bit groups with D8 and takes one movemask.

### Comparison with pinned C

C is pinned at `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, GCC 14.2.1,
Release/O3, `PIVCO_PROF=OFF`. Five alternating paired 15 ms batches cover whole
files in the four shared Huffman modes: 112 cases per tier. C has no OP mode.
v3 selects C AVX2 and disables Rust/runtime libc AVX-512; native v4 selects C's
Granite Rapids/Sapphire Rapids AVX-512 backend and uses optional host extensions.
Native results therefore do not establish performance on minimum-feature v4.

| Scope | v3 encode | v3 decode | native encode | native decode | Size GM / C |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 112 cases | 1.8369x | 1.6889x | 1.4905x | 1.5755x | 0.93002 |
| Text and binary, 88 cases | 1.4472x | 1.4906x | 1.3890x | 1.3410x | 0.99507 |

Targeted C comparisons: v3 URL PH decode is 1.691x C and SAO PH is 1.430x C;
URL/SAO Exact decode is 1.111/1.144x C. Native SAO/HTML/X-ray Exact encode is
1.512/1.782/1.611x C. Native SAO Auto encode remains only 1.063x C. Some native
Auto/Exact decode cases remain slower than C, including URL Exact at 0.911x.
The broad twice-C-at-equal-compression target is unmet.

Sizes include each implementation's actual container. Only 39/112 candidate
cases are equal or smaller than C; the largest growth is 1.6782%. A favorable
size geometric mean does not imply equal compression for every input. All 224
C-paired Rust streams match ordinary binaries in size and hash. Twenty actual
linked-example/library/dependency marker proofs confirm features: ordinary
NumTraits has no features, C-paired NumTraits has default/std. Encoded identity
does not imply timing equivalence between these feature configurations.

### Confirmed regressions and compatibility

All 42 short-screen losses over 5% against develop were rerun with five
alternating whole-input measurements targeting at least 150 ms. Forty remain
over 5%. See every input, mode, size, hash and timing in
[regressions.json](benchmarks/x86-2026-12-07/regressions.json).
The worst is v3 JPEG Auto decode at 0.660x develop. V3 Title Exact encode is
0.669x; native Title/URL Exact encode is 0.732/0.782x. Several native ordered
readers remain around 0.84–0.95x; the AdvEngineID PH and OP-PH losses occur even
with identical encoded bytes. Different trees explain different workloads but
do not excuse a regression. The combined architecture is retained for its
aggregate and targeted gains, not because every case improves.

The 24-byte develop header is preserved. Canonical-nibble trees, RawQuad and
hybrid vertical flat payloads are retained wire extensions. In particular,
version 1 and the feature word do not distinguish the flat layouts from older
natural packing. A coordinated writer/reader update is required; this is not a
wire-compatible drop-in optimization. [FORMAT.md](FORMAT.md) specifies the
layout and writer policy. Default PH/PHA Fast planning, 128 KiB segment targets
and raw-block thresholds can also change chosen streams.

### Local correctness and reproduction

The final V35 source passes 165 std / 162 no_std unit tests, four property tests and
four doctests in each configuration; a separate nullable integer cache
regression passes std/no_std and ASAN; all-target strict Clippy both ways;
full ASAN std/no_std; Rust 1.91 std/no_std checks; capped-v3 release unit tests;
strict docs; viewer check; and AArch64 cross-compilation. The four randomized
properties also pass with 2,000 requested cases, including Shallow and sampled
histogram options. This is not a final-source full MSAN or ARM runtime claim.
`src/codec` retains `forbid(unsafe_code)`.

Fetch the data with `scripts/fetch-bench-data.sh`. Install Rust 1.100.0 and cache
dependencies with `cargo fetch` before using the offline snapshot builds.
Fetch the inventory SHAs (including GitHub pull refs) into the local object
store. For a fresh measurement, choose a new label/result rather than replacing
an old snapshot. For example:

```bash
python3 scripts/compare-open-prs.py prepare --label candidate-review \
  --baseline 20f63c1dc7fdc3f57972eeccbed5a88f039e9560
python3 scripts/compare-open-prs.py build \
  --versions candidate-review base-20f63c1d
PIVCO_BENCH_MAX_BYTES=0 python3 scripts/compare-open-prs.py bench \
  --versions base-20f63c1d candidate-review --suite all \
  --ms 20 --repeats 3 --result review-whole
python3 scripts/summarize-x86-prs.py --candidate candidate-review \
  --baselines base-20f63c1d --inventory inventory.json --result review-whole
python3 scripts/compare-c-baseline.py --versions candidate-review \
  --max-bytes 0 --samples 5 --ms 15 --result review-c-whole
```

The C benchmark requires CMake and GCC/G++ 14; override compiler paths with
`--cc` and `--cxx`. The C source pin is checked before building. The ordinary
harness checks immutable source hashes and records roundtripped stream hashes.
Compressed raw observations and readable per-case summaries are committed with
the evidence; binaries and downloaded input corpora remain local.

Earlier V34 measurements remain in `frozen-v34.json.gz` with their original
source labels and baseline. The current two short V35-vs-V34 encode losses were
also checked with five alternating >=150 ms runs: AdvEngineID PH is 1.009x and
MobilePhoneModel PH is 1.013x V34, clearing both flags. The historical control is
not substituted for current develop. The archived `profile_roi.rs` is the actual
READY/go/DONE/exit harness used for the counter measurements; fixtures and warmup
are outside that region. Ordinary and C-paired raw observations are both included.
