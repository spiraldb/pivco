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

```sh
cargo run --release -p pivco-oracle -- .bench-data/bytes/hits.AdvEngineID.u8 --measure
```

[`tools/oracle/README.md`](tools/oracle/README.md) covers the binary's options, its JSON Lines
output, and the Python driver for cached searches, batch comparisons and replayable targets.

### Tree oracle in a pull request

Add the `bench/oracle` label to a same-repository PR to run `.github/workflows/oracle.yml` on
an Intel AVX-512 and a Graviton NEON host. For each bitmap family (ph and pha) and block size
(16 and 32 KiB) it searches, refines and replays trees for six real columns with the PR's build
(`tools/oracle/ci.sh`), then posts one comment with a table per family, block size and host.
Each row compares the fastest measured stream within a byte limit to the default encoder of the
same family: total bytes, decode geomean and the worst column. Per-column results and replay
data are Actions artifacts. The comment updates on each later push while the label stays.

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

## GPU benchmarks

Metal and CUDA report latency per operation to CodSpeed in walltime mode.
Both use the fixtures and statistics in `gpu-support/`. They decode the same
64 MiB five-symbol column with a fixed tree over 21 rounds after three warmups.
Use plain `cargo bench` for custom columns. Both backends encode those with
32 KiB blocks and four blocks per segment. Compare
`decode_metal_resident` with `decode_cuda_general` and `decode_cuda_specialized`
for device time. Each sample averages eight decodes measured with GPU timestamps
or CUDA events. Output checks and readback are outside the timer.

For wall time from serialized bytes to a caller buffer, compare
`decode_cpu_macos` with `decode_metal_fresh_copy`. The `decode_metal_fresh`
and `decode_metal_reuse` paths return shared output. The separate
`decode_cpu_macos_preparsed` case reuses a workspace and excludes parsing.
The standard input has just one split. `decode_metal_staged` measures GPU
time for the same values encoded with four nested splits to catch regressions
in staged execution and window merges. Compare it only with its own history.

The Metal job runs on relevant PRs and pushes to `develop` when macOS exposes
a device. Forks keep the Actions summary only. Check the device name, SIMD
status and timing spread in the summary before interpreting changes on a
virtual GPU.

For CUDA, add `bench/gpu` to a same-repository PR. The G5 job runs when the
label is added and on every later CodSpeed run for the PR while the label remains.
Adding the label to an existing PR starts a workflow run of its own, so those results
reach CodSpeed separately from that commit's CPU results. Later pushes upload both from one run.
It also reports `copy_cuda` per 256 MiB copy. CUDA correctness tests run
independently of the label. To refresh the CUDA baseline, dispatch
**Codspeed Benchmarking** on `develop` with `cuda_only` checked.

See [Metal](pivco-metal/README.md#measure-throughput-and-noise) and
[CUDA](pivco-cuda/README.md) for local commands and timing details.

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

Set `PIVCO_BENCH_INPUTS=all` on the **run** command to include all 44 real inputs.
To reproduce the CI selection, set `PIVCO_BENCH_CI=1` on the **build** command and list
again. Rebuild with the variable unset to restore the full local suite.

## Kernel matrix

`benches/kernels.rs` times one decode op per cell, so a kernel change shows in its own cell on
every CodSpeed leg. Each cell forces a tree with `PivcoTree::from_bytes`, encodes a seeded
synthetic stream with `EncodedBytes::encode_with_tree`, and times
`BytesView::decode_into_with_workspace` on the pre-parsed view with a warm workspace. Vector
children that should cost as little as possible are leaf pairs whose second symbol never occurs, so
each decodes as one fill. Setup checks the round trip, that no block is stored raw, each block's
root bitmap marker, that every fill child is a lone all-zero marker, and that the cost model puts
the cell's op in every block's decode plan on AVX-512, AVX2 and NEON (on AVX2 and NEON,
`fused4/32k` decodes as a four-bit flat unpack and a two-vector merge instead; the model sees only
bit density, so the `masked` cells check their leaf-pair op). The AdvEngineID
cells use a burst and gap generator fitted to the real column, shared with the encode matrix in
`benches/common/mod.rs`, so their row order matches as well as their density. Streams are 8 blocks
of 32 KiB unless the table says otherwise. The cells run in every CI
build; CodSpeed names them `kernels[<op>/<variant>]` (`kernels_avx512[...]` and
`kernels_neon[...]` on the walltime legs).

```bash
cargo bench --bench kernels -- 'flat/v'
PIVCO_KERNEL_SHARES=1 cargo bench --bench kernels -- --test
cargo codspeed run -m walltime --bench kernels 'two-vector'
```

`PIVCO_KERNEL_SHARES=1` prints the cost model's share of each cell's op on AVX-512, AVX2 and NEON
(`pivco::cost::Model`). Only the op's presence is asserted, not its share, so a refit of the rates
cannot break the benchmark.

The model counts a fill child as almost free, but `memset` is not. Measured by subtraction on
AVX-512, the merge is about 60% of the two-vector cells and 70% of `one-vector/dense`, and rANS is
about 77% of `rans/p03`; the rest is the fill or the leaf-pair merge. rANS is about 75% of
`rans/one-vector` (against `one-vector/zero`, the same stream with a raw bitmap), and `memset` is
about 99% of `fill/32k`. Block setup is under 1% of `pair/raw` and `one-vector/zero`, so their
merges carry nearly all of the time, but only about 20% of it is above the cost of writing the
output with `memset`. In simulation `memset` counts one instruction per byte, so the merge is about
half of the two-vector cells: a merge change shows there at about half its size. `two-vector/4m`
takes about 15 ms in simulation, above the 1 ms budget for new benchmarks, because a cell beyond L2
cannot be smaller.

`bytes_decode[silesia.dickens/pha]` detects a change to the two-vector merge better than
`two-vector/32k`: the merge is 71% of its instructions against 51% of the cell's (`memset` of the
fill children is most of the rest). Read `fill/32k` beside the cell as the baseline to subtract,
and do not let the cell replace that end-to-end case.

### Reading the kernel cells

Simulation charges about 0.8 ns per instruction and about 51 ns per L1 data miss, so on a cell that
streams its output most of the simulated time is the miss charge, which no kernel change moves. A
kernel change of x% shows in simulation at about x% times the cell's instruction share below: a
10% faster `unpack_flat_d4_avx2` reads as about 1.6% on `flat/h4`. Simulation is the only leg that
runs on every pull request, so judge a kernel change on the walltime legs: give the pull request
the `bench/codspeed` label (a change under `src/` alone runs simulation only). Walltime also moves
with no code change. The bands below are the range of the median over 8 CI runs of unchanged cell
code; a move inside its band is noise. Instruction shares are from callgrind with cache simulation
on the AVX2 build (cold iteration, as CodSpeed measures). `one-vector/sparse`, `one-vector/zero` and
the rANS cells had independent rows in those runs, and `flat/tails` is new, so their bands are
provisional; a dash means not measured.

| Cell | Instructions in simulation | AVX-512 band | NEON band |
|---|---|---|---|
| `two-vector/32k` | 50% (merge 26%) | 4.6% | 1.5% |
| `two-vector/4m` | 52% | - | under 4% |
| `one-vector/dense` | 56% | 1.7% or less | under 4% |
| `one-vector/sparse` | 25% | 1.7% or less | under 4% |
| `one-vector/zero` | 44% | 1.7% or less | under 4% |
| `pair/raw` | 22% | 1.7% or less | under 4% |
| `fused4/32k` | 33% | 1.7% or less | under 4% |
| `fused3/stacked` | - | - | - |
| `rans/p03` | 36% (rANS 21%) | 1.7% or less | under 4% |
| `rans/one-vector` | 48% | - | under 4% |
| `masked/repeat`, `masked/zeros` | - | - | - |
| `fill/32k` | 50% | 1.7% or less | under 4% |
| `flat/h2` | 22% | 7.1% | under 4% |
| `flat/h3` ... `flat/h7` | 26%, 16%, 31%, 33%, 43% | 3.0 to 4.4% | under 4% |
| `flat/v3` | 11% | 5.1% | 5.3% |
| `flat/v4` | 10% | 6.7% | 8.1% |
| `flat/v5` | 17% | 7.0% | under 4% |
| `flat/v6` | 20% | 4.4% | under 4% |
| `flat/v7` | 43% | 8.6% | under 4% |
| `flat/tails` | 89% | - | - |
| `node/small` | 90% | 4.0% | under 4% |

| Cell | Op | Reason |
|---|---|---|
| `two-vector/32k` | Two-vector root merge | Largest decode op; Dickens/pha spreads it over nodes of every size on a fitted tree |
| `two-vector/4m` | Same, 128 x 32 KiB | Only cell beyond L2, for prefetch and store changes; every end-to-end case is 512 KiB or less |
| `one-vector/dense` | Constant 0x2c beside a 50% vector | AVX2 non-zero and NEON dense kernels |
| `one-vector/sparse` | Constant 0 beside a 0.9% vector in AdvEngineID-shaped bursts | AVX2 and NEON sparse merges, below both gates; no end-to-end case isolates them. Their skip branch depends on row order: independent rows of the same density cost 22% more instructions on AVX2 |
| `one-vector/zero` | Constant 0 beside AdvEngineID's bursts, 3% | AVX2 zero-constant kernel and NEON sparse merge between its gates; forced-tree twin of ph-d3 AdvEngineID, so an encoder change cannot remove this coverage |
| `pair/raw` | Leaf-pair merge of a raw bitmap, 49% minority | `merge_cst_cst`; forced-tree twin of IsRefresh/ph, so an encoder change cannot remove this coverage |
| `fused4/32k` | Fused four-bit root merge | AVX-512 `merge_flat4`; H4 unpack, two-vector merge and H2 on AVX2 and NEON |
| `fused3/stacked` | Flat3 left child beside a raw node over a flat and another node, 50% then 25% and 25% | Two stacked raw two-vector merges under a Flat3 sibling: the tree shape the AVX-512 fused three-stream root merge targets (`merge_stacked`). About 2,900 block roots of the 28 real inputs have it (Dickens, x-ray, XML, samba, mozilla, URL and cat-wiki under fast, exact and auto presets), sending 41 to 62% of rows right. AVX2 and NEON decode it as an H3 unpack and two two-vector merges |
| `rans/p03` | rANS root bitmap of AdvEngineID's bursts, 3% | AdvEngineID's rows under the cheapest consumer, a leaf pair |
| `rans/one-vector` | rANS root bitmap under a zero-constant one-vector merge, AdvEngineID's bursts | AdvEngineID's root; forced-tree twin of AdvEngineID/pha, so an encoder change cannot remove this coverage |
| `masked/repeat` | Masked root bitmap whose other bytes repeat, runs of 51 rows, under a leaf pair | The byte-repeat expansion: `VPERMB` on AVX-512, a shuffle per 16 bytes on AVX2 and NEON. The leaf-pair merge is most of the cell, so compare it with `pair/raw` |
| `masked/zeros` | Masked root bitmap whose other bytes are zero, noisy bursts | The fill expansion, a separate kernel on AVX-512 (`VPEXPANDB`) and a separate variant on AVX2 and NEON |
| `fill/32k` | All-zero root bitmap, each block one fill | `memset` of a constant block on CounterID's tree; forced-tree twin of CounterID/pha, so an encoder change cannot remove this coverage |
| `flat/h2` ... `flat/h7` | Horizontal flat root | One hand-written kernel per width on AVX2 and NEON; no end-to-end case has a flat tile above 11% |
| `flat/v3` ... `flat/v7` | Vertical flat root | One NEON lookup class per width; v6 and v3 are the largest tiles in real trees |
| `flat/tails` | 16 horizontal flats of depth 2 to 4 beside one leaf, about 32 rows each, 32 x 1 KiB | Scalar flat codes and the scalar tails of the AVX2 and NEON unpackers, which only short tiles reach: about a quarter of the cell's instructions on AVX2 (14% of real log_apache ph decode at 1 KiB, up to 17% of 1 KiB streams in the cost model), with the small merges most of the rest. AVX-512 unpacks short tiles with masks instead. Block setup runs per 1 KiB block but stays a small part of the cell |
| `node/small` | 127 internal nodes, 16 x 4 KiB | Per-node parse, dispatch and short tails; guards short nodes against merge changes that pay only on long ones |

Left out: variants that run the same kernel as a kept cell in the same time (merge orientation and
density, other nested merges, the two-vector merge and Fused4 at 16 KiB, rANS at other densities: the
rANS decoders are branch-free on every target), vertical depth 2 (never written), Flat8 copy and map
(container decode stores those blocks raw), sparse bitmaps (under 0.5% of decode), and raw bitmaps
(no decode work).

## Encode matrix

`benches/encode_kernels.rs` times one encode stage per cell, so a change to an encode kernel shows
in its own cell on every CodSpeed leg. Each cell calls one public entry point:
`pivco::accumulate_histogram`, `ByteEncoder::fit_tree`, `pivco::compress_bytes_into`,
`PivcoTree::from_histogram_with_options` on a fixed histogram, or `ByteEncoder::encode_block` under
a tree forced with `PivcoTree::from_bytes`. Inputs are generated in process with the generators
and tree builders of the kernel matrix (`benches/common/mod.rs`), shaped after the real column
each cell names, and copied to a page-aligned buffer so their placement cannot move the timing. The
fit cells use real histograms instead (the first 512 KiB of `silesia.dickens`, `silesia.mozilla`,
`silesia.nci` and `hits.URL`, exact; and the sampled histograms that `ByteOptions::fast()` with pha
fits on that Dickens prefix and on `ref.calgary_pic`), because a synthetic histogram reaches a
different mix of fit functions. They fit with pha on and the 32 KiB block length, without layout
choice. Setup checks the histogram against a scalar count, that every block decodes back with its expected root
marker and that the container keeps the forced tree, that a fitted tree is a complete code within
`MAX_CODE_LEN` (a joint fit must differ from the plain fit, an alphabetic one must keep byte
order, a Fast fit on a majority symbol must be `fit/joint-fast-wide`), that `plan/segments` stores
every block raw under one tree, and that each input takes the path the cell is named for. The
`encode_block` cells run
their timed body once during setup, so simulation's single measured iteration does not pay for the
first growth of the output buffers. CodSpeed names the cells
`encode_kernels[<stage>/<variant>]` (`encode_kernels_avx512[...]` and `encode_kernels_neon[...]` on
the walltime legs).

```bash
cargo bench --bench encode_kernels -- 'hist/'
cargo bench --bench encode_kernels -- --test
cargo codspeed run -m walltime --bench encode_kernels 'split/'
```

The real shares below come from per-function profiles of every end-to-end encode case and of 28
real inputs under seven presets at 32 KiB and four at 1 KiB blocks, on AVX-512 and on AVX2. Each
cell is sized to stay under 1 ms per iteration in simulation. Several cells are
composites: the `encode_block` cells also run the checked symbol map (and zero the body buffer),
so a change to the kernel they target shows diluted, and a change to the checked map shows in all
of them. NEON was not profiled; the cells that claim a NEON kernel of their own do so from the
source.

### Reading the encode cells

The simulation charge per L1 miss (see [Reading the kernel cells](#reading-the-kernel-cells))
dilutes the streaming encode cells as it does the decode cells, and it is per byte, so a smaller
input does not help. Judge histogram, partition and packing changes on the walltime legs. The tree
fits touch little memory and are mostly instructions, so read them in simulation, which is steady
on unchanged code; on AVX-512 walltime `fit/joint-fast` has moved 10% with no change. Instruction shares are from callgrind on the AVX2 build (cold iteration).
The bands are the range of the median over CI runs of unchanged cell code, only two or three per
cell so far, so they are provisional; a dash means not measured.

| Cell | Instructions in simulation | AVX-512 band | NEON band |
|---|---|---|---|
| `hist/dense` | 76% | under 1% | - |
| `hist/skewed` | 34% | - | - |
| `hist/short` | 82% | - | - |
| `hist/bool` | 14% | 2% | 5% |
| `hist/runs` | 14% | - | - |
| `hist/sampled` | 44% | 7.7% | - |
| `plan/segments` | 68% | - | - |
| `fit/huffman` | 68% | under 1% | - |
| `fit/joint-fast` | 82% | 10.5% | 0.1% |
| `fit/joint-fast-wide` | 90% | 5.1% | - |
| `fit/joint-exact` | 87% | under 1% | - |
| `fit/joint-exact-wide` | 88% | - | - |
| `fit/alphabetic` | 92% | - | - |
| `split/root` | 54% | - | - |
| `split/two-vector` | 47% | - | - |
| `split/one-vector` | 37% | - | - |
| `node/small` | 89% | - | - |
| `pack/v6` | 29% | - | - |
| `pack/tails` | 91% | - | - |
| `rans/p03` | 34% (rANS and table choice 20%) | 5.8% | - |

`hist/bool` was bimodal on walltime (medians 22% apart across runs of one binary) while its input
sat wherever the allocator put it; with the page-aligned input, six local runs agree within 0.3%.
`fit/joint-fast` and `fit/joint-fast-wide` changed histogram in this revision, and `hist/skewed`
now runs the dominant-byte kernel on x86, so their bands predate the change. Code placement alone also moves cells: a change that only
shifted unchanged functions by 176 bytes moved `node/small` 11% and the joint Fast fits 5 to 7% on
local AVX-512 walltime, consistently across six alternating pairs.

| Cell | Input | Reason |
|---|---|---|
| `hist/dense` | 256 KiB Dickens-shaped text | Exact histogram above 8 KiB, the largest encode stage (19% of real encode time on average, up to 77%); about half of Dickens/pha encode, mixed with fit and split there |
| `hist/skewed` | 256 KiB AdvEngineID-shaped bursts, 3% exceptions to one byte | The histogram of skewed columns is data dependent (0.03 to 0.30 ns/B on real columns before the dominant-byte kernel). x86, AVX2 and AVX-512 alike, counts only the exceptions to a dominant byte when they are under 1/16 (`accumulate_dominant`), and this is that kernel's cell. NEON's scalar histogram coalesces constant 256-byte blocks, and only 7% of those are constant here (9% in real AdvEngineID), so on NEON the cell mostly runs the plain count; `hist/runs` is the coalescer's cell |
| `hist/short` | 32 pieces of 4 KiB text | The separate path for inputs of 256 B to 8 KiB, which dominates 1 KiB-block encode (up to 75%); no end-to-end case encodes 1 KiB blocks |
| `hist/bool` | 512 KiB IsRefresh-shaped 0/1 | Boolean path, a kernel of its own on AVX2 and NEON; IsRefresh/ph mixes it with the leaf-pair partition |
| `hist/runs` | 512 KiB CounterID-shaped constant | AVX-512 constant-suffix shortcut and the coalescer's best case on every target; small and may be noisy |
| `hist/sampled` | 256 KiB text, `fit_tree` with ph options | Sampled histogram and unseen-symbol search (`find_first_unseen`), used by fast presets (up to 71%); text has bytes rare enough for the sample to miss. The plain Huffman fit is the rest |
| `plan/segments` | 64 KiB uniform bytes, ph, 1 KiB blocks, 4-block segments | Per-segment coded and entropy bit estimates on a 256-symbol histogram, the worst case of the entropy loop (text has 60 to 90 symbols), plus the short histogram (up to 66%, 24% on average at 1 KiB). Every block is stored raw under one tree, so the cell neither encodes a block nor fits or switches a segment tree |
| `fit/huffman` | mozilla histogram, plain | The fit of ph and pha, and the only cell for it (up to 17%) |
| `fit/joint-fast` | Dickens histogram as a fast preset samples it, Fast | Joint length and shape fit, the largest stage of fast presets (25% on average, up to 58%); no end-to-end case encodes with a fast preset. The sampled histogram takes the 8-slot skeleton, as `fast()` does on the 512 KiB prefix; the exact one also runs the 16-slot fallback, three times the cost |
| `fit/joint-fast-wide` | `ref.calgary_pic` histogram as a fast preset samples it (159 symbols, one 87%), Fast | A majority symbol runs the majority skeleton and its cost rows instead of the text skeletons. Inputs of 512 KiB or less whose sample holds more than 64 symbols and a majority (`hits.Robotness`) get a plain fit instead, so this shape reaches the joint fit through a sparse sample or above 512 KiB |
| `fit/joint-exact` | Dickens histogram, Exact | Joint slot DP; 30% of mixed bytes pha-exact encode, mixed with histogram and split there |
| `fit/joint-exact-wide` | URL histogram, Exact | 145 symbols reach the packed SIMD slot DP (128 or more), which the text histogram does not |
| `fit/alphabetic` | NCI histogram, order-preserving | Length-limited alphabetic DP, the largest stage of every op preset (36% on average at 32 KiB, up to 90%); Dickens runs the same functions but takes 2.5 ms in simulation |
| `split/root` | All-256 tree, 37.5% of rows right, 4 x 32 KiB | Fused symbol map and root partition (`mapped_partition`, `partition_mapped_avx2`; the map and partition kernels on NEON). On x86 the symbol map never runs alone, so this is its cell |
| `split/two-vector` | Four balanced levels, uniform rows, 2 x 32 KiB | Inner partition that keeps both sides, the largest per-block encode kernel on AVX2 (16% on average) |
| `split/one-vector` | Spine keeping 80% per level, 2 x 32 KiB | Inner partition that keeps one side: 7 to 8% on average on AVX2, and a NEON kernel of its own |
| `node/small` | 128 leaves under one leaf, 8 x 4 KiB | Per-node setup, short partitions, bitmap policy and emit; encode twin of `kernels[node/small]`, on the first half of its input |
| `pack/v6` | Vertical depth-6 root, uniform codes, 4 x 32 KiB | Vertical tile packing; one generic source serves every depth, so one depth stands for all |
| `pack/tails` | 16 horizontal flats of depth 2 to 4 beside one leaf, about 32 rows each, 32 x 1 KiB | Scalar flat packer and the scalar tails of the SIMD packers, which only short tiles reach (12% of real log_apache ph encode at 1 KiB, `pack_flat_tail_raw` up to 10%); 30% of the cell's instructions, the small partitions most of the rest. Encode twin of `kernels[flat/tails]`, same input |
| `rans/p03` | Leaf pair, AdvEngineID bursts, pha | rANS bitmap coding and static table choice (7% of every 32 KiB pha preset, up to 49%); AdvEngineID/pha mixes it with the histogram |

Streams are 8 blocks of 32 KiB unless the table says otherwise. `hist/runs` and
`fit/joint-exact-wide` cover the least real time and are the first to drop if the matrix must
shrink.

Left out: layout choice (never above 0.6% of encode); the three-symbol spine, the two-leaf
partition and the fused flat-root encoders in the form production runs, which only the trusted
path of a full encode reaches (CounterID/pha and IsRefresh/ph already spend a third or more there;
`encode_block` runs the checked instantiation); the
partition that keeps neither side, static table selection alone, sparse bitmaps and container
serialization (each under 1% on average); rANS at other densities (same kernel, same time); the
horizontal flat packers at full tiles (all under 7% combined; the AVX-512 depth-4 packer averages
0.3%, at most 7.2%), and other vertical depths (one source serves them all); the 16-slot Fast
skeleton fallback (8.6% of fast-pha encode of Dickens at 8 MiB, 3.9% of xml at 512 KiB); the joint
`Auto` effort (the Fast and Exact kernels); planning on text (the histogram dominates it); and
segment tree switching (no cell plans an input with two regimes).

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
| `c_bytes_encode`, `c_bytes_decode` | `pivcohuf_compress_cfg` / `pivcohuf_decompress` on the same input |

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
a change of at least 5% in the same direction. This is a repeatability check.
The cutoff comes from runs whose head and base had the same codec code: a different
code layout alone moved whole rows by up to 3.7% in five of six pairs on the CI hosts.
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
| `jpeg.*` (2) | AC run/size symbols and DC categories from the Huffman scan of `ref.cat-image.jpg`, excluding amplitude bits |
| `png.*` (2) | Filtered RGBA bytes from the Logos and console_error_panic_hook images after inflating IDAT and removing row filter selectors |
| `zstd.*` (12) | Literal bytes and literal length, match length and offset codes from a level 3 parse of Silesia Dickens, Mozilla and XML, excluding extra bits |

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

## Entropy streams

To compare Rust and C on just the 16 extracted streams, run

```bash
scripts/fetch-bench-data.sh
PIVCO_BENCH_INPUTS=entropy PIVCO_BENCH_MAX_BYTES=0 \
  cargo run --release -p pivco-bench --example vs_c > entropy.tsv
python3 scripts/vs_c_report.py entropy.tsv
```

The fetch step needs Python 3.11 or newer and a C compiler. It builds Zstd 1.6.0 in a
temporary directory and verifies each extracted stream against a pinned SHA-256 digest.
Subsequent runs reuse the verified inputs. All format-specific work happens before timing.
Each symbol occupies one input byte. Sizes cover the Pivco containers for these streams
and exclude the side information needed to reconstruct the original files.

The report groups PHA results by format. Throughput in decimal MB/s uses total input bytes
divided by the sum of the per-stream median times. Size change compares total Rust bytes
with total C bytes. Negative values mean Rust used less space.

## Comparing with C in a pull request

Add the `bench/vs-c` label to a pull request to run `.github/workflows/bench-vs-c.yml`. It times
`pivco` and C on every input, whole, on AVX-512, AVX2 and NEON hosts, and updates the reports on
each later push while the label stays. Each column is `pivco` ÷ C: compression ratio (above 1 is
better), encode time and decode time (below 1 is faster). The comment opens with geometric means
per mode, then a table of PHA entropy streams by format, and highlights the cases furthest behind
C. The breakdown separates byte columns, entropy streams, and text and binary inputs. Follow the
**All cases** link for the per-input tables, which are in the run's step summaries. The same job
measures the base branch on the same host, in six pairs of processes that alternate with the PR's
as in `bench/all`, and reports the median paired change in separate columns. Remove the label to
stop the runs.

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

[`.github/workflows/codspeed.yml`](.github/workflows/codspeed.yml) runs two kinds of CPU job. It also
calls the Metal and opt-in CUDA jobs described under [GPU benchmarks](#gpu-benchmarks), so a push
uploads its CPU, Metal and, on a labelled pull request, CUDA results from one workflow run.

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

Simulation excludes system-call time and measures one cold iteration. CI measures the 75 Rust
workloads listed in [AGENTS.md](AGENTS.md): 29 end-to-end cases, 26 decode kernel cells and 20
encode kernel cells. Use the same cases in simulation and on each metal host so architecture-specific regressions remain visible.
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
