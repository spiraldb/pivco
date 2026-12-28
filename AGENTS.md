# Pull requests

Keep pull requests small and single-purpose (one optimization or feature per PR). Never commit
local benchmark logs, JSON/CSV dumps, flamegraphs, or scratch harnesses.

GitHub copies the PR description into the squash-merge commit message. Keep descriptions to a
short `## Summary` describing only what the PR changes:

- Do not reference draft or source PRs (`Extracted from #...`, `Split out of #...`).
- Do not list excluded changes, LOC counts, or `## Verification` command/test-count checklists.

# Judging tree choice and kernels

- A kernel changes speed only: identical encoded bytes and decoded values. Kernels every tree
  passes through (histograms, rANS, partitions) are judged on throughput.
- A fast path for one tree shape needs evidence that real data uses the shape: the
  [tree oracle](tools/oracle/README.md) must show the shape in the fastest measured trees for
  real columns.
- An encoder preset is judged by its decode gap to the fastest measured tree of its own bitmap
  family (ph or pha) at the same encoded size, and by its encode time. The fastest measured
  tree is the best of the oracle's pool, not a proven optimum.
- The cost model is judged by how well it orders trees against measured decode times on
  held-out rounds.
- Add the `bench/oracle` label to a PR that changes tree choice or the cost model; see
  [BENCHMARKING.md](BENCHMARKING.md#tree-oracle-in-a-pull-request).

# Lint exceptions

These rules cover everything except the benchmarks (`benches/` and `pivco-bench/`), which may use
file-wide `#![allow(...)]`. Fix the code first. If a lint has to be silenced:

- Use `#[expect(...)]`, never `#[allow(...)]`: an exception that is no longer needed then fails the
  build. `clippy::allow_attributes` denies `allow`.
- Put it on the smallest item or statement that triggers the lint, never on a whole file or module
  (`#![expect(...)]`, or an attribute on a `mod`). CI rejects the `#![...]` form.
- Give a `reason` unless the lint name says it all, as with `clippy::too_many_arguments`.
- If the lint fires only in some builds, use `#[cfg_attr(<cfg>, expect(...))]` with that `cfg`. If
  it depends on the Rust version, restructure the code: `expect` fails where the lint is silent.
- Exceptions for the whole crate go in `[lints]` in `Cargo.toml`, and those for tests in
  `clippy.toml`.

# Miri tests

Nightly Miri runs `tests::simd` and every test with `miri` in its name, with AVX2 enabled. It is
thousands of times slower than native code, so these tests take their sizes from `tests::sizes`:
the full sweep natively, a few sizes under Miri. A change that adds or alters `unsafe` code needs
one of them to enter each new loop and tail and to land on its bounds checks. For a test elsewhere,
add `_miri` to its name.

# Golden files

`tests/golden/` holds encoded containers that every reader must decode (see
`tests/golden/README.md`). Until the crate leaves `-unstable` and the owner freezes a format
version, they are snapshots, not a freeze:

- If a golden test fails, decide first whether your change is meant to change the wire format.
  If not, fix the change, never the files.
- If it is, regenerate the files in the same pull request with
  `RUSTFLAGS="--cfg pivco_bless" PIVCO_BLESS=force cargo test --lib --features std golden::bless -- --ignored`,
  and say in the description that the wire format changed.
- Never set a version's `frozen` entry or edit its checksums; freezing is the owner's call.

# Benchmark changes

CodSpeed tracks 75 Rust cases per runner: 29 end-to-end cases, 26 decode kernel cells
(`benches/kernels.rs`) and 20 encode kernel cells (`benches/encode_kernels.rs`), listed below.
Before adding one, identify the regression it would catch and which existing case comes closest.
For decode, point access, and predicates, compare the actual encoded streams. Two encoder options can produce the same reader workload.
Keep separate encode measurements when the cost of building those streams matters.

| CI workload | Modes | What it covers |
| --- | --- | --- |
| Mixed bytes, encode | pha, op-ph, op-pha, pha-exact | Segment transitions, ordered trees, and exact tree construction |
| Mixed bytes, decode | op-pha | Full ordered adaptive decode across a segment transition |
| Mixed bytes, equality and scattered get | ph, op-pha for each | Querying raw and adaptive tree layouts |
| Mixed bytes, range | op-ph, op-pha | Ordered range predicates with both bitmap policies |
| Mozilla, encode and decode | ph | Executable with a broad alphabet |
| Mozilla, encode only | pha-auto | Automatic tree selection |
| Dickens, encode and decode | pha | Prose |
| Dickens, pre-parsed decode | horizontal, vertical | Same PHA tree and 32 KiB blocks, isolates flat tile decoding from automatic layout selection |
| URL and Dickens, pre-parsed decode | pha-fast, 16 and 32 KiB | Single and two-level root merges on automatically selected flat layouts |
| IsRefresh, encode and decode | ph | Two-symbol flag |
| AdvEngineID, encode and decode | pha | Skewed enum |
| AdvEngineID, pre-parsed decode | ph-d3 | 32 KiB blocks, sparse constant merges and a flat subtree |
| CounterID, encode and decode | pha | Near-constant sorted column |
| Kernel matrix, pre-parsed decode | 26 forced-tree cells, `kernels[<op>/<variant>]` | One decode op per cell (two-vector, one-vector, leaf pair, Fused4, rANS, masked bitmaps, fill, flat and vertical tiles, short tiles, small nodes) on synthetic streams |
| Encode matrix | 20 cells, `encode_kernels[<stage>/<variant>]` | One encode stage per cell (histogram paths, segment planning, tree fits, root and inner partitions, small nodes, flat tile packing, rANS) on synthetic inputs and real histograms |

A kernel cell forces its tree, so the encoder cannot move it, and one op carries most of its
decode time. Add one only for a decode kernel that no cell or end-to-end case runs on some target.
An op that an end-to-end case covers may also get a forced-tree cell, so encoder changes cannot
remove its coverage.
Another density or block size of a kernel that already has a cell is a local run;
[BENCHMARKING.md](BENCHMARKING.md#kernel-matrix) lists each cell's reason and the patterns left out.

Encode cells are judged the same way. An encode cell calls one public encode entry point (a
histogram, a tree fit from a fixed histogram, or `ByteEncoder::encode_block` under a forced tree),
so one stage carries most of its time. Add one only for an encode stage or kernel that carries real
encode time on some target and that no cell isolates;
[BENCHMARKING.md](BENCHMARKING.md#encode-matrix) lists each cell's reason and the patterns left out.

Use micro benchmarks for kernels and macro benchmarks for common workloads. A change to a decode or
encode kernel is judged by its `kernels[...]` or `encode_kernels[...]` cells on the walltime legs,
so give its pull request the `bench/codspeed` label: the cell for the op or stage it changes must
move by more than its noise band, and the others must not move beyond theirs. Simulation shows a
kernel change diluted by each cell's memory traffic, except in the tree-fit cells, which are mostly
instructions and are best read there; BENCHMARKING.md lists the bands and the dilution per cell for
[decode](BENCHMARKING.md#reading-the-kernel-cells) and
[encode](BENCHMARKING.md#reading-the-encode-cells). The end-to-end cases, `bench/all` and
`bench/vs-c` guard common real workloads: use them for encoder, format and preset changes, and to
check that a kernel gain survives on real data. Do not add an end-to-end case to show a kernel
change; add or adjust a kernel cell and name the regression it catches.

Keep existing benchmark names when the workload stays the same so CodSpeed can compare its
history. Put full mode and corpus sweeps in local runs. Use the `bench/vs-c` PR label for
comparisons with the C reference, and the `bench/all` PR label for end-to-end Rust sweeps
covering byte block sizes (`bytes-1024`, `bytes-16k`, `bytes-32k`, `bytes-bool`). See [BENCHMARKING.md](BENCHMARKING.md#local-codspeed-cli) for commands to list,
filter, and run cases.
