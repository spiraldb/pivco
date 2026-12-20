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

CodSpeed tracks 29 Rust cases per runner. Before adding one, identify the regression it
would catch and which existing case comes closest. For decode, point access, and predicates,
compare the actual encoded streams. Two encoder options can produce the same reader workload.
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

Keep existing benchmark names when the workload stays the same so CodSpeed can compare its
history. Put full mode and corpus sweeps in local runs. Use the `bench/vs-c` PR label for
comparisons with the C reference, and the `bench/all` PR label for end-to-end Rust sweeps
covering byte block sizes (`bytes-1024`, `bytes-16k`, `bytes-32k`, `bytes-bool`). See [BENCHMARKING.md](BENCHMARKING.md#local-codspeed-cli) for commands to list,
filter, and run cases.
