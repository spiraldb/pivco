# Pull requests

Keep pull requests small and single-purpose (one optimization or feature per PR). Never commit
local benchmark logs, JSON/CSV dumps, flamegraphs, or scratch harnesses.

GitHub copies the PR description into the squash-merge commit message. Keep descriptions to a
short `## Summary` describing only what the PR changes:

- Do not reference draft or source PRs (`Extracted from #...`, `Split out of #...`).
- Do not list excluded changes, LOC counts, or `## Verification` command/test-count checklists.

# Benchmark changes

CodSpeed tracks 29 Rust cases per runner. Before adding one, identify the regression it
would catch and which existing case comes closest. For decode, point access, and predicates,
compare the actual encoded streams. Two encoder options can produce the same reader workload.
Keep separate encode measurements when the cost of building those streams matters.

| CI workload | Modes | What it covers |
| --- | --- | --- |
| Mixed bytes, encode | pha, op-ph, op-pha, pha-plain | Segment transitions, ordered trees, and plain (non-joint) tree construction |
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
