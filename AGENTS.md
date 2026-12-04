# Benchmark changes

CodSpeed tracks 22 Rust cases per runner. Before adding one, identify the regression it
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
| IsRefresh, encode and decode | ph | Two-symbol flag |
| AdvEngineID, encode and decode | pha | Skewed enum |
| CounterID, encode and decode | pha | Near-constant sorted column |

Keep existing benchmark names when the workload stays the same so CodSpeed can compare its
history. Put full mode and corpus sweeps in local runs. Use the `bench/vs-c` PR label for
comparisons with the C reference. See [BENCHMARKING.md](BENCHMARKING.md#local-codspeed-cli)
for commands to list, filter, and run cases.
