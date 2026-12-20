# Evaluate size limits against the current encoder

Start from a directory of oracle pins, or supply the `trials/` directory
from a refinement experiment to include every measured proposal.

```sh
input=.bench-data/bytes/hits.Robotness.u8
run=$(mktemp -d)
python3 -B tools/oracle/oracle.py search "$input" --pin "$run/pins"
python3 -B tools/oracle/budgets.py "$input" --against "$run/pins" --out "$run/budgets"
```

The driver checks the input digest and configuration, then remeasures the
trees on the current build. It includes Fast and Exact with one tree and
the default encoder with segment selection enabled. All three use the
requested block size and bitmap mode. The binary's `--include-default`
row uses `@default` in place of a single tree and `null` in place of a model
estimate. If the default produces identical bytes to a trial it shares
that trial's timings.

Each policy minimizes screening latency within its own byte limit.

* `plus_0pct` through `plus_5pct` allow a percentage over the smallest
  observed encoded stream, including the default. Round down to whole bytes.
* `default`, `fast` and `exact` allow the encoded size of that preset.
* `keep_3pct` and `keep_4pct` use the larger of the default's size and
  the percentage limit. This keeps the default eligible even when the
  strict limit would force a slower decode. It can exceed the strict limit.

Screen in batches of at most 96 candidates with eight rounds normalized
to Fast. Retime up to ten nominees per limit together and select from the
measured frontier using the first half of that schedule. Freeze all picks
before a fresh replay with twice as many rounds. Speedup is the median
paired throughput ratio relative to the default over the second half of
replay. An observed slowdown is possible. All candidate timings exclude
encoding and search. The result estimates headroom within the search pool.

Each JSON file includes input, build and host identities, screening results,
nominee timings, policy limits, choices and replay. Use a fresh output
directory after changing kernels. Memory scales with the number of
compressed streams in a batch or the joint nominee schedule.

## On-demand CI report

Add the `bench/oracle` label to a same-repository PR. Intel AVX-512 and
Graviton NEON each search six real columns for ph and pha at 16 and 32 KiB
blocks, one job per family and block size. The jobs combine ordered search
candidates with both arms of the short refinement experiment. The workflow
publishes per-column JSON Lines, trial histories and budget replays, then
updates one PR comment with a table per family, block size and host.

The comparison is between trees on the same build. It measures the
remaining opportunity for tree selection. A larger gap can mean the
default encoder is worse. Use paired revision benchmarks to evaluate a
production change. The percentage for total bytes weights by encoded
bytes, while decode geomean and worst case treat each column equally.

To reproduce after fetching benchmark data, run
`bash tools/oracle/ci.sh neon /tmp/new-oracle-results 16384 pha` on ARM, or
substitute `avx512` or `avx2` on a compatible x86 host, `32768` for the block
size and `ph` for the family. Choose a new directory.
