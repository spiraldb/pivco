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

## Check the model's ranking

```sh
python3 -B tools/oracle/ranking.py "$run/budgets" --policy keep_3pct --csv "$run/ranking.csv"
```

Use a single backend and build. For each column the report filters the
jointly timed nominees to the actual byte limit, excluding the segmented
default because it has no single-tree cost. It compares two ways to pick
a tree from that same pool.

* Pick the lowest model estimate for a representative block.
* Pick the lowest measured screening time.

Evaluate both on the untouched second half of the selection schedule.
A positive throughput difference favors the timing-based pick. A negative
one means it lost on confirmation. The later winner-only replay cannot
score every model pick, so it is excluded from this comparison.

Pairwise accuracy counts correctly ordered pairs after removing prediction
ties and measured differences below 2%. Median absolute relative error
scales the representative block estimate by the number of blocks, including
a fractional tail. This approximates column time. Pairwise accuracy and
the penalty for picking the wrong winner can differ substantially. Only
shortlisted trees were timed together. This does not quantify the effect
of pruning or generalization to new columns.

## Stored results

Each JSON file includes input, build and host identities, screening results,
nominee timings, policy limits, choices and replay. Use a fresh output
directory after changing kernels. Memory scales with the number of
compressed streams in a batch or the joint nominee schedule.

## On-demand CI report

Add the `bench/oracle` label to a same-repository PR. Intel AVX-512 and
Graviton NEON each search six real columns using 16 KiB PHA blocks. The
jobs combine ordered search candidates with both arms of the short
refinement experiment. The workflow publishes per-column CSVs, trial
histories and budget replays, then updates one PR comment.

The comparison is between trees on the same build. It measures the
remaining opportunity for tree selection. A larger gap can mean the
default encoder is worse. Use paired revision benchmarks to evaluate a
production change. The percentage for total bytes weights by encoded
bytes, while decode geomean and worst case treat each column equally.

To reproduce after fetching benchmark data, run
`bash tools/oracle/ci.sh neon /tmp/new-oracle-results` on ARM, or substitute
`avx512` or `avx2` on a compatible x86 host. Choose a new directory.

## Judge the size-budgeted encoder

`SizeBudget` (`XSmall`, `Small`, `Regular`, `Fast`) admits 1%, 5%, 20% or
50% over the smallest container its own candidates reach, and picks the
candidate the cost model expects to decode fastest. Judge each mode against
these limits: its decode time relative to the oracle's measured best at the
same byte limit, its size relative to the smallest stream the oracle
observes, and its encode time relative to the default. Its model regret is
its decode time relative to the measured fastest of its own candidates
within the limit; regret that grows points at the cost model (#271), and a
gap to the oracle that grows points at the candidate set.
