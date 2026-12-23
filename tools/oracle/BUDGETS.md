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
row uses `@default` in place of a single tree and `null` for the projected
block estimate. It still has a whole-column estimate. If the default produces
identical bytes to a trial it shares that trial's timings.

Each policy minimizes screening latency within its own byte limit.

* `plus_0pct` through `plus_5pct` allow a percentage over the smallest
  observed encoded stream, including the default. Round down to whole bytes.
* `default`, `fast` and `exact` allow the encoded size of that preset.
* `keep_3pct` and `keep_4pct` use the larger of the default's size and
  the percentage limit. This keeps the default eligible even when the
  strict limit would force a slower decode. It can exceed the strict limit.

Screen in batches of at most 96 candidates with eight rounds normalized
to Fast. Retime up to ten nominees per limit together, plus the trees
preferred by each model estimate within that limit. Select from the
measured frontier using the first half of that schedule. Freeze all picks
before a fresh replay with twice as many rounds. Speedup is the median
paired throughput ratio relative to the default over the second half of
replay. An observed slowdown is possible. All candidate timings exclude
encoding and search. The result estimates headroom within the search pool.

## Check the model's ranking

```sh
python3 -B tools/oracle/ranking.py "$run/budgets" --policy keep_3pct --jsonl "$run/ranking.jsonl"
python3 -B tools/oracle/ranking.py "$run/budgets" --model column --jsonl "$run/column-ranking.jsonl"
```

Use budget reports from a single backend and build. The default policy is
`keep_3pct`. Both comparisons use the same fixed trees under the byte limit
and exclude the segmented default, which has no single-tree projection.
Each comparison uses the first half of the selection schedule to pick the
fastest measured tree. It scores that tree and the model pick on the same
held-out second half.

* `--model projected` (the default) picks by the estimate for one representative block.
* `--model column` picks by the sum of the estimates for the actual encoded blocks.
  This requires fresh budget reports with `column_ns`.

With `--summary`, the report pools columns into one Markdown table.
The CI job adds both tables to the PR comment.

A positive throughput difference favors the timing-based pick. A negative
one means it lost on confirmation. The model picks from every screened
tree, but the pairwise and error columns cover only the nominees. The later winner-only replay cannot
score every model pick, so it is excluded from this comparison.

Pairwise accuracy counts correctly ordered pairs after removing prediction
ties and measured differences below 2%. Median absolute relative error
scales the representative block estimate by the number of blocks, including
a fractional tail. The column estimate already includes the final block
at its actual length. Pairwise accuracy and the penalty for picking the
wrong winner can differ substantially. Only shortlisted trees were timed
together. This does not quantify the effect
of pruning or generalization to new columns.

## Stored results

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

## Judge the size-budgeted encoder

`SizeBudget` (`XSmall`, `Small`, `Regular`, `Fast`) admits 1%, 5%, 20% or 50% over the
smallest container its own candidates reach, within the base options' bitmap family, and picks
the candidate the cost model expects to decode fastest. Judge each mode within its family:
its decode time relative to the fastest measured stream of the same family at the same byte
limit, its size relative to the smallest stream the oracle observes and to the smallest stream
the family's presets build, and its encode time relative to the family's base preset.

```sh
target/release/pivco-oracle "$input" --measure --mode ph --presets --size-budgets --aa -o "$runs/col-ph.jsonl"
python3 -B tools/oracle/census.py "$runs"
```

`--size-budgets` encodes each mode with `compress_bytes_budgeted_into` from `ByteOptions::ph()`
or `ByteOptions::pha()`, following `--mode`, and models the measured backend. A mode row
carries `tier_pct` and every preset and mode row carries `encode_ns`, the faster of two
whole-column encodes. Modes get their own timing slots and never enter the pool, so the floor
and the picks are the same as without them. The mode table's "x vs pool best" is the median
per-round speed of the mode over the fastest pool stream within its tier of the pool floor;
"encoder limit" checks the tier against the smallest preset stream instead. `census.py`
groups the modes by family and tier.
