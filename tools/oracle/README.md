<!--
SPDX-License-Identifier: CC-BY-4.0
SPDX-FileCopyrightText: Copyright the Vortex contributors
-->

# Offline tree oracle

For one raw byte column, run the standalone binary from the repository root.

```sh
cargo run --release -p pivco-oracle -- .bench-data/bytes/hits.AdvEngineID.u8 --measure
target/release/pivco-oracle --help
```

The [binary guide](../../BENCHMARKING.md#limited-tree-oracle) explains what the
oracle is for and covers search, timing and JSON Lines output. The optional Python driver builds this same binary.

How much faster could a column decode with a different tree and the same byte
budget? Use `search` to nominate trees, `check` to test a planner against those
trees, and `refresh` to challenge them after changing kernels. A target is one
serialized tree for a named input, block size, mode, backend and budget. The
winning tree can change with the build and machine.

The driver uses Python 3.9+ and Cargo. Run from the repository root with a
nonempty raw byte column or a directory of columns. Use `--backend neon` on
ARM, or `--backend avx512` or `--backend avx2` on a compatible x86 machine.
Choose a separate target directory for each configuration. Keep benchmark
artifacts outside the source tree or in the ignored `.bench-data/oracle`.

```sh
tool=tools/oracle/oracle.py
input=.bench-data/bytes/silesia.dickens
pins=.bench-data/oracle/pins
python3 "$tool" search "$input" --backend neon --block 16384 --block 32768 --pin "$pins/a"
python3 -B tools/oracle/report.py "$pins/a" --csv .bench-data/oracle/gaps.csv
python3 -B tools/oracle/report.py "$pins/a" --column silesia.dickens

# After a planner or decoder change, remeasure the old trees on the new build.
python3 "$tool" check "$input" --backend neon --block 16384 --block 32768 --against "$pins/a"

# Challenge the old trees, keeping the originals for comparison.
python3 "$tool" refresh "$input" --backend neon --block 16384 --block 32768 \
    --against "$pins/a" --pin "$pins/b"
python3 -B tools/oracle/report.py "$pins/b" --budget plus_100bp
```

Each invocation prints its report directory. Run `report.py` on that directory
for fresh comparisons. Running it on a pin directory summarizes its original
measurements. To rank repeated wins, pass a matching independent check
directory with `python3 -B tools/oracle/report.py "$pins/a" --replay "$check_dir"`.
The summary includes all eligible replay results. The shortlist ranks the
smaller gain from the two runs and requires a positive result in both.
It rejects checks from a different build or CPU. This is a screening
criterion and does not establish statistical significance.

To check a single column from a large sweep, supply just its file
and block size. The driver matches the filename, input SHA-256, block size,
mode and backend. A wire-format change that makes a saved tree unreadable
requires a fresh search.

## Compare encoder policies

`--presets` times segmented encoder policies in the same schedule as the
single-tree candidates and adds per-operation model shares to every row:

```sh
cargo build --release -p pivco-oracle
taskset -c 2,3 target/release/pivco-oracle "$col" --backend avx512 --block 32768 \
    --measure --presets ph,pha,fast,fast-pha,pha-exact,xsmall,small,regular,budget-fast \
    --aa --trees trees.jsonl \
    --rounds 24 -o out.jsonl
```

The second table gives the fastest stream within +1%, +5%, +20% and +50% of
the smallest timed stream, and each policy's `gap`: how much faster the
fastest stream no larger than the policy decodes. A gap of 1.00 means the
policy already matches the oracle at its own size; values just below 1.00
are noise, since the pick uses the screening rounds. Speeds are paired with
`pha` within each round, which cancels drift that a whole round shares. To
time a new encoder mode, add it to `PRESETS` in `src/measure.rs`.

`xsmall`, `small`, `regular` and `budget-fast` are the `SizeBudget` modes
(+1%, +5%, +20%, +50%; `fast` stays `ByteOptions::fast()`), encoded with
`compress_bytes_budgeted_into` from `pha` at the measured block size, modeled
for the `--backend` being timed. Their rows carry `tier_pct`, and a third
table gives each mode's `x vs oracle`: its paired speed over the fastest timed
stream within its own tier of the floor (below 1 means slower), and whether
the mode itself is within that limit. The oracle floor can be smaller than
the encoder's own smallest container, so a mode can be out of limit.

Each timed sample decodes a stream at least `--min-sample-ms` long (default
2 ms) and at least about 512 KB of output; the batch is sized per stream from
one warm pass and saved as `batch` in every row. A sample of one or two short
decodes right after a different stream times cold, order-dependent state, so
small fast columns gave different answers under different `--schedule` seeds.
`--min-sample-ms 0` restores the fixed output batch.

`--aa` also times a separately allocated copy of the reference stream (`pha`,
else `default`, else `exact`) as an `@aa` row with `aa_of` naming the
reference. It is never picked and does not set the floor. The last stdout
line, `A/A pha vs copy R rounds Q1..Q3 batch MIN..MAX`, gives its paired
ratio on the report rounds and the quartiles of the per-round ratios: the
run's own noise floor. A single-column difference smaller than about twice
that run's A/A deviation is unproven.

Name each output `<column>-<block>-<backend>.jsonl` and summarize a directory
of them with `python3 -B tools/oracle/census.py <dir>`. It prints the A/A
noise over the runs that have one, geometric means of size, throughput and
speedup over `pha` per budget and policy, each mode's geomean and worst
`x vs oracle` with the count of columns in limit, both of the pool floor and
of the encoder floor (the smallest policy row, which a mode can reach), and
the mean and time-weighted `ops` and `steps` shares of each budget's pick.

* The `ops` and `steps` shares come from the cost model with its current,
  unrefit rates, not from a profile. Use them to rank layouts, and refit the
  rates against `times_ns` before trusting absolute numbers.
* The fastest stream is the best of the timed pool, so it is a lower bound
  on what a better search could reach.

## Refit the cost model

`refit.py` reads the same directory and answers whether a change to
`src/cost/rates.rs` would make the model pick faster streams:

```sh
python3 -B tools/oracle/refit.py runs-a --validate runs-b --json /tmp/refit.json
```

For each block size and backend it fits one non-negative scale per op group
(measured ns per modelled ns: `TwoVectors`, `OneVector`, `Fused4`, `Rans`,
`Node`, `Copy`, `Map`, `Pair`, `H2-6`, `H7+`, `Htail`, `V`, `other`) and two
traffic terms for inputs over 1 MiB, ns per stored byte and per output byte,
minimizing the relative error on the screening rounds. The traffic terms have
no counterpart in `rates.rs` yet, which only charges L1 spills. `refit` scores
each column with coefficients fitted on the other columns. `within` fits the
same terms with a free level per column, so it fits only the order of one
column's streams, which is all a pick uses. `--validate` also scores the fit on
another run, ideally with a different `--schedule` seed.

It prints the relative error on the report rounds, the coefficients with
their range over the leave-one-column-out fits, and the regret per tier: the
paired speed of each model's pick within the tier's limit over the fastest
screened stream in it (1.000 when it picks the same stream). `largest`, the
largest stream in the tier, is the control: a model that does no better than
it adds nothing beyond size. Then the five worst `unrefit` picks, with the op
group that dominates the fastest stream and the pick: test cases for the
encoder.

* Only coefficients marked `stable` (leave-one-column-out range within 25%)
  are candidates for `rates.rs`.
* A lower error does not mean better picks: most of the error is the level of
  a column, which no pick depends on. Change `rates.rs` only if `refit` or
  `within` regret beats `unrefit` by more than the difference between two runs
  of `unrefit` itself, on several tiers and in both runs.
* The pool comes from the model's own frontier search, so regret is a lower
  bound on the model's ranking loss.

## Measured Pareto frontier

[Compare size policies with the default encoder](BUDGETS.md).

Each new search, check and refresh report stores a `frontier` of tree hex
strings in increasing size order. Look them up in `measurements` for encoded
bytes, raw timings and the held-out decode result. A point survives only if
its screening time improves on every smaller point. Equal-size ties prefer
the fastest screening time, then the lexicographically first tree.
Confirmation times never affect membership.

The frontier covers the measured candidates for that run. Noise, sampling
and kernel changes can move it. Checks replay both the saved frontier and
the frozen budget targets. Refresh also competes them against fresh trees.
Older pins without a frontier still replay their targets.

## What is optimal?

* For a fixed symbol order, the solver searches every binary split up to
  depth 11, singleton leaves, horizontal flats at depths 2–8 and vertical
  flats at depths 2–7. Each interval and remaining depth retains the complete
  nondominated frontier of unpadded block bytes and modeled decode time.
  Backpointers reconstruct a tree for each retained cost pair. Equal-cost
  trees can share one representative.
* The additive objective uses one histogram projected onto a representative
  block, including adaptive bitmap estimates for PHA. Cross-node fusion
  is excluded during pruning. Tree
  storage, final padding, fallback and per-block variation are resolved by
  measurement. The solver does not enumerate every permutation or prove the
  fastest tree for a CPU.
* By default the orders are frequency, Exact and natural. Use
  `--orders frequency,exact,fast,natural` to include Fast. Use
  `--variants full,horizontal` to add searches excluding vertical
  flats. These affect candidate generation only. All
  trees run through the same real decoder.
* The model cache records each frontier in `cache/<search_key>/frontier.jsonl`
  under `--store` (default `.bench-data/oracle`), one JSON object per tree:
  `order`, `layout`, additive `bytes` and `decode_ns`, normal `model_bytes`
  and `model_decode_ns`, and `tree` hex. Times in this file are projections
  per block.

## Measuring and pinning

The default is PHA, 16 KiB blocks, one tree across the whole column. Use
`--mode ph` to disable adaptive bitmaps. The driver samples up to 32 new trees
across frontiers, including endpoints and successively bisecting gaps.
`--limit 0` times all distinct representatives. Memory must accommodate all
their encoded streams. The worker adds current Fast and Exact plus any pinned
trees, deduplicates tree bytes, round-trips every stream, and checks that
replaying each preset reproduces its original bytes.

The clock covers checked whole-column `decompress_bytes_into` with an existing
output buffer. It excludes tree search and compression. Each pair of rounds
shuffles then reverses the candidate order. Use a multiple of four rounds
so both halves contain complete pairs. By default the first eight rounds
select the lowest median latency under each cap. The remaining eight report
the median paired ratio of preset time to target time. Positive percentages
mean the target decoded faster. Negative results are retained. Use
`--rounds 32` or more and an independent `check` before acting on close calls.

* `fast` and `exact` use each preset's actual container size. In a check,
  a target which now exceeds that size is marked over budget.
* `plus_0bp`, `plus_25bp`, `plus_50bp`, `plus_100bp`, `plus_200bp` and
  `plus_500bp` allow 0%, 0.25%, 0.5%, 1%, 2% and 5% over the smallest
  measured stream. `speed` admits every measured size. Check replays the
  saved trees and flags any that exceed their original caps. The Fast and
  Exact comparisons also check against current preset sizes. Refresh computes new caps.
* The report includes raw whole-column nanoseconds, tree hex, serialized
  lengths, search identity and both preset comparisons. The CSV links each
  comparison to its target tree. Summaries exclude over-budget replays.
  The column view prints a hash of the entire tree followed by its top three
  levels. Parentheses show splits, H and V show flat widths, and hexadecimal
  bytes show leaves. Two shapes can have different symbol orders.
  Geometric means weight each column and block size equally. Size deltas
  use sums of serialized bytes.

## When kernels change

The search key covers the input and benchmark configuration, CPU, compiler,
worker binary, Rust sources, driver, symbol orders and search variants.
Changing timing rounds or sample limits can reuse the full model frontier.
A cache hit always runs fresh timings. The binary hash can invalidate the
cache on unrelated rebuilds, which costs extra search time.

`check` skips the solver. `refresh` uses the current build's frontier and
includes the prior winners even when they fell off that frontier. Both mark
old build or CPU identities as historical and record the differing fields in
`prior.changed`. The values under `prior.summary` are fresh measurements
of the old trees on the current build. Compare them with `summary` from
the same run. A new winner can reflect noise. Recheck before choosing which
target directory to keep. Pin creation refuses to overwrite existing files.

## Tests

```sh
cargo test --release --locked -p pivco --features oracle --lib cost::oracle
cargo test --locked -p pivco-oracle
python3 -B -m unittest discover -s tools/oracle
```

The Rust tests compare the dynamic program with exhaustive serialized trees
for small alphabets under all three cost profiles. The Python tests cover
search identity, replay, immutable pins, byte budgets and timing selection.

## Improving a limited search

Use saved candidate trees as starting points for an offline local search.
The following commands use the pins from the Dickens example above.

```sh
run=.bench-data/oracle/dickens-refined
python3 -B tools/oracle/refine.py "$input" --backend neon --block 16384 --block 32768 \
    --against "$pins/a" --out "$run"
python3 -B tools/oracle/compare.py "$run" --csv "$run/gaps.csv"
python3 -B tools/oracle/oracle.py check "$input" --backend neon --block 16384 --block 32768 \
    --against "$run/guided"
```

The worker first measures all the seed trees again, including current Fast
and Exact. It runs two searches from that same pool. The guided search
prioritizes the smallest stream and the fastest streams under the Fast,
Exact, minimum plus 1%, and unrestricted budgets. It tries shallow edits
first. The control shuffles parents and edits without using feedback.
Each search admits up to 12 new trees per step for three steps. If either
runs out of edits, both get the same reduced count. This matches the
candidate count. Elapsed search time may differ. Change `--width`, `--steps` or
`--seed` to vary the experiment.

Edits rotate splits, reverse children, exchange symbols across a split,
collapse a power-of-two subtree into a flat, expand a flat, or change its
layout. Every move preserves the symbol set and depth limit. The search
can revisit trees discarded by the cost model. It cannot introduce missing
symbols or change the block size, segmentation or kernel implementation.

Eight timing rounds per batch give feedback relative to Fast. A separate
randomized pass over the union of candidates selects the winners for each
pool. With the default 16 rounds, the first eight choose winners and the
last eight confirm them. A fresh 32-round pass replays only the finalists
and presets. The comparison uses the last 16 replay rounds.

* `plus_0bp` compares the smallest measured stream from each pool. Check
  the decode penalty before pursuing a size win.
* `fast` and `exact` compare the fastest nominees at the corresponding
  preset's current byte budget. The denominator is the seed pool's nominee
  at that budget. A negative speedup means the new nominee lost on replay.
* `seed/`, `guided/` and `random/` are compatible with the ordinary
  check and report tools. For another generation, pass `guided/` as
  `--against` and use a new output directory. `trials/` records the
  parent and edit used for every candidate, feedback, selection timings
  and independent replay. Changing CPU or binary marks the input historical.
  All timings come from the current worker.

Peak memory includes one compressed stream for each distinct tree in the
combined pool. Start with the default budget for large columns.
