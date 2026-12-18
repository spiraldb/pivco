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

The [binary guide](../../BENCHMARKING.md#limited-tree-oracle) covers search,
timing and TSV output. The optional Python driver builds this same binary.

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
* The model cache records each frontier in `cache/<search_key>/frontier.tsv`
  under `--store` (default `.bench-data/oracle`). Fields are order, variant,
  additive bytes, additive ns, normal model bytes, normal model ns and tree
  hex. Times in this file are projections per block.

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

## Screen candidates on a sample

```sh
target/release/pivco-oracle sample.raw --screen --trees trees.tsv -o scores.tsv
```

Use the same input TSV as `--measure`. Each output row contains the tree
hex, actual encoded bytes on the supplied sample, and the sum of modeled
decode nanoseconds across its blocks. Each encoded stream is discarded
after scoring. Use `--measure` on the full column for round-trip checks and
decode timings. Sampling can miss rare symbols or changes in distribution.

## Check the size floor on small alphabets

```sh
python3 -B tools/oracle/exhaustive.py .bench-data/bytes/hits.AdvEngineID.u8 --out sizes.json
```

For one to six observed symbols this visits every ordering, binary tree
shape and legal flat layout. It encodes the full input for each tree and
round-trips one minimum. The output records the size of each tree and the
input and worker identities. Five symbols give 2,160 trees and six give
38,880. The guarantee applies to size for the observed alphabet with one
tree and the specified block size and bitmap mode. It excludes padding
with absent symbols, segmentation and decode speed.

## Search beyond single edits

Use `wide.py` to compare a larger search to the guided arm of `refine.py`.
Both start from the same saved trees and remeasure them on the current build.
The following commands use a new output directory on each invocation.

```sh
input=.bench-data/bytes/hits.Robotness.u8
run=$(mktemp -d)
python3 -B tools/oracle/oracle.py search "$input" --block 16384 --pin "$run/start"
python3 -B tools/oracle/wide.py "$input" --against "$run/start" --out "$run/result" \
    --steps 96 --width 12 --factor 32 --rounds 24 --audit
python3 -B tools/oracle/compare.py "$run/result" --csv "$run/result/results.csv"
```

At each step, both arms time up to `width` new trees on the whole column.
The wide arm spends extra time screening up to `width × factor` proposals
on two randomly sampled blocks (one if the column has only one). Increasing
`factor` makes pruning more selective. Increasing `steps` gives the search
more chances to build on its own discoveries. The default is 24 steps of
12 trials with a factor of 24. Change `--seed` to check sensitivity to the
starting random choices. Timing feedback can change a run even with a fixed seed.

* **Propose.** Keep the byte and decode leaders, plus up to four random
  parents from the full history. Interleave single edits with new trees
  built from scratch, symbol reassignment across branches and rebuilds of
  up to four connected parts. A rebuild can replace `((A,B),(C,D))` with
  `(C,(A,(D,B)))` in one trial. All intermediate edits can be worse.
* **Screen.** The binary accepts `SAMPLE --screen --trees input.tsv -o scores.tsv`.
  The input uses the same label and hex tree columns as replay. Output is
  tree hex, encoded sample bytes and modeled decode nanoseconds, separated
  by tabs. The worker discards each encoded stream before scoring the next.
  The driver uses both raw scores and changes relative to a measured parent.
  Independent restarts use the smallest measured tree as their reference.
* **Prune.** Cycle through estimated column size, estimated latency under
  Fast's byte limit, sample size, estimated latency under Exact's limit,
  sample latency and a shuffled choice favoring multi-node jumps. That sixth
  slot can rescue a tree the model ranks last. A rejected tree may return
  on a different sample. A measured tree never consumes a second trial in
  the same arm. This pruning can miss winners.
* **Confirm.** Full trials share a randomized schedule and check each
  round trip. Each arm sees only its own results. Remeasure seeds and
  budget nominees from steps 3, 12 and the final step together. Freeze
  winners before a fresh replay with twice as many rounds. The size floor
  is exact among measured trees. Timing winners are estimates. The CSV
  compares wide to guided at each arm's minimum size and at the same Fast
  and Exact byte limits. Speedup above 1 means faster decode.

The `trials/` JSON files include parent trees, sample indices, admission
criteria, actual sizes, timing feedback, planning times, shared measurement
time and finalist replay. `seed/`, `guided/` and `wide/` store the shortlisted
trees as reusable pins. Remeasure these after changing kernels.

Two optional diagnostics run after winners are frozen.

* `--audit` repeatedly encodes every one-edit neighbor of each size winner
  on the full column and takes the largest strict byte reduction. The last
  entry in `audit/` records the number of neighbors and equal-size ties.
  Equal or temporarily larger moves could still lead to a smaller stream.
* `--exhaustive` enumerates every permutation, legal split tree and flat
  layout over up to six distinct active symbols. For example, use
  `hits.AdvEngineID.u8` for 2,160 trees. The six-symbol case has 38,880.
  `exhaustive/` contains the encoded size of every tree. The worker verifies
  one minimum by decoding it. This certifies minimum bytes only for that
  alphabet, block size, single segment and codec. It excludes padding with
  absent symbols and makes no claim about the fastest decoder.
