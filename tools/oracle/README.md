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

[BENCHMARKING.md](../../BENCHMARKING.md#limited-tree-oracle) explains what the oracle is
for. The optional Python driver below builds this same binary.

## Binary

Pass a raw byte column. The binary prints the smallest projected block and the fastest
estimated decode time for each symbol order; those two estimates can come from different
trees. The defaults are PHA and 16 KiB blocks. `--backend` (`neon`, `avx2` or `avx512`)
defaults to the kernels the decoder dispatches to on this host. Choose the bitmap policy with
`--mode` (`ph` or `pha`) and the block size in bytes with `--block`. Use
`--orders frequency,exact,fast,natural` to include Fast, or `--variants full,horizontal` to
compare both layout policies. Duplicate orders are skipped.

`--output` writes JSON Lines with one object per candidate: `order`, `layout`, unpadded block
`bytes`, estimated `decode_ns`, `model_bytes` and `model_decode_ns` after rescoring with
`Model::estimate`, and the candidate `tree` in hex. It refuses to overwrite a file.

Add `--measure` to compress the column, check round trips and time full
decode. The backend must be available on the host. The first half of the
rounds selects a tree at each size budget and the second half reports
throughput. The speed pick has no size constraint.

```sh
cargo run --release -p pivco-oracle -- .bench-data/bytes/hits.AdvEngineID.u8 --measure
target/release/pivco-oracle .bench-data/bytes/hits.AdvEngineID.u8 --measure \
    --trees target/trees.jsonl --rounds 32 --output target/times.jsonl
```

Automatic search samples up to `--limit 32` new trees alongside Fast and
Exact. Use `--limit 0` for every model candidate. `--trees` replays every
row of a saved search, or JSON Lines objects with a hex `tree` and an optional
`label`. All encoded streams must fit in memory. Each measurement row holds
`labels`, the `tree` in hex, container `bytes`, `times_ns` with one whole-column
latency in nanoseconds per round, and `batch`, the decodes averaged into each time.

The worker reports two decode estimates after timing. `model_decode_ns` projects
the column histogram onto one representative block. `column_ns` sums the costs
of the actual blocks, using their own histograms, trees and lengths. Each raw
block contributes the block overhead and a copy.
The [ranking report](BUDGETS.md#check-the-models-ranking) compares both
estimates on the same fixed trees and held-out rounds.

`--presets` also times the existing encoder presets of the `--mode` family in the same
schedule, each with its own segmentation: `ph` and `fast` for ph, `pha`, `fast-pha` and
`pha-exact` for pha. With no value it times all of them; naming a preset of the other family is
an error, so the pool, the floor and the reference never mix families. It prints a second table:
the fastest stream within +1%, +5%, +20% and +50% of the family's smallest timed stream, and
each preset's gap to the fastest stream no larger than itself. Picks use the screening rounds;
"x vs ref" is the median per-round speed ratio to the family's base preset (`ph` or `pha`) on
the remaining rounds. Preset rows use `@<name>` as the tree. Every row also records `mode`,
`backend`, `block`, `input_bytes` and `build`, a hash of the binary that measured it.

`--aa` also times a separately allocated copy of the reference stream (the family's base
preset, else the default encoder, else Exact) as an `@aa` row with `aa_of` naming the
original. The copy is never picked and does not set the floor. Stdout gets one line,
`A/A <ref> vs copy <paired ratio> rounds <q1>..<q3> batch <min>..<max>`: the run's own noise
floor, which includes layout effects between two copies of identical bytes.

Every measurement row also carries the cost model's view of its stream, summed over coded
blocks with each block's own tree and histogram; raw blocks are skipped and counted. `model_ns`
is the modelled decode time of the coded blocks, unlike `column_ns`, `ops` splits it by operation (`H4`, `V3`, `TwoVectors`, ...),
`steps` by `<op>@<node context>` (for example `TwoVectors@root[twovec]`) with `ns`, `inst` and
`bytes`, and `trees_used`, `raw_blocks` and `root` describe the stream. These shares are
model-attributed from the unrefit rates, not profiled; treat them as where the model thinks
the time goes.

Every stream is decoded once untimed before round 0. Each sample then repeats the decode
until it covers about 512 KB of output and at least `--min-sample-ms` (default 2 ms), sized
per stream from one more warm pass; `--min-sample-ms 0` keeps the fixed 512 KB batch. The
longer sample has not been shown to narrow how far a stream's paired speedup moves between
schedule seeds, and it does not remove layout effects between two copies of the same stream.

To summarize many `--presets` runs, write one JSON Lines file per column and run into a
directory and pass it to `census.py`:

```sh
for f in .bench-data/bytes/*; do
    for mode in ph pha; do
        target/release/pivco-oracle "$f" --measure --mode "$mode" --block 32768 --presets --aa \
            --output "$runs/$(basename "$f")-$mode.jsonl"
    done
done
python3 -B tools/oracle/census.py "$runs"
```

It groups the runs by each row's `mode` and prints, per family, the tier and preset table
against that family's base preset, the A/A median and maximum when `@aa` rows are present, and
the model-attributed operation and step shares of the tier picks. It refuses a directory whose
runs differ in backend, block size or build, and reads each column's length from its rows.

## Refit the cost model

`refit.py` reads the same kind of directory and answers whether a change to
`src/cost/rates.rs` would make the model pick faster streams. Run both families, and a second
run with another `--schedule` seed for validation:

```sh
for f in .bench-data/bytes/*; do
    for mode in ph pha; do
        target/release/pivco-oracle "$f" --measure --mode "$mode" --block 32768 --presets \
            --limit 40 --rounds 32 --schedule 3 --output "$runs_a/$(basename "$f")-$mode.jsonl"
    done
done
python3 -B tools/oracle/refit.py "$runs_a" --validate "$runs_b" --json refit.json
```

It groups the runs by each row's block size, backend and `mode`, so each family is fitted and
reported on its own, and refuses a group whose runs come from different builds. Streams with
raw blocks are left out, because the model's breakdown skips raw blocks, and so is a run with
fewer than two other streams; the report names those runs. For each group it
fits one non-negative scale per op group (measured ns per modelled ns: `TwoVectors`,
`OneVector`, `Fused4`, `Rans`, `Node`, `Copy`, `Map`, `Pair`, `H2-6`, `H7+`, `Htail`, `V`,
`other`) and two traffic terms for inputs over 1 MiB, ns per stored byte and per output byte,
minimizing the relative error on the screening rounds. The traffic terms have no counterpart
in `rates.rs` yet, which only charges L1 spills. `refit` scores each column with coefficients
fitted on the other columns. `within` fits the same terms with a free level per column, so it
fits only the order of one column's streams, which is all a pick uses. `--validate` also
scores the fit on another run, which must hold every group and come from the same build.

It prints the relative error on the report rounds, the coefficients with their range over the
leave-one-column-out fits, and the regret per tier: the paired speed of each model's pick
within the tier's limit over the fastest screened stream in it (1.000 when it picks the same
stream). `largest`, the largest stream in the tier, is the control: a model that does no
better than it adds nothing beyond size. Then the five worst `unrefit` picks, with the op group
that dominates the fastest stream and the pick: test cases for the encoder.

`--json` writes the same numbers per group, plus `scales`: one decode multiplier per
`cost::Op` (`{"op": "Flat(2)", "encode": 1.0, "decode": 2.95}`), the shape
`Model::with_scales` takes. Each op gets its group's coefficient, clamped to the accepted
range `1/1024..=1024` (`clamped` names those groups). A group with a zero coefficient had no
evidence in the runs, so its ops keep `1.0` and `unfitted` names it. `Htail`, `stored` and `output` have no
op of their own and are listed under `unmapped`, so the scaled model charges flat tails at
the `H` rate and has no traffic terms.

Measured result: two runs (`--schedule` 3 and 7, `--limit 40 --rounds 32`) on one shared
AVX-512 host, covering both block sizes and both families on all 28 columns with
`--backend avx512` and on 19 with `--backend avx2`. Left out for raw blocks: gzip_random,
mozilla and samba, cat-image at 16 KiB, and mozilla on AVX2. At 32 KiB on AVX-512 the refit
cut the median error for PHA from 30.6% to 13.0% in sample (14.1% leave-one-column-out,
11.6% on the other run), and from 37.3% to 9.1% in the second run. The unrefit picks scored
0.947 to 1.011 geomean on every tier. The worst single pick was json_api at +20%, at 0.52 to
0.54 of the fastest stream. Beyond the run-to-run spread of `unrefit`, the refit beat it on
3 of the 32 backend, block, family and tier cells and lost on 3, so these scales do not
justify a change to `rates.rs`.

* Only coefficients marked `stable` (leave-one-column-out range within 25%) are candidates
  for `rates.rs`.
* A lower error does not mean better picks: most of the error is the level of a column,
  which no pick depends on. Change `rates.rs` only if `refit` or `within` regret beats
  `unrefit` by more than the difference between two runs of `unrefit` itself, on several
  tiers and in both runs.
* The pool is what one `--measure` run times: up to `--limit` trees sampled from the model's
  own frontier search, plus Fast, Exact and the family's presets, about 40 streams per column
  with `--limit 40`. The fastest stream in a tier is the best the model already nominated, so
  regret is a lower bound on the model's ranking loss, not proof that its ranking is right.

## Python driver

How much faster could a column decode with a different tree and the same byte
budget? Use `search` to nominate trees, `check` to test a planner against those
trees, and `refresh` to challenge them after changing kernels. A target is one
serialized tree for a named input, block size, mode, backend and budget. The
winning tree can change with the build and machine.

The driver uses Python 3.9+ and Cargo. Run from the repository root with a
nonempty raw byte column or a directory of columns. `--backend` defaults to the
worker's choice for this host; pass `--backend avx2` to time the AVX2 kernels on an
AVX-512 machine.
Choose a separate target directory for each configuration. Keep benchmark
artifacts outside the source tree or in the ignored `.bench-data/oracle`.

```sh
tool=tools/oracle/oracle.py
input=.bench-data/bytes/silesia.dickens
pins=.bench-data/oracle/pins
python3 "$tool" search "$input" --block 16384 --block 32768 --pin "$pins/a"
python3 -B tools/oracle/report.py "$pins/a" --jsonl .bench-data/oracle/gaps.jsonl
python3 -B tools/oracle/report.py "$pins/a" --column silesia.dickens

# After a planner or decoder change, remeasure the old trees on the new build.
python3 "$tool" check "$input" --block 16384 --block 32768 --against "$pins/a"

# Challenge the old trees, keeping the originals for comparison.
python3 "$tool" refresh "$input" --block 16384 --block 32768 \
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

## Measured Pareto frontier

[Compare size policies with the default encoder](BUDGETS.md). Its `plus_Npct` and
`keep_Npct` limits cap measured trees relative to the smallest observed stream; they are
measurement limits, separate from any size tier the library's encoder offers.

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
  lengths, search identity and both preset comparisons. `--jsonl` writes one
  object per comparison, with named fields that link it to its target tree.
  Summaries exclude over-budget replays.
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
search identity, replay, immutable pins, byte budgets, timing selection and
the refit solver.

## Improving a limited search

Use saved candidate trees as starting points for an offline local search.
The following commands use the pins from the Dickens example above.

```sh
run=.bench-data/oracle/dickens-refined
python3 -B tools/oracle/refine.py "$input" --block 16384 --block 32768 \
    --against "$pins/a" --out "$run"
python3 -B tools/oracle/compare.py "$run" --jsonl "$run/gaps.jsonl"
python3 -B tools/oracle/oracle.py check "$input" --block 16384 --block 32768 \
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

Measured result: on the six CI columns at 16 KiB, one run per host, guided
edits beat the seed pool's nominee at the Fast and Exact budgets by a geomean
of +1.5% and +1.3% on Intel AVX-512 and +1.9% and +3.6% on Graviton NEON;
random edits scored +0.5% and 0.0% on Intel and 0.0% on Graviton. Most of
that is inside the 2-3% A/A spread of a single run, so guidance has not been
shown to beat the random control. The guided smallest streams were 0.2%
smaller and decoded about 19% slower.

Peak memory includes one compressed stream for each distinct tree in the
combined pool. Start with the default budget for large columns.
