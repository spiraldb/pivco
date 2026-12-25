<!-- SPDX-License-Identifier: Apache-2.0 -->
# GPU byte decode oracle

Run the offline scorer on saved resident-graph measurements. Use one
directory per input, each containing the run settings in `identity.json`,
the timed candidates in `rows.json`, the screening picks in `frozen.json`
and the named stream files. The scorer verifies stream lengths and hashes
and requires the same device, binary and measurement settings across inputs.

```sh
python3 tools/oracle/gpu.py /tmp/mixed-a /tmp/mixed-b
cargo test --manifest-path pivco-cuda/Cargo.toml --locked --features candidates
```

The standalone `pivco_cuda::candidates` module builds the candidate pool
without a device. Use `build(data, "mixed", 32768, true)` for a full sweep.

## Finding the size reference

Use a mixed sweep for a common size budget across PH and PHA. A family
run limits the search and its size reference to that family. Mixed results
include unordered trees, so check compatibility before using a winner for
an ordered range predicate.

* For each PH or PHA family, the eight default presets include plain,
  sampled fast, exact, shallow D0 through D3 and exact with one global tree.
  A sweep tries the first seven builders with 1, 2, 4, 8 and 16 blocks per
  segment and a single segment for the column.
* Mixed runs also include plain OP-PHA and fixed trees over symbols sorted
  by frequency. Each digit of `g23`, for example, gives the bit width within
  a group of 4 or 8 symbols. The search nominates up to two two-group and
  two three-group shapes by raw code bits before measuring actual sizes.
* A mixed sweep adds binary trees without flat nodes at 16 blocks per
  segment and a single segment. For 2–4 observed symbols it checks every
  oriented, unpadded binary tree with one global tree under PH and PHA.
  For four symbols it also checks one flat root since permutations have
  identical length. This takes up to 242 additional CPU encodes. Only the
  smallest file from this enumeration enters the GPU pool.

The reference is the smallest **complete serialized file found**. The
enumeration is exhaustive only within the stated class. Other segmentations,
padding or block sizes might be smaller. The exact builder optimizes its
own objective and cannot certify a minimum file size.

## Reading the results

Saved runs include two CPU encode timings per preset, including serialization. For fixed
trees these exclude candidate search. Identical containers share GPU timings.
Throughput counts decoded bytes and excludes setup and transfers.

The first half of the rounds selects the fastest median decode within
0, 1, 5, 10, 20 and 50 percent of the minimum byte count. The second
half measures these frozen choices. Compare `smallest` with `bytes`,
`bits_per_value`, `overhead_pct` and `replay_GBs` in each tier. The report
also selects among the smallest 1, 5, 10 and 20 distinct streams when
available. Ties in size at the cutoff are ordered by stream hash.

For a throughput target, pass `--target-gbs 1000` (the default) to
`gpu.py`. Each `smallest_at_target` entry is the smallest file meeting
the threshold in screening, or null when none qualified. Check its
`replay_GBs` for confirmation. Replay never replaces a missed pick.

The fit uses nonnegative relative-error least squares on screening times.
The eleven coefficients are nanoseconds per unit of `pivco::gpu::cost::Work`.
Version 2 adds copy, vertical lookup, merge and two deep bitmap visit counts.
These overlap with other counts. Refit after changing the device, executable
or execution boundary. No calibration is installed automatically. Update
Rust struct literals for the new fields. The reader accepts homogeneous v1
runs with missing predictors set to zero and reconstructs the 10% tier from
screening after validating the original frozen choices.

With multiple inputs the report holds each input out of training in turn.
It compares the model pick with a shortlist containing the smallest file
and the top predictions from up to two different builders within the same
limit. The shortlist uses existing screening times to simulate testing
only these nominees. All candidates still need encoding and scoring.
`model_vs_screen_pick` and `shortlist_vs_screen_pick` give median paired
replay speed ratios to the full screening pick. A value below one means
the alternative was slower.

## Choosing CPU or GPU decode before upload

The optional paired oracle measures each distinct container on both devices.
It fits two nonnegative weight vectors on the same host-visible plan counts.
The selector runs without a CUDA toolkit, driver or device. It is an offline
search that encodes the whole candidate pool and rebuilds the finalists.
The model saves device trials. It does not eliminate the CPU encoding cost.

Use two or more distinct training columns from the same machine and build.
Run the offline selector from paired measurements with matching identities.

```sh
python3 -B tools/oracle/paired.py --budget 10 /tmp/pair-a /tmp/pair-b > model.json
```

For an independent comparison, inspect `leave_input_out` in the model.
Each input's CPU, GPU and shared choices use weights fitted to the other inputs only.
The reported CPU and GPU times are medians from separate replay rounds.
CPU timing covers one warmed decode with a reusable output and workspace.
GPU timing covers a resident graph. Both paths verify the decoded bytes
outside the timed region. Calibration excludes aliases and streams above
each input's inclusive serialized size limit. The exported `weights` use
all eligible training inputs. Refit when changing devices, kernel builds
or the data distribution.

```sh
cargo build --manifest-path pivco-cuda/Cargo.toml --release --features selector --bin select
bin=pivco-cuda/target/release/select
"$bin" column-c model.json cpu /tmp/cpu-pick
"$bin" column-c model.json gpu /tmp/gpu-default
"$bin" column-c model.json gpu /tmp/gpu-compact compact
"$bin" column-c model.json gpu /tmp/gpu-picks balanced 3
"$bin" column-c model.json shared /tmp/shared-pick
```

The optional last two arguments choose the size allowance and number of
distinct streams to return. GPU selection defaults to `balanced` (+10%).
Use `compact` (+5%) when storage matters more. Integer percentages work
too, including `0` for the minimum. The cap includes all serialized bytes
and rounds down. It applies independently to each input file. The search
pool defines the minimum. CPU and shared selection still default to the
model's training budget.

The GPU selector groups eligible predictions within 1% of the fastest
remaining time. Within each group, it prefers fewer bytes, then faster
predictions, then generation order. Anchoring to the group's fastest
prediction prevents a chain of near ties from exceeding the tolerance.
The Python held-out scorer uses the same rule for the first GPU pick.
Measured oracle winners continue to use strict screening times.

A new directory receives `selection.json` with the budget, minimum and
limit in addition to the predictions, and ordinary Pivco containers
starting at `0.piv`. For Rust, use
`pivco_cuda::selector::select(data, &model, Target::Gpu, None, 1)`
or pass `Some(COMPACT_BUDGET_PCT)` for the tighter cap. The default
number of CLI picks is one. To reproduce a custom `paired.py --budget`
evaluation, explicitly pass that same percentage to the GPU selector.

An unordered tree may win a
mixed search. Do not assume its ranks support ordered range predicates.

The feature counts include resolved splits, terminal pairs, raw and sparse
bitmap visits, entropy bytes, flat and vertical lookups, general-path tiles
in output bytes, and rank words before dispatch. They exclude device launch
counts and post-dispatch scan sizes. The existing GPU graph fit in
`gpu.py` still uses those device-specific measurements.

## One file for both devices

Use `shared` or `Target::Shared` when the same column will be read on both
devices. Within the serialized size cap, divide each predicted CPU time by
the fastest eligible CPU prediction and do the same for GPU. The shared
selector minimizes the larger of those two ratios. A one-nanosecond floor
on each denominator handles zero estimates. Ratios in `selection.json`
are predictions, so validate the choice on independent replay rounds.
For shared picks, `predicted_ns` is the sum for one sequential decode on
each device. The ranking uses the ratios. Each device continues to use
its own native decoder on the same ordinary Pivco bytes.
