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
