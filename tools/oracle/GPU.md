<!-- SPDX-License-Identifier: Apache-2.0 -->
# GPU byte decode oracle

Run the offline scorer on saved resident-graph measurements. Use one
directory per input, each containing the run settings in `identity.json`,
the timed candidates in `rows.json`, the screening picks in `frozen.json`
and the named stream files. The scorer verifies stream lengths and hashes
and requires the same device, binary and measurement settings across inputs.

```sh
python3 tools/oracle/gpu.py /tmp/mixed-a /tmp/mixed-b
```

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
