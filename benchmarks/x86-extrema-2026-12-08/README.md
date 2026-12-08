# x86 encode/decode extrema

**Target met on the confirmed cases.** Validated codec commit:
`4f331a503a2c4d74ec228701e6be48076a159a91`, frozen as `shallow-bounds-v100`, against
fresh develop `850da03c8806daf834487ecd2065d4efb0d14d7a`. This repository has no main
branch. Subsequent evidence changes leave all 44 codec source files unchanged.

Each claimed win requires **1.20x throughput** (16.67% less elapsed time). Every
comparable encode/decode case must take no more than **3% longer** than develop or
C, and encoded size must stay within **3% of C**. These are per-case limits.
Averages do not establish this target.

## Confirmed end-to-end results

[Benchmark/C run 48178683500](https://github.com/spiraldb/pivco/actions/runs/48178683500),
[build/test run](https://github.com/spiraldb/pivco/actions/runs/48178683330) and
[CodSpeed run](https://github.com/spiraldb/pivco/actions/runs/48178683516) pass.

| Actual CI runner | Encode >=20%, full sweep | Encode >=20% in both full and longer confirmation | Decode >=20% in both | Best repeated encode / decode gains |
| --- | ---: | ---: | ---: | ---: |
| AVX2, Milan | 60 / 280 policies | 38 policies | 9 policies, **3 distinct streams** | **3.190x / 1.330x** |
| AVX-512, Sapphire Rapids | 65 / 280 policies | 26 policies | 0 | **2.043x / no >=20% decode win** |

Full sweeps use nine alternating samples targeting 15ms per batch. Longer
confirmation uses 15 samples targeting 50ms for all flagged inputs plus nine
historical outliers, preserving all ten policies for each input. Both runners
confirm 90 encode/decode pairs with no operation beyond 3%.

| Worst confirmed loss vs develop | AVX2 | AVX-512 |
| --- | ---: | ---: |
| Encode elapsed time | JPEG shallow-d1 **+0.24%** | JPEG pha-auto **+1.04%** |
| Decode elapsed time | MobilePhoneModel shallow-d1 **+2.69%** | DNA shallow-d0 **+1.92%** |

Four short Milan decode flags clear in the longer run. The native short C flag,
SearchPhrase pha-auto decode at +3.05%, also clears its longer C confirmation.
Every raw short result is retained; passing workflow jobs alone is not the gate.
`summary.json` records the flags and the per-case extrema. The longer tables,
selections and raw samples are in `ci/`.

The C reference is pinned to `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, using its
ordinary Release build, profiling disabled. All 112 comparable C cases pass on
each runner after confirmation. The full CI sweep has >=20% C decode wins in
60/112 cases on each x86 runner. C comparisons cover four shared Huffman policies;
ordered and shallow policies have no matching C policy.

## Full local validation

CPU 4 of a Xeon 6975P-C, Rust 1.100.0 and GCC 14.2.1, with explicit C primitive
selectors. Local AVX2 caps runtime AVX-512 dispatch. It is distinct from actual
Milan CI; native local measurements are distinct from Sapphire Rapids CI.

| Local sweep vs develop | Encode >=20% | Decode >=20% | Operations beyond 3% |
| --- | ---: | ---: | ---: |
| Capped AVX2, 12 policies | 78 / 336 | 11 / 336 | **0 / 672** |
| Native AVX-512, 12 policies | 57 / 336 | 0 / 336 | **0 / 672** |

All 672 actual encoded streams match develop and both versions roundtrip. Both
complete local 112-case C sweeps pass. Maximum encoded-size growth vs C is
**1.376%**, with zero size change vs develop. The longer 15 x 100ms C confirmations
pass at **HTML Exact encode +1.90%** and **native JSON Exact decode +1.11%**.
Those are elapsed-time increases inside the cutoff, not speedup claims.

`local/` retains every case, raw sample and source/binary/compiler hash. The
stored corpus is capped at 8 MiB per byte input; measurements use each stored file
in full. Full local sweeps include both ordered policies in addition to the ten
CI policies.

## Reader workload identity

`reader-streams.tsv` groups modes only after literal byte comparisons, with a
within-input hash collision check. The 336 local encoder policies produce **264
distinct streams**. For decode, repeated policy names do not imply independent
reader workloads. The nine repeated AVX2 decode wins cover three CounterID streams.
Encode measurements stay separate because building an identical stream can have
a different cost. No CodSpeed case or benchmark name is added: the byte inventory
remains 22 cases per runner.

The existing AdvEngineID PH-sampled profile covers PH decode too: their actual
34,028-byte streams are identical. Mobile shallow-d1 and shallow-d3 differ, so
both profiles are retained. Profiles run before timing, on the same uninstrumented
paired executable; profile walltimes are diagnostic, not headline measurements.

## Implementation and correctness

AVX2 packs already-validated flat ranks without redundant masks and specializes
zero-base nodes. Trusted root mapping/partitioning is fused only below symbol 128:
sixteen lookup rows plus partition temporaries caused sustained Milan losses.
Native four-bit unpacking handles four independent groups per loop; native
six-bit unpacking reads exactly 48 input bytes per 64 symbols. Tails stay bounded.
Broad alphabets skip futile nibble-membership table construction.

Packed-DP model inputs are shared per level. Frequency live ranges are bounded
before their loops. Shallow-d3 normalized weights are at most 32767 per symbol;
with at most 256 symbols and maximum transition unit 178, complete path costs stay
below 2^31. Its redundant saturating arithmetic is removed. Broad shallow
alphabets use the stable packed-key radix sort without changing symbol order.

Workspace/library tests (97), no_std tests (94), strict Clippy, AddressSanitizer
(97 tests) and the ARM cross-check pass. A separate comparison of **2,048 adversarial
histograms**, including u64::MAX and scaling boundaries, matches old code lengths
and complete tree shapes. `validation/` retains logs and oracle sources.

CodSpeed reports **5 improvements and 124 unchanged cases**, with its warning that
some walltime runs are outside recognized Macro Runners. The dedicated paired
local and CI comparisons supply the per-case acceptance evidence; the exact
CodSpeed report is in `ci/codspeed.json`.

## Provenance and reproduction

The base/head driver links unchanged codec sources under private package names,
shares physical input/encoded/output buffers, alternates batch order, asserts
actual encoded-byte equality and checks both roundtrips. C uses the same plaintext
and matched page offsets; its distinct streams and container sizes are retained.
Metadata records source, driver and binary hashes, compiler versions and flags.
The raw codec hash matches both CI executables and the validated commit.

- `summary.json`: every acceptance threshold, full/long flags, repeated wins and extrema.
- `provenance.json`: validated code/base, completed CI runs, CPU and source hashes.
- `local/`, `ci/`: directly readable per-case tables, confirmations and compressed samples.
- `profiles/`, `validation/`: diagnostics and independent correctness evidence.
- `history.tar.gz`: earlier matrices, profiles, rejected source patches, metadata, logs,
  previous README and exact local reproducer sources. Its `MANIFEST.tsv` records each
  member's size and SHA-256; it was checked byte for byte before consolidation.
- `rejected-blend.tar.gz`: the later nonzero-blend experiment. It loses about 3% on
  Intel and is not retained; longer final-candidate CI clears the short Milan flags.

`reproduce/pivco-run-pinned.c` is a checked functional source reproducer for the
fixed-argv0, CPU-4 launcher; it is not claimed to be the original compiled binary.

See [BENCHMARKING.md](../../BENCHMARKING.md) for standard local and CI commands.
Keep decode workload identity and encoder construction cost separate when comparing
policies. `history.json` records the historical archive's checksum.
