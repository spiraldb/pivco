# Fresh develop x86 optimization — 2026-12-08

Rebased the existing integration onto **`ee4b849aa7a57e2733908771c6545eb8a8942ed3`**
(develop, including #126). This is a new baseline, not a relabel of the December 7 measurements.
The upstream iterative decode parser is adapted to the integration's byte-sized child indices and
canonical opcode; its differential validation test is retained. The all-raw contiguous copy path
from develop is retained with the integration's canonical-aware unused-tree validation.

## Retained change and isolated proof

The new AVX-512 F/BW + POPCNT kernel unpacks the fixed 128-byte canonical table into 256 lengths
and computes independent vector histogram bins. Two `VPUNPCK`/`VPERMT2Q` expansions avoid the
scalar nibble-extraction loop. Twelve normal bins are counted with byte compares, mask extraction
and POPCNT; lengths 12–15 take a checked fallback that preserves their exact histogram and errors.
The existing runtime AVX-512 capability gate controls dispatch. Scalar/AVX2/ARM retain the scalar
path. No encoder policy, stream layout, encoded bytes, or CodSpeed benchmark name is changed by
this new kernel.

Seven alternating >=80ms samples, five whole datasets x four modes per tier, compared with frozen
`candidate-fresh-raw-v73` (same new develop parser/raw-copy path; scalar canonical histogram):

| Isolated final change | AVX2 v3 | Native AVX-512 v4 |
| --- | ---: | ---: |
| Decode geometric mean, 20 cases | 1.0001x | 1.0125x |
| URL Exact | 1.0025x | 1.0148x |
| X-ray Auto | 1.0010x | 1.0120x |
| SAO PH | 0.9969x | 1.0343x |
| SearchPhrase Exact | 0.9989x | 0.9982x |

All 40 paired reader cases have identical encoded sizes and hashes. The AVX2 histogram experiment
did not establish a useful broad win and is excluded. SearchPhrase is not a new improvement;
its small differences are preserved in the raw results. [`summary.json`](summary.json) lists
all cases, including losses.

## Fresh full corpus and C comparisons

28 whole files, six Rust modes, 168 cases per operation per tier, three alternating >=25ms samples.
These speedups compare the complete integration with fresh develop, so they include previously
retained tree/stream/encoder policy changes, not just the new histogram kernel.

| Tier | Encode / develop (GM) | Decode / develop (GM) | Encode / C (GM) | Decode / C (GM) | C losses: encode / decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| AVX2 v3 | 1.4798x | 1.2113x | 1.8624x | 1.6914x | 1 / 0 |
| Native v4 | 1.6113x | 1.1045x | 1.4782x | 1.5953x | 2 / 14 |

C comparisons use five alternating >=25ms batches in one process, the four shared modes (112
cases per tier), C commit `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, GCC 14.2.1, profiling off.
All **224** C-paired Rust stream hashes match the ordinary Rust benchmark executable.
Sizes include each implementation's container. Encoded-size GM remains 0.930019 of C, only
39/112 cases are equal or smaller, and maximum growth is 1.6782%.

The full sweep flagged **46** cases taking >5% more time than develop;
seven alternating >=80ms samples confirm **45** of those.
See [`fresh-final-v81-regression-check-whole.json`](fresh-final-v81-regression-check-whole.json).
The earlier 512 KiB pilot recheck is archived separately and is excluded from these confirmations.
These regressions are not erased by the averages. JPEG Auto/Exact are among the largest reader
regressions against develop: their actual streams differ (the integration stores some compressed
blocks and smaller metadata where develop stores all raw blocks), so an equal-workload claim is
not made. The all-raw copy path cannot remove decode work from those compressed blocks.

These are local **Intel Xeon 6975P-C Granite Rapids** measurements, CPU4, fixed argv0. V3 caps
runtime dispatch and libc AVX-512; it does not emulate Milan latency. V4 retains the host's runtime
extensions. Earlier Milan/Sapphire Rapids CI in the December 7 report measured earlier heads;
those timings are not attributed to this new kernel. The existing `bench/vs-c` label remains.

### Remaining C losses (time / C)

#### AVX2 encode

| Dataset | Mode | Time / C |
| --- | --- | ---: |
| silesia.sao | pha-exact | 1.0287x |

#### AVX2 decode

| Dataset | Mode | Time / C |
| --- | --- | ---: |
| None | — | — |

#### AVX-512 encode

| Dataset | Mode | Time / C |
| --- | --- | ---: |
| hits.Robotness.u8 | ph | 1.0264x |
| hits.OS.u8 | ph | 1.0102x |

#### AVX-512 decode

| Dataset | Mode | Time / C |
| --- | --- | ---: |
| hits.URL | pha-exact | 1.0839x |
| silesia.x-ray | pha-auto | 1.0676x |
| ref.log_apache.log | pha-exact | 1.0508x |
| ref.json_api.json | pha-exact | 1.0423x |
| hits.SearchPhrase | pha-exact | 1.0416x |
| silesia.dickens | pha-exact | 1.0313x |
| hits.URL | pha-auto | 1.0279x |
| silesia.x-ray | pha-exact | 1.0213x |
| hits.Title | pha-exact | 1.0208x |
| silesia.nci | pha-exact | 1.0179x |
| silesia.nci | pha-auto | 1.0164x |
| ref.source_c.c | pha-exact | 1.0093x |
| silesia.sao | pha-exact | 1.0070x |
| silesia.sao | pha-auto | 1.0056x |

## Counters, generated code and rejected variants

[`counters.json`](counters.json) contains five alternating controlled 250ms samples per source for
URL Exact, X-ray Auto, SearchPhrase Exact and SAO PH on both tiers. Perf is enabled only between
READY and DONE, excluding fixture construction, allocation and warmup. [`profile-metadata.json`](profile-metadata.json)
pins executable hashes. [`counter-raw.json.gz`](counter-raw.json.gz) preserves every raw perf TSV; [`validation-logs.json.gz`](validation-logs.json.gz) preserves check/build logs. [`source-files.json.gz`](source-files.json.gz) preserves the exact compared library/harness sources and manifests. Six SVG/folded cycle profiles and the generated canonical-parser assembly
are included. The capped v3 binary removes the optional AVX-512 table helper.

| Case | Tier | Cycle speedup | Instruction speedup |
| --- | --- | ---: | ---: |
| hits.SearchPhrase pha-exact | v3 | 1.0022x | 1.0001x |
| hits.URL pha-exact | v3 | 1.0009x | 1.0000x |
| silesia.sao ph | v3 | 1.0007x | 1.0000x |
| silesia.x-ray pha-auto | v3 | 0.9984x | 1.0000x |
| hits.SearchPhrase pha-exact | v4 | 1.0013x | 1.0000x |
| hits.URL pha-exact | v4 | 1.0204x | 1.0093x |
| silesia.sao ph | v4 | 1.0236x | 1.0081x |
| silesia.x-ray pha-auto | v4 | 1.0212x | 1.0065x |

The tree census identified logical vector/constant subtrees in SearchPhrase and X-ray. Fusing
their byte streams with BMI2 deposits did not pay off on this host. V72's pilot gate did not reach
the intended three-leaf root; V74 corrected that placement check. V74 had no useful native gain;
V76's AVX2 fusion reduced SearchPhrase throughput about 25%. Both are excluded. The extracted
#125 RYG multiply/ternary 7-bit natural packer (V78) also gave no broad encode gain and is excluded.
V77 compared all 16 histogram bins; V79 skips invalid bins on valid tables. V79's native path is
the retained algorithm; its experimental AVX2 path is excluded. All measured source labels and
raw observations remain immutable in [`versions.json`](versions.json) and the compressed JSONL
files. Build failures and the earlier Clippy placement fix are not counted as performance wins.

## Correctness and review scope

- Final std/no-std suites: 167/164 unit tests, cached API test, four property tests, four doctests.
- Format, Clippy std/no-std and Rust 1.91 std/no-std checks pass.
- Release tests pass with v3 and minimum-v4 caps. ASAN std/no-std passes for capped v3,
  minimum-v4, and uncapped native host extensions (six configurations). The native runs exercise
  the new vector table parser; the minimum-v4 cap alone disables its current runtime gate.
- The new nibble oracle checks every constant byte and random tables across available SIMD
  levels, exact interleaved lengths, all 16 bins including invalid lengths, and overwrites of a
  prefilled histogram. Upstream parser truncation/mutation/depth/duplicate validation also passes.

[`checks.json`](checks.json) and [`post-checks.json`](post-checks.json) retain exact commands and
exit codes; logs are compressed. [`this-round.patch`](this-round.patch) isolates source changes
from the pre-rebase integration. It is an aid to review, not a replacement for the PR diff.
The whole integration still includes canonical-nibble/RawQuad/hybrid-flat wire extensions that
require a coordinated writer/reader update; see `FORMAT.md`. Integer modal-cache memory tradeoffs
and historical component limits from the December 7 reports still apply. New ARM runtime, MSAN,
and Miri execution are not claimed for this local round.

## Source identity and reproduction

Root library SHA256: `769369d36bfda6af3bc59336ddf8dbe23b6fc3bf183f29048c067c7d941148a5`. Wrapped immutable benchmark snapshot SHA256: `064d708ca4da232d2298010a5d0e3e6a9904991143eb56a4677ae383ffc0cb3f`. [`source.json`](source.json), [`builds.json`](builds.json) and [`collector-source.json.gz`](collector-source.json.gz) pin sources, commands, binary hashes and collectors.

After the data/toolchain setup in `BENCHMARKING.md`, use fresh result names:

```sh
printf '[]\n' > /tmp/pivco-empty-inventory.json
python3 scripts/compare-open-prs.py prepare --label reproduce-ee4 --baseline ee4b849aa7a57e2733908771c6545eb8a8942ed3 --inventory /tmp/pivco-empty-inventory.json
python3 scripts/compare-open-prs.py build --versions base-ee4b849a reproduce-ee4 --tiers v3 v4
PIVCO_BENCH_MAX_BYTES=0 python3 scripts/compare-open-prs.py bench --versions base-ee4b849a reproduce-ee4 --tiers v3 v4 --suite all --ms 25 --repeats 3 --result reproduce-ee4-corpus
python3 scripts/compare-c-baseline.py --versions reproduce-ee4 --tiers v3 v4 --max-bytes 0 --samples 5 --ms 25 --result reproduce-ee4-c
```

All Rust commands use toolchain 1.100.0 explicitly. Collectors run sequentially; no compilation,
unit tests, counters or other benchmark batches overlap the timed runs. Files not committed include
binaries, downloaded corpora and perf.data; all reported observations and folded profiles are kept.
