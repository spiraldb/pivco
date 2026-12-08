# Per-case x86 optimization from fresh develop

Current base: `6952b3b`, freshly fetched `develop` and merged into this branch after it advanced.
The original `a729162` baseline remains identified in the historical evidence. This repository
has no `main`. The target is every comparable encode/decode case within 3% of C and develop,
encoded sizes within 3%, and at least 20% throughput wins. It is **not yet established**.

## Latest completed end-to-end CI

[Run 48100185178](https://github.com/spiraldb/pivco/actions/runs/48100185178) compares
`05c2c51` with fresh `6952b3b` on actual Milan/Sapphire Rapids/Graviton3 hosts. Benchmark
and build/test/lint/docs/MSRV CI pass. `ci-min-v40-*-head/base.tsv` retains all 280 cases
per x86 tier; matching summary JSON retains every timing, ratio and threshold flag.
The shared C policies are PH, PHA, Auto and Exact (112 cases per runner). Sampled and
Rust-only shallow policies remain in the full tables and main-relative summaries.

| Runner | Shared encode cases >=20% faster than develop | Shared decode cases >=20% faster | Encode within 3% of C | Decode within 3% of C |
| --- | ---: | ---: | ---: | ---: |
| AVX2, Milan | 27 / 112 | 1 / 112 | 112 / 112 | 104 / 112 |
| AVX-512, Sapphire Rapids | 33 / 112 | 14 / 112 | 112 / 112 | 112 / 112 |

All shared encode cases now pass the C cutoff on both runners. The largest main-relative
encode gains are 3.353x AVX2 and 1.664x native. All native shared decode cases pass C too.
Remaining Milan C decode gaps: Title PH 7.04%, Title PHA 8.26%, Dickens PHA 6.31%, MR PH
11.48%, NCI Exact 3.47%, Samba PH 3.52%, SAO PH 6.56% and SAO Auto 3.32% more elapsed time.
Every case remains visible; the all-case target is not met.

The standard run still flags main-relative regressions. Milan has one shared encode flag
(Dickens Auto 3.04%) and 18 decode flags (worst NCI PHA 12.50%). Native has four IsRefresh
encode flags (3.56–5.12%) and three decode flags (Mobile PH 3.47%, OS PHA 3.93%, OS Exact
5.03%). Additional sampled/shallow flags are retained. The next CI repeats every observed
flag, plus historical outliers, with 11 >=25ms paired C/Rust samples and alternating
head/base process order. It writes and compares the actual head/base stream bytes, keeps
their SHA-256 digests, and retains the original full-sweep observations.

Temporary Milan profiles in `ci-min-profiles.json` locate about 80% of Title PHA decode in
VV/CV vector merges, and 24% of SAO Exact encode in the packed DP sweep. These are profiles
of separately instrumented executables, not headline timings. Six records were collected;
a stale fixture stopped NCI/JPEG profiles. The follow-up clears the fixture per input and
suppresses expanded call graphs in the report. The later records remain pending.

The local paired C sweep `min-c*` keeps all nine >=30ms alternating samples per case. On
Granite Rapids with AVX-512 explicitly disabled for v3, AVX2 decode passes all 112 cases;
HTML Exact encode is 6.42% behind C. Native encode passes all 112; SearchPhrase Auto decode
is 3.53% behind C and JSON Exact 6.01%. This host does not emulate Milan/Sapphire Rapids.

The refreshed local full sweep `fresh-min-full*` compares `min-packed-v40` with `6952b3b`:
672 cases, three alternating >=30ms samples per executable. It records 28/168 AVX2 encode
wins >=20%, 17/168 native encode wins and 6/168 native decode wins. Its three cutoff flags
are retained. Independent 15-sample >=150ms retests `fresh-min-confirm-*` bring all three
within 3%: pic OP-PHA decode 1.15% slower, native JPEG Auto encode 2.73%, gzip OP-PH encode
2.43%. Actual byte comparisons match all 336 streams. ARM cross-check passes alongside CI.

Rejected follow-ups remain visible: multiplication hoisting, live-interval scans, shorter
packed rows, medium register rows, prevalidated merge bounds, and merge peeling/pipelining.
The medium-row screen adds no clear encode gain; prevalidation slows all 21 decode cases
by 8–15%. Reducing VV batches from eight to four groups also loses 0.6–4.9% on Intel. The
next CI tests that exact four-group variant in an isolated Milan checkout, using the same
actual encoded streams at controlled offsets, before any CPU-specific policy is considered.
Production keeps the eight-group kernel. The CodSpeed inventory and names are unchanged.

Historical results below retain measurements at each explicitly identified older snapshot.
They are superseded by the latest fresh-baseline run above. In particular, `ci-merged-v39-*`
records the preceding `90e2646` run with larger encode gaps, not the current candidate.

## Final local sweep and compact DP

The `coefficients-v16` source halves the slot-DP cost/traceback plane by storing only
reachable triangular rows, and shares chunk coefficients across a level. The exact
floating-point operation order is retained. The independent rectangular/triangular oracle
compares cost bits and complete traceback arrays across alphabet sizes 2 through 256,
including forced AVX2 execution. All 93 library tests, workspace tests, doctests and strict
Clippy pass. Native AVX-512 and explicitly capped AVX2 AddressSanitizer runs also pass all
93 library tests and four Hegel property tests (100 cases), including malformed inputs.
Compressed logs retain the actual commands' results.

Seven alternating >=80ms samples over five inputs show additional Exact encode gains over
`final-v14` of 1.012–1.028x AVX2 and 1.045–1.093x AVX-512; both Auto and Exact observations
are retained in `coefficients-screen.jsonl.gz`, alongside the isolated triangular-layout
screen. The complete subsequent local sweep covers all 672 cases (28 inputs, six modes, two
operations, two tiers), with three alternating >=30ms samples per executable. It records
25 AVX2 and 53 AVX-512 encode wins >=20%, no encode or decode regression >3%, and largest
encode gains of 3.30x AVX2 and 1.73x AVX-512. `compact-full-summary.json` retains every case;
the compressed JSONL retains all 4,032 observations. A 15-sample >=200ms Calgary pic OP-PHA
decode retest also falls within 3% of develop on both tiers.

A separate run writes and compares the **actual encoded bytes** for all 336 tier/input/mode
combinations against fresh develop: every stream is identical and roundtrips.
`wire-coefficients-v16.json.gz` includes each length and SHA-256 digest. The final test-only
changes strengthen the successful-solve assertion and fix its configuration guards;
production code matches that measured snapshot.

Nine-sample >=30ms paired C results at the preceding `final-v14` source are retained in
`final-c*`. On this Granite Rapids host, their remaining >3% gaps include AVX2 HTML/SAO
Exact encode and AVX-512 SAO Auto encode, plus seven AVX-512 decode cases (largest: JSON
Exact, 10.55% slower than C). These earlier local C results must not be conflated with the
latest compact-DP CI results or a Milan emulation. The earlier full local sweep and every
isolated/rejected measurement remain available; no averages are used to dismiss a loss.

## Changes and isolated measurements

Local host: Intel Xeon 6975P-C (Granite Rapids), pinned CPU 4. Whole inputs, fixed argv[0],
alternating immutable executables, five samples per source targeting 30ms (merges/mapped root)
or 50ms (DP). v3 builds explicitly disable runtime AVX-512 and libc AVX-512 dispatch; v4 retains
normal dispatch on this host. These do not emulate Milan or Sapphire Rapids.

- Register-resident slot-DP preserves scalar floating-point rounding, update order and u16
  traceback bits. Across five inputs, Exact encode improves 1.027–1.071x (AVX2) and
  1.074–1.227x (AVX-512). Auto cases and their small losses are retained in the data.
- Pipelined vector merges prepare independent groups before any output stores. AVX2 processes
  eight 32-byte groups; AVX-512 computes four popcount prefixes and uses memory expands inside
  windows bounded by both physical input capacities. Existing checked tails remain. All 28
  targeted decode cases improve on each tier: 1.061–1.120x AVX2, 1.063–1.095x AVX-512.
- Fused AVX-512 root mapping and partitioning avoids materializing and rereading mapped root
  ranks. Missing-symbol checks remain on the existing checked path. All 28 targeted encode
  cases improve: 1.005–1.100x. Skipped leaf streams, LUT boundaries, unaligned inputs, tails,
  bitmap bytes and output canaries have an independent scalar oracle.

Every isolated case has identical encoded length and FNV-1a hash across its compared sources.
`screens.json` lists every case; compressed JSONL files retain all 1,040 observations. The stream
identity check distinguishes kernel speedups from changed reader workloads. No CodSpeed cases
or benchmark names were added or changed.

## Initial validation (historical snapshot)

The 87 std library tests (including scalar DP, exhaustive 16-bit merges, in-place/corrupt-count
merges and mutated/truncated containers) pass. No-default-feature workspace tests and doctests
pass. Strict all-target/all-feature Clippy passes. The first full 28-input, six-mode, two-operation,
two-tier comparison with fresh develop and paired C sweeps are retained below.
C is pinned to `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, Release/O3 GCC 14.2.1, profiling off.
The baseline C sweep and all samples are already included. Every loss remains visible.

The latest `bench/vs-c` results and remaining gaps are linked at the top of this report.

## Follow-up: 20% wins and the PH compaction bottleneck

The first [completed CI comparison](https://github.com/spiraldb/pivco/actions/runs/48053466151)
measured `5c5011e` against `a729162` on all three runners. The six `ci-initial-*-*.tsv` files
are the actual head/base tables extracted from the completed job logs, including every mode.
On Sapphire Rapids, Exact encode gains over develop are HTML 1.201x, Mozilla 1.225x,
Samba 1.202x, SAO 1.256x and X-ray 1.271x. This still leaves 11 shared encode cases and five
decode cases more than 3% slower than C on that CPU; these are not claimed solved by the
initial implementation. Initial x86/ARM build, lint, test, docs and MSRV CI all pass.

The `candidate-v4` local full sweep covers all 672 tier/input/mode/operation cases and retains
all 4,032 alternating observations. On native v4 the largest encode gain is X-ray Exact 1.247x.
The AVX2 screen flags four AdvEngineID adaptive encode cases and CounterID OP-PH decode more
than 3% slower; these require follow-up, and are not hidden by averages.

The follow-up integrates the repository's existing direct-byte leaf/spine encoder (`28b0723`,
PR #128) and reusable-scratch AVX-512 histogram (`0114598`, PR #129) as separate immutable
measurements. It then replaces PH body compaction's generic overlapping memmove with a bounded
forward SIMD copy. A cycle profile on Chinese PH attributes 35% of samples to memmove called
from the block encoder. The copy processes complete batches with all loads before stores;
source/destination bounds and forward overlap are checked. A scalar copy_within oracle varies
alignment, overlap distance, empty tails, vector boundaries and unroll boundaries independently.

Five alternating whole-input >=40ms samples, seven inputs x four modes on each tier:

| Case | Tier | Follow-up speedup over candidate-v4 |
| --- | --- | ---: |
| Chinese PH encode | AVX-512 | 1.609x |
| JSON PH encode | AVX-512 | 1.352x |
| Chinese PH encode | AVX2 | 1.228x |
| CounterID PH encode | AVX2 | 3.173x |
| CounterID PHA encode | AVX2 | 3.119x |
| AdvEngineID PH encode | AVX2 | 1.419x |

These are per-case throughput gains, not means, and the denominator is the already optimized
candidate-v4, not develop. `encode-followup.json` keeps all 56 cases and each isolated version;
`encode-followup.jsonl.gz` keeps all 1,120 observations. Encoded sizes and hashes match across
all compared sources. The completed full follow-up against develop and C and end-to-end CI are linked above.
The workspace std tests and strict Clippy pass.

## Continued work with the 3% per-case target

[CI run 48083758380](https://github.com/spiraldb/pivco/actions/runs/48083758380) at `737722b`
validates the direct leaf-pair root path, exact-length final leaf-only blocks, aligned AVX2
constant merges, and parity-split scalar AVX2 doubling. Build/lint/test/docs/MSRV CI passes.
The two-symbol decode regression is gone on Milan. Exact encode gaps versus C shrink to
SAO 18.70%, HTML 8.90% and X-ray 6.93%; Title PH decode is 3.15% slower than C. The native
encode cases remain within 3% of C; URL Exact decode is 3.40% slower. Main-relative flags
remain in the complete `ci-root-v22-*.tsv` tables: especially Milan gzip/JPEG and AdvEngineID
PH, and native JPEG. These have not been dismissed as noise.

The local root-path screen records 112 cases with no regression >3%. A subsequent nine-sample
>=80ms retest gives 10–11% AVX2 IsRefresh decode gains over the preceding candidate and no
AdvEngineID loss >3%. The 1 KiB prefix threshold avoids overhead on short child merges.
The native aligned leaf-merge follow-up gives 43–44% IsRefresh gains over `ci-probe-v22`
across all four modes. All other 28 screened native decode cases are within 1% of that source.
Actual byte comparisons still match develop for every one of the 336 streams. Native ASan
passes all 94 tests plus four malformed-input/roundtrip property tests with 100 cases.

The real Milan CPU lacks accessible hardware PMU events in this VM; the diagnostic falls
back to cpu-clock sampling. `ci-milan-profiles.json` retains the observed functions and
fixture hashes. The general AVX2 DP sweep consumes about 44% of SAO/X-ray encode, and 23%
of HTML encode. The production DP's nonnegative cost invariant lets its general AVX2 sweep
skip a redundant negative-infinity check while the arbitrary-input test adapter retains it.
The scalar oracle now covers 1,000 model rows and 1,000 arbitrary/non-finite rows per tier.
Seven >=80ms alternating local Exact samples show 4.9% HTML, 6.3% Mozilla, 8.4% SAO and 6.7%
X-ray gains over `align512-v23`; the Auto cases and their small losses remain in the data.
The completed run for this follow-up is linked at the top.

Aligning long native vector-vector merges also gives 1–2.5% gains in the targeted screen,
with all losses below 1%. Its independent oracle varies all output byte offsets and checks
disjoint and both in-place layouts against a direct bitmap partition, with output canaries.
The encoder's format and mode policy remain unchanged.

Two rejected follow-ups remain visible: a cached AVX2 raw copy slows local gzip by just over
3%, and explicitly unrolling the DP sweep gives no clear gain. Both were removed. The CI
alignment diagnostic now reads exactly the same base-generated raw fixtures into controlled
source/output page offsets. Its 32-case local smoke run verifies byte/hash/alignment equality;
it does not replace the ordinary vs_c report or add CodSpeed cases. The temporary profiling
workflow is replaced by this diagnostic to investigate the persistent raw-copy flags.
