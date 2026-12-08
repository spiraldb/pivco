# Per-case x86 optimization from fresh develop

Base: `a729162` (freshly fetched default branch, `develop`; this repository has no `main`).
The branch starts from this commit and retains its tree format, encoder policy, and AVX-512
packers. The target is every shared encode/decode case within 3% of C and encoded sizes within
3%, assessed individually, with at least 20% wins. That target is **not yet established**.

## Latest completed end-to-end CI

[Run 48055514358](https://github.com/spiraldb/pivco/actions/runs/48055514358) compares
`1bfc3e3` against `a729162` on actual Milan/Sapphire Rapids/Graviton3 hosts. The
`ci-validated-*-head/base.tsv` files contain every result extracted from the completed job
logs. `ci-validated-summary.json` retains every shared case and flags each gap individually.
These are whole-corpus end-to-end throughput ratios, not averages.

| Runner | Encode cases >=20% faster than develop | Encode cases within 3% of C | Decode cases within 3% of C |
| --- | ---: | ---: | ---: |
| AVX2, Milan | 16 / 112 | 109 / 112 | 112 / 112 |
| AVX-512, Sapphire Rapids | 50 / 112 | 112 / 112 | 111 / 112 |

Milan CounterID PH encode is 3.04x and MobilePhoneModel PH encode is 1.67x faster than
develop. On the preceding completed Sapphire Rapids run, Chinese PH, Title PH and JSON PH
encode improve 1.72x, 1.54x and 1.42x respectively; `ci-followup-v4-*.tsv` retains those
measurements. The maximum encoded-size increase versus C is 1.376% on both x86 runners.

The remaining Milan encode gaps versus C are SAO Exact (29.23% slower), HTML Exact
(18.80%) and X-ray Exact (17.38%). The remaining Sapphire Rapids decode gap is URL Exact
(4.70%). These cases are explicitly unresolved. This head's build/test/lint/docs/MSRV
[CI also passes](https://github.com/spiraldb/pivco/actions/runs/48055514411).

The local `final-v14` full sweep covers all 672 cases (28 inputs, six modes, two operations,
two tiers) with three alternating >=25ms samples per executable. It records 26 AVX2 and 44
AVX-512 encode wins >=20%, no encode regression >3%, and one AVX2 decode regression >3%
(Calgary pic OP-PHA, 3.37% slower) that requires a longer retest. All remaining local decode
cases are within 3% of develop. `final-full-summary.json` keeps each case; the compressed
JSONL retains all 4,032 observations. Nine-sample >=30ms paired C results are in `final-c*`.

## Compact DP follow-up

The subsequent `coefficients-v16` source halves the slot-DP cost/traceback plane by storing
only reachable triangular rows, and shares chunk coefficients across a level. The exact
floating-point operation order is retained. The independent rectangular/triangular oracle
compares cost bits and complete traceback arrays across alphabet sizes 2 through 256,
including forced AVX2 execution. All 93 library tests, workspace tests, doctests and strict
Clippy pass. End-to-end CI for this follow-up is pending.

Seven alternating >=80ms samples over five inputs show additional Exact encode gains over
`final-v14` of 1.012–1.028x AVX2 and 1.045–1.093x AVX-512; both Auto and Exact observations
are retained in `coefficients-screen.jsonl.gz`, alongside the isolated triangular-layout
screen. A separate run writes and compares the **actual encoded bytes** for all 336
tier/input/mode combinations against fresh develop: every stream is identical and roundtrips.
`wire-coefficients-v16.json.gz` includes each length and SHA-256 digest. The final test-only
change adds an explicit successful-solve assertion; production code matches that snapshot.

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
