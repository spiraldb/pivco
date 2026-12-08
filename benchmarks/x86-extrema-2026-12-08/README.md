# Per-case x86 optimization from fresh develop

Current base: `850da03`, freshly fetched `develop` and merged into this branch after it advanced.
The original `a729162` baseline remains identified in the historical evidence. This repository
has no `main`. The target is every comparable encode/decode case within 3% of C and develop,
encoded sizes within 3%, and at least 20% throughput wins. It is **not yet established**.

## Broad-alphabet guard and six-bit native decoder follow-up

Develop advanced to `850da03` with integer SIMD work and merged cleanly. The byte
codec is measured against that exact base. The cutoff stays per case: claimed
wins require at least 1.20x throughput, neither operation may take over 3% longer
than develop or C, and encoded size must stay within 3% of C. A 1.20x speedup is a
16.67% reduction in elapsed time.

The `a206e61` end-to-end run
[48165211588](https://github.com/spiraldb/pivco/actions/runs/48165211588) passes all
build/test, CodSpeed and benchmark jobs. `bounded-ci-*` retains the full and longer
per-case results. These are actual CI runners, separate from the local host.

| CI runner, full same-buffer sweep | Encode cases >=20% faster | Decode cases >=20% faster | Peak encode / decode gains |
| --- | ---: | ---: | ---: |
| AVX2, Milan | 57 / 280 | 9 / 280 | 3.232x / 1.299x |
| AVX-512, Sapphire Rapids | 56 / 280 | 0 / 280 | 1.902x / 1.123x |

Every native full operation passes 3%. The short Milan DNA shallow-d1 encode flag
(+5.82%) clears in longer confirmation. All 90 longer encode/decode pairs on each
runner pass. Native DNA shallow-d0 decode is now +1.66%, versus +16.39% in the prior
longer run. Robotness shallow-d0/d1 encode clears on both runners. Every shared C
policy passes the full CI tables and the longer C checks.

The complete local 12-policy sweep (`bounded-six-v85-all-*`) has no >3% loss in
1,344 operations and all 672 actual streams match develop. AVX2 has 71/336 encode
and 11/336 decode gains >=20%; native has 51/336 encode gains and no decode gain
>=20%. Both complete 112-case local C sweeps pass, with maximum encoded-size growth
1.376%. Longer local C confirmation still flags HTML Exact encode at +3.38% and
JSON Exact decode at +4.47%; those prevent claiming the target complete.

`bounded-six-v85` skips nibble-table construction when the caller already knows
there are more than sixteen symbols. The native six-bit decoder reads exactly
48 packed bytes for each group of 64 symbols and has a separate width-specific
entry point. Existing scalar and all-output-offset oracles cover these kernels.
No CodSpeed case is added; longer CI confirmation always includes Robotness as
a ninth historical input and both x86 paired executables are retained as artifacts.

Subsequent local experiments keep the exact streams. `fused-flat-v89` fuses trusted
AVX2 root mapping/partitioning and unrolls native four-bit unpacking. Its AVX2 screen
has several 3–5% encode gains; the longer native JSON Exact C check passes at
+0.93%. HTML Exact encode remains +3.48%. Paired DP sweeps (`packed-pairs-v90`) and
sixteen-stripe histograms (`sixteen-hist-v91`) do not close that gap and are rejected.
Inlining the packed dispatcher (`inline-packed-v92`) also loses and is rejected.
`context-dp-v94` shares its fixed model inputs per level, reducing the row call to
five register arguments while keeping checked buffers and identical arithmetic.
`bounded-model-v95` bounds the contiguous live frequency range before its loop
and folds private histogram counts in u32 before the saturating u64 addition.

`trusted-pack-v97` removes redundant AVX2 rank masks under the existing valid-code
contract and specializes zero-base nodes to eliminate their subtraction. The
15 x 100ms C confirmations now pass: **HTML Exact encode +2.57%** and **native JSON
Exact decode +1.91%**. The C primitive selectors, source/binary/cache hashes,
raw observations and all four policies remain in `trusted-c-v97-*`. Source
verification checks all 44 Rust files against the frozen snapshot.

Validation passes: workspace/library tests (97), no_std (94), strict Clippy and
the ARM cross-check. All 97 AddressSanitizer tests pass at `trusted-pack-v96`;
`trusted-pack-v97-asan-equivalence.json` verifies the only difference is one
safety-documentation formatting line. Existing scalar pack/DP/merge oracles and
the extended fused-map oracle cover both native and capped AVX2 paths. The final
12-policy local sweeps and end-to-end CI at this candidate are still required.

## Narrow-alphabet validation and four-bit native decode follow-up

Profiling the exact previous executable puts unseen-symbol validation at roughly
35–46% of CounterID/IsRefresh sampled encoding. A nibble-unique alphabet now uses
one lookup and a full-byte comparison. Every seen symbol must have a different low
nibble; colliding alphabets retain the previous bitset path. Unused slots contain
a byte with a different low nibble, so they cannot falsely match an input.
AVX2 checks 128 bytes per group, while native AVX-512 checks 256. The independent
first-miss oracle covers collisions, high-bit symbols, unused slots, tails and
all input offsets modulo 32.

The native four-bit unpacker widens 32 input bytes into 64 symbol positions and
uses a repeated 16-symbol lookup. It eliminates the generic byte-spreading
permutation and reads exactly the packed bytes of each complete group. Prefix and
tail stores remain bounded. Existing independent bit-by-bit and all-offset decode
oracles cover it.

The `nibble-scan-v82-*` local screens compare with the current PR codec `9f51bfb`:
AVX2 has **16 additional encode gains >=20% in 80 pairs**, including sampled
IsRefresh +42–43% and CounterID +29–41%. Native has **11 additional encode gains
>=20% in 88 pairs**, including sampled IsRefresh +29–30%. Neither screen has a
>3% loss in either operation, and every actual stream matches. The 15 x 100ms
native C confirmation puts JSON Exact decode at **+1.79% elapsed time**, inside
the cutoff. These are incremental screens; the full fresh-develop and C sweeps
and the new end-to-end CI are still required.

Validation passes: 97 library tests, 94 no_std tests, workspace tests, strict
Clippy, all 97 tests under AddressSanitizer, and the ARM cross-check. The CodSpeed
inventory stays unchanged. Longer CI confirmation keeps MobilePhoneModel as an
eighth historical input, and diagnostic profiles include the two encode outliers.

The previous `9f51bfb` CI run (48148895982) passes build and benchmark jobs. Its full
paired sweep has 54/280 encode gains >=20% on each x86 runner, nine AVX2 decode
gains >=20%, and no full-sweep AVX2 flag. The longer confirmation still flags four
Milan encode cases at +3.04–3.28% (CounterID shallow-d0 and three IsRefresh policies);
every confirmed decode and every native operation passes. All longer C checks pass.
The full local 12-policy sweep at that source has no >3% loss in 1,344 operations:
64/336 AVX2 encode gains >=20%, 11 AVX2 decode gains, and 50/336 native encode gains.
Its local native C sweep still flags JSON Exact decode at +4.96%. All observations
remain in `repeated-lut-v74-*`, `lut-c-v74-*` and `flat-ci-*`.

Frame inlining and tighter/aligned workspaces did not establish the per-case target
and are rejected. Their source patches, raw timings and test results are preserved.
The inspected stream layouts show that CounterID shallow-d0 has a two-bit flat tree
followed by a constant tree, IsRefresh has a two-leaf bitmap, and JSON Exact spends
most of its symbols in four-bit flat nodes. Source and profile records retain the
reason for these new fast paths.

## Earlier 9f51bfb decoder and flag encoder follow-up

The new AVX2 six-bit flat unpacker right-normalizes each byte pair and removes a
shift from both AVX2 and SSE loops. Bitmap packing processes 128 bytes at once,
combining four comparison masks into two words and two population counts. Native
flat decoding repeats the symbol lookup table once per call, removing the per-group
index mask; the seven-bit two-table lookup already wraps its indices.

The isolated six-bit screen improves OS/DNA/NCI shallow-d0 decode by 5.7–8.0% versus
`a803922`. Isolated bitmap packing improves sampled IsRefresh encode by 2.4–2.9%.
The full capped-AVX2 develop comparison at `flat-right-v71b` has no >3% loss in 560
operations: **60/280 encode cases >=20% faster (peak 3.492x)** and **9/280 decode
cases >=20% faster (peak 1.243x)**. Every actual encoded stream matches.

The native lookup screen has no >3% loss in 100 operation measurements. Its longer
C test leaves **JSON Exact decode +3.40%**, so the target is still open. Full local
12-policy develop and four-policy C comparisons and new CI are in progress. Do not
infer a native 20% decoder gain from these small component changes.

The unchanged scalar oracles, all 96 library tests, workspace tests, all 93 no_std
tests, strict Clippy, AddressSanitizer (96 tests), and the ARM cross-check pass.
The longer CI confirmation now always includes IsRefresh and the OS/DNA/NCI flat
outliers alongside the three earlier historical inputs. No CodSpeed case is added.
Memory-expand tail changes, inline-assembly merges, eight-group native merges and
separate left cursors are rejected; every source patch and observation is retained.

## Earlier a803922 measurements

[End-to-end C/base/head run 48134478963](https://github.com/spiraldb/pivco/actions/runs/48134478963)
compares the retained zero/XOR AVX2 merge and inlineable no_std feature getter with
fresh develop `6952b3b`. Build/test/lint/docs/MSRV and all three benchmark runners pass.
The ordinary separate-process tables, longer C confirmations, and same-process
comparisons are all retained under `zero-ci-*`; they are distinct measurements.

| Actual CI runner | Encode cases >=20% faster than develop | Decode cases >=20% faster | Peak encode / decode gains |
| --- | ---: | ---: | ---: |
| AVX2, Milan | 54 / 280 | 9 / 280 | 3.183x / 1.270x |
| AVX-512, Sapphire Rapids | 52 / 280 | 0 / 280 | 1.831x / 1.098x |

The full same-process sweep has no >3% decode loss on either runner and no >3%
native encode loss. Milan flags five IsRefresh encode policies, +3.19–4.16% elapsed
time. The longer shared-buffer confirmation leaves **IsRefresh shallow-d3 encode
+3.079%**; all other confirmed operations pass. All 560 actual encoded stream pairs
are identical, and both versions roundtrip. These results establish substantial
20% wins, but do not establish the per-case target.

The ordinary C tables have no encode gap on either x86 runner. Milan has five short
run decode flags (Title PH/PHA/Auto, MR PH, X-ray PH); all pass the longer direct C
confirmations. Native has no short-run C flag. These original observations are
retained even where longer results pass. The actual job IDs are Milan
`147719148850`, Sapphire Rapids `147719148904`, and NEON `147719148482`.

The full local Granite Rapids comparison at this source covers all 280 default
input/mode pairs plus 56 ordered pairs per tier: all 672 streams match. Encode
wins >=20% are 53 default + 7 ordered on capped AVX2 and 41 + 5 on native.
Capped AVX2 has three shallow-d0 decode losses, confirmed with 15 x 100ms batches:
OS +5.66%, DNA +6.65%, NCI +7.33%. OS ordered PHA encode also confirms +4.36%.
All default encode cases and every native operation pass. See
`feature-clean-v66-fresh-*`, `feature-clean-v66-op-*` and
`feature-clean-v66-flagged-long-*` for every observation.

The ordinary-release, same-process local C sweep (`clean-c-v66-*`) uses the pinned
C commit and GCC 14.2.1, with no forced frame pointers on either side. Capped AVX2
passes all 112 shared cases for both operations. Native JSON Exact decode is
+5.43% in the full sweep and **+5.07%** in the longer 15 x 100ms confirmation;
previous HTML and Apache flags pass. Maximum encoded size growth versus C is
1.376%, and all encoded bytes are unchanged from develop.

[CodSpeed run 48134479113](https://github.com/spiraldb/pivco/actions/runs/48134479113)
compares this source directly with develop: 5 improved, 124 unchanged, no regression
alerts. Mixed Exact AVX-512 encode improves 23.13%; simulated CounterID encode is
2.1x and simulated AdvEngineID encode improves 27.4%. Its walltime runner warning
remains a limitation; the direct comparisons enforce this task's stricter cutoff.
The unchanged CI inventory remains 22 byte cases per runner (43 including integers).

Follow-up trials are kept separately. Adaptive four-stripe histograms, feature-record
caching, and four-state triangular doubling do not yield a useful gain and are
rejected. Source patches and raw samples preserve these observations. The new
six-bit unpack and bitmap-packing candidates pass independent scalar oracles;
full develop and direct C comparisons are in progress. A native memory-expand tail
candidate is being measured against the JSON gap. None of their component results
supersedes the complete measurements above.

## Decoder and dispatch follow-up methodology (historical)


The new AVX2 CV/VC kernel handles a zero leaf without a blend. For other constants,
it XOR-normalizes vector bytes before PSHUFB and XORs back afterward: cleared lanes
become the constant, while selected vector bytes recover their original values.
All source/output bounds and tail behavior are retained. The existing independent
bitmap oracle now checks both zero and nonzero constants at every byte alignment.

The isolated capped-AVX2 `zero-cv-v58-*` screen improves nine AdvEngineID decode cases
6.5–15.7%, with no >3% loss in 100 operation cases. The separate `xor-cv-v59-*` screen
improves MobilePhoneModel decode up to 3.2%, with no decode loss >3% in 70 cases;
its encode observations include three AdvEngineID losses versus that intermediate
source (3.53–9.35%), which remain visible and require comparison against develop.

The no_std CPU-feature getter is now inlineable, with first-call detection kept cold
and out of line. This lets callers read only the flags they use. The isolated
`feature-clean-v66-*` screen covers 28 input/mode pairs and both operations per tier,
with no >3% loss: AVX2 HTML Exact encode improves 1.78%, native Apache Exact decode
1.50%. All actual streams match. Full local/real-runner comparisons are pending.

Validation passes: 96 std library tests, 93 no_std library tests, workspace tests,
strict Clippy and all 96 library tests under AddressSanitizer. Rejected follow-ups
include masked DP tails, two-group DP batching, CV pipelining, and direct-byte
histograms; their full raw observations remain archived. The latter slows flag
encoding 33%, so production retains the existing histogram and DP implementations.

The latest ordinary-release local C sweep at the preceding `c94299b` source is
`sparse-ordinary-c-v55-*`. Its two gaps are HTML Exact encode +5.75% on capped AVX2,
and Apache Exact decode +7.05% on native. Fifteen-sample, 100ms-target confirmations
using those same immutable binaries retain HTML +5.75% and narrow Apache to +3.22%.
No C claim is inferred from the new component screens before rerunning C directly.

The real Milan profile uses the exact same executable hash as the earlier full
sweep. Its unchanged CV kernels have 327 identical normalized instructions apart
from table relocations. Isolated profile timings put both flagged decode workloads
within 0.6%; the full-sequence MobilePhoneModel loss reproduces in another run at
6.68%. These observations motivate the new kernel work; none is discarded.

The explicit CodSpeed draft-label run at `623da2b` compares directly with develop,
reports 6 improvements and 123 unchanged cases, with no regression alerts. Exact
check output is retained in `codspeed-623da2b-check.json`.

## Earlier c94299b end-to-end CI

[Run 48119843043](https://github.com/spiraldb/pivco/actions/runs/48119843043) measures
`c94299b` against `6952b3b`, including the retained sparse AVX2 merge. All benchmark
and build/test/lint/docs/MSRV jobs pass. The same-process full sweep records:

| Actual runner | Encode cases >=20% faster | Decode cases >=20% faster | Peak encode / decode gains |
| --- | ---: | ---: | ---: |
| AVX2, Milan | 54 / 280 | 9 / 280 | 3.036x / 1.346x |
| AVX-512, Sapphire Rapids | 46 / 280 | 0 / 280 | 1.810x / 1.103x |

Every encode case passes the 3% main-relative cutoff. Native also passes every decode
case. Milan's full sweep flags MobilePhoneModel shallow-d3 decode at +8.98% elapsed
time. The 15-sample, 50ms-target shared-buffer confirmation covers all ten policies of
four flagged/historical inputs (40 stream pairs); native confirms 30 stream pairs.
All actual streams match. Native has no confirmed >3% loss. Milan confirms three:
MobilePhoneModel shallow-d3 +9.20%, AdvEngineID PH-sampled +3.66%, and AdvEngineID
shallow-d2 +3.86%. Nine CounterID decode gains remain 32–35%. These gaps keep the
target open; all full and longer observations are retained in `ci-sparse-v55-*`.

The independent C sweep has all 112 shared encode cases within 3% on both runners.
Decode passes 111/112 on each ordinary sweep; MR PH on Milan (+8.49%) and JSON Exact
on native (+4.22%) both pass their longer C retests. No shared C gap remains in the
25 Milan / 38 native longer confirmations. Original tables and all process-based
main-relative flags remain archived alongside the shared-buffer results.

The final local `sparse-ci-v55-fresh-*` sweep uses ordinary release flags against fresh
develop and passes all 1,120 operation cases, with all 560 streams identical. It records
58/280 AVX2 and 40/280 native encode wins >=20% (maxima 3.450x / 1.916x), plus nine
AVX2 CounterID decode wins >=20% (maximum 1.240x). These are Granite Rapids results.

The subsequent constant-word tail trial (`sparse-zero-v56-*`) produces no useful
CounterID gain and flags one NCI shallow-d0 encode loss of 4.55%; it is rejected and
the production codec stays at `c94299b`. Its source patch and every sample are kept.
The next CI diagnosis samples the same uninstrumented paired executable on Milan,
so both versions retain their normal source and compiler flags.

[CodSpeed run 48119974050](https://github.com/spiraldb/pivco/actions/runs/48119974050)
also uploads all existing cases and reports no regression alerts, comparing `c94299b`
with the previous branch run `6ea7b0a`. Its exact check output is retained. The explicit
`bench/codspeed` label can now opt drafts into the ordinary PR comparison against
develop, avoiding that manual branch-run baseline selection.

## Earlier paired baseline

[Run 48115716397](https://github.com/spiraldb/pivco/actions/runs/48115716397) measures
`6ea7b0a` against `6952b3b`. The production codec is unchanged from `05c2c51`.
All jobs pass, including the independent build/test/lint/docs/MSRV workflow. The new
same-process comparison retains every physical-buffer pair and raw sample in
`ci-paired-v52-*-paired*`, with exact source/build/binary metadata alongside it.

| Actual runner | Encode gains >=20% vs develop | Peak encode gain | Main-relative losses >3% | Shared encode/decode within 3% of C |
| --- | ---: | ---: | --- | ---: |
| AVX2, Milan | 54 / 280 | 3.196x | 5 decode cases | 112 / 112 each |
| AVX-512, Sapphire Rapids | 48 / 280 | 1.822x | 0 / 560 operations | 112 / 112 each |

All 560 actual stream comparisons match byte-for-byte, and both decoders roundtrip.
The five Milan flags are AdvEngineID PH, PH-sampled, shallow-d3, shallow-d2 and
shallow-d1 decode, 3.68–4.29% more elapsed time. All encode cases and the other 275
decode cases pass. The original process-based sweeps and longer confirmations are
retained as `ci-paired-v52-*-ordinary-*`; their additional outliers are not discarded.
The target remains open while the Milan flags are investigated.

The full local identical-source control (`same-source-control-v52-*`) links the same
codec under both private package names and uses the same timing method. All 560
operation cases fall within 3%, with no false >=20% gain. This supports the large
measured gains, but small differences still need longer real-runner confirmation.

[CodSpeed run 48116021054](https://github.com/spiraldb/pivco/actions/runs/48116021054)
executes and uploads all three existing suites on simulation, AVX-512 walltime and
NEON walltime runners, including the unchanged 22 byte cases per runner (43 cases
including integer benchmarks). Its [analysis](https://app.codspeed.io/spiraldb/pivco/runs/6b183bbdfee76bde366379d1)
reports 7 improvements, 122 unchanged, and no regression alerts against `6952b3b`.
AVX-512 walltime gains include CounterID PHA +24.91% and mixed bytes Exact +20.45%.
The backend warns that it does not recognize these walltime hosts as Macro Runners;
its classification does not itself enforce this task's stricter 3% per-case cutoff.
The exact check output is archived in `codspeed-6ea7b0a-check.json`.

## Isolated sparse AVX2 merge follow-up

The new sparse CV/VC path skips shuffle and vector-source loads for constant-only
64-bit bitmap words. It is selected only for in-place nodes of at least 256 output
bytes with fewer than one vector symbol per 64 outputs (1.5625%). All loads still
use the physical source capacity as their bound, including malformed bitmaps.
The existing NEON density policy and AVX-512 kernels are unchanged.

The initial 1/8 density trial (`sparse-cv-v53b-screen*`) helps CounterID but loses
3.63–3.66% on two AdvEngineID decode cases, so that threshold is rejected. The
retained 1/64 trial (`sparse-tight-v54-full*`) compares against the previous optimized
codec in one process on the local capped-AVX2 host: all 280 encode and 280 decode
cases pass the 3% cutoff, all 280 actual streams match, and nine CounterID decode
cases improve by 21.87–23.81%. Source patches and build metadata retain both trials.
The measured production source differs from the final source only in comments;
later test changes strengthen sparse in-place coverage at every byte alignment.

All 96 library tests, workspace tests, strict Clippy and AddressSanitizer pass. The
existing alignment oracle now includes sparse masks and both in-place constant/vector
directions, while corrupted-count cases cross 256-byte and 1KiB boundaries. No new
CodSpeed case or benchmark name is added. The real-runner comparison and longer
confirmation results are reported above.

## Previous independent-process confirmation

[Run 48105010612](https://github.com/spiraldb/pivco/actions/runs/48105010612) compares
`d3d980c` with fresh `6952b3b` on actual Milan/Sapphire Rapids/Graviton3 hosts. All benchmark
and build/test/lint/docs/MSRV jobs pass. `ci-confirm-v49-*-head/base.tsv` retains all 280
existing cases per x86 tier. Matching summary JSON retains every timing and threshold flag.
The shared C policies are PH, PHA, Auto and Exact (112 cases per runner).

| Runner | Shared encode cases >=20% faster than develop | Encode within 3% of C | Decode within 3% of C |
| --- | ---: | ---: | ---: |
| AVX2, Milan | 26 / 112 | 112 / 112 | 112 / 112 |
| AVX-512, Sapphire Rapids | 12 / 112 | 112 / 112 | 112 / 112 |

Largest shared encode gains versus develop are 3.107x and 1.618x. Every shared encode/decode
case passes C on both x86 runners. Encoded size is unchanged from develop, with maximum
shared-mode growth versus C 1.376%. Full-sweep main-relative flags remain: Milan JSON PH
encode (3.63%), native X-ray Auto decode (3.59%), and sampled/shallow cases. All observations
remain in the summaries.

The longer independent retests in `ci-confirm-v49-*-long.json` cover 23 Milan and 18 native
cases, including every flag plus historical outliers. They use 11 samples with a 25ms batch
target, alternate head/base process order, and actually compare the encoded bytes (all 41
comparisons match, with SHA-256 digests). All shared-mode C retests pass. All native
main-relative retests pass. Milan still flags JPEG Auto decode (4.98%) and shallow-d1 decode
(7.65%), though both pass the ordinary sweep. The all-case main-relative cutoff is therefore
still under investigation.

## Same-process comparison of unchanged source trees

Both versions can now share exactly the same physical plaintext, encoded input, and output
allocations in one executable. The builder copies each source tree unchanged and changes only
its temporary package name, so both versions can link together. Metadata records source hashes,
compiler flags and binary hashes. The driver asserts actual stream equality and both roundtrips,
then alternates timing batches using the same buffers. Existing case names and policies stay
unchanged. This addresses process/allocator placement in the raw-copy outliers without changing
the codec or omitting the earlier measurements.

The local full run `same-process-v51-*-full*` covers 280 input/mode pairs and both encode and
decode on each tier: 1,120 operation cases, nine alternating samples with a 15ms batch target,
20,160 retained observations. Every one of the 560 stream comparisons is byte-for-byte identical.
There is no regression >3% in either operation on either tier. Encode gains >=20% occur in
55/280 capped-AVX2 and 37/280 native cases, with maxima 3.467x and 1.912x. Worst runtime
increases are 1.59% AVX2 and 1.25% native. These Granite Rapids measurements do not emulate
Milan or Sapphire Rapids.

A separate 15-sample, 100ms-target JPEG Auto/shallow-d1 retest using the same physical buffers
puts AVX2 decode differences at +0.005%/+0.056%; native improves 0.13%/0.22%. All encode
retests remain within 3%. The CI runs the same-process full comparison on both real x86
runners, alongside its ordinary C sweep and existing longer confirmations. Its completed
result and remaining Milan flags are reported above. No production codec change was
included in that measurement follow-up.

The original separate-executable local sweep `fresh-min-full*` and 15-sample retests remain
archived, including all three initial cutoff flags and their longer within-cutoff observations.
Local paired C sweeps `min-c*` retain nine 30ms-target samples per shared case: capped AVX2
has one HTML Exact encode gap (6.42%) and no decode gap; native has SearchPhrase Auto (3.53%)
and JSON Exact (6.01%) decode gaps and no encode gap. These are host-specific observations.

Milan profiles in `ci-confirm-v49-profiles.json` locate VV/CV merges as the decode hot spots;
JPEG is overwhelmingly in libc copy, with instrumented base/head times within 0.3%. These
separate instrumented runs are not headline timings. The isolated four-group decoder trial is
slower on Milan too (0.77–4.76% across its five cases), so no CPU dispatch change is shipped.
The temporary variant/profile CI steps have been removed after recording their results.

Rejected local follow-ups include multiplication hoisting, live-interval scans, shorter/medium
packed rows, prevalidated merge bounds, merge peeling/pipelining, a one-table shuffle and paired
bitmap words. Every measured loss remains archived. Production retains the tested eight-group,
two-table merge. CodSpeed's 22-case inventory and names are unchanged.

Historical results below retain measurements at each explicitly identified older snapshot.
They are superseded by the latest fresh-baseline run above.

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
