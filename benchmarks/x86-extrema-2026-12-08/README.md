# x86 encode/decode extrema

The candidate is frozen as `shallow-bounds-v100`, against develop
`850da03c8806daf834487ecd2065d4efb0d14d7a`. This repository has no main branch.
The target remains open until the complete local and end-to-end confirmations pass.

Each claimed win requires at least **1.20x throughput** (a 16.67% reduction in time).
Every comparable encode and decode case must take no more than **3% longer** than
develop or C, and encoded size must stay within **3% of C**. Results are evaluated
per input, mode and operation; averages do not establish this target.

The C reference is pinned to `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, using its
ordinary Release build, profiling disabled. C comparisons cover its four shared
Huffman policies on all 28 stored inputs. Ordered and shallow policies have no
matching C policy. Local develop sweeps cover all 12 policies, including ordered
modes; CI paired sweeps retain all ten existing policies.

## Candidate changes

AVX2 packs already-validated flat ranks without redundant masks and specializes
zero-base nodes. Trusted root mapping/partitioning is fused only below symbol 128:
sixteen lookup rows plus partition temporaries exceeded the AVX2 register budget
and caused sustained Milan shallow-encoder losses. Smaller lookups retain fusion.
Native four-bit unpacking handles four independent groups per loop, while native
six-bit unpacking reads exactly 48 input bytes per 64 symbols. All tails remain
bounded. Broad alphabets skip futile nibble-membership table construction.

Packed-DP model inputs are shared per level. Frequency-row live ranges are bounded
before their loops. Shallow-d3 normalized weights are at most 32767 per symbol;
with at most 256 symbols and maximum transition unit 178, complete path costs stay
below 2^31. Its redundant saturating arithmetic is removed. Broad shallow alphabets
reuse the stable packed-key radix sort without changing frequency/symbol order.

## Focused local results

These use the immutable candidate binaries on CPU 4 of a Xeon 6975P-C. Local AVX2
caps runtime AVX-512 dispatch; it is distinct from actual Milan CI. Native local
measurements are distinct from Sapphire Rapids CI.

| Confirmation, 15 alternating samples | AVX2 | Native AVX-512 |
| --- | ---: | ---: |
| Robotness shallow-d3 encode throughput vs develop, 50ms batches | 1.226x | 1.127x |
| HTML Exact encode elapsed time vs C, 100ms batches | +1.90% | — |
| JSON Exact decode elapsed time vs C, 100ms batches | — | +1.11% |

The candidate must still pass the full matrix. The preceding `a652294` run
[48172831648](https://github.com/spiraldb/pivco/actions/runs/48172831648) exposed
seven sustained Milan encode flags, MobilePhoneModel shallow-d1 decode at +4.92%,
and native Robotness shallow-d3 encode at +3.89%. Those results remain preserved;
passing workflow jobs alone does not establish the per-case target.

Profiles now run before timings on both x86 runners and include Robotness
shallow-d3 plus MobilePhoneModel shallow-d1. The latter catches the outstanding
decode flag; the previous Mobile shallow-d3 profile is closest, but their actual
streams differ (`e896377c5a5310e2` versus `572a177e02f80067`). No CodSpeed case or
benchmark name is added: the byte inventory remains 22 cases per runner.

## Correctness and provenance

Workspace/library tests (97), no_std tests (94), strict Clippy, AddressSanitizer
(97 tests) and the ARM cross-check pass. A separate comparison of **2,048 adversarial
histograms**, including u64::MAX and scaling boundaries, matches the old code
lengths and complete tree shapes. Its source and output are retained here.

The base/head driver links unchanged codec sources under private package names,
shares physical input/encoded/output buffers, alternates batch order, asserts
actual encoded-byte equality and checks both round trips. Metadata records source,
driver and binary hashes, compiler versions and flags. All 44 candidate Rust files
match the frozen snapshot. C uses the same plaintext and matched page offsets;
its separate streams and container sizes are retained.

Full final tables and CI confirmations will be stored alongside this README after
validation. Earlier filenames and results are in `history.tar.gz`, including raw
matrices, profiles, rejected source patches, metadata, logs and exact local
reproducer sources. `MANIFEST.tsv` inside the archive records each file's size and
SHA-256. The archive was read back and checked byte for byte before consolidation;
`history.json` records its hash. The preceding README is also inside the archive.

Use [BENCHMARKING.md](../../BENCHMARKING.md) for standard local and CI commands.
The stored corpus is capped at 8 MiB per byte input; measurements use each stored
file in full. Full mode sweeps stay local. CodSpeed retains its existing workloads.
