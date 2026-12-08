# Per-case x86 optimization from fresh develop

Base: `a729162` (freshly fetched default branch, `develop`; this repository has no `main`).
The branch starts from this commit and retains its tree format, encoder policy, and AVX-512
packers. The target is every shared encode/decode case within 3% of C and encoded sizes within
3%, assessed individually. That target is **not yet established**; the initial baseline has
larger losses and full candidate/CI measurements are in progress.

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

## Validation and pending full evidence

The 87 std library tests (including scalar DP, exhaustive 16-bit merges, in-place/corrupt-count
merges and mutated/truncated containers) pass. No-default-feature workspace tests and doctests
pass. Strict all-target/all-feature Clippy passes. The full 28-input, six-mode, two-operation,
two-tier comparison with fresh develop is running, followed by seven-sample paired C sweeps.
C is pinned to `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, Release/O3 GCC 14.2.1, profiling off.
The baseline C sweep and all samples are already included. Every loss remains visible.

The `bench/vs-c` draft PR run measures the base and head end to end on actual Milan/Sapphire
Rapids/Graviton3 hosts; its results will be linked here. No CI performance result is claimed yet.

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
all compared sources. The full follow-up against develop and C, retests of every regression,
and a new end-to-end CI run are pending. The workspace std tests and strict Clippy pass.
