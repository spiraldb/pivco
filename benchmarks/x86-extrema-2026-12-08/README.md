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
