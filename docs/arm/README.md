# ARM byte codec review guide

This change combines measured byte-codec kernels and explicit encode/decode/size choices.
Defaults remain Plain with exact histogram planning. It is based on develop `03b1a9f`,
including #111's `ShallowDepth` and `TreeCache` APIs, #112's integer changes and #115's
x86 changes. Those merged features are inherited from develop; this PR's integer diff
only adapts the shared encoder scratch interface. The rebase also includes #121 and #122.

The table below states why each substantial part remains. Historical component measurements
compare with their immediate controls and **must not be multiplied together**. The fresh
comparison, independent trials and remaining losses are in the
[December 7 results](2026-12-07/README.md). The later
[worst-C follow-up](2026-12-07-worst-c/README.md) reduces sao/x-ray Exact encoding by
3–4% in NEON cycle checks, preserving every compared stream. Neither a universal win nor the requested broad
4× speedup has been established.

## Retained components

| Component and files | Useful work removed / capability added | Evidence and limits |
| --- | --- | --- |
| Four-group NEON merges, `src/simd/neon.rs` | Pipeline 256 output bytes; share popcounts; retain bounded tails and alias-safe order. | Repeated same-stream primary decode improvement 4.8–5.5%; Dickens cycles down 6.5–6.8%, instructions down 7.4–7.9%. |
| NEON fused three-leaf merge and sparse/constant paths, `src/codec/plan.rs`, `src/simd/{mod,neon}.rs` | Avoid materializing an intermediate child; fill or scatter sparse/constant regions. | Constant-span CounterID PH decode 1.45–1.69×, Fast PHA 1.32–1.34× against the preceding decoder; selected sparse policy improves broad decode. #77's fusion was already present before the last tail run; no extra +4.4% is claimed. Fusion is ARM-only; unmeasured AVX2/AVX-512 fused kernels were removed. |
| Ping-pong partition scratch and direct framing, `src/codec/encode.rs` | Reuse two buffers at all depths, compact left in place, avoid recursive body copies; specialize two-leaf/root-leaf/narrow roots. | Dickens encoder cycles down 2.51–3.27%, instructions down 1.87–2.19%; assembly removes recursive memcpy. Exact streams stay unchanged. Bounds/slack and overlap require review. |
| Exact Q31 rANS encode and packed decode tables, `src/bitmap_rans.rs`, `src/simd/neon.rs` | Replace lane division with exact rounded reciprocals; share packed scalar/SIMD tables; avoid duplicate retained tables and needless initialization. | Exhaustive reciprocal/table tests and cross-ISA stream equality. Compact tables remove 344,192 retained bytes and improve first-call decoding about 1.18–1.20×; warm throughput is approximately unchanged. Q31 and upstream AVX2 magic are deliberately separate. |
| Majority-constant rANS fusion, `src/bitmap_rans.rs`, `src/codec/plan.rs`, `src/simd/{mod,neon}.rs` | Emit decoded bitmap stripes directly into the constant-side merge, avoiding a materialized bitmap pass. | The current report separates the unrestricted trial from the guarded candidate. Fusion is gated to majority-constant nodes because dense vector sides regressed. Bounded buffers, malformed framing, aliases and nested plans are tested. Added code size and remaining register spills are explicit costs. |
| Uninitialized inline tree slots, `src/tree.rs` | Initialize only occupied node/length slots; keep rank lookup padding initialized and clear the previous active rank range on reuse. | Extracted separately from #116. Large-file averages are near flat; the current report includes a 1 KiB construction-overhead study and CounterID checks. This adds a small unsafe slice boundary, checked against tree/parser oracles and under ASan. |
| SVE gathers / SVE2 histogram, `src/simd/sve.rs`, `src/tree.rs` | Predicated rANS table gathers; duplicate-aware HISTCNT histogram updates. | Correctness tests cover duplicate keys, tails and histogram equivalence; emitted assembly contains HISTCNT. Runtime dispatch is gated. The current report compares NEON/SVE/SVE2 with std disabled, then measures std dispatch separately. Only Neoverse V2 with 128-bit SVE was measured. Rejected BDEP merge/flat-code trials are absent. |
| Lazy decoder storage and small stack decode, `src/bitmap_rans.rs`, `src/codec/{mod,plan}.rs`, `src/bytes/mod.rs` | Allocate/initialize only active bitmap/symbol ranges; direct output for leaves; avoid heap workspace for bounded small calls. | Intended allocation/initialization reductions, checked by malformed-input, tail, reuse and ASan tests; whole-codec gains include these changes. No isolated universal speedup is claimed for each allocation adjustment. |
| Iterative decode-only tree parsing, `src/tree.rs` | Build only decoder metadata using a bounded parent stack; reuse tree storage. | Same-stream overall decode +0.7–1.0%, ordered decode +2.4–3.3%; Mozilla cycles confirm improvement. Entry code grows; full parser remains structural oracle. |
| PH raw predictor and raw metadata compaction, `src/bytes/mod.rs` | Skip encoding only when an exact size/bound proves raw wins; omit unused trees for automatically planned all-raw streams. | Exact predictor tests cover empty branches/tails; payload bytes retained. Historical compaction shrank 57/1,120 streams, none grew. `tree()` can now expose a valid placeholder for all-raw data. |
| Joint optimizer kernels and Fast/FastDecode planner, `src/joint/{mod,fast}.rs`, `src/simd/neon.rs` | Faster bounded tree search, compact backpointers, short-row kernels and early Flat(8)/trivial exits; offer different tree shapes. | Historical terminal-state D3 encode +2.4–2.9% at identical streams; Exact DP profiles reduce Title instructions about 9%. Fast/FastDecode gains involve changed trees and may grow size. Plain does not execute joint DP. |
| Eight-candidate wide NEON DP and per-level coefficients, `src/joint/mod.rs`, `src/simd/{mod,neon,x86,x86_512}.rs` | Keep provenance selection in vectors; reuse coefficients across rows with unchanged rounding. | The [worst-C follow-up](2026-12-07-worst-c/README.md) isolates each component. Sao/x-ray Exact use 3.7%/3.0% fewer NEON cycles and 11.0%/10.5% fewer instructions. Broad averages are near flat; decode is unchanged; x86 runtime performance is unmeasured. |
| Raw predicate accumulator, `src/codec/{bits,spine}.rs` | Keep packed predicate state in registers instead of storing it for each byte. | Same-stream query suite about 1.018–1.019×, Mozilla 1.209–1.250×; Mozilla cycles about 19% lower. These are predicate gains, not full-decode gains. |
| Optional parallel byte APIs, `src/bytes/parallel.rs` | Independently encode/decode blocks using scoped workers; same output as sequential calls. | Six larger cached files: PHA 2.84× encode / 3.09× decode with up to eight workers. Includes thread startup; small inputs use fewer workers. This is multicore throughput. |
| Portable adapters, `src/int/encode.rs`, `src/simd/x86*.rs`, `src/inspect.rs` | Adapt shared partition scratch and container/tree interfaces so existing callers still work. | Integer changes are scratch/signature adaptations, not an integer feature port. x86 partition interfaces preserve overlap contracts; x86 compilation is tested, native x86 performance is unmeasured. |
| Tests and `pivco-bench/examples/profile.rs` | Verify unsafe kernel contracts and provide fixed-call PMU/assembly profiling. | Scalar oracles, malformed metadata, guard/tail/alias cases, sequential/parallel equality, all-ISA streams. No new CodSpeed cases or renamed benchmarks. |

[Historical selection evidence](selection-evidence.md) records controls, repeated observations,
regressions and limitations. [Historical artifact hashes](historical-manifest.json) identify
the included counter/memory summaries. These support retention decisions; they are not a
claim that every helper independently improves every workload.

## Optional speed/size choices

`HistogramSampling::{Conservative,Balanced,Fast}` uses 192/96/64-byte stratified slices,
checks for unseen symbols and retains an exact-count fallback. Balanced improved primary
encoding about 4–5% in its historical comparison. Smaller samples can choose different trees;
Fast can lose on some inputs. Upstream `with_sampled_histograms` keeps its distinct 4 KiB
sampler and segment guards. The setters select one policy; if fields are set manually,
`sampled_histograms` takes precedence. Both are off by default.

`JointEffort::Fast` permits 1.5% more modeled bits; `FastDecode` permits 3.5% and uses a
larger decode weight with a balanced fallback. These are model guards, not container-size
bounds. `Shallow(D0..=D3)` retains upstream's API. Exact and Plain remain available.

`with_adaptive_block_size(true)` only shrinks mixed raw/compressed Huffman PHA FastDecode
plans to 8 KiB blocks. Historical decode improves about 2.2–2.6% overall; Mozilla gains
1.69–1.74× with +0.2334% size. It is off by default and configured block size becomes an
upper bound. Trees and segment byte boundaries stay fixed.

The earlier directly paired PH Auto/Balanced point measured per-file geometric means of about
2.43× encode and 2.09× decode versus C, with aggregate size ratio 0.9998689. Only 12/28 files were individually
no larger. **C decode varies with input order:** whole sweeps ranged from about 1.91×
to 2.11×. Its cause has not been isolated; robust 2× decode at C size parity is unproven.
[Paired observations](tail-paired-summary.json) retain the variation.

## Parallel byte APIs

With `std`, use `compress_bytes_parallel`, `decompress_bytes_parallel`, their `_into`
variants, or `compress_bytes_with_tree_parallel_into`. Worker count is capped at 64 and
reduced for small inputs. Byte equality is tested against sequential encoding, including
unaligned append destinations and sampling. This feature adds API/maintenance cost and
is useful for larger inputs; it is not part of the single-core speedup claim.

## Format and API accounting

**No new wire layout, version, opcode or feature bit relative to current develop.**
Tree choices, raw decisions, optional block sizing and raw-tree compaction can change bytes.
All-raw automatic containers may expose a placeholder tree whose alphabet differs from the
input; supplied trees are preserved. Readers still validate unused tree metadata.

Relative to the older pre-rebase branch, develop #92 already changed the header from 18
to 24 bytes, moved features from byte 5 to bytes 16–19 and tree length from 16–17 to 20–21,
reserved bytes 5 and 22–23, and added 0–3 zero bytes before offsets for container-relative
alignment. Upstream kept version 1; old 18-byte containers are unsupported. This PR inherits
that incompatibility and fixes parallel writers to follow the current padding rules.

New public ByteOptions fields require updates to exhaustive struct literals. Prefer the
constructors/builders. FastDecode, histogram presets, adaptive sizing and parallel APIs are
additions. The crate-wide dead-code allowance and unused bitmap query helpers were removed;
test-only wrappers and architecture tables are gated narrowly.

## Reproduction and interpretation

Run the normal checks with `cargo fmt --all --check`,
`cargo clippy --workspace --all-targets --all-features -- -D warnings`,
`cargo test -p pivco --all-features`, and `cargo test -p pivco --no-default-features`.
The `profile` example supports fixed-call profiling; inspect its positional argument usage in
[source](../../pivco-bench/examples/profile.rs). Use `perf stat`, `perf record`, and `objdump`
on the same release binary, pinned to the same CPU. Do not mix instrumented CodSpeed timings
with wall time. [BENCHMARKING.md](../../BENCHMARKING.md) describes corpus acquisition and C builds.

The earlier upload sweep uses Rust 1.99.1, `target-cpu=neoverse-v2`, frame pointers, CPU 4,
28 mostly ≤512 KiB corpus prefixes, all supported PH/PHA efforts and ordered Plain, two
opposite orders. Every call is a warm-cache stateless API. C is pinned at `16b48fcf`, GCC 11.5,
NEON, effort 0, checksums off. Selected builds include NEON/no_std, SVE-only/no_std,
SVE2/std and SVE/std; current develop and open PRs use NEON/no_std and SVE2/std. Runtime SVE
may use SVE2 on this host. libc may use SVE even in the NEON Rust build.

Actual encoded hashes identify reader workloads; encoder construction costs remain separate.
The [initial evidence](2026-12-07/README.md) and [worst-C follow-up](2026-12-07-worst-c/README.md) include source heads, input/ELF hashes, raw rows,
stream hashes, checks, counter observations, assembly and flamegraphs. Historical files remain
labeled explicitly; the new report distinguishes cumulative gains from the further changes.
Historical full-file paired tails were sao PHA decode 0.9024× C time and x-ray PH encode
0.9596× C time; their longer 21-batch, ≥5 ms direct pairs are distinct from the broad sweep.
