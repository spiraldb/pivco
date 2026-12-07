# Worst-C ARM follow-up, December 7

This follow-up reduces the Exact encoder losses on sao and x-ray. It rebases PR #119 onto develop `03b1a9f252af10c8a68e890945386e37a891e531` (including #121 and #122), then makes two tree-construction changes. The [prior round](../2026-12-07/README.md) remains historical evidence. **No broad additional 2× gain, universal improvement, or new decode win is claimed.**

The control is published commit `f4caafddf31b0b132a6a87ad269c81403f0e6ef2`, whose tree exactly matches local measurement control `b1ae0ee`. The [source aliases](source-aliases.json), [source/ELF hashes](builds.json.gz), and [final patch](patches/final.patch) identify every measured source.

## Worst cases against C

The previous Graviton3 CI report flagged sao decode (up to 1.12× C), x-ray encode (up to 1.13×), and Title decode (up to 1.11×). This machine is Neoverse V2 with 128-bit SVE; those decode losses do not reproduce here. Local baseline Exact encoding did lose to C on sao and x-ray. The table shows independent 31-batch Rust/C confirmations in opposite source orders. Ratios are **Rust time / C time**, lower is better; both observations are retained.

| NEON encode workload | Control / C, orders 1 and 2 | Final / C, orders 1 and 2 | Final cycles saved | Final instructions saved |
| --- | ---: | ---: | ---: | ---: |
| silesia.sao pha-exact | 1.0265 / 1.0196 | 0.9864 / 0.9868 | 3.73% | 11.01% |
| silesia.x-ray pha-exact | 1.0092 / 1.0095 | 0.9769 / 0.9747 | 3.03% | 10.51% |
| ref.cat-wiki.html pha-exact | 0.9486 / 0.9515 | 0.9301 / 0.9415 | 2.52% | 5.36% |
| silesia.x-ray pha-auto | 1.0080 / 1.0228 | 1.0014 / 1.0019 | 0.67% | 0.27% |

Sao/x-ray Exact now measure below C locally. X-ray Auto remains approximately tied and marginally slower in the confirmation; its sub-1% counter change is not a robust win. This does not establish that every Graviton3 CI tail is fixed.

## Why each change remains

1. Route wide ARM slot-DP rows through the existing eight-candidate NEON kernel and remove the redundant four-candidate kernel. Both load all overlapping inputs before storing in descending order. The new path keeps the provenance mask in vector registers. Isolating this change saves 1.60% sao Exact cycles and 0.97% x-ray Exact cycles, with 10.18% and 9.72% fewer instructions respectively. HTML cycles are essentially flat despite fewer instructions.

2. Compute the DP coefficient table once per level and reuse it across rows and selected chunks. The f64 expression and final f32 rounding are unchanged. Added on top of the eight-candidate change, it saves a further 2.16% sao cycles, 2.08% x-ray cycles, and 2.36% HTML cycles. Scalar, AVX2 and AVX-512 callers share the new table interface; their runtime performance was not measured.

The combined SVE2 results save 5.60% sao Exact cycles, 3.76% x-ray Exact cycles and 3.27% HTML Exact cycles. This is an improvement to shared tree construction in the SVE2 build, not a new SVE2 instruction claim. The existing duplicate-aware SVE2 histogram remains enabled.

Cost: the measured NEON executable `size` text field grows by 3,864 bytes (1,040,041 to 1,043,905); data shrinks by 72 bytes. Precomputation uses a nine-f32 local table. No wire layout, opcode, version, public API, default, or encoder choice changes in this follow-up. All 1,568 matrix stream observations match the control exactly, including across both ISAs. Existing optional speed/size choices remain available.

## Full sweep and remaining losses

Each source/build/order covers 28 stored corpus inputs × seven modes: PH, PHA, Auto, Exact, PH sampled, PHA sampled and shallow D3. These are the complete stored inputs, not the earlier ≤512 KiB prefixes; some stored inputs are themselves corpus extracts (Title and x-ray are 8 MiB). [Input sizes and hashes](environment.json) identify them. Reader summaries collapse identical actual streams: 145 Rust workloads, or 149 Rust/C stream pairs. Encode measurements remain separate because construction costs differ.

| Build | Encode GM speedup | Decode GM, distinct streams | Encode aggregate speedup | Decode aggregate, distinct streams |
| --- | ---: | ---: | ---: | ---: |
| neon | 0.9994× | 0.9954× | 0.9993× | 0.9905× |
| sve2 | 1.0014× | 1.0004× | 1.0061× | 1.0023× |

Speedup is control time / final time. GM averages per-workload ratios geometrically; aggregate divides summed control times by summed final times. These results are approximately flat overall, and the small NEON decode aggregate decline is visible above. The retention case is the targeted Exact encoder improvement.

Eight mode/operation rows initially looked over 5% slower. Every one was rerun with three alternating process pairs of at least ~1.5 seconds. None remained over 5% slower; the largest confirmed cycle increase was 1.01% (sao PH-sampled decode), with unchanged instruction count. [All flags and raw sweep rows](analysis.json) and [counter observations](paired-summary.json) retain the losses rather than filtering them out. Decode implementation is unchanged in this follow-up.

## Trials rejected

The screen used eight inputs and all seven modes. Speedups below 1 mean slower. Decode trial summaries use actual stream-pair hashes. These are screening observations, not a claim that each individual difference is statistically significant.

| Trial | Relevant screen result | Decision |
| --- | ---: | --- |
| [hist16](patches/hist16.patch) | 0.8979× encode GM | Simple u16 counters: reject |
| [hist16word](patches/hist16word.patch) | 0.9272× encode GM | u16 counters with word coalescing: reject |
| [hist8sve](patches/hist8sve.patch) | 0.9702× encode GM | Distinct-stripe SVE gather/scatter without HISTCNT: reject |
| [mergeptr](patches/mergeptr.patch) | 0.9181× decode GM | Advancing-pointer 128-output NEON merge: reject |
| [mergetbl](patches/mergetbl.patch) | 0.9588× decode GM | Explicit adjacent-register TBL2: reject |
| [dp16](patches/dp16.patch) | About flat versus eight-wide + coefficients | Extra unrolling did not justify retention |

All five histogram/merge trials preserved all 56 screen streams. Patches and [trial summaries](trial-summary.json) are evidence only. #124 was also measured natively: its eight-file screen was slower than this control overall; the four-tail-file comparison below is less negative. Native branch comparisons include the entire branch, so they do not isolate one proposed extraction.

## Every other open PR in the snapshot

The fresh local comparison covers Title, HTML, sao and x-ray × all seven modes. It does **not** rerun every corpus input for every PR. Each reference uses its native streams, with reader-pair deduplication. Heads are pinned in [heads.json](heads.json); previous broader comparisons remain historical. Speedup is reference / final.

| Reference | Encode GM (28 cases) | Decode GM (distinct pairs) | Final/reference aggregate size | Matching streams |
| --- | ---: | ---: | ---: | ---: |
| develop | 1.0685× | 1.1033× (24) | 0.9999990 | 21/28 |
| pr116 | 1.0489× | 1.0868× (24) | 0.9999990 | 21/28 |
| pr117 | 1.0769× | 1.1053× (24) | 0.9999990 | 21/28 |
| pr120 | 1.0383× | 0.8381× (25) | 0.9993476 | 0/28 |
| pr123 | 1.0667× | 1.0992× (27) | 1.0000711 | 10/28 |
| pr124 | 1.0645× | 1.0650× (24) | 0.9999990 | 21/28 |
| pr125 | 1.0613× | 1.0625× (24) | 0.9999990 | 21/28 |

[Each NEON trial versus every reference](trial-reference-summary.json) and [all matched per-case rows](trial-reference-rows.tsv.gz) also retain the independent dp8, coefficient, histogram and merge trials. The discarded SVE histogram experiment was screened only against the same-build SVE2 control. #120 remains materially faster at decoding this tail set and is not hidden by the other comparisons. It produces different streams in all 28 cases; its format/size tradeoffs are not imported here. #123 and #125 were measured at their snapshot heads as well. This candidate is not claimed to dominate every open PR.

## Counters, assembly and flamegraphs

The control sao Exact profile spends 32.45% of self samples in the four-wide sweep and 22.44% in histogram accumulation. The final eight-wide sweep has 30.85% of samples. Fractions alone do not prove speedups; fixed-call counters do. The Title decoder still spends about 61–63% in `merge_vec_vec_neon`, explaining why the failed merge trials were investigated.

- [Control sao Exact flamegraph](profiles/control-silesia.sao-pha-exact-encode.svg) and [final flamegraph](profiles/final-silesia.sao-pha-exact-encode.svg).
- [Control Title decode flamegraph](profiles/control-hits.Title-ph-decode.svg) and [final flamegraph](profiles/final-hits.Title-ph-decode.svg).
- [Control assembly](profiles/control-dp.asm.gz) contains the mask `fmov` to a GPR; [final assembly](profiles/final-dp.asm.gz) keeps the eight-lane provenance selection in vectors and loads precomputed coefficients.
- [Raw PMU CSV](pmu.csv.gz), [three-repeat counter summary](paired-summary.json), and [profile/binary identity](profiles/manifest.json).

## Validation and reproduction

Passed: 110 NEON/no_std unit tests; 116 std unit tests; four property tests with `HEGEL_TEST_CASES=2000`; four doctests; strict all-target/all-feature Clippy for pivco; x86 cross-target Clippy; wasm no_std Clippy; Rust 1.91 MSRV check. ASan passed all 116 unit tests and the four property tests. [Logs](validation) distinguish Rust 1.100.1 checks from Rust 1.99.1 performance runs. x86 was cross-compiled, not executed. Existing scalar-oracle DP tests still independently recompute coefficients, including shuffled candidate orders, overlaps, NaNs and infinities. No CodSpeed cases or names were added or changed.

Timings are pinned to CPU4, use Rust 1.99.1 release builds with frame pointers and `target-cpu=neoverse-v2`, and alternate Rust/C batches (nine median samples, ≥2 ms calibration per batch; the confirmation uses 31). Source order is reversed for the second matrix pass. NEON disables SVE/SVE2; SVE2 enables SVE/SVE2/bitperm. Both use no_std dispatch. C is commit `16b48fcf`, GCC 11.5, NEON, 32 KiB blocks, checksum off, effort 0 for Plain/sampled/shallow, 2 for Auto, 3 for Exact. C streams and library hashes are recorded. The Rust/C encoders each generate their native format. libc may use SVE in a NEON Rust build.

Some early matrix work overlapped compilation on CPU8–11; the isolated confirmation and PMU runs did not. PMU uses two user-space events at a time, with 100% scheduled counters, three repetitions, identical fixed call counts and alternating source order. It includes one-time input/encode/decode setup, so small differences are not treated as robust wins. Profiles use 499 Hz frame-pointer samples.

[Reproduction scripts](reproduce) retain the host paths: set `W` to the checkout, `D` to a scratch run directory and `R` to the C-library assets; set `RUSTUP_HOME` for the installed toolchains. Create `source`, `results`, `bin`, and `harness/src` under D. Copy `main.rs`/`build.rs` into the harness. Build control from its published commit; build the final source by applying `patches/final.patch`. Each trial patch applies directly to the same control. `run.py build NAME REF` freezes a source; omit REF only to include working src edits. Set `VARIANT=sve2` for the second build. Run `matrix-final.py`, then `paired.py`, `cstreams.py`, `profile.py`, `confirm-c.py`, and `analyze.py` serially on the timing core. `refs.py` records the snapshot; reproduce with the pinned heads rather than substituting current PR heads. Run `compare-trials.py` to reproduce each NEON trial versus every reference.

`timings.tsv.gz` has a `run` column identifying each original result filename. `streams.json.gz` maps those run names to actual Rust SHA256s; [C hashes](c-streams.json) map each C stream. `builds.json.gz` preserves each exact binary and source identity. Trial names such as dp8/dpcoeff/dp16 denote independent builds, not new public modes. The [evidence manifest](evidence-sha256.json) hashes the committed bundle. Raw perf data and binaries remain in the local `/tmp/pivco-worst` run directory; their hashes are committed.
