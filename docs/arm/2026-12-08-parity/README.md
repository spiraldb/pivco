# ARM per-case parity with the C reference

For the current PR results after the NEON follow-up, see [Wider NEON margins](../2026-12-08-neon-margin/README.md). This report preserves the initial implementation measurements.

This fresh implementation starts from `develop` at `a729162`. All measured changes preserve the exact encoded bytes. The goal is per-case encode time ≤ C, decode time ≤ C, and compressed size no more than 3% above C. Results apply to this Neoverse V2 host; they are not a guarantee for other ARM CPUs or unseen inputs.

## Worst cases, not averages

Each row covers 28 stored corpus inputs × four matching C modes (PH, PHA, Auto, Exact). Ratios are Rust time / C time; lower is faster. The maximum includes both forward/reverse selected-candidate sweeps and the final production-source sweep.

| Build | Slowest encode / C | Case | Slowest decode / C | Case | Cases behind C |
| --- | ---: | --- | ---: | --- | ---: |
| NEON | 0.9833 | silesia.sao/pha-exact | 0.9618 | silesia.x-ray/ph | 0 / 336 |
| SVE | 0.9899 | silesia.sao/pha-exact | 0.9502 | hits.Title/ph | 0 / 336 |
| SVE2 | 0.9910 | silesia.sao/pha-exact | 0.9513 | hits.Title/pha-auto | 0 / 336 |

Five additional 51-sample repetitions of sao Exact also pass: NEON 0.9798–0.9846× C, SVE 0.9914–0.9945× C, SVE2 0.9892–0.9939× C. The SVE/SVE2 encode margin is below 1% in some repetitions and should be rechecked on other machines.

Maximum size growth against C: **1.3759%** (hits.Robotness.u8/pha-exact). Every final stream equals its fresh-develop stream. The 112 configurations produce **79 distinct Rust streams, 78 C streams, and 81 distinct Rust/C reader pairs**; repeated decode timings are not independent workloads. Encode construction remains measured for every mode.

## Why each change is present

| Change | Isolated evidence |
| --- | --- |
| Reuse DP coefficients per level | `coeff` vs `base`: NEON sao Exact falls from 1.0023 to 0.9839× C time; x-ray Exact from 0.9955 to 0.9780. The original f64 expression and f32 rounding are preserved. |
| Keep full-width NEON DP stores under SVE | `dpstore` vs `base`: SVE2 x-ray Exact falls from 1.1427 to 1.0045× C time. LLVM had rewritten select/store pairs into masked SVE stores. |
| Bound the DP scalar tail to three candidates | `dptail` vs `combo`: SVE2 x-ray Exact falls from 1.0079 to 0.9825× C time. The final general sweep is 216 instructions in both NEON and SVE2 builds, versus 360 in baseline SVE2. |
| Exact NEON dominant-byte histogram | `hist` vs `base`: MobilePhoneModel PH takes 0.2603 vs 0.2783× C time on NEON. Misleading probes still count every byte, retain other repeated runs and saturate u64 totals. |
| Duplicate-aware SVE2 histogram | `hist` vs `base`: Title PH 0.9031 vs 0.9879× C; DNA Exact 0.7017 vs 0.7805× C. Four active word lanes work independently of hardware vector length. |
| Compact four-stripe histogram for suitable distributions | `dense4` vs `combo`: NEON x-ray Auto 0.9333 vs 1.0106× C. The final selector retains the run coalescer for sampled runs and eight stripes for broad alphabets. |

These screens use nine paired samples; the final all-case sweeps use 21. Component effects must not be multiplied. The unconditional compact histogram regressed run-heavy data and was rejected; eight stripes without the run coalescer and an eight-byte run loop were also rejected. The final encoder does not change tree selection, format, API, or compression settings. Decode implementation is inherited from current develop, where these cases already beat C.

## Local open-PR comparison

Every open PR in `pr-heads.json` is built from its exact fetched head and measured locally on NEON and SVE2 across the same 112 cases. These comparison sweeps use nine paired samples; inspect `timings.tsv` for individual cases and do not treat PRs with different streams as identical reader workloads. No change is imported merely because its PR wins an average.

| Snapshot | Build | Worst encode / C | Worst decode / C | Encode losses | Decode losses | Maximum size growth |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| pr118 | neon | 1.0333 | 0.9466 | 2 | 0 | 1.38% |
| pr118 | sve2 | 1.1386 | 0.9480 | 5 | 0 | 1.38% |
| pr119 | neon | 0.9980 | 0.9188 | 0 | 0 | 1.38% |
| pr119 | sve2 | 1.1219 | 0.9175 | 3 | 0 | 1.38% |
| pr120 | neon | 1.1010 | 0.8403 | 3 | 0 | 1.68% |
| pr120 | sve2 | 1.2777 | 0.8564 | 12 | 0 | 1.68% |
| pr123 | neon | 1.0158 | 0.9445 | 3 | 0 | 1.38% |
| pr123 | sve2 | 1.1422 | 0.9471 | 6 | 0 | 1.38% |
| pr128 | neon | 1.0179 | 0.9516 | 3 | 0 | 1.38% |
| pr128 | sve2 | 1.1392 | 0.9541 | 4 | 0 | 1.38% |
| pr129 | neon | 1.0147 | 0.9449 | 3 | 0 | 1.38% |
| pr129 | sve2 | 1.1404 | 0.9462 | 6 | 0 | 1.38% |

## Measurement and reproduction

- Hardware: Neoverse V2, 128-bit SVE, native SVE2. CPU 4 for timing; builds/tests on CPUs 8–11, without concurrent timed jobs.
- Rust 1.99.1, release, frame pointers, `target-cpu=neoverse-v2`; NEON `-sve,-sve2`, SVE `+sve,-sve2`, SVE2 `+sve,+sve2,+sve2-bitperm`. Library uses no_std for the timed builds.
- C reference 16b48fcf, GCC 11.5, `-O3 -DNDEBUG`, native NEON runtime dispatch, default codec configuration with 32 KiB blocks and no checksum. Rust uses its current defaults.
- 88,392,359 input bytes total. These are the complete stored benchmark files, including capped extracts, not every original untruncated source corpus.
- Alternating Rust/C batches of at least 5 ms, median of 21 samples. Reverse file and mode order for the second pass. Round trips checked on both sides; timed Rust output rechecked against its initial stream.
- Five additional 51-sample paired runs per build confirm sao Exact, the narrowest margin; all repetitions are in `final-sao-confirm.tsv`.
- The 22 existing CodSpeed cases and their names are unchanged. No ordered-tree C comparison is claimed: C has no ordered-tree mode. Optional sampled/shallow modes are outside the matching-mode gate.

Use the existing local runner for an independent reproduction (it also prints optional modes separately):
```bash
RUSTFLAGS="-C target-cpu=neoverse-v2 -C force-frame-pointers=yes -C target-feature=-sve,-sve2" \
PIVCO_BENCH_INPUTS=all PIVCO_BENCH_MAX_BYTES=0 PIVCO_BENCH_REQUIRE_C=1 \
PIVCO_VS_C_SAMPLES=21 PIVCO_VS_C_BATCH_MS=5 \
cargo +1.99.1 run --release -p pivco-bench --example vs_c > neon.tsv
```
Change target features to the SVE/SVE2 flags above for the other builds. Pin the resulting executable to one idle CPU when timing. The exact measurement harness and C shim are archived under [harness](harness); `run.py` records the original machine paths and compiler invocation. It is evidence, not a new CI benchmark suite. Isolated snapshots, binaries, complete counters and test logs are preserved locally at `/home/ec2-user/pivco-arm-results/per-case-2026-12-08`.

## Correctness checks

Validation results are recorded in `validation.txt`. Tests include independent scalar DP oracles with non-finite costs and overlapping rows, canaries around assembly destinations, adversarial histogram probes, duplicate SVE lanes, tails, saturation, native std/no_std, 2,000 requested Hegel cases per property, ASan, Clippy, x86/Wasm compile checks and Rust 1.91 MSRV. ASan cannot instrument inline assembly, so the destination canaries and scalar comparisons are required too. Native performance on other ARM CPUs, wider SVE hardware and x86 is not measured.

## Counter and assembly evidence

Five isolated repetitions of 300 encoder calls confirm the changes. Perf events were multiplexed (roughly 40–60% coverage); raw scaled counts and percentage changes are in [counters.tsv](counters.tsv). Instruction count does not fall in every case: the compact loop improves cycles despite executing more instructions.

| Build | Case | Cycle change vs develop |
| --- | --- | ---: |
| neon | silesia.x-ray/pha-auto | -7.97% |
| neon | silesia.x-ray/pha-exact | -6.77% |
| neon | silesia.sao/pha-exact | -2.13% |
| sve2 | silesia.x-ray/pha-auto | -8.78% |
| sve2 | silesia.x-ray/pha-exact | -19.35% |
| sve2 | silesia.sao/pha-exact | -10.55% |

Flamegraphs: [NEON x-ray Auto before](base-neon-silesia.x-ray-pha-auto.svg), [after](selected-neon-silesia.x-ray-pha-auto.svg); [SVE2 x-ray Exact before](base-sve2-silesia.x-ray-pha-exact.svg), [after](selected-sve2-silesia.x-ray-pha-exact.svg). The adjacent `.asm` files contain the complete general DP sweep from those measured binaries.

Implementation commit: `1e12db70b2405a812f070eb6b87feee613c19692`; implementation tree: `add49deba7d22b10c2c95ed5d03701d00a426a3b`. Source and executable hashes for every measured build are in [identities.json](identities.json).
