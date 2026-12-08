# Guarded fast byte trees and NEON decode

The opt-in `ByteOptions::fast()` preset reduces tree construction work and decode depth while using the existing wire format. Use `.with_pha(true)` for adaptive bitmaps. This work integrates develop through `850da03` (including #129, #136 and #138) into PR #134. Implementation commit: `819edf269287a26e7343bbef5ffa73fa4f25f173`.

The strict target was at most **0.75× C time for every configuration**, with mean time at most **0.90× C** and measured size overhead at most 3%. NEON clears the average and size targets, and 55 of 56 configurations clear both speed targets. **MR/fast-ph decode remains a narrow miss: 0.7501 and 0.7518 in the two final sweeps, or 24.82% less time at the worse result.** This report does not round that into a completed 25% time reduction. SVE2 clears all three targets in its single sweep.

## Final measurements

Lower time ratios are better. Worst ratios take the maximum across every final measurement, including both NEON sweep orders. Encode means give each of the 56 input/preset configurations equal weight. Decode means first pool identical Rust/C stream pairs, then give each of the **50 distinct reader pairs** equal weight; 56 configurations produce 48 distinct Rust streams and 47 C streams. The unpooled NEON decode mean is 0.4742, compared with 0.4842 after removing duplicate reader workloads.

| Build / options | Worst encode / C | Worst decode / C | Mean encode / C | Mean decode / C | Maximum size / C |
| --- | ---: | ---: | ---: | ---: | ---: |
| NEON Fast PH/PHA, two sweeps | 0.7334 | 0.7518 | 0.4573 | 0.4842 | 1.0290 |
| SVE2 Fast PH/PHA, one sweep | 0.7182 | 0.7432 | 0.4540 | 0.4766 | 1.0290 |

NEON therefore saves **26.66% encode time in the worst case**, **24.82% decode time in the worst case**, and **54.27% / 51.58% on average**. The limiting inputs are Robotness encode and MR decode. Maximum measured size overhead is 2.90% on Apache logs. See [per-case.tsv](per-case.tsv) for all 56 configurations and [timings.tsv](timings.tsv) for every screen and final run, including rejected experiments.

Existing PH/PHA/Auto/Exact remain available. A separate 112-configuration NEON sweep preserves every encoded byte from current develop and improves the worst ratios from 0.9932/1.0011 to 0.9355/0.8886 for encode/decode. Those standard options do **not** meet the new 25% target; the larger margins require the Fast preset. The previous [NEON report](../2026-12-08-neon-margin/README.md) and [open-PR comparisons](../2026-12-08-parity/README.md) remain historical evidence, rather than measurements of this new preset.

## What is retained and why

- **Guarded Fast tree selection.** Start from plain Huffman, then search flat-subtree skeletons with 8/16/32 slots. A candidate must stay within 3% of the plain tree's modeled raw code bits. Small alphabets retain plain Huffman. Broad alphabets try a deeper skeleton first; a majority symbol reserves its depth-one leaf and searches only the other half. The stronger majority split penalty improves MR encode and NCI decode in the recorded majority screen. Short, broad, skewed samples use exact counts and plain trees to avoid rare-symbol inflation. Existing presets keep their policies.
- **Dense NEON tree-cost updates and cost-only traceback.** Four lanes update the same min-plus recurrence. Unreachable states stay saturated. Sparse states and residual indices remain scalar. Recovering predecessors in original transition order preserves ties without updating a second choice table. All 28 existing Shallow(D3) streams match the prior implementation exactly.
- **Shorter NEON rANS dependency chains.** Process 16 states before the next half, extract masked table indices directly in GPRs, and shift only states needing renormalization. The checked tail remains in place. These changes preserve every encoded stream and decode the same state/word sequence.
- **Retain the eight-stripe histogram fallback.** Current develop's unconditional four-stripe fallback regressed Robotness on this V2 host. The earlier distribution-based dispatch still uses four stripes where appropriate; its repeated/broad fallback again uses eight stripes. Counts remain exact. The other current-develop ARM, integer and x86 changes are integrated.

The Fast size budget applies to the planning histogram's raw code bits. Sampling, padding, segment selection and PHA payloads can change final size; it is **not a universal 3% container-size guarantee**. The final size limit was checked on every stored benchmark input.

## Component evidence

Five counter repetitions per row, pinned to CPU 4, with 100% event coverage. Each before/after pair emits identical bytes; initialization is amortized over thousands of calls. Full counts, variation and coverage are in [counters.tsv](counters.tsv).

| Isolated comparison | Workload | Cycles saved | Instructions saved |
| --- | --- | ---: | ---: |
| Dense NEON costs vs scalar costs, same Fast policy | cat-wiki Fast PH encode | 11.51% | 19.39% |
| New vs original rANS decoder, same Fast stream | SearchEngineID Fast PHA decode | 7.88% | 1.70% |
| Eight vs upstream four-stripe fallback, same stream | Robotness Fast PH encode | 7.80% | 6.96% |

Flamegraphs: [scalar tree costs](scalar-dp.svg), [NEON tree costs](simd-dp.svg), [original rANS](old-rans.svg), [new rANS](new-rans.svg). Hotspot tables and complete rANS assembly before/after are adjacent files. The rANS change is essentially neutral on x-ray; it is retained for the measured SearchEngineID improvement, not claimed as a universal decoder gain.

Rejected experiments include wider constant-side merge pipelines, TBX/XOR merges, a 1 MiB merge lookup, fused three-leaf paths, many histogram unroll/stripe variants, larger global segments, and unguarded shallow policies. A 256-byte constant-side merge retired fewer instructions but increased MR/NCI cycles by about 9%. The large lookup similarly reduced instructions while increasing cycles. Eight-state rANS scheduling, vector-prefix renormalization and the revised 32-state schedule did not beat the retained 16-state schedule. A blanket 3.5% planning budget enlarged DNA and numeric outputs too much. Raw screens are preserved so instruction reductions and favorable single-run ratios are not mistaken for useful changes.

## Correctness and compatibility

- 89 unit tests pass on std, NEON, SVE and SVE2 builds; four property tests use 2,000 requested cases each and now include both Fast presets.
- The new min-plus oracle covers lane/tail lengths, unreachable and saturating costs. Tree tests check bounded symbols, huge counts, serialized trees, the raw-bit budget and cross-SIMD consistency. rANS tests cover 16/32-byte scheduling boundaries and truncated streams; sampled-segment tests include rare symbols.
- ASan, strict workspace Clippy with and without std, x86 and Wasm compile checks, Rust 1.91 MSRV, formatting and diff checks pass. See [validation.txt](validation.txt).
- All 56 final Fast streams decode with both the previous PR reader (`59a0cf5`) and current develop reader (`850da03`). NEON and SVE2 emit identical Fast streams. The 112 standard streams match current develop, and the 28 Shallow(D3) streams match the previous PR. Hashes are in [streams.tsv](streams.tsv), [old-readers.json](old-readers.json), and [shallow-d3-compat.json](shallow-d3-compat.json).

**Wire-format changes: none.** Public API additions are `ByteOptions::fast()` and `JointEffort::Fast`. No CodSpeed case or existing benchmark name changes.

## Environment and reproduction

Neoverse V2, SVE vector length 128 bits, Rust 1.99.1 release, frame pointers enabled. NEON codec builds use `-C target-cpu=neoverse-v2 -C target-feature=-sve,-sve2`; SVE2 uses `+sve,+sve2,+sve2-bitperm`. Libc may independently select its own memory kernels. C is pinned to `16b48fcf`, GCC 11.5 Release `-O3 -DNDEBUG`, with its runtime primitives verified as NEON. Both use 32 KiB blocks without checksums. The 28 stored inputs total 88,392,359 bytes, with large stored inputs capped at 8 MiB; these are not claims about whole uncapped corpora or other CPUs.

Each final case uses 21 alternating Rust/C samples, each calibrated to at least 5 ms. NEON repeats the complete sweep in reverse input/mode order. Roundtrips and deterministic output are checked outside the timed batches. C timings can vary between processes and linked binary layouts; the report retains all repetitions and reports conservative worst ratios. The MR shortfall is smaller than typical process variation, but remains a measured miss.

[harness/](harness/) contains the exact benchmark and collection scripts. Follow the [original setup](../2026-12-08-parity/README.md#measurement-and-reproduction), then use `fast.py run major12 options` with `SAMPLES=21`, `REP=1` or `REP=2`, and `VARIANT=neon` or `VARIANT=sve2`. `run.py run major12 all` runs standard modes. Scripts use the recorded host paths; adjust `W`, `D`, and `R` together for another checkout. Source, binary, input and compiler identities are in [identities.json](identities.json). The exact snapshots, selected binaries, raw profiles, logs and rejected experiment sources are archived at `/home/ec2-user/pivco-arm-results/neon-fast-2026-12-08`.
