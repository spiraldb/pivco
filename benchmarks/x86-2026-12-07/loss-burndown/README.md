# Fresh-develop x86 loss follow-up

Rebased onto develop `c8a7e3ec09277fcf6c44c6405cc2a7258852455b` (#121). Measured x86 source: `candidate-loss-final-v44`, root SHA256 `d9bbde4e02b7b0e0cda6023efbfb5b3f13297d63308854783ba2768a4ef859b8`. Checkout V49 adds only the NEON prefix fix; its root SHA256 is `aa18251bff0aa2300d0b87d7c2e57d2776b8144e8ef9d15bf4db9a1c09205607`. The earlier V35 bundle remains labeled with its original baseline.

Measurements use this Intel Xeon 6975P-C (Granite Rapids), CPU 4 and fixed argv[0]. v3 disables AVX-512 dispatch and libc extensions; native v4 retains optional host extensions. This does not emulate Milan or Sapphire Rapids. The `bench/vs-c` label requests those CI runners; their results are separate evidence.

## Retained change

Keep medium AVX2 slot-DP rows and traceback paths in two/four YMM registers across chunk powers. Literal group indices permit register allocation, and descending group updates preserve the scalar 0/1 sweep. Multiplication/addition order and encoded streams are unchanged. Existing one-register and large memory-row paths remain. The measured V44 library differs from the rebased V36 library only in `src/simd/x86.rs`. The subsequent V49 change is confined to the target-gated `src/simd/neon.rs`; all 336 corpus streams match V44 in size/hash in the V49 smoke check.

Final-source isolated screen: **1.0137x** AVX2 encode geometric mean across 52 cases, all byte-identical. Target Exact speedups: silesia.sao 1.0344x, silesia.x-ray 1.0500x, ref.cat-wiki.html 1.0664x.

| Controlled Exact encode | Time speedup | Cycle reduction factor | Instruction reduction factor | Flamegraphs |
| --- | ---: | ---: | ---: | --- |
| sao-exact | 1.0271x | 1.0257x | 0.9940x | [before](latest-roi-flame-sao-exact-candidate-loss-base-v36.svg) / [after](latest-roi-flame-sao-exact-candidate-loss-final-v44.svg) |
| xray-exact | 1.0445x | 1.0431x | 0.9946x | [before](latest-roi-flame-xray-exact-candidate-loss-base-v36.svg) / [after](latest-roi-flame-xray-exact-candidate-loss-final-v44.svg) |
| html-exact | 1.0568x | 1.0575x | 0.9927x | [before](latest-roi-flame-html-exact-candidate-loss-base-v36.svg) / [after](latest-roi-flame-html-exact-candidate-loss-final-v44.svg) |

Controlled runs retire about 0.5–0.7% more instructions while reducing cycles. The AVX2 DP symbol grows from 1,410 to 4,492 bytes; both helper specializations inline. That instruction footprint is the tradeoff for eliminating repeated row/path memory traffic.

Counters cover only the measured operation after fixture setup/warmup: five alternating >=250ms repetitions per source. Six cycle flamegraphs use >=1.5s regions. Static assembly is available [before](assembly-v3-before.txt) and [after](assembly-v3.txt); instruction occurrences there are not dynamic retired counts.

## Full local results

Ordinary comparisons use all 28 files × 6 modes (168 cases/operation/tier), three alternating >=20ms samples and verified roundtrips. Speedups are paired baseline-time/candidate-time, then geometric means.

| Tier | Encode vs fresh develop | Decode vs fresh develop | Screen flags >5% slower |
| --- | ---: | ---: | ---: |
| v3 | 1.4894x | 1.2132x | 9 encode / 2 decode |
| v4 | 1.6268x | 1.1121x | 3 encode / 28 decode |

All rows remain in `ordinary-comparison.json`. Every flag was retested with seven alternating >=80ms repetitions per source: **39/42 remain over 5% slower** (`regression-check.json`). The wire/memory tradeoffs remain documented in the parent bundle and BENCHMARKING.md; overall speedups do not erase those regressions.

C comparison: pinned `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, GCC 14.2.1, O3/Release, profiling off, four shared Huffman modes, all 112 cases/tier. Same-process Rust/C batches alternate first side; five samples targeting 15 ms per side. C uses `x86_avx2_intel` or `avx512_spr_gnr`.

| Source / tier | Encode speedup over C (GM) | Decode speedup over C (GM) | Encode losses /112 | Decode losses /112 |
| --- | ---: | ---: | ---: | ---: |
| fresh develop / v3 | 1.4488x | 1.3404x | 7 (5 >5%) | 18 (2 >5%) |
| fresh develop / v4 | 1.1057x | 1.3759x | 39 (26 >5%) | 38 (17 >5%) |
| final / v3 | 1.8632x | 1.6829x | 1 (0 >5%) | 0 (0 >5%) |
| final / v4 | 1.4831x | 1.5766x | 2 (0 >5%) | 14 (4 >5%) |

These are geometric means, not aggregate throughput. `c-comparison.json` also records summed C/Rust time ratios. Encoded-size GM versus C is 0.930019; worst growth 1.6782%, and only 39/112 cases are equal or smaller. All 224 actual C-paired Rust streams match ordinary executables in size/hash (`wire-proof.json`).

## Requested cases

Time below is Rust/C: **below 1 is faster**. Fresh develop and final use the same local method; values from different CI CPUs must not be mixed into this table.

| Tier | Input | Mode / operation | Fresh develop / C | Final / C |
| --- | --- | --- | ---: | ---: |
| v4 | ref.chinese_text.txt | ph / encode | 1.5430x | 0.7982x |
| v4 | silesia.sao | pha-auto / encode | 1.2984x | 0.9440x |
| v4 | ref.cat-wiki.html | pha-auto / encode | 1.1992x | 0.6104x |
| v4 | ref.cat-wiki.html | ph / encode | 1.1380x | 0.5675x |
| v4 | ref.source_c.c | ph / encode | 1.1413x | 0.8611x |
| v4 | ref.source_c.c | pha / encode | 1.0829x | 0.8397x |
| v4 | silesia.x-ray | pha-auto / encode | 1.2400x | 0.9019x |
| v4 | ref.json_api.json | ph / encode | 1.1836x | 0.6858x |
| v4 | ref.csv_numeric.csv | ph / encode | 1.1239x | 0.9098x |
| v4 | ref.dna_fasta.fa | ph / encode | 1.1419x | 0.9206x |
| v4 | hits.SearchPhrase | pha-auto / decode | 1.1583x | 0.9568x |
| v4 | hits.SearchPhrase | pha / decode | 1.1457x | 0.8724x |
| v4 | hits.SearchPhrase | pha-exact / decode | 1.0873x | 1.0579x |
| v4 | hits.URL | pha-exact / decode | 1.1344x | 1.0991x |
| v4 | ref.cat-wiki.html | ph / decode | 1.0928x | 0.7038x |
| v4 | ref.json_api.json | pha-exact / decode | 1.1225x | 1.0274x |
| v3 | silesia.sao | pha-exact / encode | 1.1723x | 1.0139x |
| v3 | ref.cat-wiki.html | pha-exact / encode | 1.2142x | 0.9341x |
| v3 | silesia.x-ray | pha-exact / encode | 1.0757x | 0.9537x |
| v3 | silesia.mozilla | pha-exact / encode | 0.8841x | 0.7778x |
| v3 | hits.Title | pha / decode | 1.0173x | 0.6215x |
| v3 | hits.Title | ph / decode | 1.0184x | 0.6333x |
| v3 | hits.URL | pha-exact / decode | 1.1080x | 0.9199x |
| v3 | hits.URL | pha-auto / decode | 1.0379x | 0.8774x |
| v3 | silesia.sao | pha / decode | 1.0175x | 0.6863x |
| v3 | silesia.x-ray | pha-exact / decode | 1.0302x | 0.8772x |
| v3 | silesia.x-ray | ph / decode | 1.0065x | 0.8121x |
| v3 | silesia.x-ray | pha-auto / decode | 1.0166x | 0.9461x |
| v3 | silesia.x-ray | pha / decode | 1.0023x | 0.8177x |
| v3 | silesia.mr | ph / decode | 1.0582x | 0.7707x |

## Remaining local C losses

Every slower case is listed, including sub-5% differences that may be noise.

| Tier | Input | Mode | Operation | Rust / C time |
| --- | --- | --- | --- | ---: |
| v3 | silesia.sao | pha-exact | encode | 1.0139x |
| v4 | hits.OS.u8 | ph | encode | 1.0483x |
| v4 | hits.Robotness.u8 | ph | encode | 1.0353x |
| v4 | hits.URL | pha-exact | decode | 1.0991x |
| v4 | silesia.x-ray | pha-auto | decode | 1.0750x |
| v4 | hits.SearchPhrase | pha-exact | decode | 1.0579x |
| v4 | ref.log_apache.log | pha-exact | decode | 1.0576x |
| v4 | hits.URL | pha-auto | decode | 1.0416x |
| v4 | ref.source_c.c | pha-exact | decode | 1.0412x |
| v4 | silesia.x-ray | pha-exact | decode | 1.0357x |
| v4 | hits.Title | pha-exact | decode | 1.0348x |
| v4 | silesia.dickens | pha-exact | decode | 1.0289x |
| v4 | ref.json_api.json | pha-exact | decode | 1.0274x |
| v4 | silesia.sao | pha-exact | decode | 1.0274x |
| v4 | silesia.sao | pha-auto | decode | 1.0201x |
| v4 | silesia.nci | pha-exact | decode | 1.0195x |
| v4 | silesia.nci | pha-auto | decode | 1.0142x |

## Isolated experiments

Each measured label is immutable. Screens use whole inputs, five alternating samples, verified roundtrips and actual stream hashes. Encode screens cover 52 cases/tier; native decode screens cover 40 cases. Rejected probes are excluded from production.

| Probe | v3 speedup | Native v4 speedup | Decision |
| --- | ---: | ---: | --- |
| probe-native-merge4-v37 | — | 0.9969x | Rejected: no useful win or regressions |
| probe-preweight-dp-v38 | 0.9952x | 0.9712x | Native result invalid: omitted weighted-register propagation; corrected in V41 |
| probe-native-memmerge-v39 | — | 0.9841x | Rejected: no useful win or regressions |
| probe-dp-unreachable-v40 | 0.9945x | 0.9941x | Rejected: no useful win or regressions |
| probe-preweight-fixed-v41 | 0.9937x | 0.9961x | Rejected: no useful win or regressions |
| probe-dp-load-extra-v42 | 1.0024x | 0.9991x | Rejected: no useful win or regressions |
| probe-dp-noop-chunks-v43 | 0.9664x | 0.9977x | Rejected: no useful win or regressions |
| probe-native-indexed-expand-v45 | — | 0.9892x | Rejected: no useful win or regressions |
| probe-avx2-register16-v47 | 1.0109x | 1.0010x | Two-register control, extended by V48 |
| probe-avx2-register32-v48 | 1.0149x | 0.9964x | Retained as the two/four-register final implementation |

## NEON CI regression fix

The previous PR CI runs failed the existing exact-prefix oracle: `known=0, len=64, cap=0` returned 64 hits instead of 1 on ARM. Move the threshold check into the NEON per-byte hit loop, matching scalar/x86 semantics. The post-fix AArch64 cross-check passes. Native ARM unit/ASAN validation awaits CI; it has not been run locally. This ARM-only fix is recorded separately from all V44 x86 performance measurements.

## Validation and reproduction

The V44 x86 source (unchanged by the V49 NEON fix) passes std/no_std unit, property, nullable-cache integration and doctest suites; capped-v3 release tests, capped-v3 ASAN both ways, strict Clippy both ways and Rust 1.91 checks pass. The DP oracle compares row costs bit-for-bit and traceback bytes against scalar code, with widths covering every register boundary. Source identities and log digests are in `source.json` and `checks.json`. No final-source MSAN, ARM runtime or CI timing result is claimed here. The 22 CodSpeed cases and names are unchanged.

Use a new label/result stem on each run; the collectors reject source changes under an existing measured label.

```bash
python3 scripts/compare-open-prs.py prepare --label review-current \
  --baseline c8a7e3ec09277fcf6c44c6405cc2a7258852455b
python3 scripts/compare-open-prs.py build \
  --versions base-c8a7e3ec review-current --tiers v3 v4
PIVCO_BENCH_MAX_BYTES=0 python3 scripts/compare-open-prs.py bench \
  --versions base-c8a7e3ec review-current --suite all \
  --ms 20 --repeats 3 --result review-current-whole
python3 scripts/compare-c-baseline.py --versions review-current \
  --tiers v3 v4 --max-bytes 0 --samples 5 --ms 15 --result review-current-c
```

The exact local collector/probe sources are archived in `collector-source.json.gz`. Binary hashes, raw paired-C samples, ordinary observations, isolated screens, counters and flamegraphs are retained alongside the summaries.
