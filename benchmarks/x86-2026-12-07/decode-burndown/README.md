# Remaining x86 decode losses: controlled follow-up

This round rebases the existing implementation onto develop `03b1a9f252af10c8a68e890945386e37a891e531`
(#122). Develop's library source is identical to the earlier measured `c8a7e3e` base; #122
changes the benchmark report. The production library remains SHA-256
`aa18251bff0aa2300d0b87d7c2e57d2776b8144e8ef9d15bf4db9a1c09205607`.
**None of this round's 17 measured prototypes was added to production.**

## Remaining losses on the actual CI CPUs

The [last completed comparison](https://github.com/spiraldb/pivco/actions/runs/47887880892)
measured PR head `9bfd0f1`, whose library is unchanged by this rebase. These are elapsed-time
ratios, Rust / C; values above one are slower. They are separate from the Granite Rapids
experiments below.

| CPU | Encode losses /112 | Decode losses /112 | Largest decode losses |
| --- | ---: | ---: | --- |
| Milan, AVX2 | 0 | 5 | URL Exact 1.1253x; Title Exact 1.0454x; X-ray Auto 1.0387x |
| Sapphire Rapids, AVX-512 | 1 | 10 | URL Exact 1.0864x; X-ray Auto 1.0853x; SearchPhrase Exact 1.0691x; JSON Exact 1.0615x |

All ten originally requested AVX-512 encode outliers and all four AVX2 Exact encode outliers
beat C in that completed run. This does not imply that every mode/corpus beats C. Earlier
compression tradeoffs, wire changes and regressions against develop remain documented in the
[parent evidence](../loss-burndown/README.md).

## Local screens

Intel Xeon 6975P-C Granite Rapids, CPU4, fixed argv0, whole inputs, five alternating samples.
Every candidate passes the existing library tests before timing. Each decode comparison
verifies identical encoded hashes and sizes across its sources. All 11,400 observations are
retained in the compressed JSONL files; medians and every case are in `local-screens.json`.

The table gives geometric means of baseline / prototype elapsed time across 40 decode cases
per measured tier. Values above one mean faster. Blank tiers were not measured. The local v3
cap disables AVX-512 dispatch; it does not emulate Milan. Host v4 includes optional extensions
beyond the minimum x86-64-v4 set.

| Prototype | v3 decode | v4 decode |
| --- | ---: | ---: |
| probe-shuffle-broadcast-v51 | 1.0001x | 1.0009x |
| probe-expand-or-v52 | 1.0002x | 0.9917x |
| probe-cursor-index-v53 | 0.9425x | 1.0006x |
| probe-avx2-window-v54 | 1.0000x | — |
| probe-tree-setbits-v55 | 1.0001x | 1.0050x |
| probe-nibble-stripes-v56 | 1.0013x | 1.0032x |
| probe-tree-buckets-v57 | 1.0010x | 1.0011x |
| probe-cold-errors-v58 | 1.0003x | 1.0014x |
| probe-raw-arena-inline-v59 | 0.9976x | 1.0027x |
| probe-merge-tails-v60 | 1.0011x | 0.9995x |
| probe-separate-leaves-v62 | — | 1.0018x |
| probe-leaf-masked-tail-v63 | — | 1.0030x |
| probe-leaf-expand-v65 | — | 1.0007x |
| probe-leaf-expand-tail-v66 | — | 1.0039x |
| probe-leaf-vector-tail-v67 | 0.9995x | — |
| probe-leaf-bounded-full-v68 | — | 0.9982x |
| probe-iterative-tree-v69 | 0.9992x | 0.9984x |

The cursor simplification regressed AVX2 decode by about 6%. Error outlining, unused-capacity
changes and the adapted #126 iterative tree parser did not establish a broad speedup. Encode
measurements for the tree/error changes are also retained, including regressions. Compile-failed
V61 and its unbuilt V64 counterpart are excluded; V65/V66 correct their unused import.

V63 removes a scalar fallback when a three-leaf merge's child bitmap has fewer than nine readable
bytes. SearchPhrase Exact improved 2.2% in the screen, but URL PH regressed 4.4%; the overall
40-case improvement was only 0.3%. V66 uses a blend plus byte expand instead of scalar PDEP,
with a similar small aggregate result. A further bounded-full-vector variant and an AVX2
vector tail did not establish a broad improvement. These remain experiments.

## Profiles, assembly and validation

Five fresh controlled cycle profiles cover URL Exact and X-ray Auto on both local tiers and
SearchPhrase Exact on v4. Setup and warmup precede READY; sampling stops at DONE. The SVGs,
folded stacks, symbol reports and binary hashes are retained. Vector/vector merges account for
roughly 57–65% of samples; vertical flat unpacking is the next major cost. Planning itself is
about 2–5%, which limits the benefit of replacing the planner alone.

The assembly files show the actual generated kernels. In both three-leaf orientations combined,
V65 replaces four PDEP instructions with four VPEXPANDB instructions and halves the eight blends;
its aggregate elapsed time still barely changes. Instruction substitutions alone are not used
as evidence of a useful production improvement.

Rebased production tests pass with std and without default features, including unit tests,
properties, cached integer API tests and doctests. The generated two/four-group AVX2 variants
also pass all 165 library tests locally. No new CodSpeed case was added.

## Actual-CPU experiments and new PRs

An isolated validation branch `ji/codex/pr120-cpu-probes` at `53b2742` tests six Milan candidates
(broadcast codegen, two/four-group unrolls with and without the broadcast change, and the vector
three-leaf tail) and five Sapphire candidates (three tail strategies, indexed memory expands,
and four-group register expands). It verifies existing tests before seven alternating 80ms
samples, pins a reserved benchmark CPU, and compares actual encoded hashes.

The [workflow](https://github.com/spiraldb/pivco/actions/runs/47900598353) failed before creating
any jobs (`startup_failure`) and was retried once. No measurements from it are claimed here.
Only PR #120 is used for the integration; the validation branch has no PR. The exact generator,
patches and local collectors are archived in `collector-source.json.gz`.

New PRs #126–#129 were fetched. Their merge base with this branch is develop `03b1a9f`; none is
a Git descendant of #120. This ancestry check does not establish whether code was manually
extracted. The #126 parser was adapted for this branch's canonical opcode and u8 node indices
and screened as V69. The histogram/probe and direct-leaf/spine components in #128/#129 are
already present here; #127 targets NEON. `new-pr-audit.json` pins the inspected heads.
