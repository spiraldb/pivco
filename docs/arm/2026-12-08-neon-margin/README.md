# Wider NEON margins over C

This follow-up to PR #134 starts at `4147385`. It keeps the previous exact histogram dispatch and adds two NEON changes: a smaller eight-candidate DP update and a four-group (256-output-byte) vector/vector merge pipeline. Encoded bytes are unchanged. The codec baseline is `develop` at `a729162`; the subsequent `a001d16` changes benchmark tooling only.

## Per-case results

Ratios are Rust time / C time; lower is faster. Each sweep covers the same 28 stored inputs × four C-supported modes (112 configurations). The new NEON row takes the maximum across both forward and reverse sweeps. Each case uses 21 alternating paired samples, calibrated to at least 5 ms per batch, on CPU 4 of this Neoverse V2 host. These are measured margins on this host and corpus, not guarantees for other machines or inputs.

| Revision / build | Worst encode / C | Case | Worst decode / C | Case | Cases behind C |
| --- | ---: | --- | ---: | --- | ---: |
| Previous PR / NEON | 0.9823 | silesia.sao/pha-exact | 0.9491 | hits.Title/ph | 0 / 112 |
| New / NEON | 0.9355 | silesia.sao/pha-exact | 0.8998 | hits.Title/pha | 0 / 224 |
| New / SVE | 0.9420 | silesia.x-ray/pha-auto | 0.9016 | hits.Title/pha-auto | 0 / 112 |
| New / SVE2 | 0.9407 | silesia.sao/pha-exact | 0.8998 | hits.Title/pha-auto | 0 / 112 |

All encoded streams match the previous PR and fresh-develop streams recorded in the [original report](../2026-12-08-parity/README.md). Maximum size overhead versus C remains 1.3759%. The 112 configurations represent 79 distinct Rust streams and 81 distinct Rust/C reader pairs; matching encoder modes are retained for construction costs, not counted as independent decode workloads.

## Retained and rejected experiments

- **Eight-candidate DP assembly:** performs the same multiply, add, add and strict comparisons, without contraction. Keeping mask arithmetic together removes LLVM-generated compare/narrow/expand sequences. Loads precede stores to preserve overlapping 0/1 updates. Three longer 31-sample confirmations compare `before`, `dpasm`, and `dploop` in alternating order; see `dp-confirm.tsv`.
- **Four-group merge pipeline:** adapted narrowly from the useful merge component of PR #119. Two bitmap groups share one vector popcount; masks and counts stay in vector registers until consumed. Fully padded inputs use the 256-byte pipeline, while tight buffers retain the existing checked path. Both in-place directions preserve output order.
- **Rejected:** the all-assembly DP loop added complexity without a consistent advantage over the eight-candidate block. The 128-byte merge pipeline was slower than the 256-byte version on the limiting decode cases. Compact histogram unrolling did not show a repeatable gain; broader four/eight-stripe dispatch regressed cases and was not retained. All screens are included in `timings.tsv` (nine paired samples).

## Counters and assembly

Five repetitions per entry measure 200 encoder calls or 1,200 decoder calls. Events were multiplexed (roughly 49–75% coverage); raw scaled counts, variation and coverage are in `counters.tsv`. Profiles include initialization; its contribution is amortized by the repeated codec calls.

| Case | Operation | Cycles vs previous PR | Instructions vs previous PR |
| --- | --- | ---: | ---: |
| silesia.sao/pha-exact | encode | -5.36% | -3.47% |
| silesia.x-ray/pha-auto | encode | -0.12% | +0.07% |
| hits.Title/ph | decode | -4.89% | -6.12% |
| silesia.x-ray/ph | decode | -9.69% | -6.72% |

Flamegraphs: [sao Exact encode before](before-silesia.sao-pha-exact-encode.svg), [after](combined-silesia.sao-pha-exact-encode.svg); [Title PH decode before](before-hits.Title-ph-decode.svg), [after](combined-hits.Title-ph-decode.svg). The `.asm` files contain both complete measured kernels before and after.

## Validation and reproduction

Additional 31-sample before/after repetitions cover sao Exact and Title PH (three each), plus DNA PH/Auto (seven each); see `final-confirm.tsv`. DNA encoding varies between processes: the median paired Rust-time change is +1.28% for PH and +0.04% for Auto, with PH pairs ranging from -5.96% to +6.63%. The apparent Auto regression in the initial sweep did not persist. These changes improve the limiting cases; they do not establish a speedup over the previous PR for every individual workload.

86 native NEON unit tests pass, including the existing independent DP oracle, exact float bit comparisons, and destination canaries. The merge oracle now additionally supplies generously padded disjoint buffers and both in-place directions, with lengths around 256/512/768/1024/2048 and every length through 550. The narrow-buffer tests remain. Native std, SVE and SVE2 tests, four property tests with 2,000 requested cases each, ASan, strict Clippy, x86/Wasm compile checks, Rust 1.91 MSRV and formatting checks pass; see `validation.txt`. ASan does not instrument inline assembly, so the scalar comparisons and canaries remain necessary.

Use the [existing reproduction command](../2026-12-08-parity/README.md#measurement-and-reproduction) with NEON target flags. The exact harness, snapshots, binaries, complete profiles and validation logs for this follow-up are preserved at `/home/ec2-user/pivco-arm-results/neon-margin-2026-12-08`. No new CodSpeed case or benchmark name is introduced. Native performance outside Neoverse V2 and wider SVE hardware remains unmeasured.

Implementation commit: `d8a9a9ec94c9cdb3a2440a5ff3dd1892e1b0b139`. Binary and source identities are in `identities.json`.
