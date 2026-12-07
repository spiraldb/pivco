# ARM byte codec: December 7 evidence

The candidate is based on develop `20f63c1`, including #112 and #115. The further changes are majority-constant rANS fusion and uninitialized spare tree slots. **The requested additional broad 2× is not achieved.** Defaults remain Plain/exact; optional encoder settings preserve a range of speed/size tradeoffs.

The published rebased control is `87120ffbafdb40c12138b4f430e9090343638bb3`. Its Git tree exactly matches local measurement control `61a312b`. [Source aliases](source-aliases.json) and per-source hashes distinguish the control, independent trials and final candidate. Two later CI guard cleanups produce **identical ELF `.text` bytes in all four measured builds**; see [codegen equivalence](codegen-equivalence.json). Timings use Rust 1.99.1; current Rust 1.100.1 checks are recorded separately.

## Cumulative result against current develop

Speedup is baseline time / candidate time. GM is the geometric mean of per-workload median ratios. Aggregate is total baseline time / total candidate time, equivalent to the ratio of aggregate throughputs over the same inputs. These metrics answer different questions; neither is presented as the other.

| Build | Encode GM | Decode GM | Encode aggregate | Decode aggregate | Aggregate bytes ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| neon | 1.2136× | 1.1752× | 1.1112× | 1.1236× | 0.99996068 |
| sve2 | 1.2765× | 1.1835× | 1.1654× | 1.1291× | 0.99996068 |

Each build covers 56 default PH/PHA encode cases and 44 actual reader-stream pairs across 28 prefixes. 54/56 streams match develop exactly; raw-tree metadata compaction accounts for the other two. No default case is over 5% slower than develop in this sweep. This is not a claim about every optional mode or every whole file.

## What the additional changes contribute

| Build | Default encode GM vs rebased control | Default decode GM | All-option encode GM | All-reader decode GM |
| --- | ---: | ---: | ---: | ---: |
| neon | 1.0018× | 1.0167× | 1.0035× | 1.0094× |
| sve2 | 1.0002× | 1.0084× | 1.0005× | 0.9973× |

All 6,600 matched final/control option streams, including the NEON tail runs, are byte-identical. The broad averages are modest; retention is based on specific workloads and reduced work, not an invented universal gain.

| Retained change | Useful cases and controlled evidence | Cost / limit |
| --- | --- | --- |
| rANS stripes emitted directly into a constant-side merge | Combined-candidate alternating process pairs confirm MobilePhoneModel PHA cycle speedups 1.107× NEON / 1.079× SVE2, and AdvEngineID 1.165× / 1.153×. Instructions also fall. | About 27 KB added to the ELF `size` text field for the combined candidate; register spills and a bounded-tail call remain. `PlanOp` stays 20 bytes. |
| Majority-constant dispatch guard | The unrestricted trial regressed DNA shallow-D2 decode about 4–6%. Its constant fraction was 24–28%, versus 89–97% in the winning cases. The guard routes vector-majority nodes through separate kernels. Final paired DNA cycles are within 0.6% of control. | This is a structural density rule, not a per-file exception. [Observed densities](trials/dispatch-density.tsv) and both patches are included. |
| Uninitialized `InlineVec` spare slots, separately zero-padded `RankVec` | Independent five-file 1 KiB study: encode GM 1.041× on both builds; decode 1.459× NEON / 1.448× SVE2. CounterID 1 KiB decode uses about 46% / 45% fewer cycles and 39% / 38% fewer instructions. Full-prefix CounterID decode cycles improve 3.5–4%. | Large-file averages alone are near flat. Unsafe slice construction depends on the initialized-prefix invariant; rank lookup padding remains initialized and reuse clears the old active prefix. |

**Rejected:** radix sorting from #116, adapted to retain full `u64` ordering, passed its independent reference and stream tests but gave all-option encode GMs of 0.9988× NEON / 0.9995× SVE2. A small x-ray gain did not justify retaining it. The [radix patch](trial-patches/radix.patch) is evidence, not production code. The unrestricted fusion patch is also comparison-only.

[Paired checks](paired/summary.json) cover every new >5% sweep regression (two flags), the named wins, DNA dispatch, and full sao/x-ray tails. Neither flag remained over 5% in the longer counter runs. These process counters include one-time encode/decode setup; small differences are not claimed as reliable wins. The all-reader SVE2 GM above remains slightly below 1.0 and is not hidden.

## SVE and SVE2

| Comparison | Default encode GM | Default decode GM |
| --- | ---: | ---: |
| sve-only / neon | 0.9982× | 1.0025× |
| sve2-only / sve-only | 1.0490× | 1.0007× |
| sve2 / sve2-only | 0.9989× | 0.9993× |

`neon`, `sve-only` and `sve2-only` all disable std/runtime dispatch. The `sve2` build enables std. Thus SVE2 adds about 4.9% default encoding speed over SVE in the controlled build comparison; decode is essentially flat. The emitted histogram assembly contains `histcnt`. Measurements cover one Neoverse V2 host with 128-bit SVE, not every ARM implementation. libc can use SVE even when the Rust build disables it.

## Requested NEON tails

These are fresh final-source observations, Rust time / C time; lower is faster. Both run orders are shown.

| Input | Operation | Order 1 | Order 2 |
| --- | --- | ---: | ---: |
| silesia.sao | pha decode | 0.8235× | 0.8381× |
| silesia.sao.full | pha decode | 0.9104× | 0.8885× |
| silesia.x-ray | ph encode | 0.9899× | 0.9968× |
| silesia.x-ray.full | ph encode | 0.9568× | 0.9629× |

These C anchors bracket each file; they are not per-option alternating pairs. Historical longer C pairs remain in the parent guide and are labeled as historical. C order sensitivity remains an unresolved limitation.

## Optional Pareto choices

These points change encoder choices. The new kernel/storage changes themselves preserve their bytes. The table uses NEON; [all results](final/outcomes.json) include SVE2 and the full mode range.

| Mode / histogram | Encode / decode GM vs C | Encode / decode aggregate vs C | Aggregate size vs C | Maximum per-file growth vs C | Files no larger |
| --- | ---: | ---: | ---: | ---: | ---: |
| ph-auto / Balanced | 2.423× / 2.023× | 1.951× / 1.659× | 0.999869 | 1.41% | 12/28 |
| pha-fastdecode / Balanced | 2.736× / 2.327× | 2.281× / 1.959× | 1.009598 | 3.45% | 10/28 |
| ph-shallow-d3 / Balanced | 2.775× / 2.570× | 2.283× / 2.154× | 1.047148 | 34.83% | 4/28 |

For example, PHA FastDecode/Balanced is about 2.05× encode and 1.57× decode versus develop Plain/exact by per-file GM, with +0.92% aggregate size. It does not double both directions. Model budgets are not hard per-file container-size bounds. In particular, geometric-mean results above 2× do not establish twice the aggregate throughput.

## Every open PR in the snapshot

Each independent trial and the final candidate is compared locally with every reference below. All native options contribute to the [per-input Pareto frontier](comparisons/pareto.tsv.gz). The table uses default PH/PHA GM speedups; per-option rows and losses are retained in [matched comparisons](comparisons/matched-options.tsv.gz).

| Reference | NEON encode / decode | SVE2 encode / decode | Final/reference aggregate size |
| --- | ---: | ---: | ---: |
| develop | 1.2136× / 1.1752× | 1.2765× / 1.1835× | 0.99996068 |
| pr116 | 1.2030× / 1.1789× | 1.2628× / 1.1771× | 0.99996068 |
| pr117 | 1.2190× / 1.1791× | 1.2815× / 1.1817× | 0.99996068 |
| pr118-current | 1.2152× / 1.1739× | 1.2762× / 1.1795× | 0.99996068 |
| pr120 | 1.1648× / 1.0566× | 1.2230× / 1.0628× | 1.00162201 |
| pr121 | 1.2128× / 1.1774× | 1.2754× / 1.1861× | 0.99996068 |

#120 remains faster on five default reader pairs per build despite the average above; its formats and most streams differ. Its newer head has identical library/manifests to the measured head, as recorded in source aliases. #121 is also measured directly; its segment-default change affects macOS, while this host is Linux. The original #112/#115 and older #118 measurements remain in the `upload` snapshot; #112/#115 are now part of develop.

[Size-ceiling comparisons](comparisons/size-ceiling-comparisons.tsv.gz) compare every final option with every PR’s available options no larger than that candidate. The fastest reference encoder and decoder can be different options. This preserves the range of choices rather than presenting a synthetic point with both speeds.

## Evidence, validation and reproduction

The six full snapshots contain 154,176 timing rows, including C anchors and repeated measurements; the small-input study adds 4,560 rows. These are not counts of distinct reader workloads. Readers are deduplicated by actual encoded-byte hashes; encoder construction costs remain separate. The standard 22 CodSpeed cases and names are unchanged.

The machine, C source and compiler settings are in the parent [machine record](../tail-machine.json). Runs use CPU 4, warm caches, stateless Rust APIs with reusable caller output buffers, two opposing input/option/build orders, and seven timing batches after calibration to at least 0.75 ms. Prefixes are mostly at most 512 KiB; only sao/x-ray have whole-file tail runs here. C is pinned at `16b48fcf`, GCC 11.5, NEON, effort 0, checksums off. Medians from two sweeps are observations, not confidence intervals.

Every snapshot contains raw observations, points, stream hashes, frontier points, and an audited manifest. Exported manifests bind the per-run stream tables by SHA256. ELF/perf.data archives remain local; their hashes are retained. [324 two-event counter runs and 16 flamegraphs](profiles/manifest.json), [18 longer paired checks](paired/summary.json), small-input PMU rows and selected assembly are included. Flame samples diagnose where time goes; sample totals are not speedup estimates.

The published source passes Rust 1.100.1 std/no_std Clippy, 116 std unit tests, four properties at 2,000 requested cases each, and four doctests; nightly ASan passes the same 116 unit tests and four properties. NEON/no_std, SVE/no_std and SVE2/no_std each pass 110 unit tests. Rust 1.91 and x86/Wasm compilation pass; x86 and Wasm Clippy pass with Rust 1.99.1 in both feature configurations. Native x86 performance, native Apple Silicon performance, and final-source MSan are not claimed. [Check records and logs](validation/checks.json) state toolchain and scope.

Reproduction scripts are under [reproduce](reproduce). They retain the actual host paths to make this run auditable: set `W` to the repository, `R` to the corpus/C/harness assets, `L` to the chosen run directory and `T` to a disposable Cargo target directory. Obtain corpus/C sources using [BENCHMARKING.md](../../../BENCHMARKING.md), verify the input hashes, and use the snapshot `heads.json` files. Copy `tail-harness.rs` and `build.rs` to the paths named by the script; `C_REFERENCE_LIBRARY` points to the static C shim and C reference libraries.

For the independent trials, start from published control `87120ff` (the alias of local `61a312b`) and apply the corresponding [trial patch](trial-patches). `measured-final.patch` reproduces the timed candidate. `ci-guards.patch` produces the published guard spelling; `codegen-check.py` verifies the unchanged machine code. These are source snapshots, not claims that the local control commit alone contains a trial. The initial upload library is also available in the earlier published commit `c53eda1`; its local measurement label was `bc7dc57`.

Run each matrix script with `build`, then `run` (which also runs tails), and run `analyze.py` after all expected runs finish. `compare.py` assembles all-reference comparisons and the frontier. `paired.py`, `small.py`, `small-prof.py`, `profile.py` and `summarize.py` reproduce the additional evidence. Performance runs must be serialized on the pinned core. The source/machine hashes matter: do not silently substitute a newer branch head or a different corpus and reuse these numbers.

**Format accounting:** no new wire layout, opcode, feature bit, version, or API in the further round. The consolidated PR’s optional tree/block choices and raw metadata compaction, plus develop’s inherited 24-byte header incompatibility, are listed in the [main review guide](../README.md#format-and-api-accounting).
