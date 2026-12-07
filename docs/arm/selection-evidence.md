# Historical selection evidence

These are selected excerpts from the local experiment record at `6bb6f2b`.
Numbers compare each component with its then-current control; they are **not additive**,
not all against today's develop, and not measurements of the final rebased head.
Old Swift/Turbo/Hyper/Flat names map to Shallow D3/D2/D1/D0. The new PR uses upstream names.
Rejected experiments and chronological status updates are omitted. Full original records
remain in the local `pivco-arm-results/goal4x` archive and backup Git ref.

## Four-group ARM merge iteration (2026-12-05)

Source `4c0adee` pipelines four 64-byte NEON merge groups and shares a 16-byte vector popcount
between each pair. This applies when both child buffers have sufficient readable padding;
bounded sources retain the checked 64-byte loop and tail. The code runs in the NEON, SVE and
SVE2 builds without adding a new SVE2-only instruction dependency.

The previous implementation (`2f2c0a6`, the Fast iteration below) and this candidate were
alternated on CPU 4, reversing order for the second repeat. Each result uses the per-case median
of three complete sweeps: the original sweep plus two alternating repeats. The PR heads and
latest develop `58ce3fd` were rechecked and remain unchanged.

| ISA | Decode vs previous, exact histogram | Decode vs previous, sampled histogram | Sampled encode ratio |
|---|---:|---:|---:|
| NEON | 1.055x | 1.049x | 1.000x |
| SVE | 1.050x | 1.048x | 1.000x |
| SVE2 | 1.050x | 1.050x | 0.999x |

These aggregates cover the seven primary modes and weight each distinct pair of actual reader
streams once. Encode differences are within timing variation; this is a decoder-only change.
All 2,016 candidate streams (252 cases, four builds, two histogram choices) are byte-identical
to the preceding implementation; encoded size and tree choice are unchanged. **Format changes: none.**

| ISA | Sampled primary modes vs develop: encode / decode | Sampled Fast PHA vs develop: encode / decode | Sampled Fast PHA vs fixed goal: encode / decode |
|---|---:|---:|---:|
| NEON | 1.460x / 1.137x | 1.591x / 1.417x | 1.982x / 1.450x |
| SVE | 1.445x / 1.144x | 1.587x / 1.435x | 1.969x / 1.448x |
| SVE2 | 1.444x / 1.145x | 1.589x / 1.436x | 1.969x / 1.445x |

The Fast column covers 28 PHA inputs, while the primary column covers 196 input/mode cases.
The broad **4x goal remains unmet**. The retained Fast and histogram options preserve the size
choices documented below; per-case results and regressions remain visible in the artifacts.

The following table compares the sampled primary modes with every open PR. The full CSV also
includes exact histograms and Fast PHA comparisons. Per-case size/encode/decode Pareto frontiers
are recomputed separately for each ISA, excluding incompatible streams.

| PR | Head | NEON encode / decode | SVE encode / decode | SVE2 encode / decode | Size change |
|---|---|---:|---:|---:|---:|
| [#1](https://github.com/spiraldb/pivco/pull/1) | `7c3bd8d` | 1.461x / 1.139x | 1.446x / 1.153x | 1.446x / 1.150x | +0.0241% |
| [#73](https://github.com/spiraldb/pivco/pull/73) | `5a89d51` | 1.131x / 1.101x | 1.146x / 1.110x | 1.146x / 1.111x | +0.0013% |
| [#77](https://github.com/spiraldb/pivco/pull/77) | `f1b7007` | 1.409x / 1.060x | 1.395x / 1.066x | 1.394x / 1.068x | +0.0241% |
| [#80](https://github.com/spiraldb/pivco/pull/80) | `139a8dd` | 1.660x / 1.137x | 1.636x / 1.146x | 1.634x / 1.149x | -0.0061% |
| [#82](https://github.com/spiraldb/pivco/pull/82) | `dc9d16a` | 1.113x / 1.105x | 1.126x / 1.112x | 1.126x / 1.113x | +0.0352% |
| [#84](https://github.com/spiraldb/pivco/pull/84) | `52127f7` | 1.460x / 1.127x | 1.447x / 1.132x | 1.444x / 1.134x | +0.0241% |
| [#85](https://github.com/spiraldb/pivco/pull/85) | `2b4b1a8` | 1.461x / 1.108x | 1.446x / 1.116x | 1.448x / 1.114x | +0.0241% |
| [#89](https://github.com/spiraldb/pivco/pull/89) | `eaae8fb` | 1.460x / 1.135x | 1.447x / 1.141x | 1.446x / 1.144x | +0.0241% |
| [#90](https://github.com/spiraldb/pivco/pull/90) | `8a9f93c` | 1.459x / 1.133x | 1.447x / 1.146x | 1.445x / 1.144x | +0.0241% |
| [#91](https://github.com/spiraldb/pivco/pull/91) | `9d302a9` | 1.462x / 1.139x | 1.446x / 1.141x | 1.447x / 1.147x | +0.0241% |
| [#92](https://github.com/spiraldb/pivco/pull/92) | `012d42f` | 1.462x / 1.131x | 1.449x / 1.138x | 1.449x / 1.138x | +0.0209% |
| [#94](https://github.com/spiraldb/pivco/pull/94) | `f776f7c` | 1.460x / 1.139x | 1.448x / 1.142x | 1.446x / 1.143x | +0.0241% |
| [#95](https://github.com/spiraldb/pivco/pull/95) | `41a8995` | 1.422x / 1.135x | 1.424x / 1.144x | 1.424x / 1.148x | +0.0241% |
| [#97](https://github.com/spiraldb/pivco/pull/97) | `a0a644d` | 1.460x / 1.144x | 1.445x / 1.149x | 1.445x / 1.147x | +0.0241% |

## Encoder scratch-buffer iteration (2026-12-05)

Source `820d41d` removes the right-subtree rank copy by swapping the two encoder buffers after the
left subtree is complete. Parent right partitions remain protected by the existing slice boundaries.
Latest develop `58ce3fd` and all 14 open PR heads were rechecked and are unchanged.

| ISA | Exact encode vs previous | Sampled encode vs previous | Sampled decode ratio |
|---|---:|---:|---:|
| neon | 1.0123x | 1.0140x | 1.0008x |
| sve | 1.0101x | 1.0161x | 1.0020x |
| sve2 | 1.0115x | 1.0152x | 0.9999x |

Both binaries use medians of three complete sweeps, with two new alternating repeats. The primary
aggregate covers seven modes × 28 inputs; decode is deduplicated by actual reader-stream pairs. No
decoder code changed. All 2,016 streams are byte-identical to the previous implementation. **Format
changes: none.**

| Reference / ISA | Sampled primary encode / decode | Sampled Fast PHA encode / decode |
|---|---:|---:|
| develop / neon | 1.480x / 1.136x | 1.616x / 1.415x |
| develop / sve | 1.467x / 1.144x | 1.611x / 1.437x |
| develop / sve2 | 1.466x / 1.144x | 1.612x / 1.433x |
| baseline / neon | 1.747x / 1.207x | 2.012x / 1.448x |
| baseline / sve | 1.737x / 1.208x | 1.999x / 1.451x |
| baseline / sve2 | 1.734x / 1.204x | 1.997x / 1.441x |

The **4x broad goal remains unmet**. Existing exact/sampled histograms and
Plain/Fast/Coarse/Auto/Exact choices retain their size/encode/decode tradeoffs. Fast is not fastest
on every input. The following comparisons are primary modes; the accompanying CSV includes every
available effort level.

| PR | Head | NEON encode / decode | SVE encode / decode | SVE2 encode / decode | Size change |
|---|---|---:|---:|---:|---:|
| [#1](https://github.com/spiraldb/pivco/pull/1) | `7c3bd8d` | 1.482x / 1.139x | 1.469x / 1.153x | 1.467x / 1.149x | +0.0241% |
| [#73](https://github.com/spiraldb/pivco/pull/73) | `5a89d51` | 1.147x / 1.101x | 1.164x / 1.111x | 1.163x / 1.110x | +0.0013% |
| [#77](https://github.com/spiraldb/pivco/pull/77) | `f1b7007` | 1.429x / 1.060x | 1.417x / 1.067x | 1.414x / 1.067x | +0.0241% |
| [#80](https://github.com/spiraldb/pivco/pull/80) | `139a8dd` | 1.683x / 1.137x | 1.661x / 1.146x | 1.658x / 1.148x | -0.0061% |
| [#82](https://github.com/spiraldb/pivco/pull/82) | `dc9d16a` | 1.128x / 1.104x | 1.143x / 1.113x | 1.143x / 1.112x | +0.0352% |
| [#84](https://github.com/spiraldb/pivco/pull/84) | `52127f7` | 1.480x / 1.127x | 1.470x / 1.132x | 1.465x / 1.133x | +0.0241% |
| [#85](https://github.com/spiraldb/pivco/pull/85) | `2b4b1a8` | 1.481x / 1.107x | 1.468x / 1.117x | 1.469x / 1.113x | +0.0241% |
| [#89](https://github.com/spiraldb/pivco/pull/89) | `eaae8fb` | 1.480x / 1.135x | 1.469x / 1.141x | 1.468x / 1.143x | +0.0241% |
| [#90](https://github.com/spiraldb/pivco/pull/90) | `8a9f93c` | 1.480x / 1.133x | 1.470x / 1.146x | 1.467x / 1.143x | +0.0241% |
| [#91](https://github.com/spiraldb/pivco/pull/91) | `9d302a9` | 1.482x / 1.139x | 1.469x / 1.141x | 1.468x / 1.146x | +0.0241% |
| [#92](https://github.com/spiraldb/pivco/pull/92) | `012d42f` | 1.482x / 1.131x | 1.472x / 1.139x | 1.471x / 1.136x | +0.0209% |
| [#94](https://github.com/spiraldb/pivco/pull/94) | `f776f7c` | 1.480x / 1.139x | 1.471x / 1.143x | 1.467x / 1.142x | +0.0241% |
| [#95](https://github.com/spiraldb/pivco/pull/95) | `41a8995` | 1.442x / 1.135x | 1.446x / 1.144x | 1.445x / 1.146x | +0.0241% |
| [#97](https://github.com/spiraldb/pivco/pull/97) | `a0a644d` | 1.480x / 1.144x | 1.468x / 1.150x | 1.466x / 1.146x | +0.0241% |

## SVE2 histogram and sampling iteration (2026-12-05)

Source `9d930dc` adds runtime-dispatched SVE2 histogram updates and opt-in
`HistogramSampling::{Balanced, Fast}` presets. Conservative retains the existing 192-byte samples;
Balanced uses 96 bytes and Fast 64. All retain the independent run probe, complete-alphabet scan and
exact-count fallback. Default planning still uses exact histograms. **Format changes: none.**

```rust
use pivco::{ByteOptions, HistogramSampling, JointEffort};
let options = ByteOptions::pha()
    .with_joint_effort(JointEffort::Fast)
    .with_histogram_sampling(HistogramSampling::Balanced);
```

`ByteOptions` gains a public `histogram_sampling` field. Full struct literals must supply it or use
a constructor/update expression. `with_sample_histogram(false)` restores exact planning; `true`
retains the selected preset (Conservative by default).

NEON is no_std with SVE disabled. The dedicated `sve-only` build is no_std with `+sve,-sve2`, so
runtime SVE2 dispatch is impossible; disassembly contains no `HISTCNT`. Runtime-enabled SVE/SVE2
builds can both use SVE2 on this host. A hybrid build verifies dispatch from globally NEON-only
codegen. Both candidates use medians of three sweeps, with two new repeats and reversed order on the
second repeat. All 14 PR heads and develop were fetched/rechecked; the dedicated SVE-only PR
baselines were built locally.

| Build / sampler | Primary encode / decode | Fast PHA encode / decode | Fast PHA total / worst size change |
|---|---:|---:|---:|
| NEON / Conservative (192 B) | 1.003x / 0.998x | 1.003x / 1.001x | +0.0000% / +0.0000% |
| NEON / Balanced (96 B) | 1.045x / 0.997x | 1.052x / 0.995x | -0.0458% / +0.1722% |
| NEON / Fast (64 B) | 1.004x / 0.996x | 1.063x / 0.995x | +0.0493% / +0.3981% |
| SVE only / Conservative (192 B) | 0.999x / 1.000x | 0.998x / 0.999x | +0.0000% / +0.0000% |
| SVE only / Balanced (96 B) | 1.040x / 0.998x | 1.047x / 0.993x | -0.0458% / +0.1722% |
| SVE only / Fast (64 B) | 1.000x / 0.997x | 1.060x / 0.995x | +0.0493% / +0.3981% |
| SVE2 + runtime / Conservative (192 B) | 1.009x / 1.000x | 1.008x / 0.996x | +0.0000% / +0.0000% |
| SVE2 + runtime / Balanced (96 B) | 1.048x / 0.998x | 1.052x / 0.990x | -0.0458% / +0.1722% |
| SVE2 + runtime / Fast (64 B) | 1.003x / 0.998x | 1.060x / 0.992x | +0.0493% / +0.3981% |
| SVE codegen + runtime / Conservative (192 B) | 1.006x / 1.000x | 1.005x / 1.000x | +0.0000% / +0.0000% |
| SVE codegen + runtime / Balanced (96 B) | 1.042x / 0.999x | 1.047x / 0.995x | -0.0458% / +0.1722% |
| SVE codegen + runtime / Fast (64 B) | 1.000x / 0.999x | 1.057x / 0.999x | +0.0493% / +0.3981% |

## Constant-span decoder iteration (2026-12-05)

Source `d3eec29` skips child bitmap loads and shuffle tables when a fused three-leaf merge selects the constant leaf for all 64 output bytes. Four NEON stores write that span; no child bits are consumed. Both tree orientations, arena/final-block tails and malformed-stream bounds are preserved. **Format changes: none. Encoder and compressed sizes are unchanged.**

Both implementations use medians of three full sweeps, with two new repeats and reversed order. Profiling and validation finished before the new repeats. The 28-input corpus, median-of-11 batches, seven primary modes and actual reader-stream-pair deduplication are unchanged. All 14 open PR heads and develop were rechecked; local reference binaries are reused. NEON, no_std SVE-only, SVE2 with runtime dispatch, and SVE codegen with runtime dispatch are measured separately; hybrid verifies stream identity.

| Build / histogram | Primary encode / decode vs previous | Fast PHA encode / decode vs previous |
|---|---:|---:|
| NEON / exact | 1.000x / 1.010x | 0.999x / 1.008x |
| NEON / sample | 0.999x / 1.011x | 0.998x / 1.009x |
| NEON / balanced | 0.999x / 1.010x | 0.997x / 1.009x |
| NEON / fastsample | 1.003x / 1.009x | 1.002x / 1.007x |
| SVE only / exact | 1.000x / 1.009x | 1.001x / 1.009x |
| SVE only / sample | 1.000x / 1.011x | 1.001x / 1.013x |
| SVE only / balanced | 0.998x / 1.008x | 0.999x / 1.008x |
| SVE only / fastsample | 0.998x / 1.003x | 1.000x / 1.004x |
| SVE2 + runtime / exact | 0.999x / 1.010x | 1.000x / 1.012x |
| SVE2 + runtime / sample | 0.998x / 1.011x | 1.000x / 1.010x |
| SVE2 + runtime / balanced | 0.998x / 1.009x | 0.999x / 1.010x |
| SVE2 + runtime / fastsample | 1.000x / 1.011x | 1.001x / 1.011x |
| SVE codegen + runtime / exact | 0.999x / 1.008x | 0.999x / 1.014x |
| SVE codegen + runtime / sample | 1.000x / 1.008x | 1.000x / 1.010x |
| SVE codegen + runtime / balanced | 1.001x / 1.009x | 1.001x / 1.010x |
| SVE codegen + runtime / fastsample | 1.000x / 1.010x | 1.001x / 1.008x |

| Reference / build | Balanced primary encode / decode | Balanced Fast PHA encode / decode | Fast PHA size change |
|---|---:|---:|---:|---:|
| develop / NEON | 1.557x / 1.146x | 1.714x / 1.421x | +0.5733% |
| develop / SVE only | 1.543x / 1.156x | 1.714x / 1.439x | +0.5733% |
| develop / SVE2 + runtime | 1.546x / 1.154x | 1.715x / 1.441x | +0.5733% |
| develop / SVE codegen + runtime | 1.547x / 1.155x | 1.711x / 1.443x | +0.5733% |
| baseline / NEON | 1.837x / 1.216x | 2.134x / 1.454x | +0.5634% |
| baseline / SVE only | 1.822x / 1.218x | 2.116x / 1.457x | +0.5634% |
| baseline / SVE2 + runtime | 1.828x / 1.215x | 2.124x / 1.449x | +0.5634% |
| baseline / SVE codegen + runtime | 1.832x / 1.219x | 2.123x / 1.457x | +0.5634% |

| Build / input / mode | Balanced decode speedup vs previous |
|---|---:|
| NEON / hits.CounterID.u8 / ph | 1.687x |
| NEON / hits.CounterID.u8 / pha-fast | 1.318x |
| NEON / silesia.dickens / pha-fast | 1.002x |
| SVE only / hits.CounterID.u8 / ph | 1.479x |
| SVE only / hits.CounterID.u8 / pha-fast | 1.339x |
| SVE only / silesia.dickens / pha-fast | 1.002x |
| SVE2 + runtime / hits.CounterID.u8 / ph | 1.447x |
| SVE2 + runtime / hits.CounterID.u8 / pha-fast | 1.323x |
| SVE2 + runtime / silesia.dickens / pha-fast | 1.002x |
| SVE codegen + runtime / hits.CounterID.u8 / ph | 1.468x |
| SVE codegen + runtime / hits.CounterID.u8 / pha-fast | 1.335x |
| SVE codegen + runtime / silesia.dickens / pha-fast | 0.999x |

## Direct sparse decoder and plan sizing (2026-12-05)

Source `1d36eab` retains validated sparse parent indices when its majority side is a constant leaf and its minority child has two leaves. The decoder fills the majority output and scatters the child symbols directly, avoiding parent bitmap expansion and the dense three-leaf merge. The reusable heap plan buffer grows to the actual tree node count and retains capacity for later blocks. Both tree orientations and raw, constant, sparse and rANS child bitmaps are supported; uniform children collapse to the existing sparse two-leaf operation. **Format changes: none. Encoder and compressed sizes are unchanged.**

Both implementations use medians of three full sweeps, with two new repeats and reversed order. Timing repeats ran without concurrent profiling or validation; the iteration used 120 new repeat jobs across the direct sparse path, plan sizing, and their controls. The final candidate and its matching control have three sweeps per build and histogram choice. The 28-input corpus, median-of-11 batches, seven primary modes and actual reader-stream-pair deduplication are unchanged. All 14 open PR heads and develop were rechecked; local reference binaries are reused. NEON, no_std SVE-only, SVE2 with runtime dispatch, and SVE codegen with runtime dispatch are measured separately; hybrid verifies stream identity.

| Build / histogram | Primary encode / decode vs previous | Fast PHA encode / decode vs previous |
|---|---:|---:|
| NEON / exact | 0.999x / 1.003x | 1.000x / 1.006x |
| NEON / sample | 1.000x / 1.005x | 1.000x / 1.006x |
| NEON / balanced | 0.999x / 1.003x | 1.001x / 1.007x |
| NEON / fastsample | 0.999x / 1.003x | 0.999x / 1.007x |
| SVE only / exact | 1.000x / 1.005x | 0.999x / 1.007x |
| SVE only / sample | 1.000x / 1.006x | 0.998x / 1.004x |
| SVE only / balanced | 1.002x / 1.006x | 1.002x / 1.008x |
| SVE only / fastsample | 1.001x / 1.009x | 1.001x / 1.007x |
| SVE2 + runtime / exact | 1.003x / 1.004x | 1.002x / 1.006x |
| SVE2 + runtime / sample | 1.001x / 1.003x | 1.000x / 1.005x |
| SVE2 + runtime / balanced | 1.002x / 1.003x | 1.001x / 1.005x |
| SVE2 + runtime / fastsample | 0.999x / 1.004x | 0.999x / 1.003x |
| SVE codegen + runtime / exact | 1.000x / 1.004x | 1.000x / 1.004x |
| SVE codegen + runtime / sample | 0.998x / 1.004x | 0.999x / 1.006x |
| SVE codegen + runtime / balanced | 0.999x / 1.001x | 1.001x / 1.007x |
| SVE codegen + runtime / fastsample | 0.998x / 1.005x | 1.000x / 1.006x |

| Reference / build | Balanced primary encode / decode | Balanced Fast PHA encode / decode | Fast PHA size change |
|---|---:|---:|---:|
| develop / NEON | 1.557x / 1.150x | 1.716x / 1.432x | +0.5733% |
| develop / SVE only | 1.547x / 1.165x | 1.718x / 1.452x | +0.5733% |
| develop / SVE2 + runtime | 1.549x / 1.159x | 1.719x / 1.449x | +0.5733% |
| develop / SVE codegen + runtime | 1.546x / 1.155x | 1.712x / 1.448x | +0.5733% |
| baseline / NEON | 1.837x / 1.221x | 2.137x / 1.466x | +0.5634% |
| baseline / SVE only | 1.826x / 1.228x | 2.122x / 1.470x | +0.5634% |
| baseline / SVE2 + runtime | 1.833x / 1.220x | 2.129x / 1.458x | +0.5634% |
| baseline / SVE codegen + runtime | 1.830x / 1.219x | 2.124x / 1.462x | +0.5634% |

| Build / input / mode | Balanced decode speedup vs previous |
|---|---:|
| NEON / hits.CounterID.u8 / ph | 1.073x |
| NEON / hits.CounterID.u8 / pha-fast | 1.151x |
| NEON / silesia.dickens / pha-fast | 1.001x |
| SVE only / hits.CounterID.u8 / ph | 1.033x |
| SVE only / hits.CounterID.u8 / pha-fast | 1.126x |
| SVE only / silesia.dickens / pha-fast | 1.001x |
| SVE2 + runtime / hits.CounterID.u8 / ph | 1.036x |
| SVE2 + runtime / hits.CounterID.u8 / pha-fast | 1.141x |
| SVE2 + runtime / silesia.dickens / pha-fast | 0.995x |
| SVE codegen + runtime / hits.CounterID.u8 / ph | 1.052x |
| SVE codegen + runtime / hits.CounterID.u8 / pha-fast | 1.131x |
| SVE codegen + runtime / silesia.dickens / pha-fast | 0.999x |

## Exact Q31 rANS, Flat(8), and 18 open PRs (2026-12-05)

The NEON encoder now inlines one reverse stripe loop, precomputes `2048 - frequency`, and computes exact rANS quotients using rounded Q31 multiplication. Fifteen static tables use the shorter signed-multiplier kernel; one table uses an unsigned correction. The table builder proves the quotient bounds at both ends of every interval. A separate NEON hardware checker validates 109,051,904 interval endpoints over 52 distinct static parameter combinations, and construction bounds for every frequency 1–2048. The ordinary scalar oracle checks final states and emitted words independently using integer division.

PR #102's Flat(8) shortcut skips the search for Fast/FastDecode when the existing modeled size and time guards admit a complete flat byte tree. **Wire-format changes: none.** Internal reciprocal parameters and the packed frequency complement are not serialized. All 4,480 final corpus streams are byte-identical to `221ee8a`; other inputs may select a different existing tree through the Flat(8) shortcut. Fast and FastDecode retain their separate size/speed choices.

Develop remains `58ce3fd`, already included. Four newly opened PRs (#99–#102) bring the comparison snapshot to **18 open PRs**, including draft #80. All four new heads are built and measured locally across every ARM configuration. The 14 unchanged heads reuse their fixed-source-path reference measurements. Each of eight integrated screening/final variants has comparisons against all 18 PRs. The direct #101 NEON double-row port and a variant restricted to rows of at least eight elements show no consistent whole-codec benefit and are not retained.

The final implementation and a fresh alias of `221ee8a` have three Balanced sweeps per build: the original first sweep and two new interleaved repeats, with reversed order in the last repeat. The alias preserves historical baseline measurements. Each case uses 11 batches of at least 1 ms on CPU 4. The 28 frozen inputs are capped at 512 KiB, with ten current modes and four histogram presets. All builds use the same source/harness/target and executable/input/output paths. Decode aggregates deduplicate actual encoded-stream pairs; encode costs stay separate. The existing 22 CodSpeed cases and names are unchanged.

| Build / Balanced | Primary encode / decode | FastDecode encode / decode | MobilePhoneModel encode | AdvEngineID encode | JPEG encode |
|---|---:|---:|---:|---:|---:|
| neon | 1.009x / 0.999x | 1.018x / 0.999x | 1.101x | 1.080x | 1.065x |
| sve-only | 1.012x / 0.999x | 1.018x / 0.999x | 1.106x | 1.083x | 1.074x |
| sve2 | 1.009x / 1.000x | 1.016x / 0.999x | 1.096x | 1.072x | 1.072x |
| sve | 1.010x / 1.002x | 1.018x / 0.998x | 1.103x | 1.070x | 1.075x |

NEON and SVE-only use no_std; SVE-only disables SVE2, while both std runtime builds may execute SVE2 on this host. Normal ASLR remains enabled. Earlier diagnostics found bimodal JPEG decode timing even in the same binary. Raw regressions remain in the report; byte-identical encoder changes are not credited with faster decoding. Small differences and single-sweep PR comparisons remain provisional.

Three 4,000-call counter batches per event pair cover MobilePhoneModel, AdvEngineID, OS, DNA and JPEG, using one fixed source and argv path with global NEON/no_std codegen. Every event has 100% PMU running time. Before/after MobilePhoneModel flamegraphs use 100,000 calls at 499 Hz. Inlining moves samples from the old stripe helper into its parent, so exclusive sampled shares are not directly comparable. Full assembly and raw counters are archived.

Six slower corpus points also have separate matching-ISA counter checks, with three batches of 100,000 decode calls or 4,000 encode calls under both normal and disabled ASLR. ASLR is disabled only for diagnostic child processes. Fixed-address probes retain roughly 1–2% slower decode on Robotness, Calgary and Mozilla; normal-ASLR Mozilla is slightly faster. These checks remain in the report alongside the original corpus results; they do not replace them.

Each NEON screen has 90 bidirectional reader checks; the final four-build trial has 360. All 16 unchanged-format PR readers remain compatible. Comparison-only #92 changes the 18-byte header to 24 bytes with widened/aligned fields. Comparison-only #80 introduces RawQuad `0x05` and lacks current raw-block bypass. Neither format is adopted. The report keeps every measured encode/decode/size point and the compatible Pareto range.

All 86 std/ASan and 85 no_std library tests, both byte properties with 128 cases each, Clippy, formatting, Rust 1.91, and x86_64/wasm library checks pass. Tests extend quotient-boundary coverage and check complete Flat(8) trees with an unseen byte. No integer-codec changes are included.

The broad 4x target remains unmet. FastDecode Balanced is 2.23–2.25x encode and 1.49–1.50x decode versus the fixed goal PHA baseline, at +0.7331% total compressed size.

Artifacts under `/home/ec2-user/pivco-arm-results/goal4x/`: `q31-report.html`, `q31-all-comparisons.csv`, `q31-all-points.csv`, `q31-pareto-points.csv`, `renc-q31-pr-heads.json`, `q31-source.json`, `renc-q31-proof.rs`, `renc-q31-proof.log`, `renc-q31-counters.json`, `renc-q31-profile-source.json`, and the `*-q31-mobile-encode.svg` flamegraphs. Reproduce with `bench_q31_new_prs.py`, `bench_context_candidate.py`, `repeat_q31_iteration.py`, `analyze_q31_iteration.py`, `verify_q31_iteration.py`, `profile_q31_iteration.py` and `flames_q31_iteration.py`.

## ARM rANS decode and all open PRs (2026-12-05)

The ARM byte-rANS decoder skips renormalization when a stripe consumes no words, including after the final word. For the most skewed static tables, it reconstructs four common zero-symbol entries directly from their slots. A frequency guard (1536 of 2048 slots) keeps broader tables on the ordinary lookup kernel. NEON and runtime SVE use the same stream layout.

**Format, tree selection, API and compressed-size changes in this increment: none.** All 4,480 selected streams match `751021a` byte for byte. All 22 CodSpeed cases and names remain unchanged.

Ten candidates were compared locally with all 24 open PRs, including draft #80. New #106, #107, #108 and #109 were built and measured in all four ARM configurations. Unchanged heads reuse their fixed-path reference runs. There are 1,920 bidirectional reader checks; all 22 unchanged-format PRs read the tested streams in both directions, with known #80/#92 differences recorded. Develop remains `58ce3fd`, already included.

The merge experiments using scalar prefix counts, TBX, and independent lookups plus OR were slower and were rejected. Padding the rANS tail and using a minimum-state reduction gave no established benefit beyond the empty-stripe shortcut. Unrestricted common-symbol lookup slowed several broader inputs; the conservative guard retained the useful skewed-input gains.

The 28 frozen inputs are capped at 512 KiB. Each case uses 11 batches of at least 1 ms on CPU 4, with fixed source, harness, target and executable/input/output paths. The selected source and an independent alias of `751021a` have three Balanced sweeps, including two fresh interleaved repeats with reversed order in the last repeat. Other presets and screens have one sweep. Decode aggregates deduplicate actual encoded-stream pairs; encode costs remain separate. Ten modes, four presets, and the full measured encode/decode/size frontier remain available.

| Build / Balanced | Primary encode / decode | FastDecode encode / decode | Cumulative FD encode / decode vs goal PHA |
|---|---:|---:|---:|
| neon | 1.000x / 1.007x | 1.002x / 1.017x | 2.533x / 1.522x |
| sve-only | 0.998x / 1.002x | 0.999x / 1.013x | 2.522x / 1.515x |
| sve2 | 1.001x / 1.007x | 1.000x / 1.016x | 2.552x / 1.516x |
| sve | 1.000x / 1.008x | 0.999x / 1.014x | 2.546x / 1.511x |

NEON and SVE-only use no_std; SVE-only disables SVE2. Both std runtime builds can execute SVE2 on this Neoverse V2 host with 128-bit SVE. Normal ASLR remains enabled. Raw regressions and small single-sweep differences remain in the exports.

Matched hardware-counter runs cover eight inputs on NEON and SVE2/runtime, with three batches per event pair and at least 99.9% PMU running time. Artifacts include cycles, instructions, branches, L1D events, disassembly, and before/after decode flamegraphs for MobilePhoneModel and AdvEngineID. Twelve initial profiles identified merging as about 72% of Dickens decode and rANS as about 60–66% of Calgary/AdvEngineID decode. Sampling shares are not speedup measurements. Compilation, verification, timing and profiling run sequentially.

Counters confirm MobilePhoneModel cycle speedups of 1.302x on NEON and 1.252x on SVE2/runtime; AdvEngineID gains 1.101x and 1.073x. SearchEngineID remains slower, with about 1.5% more NEON cycles and 0.6% more SVE2 cycles. The NEON Dickens profile reports about 2.3% more cycles with unchanged instructions, while its repeated corpus median is approximately flat. These results remain in the report. Specialization roughly doubles decoder text size and increases branch counts.

All 90 std/ASan and 89 no_std tests pass, along with both byte properties at 128 cases each, Clippy, formatting, Rust 1.91 and x86_64/wasm checks. The new decoder oracle covers all 16 tables, every consumed-word count 0–32, rotated group masks, output canaries, every truncated prefix and long empty/nonempty stripe transitions.

The broad **4x target remains unmet**. FastDecode Balanced retains +0.7331% total size versus the fixed goal PHA baseline; this increment changes no bytes. Comparison-only #92 changes the 18-byte header to 24 bytes, widens features to u32 and aligns metadata/offsets while retaining version 1. Comparison-only #80 adds RawQuad `0x05` with three u16 counts and two bitplanes, and lacks the upstream raw-block bypass already in develop. Neither format is adopted.

Artifacts under `/home/ec2-user/pivco-arm-results/goal4x/`: `merge2-report.html`, `merge2-all-comparisons.csv`, `merge2-all-points.csv`, `merge2-pareto-points.csv`, `merge2-options.svg`, `merge2-pr-heads.json`, `merge2-source.json`, `merge2-selected-counters.json`, `merge2-selected-profile-source.json`, and the `*-merge2-*-decode.svg` flamegraphs. The report contains 50,624 points, 3,173 measured Pareto points and 17,984 aggregates. Reproduce with `prepare_merge2*.py`, `bench_merge2_candidate.py`, `bench_merge2_new_prs.py`, `finish_merge2_selected.py`, `finish_merge2_new_prs.py`, `finish_merge2_109.py`, `analyze_merge2.py`, `verify_merge2.py`, `profile_merge2_selected.py`, `plot_merge2_options.py` and `make_merge2_report.py`.

## ARM sparse constant-side decoding against all open PRs (2026-12-06)

The quarter-density policy is selected for production. It improves aggregate decode speed across all
four ARM configurations without changing encoded bytes. Hybrid and the previous rawleaf source
remain measured Pareto alternatives; hybrid adds another specialization for small, less consistent
gains and has a larger Samba FastDecode regression in the paired SVE2 matrix.

The decoder uses the existing vector count in `PlanOp` to select a constant-fill/scatter
kernel for sparse calls. A zero 64-bit mask fills 64 output bytes with the constant. A mask
with at most four selected bytes preloads its source values, fills the output, then scatters
those values by trailing-zero iteration. Preloading preserves the original positive aliases.
Dense groups retain TBL2; source bounds, tails and actual-consumption checks remain in place.
The count is only a performance hint, including for malformed input.

Quarter enables the sparse kernel at `vector_count <= n/4`. Hybrid adds a zero-fill-only
specialization up to `7 * floor(n/16)`. These are NEON/scalar algorithms, including in the
SVE2-enabled build, measured on Neoverse V2 with 128-bit SVE/SVE2.

Both candidates were compared locally with all 19 open PR heads on all four ARM
configurations. Heads were unchanged at 2026-12-06 15:16:30 UTC; the 76 cached reference ELFs were
checked against their commit and binary hashes. Candidate measurements are new; PR timings
are cached. All four histogram presets and individual modes remain available. Reader
aggregates deduplicate actual encoded-stream pairs; encoder construction costs stay separate.
The 22 CodSpeed cases and names are unchanged.

Selected rawleaf time divided by candidate time follows. These Balanced primary-mode results
use two fresh opposite-order sweeps, excluding the initial screen. Above 1 is faster. The
report also includes Exact, FastDecode, every input and every PR comparison.

| Candidate | Build | Encode | Decode |
| --- | --- | ---: | ---: |
| quarter | NEON | 1.0001× | 1.0255× |
| quarter | SVE-only | 0.9999× | 1.0249× |
| quarter | SVE2 | 1.0013× | 1.0227× |
| quarter | runtime SVE | 0.9978× | 1.0241× |
| hybrid | NEON | 0.9988× | 1.0278× |
| hybrid | SVE-only | 0.9958× | 1.0193× |
| hybrid | SVE2 | 1.0006× | 1.0264× |
| hybrid | runtime SVE | 1.0008× | 1.0252× |

## Iterative decode-only tree parsing (2026-12-07)

Selected `renc-treeiter`: replace recursive byte decode-only tree materialization with an
11-entry parent stack. Completing a right child fills its parent's preorder node. Duplicate
symbols, depth limits, node/rank layout, cached flags and reset after errors retain their
existing behavior. The full parser remains the structural oracle. No encoder, integer codec,
SIMD kernel, public API or format changes; all 8,064 measured streams are identical.

Fresh opposite-order Balanced sweeps versus the selected `d36df69` source on Neoverse V2:

| Build | All encode | All decode | OP-PH decode | OP-PHA decode |
| --- | ---: | ---: | ---: | ---: |
| NEON | 0.9994× | 1.0078× | 1.0277× | 1.0272× |
| SVE-only | 1.0009× | 1.0080× | 1.0240× | 1.0252× |
| SVE2 | 1.0014× | 1.0101× | 1.0329× | 1.0311× |
| Runtime SVE | 0.9992× | 1.0072× | 1.0247× | 1.0268× |

The all-mode means retain 476 encoder workloads and 309 distinct reader workloads, pooling
actual-stream aliases within each input and repetition. These are 28 corpus prefixes, mostly
at most 512 KiB, with adaptive blocks enabled and warm hardware caches. Runtime SVE/std may
dispatch SVE2 on this 128-bit SVE/SVE2 host. Mozilla OP-PH improves 11.6–14.7% in the broad
pairs; independent profiles confirm 10.4–14.0% cycle-speed improvement and 3.6% fewer
instructions. The NEON parser entry grows to 2,844 bytes, versus the old 1,024-byte entry plus
1,348-byte recursive helper. Code growth and the previous implementation remain recorded.

Two broad paired losses remain: NEON OS Turbo decode at 0.9461× and SVE2 Title Flat at
0.9529×. Six extra matched process pairs give OS Turbo 1.0016×, with no pair over 2% slower.
Title Flat averages 1.0153× with wide variation, one of six pairs over 2% slower, and a
conservative observed bound of 0.9300×. Independent profiles give 1.0061× and 0.9780× in
cycles respectively; Title's instructions are unchanged. Title Flat is entirely raw and
bypasses this parser. These diagnostic runs do not replace or reweight the original results;
this selection is a targeted improvement, not a universal no-regression claim.

All 22 open PR heads and develop `f9ad9011` are unchanged at the final refresh. Their 88
local source/binary/stream records were verified; unchanged reference timings are reused.
This candidate has 45,216 comparison aggregates. Historical all-open-PR coverage reaches
57 completed candidates and 575,360 aggregates. The current Pareto artifact retains 4,452
choices from 58,296 alternatives, including earlier worker budgets; PR80/92 format
exceptions remain outside the compatible frontier.

## Conservative PH weighted bound (2026-12-07)

Production `e22605b` retains a shallow-tree PH raw-fallback
proof and a per-call code-length cache. It improves Mozilla PH Swift encoding by about 11%
without changing output bytes. Broad-tree PH keeps the previous exact histogram model.
The new path requires an internal root, a full alphabet, at least 8 KiB and at most three
internal levels; a 128-byte stratified sample must suggest at least 8.25 bits per symbol.
Sample-confirmed mixed branches contribute bitmap bits to a lower bound, then an exact
weighted sum over **every input byte** proves whether the existing encoder would store raw.
Sampling never decides storage. Unknown markers and per-node byte rounding are omitted
only from the lower bound, which cannot exceed the exact PH size.

The NEON kernel uses four 64-byte `TBL` lookups per 16-byte vector and widening `UADALP`
accumulation. At the maximum block length and code weight, each u16 lane is at most 45,056;
the final sum widens to u32. Allocation-offset and tail tests check the scalar oracle.
The cache borrows the immutable tree and is scoped to a writer/payload/parallel-worker call.

Two fresh opposite-order full sweeps compare the candidate with selected `f0057b1` on
Neoverse V2. Encode retains 476 mode/input costs, excluding only the duplicate default
alias; decode groups 309 actual stream pairs. Calls are stateless with warm hardware caches,
Balanced histogram sampling, adaptive blocks and the existing 28 corpus prefixes.

| Build | All encode / decode | PH Swift encode | Conservative PH Swift | Mozilla PH Swift |
| --- | ---: | ---: | ---: | ---: |
| neon | 0.9991× / 1.0025× | 1.0023× | 0.9983× | 1.112× |
| sve-only | 0.9983× / 0.9997× | 1.0011× | 0.9976× | 1.110× |
| sve2 | 1.0007× / 0.9963× | 1.0036× | 1.0003× | 1.110× |
| sve | 0.9970× / 0.9890× | 1.0007× | 0.9946× | 1.107× |

The conservative ratio uses the faster control and slower candidate per input. The overall
results are effectively flat. Runtime SVE/std may dispatch SVE2 on this 128-bit host.
The original runtime-SVE decode slowdown remains in the results; four additional isolated
candidate/control/control/candidate sweeps with the same frozen matrix executables give
1.0004× encode and 0.9985× distinct-stream decode.
They do not reproduce the original 1.1% aggregate decode slowdown. No decode improvement
is claimed. Thirteen later-file slices add 234 byte-identical streams; PH Swift encode is
1.0064× NEON and 1.0011× SVE2, with conservative bounds of 0.9989× for both.

Five preliminary alternatives were screened on NEON and SVE2: cache only, unrestricted
scalar bound, unrestricted NEON bound, shallow-only NEON bound, and 32-byte unrolling.
The unrestricted probes regress ordinary deep PH trees; the shallow guard avoids that
cost. Unrolling gives no clear gain. The five partial nine-mode screens have 17,460 local
native-mode comparison aggregates against every open PR. They are separate from the full
four-build/four-preset candidate, the 60th completed full-codec candidate.

## Guarded exact PH raw fallback (2026-12-07)

Production `f0057b1` skips PH partitioning when a guarded, exact size calculation proves
that the existing encoder would discard the result and store raw bytes. A 128-byte
stratified code-length sample selects whether to pay for the full block histogram and
size model. **Sampling never decides storage.** The model accounts for empty branches,
constant-node markers, right counts, flat-code byte rounding and separate frame padding.
The guard requires a full alphabet, an internal root, at least 64 execution nodes and an
8 KiB block. No integer-codec changes are included.

The retained `renc-phraw-guard` improves a narrow workload. These fresh Balanced ratios
compare two opposite-order full sweeps against `renc-treeiter` on Neoverse V2. Encode
retains 476 mode/input costs, excluding only the duplicate default alias; decode groups
309 actual stream pairs. Calls are stateless with warm hardware caches, adaptive blocks
and the existing 28 prefixes, mostly at most 512 KiB.

| Build | All encode / decode | Ordered PH encode | Conservative ordered PH | JPEG ordered PH |
| --- | ---: | ---: | ---: | ---: |
| NEON | 1.0007× / 0.9983× | 1.0143× | 1.0095× | 1.389× |
| SVE-only | 0.9999× / 0.9979× | 1.0106× | 1.0066× | 1.329× |
| SVE2 | 1.0007× / 1.0005× | 1.0125× | 1.0099× | 1.365× |
| Runtime SVE | 1.0005× / 1.0011× | 1.0169× | 1.0131× | 1.409× |

The conservative ratio uses the faster control and slower candidate observation per
input. Runtime SVE/std can dispatch SVE2 on this 128-bit machine. Overall throughput is
effectively unchanged. The 13 separate later-file slices add 234 nominal streams and
eight sweeps; ordered-PH encode is 0.9995× NEON and 0.9983× SVE2. They establish byte
identity and neutral overhead, not a general holdout speedup.

The unconditional exact predictor regresses aggregate encoding to about 0.967×. The
sample-only probe reaches about 0.995–0.996× and still slows JPEG unordered PH severely.
Both are rejected. The additional tree-shape guard retains the ordered win without those
regressions. All three preliminary screens have 13,968 native-mode comparison aggregates
against every open PR; their nine-mode scope is separate from the completed full candidate.

The final four-build, four-preset matrix reproduces all 8,064 existing streams byte for
byte. **Format changes: none.** Fields, opcodes, limits, markers, tree selection and output
bytes are unchanged. The 22 CodSpeed cases and their names remain unchanged. Full std and
no_std tests, byte properties, ASan, Clippy, formatting, Rust 1.91, x86_64/wasm checks and
rustdoc pass. An independent actual-encoder oracle checks the size model on 768 combinations
of tree modes, flattening, alphabets, constant branches, input sizes and alignment tails.
NEON/SVE2 query checks cover 815 distinct readers each, full decode, 38,349 ranges and
38,349 scattered accesses per build, and all six predicate kinds.

## Raw predicate fix and polarity replay against every open PR (2026-12-07)

Production is `d522206`, including develop `b2e7313` and the measured predicate fix
`cdc80c8`. The two upstream merges retain the selected ARM block planner and wide
NEON DP, add upstream's malformed-block guard, AVX2 DP kernels, short-stride NEON
fallback, updated DP tests, and compressed-size reporting. **Format changes: none.**
The existing 22 CodSpeed cases and names remain unchanged. Nothing pushed.

All ten standard validation checks pass for the predicate fix and latest merge:
formatting, std/no_std tests, Clippy, byte properties, MSRV 1.91, x86/Wasm
cross-compilation, rustdoc and ASan. Latest counts are 110 std, 104 no_std and
110 ASan tests. The merged x86 tests also compile; native x86 execution is
unavailable on this ARM host.

The raw predicate loop now keeps its accumulator and bit count in registers and
writes them back once. The controlled same-stream comparison against `ad2ffaf`
shows 1.018–1.019× across the query suite and 1.209–1.250× on Mozilla. Equal-call
Mozilla op-pha/Lt counters show 1.239× NEON and 1.241× SVE2 cycle speedups (about
19% fewer cycles) and about 9% fewer instructions. Assembly confirms removal of
per-byte state stores; four flamegraphs and twelve counter groups are retained.

Latest merged query results against the same pre-fix baseline:

| Build | All distinct predicate workloads | Mozilla |
| --- | ---: | ---: |
| neon | 1.019× | 1.196× |
| sve-only | 1.020× | 1.228× |
| sve2 | 1.017× | 1.175× |
| sve | 1.021× | 1.250× |

These are allocating predicates on parsed `EncodedBytes`, including result
destruction, not full-decode gains. Four primary modes, 28 prefixes, four builds
and opposite-order rounds cover all nine initially open PRs. After #95 merged,
seven heads changed. The refreshed eight-PR snapshot is **2026-12-07T11:39:41.190Z**;
all seven changed heads were rebuilt and remeasured, retaining unchanged #107's
exact-head local results. Each trial is compared with every PR in that snapshot.
SVE2 latest-versus-PR query means range from 1.036× to 1.052×. Native streams and
options differ across PRs, so those ratios are descriptive, not causal gains.
Each candidate build verifies 1,904 streams / 815 distinct readers, 38,349 gets,
38,349 ranges and 3,980 predicates against raw input.

## Latest ARM kernels and compact tables versus every open PR (2026-12-07)

Measured source `744e22d` includes develop `473d41e` through merge `efdc142`.
It retains the selected wide NEON DP kernel and imports upstream's short-row
register kernels, unrolled doubling transition and bounds/safety contract.
On top, it adapts PR #114's duplicate rANS decode-table removal and gates unused
architecture-specific encoding-table fields, preserving Q31/complement encoding.
Scalar and traced decoding now read the same packed table as SIMD decoding.

**Format changes: none.** All **7,616** candidate
input/mode/histogram/build cases match the immediate parent, the preceding
`d522206` source and earlier selected production bytes. PR #114's caller-tree
validation and rounded raw-bitmap estimate fixes already existed here. Its bitmap
arena removal does not apply to this branch's active workspace buffers; its
node-framing refactor was not imported in this round.

The frozen **2026-12-07T12:57:43.978Z** snapshot contains all eight open PRs:
#114 `9280e20`, #112 `95c17eb`, #111 `af85f23`, #110 `bc0beed`,
#1 `d5b50c6`, #100 `c1ced0b`, #92 `f19c7fe`, and #107 `a16a1ee`.
PR #101 is now merged. Both candidate sources are compared locally with
every native mode from every PR and with develop. Sampling is measured **off and
on** for #110–112, whose updated default is off. Exact unchanged heads
#100/#92/#107 reuse 24 validated local runs from the immediately preceding matrix;
all other reference runs and all candidate/control and C runs are fresh.

The matrix contains **96,320 observations**,
48 measured builds, 72 reference runs, 16 candidate/control runs and 16 paired
C runs. Four additional C control binaries were built but were not timed.
There are **65,280 candidate × PR × mode aggregates**,
4,352 develop comparisons, and 29,568 option
points. The encode/decode/size Pareto table retains 2,925
nondominated median points. Actual encoded bytes identify shared reader workloads;
encoder options retain separate timings. Frontiers are descriptive: timing noise
can move near-tied points, and native PR comparisons do not isolate PR effects.

Fresh paired C results, latest **Balanced FastDecode**:

| Build | Encode / C | Decode / C | Total bytes / C | No size growth | Both ≥2×, no growth |
| --- | ---: | ---: | ---: | ---: | ---: |
| neon | 2.729× | 2.268× | 1.009565 | 10/28 | 6/28 |
| sve | 2.748× | 2.291× | 1.009565 | 10/28 | 6/28 |
| sve-only | 2.722× | 2.295× | 1.009565 | 10/28 | 6/28 |
| sve2 | 2.748× | 2.283× | 1.009565 | 10/28 | 6/28 |

## Adaptive FastDecode blocks and all open PRs (2026-12-06)

The selected opt-in policy uses 8 KiB blocks for Huffman PHA `FastDecode` inputs whose tree
plan mixes raw and compressed segments. Enable it with
`ByteOptions::pha().with_joint_effort(JointEffort::FastDecode).with_adaptive_block_size(true)`.
It preserves the selected trees and segment byte boundaries, including partial final blocks;
selection and index remapping are included in encode timing. It performs no second counting
or tree-building pass. **Default behavior is unchanged. No wire-format extension is added.**

`ByteOptions` gains an `adaptive_block_size` field, initially `false`. External exhaustive
struct literals need that field or a constructor update. When the policy applies, configured
block size is an upper bound: values greater than 8 KiB and divisible by 8 KiB may shrink.
Other effort tiers, PH, ordered modes and supplied trees without segment hints keep their
configured size. Histogram sampling remains an independent choice.

Paired Balanced FastDecode throughput ratios use production / candidate time; higher is faster:

| Build | Encode | Decode | Total size change |
| --- | ---: | ---: | ---: |
| NEON | 0.99903× | 1.02515× | −0.0025% |
| SVE only | 0.99894× | 1.02231× | −0.0025% |
| SVE2/runtime | 1.00166× | 1.02575× | −0.0025% |
| SVE/runtime | 1.00039× | 1.02351× | −0.0025% |

Mozilla decodes 1.686–1.736× faster with +0.2334% size; Samba decodes 1.148–1.158× faster
with −0.282% size. Their encoding throughput ratios are 0.990–0.996×. Only 36 of 4,480
final streams change, all FastDecode, and every selected tree is identical. Balanced changes
Mozilla and Samba; Fast sampling also changes gzip. These are measured tradeoffs, not a
universal size bound. The broad **4× encode/decode goal remains unmet**: final Balanced
FastDecode is about 2.54–2.58× encode and 1.60× decode versus fixed baseline `0ba870d` PHA,
with +0.9172% total size.

The broad mixed-mode trial was screened on NEON, then a Huffman-PHA trial on four ARM builds.
Each configuration was compared locally with all 19 open PR heads, including draft #80.
The broad trial regresses Mozilla PH and ordered modes. Later corpus bytes also expose
ordinary PHA and Exact regressions, so neither broader policy is selected. Their code,
timings and size tradeoffs remain archived. Across the three trials, the audit checks nine
candidate builds, 10,080 distinct corpus cases and 855 bidirectional reader batches.

The final candidate covers NEON, SVE-only, SVE2/runtime and SVE/runtime on a Neoverse V2 with
128-bit SVE. The 28 inputs are capped at 512 KiB, with ten modes and four histogram presets.
CPU 4, fixed source/harness/executable paths and eleven batches targeted at 1 ms are used.
Balanced and Fast sampling have two fresh paired sweeps per implementation/build, reversing
order: 32 repeats total. Exact and Conservative retain one screen. All 76 cached exact-head
PR source/binary pairs are audited; the final refresh still has develop `f9ad901`, included
in base `5643a76`. Reader means deduplicate actual input/stream pairs; encode costs remain
separate. CI's 22 benchmark cases and names are unchanged.

## Parallel byte APIs (2026-12-07)

`renc-parport112` adapts PR112's optional scoped-thread byte APIs to the current byte
codec. Tree planning shares the selected histogram sampling, raw-tree compaction and
adaptive block sizing. Decode workers reuse bounded-tail SIMD kernels and the stack/heap
workspace paths. Small inputs and all-raw decoding keep their sequential fast paths.

Selected the optional std parallel byte APIs for their bulk throughput at identical encoded bytes.
PHA reaches 2.84× encode and 3.09× decode across six cached inputs with up to eight workers.
Balanced PHA also improves on upstream PR112 in the supplemental run, while PH-Hyper retains a
decode tradeoff. This is not a single-thread speedup: primary single-thread averages remain close to
the control, but nine input/mode cases are over 2% slower in both repetitions. Keep these
regressions visible and preserve the mode, sampling and worker-budget Pareto range. The 4× single-
core and universal 2× C-at-no-larger-size goals remain unmet.

**Format changes: none.** Parallel and sequential encoding produce identical bytes for
identical options. The API caps workers at 64 and uses fewer for small inputs; it includes
thread creation on every call. Five APIs are exposed with the `std` feature, including
append/decode-into and prebuilt-tree encoding. The bytes module moves to `src/bytes/mod.rs`
to follow the repository lint. The integer codec and all 22 CodSpeed cases are unchanged.

Fresh opposite-order single-thread Balanced sweeps on Neoverse V2, versus `0f3c9f6`:

| Build | Primary encode | Primary decode |
| --- | --- | --- |
| `neon` | 0.9990× | 0.9953× |
| `sve-only` | 0.9996× | 1.0055× |
| `sve2` | 0.9993× | 1.0068× |
| `sve` | 0.9974× | 0.9951× |

Ratios are geometric means of per-input timing ratios. Primary reader averages deduplicate
actual encoded stream pairs. All 8,064 four-build/four-preset streams match the previous
selection. Runtime SVE can dispatch SVE2 on this 128-bit SVE/SVE2 host.

Optional parallel scaling on six larger cached corpus files, capped at 8 MiB by the
repository fetcher; explicit SVE2/bitperm and CPU affinity 16–23:

| Profile | Worker cap | Encode vs sequential | Decode vs sequential |
| --- | --- | --- | --- |
| `pha` | 2 | 1.481× | 1.542× |
| `pha` | 4 | 2.150× | 2.296× |
| `pha` | 8 | 2.837× | 3.091× |
| `pha-swift` | 2 | 1.432× | 1.418× |
| `pha-swift` | 4 | 2.026× | 2.046× |
| `pha-swift` | 8 | 2.599× | 2.635× |
| `ph-hyper` | 2 | 1.437× | 1.281× |
| `ph-hyper` | 4 | 2.019× | 1.640× |
| `ph-hyper` | 8 | 2.554× | 1.909× |
| `pha-fastdecode-balanced` | 2 | 1.373× | 1.443× |
| `pha-fastdecode-balanced` | 4 | 1.806× | 2.090× |
| `pha-fastdecode-balanced` | 8 | 2.145× | 2.748× |

## Terminal-state Swift tree search (2026-12-07)

`renc-swifttail-compact` combines PR112's terminal-state search with the existing compact
backpointers and bounded arithmetic. DP stores only active symbol prefixes; transitions
that cover the alphabet finish directly, and remaining slots receive zero-weight ghost
leaves. Only the Swift builder changes. Selected for production.

Selected: fresh opposite-order sweeps show 2.44–2.94% faster Swift encoding across all four ARM
builds, with a conservative 2.14–2.64% gain using the faster control and slower candidate
observations. All 8,064 measured streams are identical. Whole-codec counters corroborate fewer
instructions; the optimizer fixed frame shrinks by 1,296 bytes. Aggregate primary-mode encode and
decode remain within 0.6% of the control. Individual regressions remain: independent profiles
measure roughly 2.1% slower NEON MR Hyper encoding, 2.6% slower NEON Mozilla Hyper decoding, 1.9%
slower SVE-only X-ray Hyper decoding, and 2.2% slower runtime-SVE Calgary Fast decoding. Other
outliers reverse in the independent profile harness. Preserve every observation and the previous
implementation as a measured Pareto alternative; this is a targeted Swift encoding improvement, not
a universal speedup. The optimizer code grows by 648–720 bytes.

Fresh opposite-order Balanced sweeps against the selected source, on Neoverse V2:

| Build | PH-Swift encode | PHA-Swift encode | Primary encode | Primary decode |
| --- | --- | --- | --- | --- |
| `neon` | 1.0294× | 1.0279× | 1.0007× | 1.0025× |
| `sve-only` | 1.0291× | 1.0266× | 1.0032× | 1.0057× |
| `sve2` | 1.0274× | 1.0253× | 1.0009× | 1.0027× |
| `sve` | 1.0259× | 1.0244× | 0.9984× | 0.9993× |

Ratios are geometric means of per-input timing ratios; primary reader averages deduplicate
actual stream pairs. Encode/decode/size alternatives remain separate. Swift changes tree
construction, not the reader. The runtime SVE build can use SVE2 on this 128-bit SVE/SVE2
host. The 28 inputs are corpus prefixes, with adaptive blocks enabled; stateless repeated
calls warm hardware caches. No full-file, wider-vector or universal speedup claim is made.

**Format changes: none.** All 8,064 output streams match the selected source. The exact
candidate, current and upstream helpers also match all 59,917 oracle cases, with independent
Kraft/depth/alphabet checks and unchanged output on failure. Nine validation gates pass,
including ASan, byte properties, no_std, MSRV and x86/Wasm compilation. No public default,
API, integer codec or ARM kernel changes. All 22 CodSpeed case names remain unchanged.

All 22 open PR heads, including #112 `c4645d9`, have four exact-source native builds.
Source maps, executable hashes and stream bytes were freshly verified; unchanged PRs retain
prior local timings. The candidate and selected control have 16 fresh complete sweeps.
Historical coverage includes 53 completed candidates and
448,256 aggregate comparisons against every pinned head. Fresh queries cover
815 distinct readers on each of NEON/SVE2; 520 cross-reader batches retain only the known
PR80 opcode and PR92 header incompatibilities.

## FastDecode and controlled all-PR comparison (2026-12-05)

`JointEffort::FastDecode` adds an opt-in size/speed point: a 2.5% modeled-bit guard and an aggressive decode-weight search, with the original balanced search as fallback. `JointEffort::Fast` keeps its 1.5% guard and original search. The fallback avoids returning to a slower Huffman tree when the aggressive candidate exceeds the guard. Actual compressed size is data-dependent. **Format changes: none.**

All 14 open PR heads and develop were rechecked and are unchanged. The comparison now runs every revision through identical executable and stream-output paths, controlling the layout sensitivity discovered in the previous iteration. There are 80 fresh reference sweeps across four ISA configurations; their binaries and emitted streams match the archived versions. Current and FastDecode measurements use medians of three sweeps, with order reversed in the final repeat. Each case has 11 batches of at least 1 ms on CPU 4; timing, validation and profiling do not overlap. Most PR references have one sweep, so small differences remain provisional.

The frozen corpus contains 28 inputs capped at 512 KiB each. Decode aggregates count distinct actual stream pairs once; encode measurements remain separate. NEON and SVE-only are no_std builds. SVE-only disables SVE2; both runtime-enabled configurations can dispatch SVE2 on this Neoverse V2 host.

| Build / histogram | Encode / decode vs Fast | Total size change |
|---|---:|---:|
| NEON / exact | 1.007x / 1.021x | +0.1840% |
| NEON / sample | 1.009x / 1.020x | +0.1832% |
| NEON / balanced | 1.012x / 1.023x | +0.1687% |
| NEON / fastsample | 1.013x / 1.027x | +0.1757% |
| SVE only / exact | 1.006x / 1.017x | +0.1840% |
| SVE only / sample | 1.008x / 1.015x | +0.1832% |
| SVE only / balanced | 1.010x / 1.021x | +0.1687% |
| SVE only / fastsample | 1.012x / 1.023x | +0.1757% |
| SVE2 + runtime / exact | 1.007x / 1.017x | +0.1840% |
| SVE2 + runtime / sample | 1.008x / 1.020x | +0.1832% |
| SVE2 + runtime / balanced | 1.009x / 1.021x | +0.1687% |
| SVE2 + runtime / fastsample | 1.012x / 1.025x | +0.1757% |
| SVE codegen + runtime / exact | 1.006x / 1.019x | +0.1840% |
| SVE codegen + runtime / sample | 1.008x / 1.019x | +0.1832% |
| SVE codegen + runtime / balanced | 1.010x / 1.019x | +0.1687% |
| SVE codegen + runtime / fastsample | 1.011x / 1.025x | +0.1757% |

| Reference / build | FastDecode Balanced encode / decode vs PHA | Size change |
|---|---:|---:|
| develop / NEON | 1.767x / 1.466x | +0.7430% |
| develop / SVE only | 1.762x / 1.474x | +0.7430% |
| develop / SVE2 + runtime | 1.771x / 1.475x | +0.7430% |
| develop / SVE codegen + runtime | 1.766x / 1.481x | +0.7430% |
| baseline / NEON | 2.195x / 1.505x | +0.7331% |
| baseline / SVE only | 2.178x / 1.494x | +0.7331% |
| baseline / SVE2 + runtime | 2.217x / 1.500x | +0.7331% |
| baseline / SVE codegen + runtime | 2.183x / 1.487x | +0.7331% |

The per-input results, regressions and size/encode/decode Pareto frontier include every open PR and every screened choice. The larger size budget is optional; it does not guarantee a speedup on every input. Existing Fast streams remain identical in 1,008 NEON cases. All 4,032 FastDecode streams match the screened cascade prototype across the four builds. The 280 new-option and 70 existing-Fast cross-reader checks preserve compatibility with all 12 unchanged-format PR readers. #80 and #92 remain comparison-only, with their previously documented incompatibilities.
