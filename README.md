# PIVCO Rust

A Rust implementation of the [PIVCO-Huffman](https://github.com/MarcinZukowski/pivco-huffman) wavelet-tree compression codec.

> Marcin Żukowski. 2026. *PivCo-Huffman*.
> arXiv:2606.05765 (v1.0, 2026-06-04).
> [HTML](https://marcinzukowski.github.io/pivco-huffman/paper-1.0/ph.html) · [PDF](https://marcinzukowski.github.io/pivco-huffman/paper-1.0/ph.pdf)

PIVCO-Huffman applies PIVoted COding to Huffman coding: instead of decoding symbols one at a time via table lookup, it processes an entire block of symbols simultaneously using bottom-up SIMD wavelet-tree merges (`PH`), optional skewed-bitmap compression (`PHA`), and equal-depth flat-subtree SIMD unpacking.

## Byte encoding options

`ByteOptions::ph()` and `ByteOptions::pha()` retain the standard tree policies.
`ByteOptions::fast()` uses sampled histograms and a guarded shallow-tree search to reduce
encoding work and decode depth. Add `.with_pha(true)` for adaptive bitmap compression.
The fast preset uses the existing wire format. Its 3% tree-cost budget is a planning heuristic,
not a bound on final compressed size; compare sizes on your data before choosing a preset.

## Stability & Versioning

> [!WARNING]
> **The wire format is not stable yet.** While the format is still evolving, `pivco` publishes
> SemVer prereleases (`0.1.0-unstable.1`, `0.1.0-unstable.2`, …). Any `-unstable.N` release may
> break wire compatibility with previous `-unstable.M` releases, and Cargo will not automatically
> upgrade across prereleases. Store only data that you can encode again from its source.
>
> Once the wire format is finalized, the `-unstable.N` suffix will be dropped (`0.1.0`, and later
> `1.0.0` for long-term wire stability). `release-plz` automatically increments `-unstable.N` and
> marks GitHub releases with a prerelease suffix as pre-releases (`git_release_type = "auto"` in
> `release-plz.toml`).

## Attribution

This crate is based on Marcin Żukowski's reference C implementation, [`MarcinZukowski/pivco-huffman`](https://github.com/MarcinZukowski/pivco-huffman) (commit `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, Copyright 2026 Marcin Żukowski, licensed under the Apache License, Version 2.0), and the accompanying *"PivCo-Huffman"* paper (`arXiv:2606.05765`).

See [NOTICE](NOTICE) for full copyright and attribution details.

## Differences from the original C implementation

> [!CAUTION]
> Rust `pivco` is a work in progress and is not guaranteed to be wire-compatible with the upstream C `pivco-huffman` implementation.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.
