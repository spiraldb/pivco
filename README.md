# PIVCO Rust

A Rust implementation of the [PIVCO-Huffman](https://github.com/MarcinZukowski/pivco-huffman) wavelet-tree compression codec.

> Marcin Żukowski. 2026. *PivCo-Huffman*.
> arXiv:2606.05765 (v1.0, 2026-06-04).
> [HTML](https://marcinzukowski.github.io/pivco-huffman/paper-1.0/ph.html) · [PDF](https://marcinzukowski.github.io/pivco-huffman/paper-1.0/ph.pdf)

PIVCO-Huffman applies PIVoted COding to Huffman coding: instead of decoding symbols one at a time via table lookup, it processes an entire block of symbols simultaneously using bottom-up SIMD wavelet-tree merges (`PH`), optional skewed-bitmap compression (`PHA`), and equal-depth flat-subtree SIMD unpacking.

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

## ARM acceleration

AArch64 uses NEON kernels. Enabling the `std` feature also selects an SVE rANS decoder at runtime
on supported CPUs; `no_std` uses it only when SVE is enabled in the compiler target. See
[ARM measurements and profiling commands](docs/arm/README.md)
for the Neoverse V2 comparison and SVE2 experiments.

For an additional size/speed choice, use
`ByteOptions::pha().with_joint_effort(JointEffort::FastDecode)`. It allows 3.5% more modeled
bits than the initial Huffman tree and tries a larger decode weight, with a balanced-search
fallback. Actual size and speed depend on the input. `JointEffort::Fast` retains its 1.5%
modeled-bit budget; both choices use the existing wire format and support histogram sampling.

With `FastDecode`, `.with_adaptive_block_size(true)` also allows 8 KiB blocks when tree planning
finds both raw and compressed segments. It preserves the selected trees and segment byte
boundaries. This is off by default; speed and size depend on the data, and the configured block
size becomes an upper bound. See the [adaptive-block measurements](docs/arm/README.md#optional-speedsize-choices).

## Parallel byte APIs

Enable the `std` feature to use `compress_bytes_parallel(input, options, threads)` and
`decompress_bytes_parallel(encoded, threads)`. The corresponding `_into` APIs reuse caller
buffers; `compress_bytes_with_tree_parallel_into` also accepts a prebuilt tree.

Parallel encoding produces the same bytes as sequential encoding with the same options.
The requested thread count is an upper bound (capped at 64), and small inputs use fewer
workers. Thread startup is included in every call, so the fastest choice depends on input
size and compression mode. See the [parallel measurements](docs/arm/README.md#parallel-byte-apis)
for the encode/decode/size tradeoffs and explicit worker budgets.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.
