# PIVCO Rust

A Rust implementation of the [PIVCO-Huffman](https://github.com/MarcinZukowski/pivco-huffman) wavelet-tree compression codec.

> Marcin Żukowski. 2026. *PivCo-Huffman*.
> arXiv:2606.05765 (v1.0, 2026-06-04).
> [HTML](https://marcinzukowski.github.io/pivco-huffman/paper-1.0/ph.html) · [PDF](https://marcinzukowski.github.io/pivco-huffman/paper-1.0/ph.pdf)

PIVCO-Huffman applies PIVoted COding to Huffman coding: instead of decoding symbols one at a time via table lookup, it processes an entire block of symbols simultaneously using bottom-up SIMD wavelet-tree merges (`PH`), optional skewed-bitmap compression (`PHA`), and equal-depth flat-subtree SIMD unpacking.

## Stability

> [!WARNING]
> The wire format is not stable yet, and it will likely change. Until `pivco` 1.0, any release
> may change the bytes it writes, and a new release may be unable to read data that an older
> release wrote. Store only data that you can encode again from its source.

## Attribution

This crate is based on Marcin Żukowski's reference C implementation, [`MarcinZukowski/pivco-huffman`](https://github.com/MarcinZukowski/pivco-huffman) (commit `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, Copyright 2026 Marcin Żukowski, licensed under the Apache License, Version 2.0), and the accompanying *"PivCo-Huffman"* paper (`arXiv:2606.05765`).

See [NOTICE](NOTICE) for full copyright and attribution details.

## Differences from the original C implementation

> [!CAUTION]
> Rust `pivco` is a work in progress and is not guaranteed to be wire-compatible with the upstream C `pivco-huffman` implementation.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.
