# PIVCO Rust

A Rust implementation of the [PIVCO-Huffman](https://github.com/MarcinZukowski/pivco-huffman) wavelet-tree compression codec for arbitrary byte streams (`0..=255`) and `Pow2-Bin + PIVCO` integer columns.

> Marcin Żukowski. 2026. *PivCo-Huffman*.
> arXiv:2606.05765 (v1.0, 2026-06-04).
> [HTML](https://marcinzukowski.github.io/pivco-huffman/paper-1.0/ph.html) · [PDF](https://marcinzukowski.github.io/pivco-huffman/paper-1.0/ph.pdf)

PIVCO-Huffman applies PIVoted COding to Huffman coding: instead of decoding symbols one at a time via table lookup, it processes an entire block of bytes simultaneously using bottom-up SIMD wavelet-tree merges (`PH`), optional skewed-bitmap compression (`PHA`), and equal-depth flat-subtree SIMD unpacking. It also supports `OrderPreserving` trees for direct `<` / `<=` / `>` / `>=` bitmap predicate pushdown and `O(depth)` point random access without decoding the surrounding block.

## Usage

```rust
use pivco::{ByteOptions, BytePredicate, EncodedBytes, compress_bytes, decompress_bytes};

let input = b"the quick brown fox jumps over the lazy dog".repeat(256);

// One-shot byte compression (PHA mode by default)
let compressed = compress_bytes(&input, ByteOptions::pha()).unwrap();
let decompressed = decompress_bytes(&compressed).unwrap();
assert_eq!(decompressed, input);

// Structured access: O(depth) point lookup, range decode, and predicate pushdown
let encoded = EncodedBytes::encode(&input, ByteOptions::op_pha()).unwrap();
assert_eq!(encoded.get(42).unwrap(), input[42]);
assert_eq!(encoded.decode_range(10, 50).unwrap(), &input[10..50]);
let eq_space_mask = encoded.evaluate_predicate(BytePredicate::Eq(b' ')).unwrap();
assert_eq!(eq_space_mask.len(), input.len().div_ceil(8));
```

## Attribution

This crate is based on Marcin Żukowski's reference C implementation, [`MarcinZukowski/pivco-huffman`](https://github.com/MarcinZukowski/pivco-huffman) (commit `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, Copyright 2026 Marcin Żukowski, licensed under the Apache License, Version 2.0), and the accompanying *"PivCo-Huffman"* paper (`arXiv:2606.05765`).

See [NOTICE](NOTICE) for full copyright and attribution details.

## Differences from the original C implementation

> [!CAUTION]
> Rust `pivco` is not wire-compatible with the upstream C `pivco-huffman` implementation.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.
