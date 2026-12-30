# PIVCO Rust

A Rust implementation of the [PIVCO-Huffman](https://github.com/MarcinZukowski/pivco-huffman) wavelet-tree compression codec.

> Marcin Żukowski. 2026. *PivCo-Huffman*.
> arXiv:2606.05765 (v1.0, 2026-06-04).
> [HTML](https://marcinzukowski.github.io/pivco-huffman/paper-1.0/ph.html) · [PDF](https://marcinzukowski.github.io/pivco-huffman/paper-1.0/ph.pdf)

PIVCO-Huffman applies PIVoted COding to Huffman coding: instead of decoding symbols one at a time via table lookup, it processes an entire block of symbols simultaneously using bottom-up SIMD wavelet-tree merges (`PH`), optional skewed-bitmap compression (`PHA`), and equal-depth flat-subtree SIMD unpacking.

## Independent buffers

`EncodedBytes::encode` produces an owned stream. Use `as_view()` to read it, or
`into_parts()` to take its trees, directory, node headers and bodies without copying.
A columnar host can align each buffer independently and construct a `BytesView` from
borrowed slices. Reuse that view for decoding, lookups, ranges and predicates.

For GPU batch decoding, see the standalone [Metal](pivco-metal/README.md)
and [CUDA](pivco-cuda/README.md) crates. Both accept the same byte views.

## Preallocating CPU decode memory

For a standalone container, prepare a decoder and an output buffer before decoding.
The decoder allocates at most 68,096 bytes once, regardless of the number of trees.
The segment index fits in the padding before the symbol buffers. A successful
decode into this buffer needs no additional heap allocations, even on first use.

```rust
use pivco::{ByteDecoder, ByteOptions, compress_bytes, decompressed_len};

let wire = compress_bytes(b"example", ByteOptions::pha())?;
let mut decoder = ByteDecoder::for_container(&wire)?;
let mut output = vec![0; decompressed_len(&wire)?];
decoder.decompress_into(&wire, &mut output)?;
assert_eq!(output, b"example");
# Ok::<(), pivco::Error>(())
```

For a parsed `BytesView`, create one `DecodeWorkspace::default()` per worker and reuse it
with `decode_into_with_workspace` or `evaluate_predicate_into`. Its 68,096 bytes (66.5 KiB)
cover any tree, including a switch between trees at a block boundary.
The rANS decoder shares 128 KiB of read-only tables across workers.

## Standalone byte containers

Every full block holds 32,768 bytes (`BYTE_BLOCK_SIZE`). Only the last block can be
shorter. By default, four blocks share a 128 KiB tree segment.

This crate reads and writes [version 1](FORMAT.md#byte-container). Each nonempty container
stores the aligned block bodies first, followed by all node headers without padding. A pair of
offsets locates each block’s headers and body. See the [worked examples](EXAMPLES.md#byte-container)
for the exact bytes. The [format overview](FORMAT-OVERVIEW.md) draws how
the parts nest, and the [illustrated guide](https://spiraldb.github.io/pivco/format-v1.html)
walks through real encoder bytes.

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
