# PIVCO Rust

A Rust implementation of the [PIVCO-Huffman](https://github.com/MarcinZukowski/pivco-huffman) wavelet-tree compression codec.

> Marcin Żukowski. 2026. *PivCo-Huffman*.
> arXiv:2606.05765 (v1.0, 2026-06-04).
> [HTML](https://marcinzukowski.github.io/pivco-huffman/paper-1.0/ph.html) · [PDF](https://marcinzukowski.github.io/pivco-huffman/paper-1.0/ph.pdf)

PIVCO-Huffman applies PIVoted COding to Huffman coding: instead of decoding symbols one at a time via table lookup, it processes an entire block of symbols simultaneously using bottom-up SIMD wavelet-tree merges (`PH`), optional skewed-bitmap compression (`PHA`), and equal-depth flat-subtree SIMD unpacking.

## Choosing a strategy

Start with `Balanced`. Every strategy writes a standalone container that the same decoder reads.

```rust
use pivco::{Strategy, compress, decompress};

let wire = compress(b"banana", Strategy::Balanced)?;
assert_eq!(decompress(&wire)?, b"banana");
# Ok::<(), pivco::Error>(())
```

| Strategy | When to use it |
| --- | --- |
| `Fast` | Prioritize encode speed with sampled histograms and raw bitmaps. |
| `Balanced` (default) | Use Huffman coding with adaptive bitmap compression. |
| `Compact` | Try several adaptive encodings and keep the smallest measured container. |
| `OrderPreserving` | Evaluate ordered comparisons directly on the compressed data. |
| `Budgeted(SizeBudget::Small)` | Favor fast modeled decode on this host within 5% of the smallest candidate. |

`Compact` and `Budgeted` can run up to seven full encodes. `SizeBudget` sets the
tolerance relative to the smallest candidate for this input. `XSmall` allows 1%,
`Small` 5%, `Regular` 20% and `Fast` 50%. A budget is relative to the candidates
tried, so it cannot guarantee an absolute byte limit.

## Reusing a tree

Use one `Compressor` per worker to reuse scratch. A `CompressionTree` is immutable
and shareable. `compress_and_fit` produces the first container and its tree.
Use `CompressionTree::fit` if you only need a tree.

```rust
use pivco::{Compressor, Error, Strategy, decompress};

let mut compressor = Compressor::new();
let (first, tree) = compressor.compress_and_fit(b"banana", Strategy::Balanced)?;
let next = b"bandana";
let mut out = Vec::new();
match compressor.compress_with_tree_into(next, &tree, &mut out) {
    Err(Error::MissingSymbol { .. }) => compressor.compress_into(next, Strategy::Balanced, &mut out)?,
    other => other?,
}
assert_eq!(decompress(&first)?, b"banana");
assert_eq!(decompress(&out)?, next);
# Ok::<(), pivco::Error>(())
```

The compression methods ending in `_into` append one container and preserve the
existing bytes on error. Each container includes its tree. Fitting uses one tree
for the whole sample, so its output may differ from segmented compression.
A size budget applies only while fitting. `covers` checks the alphabet separately
when that is useful. Trying the tree directly avoids an extra scan.

The [cache example](examples/support/tree_cache.rs) samples up to 512 bytes to
select recent trees for chunks of the same length. It refits when the encoded
size grows too much. For large chunks with a broad alphabet, a missing symbol
can trigger a refit that covers all 256 bytes. Run `cargo run --example tree_cache`
to exercise the policy used by the streaming benchmark.

## Independent buffers

`EncodedBytes::encode` produces an owned stream. Use `as_view()` to read it, or
`into_parts()` to take its trees, directory, node headers and bodies without copying.
A columnar host can align each buffer independently and construct a `BytesView` from
borrowed slices. Reuse that view for decoding, lookups, ranges and predicates.

```rust
use pivco::{BytePredicate, EncodedBytes, Strategy};

let encoded = EncodedBytes::encode(b"banana", Strategy::OrderPreserving)?;
let view = encoded.as_view();
assert_eq!(view.get(0)?, b'b');
assert_eq!(view.evaluate_predicate(BytePredicate::Lt(b'b'))?, [0b101010]);
# Ok::<(), pivco::Error>(())
```

Equality works with every strategy. Range comparisons require ordered trees.
Pass `encoded.into_parts()` to `EncodedBytes::encode_in` to reuse allocations.

For GPU batch decoding, see the standalone [Metal](pivco-metal/README.md)
and [CUDA](pivco-cuda/README.md) crates. Both accept the same byte views.

## Preallocating CPU decode memory

For a standalone container, prepare a decoder and an output buffer before decoding.
The decoder allocates at most 68,096 bytes once, regardless of the number of trees.
The segment index fits in the padding before the symbol buffers. A successful
decode into this buffer needs no additional heap allocations, even on first use.

```rust
use pivco::{ByteDecoder, Strategy, compress, decompressed_len};

let wire = compress(b"example", Strategy::Balanced)?;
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

Use `Compressor::new().with_max_version(FormatVersion::V1)` to limit the writer
to a reader's capabilities. V1 is currently the only supported wire version.

## Advanced API and migration

Use `compress(input, strategy)` for standalone containers. For explicit settings,
import `ByteOptions`, `ByteEncoder` and `JointEffort` from `pivco::advanced`.

| Previous API | Current API |
| --- | --- |
| `compress_bytes(input, opts)` | `advanced::compress_bytes(input, opts)` |
| `compress_bytes_budgeted` and `compress_bytes_budgeted_into` | Import both from `advanced`. The `_into` form takes a `cost::Target` for the intended reader. |
| `decompress_bytes(&wire)` | `decompress(&wire)`. Use `decompress_bytes_into` for a caller-owned buffer. |
| `EncodedBytes::encode(input, opts)` | `EncodedBytes::encode(input, strategy)` or `EncodedBytes::encode_with_options(input, opts)` |
| `encoded.get(i)` and other reads | `encoded.as_view().get(i)`. Reuse the same view for ranges and predicates. |
| `TreeCache` | Keep a `CompressionTree` and [decide when to refit](#reusing-a-tree). |
| Error message checks | Match the closed `Error` enum. Only `MissingSymbol` indicates an alphabet miss. |

For custom depth and effort, build a tree with
`PivcoTree::from_histogram_with_options` and pass it to
`EncodedBytes::encode_with_tree`.

See the [public function and method index](PUBLIC_API.md) for entry points and
[Extending Pivco](ARCHITECTURE.md) for module boundaries and testing.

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
