# PIVCO Rust

[![crates.io](https://img.shields.io/crates/v/pivco.svg)](https://crates.io/crates/pivco)
[![docs.rs](https://img.shields.io/docsrs/pivco)](https://docs.rs/pivco)
[![CI](https://github.com/spiraldb/pivco/actions/workflows/ci.yml/badge.svg)](https://github.com/spiraldb/pivco/actions/workflows/ci.yml)
[![license](https://img.shields.io/crates/l/pivco.svg)](LICENSE)

A Rust implementation of the [PIVCO-Huffman](https://github.com/MarcinZukowski/pivco-huffman)
wavelet-tree compression codec for arbitrary byte streams (`0..=255`) and `Pow2-Bin + PIVCO`
integer columns.

> Marcin Żukowski. 2026. *PivCo-Huffman*.
> arXiv:2606.05765 (v1.0, 2026-06-04).
> [HTML](https://marcinzukowski.github.io/pivco-huffman/paper-1.0/ph.html) · [PDF](https://marcinzukowski.github.io/pivco-huffman/paper-1.0/ph.pdf)

Huffman coding compresses well, but a classic decoder is slow: it reads one symbol at a time, and
each step depends on the length of the code before it. PIVCO-Huffman applies PIVoted COding to
Huffman coding. It stores a block of symbols as a wavelet tree: each internal node of the Huffman
tree keeps one bitmap that says, for each symbol below it, whether the symbol goes left or right.
The decoder then rebuilds the whole block bottom-up, merging the two children of each node with
SIMD shuffles that its bitmap drives. No step depends on the length of a code.

The same layout makes some work cheap without decoding:

- **Point access** walks one path from the root and costs `O(depth)`.
- **Predicates.** With an order-preserving tree, `<`, `<=`, `>` and `>=` against a constant become
  bitmap operations along one spine of the tree.
- **Flat subtrees.** A node whose `2^d` symbols all sit `d` levels below it stores `d`-bit codes
  that SIMD unpacks in one pass.
- **Skewed bitmaps.** A bitmap that is mostly ones or mostly zeros compresses with static rANS.

```sh
cargo add pivco
```

## Which codec and mode

The crate has two codecs that share the wavelet-tree engine.

| | Byte codec | Integer codec |
| --- | --- | --- |
| Suits | text, identifiers, already-encoded bytes: any stream of `u8` | integer columns with a skewed value distribution, such as dictionary codes or small counts |
| How | a tree over the 256 byte values, coding blocks of up to 32 KiB | `Pow2-Bin` maps each value to one of 150 bucket symbols plus raw low bits, and the tree codes the bucket symbols |
| Entry points | [`compress_bytes`], [`decompress_bytes`], [`EncodedBytes`] | [`encode_primitive_slice`], [`BlockReader`] |

Each codec takes one of three modes:

| Mode | Tree | Bitmaps | Use when |
| --- | --- | --- | --- |
| `ph()` | Huffman | raw | decode speed matters most |
| `pha()` | Huffman | skewed bitmaps compressed with rANS | size matters most; the default |
| `op_pha()` | order-preserving | skewed bitmaps compressed with rANS | you evaluate range predicates or read single values |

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

## Wire format

> [!WARNING]
> The wire format is not stable yet, and it will likely change. Until `pivco` 1.0, any release
> may change the bytes it writes, and a new release may be unable to read data that an older
> release wrote. Store only data that you can encode again from its source.

[FORMAT.md](FORMAT.md) defines every byte that the crate writes, and the rules for extending the
format without breaking old data that will apply once it is stable. [EXAMPLES.md](EXAMPLES.md) walks through the encoding of small
inputs step by step.

## CPU support

| Target | Kernels |
| --- | --- |
| `x86_64` | AVX-512 (`F`, `BW`, `VL`, `VBMI`, `VBMI2` with `BMI2`), AVX2, then scalar |
| `aarch64` | NEON |
| other | scalar |

`x86_64` picks its kernels from the CPU at runtime, with or without the `std` feature.

The format is little-endian on every target.

## Differences from the original C implementation

> [!CAUTION]
> Rust `pivco` is not wire-compatible with the upstream C `pivco-huffman` implementation.

- **Wire format.** The C library writes `PIVCOHUF` files. This crate writes the format in
  [FORMAT.md](FORMAT.md), which reserves every unlisted value and carries feature bits so that
  later versions can extend it.
- **Skewed bitmaps.** The C library compresses bitmaps with FSE, using static tables and tables it
  fits to each bitmap. This crate uses static byte-rANS and picks the cheapest of its static tables
  for each bitmap.
- **Trees.** The C library builds `OPTIMIZED`, `NAIVE`, `FUSED` and `CANONICAL_FLAT` trees. This
  crate builds the `OPTIMIZED` tree (`PivcoTreeMode::Huffman`) and adds `OrderPreserving` trees,
  which make predicate pushdown possible.
- **Integer columns.** The `Pow2-Bin + PIVCO` integer codec exists only in this crate.

## Verifying ASM

To check that a kernel compiles to the vector instructions you expect, use
[`cargo-show-asm`](https://github.com/pacak/cargo-show-asm):

```bash
cargo install cargo-show-asm
RUSTFLAGS='-C target-cpu=native' cargo asm --lib --profile release pivco::simd
```

## Benchmarks

```bash
cargo bench
```

Results are tracked on [CodSpeed](https://app.codspeed.io/spiraldb/pivco). The
[benchmarking guide](BENCHMARKING.md) tells you how to write benchmarks that give reliable results.

## Attribution

This crate is based on Marcin Żukowski's reference C implementation, [`MarcinZukowski/pivco-huffman`](https://github.com/MarcinZukowski/pivco-huffman) (commit `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`, Copyright 2026 Marcin Żukowski, licensed under the Apache License, Version 2.0), and the accompanying *"PivCo-Huffman"* paper (`arXiv:2606.05765`).

See [NOTICE](NOTICE) for full copyright and attribution details.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.

[`compress_bytes`]: https://docs.rs/pivco/latest/pivco/fn.compress_bytes.html
[`decompress_bytes`]: https://docs.rs/pivco/latest/pivco/fn.decompress_bytes.html
[`EncodedBytes`]: https://docs.rs/pivco/latest/pivco/struct.EncodedBytes.html
[`encode_primitive_slice`]: https://docs.rs/pivco/latest/pivco/fn.encode_primitive_slice.html
[`BlockReader`]: https://docs.rs/pivco/latest/pivco/struct.BlockReader.html
