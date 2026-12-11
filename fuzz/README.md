<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
-->

# pivco fuzzers

[`cargo-fuzz`](https://github.com/rust-fuzz/cargo-fuzz) targets for `pivco`. The targets build
their inputs with [`arbitrary`](https://docs.rs/arbitrary), so most of them only ever see valid
trees and streams and spend their time on the decoder and encoder rather than on the header checks.

## Targets

| Target | Input | Property |
| --- | --- | --- |
| `valid_bytes` | A valid byte container: any tree, segment trees, every bitmap marker | It decodes to the values it was written from through every read API, and those values compress and decompress back |
| `valid_int` | Valid integer buffers: any Pow2-Bin tree, block shift and raw bits | The same, through full, sliced, point and predicate reads |
| `bytes_roundtrip` | Byte values shaped like real columns, and any `ByteOptions` | `compress` then `decompress` gives the values back, and every encoder writes the same bytes |
| `int_roundtrip` | Values of every integer type and Pow2-Bin width, with nulls, and any `PivcoOptions` | `encode` then `decode` gives every valid value back, and negative values are rejected |
| `parse` | Raw bytes into every parser and decoder | No panic, no out-of-bounds access, no unbounded allocation; decoders agree with each other |
| `corrupt_bytes` | A valid byte container with a few corruptions | Same as `parse`, starting from valid streams so the checks deep in the decoder get reached |

### Valid streams from a second writer

`valid_bytes` and `valid_int` do not use `pivco`'s encoder to make their inputs. [`spec.rs`](src/spec.rs)
is a separate writer, written from `FORMAT.md` alone, that lets the fuzzer choose every choice the
format leaves to the writer:

- **Trees:** any shape up to depth 11, any leaf count from 1 to the alphabet size, flat subtrees of
  depth 2–8 wherever they fit, complete subtrees written as internal nodes (which `pivco` never
  writes), and symbols in any order or in sorted order (order-preserving trees).
- **Bitmaps:** for every internal node of every block, any marker `FORMAT.md` allows for that
  bitmap: raw, all-zero, all-one, sparse ones or zeros, and rANS with any of the 16 tables, flipped
  or not. `pivco`'s encoder picks the cheapest; a reader must accept them all.
- **Containers:** any block size, segment trees with any tree per block, empty streams.
- **Integer buffers:** any block shift, last block length and raw bits, with or without extra bits.

A disagreement between `spec.rs` and `pivco` means that one of them, or `FORMAT.md`, is wrong.

### SIMD kernels

Each input picks the SIMD kernels it runs with: native, without AVX-512, or scalar. This uses
the `__fuzz` feature of `pivco`, which exists only for this crate. Fuzzing on an AVX-512 machine
covers all three; on `aarch64` the NEON kernels are always on.

## Running

The targets need a nightly toolchain and `cargo-fuzz`. CI pins the nightly in
[`.github/workflows/fuzz.yml`](../.github/workflows/fuzz.yml).

```sh
cargo install cargo-fuzz
cargo +nightly fuzz run valid_bytes -- -max_total_time=600
```

`cargo test` in this directory runs every target on a fixed set of inputs, on stable and without
libFuzzer:

```sh
cargo test --release --no-default-features
```

To reproduce a crash, run the target on the crash file:

```sh
cargo +nightly fuzz run valid_bytes artifacts/valid_bytes/crash-...
```

To seed `parse` with valid containers of every shape, run `cargo run --release
--no-default-features --example seed_parse`.
