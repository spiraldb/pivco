<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors -->

# Experimental Pivco formats

Use matching builds and keep the original data. Experiments can change
between releases.

## Trying the codecs

Writers, readers and inspection default to V1. Opt in at runtime on each
side. PHA then tries experimental codecs for bitmaps.

```rust
use pivco::{ByteDecoder, FormatVersion, unstable::{self, Codec}};

let input = [17, 203].repeat(1024);
let wire = unstable::compress_with(&input, &[Codec::Xor])?;
let decoded = ByteDecoder::new()
    .with_max_version(FormatVersion::Unstable)
    .decompress(&wire)?;
assert_eq!(decoded, input);
# Ok::<(), pivco::Error>(())
```

The example tries only XOR against the baseline. An empty codec list selects
ordinary PHA. To try all candidates, use
`Compressor::new().with_max_version(FormatVersion::Unstable)` with
`Strategy::Balanced` or `ByteOptions::pha().with_version(FormatVersion::Unstable)`.
All paths produce standard `PVCO` containers.

Use the same maximum on the read path.

| Operation | API |
| --- | --- |
| Borrow a container | `BytesView::parse_with_max_version(container, &mut trees, max_version)` |
| Borrow independent buffers | `parts.try_view_with_max_version(max_version)` |
| Inspect a container | `pivco::inspect::inspect_bytes_with_max_version(&wire, max_version)` |

`view.version()` reports the version required by the selected blocks.
A slice containing only V1 blocks can therefore report V1 even if the
full view requires Unstable.

## What gets compressed

At an internal node the bitmap sends each value left or right. The tree
stores the symbols directly. Point lookups and predicates decode each
affected experimental block. GPU decode rejects experimental blocks.

## Container and block headers

The [container layout](../FORMAT.md#byte-container) stays the same.
Byte 4 is `255` when any block uses an experimental tag. Otherwise the
writer records V1, even with an Unstable maximum. Only blocks using an
experimental tag start their `node_headers` span with `0x7e`. The prefix
appears once per such block, before its first node record.

Each region keeps the smallest eligible representation including header
costs. Ties favor the ordinary encoding, then the first candidate. A
region uses one codec. Unknown tags are errors.

An experimental bitmap record contains a codec tag, a `u16` right count
unless both children are leaves, and a `u16` payload length. The body
holds exactly that many payload bytes.

Dynamic byte Huffman (`0x43`) stores a canonical codebook with lengths up
to 11 bits. Header tags 1 through 11 give the maximum depth for a list
of symbols grouped by code length. Tag 12 uses a presence bitmap and
packed lengths for present symbols. Tag 13 packs all 256 lengths.

The decoder reads a single MSB-first stream for regions of
16 to 255 bytes. For 256 to 32,768 bytes, it reads three little-endian
`u16` byte lengths followed by four streams. The last stream takes the
remaining payload. Each stream covers every fourth byte of the region
and ends with zero padding to a byte boundary.

The writer tries Huffman only on regions of at least 2,048 bytes to
amortize the cost of building and storing a codebook.

The [codec registry](../src/unstable/payload.rs) defines the accepted tags
and selection order. Each tag has a single interpretation across node types.

## Lagged XOR (`0x40`)

The bit lag, optional group bitmap, literal masks and residuals reconstruct
the original packed bits.
