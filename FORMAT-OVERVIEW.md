<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
-->

# PIVCO wire format at a glance

This page draws each part of the format and shows which part contains which. It is a map, not
the specification: [`FORMAT.md`](FORMAT.md) defines every byte, and each section below links to
the part of it that it summarizes.

PIVCO compresses a byte column with a **wavelet tree**. The tree is written once, in pre-order,
one opcode per node. A node is a leaf, an internal node, or a flat subtree whose symbols get
fixed-width codes, packed horizontally or in 64-lane vertical tiles. The column is cut into
**blocks** of 1–32,768 values. Each block is coded by walking the tree. Every internal node that
receives values stores a bitmap saying which of them go right: raw, constant, sparse or
rANS-coded, as its marker says. Each block keeps two byte spans: **headers** for the markers and
counts, and a **body** for the bitmaps and codes.

The standalone **byte container** has, in order:

- a 24-byte header;
- the tree;
- optional segment trees;
- a directory of offsets into the spans;
- every block's body;
- every block's headers.

A host such as Vortex can instead store the directory, headers and bodies as three separate
buffers and keep the tree and lengths in its own metadata.

## How the parts nest

```text
 Byte container
 ┌─────────────────────────────────────────────────────────────────────┐
 │ Header (24 B)       magic, version, block size, length, features    │
 │ Tree (tree_len B)   nodes in pre-order                              │
 │   └─ Node           opcode, then a symbol, 2^d symbols or children  │
 │ Segment trees       only with feature bit 0                         │
 │ Pad                 0–3 zero bytes                                  │
 │ Directory           B + 1 pairs (header offset, body offset)        │
 │                       │ locate each block's two spans               │
 │ ┌─ Bodies ──────────────┴────────┐ ┌─ Headers ────────────────────┐ │
 │ │ Body of block b                │ │ Headers of block b           │ │
 │ │ ┌────────────────────────────┐ │ │ ┌──────────────────────────┐ │ │
 │ │ │ raw block: the bytes       │ │ │ │ raw block: empty         │ │ │
 │ │ │ coded block, per node with │ │ │ │ coded block, per internal│ │ │
 │ │ │ values, in pre-order:      │ │ │ │ node with values:        │ │ │
 │ │ │   bitmap (+ pad), or       │ │ │ │   node entry: marker,    │ │ │
 │ │ │   flat codes               │ │ │ │   n_right?, count or     │ │ │
 │ │ │ then 0–3 zero bytes        │ │ │ │   coded_len?             │ │ │
 │ │ └────────────────────────────┘ │ │ └──────────────────────────┘ │ │
 │ │ … one per block, 4-aligned     │ │ … one per block, unpadded    │ │
 │ └────────────────────────────────┘ └──────────────────────────────┘ │
 └─────────────────────────────────────────────────────────────────────┘
```

Containment, from the outside in:

- The container holds the header, the trees, the directory, the bodies and the headers.
- The tree holds nodes. An internal node holds its two subtrees, a flat node holds 2^d leaves,
  and a leaf holds nothing.
- The directory points into the bodies and the headers.
- A block's two spans hold one entry for each tree node that received values in that block.

## Byte container

See [Byte container](FORMAT.md#byte-container). The header is 8-byte aligned, and every field in
it is naturally aligned and little-endian. Readers reject:

- an unknown version;
- non-zero reserved bytes;
- an unsupported feature bit;
- a block size outside 1–32,768.

```text
 byte offset
 0          4     5    6          8                16         20         22   24
 ┌──────────┬─────┬────┬──────────┬────────────────┬──────────┬──────────┬────┐
 │ "PVCO"   │ ver │ 0  │ block_   │ len: u64       │ features │ tree_len │ 0  │
 │ magic    │ u8  │    │ size u16 │ decoded bytes  │ u32      │ u16      │    │
 └──────────┴─────┴────┴──────────┴────────────────┴──────────┴──────────┴────┘
 ┌──────────┬─────────────────┬───────┬─────────────────┬──────────┬──────────┐
 │ tree     │ segment trees   │ pad   │ directory       │ bodies   │ headers  │
 │          │ if feature 0    │ 0–3 B │ 8 × (B + 1) B   │ off_B B  │ h_B B    │
 └──────────┴─────────────────┴───────┴─────────────────┴──────────┴──────────┘
```

With `B = ceil(len / block_size)`, block `b` decodes to `min(block_size, len - b * block_size)`
bytes, so only the last block can be short. An empty stream (`len = 0`) ends after the tree. The
default tree for it is `00 00`, which makes a 26-byte container.

## Tree

See [Tree](FORMAT.md#tree). In pre-order, each node is an opcode followed by what that opcode
says. The tree gives every symbol a path, and the left-to-right order of the leaves is each
symbol's rank.

| Opcode | Node | Followed by |
| --- | --- | --- |
| `0x00` | Leaf | Its symbol, 1 byte |
| `0x01` | Internal | Left subtree, then right subtree |
| `0x02`–`0x08` | Flat, depth `d` = opcode | 2^d symbols in code order. Codes are packed horizontally |
| `0x12`–`0x17` | Vertical flat, `d` = opcode − `0x10` | The same symbol table. Full tiles are packed in 64 lanes |

The tree must also follow these rules:

- Its depth is at most 11, so a flat subtree of depth `d` at depth `t` needs `t + d ≤ 11`.
- Every symbol appears at most once.
- No bytes follow the root.

A single leaf `00 s` describes a stream with one distinct symbol, and its blocks are empty.

```text
 01 00 61 01 00 62 00 63

 Internal (01)
 ├─ 0: Leaf 'a' (00 61)
 └─ 1: Internal (01)
       ├─ 0: Leaf 'b' (00 62)
       └─ 1: Leaf 'c' (00 63)
```

## Segment trees

See [Segment trees](FORMAT.md#segment-trees). This section is present only when feature bit 0
(`SEGMENT_TREES`) is set. It follows the first tree and lets blocks switch between trees.

```text
 ┌────────────────┬───────────────────────────┬───────────────────────────────┐
 │ k: u16, ≥ 1    │ k × (len: u16, tree)      │ B × tree index: u16           │
 │ extra trees    │                           │ 0 = first tree, 1..=k = extra │
 └────────────────┴───────────────────────────┴───────────────────────────────┘
```

## Directory

See [Block directory](FORMAT.md#block-directory). The directory holds `B + 1` pairs of
little-endian `u32` and starts at a multiple of 4 from the container start. Each offset counts
from the start of its own buffer. The first pair of a whole stream is `(0, 0)`.

```text
 ┌────────────┬────────────┬─────┬──────────────────────┐
 │ (h_0, e_0) │ (h_1, e_1) │  …  │ (h_B, e_B)           │
 │ (0, 0)     │ end of b 0 │     │ sentinel: both sizes │
 └────────────┴────────────┴─────┴──────────────────────┘
```

Block `b` uses `headers[h_b..h_(b+1)]` and `bodies[off_b..off_(b+1)]`, where
`off = e & 0x7FFF_FFFF`. Bit 31 of `e_(b+1)` marks block `b` as **raw**. A raw block's body is the
original bytes, zero-padded to `(n + 3) & !3`, and its header span is empty. Body offsets are
multiples of 4, and neither offset sequence decreases. A slice of the stream just slices the
directory and keeps its non-zero first offsets.

## Block

See [Block payload](FORMAT.md#block-payload). A coded block of `n > 0` values is defined by its
root:

| Root | Headers span | Body, before the pad to 4 |
| --- | --- | --- |
| Leaf | Empty | Empty |
| Flat, depth `d` | Empty | `ceil(n * d / 8)` code bytes |
| Internal | One node entry per internal node with values, in pre-order | Bitmaps and flat codes in the same order |

Walking the tree, an internal node holding `n` values has an `n`-bit bitmap:

- A 0 bit sends a value left and a 1 bit sends it right, keeping their order.
- The node then visits the left child with `n - n_right` values, then the right child with
  `n_right` values.
- A node that receives no values writes nothing.

A reader can skip a left subtree by walking only its header entries. Each node's body length
follows from its marker, its `n` and its header fields.

## Node entry

This is what one internal node with `n > 0` values writes. `both_leaves` is true when both of its
children are leaves.

```text
 In the headers span
 ┌────────┬────────────────────┬─────────────────────┬────────────┐
 │ marker │ n_right: u16       │ count: u16          │ coded_len: │
 │ u8     │ if not both_leaves │ sparse, both_leaves │ u16, rANS  │
 │        │ and not constant   │ only                │ only       │
 └────────┴────────────────────┴─────────────────────┴────────────┘

 In the body
 ┌─────────────────────────┬──────────────────────────────────────┐
 │ pad: sparse to 2,       │ bitmap payload, by marker            │
 │ rANS to 4               │                                      │
 └─────────────────────────┴──────────────────────────────────────┘
```

With both leaves, `n_right` is not stored, and the reader recovers it from the bitmap. A sparse
node that is not `both_leaves` gets its count from `n_right` (ones) or `n - n_right` (zeros), so it
stores no second `u16`.

## Bitmaps

See [Bitmaps](FORMAT.md#bitmaps).

| Marker | Encoding | Body at offset `b` |
| --- | --- | --- |
| `0x00` | Raw | `ceil(n / 8)` bytes, LSB first |
| `0x01` | All zero | Nothing; every value goes left |
| `0x02` | All one | Nothing; every value goes right |
| `0x03` | Sparse ones | `b & 1` pad, then `count` ascending `u16` positions of the 1 bits. Needs `1 ≤ count` and `64 * count ≤ n` |
| `0x04` | Sparse zeros | As `0x03`, listing the 0 bits |
| `0x05`, `0x06`, `0x07` | Masked | One mask bit per raw bitmap byte, then the `count: u16` bytes whose mask bit is 1. The other bytes are `0x00`, are `0xFF`, or repeat the byte before them |
| `0x80`–`0x8F`, `0xC0`–`0xCF` | rANS | Pad to 4, 32 `u32` lane states (128 B), then `u16` renormalization words, so `coded_len = 128 + 2w` |

The [rANS marker byte](FORMAT.md#rans-bitmaps) is laid out as follows:

```text
  bit   7     6      5   4      3   2   1   0
      ┌───┬──────┬──────────┬────────────────┐
      │ 1 │ flip │ variant  │     table      │
      └───┴──────┴──────────┴────────────────┘
```

- **Table `t`:** a static byte-alphabet table for a minority-bit probability of `(t + 1) / 64`.
  Its frequencies sum to 2048.
- **`flip`:** inverts the bits before coding.
- **Variant:** must be 0. Variant 0 codes bitmap bytes in stripes of 32, one byte per lane.
- **Reserved:** variants 1–3 and markers `0x08`–`0x7F`.

## Flat codes

See [Flat code layouts](FORMAT.md#flat-code-layouts). A flat node holding `n` values writes
exactly `ceil(n * d / 8)` bytes and has no header entry.

- **Horizontal** (`0x02`–`0x08`): code `i` starts at bit `i * d`, LSB first.
- **Vertical** (`0x12`–`0x17`):
  - Values are packed in full tiles of `64 * R` values, where `R = 8 / gcd(8, d)`.
  - Lane `l` packs codes `l, l + 64, …`, and byte `k` of every lane is stored together.
  - Leftover values are packed horizontally from the next byte.
  - Tiles never cross nodes or blocks.

| Depth | Rows `R` | Values per tile | Bytes per tile |
| --- | --- | --- | --- |
| 2 | 4 | 256 | 64 |
| 3 | 8 | 512 | 192 |
| 4 | 2 | 128 | 64 |
| 5 | 8 | 512 | 320 |
| 6 | 4 | 256 | 192 |
| 7 | 8 | 512 | 448 |

## Vortex `vortex.pivco`

Vortex stores a `u8` or `bool` column without the container header. The array keeps the stream's
parts apart, and its encoding ID stands in for the version byte. It pins the PIVCO format
version to 1.

```text
 vortex.pivco array
 ┌──────────────────────────────────────────────────────────────────────┐
 │ Metadata (protobuf)                                                  │
 │   1 offset into the first block   4 tree_bytes                       │
 │   2 last_block_len                5 has_validity                     │
 │   3 block_size                    6 features (must be 0)             │
 │ Buffer 0   directory                                                 │
 │ Buffer 1   headers                                                   │
 │ Buffer 2   bodies                                                    │
 │ Child 0    validity, if has_validity; null slots are coded as the    │
 │            most common valid value                                   │
 └──────────────────────────────────────────────────────────────────────┘
```

## Versions

See [Format versions](FORMAT.md#format-versions).

- Header byte 4 holds the format version.
- Version 1 is everything above: 15 tree opcodes, 37 bitmap markers and the `SEGMENT_TREES`
  feature bit.
- `FormatVersion::tree_opcodes` and `FormatVersion::bitmap_markers` list each version's values.
- A later version may only add values.
