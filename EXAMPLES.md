<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
-->

# PIVCO wire format examples

These examples walk through the layouts that [`FORMAT.md`](FORMAT.md) specifies, using tiny
inputs so that every byte fits on a line. The bytes are real encoder output. Where this document
and `FORMAT.md` disagree, `FORMAT.md` is correct.

## Tree

The 16 values `0 0 0 1 0 2 0 1 0 3 0 0 1 0 0 2` (ten `0`s, three `1`s, two `2`s, one `3`) get
the Huffman codes `0` → `0`, `1` → `10`, `2` → `110`, `3` → `111`. Each `0` bit of a code goes
left and each `1` bit goes right:

```text
 tree bytes: 01 00 00 01 00 01 01 00 02 00 03

            01 (root)
           /         \
      00 00 (0)       01
                     /   \
              00 01 (1)   01
                         /   \
                  00 02 (2)   00 03 (3)
```

Four equally frequent symbols form one flat subtree of depth 2 instead: the values
`0 1 2 3 3 2 1 0` give the tree `02 00 01 02 03`, an opcode `02` and then the symbols for codes
`00`, `01`, `10`, `11`.

See [Tree](FORMAT.md#tree) in the spec.

## Block payload

The tree from [Tree](#tree) encodes `0 0 0 1 0 2 0 1 0 3 0 0 1 0 0 2` as one block of 8 bytes,
`00 a8 92 00 2a 00 02 00`:

| Bytes | Node | Meaning |
| --- | --- | --- |
| `00 a8 92` | root, 16 values | Raw bitmap. Values 3, 5, 7, 9, 12 and 15 are nonzero and go right: `0xa8` = bits 3, 5, 7 and `0x92` = bits 9, 12, 15 |
| — | left leaf `0` | Nothing. No `left_len`, because the left child is a leaf |
| `00 2a` | internal, 6 values `1 2 1 3 1 2` | Raw bitmap `0b101010`: the `2`s and the `3` go right |
| `00 02` | internal, 3 values `2 3 2` | Raw bitmap `0b010`: the `3` goes right |
| `00` | — | Padding to 8 bytes |

See [Block payload](FORMAT.md#block-payload) in the spec.

### `left_len`

With flat subtrees turned off, `0 1 2 3 0 1 2 3` builds the tree
`01 01 00 00 00 01 01 00 02 00 03`, whose root has two internal children. The payload is
`00 cc 02 00 00 0a 00 0a`: the root bitmap `00 cc`, then `left_len` = `02 00` (2 bytes), then
the left payload `00 0a` and the right payload `00 0a`. A reader that only wants the right
subtree skips 2 bytes.

### Flat subtree

The tree `02 00 01 02 03` encodes `0 1 2 3 3 2 1 0` as the 2-bit codes
`00 01 10 11 11 10 01 00`, packed LSB-first into `e4 1b`, then padded: `e4 1b 00 00`.

## Integer codec buffers with raw bits

The 12 values `3 3 100 3 3 200 3 1000 3 3 3 3` map to Pow2-Bin symbols, extra-bit counts and raw
bits as follows:

| Value | Symbol | Extra bits | Raw bits |
| --- | --- | --- | --- |
| `3` | `3` | 0 | — |
| `100` | `35` (`0x23`) | 5 | `4` |
| `200` | `37` (`0x25`) | 6 | `8` |
| `1000` | `41` (`0x29`) | 8 | `232` |

The encoder writes:

```text
 tree          01 00 03 01 00 29 01 00 23 00 25
 block_headers [0, 0, 8, 1]          entry = (tree_payload offset, raw_bits word offset)
                └─┬─┘ └─┬─┘          8 bytes per entry, because the tree has extra bits
              block 0  sentinel
 tree_payload  00 a4 00 00 03 00 02 00
 raw_bits      [0x74104]             = 4 | 8 << 5 | 232 << 11, in value order, LSB-first
```

See [Integer codec buffers](FORMAT.md#integer-codec-buffers) in the spec.

## Bitmaps

### Marker bytes

| Marker byte | Reads as |
| --- | --- |
| `0x86` | rANS, no flip, variant 0, table 6 (`p = 7/64`) |
| `0xc7` | rANS, flipped, variant 0, table 7 (`p = 8/64`) |
| `0x96` | Rejected: variant 1 is reserved |
| `0x05` | Rejected: reserved marker |

### Sparse ones

A 2,048-value bitmap with ones at positions 17, 503, 1029 and 2001 is stored as sparse ones in
12 bytes instead of 256 raw bytes:

```text
 03     00     04 00    11 00   f7 01   05 04   d1 07
 marker pad    count=4  17      503     1029    2001
```

The marker sits at offset 0, so one pad byte puts `count` at offset 2.

See [Bitmaps](FORMAT.md#bitmaps) in the spec.

## Byte container

`compress_bytes(b"abracadabra", ByteOptions::ph())` writes these 42 bytes:

```text
 50 56 43 4f  01  00  00 80  0b 00 00 00 00 00 00 00  08 00     header (18 bytes)
 └── PVCO ─┘  v1  features  block 32768  len 11       tree_len 8
 01 00 61 02 62 63 64 72                                       tree: root, leaf 'a',
                                                               flat d=2 [b c d r]
 00 00 00 00  08 00 00 00                                      block offsets: 0, sentinel 8
 00 56 03  9c 0c  00 00 00                                     block 0 payload
 └ root ┘  └flat┘ └ pad ┘
```

The root bitmap `56 03` marks the six letters that are not `a` (`b r c d b r`), and the flat
subtree packs their 2-bit codes `00 11 01 10 00 11` into `9c 0c`.

See [Byte container](FORMAT.md#byte-container) in the spec.

## Feature bits

A reader of this version accepts `FormatFeatures::from_bits(0)` and rejects `from_bits(0x1)` with
"Unsupported PIVCO format features 0x1", because bit 0 is not defined yet.

See [Feature bits](FORMAT.md#feature-bits) in the spec.
