<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
-->

# PIVCO wire format

This document defines the bytes that `pivco` writes and the rules for extending them. The
[`wire`](src/wire.rs) module parses and writes every field whose unlisted values are reserved:
tree opcodes ([`TreeOpcode`]), bitmap markers ([`BitmapMarker`]) and the byte container header
([`ContainerHeader`]). Its tests check that each parser accepts exactly the values listed here.

[`TreeOpcode`]: src/wire.rs
[`BitmapMarker`]: src/wire.rs
[`ContainerHeader`]: src/wire.rs

All integers are little-endian.

The format has two containers that share one tree and one block layout:

```text
 Integer codec, embedded in a host such as Vortex          Byte container, self-contained
 ┌──────────────────────────────────────────────┐         ┌──────────────────────────────┐
 │ host metadata: tree bytes, features (u64),   │         │ header (18 B)                │
 │   block_shift, last_block_len                │         │ tree                         │
 ├──────────────────────────────────────────────┤         │ block offsets (u32 × n + 1)  │
 │ block_headers  (u32 words, n + 1 entries)    │         │ block payloads               │
 │ tree_payload   (block payloads, back to back)│         └──────────────────────────────┘
 │ raw_bits       (u64 words, Pow2-Bin low bits)│
 └──────────────────────────────────────────────┘
```

The examples below are real encoder output. They use tiny inputs so every byte fits on a line.

## Extension rules

1. **Every value not listed here is reserved, and readers reject it.** This covers tree opcodes,
   bitmap markers, rANS variants and feature bits. A reader fails with an error instead of
   guessing, so a later format can give a reserved value a meaning without an old reader
   misreading the data.
2. **A value, once assigned, keeps its meaning.** It is never reused for something else, even
   after it stops being written.
3. **Readers check everything at load time.** Feature bits and the tree are checked once per
   stream. Markers are checked once per node per block. The per-value loops never branch on
   format options, so reserving space costs nothing per value.
4. **Writers emit the oldest encoding that represents the data.** A stream that uses no new
   feature stays readable by every older reader.
5. **New data can need a new reader. Old data never does.** Every reader decodes everything that
   older writers produced.

### Where a change goes

| Change | Mechanism | Old reader on new data |
| --- | --- | --- |
| New tree node kind | New tree opcode | Rejects: unknown opcode |
| New bitmap codec | New bitmap marker | Rejects: unknown marker |
| Different rANS lanes or tables | New rANS variant | Rejects: unknown variant |
| Anything an old reader would misread, such as a header stride, a new payload section or a flat layout | New feature bit | Rejects: unsupported feature |
| New tree construction strategy (`PivcoTreeMode`) | None; the writer chooses it | Reads it |

Do not assign ranges to features that are not designed yet. Reserve the next value only when its
encoding is specified.

## Feature bits

[`FormatFeatures`](src/format.rs) is a `u64` bit set. No bit is defined yet, so every stream
written today has the value `0`.

| Container | Where the bits live |
| --- | --- |
| Integer codec embedded in a host format, such as Vortex | A `u64` field next to the tree bytes, owned by the host. Hosts must store the features the encoder reports and check them with `FormatFeatures::from_bits` before they read any buffer. |
| Byte container | Header byte 5, which holds the low 8 bits. |

For example, a reader of this version accepts `FormatFeatures::from_bits(0)` and rejects
`from_bits(0x1)` with "Unsupported PIVCO format features 0x1", because bit 0 is not defined yet.

## Tree

A tree serializes in pre-order. Each node starts with a one-byte opcode.

| Opcode | Node | Followed by |
| --- | --- | --- |
| `0x00` | Leaf | Symbol (1 byte) |
| `0x01` | Internal node | Left child, then right child |
| `0x02`–`0x06` | Flat subtree of depth `d = opcode` | `2^d` symbols, one byte each, in code order |
| Others | Reserved | — |

A tree that is a single leaf describes a stream with one distinct symbol, and its blocks have
empty payloads. An empty stream uses the tree `00 00`. Symbols are unique. The integer codec only accepts symbols below 150, the size of the Pow2-Bin alphabet.

**Example.** The 16 values `0 0 0 1 0 2 0 1 0 3 0 0 1 0 0 2` (ten `0`s, three `1`s, two `2`s,
one `3`) get the Huffman codes `0` → `0`, `1` → `10`, `2` → `110`, `3` → `111`. Each `0` bit
of a code goes left and each `1` bit goes right:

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

## Integer codec buffers

The integer codec produces three buffers:

- `block_headers`: `u32` words, one entry per block, followed by a final sentinel entry. Each
  entry has one word, the byte offset into `tree_payload`. When the tree has extra bits, each
  entry has a second word, the word offset into `raw_bits`, so an entry is 4 or 8 bytes.
- `tree_payload`: the payload of every block, back to back.
- `raw_bits`: `u64` words of verbatim low bits for symbols with extra bits (Pow2-Bin). The
  buffer is empty when no symbol has extra bits.

The host stores `block_shift` (`10..=13`), `last_block_len` and the tree.

**Example with raw bits.** The 12 values `3 3 100 3 3 200 3 1000 3 3 3 3` map to Pow2-Bin
symbols, extra-bit counts and raw bits as follows:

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

### Block payload

A block visits the tree in pre-order. Nodes that receive no values in the block write nothing.

- **Leaf**: nothing.
- **Flat subtree of depth `d`**: one `d`-bit code per value, packed LSB-first.
- **Internal node with `n` values**: a bitmap of `n` bits, where `1` means the value goes right.
  If the left child is not a leaf, a `u16` follows with the byte length of the left subtree's
  payload, so a reader can skip it. The left subtree's payload follows, then the right subtree's
  payload.

Every block's payload is padded with zero bytes to a multiple of 4.

```text
 internal node with n values
 ┌──────────────┬──────────────────────────┬───────────────┬────────────────┐
 │ bitmap       │ left_len: u16            │ left subtree  │ right subtree  │
 │ (n bits,     │ only if the left child   │ payload       │ payload        │
 │ marker first)│ is not a leaf            │               │                │
 └──────────────┴──────────────────────────┴───────────────┴────────────────┘
```

**Example.** The first tree above encodes `0 0 0 1 0 2 0 1 0 3 0 0 1 0 0 2` as one block of 8
bytes, `00 a8 92 00 2a 00 02 00`:

| Bytes | Node | Meaning |
| --- | --- | --- |
| `00 a8 92` | root, 16 values | Raw bitmap. Values 3, 5, 7, 9, 12 and 15 are nonzero and go right: `0xa8` = bits 3, 5, 7 and `0x92` = bits 9, 12, 15 |
| — | left leaf `0` | Nothing. No `left_len`, because the left child is a leaf |
| `00 2a` | internal, 6 values `1 2 1 3 1 2` | Raw bitmap `0b101010`: the `2`s and the `3` go right |
| `00 02` | internal, 3 values `2 3 2` | Raw bitmap `0b010`: the `3` goes right |
| `00` | — | Padding to 8 bytes |

**Example with `left_len`.** With flat subtrees turned off, `0 1 2 3 0 1 2 3` builds the tree
`01 01 00 00 00 01 01 00 02 00 03`, whose root has two internal children. The payload is
`00 cc 02 00 00 0a 00 0a`: the root bitmap `00 cc`, then `left_len` = `02 00` (2 bytes), then
the left payload `00 0a` and the right payload `00 0a`. A reader that only wants the right
subtree skips 2 bytes.

**Example with a flat subtree.** The tree `02 00 01 02 03` encodes `0 1 2 3 3 2 1 0` as the
2-bit codes `00 01 10 11 11 10 01 00`, packed LSB-first into `e4 1b`, then padded:
`e4 1b 00 00`.

### Bitmaps

A bitmap starts with a marker byte:

| Marker | Encoding | Followed by |
| --- | --- | --- |
| `0x00` | Raw | `ceil(n / 8)` bytes, LSB-first |
| `0x01` | All zero | Nothing |
| `0x02` | All one | Nothing |
| `0x03` | Sparse ones | Zero or one pad bytes so that the next field is 2-byte aligned, then `count: u16`, then `count` ascending `u16` positions of the one bits |
| `0x04` | Sparse zeros | As `0x03`, listing the zero bits |
| `0x80`–`0xFF` | rANS | See below |
| Others | Reserved | — |

The rANS marker byte is `0x80 | flip << 6 | variant << 4 | table`:

```text
  bit   7     6      5   4      3   2   1   0
      ┌───┬──────┬──────────┬────────────────┐
      │ 1 │ flip │ variant  │     table      │
      └───┴──────┴──────────┴────────────────┘
```

- `table` (bits 0–3) selects one of 16 static Bernoulli tables, with `p = (table + 1) / 64`.
- `variant` (bits 4–5) must be `0`: 32 interleaved lanes with `u32` states and the static tables.
  The values `1`–`3` are reserved.
- `flip` (bit 6) means that the coded bits are inverted.

After the marker come 0–3 pad bytes, then `coded_len: u16`, then 32 `u32` lane states, then the
`u16` words. `coded_len` counts the states and the words. The pad places the states at an offset
that is a multiple of 4 from the start of `tree_payload`.

Writers choose the cheapest encoding. Readers accept any valid one.

**Examples.**

| Marker byte | Reads as |
| --- | --- |
| `0x86` | rANS, no flip, variant 0, table 6 (`p = 7/64`) |
| `0xc7` | rANS, flipped, variant 0, table 7 (`p = 8/64`) |
| `0x96` | Rejected: variant 1 is reserved |
| `0x05` | Rejected: reserved marker |

A 2,048-value bitmap with ones at positions 17, 503, 1029 and 2001 is stored as sparse ones in
12 bytes instead of 256 raw bytes:

```text
 03     00     04 00    11 00   f7 01   05 04   d1 07
 marker pad    count=4  17      503     1029    2001
```

The marker sits at offset 0, so one pad byte puts `count` at offset 2.

A rANS bitmap is laid out as:

```text
 offset m   m+1 … s-3    s-2              s                       s+128
 ┌────────┬───────────┬──────────────┬───────────────────────┬──────────────────────┐
 │ marker │ pad 0..3  │ coded_len    │ lane states           │ renorm words         │
 │ (u8)   │           │ (u16)        │ [u32; 32] = 128 bytes │ [u16; w]             │
 └────────┴───────────┴──────────────┴───────────────────────┴──────────────────────┘
 s is the first multiple of 4 that is at least m + 3; coded_len = 128 + 2w
```

## Byte container

The self-contained byte container is laid out as follows:

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 4 | Magic `PVCO` |
| 4 | 1 | Version, `1` |
| 5 | 1 | Feature bits 0–7, `0` |
| 6 | 2 | Block size in bytes |
| 8 | 8 | Total length |
| 16 | 2 | Tree length |
| 18 | — | Tree, then `u32` block offsets with a sentinel, then the payload |

Payloads use the block layout above.

**Example.** `compress_bytes(b"abracadabra", ByteOptions::ph())` writes these 42 bytes:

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
