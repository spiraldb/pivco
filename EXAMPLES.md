<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
-->

# PIVCO wire format examples

This document walks through the bytes that `pivco` writes, using the smallest inputs that show
each pattern. [Part 1](#part-1-byte-encoding) covers byte encoding: the tree, the block payload,
the bitmaps and the byte container. [Part 2](#part-2-integer-encoding) adds what integers need on
top of that: Pow2-Bin symbols, raw bits and the integer codec buffers. Every byte shown is real
encoder output, checked by decoding it back.

[`FORMAT.md`](FORMAT.md) is the specification. This document only illustrates it. Where the two
disagree, `FORMAT.md` is correct.

Conventions:

- Bytes are in hexadecimal, in wire order. Multi-byte integers are little-endian, so the `u16`
  value 503 (`0x01f7`) appears as `f7 01`.
- Bit `i` of a bitmap is bit `i % 8` of byte `i / 8`, where bit 0 is the least significant bit.
  This is what "LSB-first" means in the spec. The byte `0a` is `0b1010`, so it holds positions 1
  and 3.

## Part 1: Byte encoding

Byte encoding compresses a byte string into one self-contained blob. Every byte value is a
symbol, so a byte string needs no transformation before it goes into the tree. The encoder:

1. counts how often each byte occurs and builds a Huffman tree over the bytes that occur
   ([Tree](#tree));
2. cuts the input into blocks and writes each block as one bitmap per tree node
   ([Block payload](#block-payload));
3. stores each bitmap in whichever form suits it: raw, constant, a position list or rANS
   ([Bitmaps](#bitmaps));
4. puts a header, the tree, a block offset table and the payloads into one blob
   ([Byte container](#byte-container)).

The running example is the four bytes `abac`: one repeated byte and a tree with two internal
nodes. `compress_bytes(b"abac", ByteOptions::ph())` writes 38 bytes, and each section explains one
piece of them. A few sections need a different input to show their pattern, and each uses the
shortest one that does.

### The idea

A Huffman code gives frequent symbols short codes. For `abac` the codes are `a` → `0`, `b` → `10`
and `c` → `11`. The classic layout writes the codes one after another, `0 10 0 11`, and a reader
has to decode them one at a time, because it cannot know where the second code starts until it
has read the first.

A Huffman code is also a binary tree: a `0` bit goes left and a `1` bit goes right. A wavelet tree
stores the same bits grouped by tree node instead of by value. The root stores the first bit of
every value. The values whose first bit is `1` move to the right child, in their original order,
and that child stores their second bits:

```text
 values           a b a c
 root bitmap      0 1 0 1      0 = a; 1 = go right
                    │   │
 went right         b   c
 right bitmap       0   1      0 = b; 1 = c
```

The two bitmaps hold 6 bits, the same as the plain code stream `0 10 0 11`. The bits are only
rearranged, and that has three uses:

- **A whole block decodes in parallel.** A node rebuilds its values by merging its two children
  under the control of one bitmap, with no value waiting for the previous code to end.
- **One value can be read on its own.** Read its bit in the root, count the `1`s before it to find
  its position in the child, and repeat.
- **Each bitmap can be compressed again.** A bitmap that is almost all `0`s or all `1`s can cost
  far less than one bit per value. This is what the [bitmap markers](#bitmaps) are for.

### Tree

The tree is stored once and shared by every block. It is written in pre-order, and every node
starts with a one-byte opcode: `01` is an internal node, followed by its left child and then its
right child, and `00` is a leaf, followed by its symbol.

```text
 01 00 61 01 00 62 00 63

 01              root
    00 61          left: leaf 'a'
    01             right: internal node
       00 62         left: leaf 'b'
       00 63         right: leaf 'c'
```

When all `2^d` symbols under a node sit `d` levels below it, the tree can store them as one flat
subtree, which gives each value a fixed `d`-bit code instead of `d` bitmaps. The opcode is the
depth `d` (2 to 6), followed by the `2^d` symbols in code order. The four equally frequent bytes
`abcd` give the tree `02 61 62 63 64`: depth 2, then `a`, `b`, `c` and `d` for the codes `00`,
`01`, `10` and `11`.

A tree that is a single leaf describes a stream with one distinct symbol, and its blocks have
empty payloads. An empty stream uses the tree `00 00`.

See [Tree](FORMAT.md#tree) in the spec.

### Block payload

A block's payload is its bitmaps in the same pre-order as the tree. Each bitmap starts with a
marker byte that says how it is stored, and `00` means raw. The payload stores no counts: the root
holds every value of the block, a node's right child holds as many values as its bitmap has `1`s,
and its left child holds the rest. A leaf writes nothing. The payload is padded with zeros to a
multiple of 4 bytes.

`abac` is one block with the payload `00 0a 00 02`:

```text
 offset  bytes  node              n   bits, position 0 first
 0       00     root: marker      4   raw
 1       0a     root: bitmap          0 1 0 1    positions 1 and 3 go right
 -              left leaf 'a'     2   nothing
 2       00     right: marker     2   raw
 3       02     right: bitmap         0 1        position 1 goes right
 -              leaves 'b', 'c'   1   nothing
```

The payload is already 4 bytes long, so it has no padding.

**Decoding the whole block.** Each internal node merges its children: it walks its bitmap and
takes the next value from the left child for a `0` and from the right child for a `1`. A leaf with
`k` values gives `k` copies of its symbol.

```text
 right node   left b, right c          bits 0 1       ->  b c
 root         left a a, right b c      bits 0 1 0 1   ->  a b a c
```

**Reading one value.** To read position 3, follow it down. At each node, `rank1(p)` is the number
of `1`s before position `p`. A `1` bit moves to the right child at position `rank1(p)`. A `0` bit
moves to the left child at position `p - rank1(p)`.

```text
 root    p = 3   bit 1   rank1(3) = 1   -> right, p = 1
 right   p = 1   bit 1                  -> right leaf: 'c'
```

#### `left_len`

A reader that wants only the right child has to skip the left child's payload, and the size of
that payload depends on how its bitmaps were stored. So when the left child is not a leaf, a `u16`
named `left_len` follows the node's bitmap and gives the byte length of the left subtree's
payload. A leaf writes nothing, so it needs no length.

With flat subtrees turned off (`ByteOptions { allow_flat: false, ..ByteOptions::ph() }`), `abcd`
builds the tree `01 01 00 61 00 62 01 00 63 00 64`, whose root has two internal children, and the
payload `00 0c 02 00 00 02 00 02`:

```text
 offset  bytes  field
 0       00 0c  root bitmap: 0 0 1 1, so 'c' and 'd' go right
 2       02 00  left_len = 2
 4       00 02  left node, values a b: bits 0 1
 6       00 02  right node, values c d: bits 0 1
```

To read position 3, the root bit is `1` and `rank1(3) = 1`, so the value is at position 1 of the
right child. The right child starts at `4 + left_len = 6`, so the reader never looks at bytes 4
and 5. Bit 1 of `02` is `1`, so the value is `d`.

#### Flat subtree

A flat subtree of depth `d` writes one `d`-bit code per value and no bitmaps. The codes are packed
back to back, with the first value in the lowest bits.

With the tree `02 61 62 63 64`, `abcd` has the payload `e4 00 00 00`. `e4` is `0b11100100`. Taking
two bits at a time from the right gives `00`, `01`, `10`, `11`, the symbols `a`, `b`, `c`, `d`.
Three zero bytes pad the payload to 4.

See [Block payload](FORMAT.md#block-payload) in the spec.

### Bitmaps

Every internal node that receives values writes one bitmap per block, so bitmaps are where most of
a payload's bytes go. The marker byte names the encoding:

| Marker | Encoding | Then |
| --- | --- | --- |
| `00` | Raw | `ceil(n / 8)` bytes |
| `01` | All zero: every value goes left | Nothing |
| `02` | All one: every value goes right | Nothing |
| `03` | Sparse ones | A pad to 2-byte alignment, `count: u16`, then `count` positions |
| `04` | Sparse zeros | As `03`, listing the zeros |
| `80`–`ff` | rANS | See [rANS](#rans) |

In every case a reader finds the end of the bitmap without decoding it.

#### All zero and all one

Blocks share one tree, so one block can be missing symbols that another has. Encoding `abacbcbcaaaa`
with 4-byte blocks (`ByteOptions::ph().with_block_size(4)`) gives three blocks with the tree
`01 00 61 01 00 62 00 63`:

```text
 block 0  abac   00 0a 00 02   as in the running example
 block 1  bcbc   02            root: all one, every value goes right
                 00 0a         right: raw, bits 0 1 0 1, so b c b c
                 00            padding
 block 2  aaaa   01            root: all zero, every value goes left
                 00 00 00      padding; the right node gets no values and writes nothing
```

#### Sparse ones

128 bytes of `a` with a single `b` at position 64, under `ByteOptions::pha()`, give the tree
`01 00 61 00 62` and the payload `03 00 01 00 40 00 00 00`:

```text
 offset  bytes  field
 0       03     marker: sparse ones
 1       00     pad, so that count is 2-byte aligned
 2       01 00  count = 1
 4       40 00  position 64
 6       00 00  padding to 8
```

A raw bitmap would take 17 bytes, the marker and 16 bytes of bits. With 100 values and one `b`,
this encoder still writes raw. The pad byte appears only when the marker is at an even offset in
the block. `04` is the same layout listing the positions of the `0`s.

#### rANS

For a bitmap that is skewed but has too many rare bits for a list, the encoder can use rANS, an
entropy coder. 2,048 bytes of `a` with a `b` wherever `i % 20 == 7` give 103 `b`s. Under
`ByteOptions::pha()` the root bitmap takes 184 bytes instead of 257:

```text
 offset  bytes          field
 0       83             marker 0b1000_0011: rANS, flip 0, variant 0, table 3 (p = 4/64)
 1       00             pad, so that the lane states start at a multiple of 4
 2..3    b4 00          coded_len = 180 = 128 + 2 x 26
 4..131  3c 37 02 00    32 lane states, u32 each: lane 0 = 0x0002373c,
         ae 4c 26 00      lane 1 = 0x00264cae, ... lane 31 = 0x00264cae
 132..183 85 54 85 54   26 renorm words, u16 each, ending ... 78 17 5a 5a
```

The bitmap is coded as 32 interleaved lanes. The lane states and the renorm words together carry
the coded data, and `coded_len` gives their size, because it does not follow from `n`. If the rare
bit were `0`, the encoder would code the inverted bitmap and set flip: the inverse of this bitmap
is written with the marker `c3`.

The marker bits are `1` (bit 7), `flip` (bit 6), `variant` (bits 4 and 5) and `table` (bits 0 to
3). Some markers read by hand:

| Marker byte | Reads as |
| --- | --- |
| `0x86` | rANS, no flip, variant 0, table 6 (`p = 7/64`) |
| `0xc7` | rANS, flipped, variant 0, table 7 (`p = 8/64`) |
| `0x96` | Rejected: variant 1 is reserved |
| `0x05` | Rejected: reserved marker |

The rejected rows show the [extension rules](FORMAT.md#extension-rules): a reader fails on a value
the spec does not list, so a later version can give it a meaning without an old reader misreading
new data.

See [Bitmaps](FORMAT.md#bitmaps) in the spec.

### Byte container

The byte container holds everything in one blob: a header, the tree, the block offsets and the
payloads. Here are all 38 bytes of `abac`:

```text
 offset 0    50 56 43 4f  01  00  00 80  04 00 00 00 00 00 00 00  08 00     header
             └── PVCO ─┘  v1  feat  block   length 4             tree_len 8
                                    32768
 offset 18   01 00 61 01 00 62 00 63                                       tree
 offset 26   00 00 00 00  04 00 00 00                                      block offsets: 0, end 4
 offset 34   00 0a 00 02                                                   block 0 payload
```

The block size is 32,768, the default on the platform that produced these bytes. Some platforms
default to 16,384 and would write `00 40`. There is one block per block size of input, rounded up,
and the offset table has one more entry than there are blocks, so the last entry marks where the
last block ends. Offsets count from the start of the payloads.

With 4-byte blocks, `abacbcbcaaaa` from [All zero and all one](#all-zero-and-all-one) is 54 bytes:
the header now has block size `04 00` and length `0c`, the tree is unchanged, the offsets are
`0, 4, 8, 12`, and the three 4-byte payloads start at offset 42.

See [Byte container](FORMAT.md#byte-container) in the spec.

## Part 2: Integer encoding

Integer encoding compresses a column of `u64` values for a host format such as Vortex. It reuses
everything in Part 1: the same tree, block payloads and bitmaps. Two things change:

1. **Values become symbols.** A `u64` column can hold far more distinct values than a tree can
   have leaves, so each value is split into a small symbol, which goes through the tree, and
   extra low bits, which are stored verbatim ([Values to symbols](#values-to-symbols)).
2. **The host is the container.** The codec writes three buffers and a few small fields, and the
   host stores them where it likes
   ([Integer codec buffers with raw bits](#integer-codec-buffers-with-raw-bits)).

The examples reuse the shape of `abac`, so only the new parts need explaining. Integer blocks
hold at least 1,024 values, so the multi-block example is the one place with a longer input.

### Values to symbols

Pow2-Bin maps each `u64` to one of 150 symbols:

- A value below 32 is its own symbol and has no extra bits.
- For a value `v` of 32 or more, let `k = floor(log2(v))`. The symbol keeps the leading `1` and
  the bit below it, and the `k - 1` bits below those are extra bits. The symbol is
  `32 + 2 × (k - 5) + b`, where `b` is the bit below the leading `1`.

So each power-of-two range `[2^k, 2^(k+1))` splits into two symbols, a lower and an upper half:

| Values | Symbol | Extra bits |
| --- | --- | --- |
| `0`, `1`, `2`, … `20`, … `31` | the value itself | 0 |
| `32..=47` | `32` (`0x20`) | 4 |
| `48..=63` | `33` (`0x21`) | 4 |
| `64..=95` | `34` (`0x22`) | 5 |
| `96..=127` | `35` (`0x23`) | 5 |
| … | … | … |
| `1024..=1535` | `42` (`0x2a`) | 9 |
| `1536..=2047` | `43` (`0x2b`) | 9 |
| `2048..=3071` | `44` (`0x2c`) | 10 |
| `3072..=4095` | `45` (`0x2d`) | 10 |
| … | … | … |
| `2^63 ..= 2^63 + 2^62 - 1` | `148` (`0x94`) | 62 |
| `2^63 + 2^62 ..= 2^64 - 1` | `149` (`0x95`) | 62 |

A reader inverts the mapping from the symbol `s` alone. For `s < 32` the value is `s`. Otherwise
`e = 4 + (s - 32) / 2` is the number of extra bits (integer division), the base is
`(2 + (s - 32) % 2) << e`, and the value is the base with the next `e` bits of `raw_bits` in its
low bits. The extra-bit count is a property of the symbol, so no length field is needed.

When no symbol of a stream has extra bits, `raw_bits` is empty. The byte container never has raw
bits. See [Integer codec buffers](FORMAT.md#integer-codec-buffers) in the spec.

### Integer codec buffers with raw bits

The codec writes three buffers:

- `tree_payload`: every block's payload, back to back, exactly as in Part 1.
- `raw_bits`: the extra bits, packed LSB-first into `u64` words, in value order. Each block starts
  on a new word.
- `block_headers`: one entry per block and then a final entry that marks the end, as in the byte
  container. An entry is the block's byte offset into `tree_payload`, and, when the tree has a
  symbol with extra bits, also its word offset into `raw_bits`.

The host stores the tree, the feature bits, `block_shift` and `last_block_len`. Every block but
the last holds `2^block_shift` values, and the last holds `last_block_len`.

#### One block

The four values `3 100 3 1000` have the same shape as `abac`. Their symbols are `3`, `35`, `3`,
`41`, so `3` plays the part of `a`, `35` (for 100) of `b` and `41` (for 1000) of `c`. With
`PivcoOptions::ph()` the encoder writes:

```text
 tree           01 00 03 01 00 23 00 29          the abac tree, with symbols 3, 35 and 41
 tree_payload   00 0a 00 02                      the same bytes as abac
 block_headers  [0, 0, 4, 1]                     (payload offset, raw word offset) for block 0,
                                                 then the end: 4 bytes, 1 word
 raw_bits       [0x1d04]                         = 4 | 232 << 5
 block_shift    12, last_block_len 4
```

To finish decoding, the reader takes each symbol's extra bits from `raw_bits` in value order and
adds them to the symbol's base:

| Value | Symbol | Base | Extra bits | Raw bits | Bits of `0x1d04` |
| --- | --- | --- | --- | --- | --- |
| `3` | `3` | — | 0 | — | — |
| `100` | `35` (`0x23`) | 96 | 5 | `4` | 0–4 |
| `3` | `3` | — | 0 | — | — |
| `1000` | `41` (`0x29`) | 768 | 8 | `232` | 5–12 |

#### Several blocks

With `PivcoOptions::pha().with_block_shift(10)`, 2,500 values make three blocks of 1,024, 1,024 and
452 values. Value `i` is `1000 + i` when `i % 100 == 99` and `7` otherwise, so 25 values have extra
bits. The host stores `block_shift` = 10, `last_block_len` = 452 and the tree `01 00 07 02 2a 2b 2c
2d`: the leaf 7, then a flat subtree of depth 2 with the symbols 42 and 43 (9 extra bits each) and
44 and 45 (10 extra bits each).

`block_headers` has four 8-byte entries, one for each block and the end entry:

```text
 offset  bytes                      tree_payload offset   raw_bits word offset
 0       00 00 00 00  00 00 00 00   0                     0      block 0
 8       1c 00 00 00  02 00 00 00   28                    2      block 1
 16      38 00 00 00  04 00 00 00   56                    4      block 2
 24      48 00 00 00  05 00 00 00   72                    5      end: the buffer lengths
```

`tree_payload` is 72 bytes. Blocks 0 and 1 have the same shape as block 2, which is:

```text
 block 2, offset 56, 16 bytes, 452 values
 03 00 05 00                         root: sparse ones, pad, count = 5
 33 00 97 00 fb 00 5f 01 c3 01       positions 51, 151, 251, 351, 451
 ff 03                               flat subtree: five times code 3, the symbol 45
```

`raw_bits` is five `u64` words, and each block starts on a new word. Block 0 has ten 9-bit
fields in words 0 and 1, block 1 has ten 10-bit fields in words 2 and 3, and block 2 has five
10-bit fields in word 4, which is `0x0001ab51ce31fc1b`.

To read value `i`, a reader:

1. Finds the block: `k = i >> block_shift` and the position in it, `p = i & (2^block_shift - 1)`.
   For `i = 2299`, `k = 2` and `p = 251`.
2. Reads entries `k` and `k + 1` of `block_headers`, at byte `8k`: the block's payload is
   `tree_payload[56..72]` and its raw bits are words `4..5`.
3. Takes the block's length: `2^block_shift`, or `last_block_len` for the last block. Block 2
   holds 452 values, which is the `n` of its root.
4. Decodes the symbol at `p` as in [Block payload](#block-payload). The root's sparse list
   holds 251 as its third entry, so the value goes right and is at position 2 of the 5 values
   there. Its flat code is bits 4 and 5 of `ff 03`, which is 3, the symbol 45.
5. Adds the raw bits. Symbol 45 covers `3072..=4095` and has 10 extra bits. The two values before
   it in the block, at positions 51 and 151, also have 10 each, so its field starts at bit 20 of
   word 4: `(0x0001ab51ce31fc1b >> 20) & 0x3ff = 227`, and `3072 | 227 = 3299`.

The number of blocks is the number of entries minus one, and the stream holds
`2 × 1,024 + 452 = 2,500` values. No other block is touched.

See [Integer codec buffers](FORMAT.md#integer-codec-buffers) in the spec.

## Feature bits

Markers and opcodes cover changes that a reader meets while parsing. Some changes would make a
reader misread the data before it reaches any marker, such as a header entry of a different size.
Feature bits cover those. They are checked once, before any buffer is read, and a stream sets a
bit only when it depends on that feature.

No feature is defined yet, so every stream written today has the value `0`. In the byte container
the bits are header byte 5, the `00` after the version. In the integer codec they are a `u64` that
the host stores next to the tree.

A reader of this version accepts `FormatFeatures::from_bits(0)` and rejects `from_bits(0x1)` with
"Unsupported PIVCO format features 0x1; a newer pivco version wrote this data", because bit 0 is
not defined yet.

See [Feature bits](FORMAT.md#feature-bits) in the spec.
