<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
-->

# PIVCO wire format examples

This document is a guided tour of the bytes that `pivco` writes. It starts with the idea behind
the format and then builds up one layer at a time: values become symbols, symbols get a tree, a
tree and a block of values give a payload, payloads are made of bitmaps, and blocks are collected
into one of two containers. Each step says what problem the layout solves, shows real encoder
output for a small input, and explains how to read those bytes by hand.

[`FORMAT.md`](FORMAT.md) is the specification. This document only illustrates it. Where the two
disagree, `FORMAT.md` is correct.

Conventions:

- Bytes are in hexadecimal, in wire order. Multi-byte integers are little-endian, so the `u16`
  value 503 (`0x01f7`) appears as `f7 01`.
- Bit `i` of a bitmap is bit `i % 8` of byte `i / 8`, where bit 0 is the least significant bit.
  This is what "LSB-first" means in the spec. The byte `a8` is `0b10101000`, so it holds
  positions 3, 5 and 7.

## The idea in five minutes

### From Huffman codes to a wavelet tree

A Huffman code gives frequent symbols short codes and rare symbols long ones. The classic way to
store the result is one long bitstream of codes. That stream is compact, but it must be decoded
one value at a time, because nobody knows where the second code starts until the first has been
decoded.

A Huffman code is also a binary tree. Each symbol is a leaf, and its code is the path from the
root: a `0` bit goes left and a `1` bit goes right. A Huffman wavelet tree stores the same bits,
but groups them by tree node instead of by value. The root gets the first bit of every value's
code. The values whose first bit was `1` move to the right child, in their original order, and
that child stores their second bits. This repeats until every value reaches a leaf.

The running example of this document has 16 values with the codes `0` → `0`, `1` → `10`,
`2` → `110`, `3` → `111`:

```text
 values, in order               0 0 0 1 0 2 0 1 0 3 0 0 1 0 0 2

 root bitmap (16 bits)          0 0 0 1 0 1 0 1 0 1 0 0 1 0 0 1    0 = the value is 0
                                      │   │   │   │     │     │    1 = anything else, go right
 values that went right               1   2   1   3     1     2

 second bitmap (6 bits)               0   1   0   1     0     1    0 = the value is 1
                                          │       │           │    1 = go right again
 values that went right                   2       3           2

 third bitmap (3 bits)                    0       1           0    0 = the value is 2
                                                                   1 = the value is 3
```

Each value contributes one bit to a bitmap for every bit of its code, so the three bitmaps hold
exactly as many bits as the plain bitstream. The bits are only rearranged.

### Why split the bits into per-node bitmaps

- **A block decodes as a whole.** A reader rebuilds a block by merging two child sequences under
  the control of one bitmap. No value has to wait for the previous value's code to end.
- **Each bitmap can be compressed again.** A bitmap answers one yes/no question for many values,
  so it is often heavily skewed, and a skewed bitmap can cost far less than one bit per value.
  This is what the [bitmap markers](#bitmaps) are for.
- **One value can be read without its neighbours.** Read bit `p` of the root bitmap and count the
  `1` bits before it. That count is the position in the child. Repeat one level down.
- **Some questions need only a few bitmaps.** In the example, the root bitmap alone answers
  "which values are nonzero?". Subtrees that a query does not need can be skipped.

### Pow2-Bin, blocks and the two containers

A tree with one leaf per distinct value works for bytes. It does not work for 64-bit integers.
The integer codec therefore splits every value with a scheme called Pow2-Bin into a small
**symbol**, which says roughly how large the value is, and **extra bits**, which are the value's
remaining low bits. Only the symbols go through the tree. The extra bits are stored verbatim in a
separate buffer called `raw_bits`.

The values are cut into fixed-size **blocks**, and every block is encoded on its own with the
shared tree. A reader can then jump to any block through an offset table and decode only that
block, and positions and lengths inside a block fit in 16-bit fields.

The same tree and block layout are stored in two containers. The integer codec hands three
buffers (`block_headers`, `tree_payload` and `raw_bits`) and a few small fields to a host format
such as Vortex. The byte container compresses a byte string into one self-describing blob. Bytes
need no Pow2-Bin step, because every byte is its own symbol.

## Values to symbols

This step applies only to the integer codec. Pow2-Bin maps each `u64` to one of 150 symbols and,
for values of 32 and above, some extra bits that go to `raw_bits` verbatim:

- A value below 32 is its own symbol and has no extra bits.
- For a value `v` of 32 or more, let `k = floor(log2(v))`. The value keeps its top two bits in the
  symbol and stores the `k - 1` bits below them as extra bits. The symbol is
  `32 + 2 × (k - 5) + b`, where `b` is the bit below the leading one.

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

The values `100`, `200` and `1000`, used in
[Integer codec buffers with raw bits](#integer-codec-buffers-with-raw-bits), have the symbols 35,
37 and 41, whose bases are 96, 192 and 768.

When no symbol of a stream has extra bits, `raw_bits` is empty. The byte container never has raw
bits. See [Integer codec buffers](FORMAT.md#integer-codec-buffers) in the spec.

## Tree

Every block of a stream uses the same tree, so it is stored once. It tells the reader which
symbols exist and which path leads to each one. Without it, the bitmaps in a payload have no
meaning. The tree is written in pre-order, and each node starts with a one-byte opcode, so it
parses with one recursive rule and needs no length fields.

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

To read the bytes by hand, keep a cursor and apply one rule per opcode. `01` is an internal node:
parse its left child next, then its right child. `00` is a leaf: the next byte is its symbol.

The root takes the leaf at offset 1 as its left child, and whatever comes next, the internal node
at offset 3, as its right child. That node takes the leaf at offset 4 and the internal node at
offset 6, which takes the last two leaves. The cursor ends exactly at the end of the tree bytes.

When a node has exactly `2^d` symbols, all `d` levels below it, for `d` from 2 to 6, they can
share a flat subtree, which gives each value a fixed-width code and saves the reader one bitmap
per level.
Four equally frequent symbols form one flat subtree of depth 2 instead: the values
`0 1 2 3 3 2 1 0` give the tree `02 00 01 02 03`, an opcode `02` and then the symbols for codes
`00`, `01`, `10`, `11`.
The opcode is the depth, and the code of a symbol is its index in the list that follows.

A tree that is a single leaf describes a stream with one distinct symbol, and its blocks have
empty payloads. An empty stream uses the tree `00 00`.

See [Tree](FORMAT.md#tree) in the spec.

## Block payload

A block payload holds everything about one block's symbols except the tree. It is the tree's
bitmaps, plus `left_len` fields and flat codes, written in the same pre-order as the tree. The
payload stores no value counts. A reader derives them: the root holds as many values as the block,
the number of `1` bits in a node's bitmap is the size of its right child, and the number of `0`
bits is the size of its left child. A leaf writes nothing, because a value that has reached a leaf
is known.

The tree from [Tree](#tree) encodes `0 0 0 1 0 2 0 1 0 3 0 0 1 0 0 2` as one block of 8 bytes,
`00 a8 92 00 2a 00 02 00`:

| Bytes | Node | Meaning |
| --- | --- | --- |
| `00 a8 92` | root, 16 values | Raw bitmap. Values 3, 5, 7, 9, 12 and 15 are nonzero and go right: `0xa8` = bits 3, 5, 7 and `0x92` = bits 9, 12, 15 |
| — | left leaf `0` | Nothing. No `left_len`, because the left child is a leaf |
| `00 2a` | internal, 6 values `1 2 1 3 1 2` | Raw bitmap `0b101010`: the `2`s and the `3` go right |
| `00 02` | internal, 3 values `2 3 2` | Raw bitmap `0b010`: the `3` goes right |
| `00` | — | Padding to 8 bytes |

Each bitmap starts with a marker byte that says how it is stored. All three markers here are
`00`, which means raw. [Bitmaps](#bitmaps) covers the others.

### Decoding a block

A reader walks the tree in pre-order with one cursor into the payload. At each internal node it
knows `n`, the number of values the node holds, so it knows how many bytes a raw bitmap takes:
`ceil(n / 8)`.

```text
 offset  bytes   node                      n   bits, position 0 first   ones  zeros
 0       00      root: marker, Raw
 1..2    a8 92   root: bitmap              16  0001010101001001         6     10
 3       00      root.R: marker, Raw
 4       2a      root.R: bitmap            6   010101                   3     3
 5       00      root.R.R: marker, Raw
 6       02      root.R.R: bitmap          3   010                      1     2
 7       00      padding to 8 bytes
```

Coming back up, each internal node merges its children's outputs. It walks its bitmap in
position order and takes the next value from the left output for a `0` and from the right output
for a `1`. A leaf with `k` values is `k` copies of its symbol. The two lower nodes produce
`2 3 2` and then `1 2 1 3 1 2` this way, and the root finishes:

```text
 root       left   0 0 0 0 0 0 0 0 0 0
            right  1 2 1 3 1 2
            bits   0 0 0 1 0 1 0 1 0 1 0 0 1 0 0 1
            out    0 0 0 1 0 2 0 1 0 3 0 0 1 0 0 2
```

A reader that wants one value does not merge. It follows the value down with two counts taken
from each bitmap: `rank1(p)`, the number of ones before position `p`, and the total number of
ones. A `1` bit sends the value right with `p = rank1(p)` and `n = ones`. A `0` bit sends it left
with `p = p - rank1(p)` and `n = n - ones`. Position 9 of the block:

```text
 root      n = 16  p = 9   bit 1   rank1(9) = 3   ones = 6   -> right, p = 3, n = 6
 root.R    n = 6   p = 3   bit 1   rank1(3) = 1   ones = 3   -> right, p = 1, n = 3
 root.R.R  n = 3   p = 1   bit 1   rank1(1) = 0   ones = 1   -> right leaf: 3
```

The cursor above ends at offset 7, and one zero byte pads the block to 8. Every block's payload
is padded to a multiple of 4, so every block starts at a multiple of 4. Some bitmap encodings
hold `u16` and `u32` fields, and the writer pads inside a block so that a reader can load them
directly. A field that is aligned within its block is then also aligned within `tree_payload`.

### `left_len`

A reader that follows one value, or that needs only one branch for a predicate, often wants to
enter a right child without parsing the left one. The right child's payload comes after the whole
left subtree's payload, and the size of a bitmap depends on how it was encoded, so the reader
cannot compute where the left subtree ends. The format stores it: when the left child is not a
leaf, a `u16` named `left_len` follows the bitmap and gives the byte length of the left subtree's
payload. A leaf's payload is always empty, so a leaf needs no length.

With flat subtrees turned off, `0 1 2 3 0 1 2 3` builds the tree
`01 01 00 00 00 01 01 00 02 00 03`, whose root has two internal children. The payload is
`00 cc 02 00 00 0a 00 0a`: the root bitmap `00 cc`, then `left_len` = `02 00` (2 bytes), then
the left payload `00 0a` and the right payload `00 0a`. A reader that only wants the right
subtree skips 2 bytes.

```text
 offset  bytes   field
 0       00 cc   root bitmap, 8 values: 0b11001100, positions 2, 3, 6, 7 go right
 2       02 00   left_len = 2
 4       00 0a   left subtree, values 0 1 0 1: skipped
 6       00 0a   right subtree, values 2 3 2 3: bitmap 0b1010
```

To read the value at position 6:

```text
 root, offset 0    n = 8  p = 6  bit 1  rank1(6) = 2  ones = 4
                   left_len = 2, so the right subtree starts at 4 + 2 = 6
                   -> right, p = 2, n = 4
 node at offset 6  n = 4  p = 2  bit 0  rank1(2) = 1  ones = 2
                   -> left leaf: 2
```

To find every value equal to `3`, a reader knows from the tree that nothing under the left child
can match. It reads the root bitmap, skips `left_len` bytes, reads the right child's bitmap
`0b1010`, and puts those bits at the positions where the root bitmap has a `1`: positions 3 and 7
match, which is the bit mask `0x88`. The bytes at offsets 4 and 5 are never read.

`left_len` is written whenever the left child is not a leaf, even when the bitmap is constant.
With the same tree, a block of 1,024 values `2 3 2 3 ...` starts `02 00 00`: the root is all one,
and `left_len = 0` because the left child has no values and writes nothing.

### Flat subtree

A flat subtree of depth `d` writes one `d`-bit code per value and no bitmaps. The codes are
packed back to back, with the first value in the lowest bits of the first byte.

The tree `02 00 01 02 03` encodes `0 1 2 3 3 2 1 0` as the 2-bit codes
`00 01 10 11 11 10 01 00`, packed LSB-first into `e4 1b`, then padded: `e4 1b 00 00`.

To read `e4` by hand, write it as `0b11100100` and take two bits at a time from the right: `00`,
`01`, `10`, `11`. Each code is an index into the tree's symbol list `00 01 02 03`, which gives
`0 1 2 3`. `1b` is `0b00011011`, which gives `11`, `10`, `01`, `00`, the values `3 2 1 0`.

See [Block payload](FORMAT.md#block-payload) in the spec.

## Bitmaps

Every internal node that receives values writes one bitmap per block, and bitmaps are where most of
a payload's bytes go. A bitmap whose bits are evenly mixed needs one bit per value. A bitmap that
is almost all zeros or almost all ones can be much smaller. Each bitmap therefore starts with a
marker byte that names its encoding, and the reader learns from the marker how to read what
follows.

The markers are `00` raw, `01` all zero (every value goes left), `02` all one (every value goes
right), `03` sparse ones and `04` sparse zeros (a list of the positions of the rare bit), and
`80` to `ff` for rANS, an entropy coder for bitmaps that are skewed but too dense for a list.

In every case a reader can find the end of the bitmap without decoding it: the size follows from
`n`, or is zero, or follows from the count, or is the rANS length field.

### Marker bytes

A marker below `0x80` is a plain number from the table. A marker with bit 7 set is a rANS marker
whose other bits are fields: `flip` in bit 6, `variant` in bits 4 and 5, `table` in bits 0 to 3.

| Marker byte | Reads as |
| --- | --- |
| `0x86` | rANS, no flip, variant 0, table 6 (`p = 7/64`) |
| `0xc7` | rANS, flipped, variant 0, table 7 (`p = 8/64`) |
| `0x96` | Rejected: variant 1 is reserved |
| `0x05` | Rejected: reserved marker |

To read one by hand, write it in binary. `0x86` is `0b1000_0110`: bit 7 is set, bit 6 is clear,
the variant bits are `00`, and the low four bits are `0110`, table 6. `0xc7` is `0b1100_0111`,
with bit 6 set and table 7. `0x96` is `0b1001_0110`, whose variant bits are `01`.

The two rejected rows show the [extension rules](FORMAT.md#extension-rules) at work. A reader
fails on a value that the spec does not list instead of guessing, so a later version can give
`0x05` or variant 1 a meaning without an old reader misreading new data.

### Constant and sparse bitmaps

Blocks share one tree, so a block often lacks some of its symbols. A stream of `0`s, `1`s and
`2`s with the tree `01 00 00 01 00 01 00 02` (`0` → `0`, `1` → `10`, `2` → `11`) has five blocks
of up to 1,024 values. `block_headers` is `[0, 4, 16, 28, 40, 44]`. Blocks 1 to 3 are:

```text
 block 1, 1,024 values: 0 except 1 at 100 and 900, 2 at 200      offset 4
 03           root: sparse ones
 00           pad, so that the count is 2-byte aligned
 03 00        count = 3
 64 00 c8 00 84 03    positions 100, 200, 900 go right
 00 02        right child, 3 values 1 2 1: raw bitmap 0b010

 block 2, 1,024 values: 1 except 2 at 5, 300, 1000               offset 16
 02           root: all one. Every value goes right
 03           right child, 1,024 values: sparse ones
              no pad: the marker is at offset 1, so the count is already aligned
 03 00        count = 3
 05 00 2c 01 e8 03    positions 5, 300, 1000 go right, to the leaf 2
 00 00        padding

 block 3, 1,024 values: 1 except 0 at 9, 99, 999                 offset 28
 04           root: sparse zeros
 00           pad
 03 00        count = 3
 09 00 63 00 e7 03    positions 9, 99, 999 go left; the other 1,021 go right
 01           right child, 1,021 values: all zero. All are 1
 00           padding
```

A node that receives no values writes nothing, not even a marker. Positions in a sparse list count
within the node, and a child's positions count within the values that reached it. The pad after a
sparse marker exists so that the count and the positions are aligned `u16` values. It is one byte
when the marker is at an even offset of the block, as in blocks 1 and 3, and absent when the marker
is at an odd offset, as in block 2.

This stream was written with `PivcoOptions::pha()`. With `PivcoOptions::ph()` the encoder still
writes the constant markers, but the sparse blocks become raw.

### Sparse ones

A 2,048-value bitmap with ones at positions 17, 503, 1029 and 2001 is stored as sparse ones in
12 bytes instead of the 257 bytes of a raw bitmap with its marker. The bytes below come from
`PivcoOptions::pha()`:

```text
 03     00     04 00    11 00   f7 01   05 04   d1 07
 marker pad    count=4  17      503     1029    2001
```

The marker sits at offset 0, so one pad byte puts `count` at offset 2.

To read it by hand, skip the pad, read `04 00` as the count 4, and then read 4 positions the same
way, starting with `11 00` = 17 and `f7 01` = 503. Every other bit is `0`.

### rANS

For a bitmap that is skewed but too dense for a position list, the encoder can use rANS, an
entropy coder. How rANS decodes is outside this document. The framing is the marker, 0 to 3 pad
bytes, `coded_len: u16`, 32 `u32` lane states and then the `u16` renorm words, as drawn in
[Bitmaps](FORMAT.md#bitmaps) in the spec.

The bitmap is coded as 32 interleaved streams, called lanes. The lane states and the renorm words
together carry the coded data; a short bitmap can fit entirely in the states and have no words.
`coded_len` exists because the size of the coded data does not follow from `n`. The pad puts the
`u32` states on a 4-byte boundary and `coded_len` on a 2-byte boundary just before them.

2,048 values, with a `1` wherever `i % 20 == 7` and `0` elsewhere, have 103 ones: too many for
this encoder's sparse list (more than 1 in 64) and skewed enough for rANS. With
`PivcoOptions::pha()` and `block_shift = 11`, the encoder writes the root bitmap in 184 bytes
instead of 257:

```text
 offset  bytes          field
 0       83             marker = 0b1000_0011: bit 7 set = rANS, flip = 0, variant = 0,
                        table = 3, so the coded bits are ones with p = 4/64
 1       00             pad, 1 byte, so that the states start at a multiple of 4
 2..3    b4 00          coded_len = 180 = 128 + 2 x 26
 4..131  3c 37 02 00    lane states, 32 x u32, lane 0 first:
         ae 4c 26 00      lane 0 = 0x0002373c, lane 1 = 0x00264cae,
         ...              ... lane 31 = 0x00264cae at offset 128
 132..183               renorm words, 26 x u16: 85 54 85 54 ... 78 17 5a 5a
```

The offsets follow from the marker offset `m = 0`: the states start at `s`, the first multiple of 4
that is at least `m + 3`, so `s = 4`. `coded_len` sits at `s - 2 = 2`, which leaves `s - 3 - m = 1`
pad byte. Lane `k` is at `s + 4k`. The words start at `s + 128 = 132`, and there are `(coded_len -
128) / 2 = 26` of them, so the bitmap ends at `s + coded_len = 184`. That is a multiple of 4, so
this block has no padding.

Inverting the input, so that the zeros are the rare bits, changes only the marker, which becomes
`c3` = `0b1100_0011` with flip = 1. The coder always codes the bitmap whose ones are rare, and
flip tells the reader to invert the result.

The pad depends only on `m % 4`. In other real streams, a marker at `m = 513` has no pad, a
marker at `m = 10` has 3 pad bytes and a marker at `m = 515` has 2.

See [Bitmaps](FORMAT.md#bitmaps) in the spec.

## Integer codec buffers with raw bits

A real integer stream has many blocks, plus the extra bits from
[Values to symbols](#values-to-symbols). The integer codec arranges them in three buffers:

- `tree_payload` holds every block's payload, back to back.
- `block_headers` is the index. In the examples below it has one entry per block and then a
  sentinel entry. An entry says where a block starts, and the next entry says where it ends, so
  the sentinel gives the last block an end and no lengths are stored.
- `raw_bits` holds the extra bits as `u64` words.

An entry is one `u32`, the byte offset into `tree_payload`, when no symbol of the tree has extra
bits. Otherwise it has a second `u32`, the word offset into `raw_bits`. That offset counts words
because each block's raw bits start on a new word.

The host stores the tree, the feature bits, `block_shift` and `last_block_len`. Every block but
the last holds `2^block_shift` values, and the last holds `last_block_len`.

### One block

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

To read this by hand, take the buffers in the order a decoder does:

1. **Tree.** The root's left child is the leaf `03`. Its right child is an internal node with the
   leaf `29` (41) on the left and an internal node with the leaves `23` (35) and `25` (37).
2. **Headers.** Block 0 is entry `(0, 0)` and the sentinel is `(8, 1)`, so the block owns bytes 0
   to 8 of `tree_payload` and word 0 of `raw_bits`. `last_block_len` is 12.
3. **Payload.** The root has 12 values, so its raw bitmap is the 2 bytes `a4 00`: positions 2, 5
   and 7 go right. The left child is a leaf, so no `left_len` follows. The next node has 3 values
   and the bitmap `03`: positions 0 and 1 go right, and the third value goes left to the leaf 41.
   The last node has 2 values and the bitmap `02`: the first is 35 and the second is 37. Merging
   gives the symbols `3 3 35 3 3 37 3 41 3 3 3 3`.
4. **Raw bits.** In value order, take each symbol's extra bits from the low end of the block's
   first word: 5 bits for symbol 35, which hold 4, then 6 bits for symbol 37, which hold 8, then
   8 bits for symbol 41, which hold 232. Adding the bases 96, 192 and 768 gives 100, 200 and
   1000. The symbol `3` takes no bits.

### Several blocks

2,500 values with `block_shift = 10` make three blocks of 1,024, 1,024 and 452 values. Value `i`
is `1000 + i` when `i % 100 == 99` and `7` otherwise, so 25 values have extra bits. The host
stores `block_shift` = 10, `last_block_len` = 452 and the tree `01 00 07 02 2a 2b 2c 2d`: the leaf
7, then a flat subtree of depth 2 with the symbols 42 and 43 (9 extra bits each) and 44 and 45
(10 extra bits each).

`block_headers` has four 8-byte entries, one for each block and a sentinel:

```text
 offset  bytes                      tree_payload offset   raw_bits word offset
 0       00 00 00 00  00 00 00 00   0                     0      block 0
 8       1c 00 00 00  02 00 00 00   28                    2      block 1
 16      38 00 00 00  04 00 00 00   56                    4      block 2
 24      48 00 00 00  05 00 00 00   72                    5      sentinel: the buffer lengths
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
4. Decodes the symbol at `p` as in [Decoding a block](#decoding-a-block). The root's sparse list
   holds 251 as its third entry, so the value goes right and is at position 2 of the 5 values
   there. Its flat code is bits 4 and 5 of `ff 03`, which is 3, the symbol 45.
5. Adds the raw bits. Symbol 45 covers `3072..=4095` and has 10 extra bits. The two values before
   it in the block, at positions 51 and 151, also have 10 each, so its field starts at bit 20 of
   word 4: `(0x0001ab51ce31fc1b >> 20) & 0x3ff = 227`, and `3072 | 227 = 3299`.

The number of blocks is the number of entries minus one, and the stream holds
`2 × 1,024 + 452 = 2,500` values. No other block is touched.

See [Integer codec buffers](FORMAT.md#integer-codec-buffers) in the spec.

## Byte container

The integer codec relies on a host to store its buffers and metadata. The byte container is for
the case with no host. It carries everything a reader needs in one blob: a header, the tree, the
block offsets and the payloads. The tree and the payloads use the layouts described above.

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

To read the container by hand:

1. **Header.** Check the magic, the version and the feature byte. Then read the block size at
   offset 6, the total length at offset 8 and the tree length at offset 16. The block size and the
   total length count uncompressed bytes. 32,768 is the default block size on the platform that
   produced these bytes. Some platforms default to 16,384 and would write `00 40`.
2. **Tree.** The 8 bytes from offset 18: `01` is the root, `00 61` is a leaf for the letter `a`,
   and `02` is a flat subtree of depth 2 with the symbols `62 63 64 72`, the letters `b`, `c`, `d`
   and `r`.
3. **Block offsets.** The input is 11 bytes and a block holds 32,768, so there is one block and the
   table has two `u32` entries: `0` for block 0 and the sentinel `8`. The offsets count from the
   start of the payload area, which is at file offset 34.
4. **Payload.** The root has 11 values, so its raw bitmap is 2 bytes: `56 03` holds positions 1, 2,
   4, 6, 8 and 9. The left child is a leaf, so no `left_len` follows. The flat subtree has 6 values
   of 2 bits each, which is 2 bytes. `9c` is `0b10011100`: two bits at a time from the right, it
   gives `00`, `11`, `01`, `10`, the letters `b`, `r`, `c`, `d`. `0c` gives `b`, `r`. Three zero
   bytes pad the block to 8.
5. **Merge.** Put `b r c d b r` at positions 1, 2, 4, 6, 8 and 9 and `a` everywhere else.

See [Byte container](FORMAT.md#byte-container) in the spec.

## Feature bits

Markers and opcodes cover changes that a reader meets while parsing. Some changes would make a
reader misread the data before it reached any marker, for example a header entry of a different
size. Feature bits cover those. They are flags stored outside the payload and checked once,
before any buffer is read. A stream sets a bit only when it depends on that feature.

No feature is defined yet, so every stream written today has the value `0`. In the byte container
the bits are header byte 5, the `00` after the version in the example above. In the integer codec
they are a `u64` that the host stores next to the tree.

A reader of this version accepts `FormatFeatures::from_bits(0)` and rejects `from_bits(0x1)` with
"Unsupported PIVCO format features 0x1; a newer pivco version wrote this data", because bit 0 is
not defined yet.

See [Feature bits](FORMAT.md#feature-bits) in the spec.
