<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
-->

# PIVCO wire format examples

This document walks through the bytes that `pivco` writes: the tree, the block payload, the bitmaps
and the byte container. Every byte shown is real encoder output.

[`FORMAT.md`](FORMAT.md) is the specification. This document illustrates it; where the two
disagree, `FORMAT.md` governs.

Conventions:

- Bytes are in hexadecimal, in wire order. Multi-byte integers are little-endian, so the `u16`
  value 503 (`0x01f7`) appears as `f7 01`.
- Bit-packed streams are **LSB-first**. Bit `i` of a bitmap is bit `i % 8` of byte `i / 8`, where
  bit `0` is the least significant bit: the byte `0a` (`0b0000_1010`) has bits `1` and `3` set, so
  its first four positions are `0, 1, 0, 1`. Multi-bit fields (flat-subtree codes) likewise place
  item `0` in the lowest bits and pack later items immediately above it.

## Byte encoding

The running example is `abac` (`61 62 61 63`). The encoder counts the symbols and builds a
[tree](#tree). For each [block](#block-payload) it writes markers and counts to one
buffer and [bitmaps](#bitmaps) and packed codes to another. The [container](#byte-container)
stores the tree, an offset directory, all padded bodies and then all node headers.

For `abac`, `ByteEncoder::encode_block` appends four header bytes and four body bytes.
The container writer compares those eight bytes with four uncompressed bytes and chooses
raw storage. Repeating `abac` eight times gives the same tree and a compressed block
that fits in 12 bytes. The complete version 1 containers occupy 52 and 60 bytes respectively.

### The idea

A Huffman code gives frequent symbols short codes. For `abac`, `'a'` occurs twice and `'b'` and `'c'`
occur once each, giving the codes `'a'` → `0`, `'b'` → `10` and `'c'` → `11`. A classic bitstream
concatenates the codes value by value — `0 10 0 11` — forcing a decoder to go one symbol at a time,
because it cannot find where the second code starts until it has decoded the first.

A Huffman code is also a binary tree in which `0` goes left and `1` goes right. A wavelet tree
stores the exact same 6 code bits, grouped by **tree node** instead of by value. The root bitmap
holds the first decision bit of every value; values whose bit is `1` pass to the right child in
their original order, and that child's bitmap holds their second decision bit:

```text
       (root)              pos:  0 1 2 3
       0/  \1            input:  a b a c
      'a'  (·)       root bits:  0 1 0 1   0 = leaf 'a' (pos 0, 2); 1 = go right (pos 1, 3)
          0/ \1                    │   │
         'b' 'c'    went right:    b   c   (pos 0, 1 in right child)
                    right bits:    0   1   0 = leaf 'b'; 1 = leaf 'c'
```

Grouping bits by tree node has four payoffs:

- **Whole blocks decode in parallel.** Each internal node reconstructs its output by merging its
  left and right children under the control of one bitmap, with SIMD shuffles and no serial code
  boundary dependencies.
- **A point lookup follows one path.** Read bit `p` at the root, count the `1`s before `p`
  to find the value's index in the child, and step down one path.
- **Predicates run without decoding.** Equality walks one root-to-leaf path, and range predicates on
  an order-preserving tree combine bitmaps along a single root-to-leaf spine.
- **Skewed bitmaps compress below 1 bit/symbol.** A node whose traffic goes almost entirely one way
  produces a bitmap that is nearly all `0`s or all `1`s, which [bitmap markers](#bitmaps) can shrink
  far below raw bits.

### Tree

These examples share one tree across all blocks. It serializes in pre-order, with a one-byte
opcode starting each node: `01` for an internal node (followed by its left subtree, then its right
subtree) and `00` for a leaf (followed by its symbol byte).

For `abac` (`'a' = 0x61`, `'b' = 0x62`, `'c' = 0x63`), the tree is 8 bytes:

```text
 01 00 61 01 00 62 00 63

 01              root: internal node
    00 61          left: leaf 'a' (0x61)
    01             right: internal node
       00 62         left: leaf 'b' (0x62)
       00 63         right: leaf 'c' (0x63)
```

When all `2^d` leaves under a node sit at equal depth `d` (`2..=8`), the tree can collapse them into
one **flat subtree**: opcode `d`, followed by the `2^d` symbols in code order (`0..2^d`). Four
equally frequent bytes `abcd` produce the 5-byte tree `02 61 62 63 64` — depth `2`, mapping `00` →
`'a'`, `01` → `'b'`, `10` → `'c'` and `11` → `'d'` — replacing two levels of bitmaps with one 2-bit
lookup.

A single-leaf tree (`00 <sym>`) represents a stream with at most one distinct symbol, and its blocks
have empty payloads. An empty stream uses the tree `00 00`.

See [Tree](FORMAT.md#tree) in the spec.

### Block payload

A leaf root writes nothing. A flat root writes packed codes to the body only. With an
internal root, the encoder walks the tree in pre-order and writes to two buffers.

- `headers` contains a marker for each active internal node, plus any counts and lengths.
  The marker `00` denotes a raw bitmap. A nonconstant bitmap needs a `u16` right-child
  count (`n_right`) if either child is an internal node or a flat subtree.
- `body` contains the bitmap bytes and any packed codes in the same order. Zero bytes pad
  the end of the body to a multiple of four.

Leaves and nodes receiving no values contribute nothing. For `abac`, the headers are
`00 02 00 00` and the body is `0a 02 00 00`. Each offset below starts at zero in its own span.

```text
 span     offset   bytes    meaning
 headers  0        00       root raw bitmap
          1..3     02 00    n_right = 2
          3        00       right raw bitmap (both children are leaves, so no count)
 body     0        0a       root bits 0, 1, 0, 1
          1        02       right bits 0, 1
          2..4     00 00    body padding
```

To encode a block directly, pass both output buffers to `encode_block`. The encoder appends
to them, so record both starting lengths if the buffers already contain earlier blocks.

```rust
use pivco::{ByteBlock, ByteEncoder, ByteOptions, decode_symbol_at};

fn main() -> pivco::Result<()> {
    let tree = ByteEncoder::fit_tree(b"abac", ByteOptions::ph(), false)?;
    let (mut headers, mut body) = (Vec::new(), Vec::new());
    ByteEncoder::new().encode_block(&tree, b"abac", false, &mut headers, &mut body)?;
    let block = ByteBlock { headers: &headers, body: &body };
    assert_eq!(block.headers, &[0, 2, 0, 0]);
    assert_eq!(block.body, &[0x0a, 2, 0, 0]);
    assert_eq!(decode_symbol_at(&tree, block, 4, 3)?, b'c');
    Ok(())
}
```

**Decoding the whole block (bottom-up).** Each leaf of `k` values yields `k` copies of its symbol,
and each internal node walks its bitmap, taking the next left value on `0` and the next right value
on `1`:

```text
 right node   merge left [b]   and right [c]     with bits 0 1     ->  [b, c]
 root         merge left [a,a] and right [b,c]   with bits 0 1 0 1 ->  [a, b, a, c]
```

**Reading one position (top-down).** Let `rank1(p)` be the number of `1` bits strictly before bit
`p`. If bit `p` is `1`, the value went right to index `rank1(p)`; if bit `p` is `0`, it went left
to index `p - rank1(p)`. Reading position `3` of `abac`:

```text
 root    p = 3   bit = 1   rank1(3) = 1   -> right child, p = 1
 right   p = 1   bit = 1                  -> right leaf: 'c'
```

#### Skipping a left subtree

In `abac`, the root's left child is leaf `'a'`, which writes `0` bytes, so the right child's bitmap
starts immediately after the root bitmap in `body`. When an internal node's left child is **not** a
leaf (i.e. it is another internal node or a flat subtree), a reader visiting only the right child
still needs to find where the right child's `node_headers` and `body` start. Because `node_headers`
records or implies each child count and every marker's `body` byte size is determined
by `(n, marker)` and its header fields alone, the reader walks the left subtree's compact
`node_headers` entries and advances its `body` cursor arithmetically — without reading the skipped
bitmaps.

With flat subtrees disabled (`ByteOptions::ph().with_allow_flat(false)`), `abcd` builds
the balanced tree `01 01 00 61 00 62 01 00 63 00 64`. The root has two internal children.

```text
 span     offset   bytes      meaning
 headers  0..3     00 02 00   root raw bitmap, n_right = 2
          3        00         left raw bitmap (a, b)
          4        00         right raw bitmap (c, d)
 body     0        0c         root bits 0, 0, 1, 1
          1        02         left bits 0, 1
          2        02         right bits 0, 1
          3        00         body padding
```

At position `3`, the root bit is `1` and `rank1(3) = 1`. The reader needs position `1` in the
right child. Header byte `3` says the left child has a raw bitmap. It receives two values, so
the reader skips `ceil(2 / 8) = 1` body byte. Bit `1` of body byte `2` is `1`, yielding `'d'`.

#### Flat subtree

A horizontal flat subtree of depth `d` writes no marker and no bitmaps — only `n` consecutive `d`-bit codes,
packed LSB-first into `ceil(n * d / 8)` bytes. When the flat subtree is the **root** of the tree,
the block carries `0` header bytes and consists solely of those packed code bytes padded to `4`
bytes; when it is a **child** inside an internal-root tree, it writes nothing to `node_headers` and
appends its `ceil(n * d / 8)` code bytes to `body`.

With the flat tree `02 61 62 63 64`, `abcd` writes the 4-byte payload `e4 00 00 00`:

```text
 byte 0 = 0xe4 = 0b11_10_01_00
                   ││ ││ ││ └┴─ bits 0..1 = 00 -> 'a' (pos 0)
                   ││ ││ └┴──── bits 2..3 = 01 -> 'b' (pos 1)
                   ││ └┴─────── bits 4..5 = 10 -> 'c' (pos 2)
                   └┴────────── bits 6..7 = 11 -> 'd' (pos 3)
 bytes 1..3 = 00 00 00  (3 zero pad bytes to 4-byte block alignment)
```

See [Block payload](FORMAT.md#block-payload) in the spec.

#### Vertical flat subtree

Vertical packing lets a SIMD decoder extract a row of consecutive codes using the same
shift and mask in every lane. With horizontal three-bit packing, the first eight codes
begin at bit offsets `0, 3, 6, 1, 4, 7, 2, 5` within their starting bytes. A vector decoder
has to account for those different shifts and for the two codes that cross a byte boundary.

In a vertical tile, call the first 64 bytes `A`, the next 64 `B` and the last 64 `C`.
Each column below is one lane. Every row produces 64 consecutive codes in output order.

```text
                    lane 0   lane 1   ...   lane 63
A bits 0..2         code 0   code 1          code 63
A bits 3..5         code 64  code 65         code 127
A bits 6..7
  plus B bit 0      code 128 code 129        code 191
```

For example, code `64 + i` is `(A[i] >> 3) & 7`. Code `128 + i` is
`(A[i] >> 6) | ((B[i] & 1) << 2)`. Even the crossing row combines bytes from
the same lane, so it needs no cross-lane shuffle. Narrower vectors can process a row
in pieces. The symbol lookup is the same for either layout.

Both layouts use 192 bytes for 512 three-bit codes. Vertical packing can help when
rearranging packed bytes dominates decode time. A CPU with fast variable shifts and
byte permutations can already unpack horizontal codes efficiently. Short tails use
horizontal packing in either case. The writer keeps flat roots horizontal and
[chooses the layout of each flat child](FORMAT.md#flat-code-layouts) by its expected tile count.

Take the tree `13 00 01 02 03 04 05 06 07`. Its root stores three-bit codes with a
[vertical layout](FORMAT.md#flat-code-layouts). For 515 values there is one tile of 512
values followed by three horizontal codes. Set all codes to zero except for the following.

| Positions | Codes | Byte offsets in the block | Hex bytes |
| --- | --- | --- | --- |
| 0, 64, 128, 192, 256, 320, 384, 448 | 1, 2, 3, 4, 5, 6, 7, 0 | 0, 64, 128 | `d1 58 1f` |
| 63 | 7 | 63 | `07` |
| 512, 513, 514 | 1, 2, 7 | 192, 193 | `d1 01` |

The last two bytes at offsets 194 and 195 are zero alignment padding. The block occupies
196 bytes, exactly the same length as with horizontal opcode `03`.

### Bitmaps

Each active internal node writes a marker to `node_headers`. Let `both_leaves` mean both
children are leaves. A nonconstant marker is followed by `n_right: u16` when `!both_leaves`.
All bitmap alignment is relative to the start of that block’s body.

| Marker | Encoding | In `node_headers` (after `marker` and optional `n_right`) | In `body` (at offset `b`) |
| --- | --- | --- | --- |
| `00` | Raw | Nothing | `ceil(n / 8)` bytes |
| `01` | All zero (`n_right = 0`) | Nothing (`n_right` omitted) | Nothing |
| `02` | All one (`n_right = n`) | Nothing (`n_right` omitted) | Nothing |
| `03` | Sparse ones | `count: u16` if `both_leaves` (else `count = n_right`) | `b & 1` zero pad byte, `count` ascending `u16` positions |
| `04` | Sparse zeros | `count: u16` if `both_leaves` (else `count = n - n_right`) | As `03`, listing the `0` positions |
| `05`, `06`, `07` | Masked zeros, ones, repeat | `count: u16` | `ceil(B / 8)` mask bytes for the `B = ceil(n / 8)` bitmap bytes, then the `count` stored bytes |
| `80`–`ff` | rANS | `coded_len: u16` | `(4 - (b & 3)) & 3` zero pad bytes, 32 `u32` lane states, `u16` renorm words |

In every representation, `node_headers` alone determines how many bytes the bitmap occupies in
`body`.

#### All zero and all one

Three calls to `ByteEncoder::encode_block` under the shared `abac` tree produce these spans.

```text
 block   input   headers       body           meaning
 0       abac    00 02 00 00   0a 02 00 00    root and right bitmaps
 1       bcbc    02 00         0a 00 00 00    all go right, right bitmap only
 2       aaaa    01            (empty)        all go left to leaf 'a'
```

The [mixed container](#several-blocks) shows how raw bypass changes these spans.

#### Sparse ones

Sparse bitmaps (`03` and `04`) list minority positions as strictly increasing `u16` indices.
Take 128 bytes containing `'a'` everywhere except for a single `'b'` at index `64`.
`ByteOptions::pha()` builds the tree `01 00 61 00 62` and writes seven bytes across the two
spans. A raw bitmap would use one marker and 16 body bytes.

```text
 span     offset   bytes    meaning
 headers  0        03       sparse ones
          1..3     01 00    count = 1 (both children are leaves, 1 * 64 <= 128)
 body     0..2     40 00    position 64
          2..4     00 00    body padding
```

When `!both_leaves` is true, `n_right: u16` is already written after the marker,
so `count` is not repeated (`count = n_right` for `03`,
`count = n - n_right` for `04`). If an earlier node left `body` at an odd offset `b`, `1` zero pad
byte (`b & 1`) precedes the `u16` position list so every `u16` is 2-byte aligned. Marker `04` uses
the identical layout for rare `0` bits.

#### Masked

A masked bitmap stores the bitmap bytes that a second bitmap, the mask, selects. Encoding 2,048
bytes where index `i` is `'b'` when `i % 20 == 7` and `'a'` otherwise builds the tree
`01 00 61 00 62`. The 2,048-bit bitmap has 256 bytes, and 103 of them hold a one. Marker `05` says
that the others are `00`, so `pha()` writes three header bytes and 136 body bytes, compared with
one marker and 256 body bytes for a raw bitmap.

```text
 span     offset     bytes          meaning
 headers  0          05             masked zeros
          1..3       67 00          count = 103
 body     0..32      29 a5 94 52    mask: bitmap bytes 0, 3, 5, 8, 10, ... are stored
          32..135    80 08 80 08    the stored bytes: byte 0 = 80, byte 3 = 08, ...
          135..136   00             body padding
```

Marker `06` suits a mostly-one bitmap: its other bytes are `ff`. With marker `07` each other byte
repeats the one before it, which suits rows that come in runs or in a short pattern. `n_right`
would again appear between the marker and `count` had `!both_leaves` been true.

#### rANS

When a bitmap is skewed (`<= 34%` minority bits) yet too dense for a sparse position list, `pha()`
can entropy-code its bytes with 32-lane static Bernoulli byte-rANS. The encoder does so when that is
smaller than masking. Encoding 8,192 bytes of the pattern above (`410` ones out of `8,192` bits)
builds the same tree and uses three header bytes and 396 body bytes, compared with one marker
and 1,024 body bytes for a raw bitmap. The table shows the
first few bytes of each body field.

```text
 span     offset     bytes          meaning
 headers  0          83             rANS, flip = 0, variant = 0, table = 3
          1..3       8c 01          coded_len = 396 = 128 + 2 * 134
 body     0..128     6e 8f 29 0d    32 initial u32 states, lane 0 = 0x0d298f6e
                     fe 01 51 0d    lane 1 = 0x0d5101fe
          128..396   75 e7 75 e7    134 u16 renormalization words, ending in 5a 5a 78 17
```

Had `!both_leaves` been true, `n_right: u16` (`9a 01`) would appear between `83` and `8c 01` in
`node_headers`; had an earlier node left `body` at a non-multiple-of-`4` offset `b`,
`(4 - (b & 3)) & 3` zero pad bytes would align `lane states` to `s = (b + 3) & !3`.

The 8,192-bit bitmap is 1,024 bytes, or `32` stripes of `32` bytes. Each of the 32 lanes decodes one
bitmap byte (8 bits) per stripe using static Bernoulli table `3` (`p = 4/64`), pulling the next
`u16` from `renorm words` whenever a lane's state drops below `0x8000`. After all 32 stripes, all 134
words have been consumed and all 32 lanes sit at the terminal state `0x8000`. If `'b'` were the
majority symbol instead, the encoder would invert every byte and set `flip = 1` (marker `c3`).

Reading marker bytes by hand (`0x80 | flip << 6 | variant << 4 | table`):

| Marker byte | Reads as |
| --- | --- |
| `0x86` | rANS, `flip = 0`, `variant = 0`, `table = 6` (`p = 7/64`) |
| `0xc7` | rANS, `flip = 1`, `variant = 0`, `table = 7` (`p = 8/64`) |
| `0x96` | Rejected: `variant = 1` is reserved |
| `0x08` | Rejected: unlisted bitmap marker (`0x08..=0x7f` are reserved) |

The rejected rows illustrate the [extension rules](FORMAT.md#extension-rules): unlisted values fail
immediately so future versions can assign them meanings without silent misreads.

See [Bitmaps](FORMAT.md#bitmaps) in the spec.

### Byte container

A nonempty version 1 container places `B + 1` offset pairs after the trees and alignment
padding. Each little-endian `u32` counts from its own buffer origin. The first points
into the node headers and the second into the aligned bodies. Bit 31 of the second word
flags the **preceding** block as raw. The final pair ends both spans of the last block.

#### One raw block

Set `opts = ByteOptions::ph().with_block_size(32768)` explicitly to get identical bytes on
all platforms. For `compress_bytes(b"abac", opts)` the four padded raw bytes beat four
header bytes plus four body bytes. The **52-byte** container has an empty header span.

```text
 offset  bytes                     meaning
  0      50 56 43 4f 01 00 00 80   PVCO, version 1, reserved, block_size = 32768
  8      04 00 00 00 00 00 00 00   len = 4
 16      00 00 00 00 08 00 00 00   features = 0, tree_len = 8, reserved
 24      01 00 61 01 00 62 00 63   tree
 32      00 00 00 00 00 00 00 00   (0, 0)
 40      00 00 00 00 04 00 00 80   (0, 4 | RAW)
 48      61 62 61 63               raw body
```

#### One compressed block

`compress_bytes(&b"abac".repeat(8), opts)` writes **60 bytes**. The four header bytes
and eight padded body bytes beat the 32 raw bytes.

```text
 offset  bytes                     meaning
  0      50 56 43 4f 01 00 00 80   PVCO, version 1, reserved, block_size = 32768
  8      20 00 00 00 00 00 00 00   len = 32
 16      00 00 00 00 08 00 00 00   features = 0, tree_len = 8, reserved
 24      01 00 61 01 00 62 00 63   tree
 32      00 00 00 00 00 00 00 00   (0, 0)
 40      04 00 00 00 08 00 00 00   (4, 8)
 48      aa aa aa aa aa aa 00 00   root bitmap, right bitmap, two pad bytes
 56      00 10 00 00               raw root marker, n_right = 16, raw right marker
```

`EncodedBytes::block_offsets()` iterates the pairs, keeping the raw flag in the body word.
`BytesView::block(0)` gives a `ByteBlock` borrowing bytes `56..60` for its headers and
`48..56` for its body.
Check `block_is_raw(0)` before interpreting a block’s body as compressed data.

#### Several blocks

Encode `abacbcbcaaaa` with `ByteOptions::ph().with_block_size(4)`. The first two blocks
would take eight and six bytes. Both go raw. The last takes just one marker and an empty
body. The 24-byte header and eight-byte tree precede this directory and payload.

```text
 offset  bytes                     meaning
 32      00 00 00 00 00 00 00 00   (0, 0)
 40      00 00 00 00 04 00 00 80   (0, 4 | RAW)
 48      00 00 00 00 08 00 00 80   (0, 8 | RAW)
 56      01 00 00 00 08 00 00 00   (1, 8)
 64      61 62 61 63               block 0 raw body
 68      62 63 62 63               block 1 raw body
 72      01                        block 2 all-zero marker
```

The complete container is 73 bytes. The repeated body offset `8` gives block 2 an empty
body. The two raw blocks have empty header spans at header offset `0`.

For two nonempty header spans, encode `ab` repeated 32 times in two 32-byte blocks.
The 24-byte header, five-byte tree `01 00 61 00 62` and three zero pad bytes put the
directory at byte 32. Its pairs are `(0, 0)`, `(1, 4)` and `(2, 8)`. The payload starts at
byte 56 and ends at byte 66.

```text
aa aa aa aa | aa aa aa aa | 00 00
block 0       block 1       headers
```

Block 1 reads `bodies[4..8]` and `headers[1..2]`. These are file bytes `60..64` and `65..66`.
The file ends immediately after that marker.

#### Empty input

An empty slice produces a 26-byte container. The 24-byte header has `len = 0` and
`tree_len = 2`. The dummy tree `00 00` ends the file.

See [Byte container](FORMAT.md#byte-container) in the spec.

## Feature bits

The single-tree examples write `00 00 00 00` at bytes `16..20`. A container using
[segment trees](FORMAT.md#segment-trees) writes `01 00 00 00` for bit `0`
(`SEGMENT_TREES`). Readers reject all other bits.
