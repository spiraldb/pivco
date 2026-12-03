<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
-->

# PIVCO wire format examples

This document walks through the bytes that `pivco` writes. [Part 1](#part-1-byte-encoding) covers
byte encoding: the tree, the block payload, the bitmaps and the byte container. [Part
2](#part-2-integer-encoding) adds what integers need on top of that: Pow2-Bin symbols, raw bits and
the integer codec buffers. Every byte shown is real encoder output.

[`FORMAT.md`](FORMAT.md) is the specification. This document illustrates it; where the two
disagree, `FORMAT.md` governs.

Conventions:

- Bytes are in hexadecimal, in wire order. Multi-byte integers are little-endian, so the `u16`
  value 503 (`0x01f7`) appears as `f7 01`.
- Bit-packed streams are **LSB-first**. Bit `i` of a bitmap is bit `i % 8` of byte `i / 8`, where
  bit `0` is the least significant bit: the byte `0a` (`0b0000_1010`) has bits `1` and `3` set, so
  its first four positions are `0, 1, 0, 1`. Multi-bit fields (flat-subtree codes and `raw_bits`)
  likewise place item `0` in the lowest bits and pack later items immediately above it.

## Part 1: Byte encoding

Byte encoding compresses a byte slice into one self-contained blob. Every byte value (`0..=255`) is
already a symbol, so the input goes straight into the tree without pre-mapping. The encoder:

1. counts how often each byte occurs and builds a tree over the bytes that appear
   ([Tree](#tree));
2. cuts the input into blocks and writes each block as one bitmap per internal tree node
   ([Block payload](#block-payload));
3. stores each bitmap in whichever form suits it: raw, constant, a sparse position list or rANS
   ([Bitmaps](#bitmaps));
4. packs a fixed header, the tree, a block offset table and the block payloads into one blob
   ([Byte container](#byte-container)).

The running example is the four-byte slice `abac` (`61 62 61 63`).
`compress_bytes(b"abac", ByteOptions::ph())` writes 38 bytes, and each section explains one piece
of them.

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
- **Any single position reads in `O(depth)`.** Read bit `p` at the root, count the `1`s before `p`
  to find the value's index in the child, and step down one path.
- **Predicates run without decoding.** Equality walks one root-to-leaf path, and range predicates on
  an order-preserving tree combine bitmaps along a single root-to-leaf spine.
- **Skewed bitmaps compress below 1 bit/symbol.** A node whose traffic goes almost entirely one way
  produces a bitmap that is nearly all `0`s or all `1`s, which [bitmap markers](#bitmaps) can shrink
  far below raw bits.

### Tree

The tree is stored once and shared across every block. It serializes in pre-order, with a one-byte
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

A block payload visits the tree in the same pre-order. Each internal node that receives `n > 0`
values writes an `n`-bit bitmap starting with a marker byte (`00` = raw). No element counts are
stored on the wire: the root's `n` is the block length, its right child receives `n_right =
popcount(bitmap)` values, and its left child receives `n_left = n - n_right`. Leaves and nodes with
`0` values write nothing. Finally, `0`–`3` zero bytes pad the block payload to a 4-byte multiple.

For `abac` (`n = 4`), the block payload is the 4 bytes `00 0a 00 02`:

```text
 offset  bytes  node              n   meaning
 0       00     root: marker      4   raw bitmap (ceil(4 / 8) = 1 byte follows)
 1       0a     root: bitmap          0b0000_1010 -> bits 0..3 are 0, 1, 0, 1 (upper 4 bits 0)
 -              left leaf 'a'     2   leaf writes nothing
 2       00     right: marker     2   raw bitmap (ceil(2 / 8) = 1 byte follows)
 3       02     right: bitmap         0b0000_0010 -> bits 0..1 are 0, 1 (upper 6 bits 0)
 -              leaves 'b', 'c'   1   leaves write nothing
```

The payload is already 4 bytes, so 0 pad bytes follow.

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

#### `left_len`

In `abac`, the root's left child is leaf `'a'`, which writes 0 bytes, so the right child starts
immediately after the root bitmap. When an internal node's left child is **not** a leaf (i.e. it is
another internal node or a flat subtree), its encoded byte length depends on how its bitmaps were
compressed. In that case a `u16` field `left_len` immediately follows the node's bitmap (even if
`n_left == 0`, in which case `left_len = 0`), allowing a reader that only needs the right child to
jump straight over the left subtree.

With flat subtrees disabled (`ByteOptions { allow_flat: false, ..ByteOptions::ph() }`), `abcd`
builds the balanced tree `01 01 00 61 00 62 01 00 63 00 64` (root with two internal children) and
writes the 8-byte payload `00 0c 02 00 00 02 00 02`:

```text
 offset  bytes  field
 0       00 0c  root bitmap (raw): 0b0000_1100 -> bits 0, 0, 1, 1 ('c', 'd' go right)
 2       02 00  left_len = 2 (root's left child is an internal node)
 4       00 02  left subtree  (values a, b): raw bitmap, bits 0, 1
 6       00 02  right subtree (values c, d): raw bitmap, bits 0, 1
```

To read position `3`: the root bit is `1` and `rank1(3) = 1`, moving to index `1` of the right
child. The right subtree starts at offset `4 + left_len = 6`, skipping bytes `4..6` untouched; bit
`1` of `02` is `1`, yielding `'d'`.

#### Flat subtree

A flat subtree of depth `d` writes no marker and no bitmaps — only `n` consecutive `d`-bit codes,
packed LSB-first into `ceil(n * d / 8)` bytes.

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

### Bitmaps

Every internal node with `n > 0` values writes one bitmap. All alignment pads inside a bitmap are
measured from offset `0` of the containing block payload:

| Marker | Encoding | Payload after marker |
| --- | --- | --- |
| `00` | Raw | `ceil(n / 8)` bytes |
| `01` | All zero (`n_right = 0`) | Nothing |
| `02` | All one (`n_right = n`) | Nothing |
| `03` | Sparse ones | `0`–`1` zero pad byte to even block offset, `count: u16`, `count` ascending `u16` positions |
| `04` | Sparse zeros | As `03`, listing the `0` positions |
| `80`–`ff` | rANS | `0`–`3` zero pad bytes, `coded_len: u16`, 32 `u32` lane states, `u16` renorm words |

In every representation, a reader knows where the bitmap ends without decoding all `n` bits.

#### All zero and all one

Because every block shares one stream-wide tree, an individual block can miss symbols that appear
elsewhere. Encoding `abacbcbcaaaa` with 4-byte blocks (`ByteOptions::ph().with_block_size(4)`)
shares the `abac` tree `01 00 61 01 00 62 00 63` across three blocks:

```text
 block 0  "abac"  00 0a 00 02   raw root (0 1 0 1) + raw right node (0 1)
 block 1  "bcbc"  02            root: all one (all 4 values go right; left child is leaf 'a')
                  00 0a         right: raw, bits 0 1 0 1 -> b c b c
                  00            1 zero pad byte to 4-byte boundary
 block 2  "aaaa"  01            root: all zero (all 4 values go to leaf 'a')
                  00 00 00      3 zero pad bytes; right node gets 0 values and writes nothing
```

#### Sparse ones

Sparse bitmaps (`03` and `04`) list minority bit positions as strictly increasing `u16` indices
whenever `count * 64 <= n`. Encoding 128 `'a'`s with a single `'b'` at index `64` under
`ByteOptions::pha()` builds the tree `01 00 61 00 62` and writes the 8-byte block payload
`03 00 01 00 40 00 00 00` (versus 17 bytes raw):

```text
 offset  bytes  field
 0       03     marker: sparse ones
 1       00     1 pad byte so count sits at an even block offset (offset 2)
 2       01 00  count = 1  (satisfies 1 * 64 <= 128)
 4       40 00  position 64 (0x0040)
 6       00 00  2 zero pad bytes to 4-byte block boundary
```

Had the marker landed on an odd block offset (for instance offset `1`), `count` would already sit at
offset `2` and no pad byte would be written. Marker `04` uses the identical layout for rare `0`
bits.

#### rANS

When a bitmap is skewed (`<= 34%` minority bits) yet too dense for a sparse position list, `pha()`
can entropy-code its bytes with 32-lane static Bernoulli byte-rANS. Encoding 2,048 bytes where index
`i` is `'b'` when `i % 20 == 7` and `'a'` otherwise (`103` ones out of `2,048` bits) compresses the
root bitmap from 257 raw bytes to 184 bytes:

```text
 offset    bytes          field
 0         83             marker 0b1000_0011: rANS, flip = 0, variant = 0, table = 3 (p = 4/64)
 1         00             1 pad byte: states start at s = (0 + 6) & !3 = 4, coded_len at s - 2 = 2
 2..4      b4 00          coded_len = 180 = 128 (states) + 2 * 26 (renorm words)
 4..132    3c 37 02 00    32 initial u32 lane states: lane 0 = 0x0002373c,
           ae 4c 26 00      lane 1 = 0x00264cae, ..., lane 31 = 0x00264cae
 132..184  85 54 85 54    26 u16 renormalization words, ending ... 78 17 5a 5a
```

The 2,048-bit bitmap is 256 bytes, or `8` stripes of `32` bytes. Each of the 32 lanes decodes one
bitmap byte (8 bits) per stripe using static Bernoulli table `3` (`p = 4/64`), pulling the next
`u16` from `renorm words` whenever a lane's state drops below `0x8000`. After all 8 stripes, all 26
words have been consumed and all 32 lanes sit at the terminal state `0x8000`. If `'b'` were the
majority symbol instead, the encoder would invert every byte and set `flip = 1` (marker `c3`).

Reading marker bytes by hand (`0x80 | flip << 6 | variant << 4 | table`):

| Marker byte | Reads as |
| --- | --- |
| `0x86` | rANS, `flip = 0`, `variant = 0`, `table = 6` (`p = 7/64`) |
| `0xc7` | rANS, `flip = 1`, `variant = 0`, `table = 7` (`p = 8/64`) |
| `0x96` | Rejected: `variant = 1` is reserved |
| `0x05` | Rejected: unlisted bitmap marker (`0x05..=0x7f` are reserved) |

The rejected rows illustrate the [extension rules](FORMAT.md#extension-rules): unlisted values fail
immediately so future versions can assign them meanings without silent misreads.

See [Bitmaps](FORMAT.md#bitmaps) in the spec.

### Byte container

The byte container wraps a fixed 18-byte header, the serialized tree, `B + 1` `u32` block offsets
(relative to the start of the payloads) and the `B` block payloads into a single byte slice. Here
are all 38 bytes of `compress_bytes(b"abac", ByteOptions::ph())`:

```text
 offset 0    50 56 43 4f   01   00   00 80   04 00 00 00 00 00 00 00   08 00   header (18 B)
             └── PVCO ─┘   v1  feat  └─┬─┘   └─────── len: 4 ──────┘   └─┬─┘
                                     32768                         tree_len: 8
 offset 18   01 00 61 01 00 62 00 63                                           tree (8 B)
 offset 26   00 00 00 00   04 00 00 00                                         block offsets: [0, 4]
 offset 34   00 0a 00 02                                                       block 0 payload (4 B)
```

Header bytes `6..8` store `block_size = 32,768` (`00 80`), the default on x86\_64 and Linux
(Apple Silicon defaults to `16,384`, writing `00 40`). Input is split into
`B = ceil(len / block_size)` blocks, and the offset table holds `B + 1` entries so `offsets[b] ..
offsets[b + 1]` slices block `b`'s payload directly.

Two other cases show how the container scales down and up:

- **Multi-block**: `abacbcbcaaaa` (`len = 12`) with `block_size = 4` from
  [All zero and all one](#all-zero-and-all-one) is 54 bytes — 18-byte header (`block_size = 04 00`,
  `len = 0c 00 ...`), 8-byte tree, four `u32` offsets `[0, 4, 8, 12]` (16 bytes), and three 4-byte
  payloads starting at offset `42`.
- **Empty slice (`b""`)**: 20 bytes total — 18-byte header with `len = 0` and `tree_len = 2`,
  followed by the dummy tree `00 00`, with **no** block offsets and **no** payload bytes.

See [Byte container](FORMAT.md#byte-container) in the spec.

## Part 2: Integer encoding

Integer encoding compresses non-negative 64-bit integer columns for a host format such as Vortex. It
reuses everything from Part 1 — the exact same serialized tree, block payloads and bitmap markers —
with two changes:

1. **Values split into Pow2-Bin symbols plus extra bits.** Because a `u64` column can contain far
   more than 256 distinct values, each integer is split into a bucket symbol in `0..=149` (coded by
   the wavelet tree) and verbatim low bits (packed into `raw_bits`; see
   [Values to symbols](#values-to-symbols)).
2. **The host owns the outer framing.** Instead of one self-contained blob, the codec returns small
   metadata fields plus three aligned buffers (`block_headers`, `tree_payload`, `raw_bits`) for the
   host to store ([Integer codec buffers with raw bits](#integer-codec-buffers-with-raw-bits)).

### Values to symbols

Pow2-Bin maps every `u64` bijectively to one of 150 symbols (`0..=149`):

- **Exact (`u < 32`)**: `symbol = u`, `extra_bits = 0`.
- **Bucketed (`u >= 32`)**: let `k = floor(log2(u))` (`5..=63`). The symbol captures `k` and the bit
  immediately below the leading `1` (`b = (u >> (k - 1)) & 1`), leaving the low `e = k - 1` bits as
  verbatim `raw` bits: `symbol = 32 + 2 * (k - 5) + b`.

Splitting `100` (`k = 6`, `e = 5`) and `1000` (`k = 9`, `e = 8`) in binary:

```text
  100 = 0b11_00100        top two bits 11 (k = 6, upper half [96, 128))   -> sym 35, raw = 00100 (4)
 1000 = 0b11_11101000     top two bits 11 (k = 9, upper half [768, 1024)) -> sym 41, raw = 11101000 (232)
```

Each power-of-two octave `[2^k, 2^(k+1))` thus splits into two equal halves:

| Values | Symbol | Base | Extra bits (`e`) |
| --- | --- | --- | --- |
| `0..=31` | `0..=31` (`u` itself) | `u` | `0` |
| `32..=47` | `32` (`0x20`) | `32` | `4` |
| `48..=63` | `33` (`0x21`) | `48` | `4` |
| `64..=95` | `34` (`0x22`) | `64` | `5` |
| `96..=127` | `35` (`0x23`) | `96` | `5` |
| … | … | … | … |
| `768..=1023` | `41` (`0x29`) | `768` | `8` |
| `1024..=1535` | `42` (`0x2a`) | `1024` | `9` |
| `1536..=2047` | `43` (`0x2b`) | `1536` | `9` |
| `2048..=3071` | `44` (`0x2c`) | `2048` | `10` |
| `3072..=4095` | `45` (`0x2d`) | `3072` | `10` |
| … | … | … | … |
| `2^63 ..= 2^63 + 2^62 - 1` | `148` (`0x94`) | `2^63` | `62` |
| `2^63 + 2^62 ..= 2^64 - 1` | `149` (`0x95`) | `2^63 + 2^62` | `62` |

A reader recovers `(base, e)` from `symbol` alone: for `s >= 32`, `e = (s - 24) >> 1` and
`base = (2 + ((s - 32) & 1)) << e`, reconstructing `u = base | raw`. Because `e` is determined by
`symbol`, `raw_bits` stores no bit-width headers.

See [Pow2-Bin symbols and extra bits](FORMAT.md#pow2-bin-symbols-and-extra-bits) in the spec.

### Integer codec buffers with raw bits

The integer codec produces:

- `tree_payload`: the concatenated block payloads, identical in format to Part 1.
- `raw_bits`: `u64` words carrying the concatenated `e`-bit `raw` tails of each block's symbols,
  packed LSB-first in element order. Every block starts at bit `0` of a fresh `u64` word. When every
  symbol in the tree is `< 32`, `raw_bits` is empty.
- `block_headers`: `B + 1` entries (`B` blocks plus a final sentinel). When all tree symbols are
  `< 32`, each entry is one `u32` (`[tree_byte_offset]`, 4 bytes). When any tree symbol is `>= 32`,
  each entry is two `u32`s (`[tree_byte_offset, raw_word_offset]`, 8 bytes).

The host stores `tree`, `features`, `block_shift` (`10..=13`) and `last_block_len` (`2^block_shift`
values per full block, and `last_block_len` in the final block).

#### One block

The four `u64` values `[3, 100, 3, 1000]` map to symbols `[3, 35, 3, 41]`, matching the frequency
pattern of `abac` (`3` for `'a'`, `35` for `'b'`, `41` for `'c'`). With `PivcoOptions::ph()`, the
encoder produces:

```text
 host metadata  block_shift = 12 (4096/block), last_block_len = 4, features = 0
 tree           01 00 03 01 00 23 00 29                      same shape as abac (3, 35, 41)
 tree_payload   00 0a 00 02                                  identical 4 bytes to abac
 block_headers  00 00 00 00  00 00 00 00                     block 0: payload 0, raw word 0
                04 00 00 00  01 00 00 00                     sentinel: 4 B payload, 1 u64 word
 raw_bits       04 1d 00 00 00 00 00 00                      [0x0000_0000_0000_1d04]
```

After decoding `[3, 35, 3, 41]` from `tree_payload`, the reader consumes `0 + 5 + 0 + 8 = 13` bits
LSB-first from `raw_bits[0] = 0x1d04` (`0b0001_1101_0000_0100`):

```text
 bits 63..13 (unused)      bits 12..5 (8 bits, pos 3)      bits 4..0 (5 bits, pos 1)
       0...0                  1110_1000 = 232                 00100 = 4
                           768 | 232 = 1000                96 | 4 = 100
```

| Position | Symbol | Base | Extra bits | Bits of `0x1d04` | Raw | Reconstructed `u` |
| --- | --- | --- | --- | --- | --- | --- |
| `0` | `3` (`0x03`) | `3` | `0` | — | — | `3` |
| `1` | `35` (`0x23`) | `96` | `5` | `4..=0` | `4` | `96 \| 4 = 100` |
| `2` | `3` (`0x03`) | `3` | `0` | — | — | `3` |
| `3` | `41` (`0x29`) | `768` | `8` | `12..=5` | `232` | `768 \| 232 = 1000` |

#### Several blocks

Encoding 2,500 values where `v[i] = 1000 + i` when `i % 100 == 99` and `7` otherwise, using
`PivcoOptions::pha().with_block_shift(10)` (`1,024` values per full block), produces `B = 3` blocks
of lengths `1,024`, `1,024` and `452`:

- **Host metadata**: `block_shift = 10`, `last_block_len = 452`, `features = 0`, and tree
  `01 00 07 02 2a 2b 2c 2d` — root splitting left leaf `7` (`0` extra bits) from a depth-2 flat
  subtree over symbols `42, 43` (`9` extra bits each) and `44, 45` (`10` extra bits each).
- **`block_headers`** (four 8-byte entries):

```text
 offset  bytes                        tree_payload offset   raw_bits word offset
 0       00 00 00 00  00 00 00 00     0                     0      block 0 (1,024 values)
 8       1c 00 00 00  02 00 00 00     28                    2      block 1 (1,024 values)
 16      38 00 00 00  04 00 00 00     56                    4      block 2 (452 values)
 24      48 00 00 00  05 00 00 00     72                    5      sentinel (buffer ends)
```

- **`tree_payload`** (72 bytes): blocks 0 and 1 each hold 10 non-`7` values (24-byte sparse-ones
  root bitmap + 3 bytes of ten 2-bit flat codes + 1 pad byte = 28 bytes each); block 2 holds 5
  non-`7` values (16 bytes, at `tree_payload[56..72]`):

```text
 offset  bytes                           field (within block 2, n = 452)
 0..4    03 00 05 00                     root: sparse ones, 1 pad byte, count = 5
 4..14   33 00 97 00 fb 00 5f 01 c3 01   positions 51, 151, 251, 351, 451
 14..16  ff 03                           flat depth 2: five 2-bit codes (all 11 = code 3 = sym 45)
```

- **`raw_bits`** (5 `u64` words):
  - **Block 0** (`words 0..2`): ten 9-bit fields (`90` bits total; the 8th field straddles bit `63`
    of word `0` and bits `0..8` of word `1`, with bits `26..64` of word `1` zero-padded).
  - **Block 1** (`words 2..4`): ten 10-bit fields (`100` bits total, starting fresh at bit `0` of
    word `2`).
  - **Block 2** (`words 4..5`): five 10-bit fields (`50` bits in word `4` = `0x0001_ab51_ce31_fc1b`).

**Random access to a single index (`i = 2299`) without touching blocks 0 or 1:**

1. **Locate the block**: `b = 2299 >> 10 = 2`, in-block offset `p = 2299 & 1023 = 251`.
2. **Slice block 2's buffers** from `block_headers` entries `2` and `3`: `tree_payload[56..72]` and
   `raw_bits[4..5]`. Since `b == B - 1`, the block length is `last_block_len = 452`.
3. **Decode symbol at `p = 251`**: in the root's sparse-ones list `[51, 151, 251, 351, 451]`, `251`
   is found at index `2`, so bit `251` is `1` and `rank1(251) = 2`. In the right child's flat
   codes `ff 03` (`0x03ff`), code `2` occupies bits `4..=5`, which is `0b11 = 3` → symbol `45`
   (`base = 3072`, `e = 10`).
4. **Sum preceding extra bits in block 2**: only positions `51` and `151` precede `251` among
   symbols `>= 32` (all other prior positions are leaf `7` with `0` extra bits), and both decode to
   symbol `45` (`10` bits each), giving bit offset `10 + 10 = 20` within `raw_bits[4]`.
5. **Reconstruct**: `(0x0001_ab51_ce31_fc1b >> 20) & 0x3ff = 227`, so `3072 | 227 = 3299`
   (`= 1000 + 2299`).

See [Buffers and host metadata](FORMAT.md#buffers-and-host-metadata) in the spec.

## Feature bits

Tree opcodes and bitmap markers cover extensions that a reader encounters while parsing nodes. Some
future changes — such as a new `block_headers` entry layout or an extra buffer section — would cause
an old reader to misinterpret bytes before reaching any opcode or marker. [`FormatFeatures`](src/format.rs)
guards those changes: readers check the feature mask once at load time, and writers set a bit only
when the encoded stream actually uses that feature.

Bit `0`, `SEGMENT_TREES`, is the only one defined. A byte container sets it only when blocks
switch trees, so a short input carries `0`: byte `5` (`00`) of the byte container header, or `0u64`
in the host metadata of the integer codec. Calling `FormatFeatures::from_bits(0)` succeeds; calling
`FormatFeatures::from_bits(0x2)` fails immediately with:

```text
Unsupported PIVCO format features 0x2; a newer pivco version wrote this data
```

See [Feature bits](FORMAT.md#feature-bits) in the spec.
