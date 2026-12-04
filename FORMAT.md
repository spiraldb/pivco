<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
-->

# PIVCO wire format

This document defines the bytes that `pivco` writes and the rules for extending them. The
[`wire`](src/wire.rs) module parses and writes every field whose unlisted values are reserved:
tree opcodes ([`TreeOpcode`]), bitmap markers ([`BitmapMarker`]) and the byte container header
([`ContainerHeader`]). Its tests check that each parser accepts exactly the values listed here.

> [!WARNING]
> **The format is not stable yet, and it will likely change.** Until `pivco` 1.0, any release
> may change these bytes, and a new release may be unable to read data that an older release
> wrote. Store only data that you can encode again from its source. The
> [extension rules](#extension-rules) describe how the format will evolve once it is stable;
> until then, a release may break them.

[`TreeOpcode`]: src/wire.rs
[`BitmapMarker`]: src/wire.rs
[`ContainerHeader`]: src/wire.rs

## Byte and bit order

- **Integers** are little-endian.
- **Bit-packed streams** (bitmaps, flat-subtree codes and Pow2-Bin extra bits) are **LSB-first**:
  bit `b` of a byte slice is `(bytes[b / 8] >> (b % 8)) & 1`. Multi-bit fields pack their first
  field into the lowest bits of byte or word `0`; a field that crosses a byte or `u64` boundary
  places its low bits in the remaining high bits of the current unit and continues at bit `0` of
  the next. Unused high bits in the final unit are `0`.

## Overview

The format has two containers that share one tree, one block payload layout and one set of bitmap
encodings:

```text
 Byte container, self-contained                   Integer codec, embedded in a host such as Vortex
 ┌──────────────────────────────────┐             ┌──────────────────────────────────────────────┐
 │ header (18 B)                    │             │ host metadata: tree bytes, features (u64),   │
 │ tree                             │             │   block_shift, last_block_len                │
 │ block offsets (u32 × (B + 1))    │             ├──────────────────────────────────────────────┤
 │ block payloads                   │             │ block_headers  (u32 words, B + 1 entries)    │
 └──────────────────────────────────┘             │ tree_payload   (block payloads, back to back)│
                                                  │ raw_bits       (u64 words, Pow2-Bin low bits)│
                                                  └──────────────────────────────────────────────┘
```

[`EXAMPLES.md`](EXAMPLES.md) walks through the format with real encoder output: byte encoding
first, then what integer encoding adds on top. This document is the specification, and the
examples illustrate it.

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

[`FormatFeatures`](src/format.rs) is a `u64` bit set. A writer sets a bit only when the stream
depends on it.

| Bit | Name | Applies to | Meaning |
| --- | --- | --- | --- |
| `0` | `SEGMENT_TREES` | Byte container | Blocks switch between several trees. See [Segment trees](#segment-trees). |

| Container | Where the bits live |
| --- | --- |
| Byte container | Header byte 5, which holds bits `0`–`7`; writers reject any feature above bit `7`. |
| Integer codec | A `u64` field next to the tree bytes, owned by the host. Hosts must store the features the encoder reports and check them with `FormatFeatures::from_bits` before reading any buffer. |

See [Feature bits](EXAMPLES.md#feature-bits) in the examples.

## Tree

A tree serializes in pre-order, or — at the root only — as a compact 128-byte canonical code-length
table (`0x0A`). Each node starts with a one-byte opcode:

| Opcode | Node | Followed by |
| --- | --- | --- |
| `0x00` | Leaf | Symbol (1 byte) |
| `0x01` | Internal node | Left child, then right child |
| `0x02`–`0x08` | Flat subtree of depth `d = opcode` | `2^d` symbols, one byte each, in code order (`0..2^d`) |
| `0x0A` | Canonical code-length nibbles (**root only**) | `128` bytes: byte `i` (`0..128`) packs `len[2*i] \| (len[2*i + 1] << 4)` |
| Others | Reserved | — |

### Canonical code-length nibbles (`0x0A`)

Opcode `0x0A` is valid **only at the root** of a serialized tree (`129` bytes total) and encodes the
per-symbol code lengths `len[0..256]` (`0` = absent, `1..=11` = code length; nibbles `12..=15` are
invalid):

- At least **two** symbols must have `len[s] > 0`, every active symbol must satisfy `s < max_syms`,
  and the active lengths must form a complete prefix-free code (`sum_{len[s] > 0} 2^(max_len - len[s]) == 2^max_len`).
- Readers deterministically reconstruct the flat-aware Huffman tree from `len[0..256]` via
  set-bit chunk decomposition:
  1. Group active symbols by code length `L` (`1..=max_len`), ordered by ascending symbol value `s`
     within each length `L`.
  2. Decompose each length's symbol count `c_L` by its set bits `b` from **high to low**:
     - `b > 8`: `2^(b - 8)` complete `Flat(8)` subtrees of `256` consecutive symbols, each rooted at
       depth `L - 8`;
     - `2 <= b <= 8`: one `Flat(b)` subtree of `2^b` consecutive symbols rooted at depth `L - b`;
     - `b = 1`: one internal sibling pair of `2` consecutive leaf symbols rooted at depth `L - 1`;
     - `b = 0`: one leaf symbol at depth `L`.
     Append each chunk to bucket `root_depth`. Iterating `L = 1..=max_len` and set bits high-to-low
     places shallower-leaf chunks before deeper ones at every depth.
  3. For `d = max_len` down to `1`, pair adjacent entries `(bucket[d][2*k], bucket[d][2*k + 1])` into
     an internal node (collapsing two `Flat(d')` / sibling-pair children of equal depth `< 8` into
     `Flat(d' + 1)`) and append each merged node to `bucket[d - 1]`. `bucket[0][0]` is the root.

Writers emit `0x0A` whenever a tree has this canonical flat-aware shape (including the identity
`Flat(8)` ramp `[0x88; 128]`) and `129` bytes is strictly shorter than the pre-order encoding.

Validity rules:

- **Maximum depth is `11`.** The root has depth `0`. An internal node at depth `t` must satisfy
  `t < 11` and places its children at depth `t + 1`. A flat subtree of depth `d` at depth `t` must
  satisfy `t + d <= 11`.
- **Unique, bounded symbols.** Every symbol appears at most once in the tree. The byte container
  accepts symbols `0..=255`; the integer codec accepts only `0..=149` (the Pow2-Bin alphabet).
- **No trailing bytes.** The serialized root must consume the entire tree byte slice.
- **Single-symbol and empty streams.** A single-leaf tree (`00 <sym>`) describes a stream with at
  most one distinct symbol, and its blocks have empty payloads. An empty stream uses the tree
  `00 00`.

See [Tree](EXAMPLES.md#tree) in the examples.

## Block payload

A block of `n > 0` values dispatches on the root of the tree:

- **Leaf root (`0x00`)**: the block payload is **empty** (`0` bytes).
- **Flat-subtree root of depth `d` (`0x02`–`0x08`)**: `n` `d`-bit codes packed into
  `ceil(n * d / 8)` bytes using the [hybrid vertical flat layout](#flat-subtrees), followed by
  `0`–`3` zero pad bytes to a multiple of `4` bytes (`0` header overhead; at `d = 8` with symbols in
  byte order `0..=255`, the payload is the block itself padded to `4` bytes).
- **Internal-node root (`0x01`)**: splits the active pre-order walk into **node headers**
  (`node_headers`) followed by 4-byte-aligned **body data** (`body`):

```text
 block payload (root is an internal node, n > 0 values)
 ┌───────────────┬──────────────────────┬─────────────┬──────────────────────────────┬─────────────┐
 │ hdr_len: u16  │ node_headers         │ pad 0..3    │ body (bitmaps & flat codes)  │ pad 0..3    │
 │ (2 bytes)     │ (hdr_len bytes,      │ (zeros to   │ (starts at block offset      │ (zeros to   │
 │               │  pre-order metadata) │  4B align)  │  b0 = (2 + hdr_len + 3) & !3)│  4B align)  │
 └───────────────┴──────────────────────┴─────────────┴──────────────────────────────┴─────────────┘
```

Inside an internal-root block, the tree is walked in pre-order. Any node receiving `0` values writes
nothing to `node_headers` and nothing to `body`:

- **Leaf (`0x00`)**: writes nothing to `node_headers` and nothing to `body`.
- **Flat subtree of depth `d` (`0x02`–`0x08`) with `n > 0` values**: writes nothing to
  `node_headers`, and writes `ceil(n * d / 8)` packed code bytes to `body` using the
  [hybrid vertical flat layout](#flat-subtrees).
- **Internal node (`0x01`) with `n > 0` values**: represents an `n`-bit [bitmap](#bitmaps) where `0`
  routes a value to the left child and `1` routes it to the right child, preserving relative order
  (`n_right` ones go right; `n_left = n - n_right` zeros go left). Let `both_leaves` be true if and
  only if **both** children of this node in the tree are leaves (`0x00`).
  1. `marker: u8` in `node_headers` ([`BitmapMarker`]).
  2. **When `marker` is `0x01` (`AllZero`) or `0x02` (`AllOne`)**: nothing else is written to
     `node_headers` and nothing is written to `body`. For `AllZero` (`n_right = 0`, `n_left = n`),
     only the left child is visited (with `n` values); for `AllOne` (`n_right = n`, `n_left = 0`),
     only the right child is visited (with `n` values).
  3. **When `marker` is `0x00` (`Raw`), `0x03` (`SparseOnes`), `0x04` (`SparseZeros`) or
     `0x80`–`0xFF` (`Rans`)**:
     - **In `node_headers`**: if `!both_leaves` (at least one child is an internal node or a flat
       subtree), `n_right: u16` (`0 <= n_right <= n`) follows immediately (writers emit `AllZero` or
       `AllOne` when `n_right == 0` or `n_right == n`; readers accept any `0 <= n_right <= n`
       matching the bitmap's `1`-bit count). When `both_leaves` is true, `n_right` is omitted. Any
       marker-specific count or length follows immediately in `node_headers` (see
       [Bitmaps](#bitmaps)).
     - **In `body`**: the marker's bitmap payload is written (see [Bitmaps](#bitmaps)).
     - **Children**: visit the left child with `n_left = n - n_right` values (if `n_left > 0`), then
       the right child with `n_right` values (if `n_right > 0`).
  4. **When `marker` is `0x05` (`RawQuad`)**: valid **only** when **both** tree children `L` and `R`
     of this node are internal nodes (`0x01`), encoding the 2-level (`4`-way) split across the four
     grandchildren `(C0, C1, C2, C3) = (L.left, L.right, R.left, R.right)`:
     - **In `node_headers`**: `n1: u16, n2: u16, n3: u16` (`6` bytes immediately after `0x05`,
       omitting `n_right`; `n1 + n2 + n3 <= n`, and `n0 = n - (n1 + n2 + n3)`).
     - **In `body`**: two consecutive `ceil(n / 8)`-byte LSB-first bitplanes `plane0` and `plane1`
       (unused high bits of each final byte `0`): bit `i` of `plane0` is `1` iff value `i` belongs
       to `R` (`C2 | C3`), and bit `i` of `plane1` is `1` iff value `i` belongs to an odd grandchild
       (`C1 | C3`), so `(plane0[i] << 1) | plane1[i]` in `0..=3` selects `C0, C1, C2, C3`. Readers
       verify `popcount(~plane0 & plane1) == n1`, `popcount(plane0 & ~plane1) == n2` and
       `popcount(plane0 & plane1) == n3` in `0..n`.
     - **Children**: skip `L` and `R` and visit `C0` (`n0` values, if `n0 > 0`), `C1` (`n1` values,
       if `n1 > 0`), `C2` (`n2` values, if `n2 > 0`), then `C3` (`n3` values, if `n3 > 0`) in
       pre-order.

Framing and validation:

- The `0`–`3` pad bytes between `node_headers` and `body` (`2 + hdr_len .. b0`) must be `0`, and the
  walk must consume `node_headers` completely (`0` trailing header bytes).
- After `body` (or after a flat root's packed codes), `0`–`3` zero bytes pad the block payload to a
  multiple of `4` bytes. Readers reject blocks with `4` or more trailing bytes.
- For every `!both_leaves` node whose bitmap is materialized, readers verify that its `1`-bit count
  in `0..n` equals `n_right`.
- Because each node's `body` byte length is determined by `(n, marker)` and its `node_headers`
  fields, a reader skipping a left subtree walks only that subtree's `node_headers` entries and
  advances its `body` cursor arithmetically without reading the skipped bitmaps.

See [Block payload](EXAMPLES.md#block-payload) in the examples, including skipping a left subtree
and a flat subtree.

### Flat subtrees

A flat region of `n` `d`-bit codes occupies `ceil(n * d / 8)` bytes regardless of layout:

- **`d = 8` or `n < 128`**: all `n` codes are packed contiguously LSB-first (natural row-major
  order), with unused high bits of the final byte `0`.
- **`d in 2..=7` and `n >= 128` (hybrid vertical layout)**:
  1. `n512 = (n >= 512) ? (n & !511) : 0` leading codes are stored in `512`-value (`64`-lane)
     byte-column-major vertical blocks of `64 * d` bytes each. Within a block of `8 * L` codes
     (`L = 64`), code `v` (`0..8*L`) belongs to lane `l = v % L` at step `s = v / L` (`0..8`), placed
     at bit `s * d` of lane `l`'s `d`-byte little-endian substream, with byte `j` (`0..d`) of lane
     `l` stored at `block_base + L * j + l`.
  2. From the remainder `r = n - n512`, `n128 = (r >= 128) ? (r & !127) : 0` codes (`0`, `128`,
     `256` or `384`) are stored in `128`-value (`16`-lane, `L = 16`) vertical blocks of `16 * d`
     bytes each using the same column-major rule.
  3. The trailing `n - n512 - n128` (`< 128`) codes are packed LSB-first in natural order into the
     remaining `ceil((n - n512 - n128) * d / 8)` bytes, with unused high bits of the final byte `0`.

## Bitmaps

Inside an internal-root block, `body` starts at block offset `b0 = (2 + hdr_len + 3) & !3`, a
multiple of `4` bytes. Every alignment pad inside `body` is measured from body offset `b`
(equivalently from block offset `b0 + b`, or from the start of `payload` or `tree_payload`, since
every block is a multiple of `4` bytes). Writers choose the cheapest valid encoding; readers accept
any valid one.

Each internal node of `n > 0` bits writes `marker: u8` in `node_headers` (with `both_leaves` true
iff both tree children are `0x00`):

| Marker | Encoding | In `node_headers` (after `marker` and, if `!both_leaves`, `n_right: u16`) | In `body` (at body offset `b`) |
| --- | --- | --- | --- |
| `0x00` | Raw | Nothing | `ceil(n / 8)` bytes, LSB-first (unused high bits of the last byte `0`) |
| `0x01` | All zero | Nothing (`n_right` omitted; `n_right = 0`) | Nothing |
| `0x02` | All one | Nothing (`n_right` omitted; `n_right = n`) | Nothing |
| `0x03` | Sparse ones | `count: u16` if `both_leaves` (if `!both_leaves`, `count = n_right`, so no second `u16` is written); requires `count * 64 <= n` | `b & 1` (`0` or `1`) zero pad byte to 2-byte alignment, then `count` strictly ascending `u16` positions (`< n`) of the `1` bits |
| `0x04` | Sparse zeros | `count: u16` if `both_leaves` (if `!both_leaves`, `count = n - n_right`, so no second `u16` is written); requires `count * 64 <= n` | As `0x03`, listing the `0` bits |
| `0x05` | Raw quad (`4`-way) | `n1: u16, n2: u16, n3: u16` (`n_right` omitted; valid only when both children are `0x01`, with `n1 + n2 + n3 <= n` and `n0 = n - (n1 + n2 + n3)`) | `plane0` (`ceil(n / 8)` bytes, `C2 \| C3`), then `plane1` (`ceil(n / 8)` bytes, `C1 \| C3`), LSB-first (unused high bits `0`) |
| `0x80`–`0xFF` | rANS | `coded_len: u16` (`>= 128` and even) | `(4 - (b & 3)) & 3` (`0`–`3`) zero pad bytes to 4-byte alignment, then `coded_len` bytes (see below) |
| Others | Reserved | — | — |

### rANS bitmaps

The rANS marker byte is `0x80 | flip << 6 | variant << 4 | table`:

```text
  bit   7     6      5   4      3   2   1   0
      ┌───┬──────┬──────────┬────────────────┐
      │ 1 │ flip │ variant  │     table      │
      └───┴──────┴──────────┴────────────────┘
```

- `table` (bits `0`–`3`) selects one of 16 static byte-alphabet Bernoulli tables, with minority-bit
  probability `p = (table + 1) / 64`.
- `variant` (bits `4`–`5`) must be `0`: 32 interleaved lanes with `u32` states and the static
  tables. Values `1`–`3` are reserved.
- `flip` (bit `6`) means that the coded bits are bitwise-inverted before coding (and inverted back
  on decode).

Wire framing across `node_headers` and `body` (at body offset `b`):

```text
 in node_headers:                         in body (from body offset b):
 ┌────────┬────────────────┬───────────┐  ┌──────────┬───────────────────────┬────────────────┐
 │ marker │ [n_right: u16] │ coded_len │  │ pad 0..3 │ lane states           │ renorm words   │
 │ (u8)   │ if !both_leaves│ (u16)     │  │ (zeros)  │ [u32; 32] = 128 bytes │ [u16; w]       │
 └────────┴────────────────┴───────────┘  └──────────┴───────────────────────┴────────────────┘
                                          b          s = (b + 3) & !3        s + 128    s + coded_len
```

`(4 - (b & 3)) & 3` (`0`–`3`) zero pad bytes advance `body` from `b` to `s = (b + 3) & !3` (a
multiple of `4` in both `body` and the block, since `b0` is a multiple of `4`). `coded_len` is the
byte length of `lane states` (`128` bytes) plus `renorm words` (`2w` bytes), so `coded_len = 128 +
2w` must be at least `128` and even.

**Static Bernoulli tables.** Each table `table` (`0..16`) assigns integer frequencies summing to
`M = 2048` (`11` bits) across all 256 byte values `b`, with `f(b) >= 1`:

1. Let `p_num = table + 1` and `k = popcount(b)`. Compute exact weight
   `w(b) = p_num^k * (64 - p_num)^(8 - k)` (note `sum_b w(b) = 64^8 = 2^48`), initial frequency
   `f(b) = max(1, floor(w(b) * 2048 / 2^48))`, and signed residual
   `r(b) = w(b) * 2048 - f(b) * 2^48`.
2. If `sum_b f(b) < 2048`, add `1` to the `2048 - sum_b f(b)` byte values with largest `r(b)`
   (ties broken by smaller `b`). If `sum_b f(b) > 2048`, order byte values by ascending
   `(r(b), -f(b), b)` and sweep repeatedly, subtracting `1` whenever `f(b) > 1`, until
   `sum_b f(b) == 2048`.
3. Cumulative frequencies are `C(0) = 0` and `C(b + 1) = C(b) + f(b)`.

**32-lane byte-rANS stream.** Let `B = ceil(n / 8)` and `S = ceil(B / 32)` stripes, and let
`L = 2^15 = 32,768`. On encode, the `B` bitmap bytes are inverted if `flip = 1`, any `8B - n`
unused high bits of byte `B - 1` are masked to `0`, and `32S - B` zero bytes pad the final stripe;
lane `l` (`0..32`) codes byte `32s + l` of stripe `s`. On decode:

1. Read `state[0..32]` as `u32`; every initial state must satisfy `state[l] >= L`.
2. For each stripe `s = 0..S`:
   - Decode all 32 lanes: slot `m = state[l] & 2047` selects the unique byte `b` with
     `C(b) <= m < C(b) + f(b)`, advances `next[l] = f(b) * (state[l] >> 11) + (m - C(b))`, and
     writes `b ^ (0xFF if flip else 0x00)` to byte `32s + l` when `32s + l < B`.
   - Renormalize lanes `l = 0..32` in ascending order (processed in 8-lane groups, preserving
     `0..32` order): if `next[l] < L`, consume the next `word: u16` from `renorm words` and set
     `state[l] = (next[l] << 16) | u32::from(word)`; otherwise `state[l] = next[l]`.
3. Every word in `renorm words` must be consumed, and all 32 lanes must finish at `state[l] == L`.
   Any unused high bits of output byte `B - 1` are cleared to `0`.

See [Bitmaps](EXAMPLES.md#bitmaps) in the examples for constant, sparse and rANS bitmaps.

## Byte container

The self-contained byte container starts with a fixed 18-byte header:

| Offset | Size | Field |
| --- | --- | --- |
| `0` | `4` | Magic `PVCO` (`50 56 43 4f`) |
| `4` | `1` | Version (`1`) |
| `5` | `1` | Feature bits `0`–`7` |
| `6` | `2` | `block_size: u16`, in `1..=32,768` |
| `8` | `8` | `len: u64`, total decoded byte length |
| `16` | `2` | `tree_len: u16`, byte length of the serialized tree |
| `18` | `tree_len` | Serialized [tree](#tree) |

With `SEGMENT_TREES` set, the [segment-tree section](#segment-trees) follows the tree.

What follows the tree depends on `len`:

- **When `len == 0`**: nothing follows; the container ends at byte `18 + tree_len` (writers emit
  tree `00 00`, producing a 20-byte container).
- **When `len > 0`**: let `B = ceil(len / block_size)` be the block count, and let
  `n_b = min(block_size, len - b * block_size)` be block `b`'s decoded byte length (`0 <= b < B`).
  - **Block offsets** (`4 * (B + 1)` bytes): `B + 1` `u32` entries `e_0, e_1, ..., e_B`. Entry `e_0`
    must be `0`. For `i >= 1`, bits `0`–`30` (`off_i = e_i & 0x7FFF_FFFF`) hold a non-decreasing
    byte offset into `payload` (`< 2 GiB`, a multiple of `4`, with `off_B == payload.len()`), and
    bit `31` (`raw_b = (e_{b + 1} & 0x8000_0000) != 0`) flags whether block `b` is stored raw.
  - **Payloads**: `B` back-to-back block slices `payload[off_b..off_{b + 1}]`:
    - When `raw_b` is `false`: a compressed [block payload](#block-payload) decoding `n_b` bytes.
    - When `raw_b` is `true` (**raw block bypass**): `off_{b + 1} - off_b` must equal
      `(n_b + 3) & !3`, holding the `n_b` uncompressed bytes verbatim followed by `(4 - (n_b & 3)) & 3`
      zero pad bytes (`0` per-block header bytes; writers emit a raw block whenever the 4-byte-aligned
      compressed block payload would be `>= (n_b + 3) & !3`).

See [Byte container](EXAMPLES.md#byte-container) in the examples for a complete 46-byte container.

### Segment trees

With `SEGMENT_TREES` set, the first tree is followed by:

| Size | Field |
| --- | --- |
| `2` | Number of extra trees `k`, at least `1` |
| `k` × (`2` + length) | Each extra tree as a `u16` length and its bytes |
| `2` × `B` | `u16` tree index of each block, where `0` is the first tree and `1..=k` the extra trees |

A reader rejects an index above `k`. Without the bit, every block uses the first tree.

The encoder splits the input into segments of `segment_blocks` blocks (default
`131,072 / block_size` = `128 KiB` per segment: `8` blocks of `16 KiB` on Apple Silicon, `4` blocks
of `32 KiB` elsewhere, matching `pivco-huffman`). Segment `0` builds the first tree (`0`) from its
own histogram; each subsequent segment keeps the best existing tree or adds a tree of its own when
its own code lengths save more than a fixed 128-byte switching margin (`1,024` bits), collapsing
back to a single whole-input tree only if multiple trees do not pay for their wire framing. Inputs
of one segment or less never set the bit, so their bytes are the same as before the feature existed.

## Integer codec

The integer codec compresses non-negative 64-bit integer values for a host format such as Vortex
(signed columns with negative values must be mapped to unsigned integers, e.g. with ZigZag, by the
host before encoding).

### Pow2-Bin symbols and extra bits

Each unsigned value `u: u64` maps bijectively to `(symbol: u8, extra_bits: u8, raw: u64)` over a
150-symbol alphabet (`0..=149`):

- **Exact symbols (`u < 32`)**: `symbol = u`, `extra_bits = 0`, `raw = 0`.
- **Bucketed symbols (`u >= 32`)**: let `k = floor(log2(u))` (`5..=63`) and `e = k - 1` (`4..=62`).
  The top two bits `msb2 = u >> e` (`2` or `3`) select the lower or upper half of `[2^k, 2^(k+1))`:
  `symbol = 32 + 2 * (k - 5) + (msb2 - 2)` (`32..=149`), `extra_bits = e`, and
  `raw = u & ((1 << e) - 1)`.

A reader reconstructs `u` from `symbol` and the next `extra_bits` bits of `raw_bits`:

- For `symbol < 32`: `u = u64::from(symbol)` (`0` bits read from `raw_bits`).
- For `32 <= symbol < 150`: `extra_bits = (symbol - 24) >> 1`,
  `base = u64::from(2 + ((symbol - 32) & 1)) << extra_bits`, and `u = base | raw`.

For nullable columns, invalid (null) positions still occupy their element slot in the block's
symbol stream, encoded as an exact symbol in `0..32` (`extra_bits = 0`) so they consume `0` bits in
`raw_bits`.

See [Values to symbols](EXAMPLES.md#values-to-symbols) in the examples.

### Buffers and host metadata

The host stores:

- `tree`: serialized [tree](#tree) bytes with symbols `< 150`.
- `features`: `u64` [`FormatFeatures`](src/format.rs) word.
- `block_shift`: `u8` in `10..=13` (`2^block_shift` = `1,024..=8,192` values per full block).
- `last_block_len`: `u16`, `0` when the stream is empty and in `1..=2^block_shift` otherwise.

The codec produces three buffers:

- **When `last_block_len == 0` (empty stream)**: `tree` is `00 00`, and `block_headers`,
  `tree_payload` and `raw_bits` are all empty.
- **When `last_block_len > 0`**: let `B >= 1` be the block count; the stream holds
  `(B - 1) * 2^block_shift + last_block_len` values. Let `has_extra_bits` be true if and only if
  any symbol in `tree` is `>= 32`.
  - `block_headers`: `u32` words with `B + 1` entries (`B` blocks plus a final sentinel).
    - Without extra bits (`!has_extra_bits`): 1 word (`4` bytes) per entry,
      `[tree_byte_offset]`.
    - With extra bits (`has_extra_bits`): 2 words (`8` bytes) per entry,
      `[tree_byte_offset, raw_word_offset]`.
    - `tree_byte_offset` starts at `0`, is non-decreasing and a multiple of `4`, and ends at
      `tree_payload.len()`. `raw_word_offset` starts at `0`, is non-decreasing, and ends at
      `raw_bits.len()` (measured in `u64` words).
  - `tree_payload`: the `B` [block payloads](#block-payload), back to back.
  - `raw_bits`: `u64` words, empty when `!has_extra_bits`. Within block `b`, the `extra_bits`-wide
    `raw` tails of the block's symbols are packed in value order as a contiguous LSB-first
    bitstream into `raw_bits[raw_word_offset[b]..raw_word_offset[b + 1]]`. Unused high bits of the
    block's final `u64` word are `0`, so every block begins at bit `0` of a `u64` word.

See [Integer codec buffers with raw bits](EXAMPLES.md#integer-codec-buffers-with-raw-bits) in the
examples for one block and several blocks.
