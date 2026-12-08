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
> **The format is not stable yet, and it will likely change.** While the wire format is under
> active development, releases carry a SemVer prerelease tag (`0.1.0-unstable.1`,
> `0.1.0-unstable.2`, …). Any `-unstable.N` release may change these bytes and break compatibility
> with earlier `-unstable.M` releases. Store only data that you can encode again from its source.
> Once the wire format is frozen, the `-unstable.N` suffix will be dropped (`0.1.0` / `1.0.0`),
> and the [extension rules](#extension-rules) will govern all subsequent changes.

[`TreeOpcode`]: src/wire.rs
[`BitmapMarker`]: src/wire.rs
[`ContainerHeader`]: src/wire.rs

## Byte and bit order

- **Integers** are little-endian.
- **Bit-packed streams** (bitmaps, flat-subtree codes and Pow2-Bin extra bits) are **LSB-first**:
  bit `b` of a byte slice is `(bytes[b / 8] >> (b % 8)) & 1`. Multi-bit fields pack their first
  field into the lowest bits of byte or word `0`; a field that crosses a byte or `u64` boundary
  places its low bits in the remaining high bits of the current unit and continues at bit `0` of
  the next. Writers zero unused high bits in the final unit of raw bitmaps, flat-subtree codes,
  rANS bitmap padding, and integer `raw_bits`; readers ignore those unused high bits.

## Overview

The format has two containers that share one tree, one block payload layout and one set of bitmap
encodings:

```text
 Byte container, self-contained                   Integer codec, embedded in a host such as Vortex
 ┌──────────────────────────────────┐             ┌──────────────────────────────────────────────┐
 │ header (24 B, 8B aligned)        │             │ host metadata: tree bytes, features (u64),   │
 │ tree (+ optional segment trees)  │             │   block_shift, last_block_len                │
 │ pad 0..3 (to 4B alignment)       │             ├──────────────────────────────────────────────┤
 │ block offsets (u32 × (B + 1))    │             │ block_headers  (u32 words, B + 1 entries)    │
 │ block payloads (4B aligned)      │             │ tree_payload   (block payloads, back to back)│
 └──────────────────────────────────┘             │ raw_bits       (u64 words, Pow2-Bin low bits)│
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
| Byte container | Header bytes `16`–`19` (`u32`), which holds bits `0`–`31`; writers reject any feature above bit `31`, and readers validate with `FormatFeatures::from_bits_for_bytes`. |
| Integer codec | A `u64` field next to the tree bytes, owned by the host. Hosts must store the features the encoder reports and check them with `FormatFeatures::from_bits_for_int` before reading any buffer (rejecting byte-container-only bits such as `SEGMENT_TREES` bit `0`). |

See [Feature bits](EXAMPLES.md#feature-bits) in the examples.

## Tree

A tree serializes in pre-order. Each node starts with a one-byte opcode:

| Opcode | Node | Followed by |
| --- | --- | --- |
| `0x00` | Leaf | Symbol (1 byte) |
| `0x01` | Internal node | Left child, then right child |
| `0x02`–`0x08` | Flat subtree of depth `d = opcode` | `2^d` symbols, one byte each, in code order (`0..2^d`) |
| `0x0A` | Canonical lengths (root only) | 128 bytes, low nibble = length of symbol `2*i`, high nibble = length of `2*i+1`; zero means absent, valid nonzero lengths are `1..=11` |
| Others | Reserved | — |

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
- **Flat-subtree root of depth `d` (`0x02`–`0x08`)**: one `d`-bit code per value, packed LSB-first
  into `ceil(n * d / 8)` bytes using the hybrid flat layout below, followed by `0`–`3` zero pad
  bytes to a multiple of `4` bytes (`0` header overhead; at `d = 8` with symbols in byte order
  `0..=255`, the payload is the block itself padded to `4` bytes).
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
  `node_headers`, and writes `ceil(n * d / 8)` hybrid flat code bytes to `body`.
- **Internal node (`0x01`) with `n > 0` values**: represents an `n`-bit [bitmap](#bitmaps) where `0`
  routes a value to the left child and `1` routes it to the right child, preserving relative order
  (`n_right` ones go right; `n_left = n - n_right` zeros go left). Let `both_leaves` be true if and
  only if **both** children of this node in the tree are leaves (`0x00`).
  1. `marker: u8` in `node_headers` ([`BitmapMarker`]).
  2. **When `marker` is `0x01` (`AllZero`) or `0x02` (`AllOne`)**: nothing else is written to
     `node_headers` and nothing is written to `body`. For `AllZero` (`n_right = 0`, `n_left = n`),
     only the left child is visited (with `n` values); for `AllOne` (`n_right = n`, `n_left = 0`),
     only the right child is visited (with `n` values).
  3. **When `marker` is `0x05` (`RawQuad`)**: both children must be internal nodes. Read
     three `u16` counts `n1, n2, n3`, derive `n0 = n - n1 - n2 - n3`, and read two
     `ceil(n / 8)`-byte bitplanes. Classify each position as `2*plane0 + plane1`,
     then visit the four grandchildren in order with the matching counts. Counts
     must sum to `n`; unused high bitplane bits must be zero. There is no `n_right`.
  4. **When `marker` is `0x00` (`Raw`), `0x03` (`SparseOnes`), `0x04` (`SparseZeros`) or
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

Framing and validation:

- **Full-block decode checks** (performed when decoding an entire block):
  - The `0`–`3` pad bytes between `node_headers` and `body` (`2 + hdr_len .. b0`) must be `0`, and
    the walk must consume `node_headers` completely (`0` trailing header bytes).
  - After `body` (or after a flat root's packed codes), `0`–`3` zero bytes pad the block payload to
    a multiple of `4` bytes. Readers reject blocks with `4` or more trailing bytes.
  - Every visited node's marker, alignment padding, sparse index bounds/strict ordering, and rANS
    framing/terminal states are checked.
  - For every `!both_leaves` node whose bitmap is materialized, readers verify that its `1`-bit
    count in `0..n` equals `n_right`.
- **Path-local partial-walk checks** (`decode_symbol_at`, `prefix_weight_sum`,
  `evaluate_predicate`):
  - Partial walks validate `hdr_len`, header alignment pad (`2 + hdr_len .. b0`), and every node
    along the traversed path(s) (markers, `n_right`, alignment pads, sparse index bounds/strict
    ordering, and rANS framing/terminal states, plus `1`-bit count matching `n_right` when a
    `!both_leaves` bitmap is decoded).
  - Because each node's `body` byte length is determined by `(n, marker)` and its `node_headers`
    fields, a reader skipping a left subtree walks only that subtree's `node_headers` entries and
    advances its `body` cursor arithmetically without reading the skipped bitmaps (and therefore
    does not inspect skipped-subtree bitmap contents or trailing block pad bytes).

See [Block payload](EXAMPLES.md#block-payload) in the examples, including skipping a left subtree
and a flat subtree.

### Hybrid flat layout

For depth `2..=7`, encode all complete 512-value groups first, then all complete
128-value groups in the remainder, then the natural LSB-first tail of fewer than
128 values. A 512-value group has 64 lanes and a 128-value group has 16 lanes.
For either lane count `L`, code at local index `v` occupies bits
`(v / L) * depth .. (v / L + 1) * depth` in lane `v % L`. Byte column `j` of
lane `k` is stored at group byte offset `L*j + k`. Each group occupies
`L*depth` bytes. Codes that cross a byte boundary continue in the next column.
The natural tail starts on a byte boundary and its unused high bits are zero.
Depth 8 remains one byte per code. The byte count is always `ceil(n*depth/8)`.

The root `CanonicalNibbles` table reconstructs the canonical Huffman tree,
including eligible complete flat subtrees. Its blocks dispatch on that rebuilt
root in the same way as a preorder tree. The writer uses the compact table only
when its 129 bytes are strictly shorter than preorder serialization.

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
| `0x05` | RawQuad | `n1: u16, n2: u16, n3: u16`, with no `n_right` | Two `ceil(n / 8)` byte bitplanes, LSB-first; see the four-grandchild rule above |
| `0x03` | Sparse ones | `count: u16` if `both_leaves` (if `!both_leaves`, `count = n_right`, so no second `u16` is written); requires `1 <= count` and `count * 64 <= n` | `b & 1` (`0` or `1`) zero pad byte to 2-byte alignment, then `count` strictly ascending `u16` positions (`< n`) of the `1` bits |
| `0x04` | Sparse zeros | `count: u16` if `both_leaves` (if `!both_leaves`, `count = n - n_right`, so no second `u16` is written); requires `1 <= count` and `count * 64 <= n` | As `0x03`, listing the `0` bits |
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

The self-contained byte container starts with a fixed 24-byte header (`8`-byte aligned; every
integer field naturally aligned):

| Offset | Size | Field |
| --- | --- | --- |
| `0` | `4` | Magic `PVCO` (`50 56 43 4f`) |
| `4` | `1` | Version (`1`) |
| `5` | `1` | Reserved (`0`; readers reject non-zero) |
| `6` | `2` | `block_size: u16`, in `1..=32,768` |
| `8` | `8` | `len: u64`, total decoded byte length |
| `16` | `4` | `features: u32`, feature bits `0`–`31` |
| `20` | `2` | `tree_len: u16`, byte length of the serialized tree |
| `22` | `2` | Reserved (`0`; readers reject non-zero) |
| `24` | `tree_len` | Serialized [tree](#tree) |

With `SEGMENT_TREES` set, the [segment-tree section](#segment-trees) follows the tree.

What follows the tree depends on `len`:

- **When `len == 0`**: `SEGMENT_TREES` must not be set (readers reject `len == 0` with
  `SEGMENT_TREES`), and nothing follows the tree; the container always ends at byte `24 + tree_len`
  (writers emit tree `00 00`, producing a 26-byte container).
- **When `len > 0`**: let `B = ceil(len / block_size)` be the block count, and let
  `n_b = min(block_size, len - b * block_size)` be block `b`'s decoded byte length (`0 <= b < B`).
  - **Offsets alignment pad** (`0`–`3` zero bytes): pads the end of the tree / segment-tree section
    to a multiple of `4` bytes from offset `0` of the container (readers reject non-zero pad bytes).
    Because `block_offsets` is `4 * (B + 1)` bytes and every block payload is a multiple of `4`
    bytes, `block_offsets`, `payload`, every block start, and every 4-byte-aligned rANS state table
    inside `body` are aligned to a multiple of `4` bytes relative to the start of the container.
  - **Block offsets** (`4 * (B + 1)` bytes): `B + 1` `u32` entries `e_0, e_1, ..., e_B`. Entry `e_0`
    must be `0`. For `i >= 1`, bits `0`–`30` (`off_i = e_i & 0x7FFF_FFFF`) hold a non-decreasing
    byte offset into `payload` (`< 2 GiB`, a multiple of `4`, with `off_B == payload.len()`), and
    bit `31` (`raw_b = (e_{b + 1} & 0x8000_0000) != 0`) flags whether block `b` is stored raw.
  - **Payloads**: `B` back-to-back block slices `payload[off_b..off_{b + 1}]`:
    - When `raw_b` is `false`: a compressed [block payload](#block-payload) decoding `n_b` bytes.
    - When `raw_b` is `true` (**raw block bypass**): `off_{b + 1} - off_b` must equal
      `(n_b + 3) & !3`, holding the `n_b` uncompressed bytes verbatim followed by `(4 - (n_b & 3)) & 3`
      zero pad bytes (`0` per-block header bytes; writers emit a raw block whenever the 4-byte-aligned
      compressed block is at least `raw_padded - (raw_padded >> 6)` bytes).

See [Byte container](EXAMPLES.md#byte-container) in the examples for complete containers (including
raw block bypass and compressed wavelet blocks).

### Segment trees

With `SEGMENT_TREES` set, the first tree is followed by:

| Size | Field |
| --- | --- |
| `2` | Number of extra trees `k`, at least `1` |
| `k` × (`2` + length) | Each extra tree as a `u16` length and its bytes |
| `2` × `B` | `u16` tree index of each block, where `0` is the first tree and `1..=k` the extra trees |

A reader rejects an index above `k`. Without the bit, every block uses the first tree.

The encoder splits the input into segments of `segment_blocks` blocks (default `4`, which is
128 KiB at the default block size, as in `pivco-huffman`). Each segment keeps the tree in force,
goes back to the first tree, or gets a tree of its own, whichever codes it in the fewest bits,
counting a new tree's bytes and a fixed 128-byte switching margin. The costs come from code
lengths. Inputs of one segment or less never set the bit, so their bytes are the same as before
the feature existed.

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

## Format impact of this x86 integration

The byte container uses develop's 24-byte header, version 1 and aligned payloads.
This branch also retains three extensions: the root `CanonicalNibbles` opcode
`0x0A`, the `RawQuad` bitmap marker `0x05`, and hybrid vertical flat payloads.
Their fields, validation and bit order are specified above. Older readers that
lack these extensions cannot be assumed to read this branch's output. The
version 1 and its feature word do not distinguish natural and hybrid flat layouts.
This integration therefore requires a coordinated writer/reader update. Writer
policies also differ: PH/PHA use Fast joint effort, the default segment target
is 128 KiB, and near-break-even blocks may be stored raw. The upstream
`sampled_histograms` option is preserved and defaults to false.

The byte Shallow D0–D3/TreeCache and integer joint-effort/cached-tree APIs use
these existing layouts. Cached PH header
lengths, triangular DP scratch, radix Huffman construction, bucket sorting,
SIMD merging, rank partitioning and integer staging add no format fields.
The grouped Flat8 shortcut may choose an existing identity Flat8 tree for a
wide alphabet with unused symbols. It requires the complete byte symbol bound,
a modeled bit/time budget and non-Exact effort when symbols are missing.
Exact effort preserves missing-symbol restrictions. Eight natural files in
four modes retain identical streams in the controlled shortcut comparison;
near-uniform synthetic streams have equal sizes but may have different tree
metadata. These observations do not imply byte equality with develop.

Integer modal staging counts and validates every input value. Four distributed
sample windows choose an implementation only; they do not supply the stored
histogram. The temporary N-byte symbol cache affects heap use, not serialization.
The native mask-register implementation reads complete 128/256/512-byte groups,
uses bounded scalar tails, and preserves raw-word order. Signed, nullable and
custom conversion fallbacks retain validation. SIMD predicates preserve packed
LSB-first output and zero unused tail bits.

Point queries and predicates use the same validated tree and bitmap layouts as
full decode. Canonical and unused-tree parsing validates depth, unique symbols,
complete consumption and padding. SIMD decoder capacity windows and initialized
workspace slack are private allocation details. The portable and NEON paths
support the retained layouts; AArch64 was cross-compiled, not timed on this host.
