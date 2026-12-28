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
- **Bit-packed streams** (bitmaps and flat-subtree codes) are **LSB-first**:
  bit `b` of a byte slice is `(bytes[b / 8] >> (b % 8)) & 1`. Multi-bit fields pack their first
  field into the lowest bits of byte `0`; a field that crosses a byte boundary places its low bits
  in the remaining high bits of the current byte and continues at bit `0` of the next. Writers zero
  unused high bits in the final byte of raw bitmaps, flat-subtree codes, and rANS bitmap padding;
  readers ignore those unused high bits. Within a [vertical tile](#flat-code-layouts) this bit
  order applies independently to each lane.

## Overview

A host can store three independent byte buffers alongside the decoded length, block size,
trees and optional block tree indices. The buffers are the [directory](#block-directory),
node headers and block bodies. The host chooses their addresses, alignment and physical
order. A reader can borrow them directly with `BytesView::try_new`.

The standalone container serializes those same buffers in the following order.

```text
 Byte container, format version 1
 ┌──────────────────────────────────┐
 │ container header (24 bytes)      │
 │ tree (+ optional segment trees)  │
 ├──────────────────────────────────┤
 │ for nonempty input only          │
 │   zero pad to 4-byte alignment   │
 │   B + 1 pairs of u32 offsets     │
 │   bodies, each 4-byte aligned    │ ← payload starts here
 │   node headers for all blocks    │
 └──────────────────────────────────┘
```

[`EXAMPLES.md`](EXAMPLES.md) walks through the format with real encoder output. This document is
the specification, and the examples illustrate it. [`FORMAT-OVERVIEW.md`](FORMAT-OVERVIEW.md) draws
how the parts nest on one page.

Every value in this document belongs to [format version](#format-versions) 1. While the format
is unstable, the layout can change without a change to the version.
Every nonempty container uses the [block directory](#block-directory) to locate
each block’s two spans.

## Extension rules

Once the format is frozen, extensions follow these rules.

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
   feature stays readable by every older reader, and records the oldest
   [format version](#format-versions) that reads it.
5. **New data can need a new reader. Old data never does.** Every reader decodes everything that
   older writers produced.

### Where a change goes

| Change | Mechanism | Old reader on new data |
| --- | --- | --- |
| New tree node kind | New tree opcode | Rejects: unknown opcode |
| New bitmap codec | New bitmap marker | Rejects: unknown marker |
| Different rANS lanes or tables | New rANS variant | Rejects: unknown variant |
| Anything an old reader would misread, such as a header stride, a new payload section or a changed layout under an existing opcode | New feature bit | Rejects: unsupported feature |
| New tree construction strategy (`PivcoTreeMode`) | None; the writer chooses it | Reads it |

Every new opcode, marker, rANS variant or feature bit belongs to the next
[format version](#format-versions), together with the other values assigned in the same release.

Do not assign ranges to features that are not designed yet. Reserve the next value only when its
encoding is specified.

## Format versions

A format version names the set of values a stream may use. Each version adds tree opcodes,
bitmap markers or feature bits to the one before it and never changes an existing value, so a
reader of version `N` decodes every stream of versions `1` to `N`. Version `1` is the only
version, and it contains every value in this document. The crate's major version is intended
to track the newest version it writes.

The crate lists the values each version adds in `FormatVersion::tree_opcodes`,
`FormatVersion::bitmap_markers` and the feature bits' versions ([`src/format.rs`](src/format.rs)).
A test fails if a parser accepts a value that no version lists.

A stream needs the newest version among the values it uses. Writers take a target version
([`ByteOptions::with_version`](src/bytes.rs), default the newest) and fail rather than
write a value newer than the target.

- A byte container stores the version its contents need in header byte `4`. Readers reject a
  version they do not know, a feature bit newer than the stored version, and a tree whose
  opcodes are newer than the stored version.
- A host that stores independent buffers, such as a columnar array, records the version
  itself, for example in its encoding’s identifier. It accepts a stream only if
  [`BytesView::version`](src/bytes.rs) is at most that version. Versions are ordered, oldest
  first.

Readers check tree opcodes and feature bits against the version once per stream. Version `1`
assigns every bitmap marker, so decoders do not check marker versions. A later version that
assigns a marker must also make decoders check it against the stream's version.

| Version | Adds |
| --- | --- |
| `1` | Every tree opcode, bitmap marker and feature bit in this document |

[Golden files](tests/golden/README.md) cover every value each version assigns. While the format
is unstable they are regenerated with deliberate format changes. Once a version is frozen they
never change, and every reader must decode them for as long as it reads that version.

## Feature bits

The container stores [`FormatFeatures`](src/format.rs) as a little-endian `u32` in bytes
`16..20`. Bit `0` is `SEGMENT_TREES`. Set it when the [segment-tree section](#segment-trees)
is present. All other bits are reserved. Readers reject unknown bits.

See [Feature bits](EXAMPLES.md#feature-bits) in the examples.

## Tree

A tree serializes in pre-order. Each node starts with a one-byte opcode:

| Opcode | Node | Followed by |
| --- | --- | --- |
| `0x00` | Leaf | Symbol (1 byte) |
| `0x01` | Internal node | Left child, then right child |
| `0x02`–`0x08` | Flat subtree of depth `d = opcode` | `2^d` symbols, one byte each, in code order (`0..2^d`) |
| `0x12`–`0x17` | Vertical flat subtree of depth `d = opcode - 0x10` | Same symbol table as the horizontal flat subtree |
| Others | Reserved | — |

Validity rules:

- **Maximum depth is `11`.** The root has depth `0`. An internal node at depth `t` must satisfy
  `t < 11` and places its children at depth `t + 1`. A flat subtree of depth `d` at depth `t` must
  satisfy `t + d <= 11`.
- **Unique symbols.** Every symbol in `0..=255` appears at most once in the tree.
- **No trailing bytes.** The serialized root must consume the entire tree byte slice.
- **Single-symbol and empty streams.** A single-leaf tree (`00 <sym>`) describes a stream with at
  most one distinct symbol, and its blocks have empty payloads. An empty stream uses the tree
  `00 00`.

See [Tree](EXAMPLES.md#tree) in the examples.

### Flat code layouts

Vertical packing gives all 64 consecutive codes in a row the same bit offset within their
lanes. A SIMD decoder can use uniform shifts even when the row spans two bytes per lane.
See the [worked comparison](EXAMPLES.md#vertical-flat-subtree).

The opcode of each flat node chooses the layout of its codes in every compressed block using
that tree. Horizontal and vertical nodes can coexist. Both layouts use exactly `ceil(n * d / 8)`
bytes for the `n` values reaching the node, in addition to any block padding. Neither adds a node
header. The symbol table and code assignments are identical. Pivco chooses the layout when
fitting a tree. Reusing a serialized tree preserves each node’s layout. Older readers reject
vertical opcodes when loading the tree.

The writer keeps flat roots horizontal to map and pack symbols in one pass. For each
flat child at depth 3–7, it uses the histogram to estimate how many values reach that
child per block. It chooses vertical packing when both the total count and the projected
count per block cover at least four complete tiles. This gives the SIMD loop several
tiles to amortize setup. Four tiles require 512 values at depth 4, 1,024 at depth 6,
and 2,048 at depths 3, 5 and 7.

Two-bit children stay horizontal to preserve the NEON decoder's paired symbol lookup.
For blocks of at least 16 KiB where both root children are non-leaves, a four-bit left
child stays horizontal. This lets the AVX-512 decoder merge its packed nibbles directly
at the root. Readers always follow the opcode.

- **Horizontal** (`0x02`–`0x08`). Code `i` starts at bit `i * d`, LSB-first.
- **Vertical** (`0x12`–`0x17`). Starting at the first value of this node in each block, divide
  the codes into complete tiles of `64 * R` values, where `R = 8 / gcd(8, d)`. Pack the remaining
  values horizontally starting at the next byte. Tiles never cross nodes or blocks.

| Depth | Rows per tile | Values per tile | Bytes per tile |
| --- | ---: | ---: | ---: |
| 2 | 4 | 256 | 64 |
| 3 | 8 | 512 | 192 |
| 4 | 2 | 128 | 64 |
| 5 | 8 | 512 | 320 |
| 6 | 4 | 256 | 192 |
| 7 | 8 | 512 | 448 |

Each tile has 64 lanes regardless of CPU. Lane `l` packs codes `l, l + 64, l + 128, ...`
LSB-first. Store byte 0 of every lane in order, then byte 1 of every lane, and so on.
Precisely, for bit `j` of code `i` within the tile (both zero-based), let
`p = floor(i / 64) * d + j`. Store it in bit `p mod 8` of byte
`64 * floor(p / 8) + (i mod 64)` relative to the tile start. See the
[three-bit example](EXAMPLES.md#vertical-flat-subtree).

## Block payload

Each block has two byte spans. The [directory](#block-directory) gives their boundaries.
The encoder appends active nodes’ metadata to `node_headers` without padding and appends
bitmap data and flat codes to `body`. Each body ends with the minimum number of zero
bytes needed to make its length a multiple of four. Header spans can start at any byte.

For a compressed block of `n > 0` values, the root determines both spans.

| Root | Node headers | Body before trailing padding |
| --- | --- | --- |
| Leaf (`0x00`) | Empty | Empty |
| Flat subtree (`0x02`–`0x08` or `0x12`–`0x17`) | Empty | `ceil(n * d / 8)` bytes in the [node’s layout](#flat-code-layouts) |
| Internal node (`0x01`) | Markers, counts and lengths in pre-order | Bitmaps and flat codes in the same order |

Inside an internal-root block, the tree is walked in pre-order. Any node receiving `0` values writes
nothing to `node_headers` and nothing to `body`:

- **Leaf (`0x00`)**: writes nothing to `node_headers` and nothing to `body`.
- **Flat subtree of depth `d` with `n > 0` values**: writes nothing to
  `node_headers`, and writes `ceil(n * d / 8)` code bytes in the [node’s layout](#flat-code-layouts) to `body` (unused high
  bits of the last byte `0`).
- **Internal node (`0x01`) with `n > 0` values**: represents an `n`-bit [bitmap](#bitmaps) where `0`
  routes a value to the left child and `1` routes it to the right child, preserving relative order
  (`n_right` ones go right; `n_left = n - n_right` zeros go left). Let `both_leaves` be true if and
  only if **both** children of this node in the tree are leaves (`0x00`).
  1. `marker: u8` in `node_headers` ([`BitmapMarker`]).
  2. **When `marker` is `0x01` (`AllZero`) or `0x02` (`AllOne`)**: nothing else is written to
     `node_headers` and nothing is written to `body`. For `AllZero` (`n_right = 0`, `n_left = n`),
     only the left child is visited (with `n` values); for `AllOne` (`n_right = n`, `n_left = 0`),
     only the right child is visited (with `n` values).
  3. **When `marker` is `0x00` (`Raw`), `0x03` (`SparseOnes`), `0x04` (`SparseZeros`),
     `0x05`–`0x07` (`Masked*`) or `0x80`–`0xFF` (`Rans`)**:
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
  - The walk must consume all of `node_headers`.
  - Only `0`–`3` zero bytes may remain at the end of the body after decoding its contents.
  - Every visited node's marker, alignment padding, sparse index bounds/strict ordering, masked
    bitmap counts and rANS framing/terminal states are checked.
  - For every `!both_leaves` node whose bitmap is materialized, readers verify that its `1`-bit
    count in `0..n` equals `n_right`.
- **Path-local partial-walk checks** (`decode_symbol_at`, `evaluate_predicate`):
  - Partial walks validate the nodes along the traversed paths, including markers, counts,
    alignment pads and the framing of decoded bitmaps.
  - Because each node's `body` byte length is determined by `(n, marker)` and its `node_headers`
    fields, a reader skipping a left subtree walks only that subtree's `node_headers` entries and
    advances its `body` cursor arithmetically without reading the skipped bitmaps (and therefore
    does not inspect skipped-subtree bitmap contents or trailing block pad bytes).

See [Block payload](EXAMPLES.md#block-payload) in the examples, including skipping a left subtree
and a flat subtree.

## Bitmaps

The offset `b` of a bitmap is measured from the start of its block’s body. Each body starts
on a four-byte boundary, so alignment relative to the body also aligns the bitmap within
the container. Readers accept any valid bitmap encoding.

Each internal node of `n > 0` bits writes `marker: u8` in `node_headers` (with `both_leaves` true
iff both tree children are `0x00`):

| Marker | Encoding | In `node_headers` (after `marker` and, if `!both_leaves`, `n_right: u16`) | In `body` (at body offset `b`) |
| --- | --- | --- | --- |
| `0x00` | Raw | Nothing | `ceil(n / 8)` bytes, LSB-first (unused high bits of the last byte `0`) |
| `0x01` | All zero | Nothing (`n_right` omitted; `n_right = 0`) | Nothing |
| `0x02` | All one | Nothing (`n_right` omitted; `n_right = n`) | Nothing |
| `0x03` | Sparse ones | `count: u16` if `both_leaves` (if `!both_leaves`, `count = n_right`, so no second `u16` is written); requires `1 <= count` and `count * 64 <= n` | `b & 1` (`0` or `1`) zero pad byte to 2-byte alignment, then `count` strictly ascending `u16` positions (`< n`) of the `1` bits |
| `0x04` | Sparse zeros | `count: u16` if `both_leaves` (if `!both_leaves`, `count = n - n_right`, so no second `u16` is written); requires `1 <= count` and `count * 64 <= n` | As `0x03`, listing the `0` bits |
| `0x05` | Masked zeros | `count: u16` | A mask and `count` bytes (see [below](#masked-bitmaps)); the other bitmap bytes are `0x00` |
| `0x06` | Masked ones | `count: u16` | As `0x05`; the other bitmap bytes are `0xFF` |
| `0x07` | Masked repeat | `count: u16` | As `0x05`; each other bitmap byte equals the one before it, or `0x00` for the first |
| `0x80`–`0xFF` | rANS | `coded_len: u16` (`>= 128` and even) | `(4 - (b & 3)) & 3` (`0`–`3`) zero pad bytes to 4-byte alignment, then `coded_len` bytes (see below) |
| Others | Reserved | — | — |

### Masked bitmaps

A masked bitmap stores only some of the `B = ceil(n / 8)` bytes of the raw bitmap. The body holds,
with no alignment padding:

```text
 ┌────────────────────────────┬────────────────────────────┐
 │ mask: ceil(B / 8) bytes    │ stored bytes: count bytes  │
 └────────────────────────────┴────────────────────────────┘
```

Bit `i` of `mask` (LSB-first) is `1` if bitmap byte `i` is the next stored byte. The marker gives
the value of every other byte: `0x00` (`0x05`), `0xFF` (`0x06`), or the value of bitmap byte
`i - 1`, taking byte `-1` as `0x00` (`0x07`). Any unused high bits of bitmap byte `B - 1` are then
cleared to `0`. Readers reject a bitmap unless `count <= B`, the mask has exactly `count` ones, and
the unused high bits of its last byte are `0`.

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
multiple of `4`). `coded_len` is the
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

See [Bitmaps](EXAMPLES.md#bitmaps) in the examples for constant, sparse, masked and rANS bitmaps.

## Byte container

The self-contained byte container starts with a fixed 24-byte header (`8`-byte aligned; every
integer field naturally aligned):

| Offset | Size | Field |
| --- | --- | --- |
| `0` | `4` | Magic `PVCO` (`50 56 43 4f`) |
| `4` | `1` | [Format version](#format-versions) the stream needs (`1`) |
| `5` | `1` | Reserved (`0`; readers reject non-zero) |
| `6` | `2` | `block_size: u16`, in `1..=32,768` |
| `8` | `8` | `len: u64`, total decoded byte length |
| `16` | `4` | `features: u32`, feature bits `0`–`31` |
| `20` | `2` | `tree_len: u16`, byte length of the serialized tree |
| `22` | `2` | Reserved (`0`; readers reject non-zero) |
| `24` | `tree_len` | Serialized [tree](#tree) |

An empty stream has `len = 0`, no feature bits and nothing after the tree. The default encoder
emits the tree `00 00`, producing a 26-byte container. An explicit tree is preserved.

For nonempty input, let `B = ceil(len / block_size)`. Block `b` decodes to
`n_b = min(block_size, len - b * block_size)` bytes for `0 <= b < B`. With `SEGMENT_TREES`
set, the [segment-tree section](#segment-trees) follows the first tree. Then `0`–`3` zero bytes
align the block directory to a multiple of four from the start of the container.

### Block directory

The directory holds `B + 1` pairs of little-endian `u32` words. Each offset counts bytes
from the start of **its own buffer**. The first pair of a complete stream is `(0, 0)`.

```text
directory    (h_0, e_0)   (h_1, e_1)   ...   (h_B, e_B)
headers      [headers_0][headers_1]    ...   [headers_(B-1)]
bodies       [body_0   ][body_1   ]    ...   [body_(B-1)   ]
```

- The header offset is `h_i`. Block `b` uses `headers[h_b..h_(b+1)]` without padding.
  Raw blocks, leaf roots and flat roots have empty header spans.
- The body offset is `off_i = e_i & 0x7FFF_FFFF`. Bit 31 of `e_(b+1)` flags block `b` as raw.
  Block `b` uses `bodies[off_b..off_(b+1)]`, including trailing padding. Body offsets are
  multiples of four, independent of the alignment of the buffer address.
- Both offset sequences are nondecreasing. The sentinel gives both lengths, with
  `h_B + off_B < 2 GiB`. A borrowed slice can keep the original buffers and just slice
  the directory and any block tree indices, retaining nonzero initial offsets.

In a standalone container, the `8 * (B + 1)` directory bytes are followed by `off_B`
bytes of bodies and `h_B` bytes of headers. The encoder writes bodies directly to their
final positions and appends the headers once. The directory needs no offset adjustment.

A compressed block uses the [block payload](#block-payload) rules. A **raw block** stores
the `n_b` original bytes followed by zero padding to exactly `(n_b + 3) & !3` bytes.
The writer chooses raw whenever the padded compressed body length plus the actual number
of node header bytes is at least the padded raw length.

See [Byte container](EXAMPLES.md#byte-container) for complete examples.

### Segment trees

With `SEGMENT_TREES` set, the first tree is followed by:

| Size | Field |
| --- | --- |
| `2` | Number of extra trees `k`, at least `1` |
| `k` × (`2` + length) | Each extra tree as a `u16` length and its bytes |
| `2` × `B` | `u16` tree index of each block, where `0` is the first tree and `1..=k` the extra trees |

A reader rejects an index above `k`. Without the bit, every block uses the first tree.

The encoder groups `segment_blocks` blocks per segment (default `4`, or `8` on
Apple Silicon, where blocks default to 16 KiB). Each segment keeps the
current tree, goes back to the first tree, or gets a tree of its own, whichever codes it in the fewest bits,
counting a new tree's bytes and a fixed 128-byte switching margin. The costs come from code
lengths. Inputs of one segment or less never set the bit.
