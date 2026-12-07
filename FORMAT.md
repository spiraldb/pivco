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
  into `ceil(n * d / 8)` bytes (unused high bits of the last byte `0`), followed by `0`–`3` zero pad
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
  `node_headers`, and writes `ceil(n * d / 8)` LSB-first packed code bytes to `body` (unused high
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
      compressed block would not be strictly smaller than the 4-byte-aligned raw block).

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

## Format impact of the x86 optimization work

The new AVX2/AVX-512 kernels preserve the layouts specified above. The byte header remains
18 bytes with version 1; features, offsets, bitmap markers, rANS lane order, table selection,
and padding keep their existing meanings. The D=7 AVX2 packer also writes the same natural
tail bits as the scalar packer. The 24-byte aligned container proposed in PR #92 was measured
as a separate version and has not been adopted.
The SIMD framing copy produces the same bytes as `copy_within`, including existing header
alignment and tail padding; all 168 streams match the preceding candidate.

The guarded sparse partition loops and comparison-mask unseen scan also preserve all 168
streams, including occurrence counts when the unseen scan stops early. Their sampling only
selects a kernel implementation; it does not change tree planning or stored data.

The subsequent BMI2/AVX2 three-leaf merge and AVX-512 register DP also introduce no layout
change. The DP preserves scalar arithmetic order and strict tie-breaking, so it selects the
same tree; the wider merge changes only reconstruction. Initializing previously unused DP
stride padding affects only private scratch memory. All 168 streams still match the preceding
candidate.

Raw blocks now skip construction of their tree's private decode tables. All metadata is still
validated: trees used only by raw blocks, and unused segmented-tree entries, pass a bounded
preorder validator with the same depth, opcode, symbol-uniqueness and complete-input checks.
Canonical nibble tables retain the existing parser. This changes neither stored bytes nor
valid-stream interpretation. Oversized flat subtrees now return an error before copying past
the 256-symbol rank table; previously malformed metadata could panic there.

The exact alphabetic planner's subsequent bounds-check optimization changes only private
upper-triangle scratch access. Its split search and tie-breaking remain identical. All 168
writer outputs, plus 2,208 varied serialized histogram trees, match the preceding implementation.

The row-only exact alphabetic DP and its rolling neighbor bounds also preserve tree decisions
and stored bytes. Reusing the spare cost buffer for the final transpose changes private
scratch layout only; the same 2,208 serialized histogram trees pass normally and under ASAN. The
subsequent eight-/sixteen-lane u32 solver also preserves exact split order, tie-breaking,
serialized trees, and all 168 byte-stream sizes and hashes; it changes no format fields. The
masked-candidate extension and p16 partition tables also preserve every measured stream and
serialized tree. They change only how existing splits and stable rank partitions are computed.
The near-capacity alphabetic slot solver and full-capacity complete-tree shortcut also keep
all 2,208 measured serialized trees and all 168 byte streams unchanged. They introduce no
fields, markers, padding, version change, or new interpretation of existing bytes.
The AVX2 small-vector sparse scatter decoder also preserves every writer output; it executes
an existing validated sparse representation directly instead of materializing a dense bitmap.

The single-lambda tree-planning change can write a different legal tree, bitmap representation,
and compressed size. It introduces no new byte interpretation.

OP planning also includes metadata cost when deciding whether to add a tree for a wide,
non-majority segment, and compares against raw-block fallback. Its unconstrained alphabetic
solver uses Garsia-Wachs above 16 symbols. With flat nodes enabled, the byte writer may try a
bounded interval/depth search before the exact height-limited DP. A candidate must fit the
depth limit and cost at most 2% more raw histogram bits than the unconstrained optimum, which
is a lower bound on the height-limited optimum. This bounds modeled bits, not final container
size. Search work and hash probes are capped; failure falls back to the exact builder. Public
histogram constructors retain their exact optimum.

The current writer allowance is 2%, increased from 0.5% after comparing actual output sizes
and encode/decode timings. It changes legal tree and bitmap choices, not their wire meaning.
In the 168-case audit (inputs capped at 512 KiB), ten streams differ from the preceding
writer and maximum growth is 0.3353%; maximum measured growth since goal-start is 0.6059%.
This is measured corpus behavior rather than a universal final-container-size guarantee.

The later histogram-scratch and four-symbol mixed-run sampling changes add no wire fields,
markers, padding, version or interpretation. All 168 audited streams remain byte-identical
to the preceding writer. Sampling can still select different legal trees on other inputs;
this corpus result is not a universal byte-for-byte output guarantee.

The leaf-first root encoder is an execution change: it derives the same bitmap by comparing
with the root leaf symbol, preserves the other child's byte order and maps that child to the
same ranks. Tree choices and wire interpretation are unchanged. All 168 corpus streams and
4,200 independent flat-child payload comparisons match their preceding/generic encoders.

Aligned bitmap expansion, direct AVX2 child-prefix shuffles and empty-mask rANS skipping
change execution only. This iteration preserves all 168 preceding encoded streams exactly
and introduces no fields, markers, padding, version or wire-interpretation changes.

SIMD sample-probe classification and repeated-word histogram aggregation preserve the same
probe guard, sample counts, rounding and resulting trees. All 168 preceding encoded streams
remain byte-identical; this iteration has no size or wire-interpretation change.

Later reduced-sample experiments are not retained. Although all 168 ordinary corpus streams
matched, a quarter-sized narrow-alphabet sample increased PH size by up to 86.5% on changing
frequency distributions. The writer keeps the full original stratified sample. Those
experiments add no retained fields, markers, padding, version or writer-policy changes.

Exact zero/one histogram counting and 64-byte AVX2 leaf compaction add no fields, markers,
padding, version or wire-interpretation changes. The boolean fast path validates every byte
before using exact frequencies; other inputs keep the original sampling policy. Parent
bitmaps, compacted child order and counts are preserved. All 168 ordinary corpus streams and
288 additional zero/one fixtures match the preceding writer exactly on both x86 tiers, and
36 changing-distribution checks show zero size growth. These checks do not imply universal
byte identity with develop or with the goal-start writer.

The later arbitrary-constant histogram shortcut also adds no wire fields, markers, padding,
version or interpretation. It validates every byte before setting the exact sole-symbol
count. All 168 corpus streams and 720 constant/boolean fixtures match the preceding writer
byte for byte; the 36 changing-distribution checks show zero size growth. Exact constant
counts skip the sampling overfit margin, so writer tree choices may differ on other inputs
near a planning threshold. Such trees use the existing layout and remain readable by the
preceding implementation.

Inlining cached CPU feature checks and separating cold initialization change execution only.
All 168 ordinary corpus streams and 720 constant/boolean fixtures match the preceding writer
exactly, and 72 narrow/wide frequency-change checks show zero size growth. No fields, markers,
padding, version, writer tree policy or wire interpretation change.

Broadening the exact alphabetic slot DP and adding contiguous SIMD transitions changes only
the planning algorithm. The writer cost allowance is unchanged. All 168 ordinary streams,
720 constant/boolean fixtures and 10,800 varied histogram trees match the preceding bytes;
72 changing-distribution size checks show zero growth. No format fields, markers, padding,
version or interpretation change.

Paired RawQuad decoder groups and the shorter x86 symbol-workspace guard change execution
and allocation only. Predicates retain their separate two-buffer requirement. All 168 ordinary
streams and 720 constant/boolean fixtures match the preceding bytes; 72 distribution-change
checks show zero growth. The RawQuad marker and bitmap layout keep their existing meaning.

RawQuad bitplane marginal counts and separate AVX2 merge specializations change decoder execution only. The four exact counts are recovered before the bounded tail and still checked against the header. All 168 ordinary streams and 720 stress buffers match the previous bytes; there are no new fields, markers, padding, tree choices or sizes in this phase.

Two-vector RawQuad merge specialization changes execution only. Active cursors and one bitplane total recover all four exact counts; the original bounded tail and header-count checks remain. All 168 ordinary streams and 720 stress buffers match the preceding bytes. The tested three/four-vector writer policies are rejected and add no retained format or allocation changes.

Explicit AVX2 packed-bitmap copy/XOR and batched boolean comparison packing change
predicate execution only. The encoder and writer policy are unchanged. All 168 ordinary
streams and 720 constant/boolean stress buffers match the preceding bytes exactly; all 300
serialized public-constructor trees per tier also match. No fields, markers, padding, version,
interpretation or size changes are introduced. PGO and wider-copy experiments remain disabled.

The single-group AVX2 rank compactor changes encoder execution only. Stable left/right
byte order, bitmap bits, sparse-output shortcuts and bounded tails retain their meanings.
All 168 ordinary streams and 720 constant/boolean stress buffers match the preceding bytes;
all 300 serialized public-constructor trees per tier also match. No fields, markers, padding,
version, writer policy, allocation or size changes are introduced by this phase.

The binary-merge-fusion and isolated four-stream SIMD reader experiments are rejected.
All fourteen models reproduce the retained writer's sizes and hashes in all 168 ordinary
cases per ISA tier. No production source, writer policy, allocation, field, marker, padding,
version, interpretation or encoded-size change from this investigation is retained.

Table-free AVX2 merge controls and larger byte-block experiments are rejected. The private
larger-block prototypes extend the existing `u16 block_size` range to 65,535 and keep all
field widths; older readers reject values above 32,768. That extension and all larger-default
writer policies are not retained. The production maximum/default remain 32,768 on x86,
and this investigation adds no production format or encoded-size changes.

Word/carry and SIMD appends of packed predicate bits change execution only. LSB-first bit
order, inversion, exact output length and zeroed unused tail bits retain their meanings.
All 168 ordinary compressed streams and 720 constant/boolean stress streams match the
preceding writer byte for byte; all 300 serialized public-constructor trees per tier match.
No fields, markers, padding, version, writer policy, allocation, interpretation or encoded
size changes are introduced. Existing byte block-size limits remain unchanged.

General bitmap population counts may use AVX2 nibble lookups and SAD from 512 logical bits,
with native AVX-512 population counts still preferred. This changes execution only: counts
exclude unused high tail bits, and no writer policy, wire field, marker or padding changes.

Trusted ascending-symbol trees can partition original symbols instead of globally mapped
ranks. Each pivot becomes `rank_to_sym[pivot_rank]`, preserving every binary and RawQuad
classification. A contiguous Flat span uses `symbol - first_symbol`, exactly equal to
`rank - base_rank`; gapped Flat spans retain the original LUT mapping. This changes execution
only: tree fitting, writer decisions, fields, markers, padding and encoded lengths are
unchanged. The AVX2 path may grow reusable bitmap scratch from `2 * ceil(n / 8)` to `n`
bytes for local Flat mapping, at most 24 KiB more at the existing 32,768-byte block maximum.
Native VBMI/VBMI2 mapping retains its existing path.

RawQuad writer specializations recover exact quadrant counts from active output cursors and
one or two bitplane totals. AVX2 classifies 32 symbols at once and uses stable eight-byte
compaction; native AVX-512 uses byte compression and bounded masked tails. This changes
execution only. All 1,056 tested ordinary/stress buffers match the preceding writer byte
for byte, and 72 distribution-change guards show zero growth. No fields, markers, padding,
version, writer policy, allocation policy or encoded-size changes are introduced.

Native two-way merging can bound a run from remaining physical source capacities and
remaining output, retaining the existing 128-output batches and clamped fallback. Three-leaf
child-bit extraction can use a guarded nine-byte word and branch-free shift. Both changes
affect execution only. All 1,056 ordinary/stress buffers match the preceding writer byte
for byte, and 72 distribution-change guards show zero growth. No fields, markers, padding,
version, writer policy, allocation policy or encoded-size changes are introduced.

Native 512-value flat decoding may repeat small symbol tables and use implicit
VPERMB/VPERMI2B index truncation instead of full-code masks. Partial cross-byte masks,
128-value groups and horizontal tails remain unchanged. Exact source/output bounds remain. This is execution only: all 1,056 ordinary/stress buffers match the
preceding writer byte for byte, and 72 distribution-change guards show zero growth. No fields,
markers, padding, versions, writer policy or encoded-size changes are introduced.

The subsequent AVX-512BW merge and direct-symbol dyadic rANS studies retain no
implementation changes. The latter uses private diagnostic payloads and a modeled
136-byte per-block envelope; it is not a serialized PIVCO extension. Its frequency
tables come from existing tree code lengths, but feature negotiation, point access
and predicates for such a format were not implemented. Both studies are rejected
on measured decode performance, so they introduce no fields, markers, padding,
version, writer policy or encoded-size changes.
Independent-block dyadic rANS variants interleaving two, four or eight blocks are
also rejected. They preserve the same private diagnostic payload model and add no
production writer, reader, query path or format extension.
The subsequent canonical Huffman prefix experiments are also rejected. Their private
models divide a block into 8/16/32/64 contiguous substreams, derive reversed canonical
codes from existing code lengths, and model eight framing bytes, a two-byte bit length
per substream, and three or seven initialized padding bytes per substream, rounded to
four bytes overall. These are different experimental payload layouts, not implemented
PIVCO extensions. No serializer, feature negotiation, production reader, point access or
predicate support is added, and no production format field or policy changes follow.
The full-block AVX2 count-prefix studies also retain no changes. Their 16-output
prefix arrays or 32-output prefixes plus byte half-counts are temporary decoder
scratch, not serialized fields. Both layouts and all tested schedules lose to the
retained decoder. They add no production marker, padding, version or writer policy.

Four-group AVX2 rank partitioning loads 128 input ranks before writing either child,
then emits the existing 32-rank masks and stable child streams in their original order.
It changes execution only: ordinary and whole-file corpus sizes and hashes match the
preceding writer. It adds no field, marker, padding, version or writer policy, and
does not change the required input/output slack or encoded size.

Native AVX-512 may fuse trusted symbol-to-rank lookup with a binary root partition.
Every root whose tree shape could select `RawQuad` keeps the preceding writer path.
The fused path emits the same bitmap and stable rank streams and uses the existing
64-byte output slack. Helper placement within Rust modules changes no data layout on
the wire. All tested ordinary and whole-file sizes/hashes remain identical; no field,
feature bit, marker, padding, version, writer policy or encoded-size change is added.

Trusted three-symbol leaf chains may form both binary bitmaps directly from source
bytes. AVX2 or AVX-512BW equality masks build the root bitmap; BMI2 PEXT packs the
child bitmap in its existing stable order. The existing bitmap writer makes every
PHA, marker, header and padding decision. The path avoids rank and child-byte
partition scratch but retains both serialized binary nodes. It adds no field,
feature bit, marker, padding, version, writer policy or encoded-size change.

The experimental weighted-bit-budget flattening policies are rejected. Although they add no
new opcode, aliased wide sample frequencies cause up to 251.6% container growth. None of those
writer-policy changes is retained. The separate PGO/Thin-LTO experiments preserve all 168
ordinary streams and are not enabled as a default build configuration.

Equal-cost optima and bounded-cost writer choices may assign different code lengths and
produce different legal trees and bitmap choices. Huffman planning can also select an
admissible full-byte `Flat(8)` root directly, using the existing raw-bit, effective-bit and
decode-time guards before running the slot DP. All 112 tested Huffman streams match the
preceding candidate. The AVX-512 two-chunk merge and the AVX2 eight-group merge pipeline
change only reconstruction. None of these changes add fields, markers, padding, or a new
payload layout.

The byte-container writer also requires a compressed block to save more than `raw_padded / 64`
bytes (integer division) relative to its 4-byte-aligned raw size. Otherwise it uses the existing
raw-block offset flag and raw payload. The comparison uses the actual encoded size after
padding; it does not change tree planning or the low-level block encoder. Relative to keeping
the compressed payload, a changed block grows by at most `1 / 63` (about 1.59%). No header,
opcode, feature bit, or payload interpretation is added.

If every block is raw, automatically fitted metadata with a large first tree (over the
129-byte canonical-table size), or with segmented trees, is now replaced by the existing
two-byte singleton encoding. The optional segmented-tree section and its flag are removed.
Offsets, raw-block flags and payload bytes keep their existing interpretation. Raw values do
not use tree ranks and need not appear in that unused singleton. Small/canonical single-tree
containers keep their framing; `encode_with_tree` retains its caller-supplied model.

This metadata choice shrinks JPEG OP-PH and OP-PHA by 621 bytes each. Their offset tables and
payload bytes match the preceding implementation exactly. Across the 28-input, six-mode
comparison, 63 of 168 streams now differ from goal-start and 105 match. Fitted coding-tree
choices account for 58 (26 Huffman and 32 OP); the minimum-saving rule affects five streams
with one overlap; unused metadata changes two with one overlap. Its two new size deltas are
negative. Maximum overall growth versus goal-start stays 0.495% (2,020 bytes at the 512 KiB
cap), and the earlier raw-rule maximum additional growth stays 0.1044% (444 bytes).

All streams round-trip. The 672 standard cross-version reads cover both directions and both
x86 tiers. Another 27 constructed-fixture cross-reads exercise full decode, range/point reads
and six predicates on goal-start, the preceding implementation and this implementation,
including segmented files whose first tree is canonical and raw values absent from the
singleton. That earlier measurement used an 18-byte/version-1 header. The rebase onto
`b875eef2` adopts develop’s 24-byte header and offset padding; this metadata choice
adds no opcode, feature bit or payload layout.

This branch already contained three differences from `develop` at `58ce3fd9` before the x86
optimization phase:

| Inherited difference | Bytes affected | Reason |
|---|---|---|
| Hybrid vertical flat packing | Existing `Flat(2..=7)` payloads with at least 128 values use the 512/128-value vertical layout described above, followed by a natural tail. | SIMD unpacking reads whole byte columns. |
| `RawQuad` marker `0x05` | Seven header bytes (marker plus three `u16` counts), followed by two bitplanes, replace two levels of binary node encoding when applicable. | Partition and merge four subtrees in one pass. |
| Canonical nibbles opcode `0x0A` | A 129-byte root tree replaces a longer pre-order serialization, only when it is strictly shorter. | Reduce metadata and tree parsing work for wide canonical trees. |

These inherited streams are not generally interchangeable with develop: its reader rejects
the new marker/opcode, and its natural flat payload ordering differs from the vertical layout.
Version 1 and the feature word do not distinguish the two flat layouts. The current SIMD work
retains this branch's existing layout rather than assigning a new interpretation to it.

The imported integer API uses the same shared tree and block encodings and the integer buffers
specified below. The narrow SIMD decoder changes only reconstruction of those buffers. The
imported audit fixes reject noncanonical empty segmented containers, zero-count sparse
bitmaps, and invalid header block sizes; writers already avoid these invalid forms.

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

## Compact runtime nodes and predicate workspace (2026-12-06)

The `candidate-compact-spine-v2` update changes only in-memory compiled child IDs, tree
construction, and predicate scratch allocation. Compiled child IDs fit in u8; raw-arena and
public trace IDs retain their existing widths. There is no stream-version, feature-bit, marker,
field, padding, rank-order, tree-choice, block-choice, writer-policy or encoded-size change. All
old/new capped, whole-file and minimum-v4 corpus outputs and all 600 public-constructor
serialized trees match. Raw and compressed bitmap readers keep their existing validation.

## Bounded slot-DP arithmetic (2026-12-07)

`candidate-u128-slot-bounded` changes only u128 addition in the exact slot-DP solver. With at
most 256 u64 weights and depth at most 11, savings plus the reachable-state marker fit below
2^76. Ordinary addition therefore gives the same costs, strict comparisons and tie choices.
All other DP addition/infinity behavior is preserved. There is no stream-version, feature-bit,
marker, field, padding, symbol/rank order, tree choice, block choice, writer policy or encoded-size
change. All old/new capped, whole-file and minimum-v4 corpus outputs and all 600 public
constructor serialized trees match. The tested SIMD assembly alternatives were rejected and
are absent from the retained implementation.

## Exact SIMD integer histogram (2026-12-07)

`candidate-pow2-wide-hist` changes only how the encoder counts unsigned Pow2-Bin symbols. It
counts every input value exactly, with four-small-value scalar counting or AVX-512 F/CD
classification. The first-eight-value guard selects the implementation; it does not sample
frequencies. Scalar tails and segment bounds preserve the exact u64 counts, null-fill symbol,
tree construction and raw-bit packing. There is no stream-version, feature-bit, marker, field,
padding, symbol/rank order, block geometry, tree policy or encoded-size change. All private
prototype corpus/48-case integer outputs match the predecessor; final-source comparisons are
recorded separately as they finish. The rejected packing, branchless Pow2-Bin formula,
adaptive-density and new parallel/cache APIs are not part of this retained change.

Final-source capped, whole-file and minimum-v4 byte comparisons, all 48 typed integer cases
per tier (including minimum-v4), and all 600 public-constructor trees confirm identical bytes
to the predecessor. No format or encoded-size change is retained in this phase.

## Exact staged integer encoding and decoder capacity windows (2026-12-07)

The retained `candidate-prebin-bitwindow-v2` working source makes no wire-format change.
It counts every eligible unsigned, all-valid input while caching its exact Pow2-Bin symbol
and packing the existing raw bits. The first-eight-value guard chooses an execution path;
it never estimates frequencies. Four u64 count stripes produce the same histogram and tree.
Symbols are mapped to that tree's ranks with the existing bounded LUT and block encoder.

Each block still finishes its raw words on a 64-bit boundary, in little-endian order, with
the same starts and final sentinel. The direct writer reserves space for a worst case of
one word per block value before writing through spare capacity: each value contributes at most 62
bits, so complete words plus a partial tail cannot exceed that bound. Only initialized
words enter the vector's length. Extra symbol/start storage and vector capacity are runtime
allocation choices and do not enter serialization. Stream version, feature bits, markers,
field widths, alignment/padding, block geometry, symbol/rank order and tree policy are unchanged.
The earlier vector histogram dispatch is subsumed by this exact staged path and removed.

The native three-leaf decoder also preserves the stream. It bounds a batch by physical
child-bit capacity before reusing the existing PDEP/blend loop; short and truncated inputs
retain the guarded loop and clamped tail. It introduces no input-padding requirement.

Private standard integer, primitive-width, block-size and bit-by-bit raw-word oracles confirm
identical serialized components. Full Root validation and fresh retained-source capped/whole
and minimum-v4 corpus, original/typed integer and all 600 public-constructor comparisons
confirm identical bytes to the predecessor. C encoded sizes are unchanged from the preceding
comparison. Prototype measurements remain separate in `BENCHMARKING.md`. No format or
encoded-size change is retained in these execution paths.

## Signed and mixed-prefix staged execution (2026-12-07)

The provisional `candidate-mixed-prefix-v1` source extends the exact staged path to
signed, nonnegative all-valid input and mixed prefixes. It introduces **zero wire-format
changes**. For at least 1,024 all-valid values, the first eight converted values select
an execution path: an all-wide prefix uses the existing unsigned kernel or its signed
counterpart; a prefix containing both values below 32 and values at least 32 uses a
four-value small-symbol fast path. All-small prefixes and other inputs keep the original
fallback. The prefix selects an algorithm only: every eligible value is counted exactly.

Signed staging validates every quad and tail, using the signed conversion consistently
for validation, symbols and raw bits. The complete histogram, tree construction, symbol
order, rank mapping, block encoding, little-endian raw-word alignment and sentinels are
unchanged. No version, feature bit, marker, header field, padding, block geometry or size
allowance is added. Temporary symbol buffers and vector capacities are runtime storage
only. The public signed error behavior and nullable/all-invalid no-read paths are retained.

Independent raw-bit, public all-one-validity wire and custom-conversion oracles confirm
component equality. Prototype and fresh integrated-source original/typed/signed/natural-
prefix cohorts retain equal serialized sizes and hashes. Full correctness and sanitizer
checks, minimum-v4 and C measurements are complete and recorded separately in
`BENCHMARKING.md`. Runtime performance and allocation
tradeoffs do not change the format or justify a fourfold-speed claim.

## Exact byte-primitive histogram and SIMD rank population (2026-12-07)

`candidate-small-byte-hist-v1` adds **zero wire-format changes**. For at least
8,192 all-valid values of exact `u8` type, or exact `i8` interpreted as signed,
the fallback histogram can count the 256 byte values and fold their frequencies
into the existing 150 Pow2-Bin symbols. Signed-i8 bytes >=128 trigger the negative-
value error before encoding. The exact small-symbol fill choice and tie rule are
unchanged. Other types and validity modes retain their existing conversion and
no-read behavior; custom `AsPrimitive` implementations are not reinterpreted.

After the complete histogram and unchanged tree construction, at least 1,024
all-valid byte primitives with raw bits and at least seven eighths below 32 can
use a value-to-rank SIMD table and a packed >=32 predicate. Only set predicate
positions enter the original raw-word writer, in source order. The exact maximum
byte-table bound comes from the histogram. Signed validation has already completed.
The preceding first-eight-value staged routing remains in force.

Every block keeps its original rank order, tree coding, raw word alignment,
little-endian representation, header geometry and final sentinel. No version,
feature bit, marker, tree policy, padding, symbol or size allowance changes. The
new stack tables/masks do not enter serialization, and no full-input symbol cache
is added by these paths. Independent original nullable-wire and raw-boundary
oracles, signed rejection and custom-cast tests, and all private cohort hashes
verify byte equality. Exact integrated-source comparisons, minimum-v4 checks and
C-paired wire hashes are complete and recorded separately in `BENCHMARKING.md`.

The staged integer encoder can derive the largest cached symbol from its exact
histogram and pass that bound to the existing rank-lookup routine. This chooses a
smaller SIMD table where possible. It changes no tree, symbol/rank order, block
boundary, raw width/alignment, header, feature bit, version, or serialized byte.
The histogram and symbol cache are produced by the same complete pass, including
signed validation, so the bound is exact. This optimization adds no cache or
other heap allocation. Experimental modal histogram/staging paths remain separate
from the retained implementation and likewise propose no format changes.


### Combined modal SIMD staging and integer predicates (2026-12-07)

All format changes: **none**. Exact u16/i16/u64/i64 modal staging counts and
validates the full input, then emits the existing symbol tree, headers, raw-word
alignment and payload. The four-window sample chooses an implementation only.
Complete integer predicate blocks write packed results through the existing
validated helper; partial blocks retain the existing slice path. Serialized
output remains identical across the compared modes, widths, validity cases and
block geometry. The temporary N-byte symbol cache affects heap use, not the
encoded format. The prepared u32/i32 experiment is not integrated or measured.


### Native mask registers and 32-bit modal staging (2026-12-07)

All format changes in this phase: **none**. Exact u32/sign-validated i32 staging
uses the existing symbols, full histograms, tree construction, block boundaries,
raw alignment and payload. The four-window sample chooses only an implementation.
Native AVX-512 mask-register assembly changes exception discovery for existing
16/32/64-bit staging; AVX2/scalar and tails preserve the same output. Final byte
and integer stream hashes match retained Combined13. The N-byte temporary symbol
cache affects heap use only. Earlier documented format changes remain separate.
