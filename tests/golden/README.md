<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors -->

# Golden files

Each file here is a PIVCO byte container, with the input it must decode to. They are how a
change to what streams decode to fails in CI rather than in someone's data.

**The format is not frozen yet.** While the crate's version is `-unstable`, these files are
snapshots: a deliberate wire format change regenerates them in the same pull request. Once a
[format version](../../FORMAT.md#format-versions) is frozen, its files never change and every
reader must decode them for as long as it reads that version.

The cases, with the input each file decodes to and the recipe that wrote it, are in
[`src/tests/golden/`](../../src/tests/golden/). The tests there check that:

- every file decodes through every read path (whole stream, `ByteDecoder`, owned and borrowed
  views, views built with `BytesView::try_new` from separate misaligned buffers as a host such
  as Vortex stores them, ranges, `get`, every predicate, and views of later blocks), on every
  SIMD level;
- re-serializing a parsed file gives back the same bytes;
- the files of a version cover every tree opcode and bitmap marker that `FormatVersion` lists for
  it, with values reaching each opcode's node, and every feature, pad length, optional `n_right`
  and sparse count, and vertical tiles with and without tails;
- the reference writer still writes each forced file byte for byte;
- the files stay within a size budget of 16 KiB each and 64 KiB together;
- the files of a frozen version still have the checksums it recorded.

Miri decodes only the cases in `MIRI_CASES`, which a test checks still cover every kind of
bitmap and every vertical depth.

## Rules

- **When a golden test fails, first decide whether the change meant to change the wire format.**
  If it did not, the change is wrong: fix it, never the files.
- **While unstable, a deliberate wire format change regenerates the files** in the same pull
  request, which says so in its description:

  ```sh
  RUSTFLAGS="--cfg pivco_bless" PIVCO_BLESS=force cargo test --lib --features std golden::bless -- --ignored
  ```

  A version stays unstable while its `frozen` entry in `src/tests/golden/mod.rs` is `None`.
- **Frozen versions never change.** The owner freezes a version when the crate leaves
  `-unstable`, by recording each file's checksum in its `frozen` entry (the bless test prints
  them with `--nocapture`). From then on the bless test refuses to write the version's files
  and a test fails if one changes. A change that needs different bytes needs a new format
  version.
- **Add a case** for each new opcode, marker or feature, in the files of the version that
  introduces it. A new version gets a new directory (`v2/`) and its own `CASES`.
- Keep inputs as formulas or seeded `SplitMix64` streams in the case code, never as files of
  their own, and keep each file small.

## Adding a case

1. Append a `case!` to the version's `CASES` in `src/tests/golden/`, with an input and a
   recipe. Use the encoder (`Natural`) when it chooses the encoding you want, and the reference
   writer (`Forced`) when it does not.
2. Write its file. The bless test writes only files that do not exist yet:

   ```sh
   RUSTFLAGS="--cfg pivco_bless" cargo test --lib --features std golden::bless -- --ignored
   ```

   `PIVCO_BLESS=force` overwrites the existing files of versions that are not frozen.
3. Add a row to the table below and run `cargo test --lib --features std golden`.

## Format version 1 (`v1/`)

Written by the encoder (`Natural`). The encoder may later write these inputs differently; the
files still have to decode.

| Case | What it covers |
| --- | --- |
| `empty` | Empty stream with the default `00 00` tree: header and tree only |
| `empty_explicit_tree` | Empty stream keeps an explicit two-leaf tree |
| `single_symbol` | One symbol: a single-leaf tree, empty block spans, a 1-byte final block |
| `block_size_1` | Block size 1: header-only blocks with constant markers |
| `raw_all` | Every block raw, block size 6: raw pads 2 and 1 |
| `natural_ph` | Text coded by `ph`: raw bitmaps, flat subtrees |
| `natural_pha` | Rare symbols coded by `pha`: the sparse and rANS bitmaps the encoder picks |
| `natural_op_pha` | Text coded by `op_pha`: an order-preserving tree |
| `natural_huffman256` | All 256 symbols, skewed, one 4096-byte block |
| `block_16384` | Vortex's 16 KiB blocks with a skewed three-symbol column |
| `block_32768` | The largest block: nodes of 32768 values |
| `segment_trees_natural` | Segment trees as the encoder writes them |
| `depth11_comb` | Leaves at depth 11 below a chain of 11 internal nodes |
| `depth11_flats_256` | Every flat depth at its deepest position, both layouts, 256 symbols |

Written by the reference writer (`Forced`), for encodings the encoder does not choose.

| Case | What it covers |
| --- | --- |
| `flat_roots_horizontal` | A horizontal flat root of each depth 2-8, one tree per block |
| `flat_roots_vertical` | A vertical flat root of each depth 2-7: tiles and a tail |
| `mixed_h_v` | Horizontal and vertical flat children: no values, tail only, tile only, both |
| `bitmap_markers` | Raw, constant and sparse bitmaps, with and without `n_right`, and a sparse pad |
| `masked_bitmaps` | Masked bitmaps of each kind, with and without `n_right`, and a short block |
| `rans_tables_flip0` | rANS tables 0-15 without flip, one block each |
| `rans_tables_flip1` | rANS tables 0-15 with flip, one block each |
| `rans_edges` | rANS pads 0-3, `n_right`, nodes of 1 and 7 values |
| `rans_full_block` | rANS over a 32768-value node |
| `segment_trees_forced` | Segment trees: an unused first tree, leaf and vertical extra trees, a raw block |
| `raw_mixed` | Raw blocks of 7 bytes, each padded by 1, between coded blocks |
