<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors -->

# Golden files

Each file here is a PIVCO byte container, with the input it must decode to. They are how a
change to what streams decode to fails in CI rather than in someone's data.

**No version is frozen yet.** Until the owner [freezes a numbered
format](../../docs/format-versions.md), its files are snapshots. Regenerate them in the
same pull request as a deliberate change to the draft. Once a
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
- the files stay within a size budget of 64 KiB each and 320 KiB together;
- the files of a frozen version still have the checksums it recorded.

Miri decodes only the cases in `MIRI_CASES`, which a test checks still cover every kind of
bitmap and every vertical depth.

## Rules

- **When a golden test fails, first decide whether the change meant to change the wire format.**
  If it did not, the change is wrong: fix it, never the files.
- **A deliberate change to a draft regenerates its files** in the same pull
  request, which says so in its description:

  ```sh
  RUSTFLAGS="--cfg pivco_bless" PIVCO_BLESS=force cargo test --lib --features std golden::bless -- --ignored
  ```

  A numbered version stays a draft while its `frozen` entry in `src/tests/golden/mod.rs` is `None`.
- **Frozen versions never change.** The owner freezes a version by advancing
  `FormatVersion::LATEST_FROZEN` and recording each file's checksum in its `frozen` entry.
  Run the bless test with `--nocapture` to print checksums. After the freeze, the bless
  test refuses to write those files and a test fails if one changes. Changes that need
  different bytes belong in a new format version.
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
| `raw_all` | A short raw block with alignment padding |
| `natural_ph` | Text coded by `ph`: raw bitmaps, flat subtrees |
| `natural_pha` | Rare symbols coded by `pha`: the sparse and rANS bitmaps the encoder picks |
| `natural_op_pha` | Text coded by `op_pha`: an order-preserving tree |
| `natural_huffman256` | All 256 symbols, skewed, one 4096-byte block |
| `block_32768` | Two full blocks with 32768-value nodes |
| `segment_trees_natural` | Segment trees as the encoder writes them |
| `depth11_comb` | Leaves at depth 11 below a chain of 11 internal nodes |
| `depth11_flats_256` | Every flat depth at its deepest position, both layouts, 256 symbols |

Written by the reference writer (`Forced`), for encodings the encoder does not choose.

| Case | What it covers |
| --- | --- |
| `flat_horizontal_2` | Horizontal flat root of depth 2 |
| `flat_horizontal_3` | Horizontal flat root of depth 3 |
| `flat_horizontal_4` | Horizontal flat root of depth 4 |
| `flat_horizontal_5` | Horizontal flat root of depth 5 |
| `flat_horizontal_6` | Horizontal flat root of depth 6 |
| `flat_horizontal_7` | Horizontal flat root of depth 7 |
| `flat_horizontal_8` | Horizontal flat root of depth 8 |
| `flat_vertical_2` | Vertical flat root of depth 2 with full tiles and a tail |
| `flat_vertical_3` | Vertical flat root of depth 3 with full tiles and a tail |
| `flat_vertical_4` | Vertical flat root of depth 4 with full tiles and a tail |
| `flat_vertical_5` | Vertical flat root of depth 5 with full tiles and a tail |
| `flat_vertical_6` | Vertical flat root of depth 6 with full tiles and a tail |
| `flat_vertical_7` | Vertical flat root of depth 7 with full tiles and a tail |
| `mixed_h_v` | Horizontal and vertical flat children: no values, tail only, tile only, both |
| `bitmap_markers` | Raw, constant and sparse bitmaps, with and without `n_right`, and a sparse pad |
| `rans_tables_flip0` | rANS tables 0-15 without flip, one block each |
| `rans_tables_flip1` | rANS tables 0-15 with flip, one block each |
| `rans_edges` | rANS pads 0-3, `n_right`, nodes of 1 and 7 values |
| `rans_full_block` | rANS over a 32768-value node |
| `segment_trees_forced` | Segment trees: an unused first tree, leaf and vertical extra trees, a raw block |
| `raw_mixed` | A coded block between a full raw block and a padded raw tail |
