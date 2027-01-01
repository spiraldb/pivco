<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors -->

# How Pivco wire formats change

V1 is an open draft. No version has been frozen. Keep the original data and
use matching builds until the format owner freezes a numbered version.
Crate releases do not advance the freeze boundary.

## Choosing a version

Writers, readers and inspection default to V1. Set a maximum at runtime
to allow experimental payloads. All streams use the same
[PVCO container](../FORMAT.md#byte-container).

| Maximum | Header byte at offset 4 | Permitted encodings |
| --- | --- | --- |
| `FormatVersion::V1` | `1` | The V1 draft, including raw, constant, sparse and rANS bitmaps |
| `FormatVersion::Unstable` | `255` if the output uses an experimental encoding, otherwise `1` | V1 plus any experimental encodings available in that build |

The writer records the oldest version that can read the actual output.
A reader rejects a stream above its maximum. For example, when V2 opens,
a writer targeting V2 still emits a V1 header if all its choices fit V1.
A V1 reader accepts that stream and rejects a V2 header.

Hosts storing independent buffers should record the version reported by
`BytesView::version()` and check it against their readers' capabilities.

`Unstable` sorts above every numbered version and never freezes.
`FormatVersion::ALL` lists only numbered versions. `LATEST` is V1 and
`LATEST_FROZEN` is `None`. Use `is_frozen()` before promising persistence.

## Opening the next numbered draft

For example, once V1 is frozen, open V2 for the next set of promotions.

1. Add `V2 = 2` to [`FormatVersion`](../src/format.rs), recognize byte `2`
   in `from_byte`, append V2 to `ALL` and advance `LATEST`. Keep `0xff`
   reserved for Unstable. Leave `LATEST_FROZEN` at V1.
2. List only the values V2 introduces. V2 inherits every V1 assignment.
   Update the [version table](../FORMAT.md#format-versions) and document
   the new default. Applications targeting frozen readers can pin V1.
3. Add a V2 [golden corpus](../tests/golden/README.md) with `frozen: None`
   alongside V1. Keep the frozen files and their checksums unchanged.

## Promoting one feature

1. Choose an open numbered draft. Specify the selected payload's tags,
   lengths, tables, bit order and padding in [FORMAT.md](../FORMAT.md#extension-rules).
   Give it a numbered assignment. Leave unrelated experiments in Unstable.
2. Update the [registry](../src/format.rs) and [parsers](../src/wire.rs).
   Enforce the introducing version on writes and reads, including skipped
   subtrees and independent buffers. Preserve all frozen assignments.
3. Add [golden cases](../tests/golden/README.md). Test older-reader
   rejection, writer fallback, a falsely older header, malformed payloads,
   inspection and decoding older files on new readers.

To migrate experimental data, decode it with the build that wrote it,
then re-encode with the numbered writer and verify the decoded bytes.
Changing the version byte alone leaves experimental tags in the stream.

## Freezing a numbered version

The format owner reviews the complete value lists, wire rules and golden
coverage. Follow the [golden-file instructions](../tests/golden/README.md)
to verify checksums, record them in the version's `frozen` entry in the
[corpus registry](../src/tests/golden/mod.rs) and advance
`FormatVersion::LATEST_FROZEN` in the same change.

Once frozen, the version's semantics, framing, valid values and golden
files stay immutable. Writers can still improve how they choose among
legal encodings. New wire values belong to the next draft.
