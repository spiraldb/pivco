<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright the Vortex contributors
-->

# PIVCO format viewer

A single-page tool that shows a PIVCO stream as an annotated hex dump. Each byte is tinted by
the field `pivco`'s own decoder read there, and pointing at it explains the field, its decoded
value and why `FORMAT.md` lays it out that way, next to the decoded tree.

The page holds no parser. `pivco::inspect` runs the normal decode path with a recorder that the
parsers report each field to, and this crate compiles it to `wasm32-unknown-unknown` with C-ABI
exports and no generated glue.

It opens byte containers (`PVCO` files), compresses any other file or typed text, encodes typed
integers with the integer codec, and inspects integer codec buffers pasted as hex.

```bash
./build.sh   # writes dist/index.html, with the module inlined
```

CI deploys it to <https://pivco.spiraldb.com> on Cloudflare Pages from `develop`, and gives each
pull request that changes this directory a preview (`.github/workflows/viewer.yml`).
