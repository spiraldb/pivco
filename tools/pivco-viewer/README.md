<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright the Vortex contributors
-->

# PIVCO format viewer

A single-page tool that shows a PIVCO byte container as an annotated hex dump, split into its
parts: the header, the trees, the block offsets, and each block's `node_headers` and `body`. Each
byte is tinted by the field `pivco`'s own decoder read there, and pointing at it explains the
field, its decoded value and why `FORMAT.md` lays it out that way. Side panes show the node's
decoded bitmap with the value behind every bit, each rANS lane step and renorm word, and the tree.

The page holds no parser. `pivco::inspect` runs the normal decode path with a recorder that the
parsers report each field to, and this crate compiles it to `wasm32-unknown-unknown` with C-ABI
exports and no generated glue.

It opens byte containers (`PVCO` files) and compresses any other file or typed text.

```bash
./build.sh   # writes dist/index.html, with the module inlined
```

CI deploys it to <https://pivco.spiraldb.com> on Cloudflare Pages from `develop`, and gives each
pull request that changes this directory a preview (`.github/workflows/viewer.yml`).
