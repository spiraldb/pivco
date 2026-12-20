<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright the Vortex contributors
-->

# PIVCO format viewer

The PIVCO version 1 viewer opens with three linked hex dumps for the directory, node headers
and block bodies. Each buffer starts at offset zero. Click a byte to pin its block and reveal
both bounding directory entries and the corresponding headers and body. The inspector shows
the buffer offset and the absolute file offset. Use the arrow keys to move the pin.

Choose **Whole file** to inspect the container header, trees, padding and physical byte order.
The viewer uses this view for empty or partially decoded containers. The side panes show the
node’s decoded bitmap, each rANS lane step and renormalization word, and the tree.

The page holds no parser. `pivco::inspect` runs the normal decode path with a recorder that the
parsers report each field to, and this crate compiles it to `wasm32-unknown-unknown` with C-ABI
exports and no generated glue.

It opens byte containers (`PVCO` files) and compresses any other file or typed text.

`format.html` is a static companion page that draws how the format's parts nest, tinted with
the viewer's field colours. It links each part to its section of `FORMAT.md`.

```bash
./build.sh   # writes dist/index.html, with the module inlined
```

CI deploys it to <https://pivco.spiraldb.com> on Cloudflare Pages from `develop`, and gives each
pull request that changes this directory a preview (`.github/workflows/viewer.yml`).
