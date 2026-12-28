#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

"""Write docs/format-v1.html, the illustrated guide to the PIVCO version 1 wire format.

    python3 scripts/format_diagrams.py

Every byte a figure draws is real encoder output. Each such figure carries its bytes in
`data-example` and `data-bytes` attributes, and `src/tests/guide.rs` checks them against the
encoder, so regenerate the page after a change that alters these bytes.
"""

from __future__ import annotations

import html
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "docs" / "format-v1.html"
SPEC = "https://github.com/spiraldb/pivco/blob/develop/"


def hx(s: str) -> list[int]:
    return [int(b, 16) for b in s.split()]


# Real encoder output, checked by src/tests/guide.rs. The running example is the 16 values
# `abacabadabaeabaf`, whose PH tree has every kind of node: a leaf, non-leaf nodes and a flat node.
RUN = "abacabadabaeabaf"
EXAMPLES = {
    # compress_bytes(RUN, ByteOptions::ph().with_block_size(32_768))
    "run": hx(
        "50 56 43 4f 01 00 00 80 10 00 00 00 00 00 00 00 00 00 00 00 0b 00 00 00"
        " 01 00 61 01 00 62 02 63 64 65 66 00"
        " 00 00 00 00 00 00 00 00 06 00 00 00 04 00 00 00"
        " aa aa aa e4 00 08 00 00 04 00"
    ),
    # EncodedBytes::encode_with_tree(RUN + 16 × a + fedc, tree of RUN, PH, 16-value blocks)
    "run3": hx(
        "50 56 43 4f 01 00 10 00 24 00 00 00 00 00 00 00 00 00 00 00 0b 00 00 00"
        " 01 00 61 01 00 62 02 63 64 65 66 00"
        " 00 00 00 00 00 00 00 00 06 00 00 00 04 00 00 00"
        " 07 00 00 00 04 00 00 00 07 00 00 00 08 00 00 80"
        " aa aa aa e4 66 65 64 63 00 08 00 00 04 00 01"
    ),
    # Under the tree of RUN, encode_block writes headers, then body, for RUN and for 16 × a.
    "run-block": hx("00 08 00 00 04 00 aa aa aa e4"),
    "zero-block": hx("01"),
    # EncodedBytes::encode(input, ByteOptions::pha()): headers(), then bodies().
    "sparse": hx("03 01 00 40 00 00 00"),
    "masked": hx(
        "05 67 00"
        + " 29 a5 94 52 4a" * 6
        + " 29 a5"
        + " 80 08" * 51
        + " 80 00"
    ),
    "rans": hx(
        "83 8c 01 6e 8f 29 0d fe 01 51 0d 23 b8 c9 00 ca e5 00 00 cf eb c9 00 6e"
        " 8f 29 0d fe 01 51 0d 23 b8 c9 00 ca e5 00 00 cf eb c9 00 6e 8f 29 0d fe"
        " 01 51 0d 23 b8 c9 00 ca e5 00 00 cf eb c9 00 6e 8f 29 0d fe 01 51 0d 23"
        " b8 c9 00 ca e5 00 00 cf eb c9 00 6e 8f 29 0d fe 01 51 0d 23 b8 c9 00 ca"
        " e5 00 00 cf eb c9 00 6e 8f 29 0d fe 01 51 0d 23 b8 c9 00 ca e5 00 00 cf"
        " eb c9 00 6e 8f 29 0d fe 01 51 0d 75 e7 75 e7 75 e7 75 e7 75 e7 75 e7 b4"
        " 71 b4 71 b4 71 b4 71 b4 71 b4 71 32 e3 32 e3 32 e3 32 e3 32 e3 32 e3 0a"
        " 7a 0a 7a 0a 7a 0a 7a 0a 7a 0a 7a 0a 7a 53 f7 ae 64 53 f7 ae 64 53 f7 ae"
        " 64 53 f7 ae 64 53 f7 ae 64 53 f7 ae 64 53 f7 b5 91 6e 8f 9b e8 b3 43 b8"
        " 95 b5 91 6e 8f 9b e8 b3 43 b8 95 b5 91 6e 8f 9b e8 b3 43 b8 95 b5 91 6e"
        " 8f 9b e8 b3 43 b8 95 b5 91 6e 8f 9b e8 b3 43 b8 95 b5 91 6e 8f 9b e8 b3"
        " 43 b8 95 b5 91 6e 8f 48 28 50 3f 48 28 50 3f 48 28 50 3f 48 28 50 3f 48"
        " 28 50 3f 48 28 50 3f 48 28 45 c7 45 c7 45 c7 45 c7 45 c7 45 c7 4a 2f 4a"
        " 2f 4a 2f 4a 2f 4a 2f 4a 2f 4a 2f 7f 0f 7f 0f 7f 0f 7f 0f 7f 0f 7f 0f 9d"
        " 2b 9d 2b 9d 2b 9d 2b 9d 2b 9d 2b 85 54 85 54 85 54 85 54 85 54 85 54 4c"
        " a1 4c a1 4c a1 4c a1 4c a1 4c a1 4c a1 78 17 5a 5a 78 17 5a 5a 78 17 5a"
        " 5a 78 17 5a 5a 78 17 5a 5a 78 17 5a 5a 78 17"
    ),
}

# Each symbol's code in the tree of RUN: a path from the root, then a flat node's two bits.
CODES = {"a": "0", "b": "10", "c": "1100", "d": "1101", "e": "1110", "f": "1111"}


# ---------------------------------------------------------------------------- SVG helpers


def esc(s: object) -> str:
    return html.escape(str(s), quote=True)


def text(x, y, s, cls="", anchor="start") -> str:
    c = f' class="{cls}"' if cls else ""
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}"{c}>{esc(s)}</text>'


def rect(x, y, w, h, cls="cell", rx=4) -> str:
    fill = ' fill="url(#hatch@)"' if cls == "pad" else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" class="{cls}"{fill}/>'


def cell(x, y, w, h, label, cls="cell", tcls="mono") -> str:
    filled = cls not in ("cell", "pad")
    t = f"{tcls} on" if filled else tcls
    return rect(x, y, w, h, cls) + text(x + w / 2, y + h / 2 + 5, label, t, "middle")


def arrow(x1, y1, x2, y2, cls="ar") -> str:
    head = "ahacc" if "acc-s" in cls else "ah"
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" class="{cls}" marker-end="url(#{head}@)"/>'


def line(x1, y1, x2, y2, cls="ar thin") -> str:
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" class="{cls}"/>'


def bracket(x1, x2, y, label, ly=None, cls="small") -> str:
    """An underline bracket from x1 to x2 with a centred label below it."""
    ly = y + 18 if ly is None else ly
    return f'<path d="M{x1} {y - 5}V{y}H{x2}V{y - 5}" class="ar thin"/>' + text(
        (x1 + x2) / 2, ly, label, cls, "middle"
    )


# Every SVG carries its own defs, with ids made unique by replacing "@": a url(#id) reference
# resolves to the first element in the page with that id, whose colours come from its own figure.
DEFS = (
    '<defs><marker id="ah@" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
    'markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" '
    'style="fill:var(--ink)"/></marker><marker id="ahacc@" viewBox="0 0 10 10" refX="9" refY="5" '
    'markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" '
    'style="fill:var(--acc)"/></marker><pattern id="hatch@" width="7" height="7" '
    'patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" '
    'y2="7" style="stroke:var(--ink)" stroke-width="2" opacity=".3"/></pattern></defs>'
)
SVG_COUNT = 0


def svg(w, h, label, body) -> str:
    global SVG_COUNT
    SVG_COUNT += 1
    inner = (
        (DEFS + "".join(body))
        .replace("@)", f"{SVG_COUNT})")
        .replace('@"', f'{SVG_COUNT}"')
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}">{inner}</svg>'
    )


def fig(label, body, w=1000, h=300, example=None) -> str:
    attrs = ""
    if example:
        attrs = f' data-example="{example}" data-bytes="{" ".join(f"{b:02x}" for b in EXAMPLES[example])}"'
    return f'<div class="fig"{attrs}>{svg(w, h, label, body)}</div>'


def byte_row(x, y, data, classes, w=30, h=30, gap=2, fmt="{:02x}") -> list[str]:
    out = []
    for i, b in enumerate(data):
        label = fmt.format(b) if isinstance(b, int) else b
        out.append(cell(x + i * (w + gap), y, w, h, label, classes[i]))
    return out


def classes_for(n, spans) -> list[str]:
    """`spans` is a list of (start, end, class); later spans win."""
    out = ["cell"] * n
    for start, end, cls in spans:
        for i in range(start, end):
            out[i] = cls
    return out


def legend(x, y, items, step=None) -> list[str]:
    out, cx = [], x
    for cls, label in items:
        out.append(rect(cx, y - 12, 14, 14, cls, 3))
        out.append(text(cx + 20, y, label, "small"))
        cx += step or (34 + 8 * len(label))
    return out


# ---------------------------------------------------------------------------- figures

CONTAINER_SPANS = [
    (0, 24, "p-hdr"),
    (5, 6, "pad"),
    (22, 24, "pad"),
    (24, 35, "p-tree"),
    (35, 36, "pad"),
    (36, 52, "p-dir"),
    (52, 56, "p-body"),
    (56, 62, "p-nh"),
]

# Which node of the tree of RUN each bit of a code belongs to.
NODE_CLS = {"root": "k-root", "right": "k-right", "flat": "k-flat"}


def code_nodes(sym: str) -> list[str]:
    nodes = ["root", "right", "flat", "flat"]
    return nodes[: len(CODES[sym])]


def tree_drawing(x, y, s=1.0, hl=(), labels=False) -> list[str]:
    """The tree of RUN, with its top-left corner at (x, y), scaled by s.

    `hl` names nodes to outline: root, a, node, b, flat.
    """

    def p(px, py):
        return x + px * s, y + py * s

    root, a, node, b_, flat = (
        p(110, 18),
        p(40, 96),
        p(180, 96),
        p(120, 174),
        p(250, 174),
    )
    r = 15 * s
    out = []
    for (x1, y1), (x2, y2), bit in [
        (root, a, 0),
        (root, node, 1),
        (node, b_, 0),
        (node, flat, 1),
    ]:
        out.append(line(x1, y1, x2, y2 - 15 * s, "ar"))
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        out.append(text(mx + (-14 if bit == 0 else 8), my, bit, "small"))
    for name, (cx, cy) in [("root", root), ("node", node)]:
        out.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" class="p-tree"/>')
        if name in hl:
            out.append(f'<circle cx="{cx}" cy="{cy}" r="{r + 5}" class="hl"/>')
    lw, lh = 34 * s, 30 * s
    for name, sym, (cx, cy) in [("a", "a", a), ("b", "b", b_)]:
        out.append(cell(cx - lw / 2, cy - lh / 2, lw, lh, sym, "cell", "mono big"))
        if name in hl:
            out.append(
                rect(cx - lw / 2 - 5, cy - lh / 2 - 5, lw + 10, lh + 10, "hl", 6)
            )
    fw = 130 * s
    out.append(
        cell(
            flat[0] - fw / 2, flat[1] - lh / 2, fw, lh, "c d e f", "p-flat", "mono big"
        )
    )
    if "flat" in hl:
        out.append(
            rect(flat[0] - fw / 2 - 5, flat[1] - lh / 2 - 5, fw + 10, lh + 10, "hl", 6)
        )
    if labels:
        out.append(text(root[0] + 24, root[1] + 5, "non-leaf (root)", "small"))
        out.append(text(node[0] + 24, node[1] + 5, "non-leaf", "small"))
        out.append(text(a[0], a[1] + 34, "leaf", "small", "middle"))
        out.append(text(b_[0], b_[1] + 34, "leaf", "small", "middle"))
        out.append(text(flat[0], flat[1] + 34, "flat, d = 2", "small", "middle"))
    return out


def huffman_fig() -> str:
    b = []
    vals = RUN[:8]
    bw, bg = 26, 3
    # Huffman: the codes one after another.
    x0 = 20
    b.append(text(x0, 24, "Huffman: one code after another", "hd"))
    x = x0
    for v in vals:
        code, nodes = CODES[v], code_nodes(v)
        gw = len(code) * (bw + bg) - bg
        b.append(text(x + gw / 2, 56, v, "mono big", "middle"))
        for bit, node in zip(code, nodes):
            b.append(cell(x, 66, bw, 30, bit, NODE_CLS[node]))
            x += bw + bg
        x += 8
    b.append(text(x0, 124, "To reach value i, decode every value before it.", "small"))
    # Wavelet: the same bits, grouped by node.
    wx = 20
    b.append(text(wx, 170, "wavelet tree: the same bits, node by node", "hd"))
    rows = [
        ("root", "every value", [(v, CODES[v][0]) for v in vals]),
        (
            "right node",
            "values that went right",
            [(v, CODES[v][1]) for v in vals if v != "a"],
        ),
        (
            "flat node",
            "values that went right twice",
            [(v, CODES[v][2:]) for v in vals if len(CODES[v]) == 4],
        ),
    ]
    y = 186
    cls = ["k-root", "k-right", "k-flat"]
    for k, (name, who, bits) in enumerate(rows):
        b.append(text(wx, y + 21, name, "lab"))
        cx = wx + 110
        for v, bs in bits:
            gw = len(bs) * (bw + bg) - bg
            for bit in bs:
                b.append(cell(cx, y, bw, 30, bit, cls[k]))
                cx += bw + bg
            b.append(text(cx - gw / 2 - bg, y + 46, v, "mono small", "middle"))
            cx += 8
        b.append(text(cx + 10, y + 21, who, "small"))
        y += 62
    b += tree_drawing(700, 20, 0.85)
    b += legend(
        700,
        230,
        [("k-root", "root"), ("k-right", "right node"), ("k-flat", "flat node")],
        step=96,
    )
    b.append(text(700, 262, "a 0 · b 10 · c 1100 · d 1101", "mono small"))
    b.append(text(700, 282, "e 1110 · f 1111", "mono small"))
    return fig(
        "The first eight values as Huffman codes one after another, and the same 16 bits grouped by tree node",
        b,
        h=y + 4,
    )


def tree_fig() -> str:
    b = tree_drawing(20, 10, 1.15, labels=True)
    hx0 = 480
    b.append(text(hx0, 30, "counts in abacabadabaeabaf", "hd"))
    for k, (sym, n) in enumerate(
        [("a", 8), ("b", 4), ("c", 1), ("d", 1), ("e", 1), ("f", 1)]
    ):
        yy = 46 + k * 30
        b.append(text(hx0, yy + 18, sym, "mono big"))
        b.append(rect(hx0 + 24, yy + 2, n * 26, 22, "p-sym", 3))
        b.append(text(hx0 + 30 + n * 26, yy + 18, n, "small"))
        b.append(text(hx0 + 280, yy + 18, CODES[sym], "mono"))
    b.append(text(hx0 + 280, 30, "code", "hd"))
    return fig(
        "The tree of abacabadabaeabaf: a non-leaf root, leaf a, a non-leaf node, leaf b and a flat node over c d e f",
        b,
        h=262,
    )


def leaf_fig() -> str:
    b = tree_drawing(20, 10, 0.8, hl=("a",))
    x0, w, g = 300, 34, 6
    b.append(text(x0, 30, "the 16 values", "hd"))
    for i, v in enumerate(RUN):
        x = x0 + (i % 8) * (w + g)
        y = 42 + (i // 8) * 42
        b.append(cell(x, y, w, 32, v, "k-root" if v == "a" else "cell", "mono big"))
    b.append(
        text(x0, 160, "8 values reach leaf a, at positions 0, 2, 4, …, 14.", "small")
    )
    b.append(
        text(
            x0,
            180,
            "The root's 0 bits already say where they are: the leaf writes 0 bytes.",
            "small",
        )
    )
    return fig(
        "Leaf a receives every a; it writes nothing, because the bits above it locate each a",
        b,
        h=196,
    )


def node_fig() -> str:
    b = tree_drawing(10, 10, 0.75, hl=("root", "node"))
    x0, w, g = 430, 30, 4
    rows_y = {
        "values": 20,
        "root bits": 64,
        "went right": 128,
        "right bits": 172,
        "to the flat node": 236,
    }
    for label, y in rows_y.items():
        b.append(text(x0 - 12, y + 21, label, "hd", "end"))
    j = 0
    k = 0
    for i, v in enumerate(RUN):
        x = x0 + i * (w + g)
        b.append(cell(x, 20, w, 30, v, "cell", "mono big"))
        bit = CODES[v][0]
        b.append(cell(x, 64, w, 30, bit, "k-root"))
        if bit == "1":
            tx = x0 + j * (w + g)
            b.append(arrow(x + w / 2, 96, tx + w / 2, 126, "ar thin"))
            b.append(cell(tx, 128, w, 30, v, "cell", "mono big"))
            rb = CODES[v][1]
            b.append(cell(tx, 172, w, 30, rb, "k-right"))
            if rb == "1":
                fx = x0 + k * (w + g)
                b.append(arrow(tx + w / 2, 204, fx + w / 2, 234, "ar thin"))
                b.append(cell(fx, 236, w, 30, v, "k-flat", "mono big"))
                k += 1
            j += 1
    # The block's bytes.
    data = EXAMPLES["run-block"]
    sx, y = 20, 330
    b.append(text(sx, y - 12, "node headers", "hd"))
    b += byte_row(sx, y, data[:6], ["p-nh"] * 6, w=40, gap=4)
    b.append(bracket(sx + 2, sx + 38, y + 42, "root: raw"))
    b.append(bracket(sx + 46, sx + 126, y + 42, "n_right 8", ly=y + 82))
    b.append(bracket(sx + 134, sx + 170, y + 42, "node: raw"))
    b.append(bracket(sx + 178, sx + 258, y + 42, "n_right 4", ly=y + 82))
    bx = 420
    b.append(text(bx, y - 12, "body", "hd"))
    b += byte_row(
        bx, y, data[6:], ["k-root", "k-root", "k-right", "k-flat"], w=40, gap=4
    )
    b.append(bracket(bx + 2, bx + 82, y + 42, "root bits, aa aa"))
    b.append(bracket(bx + 90, bx + 126, y + 42, "node bits", ly=y + 82))
    b.append(bracket(bx + 134, bx + 170, y + 42, "flat"))
    b.append(text(bx + 200, y + 12, "Bits are packed low bit first, so", "small"))
    b.append(text(bx + 200, y + 30, "0 1 0 1 0 1 0 1 is the byte aa.", "small"))
    return fig(
        "The block abacabadabaeabaf: the root's bitmap, the right node's bitmap, the values the flat node receives, "
        "and the node header and body bytes they become",
        b,
        h=y + 96,
        example="run-block",
    )


def marker_fig() -> str:
    b = []
    rows = [
        (
            "raw: our root",
            EXAMPLES["run-block"][:3],
            EXAMPLES["run-block"][6:8],
            "k-root",
            "00, then n_right 8; 16 bits",
        ),
        (
            "all zero: 16 × a",
            EXAMPLES["zero-block"],
            [],
            "p-body",
            "01: every value goes left",
        ),
        (
            "sparse: one b in 128",
            EXAMPLES["sparse"][:3],
            EXAMPLES["sparse"][3:],
            "p-sparse",
            "03, count 1; position 64, pad to 4",
        ),
        (
            "masked: 103 ones in 2,048",
            EXAMPLES["masked"][:3],
            EXAMPLES["masked"][3:],
            "p-sparse",
            "05, count 103",
        ),
    ]
    y = 40
    b.append(text(250, y - 14, "node headers", "hd"))
    b.append(text(470, y - 14, "body", "hd"))
    for label, nh, body, bcls, note in rows:
        b.append(text(20, y + 22, label, "lab"))
        b += byte_row(250, y, nh, ["p-nh"] * len(nh), w=34, gap=3)
        if body:
            cls = [bcls] * len(body)
            if label.startswith("sparse"):
                cls = [bcls, bcls, "pad", "pad"][: len(body)]
            if label.startswith("masked"):
                b += byte_row(470, y, body[:3] + ["…"], [bcls] * 3 + ["cell"], w=34, gap=3)
                b += byte_row(
                    630, y, body[32:35] + ["…"], [bcls] * 3 + ["cell"], w=34, gap=3
                )
                b.append(bracket(472, 616, y + 42, "32 mask bytes"))
                b.append(bracket(632, 776, y + 42, "the 103 bytes with a one"))
                b.append(bracket(252, 360, y + 42, note))
                y += 74
                continue
            b += byte_row(470, y, body, cls, w=34, gap=3)
        else:
            b.append(text(470, y + 21, "nothing", "small"))
        b.append(text(640, y + 21, note, "small"))
        y += 48
    data = EXAMPLES["rans"]
    b.append(text(20, y + 22, "rANS: 410 ones in 8,192", "lab"))
    b += byte_row(250, y, data[:3], ["p-nh"] * 3, w=34, gap=3)
    body = data[3:]
    b += byte_row(470, y, body[:3] + ["…"], ["p-rans"] * 3 + ["cell"], w=34, gap=3)
    b += byte_row(
        630, y, body[128:131] + ["…"], ["p-rans2"] * 3 + ["cell"], w=34, gap=3
    )
    b.append(bracket(472, 616, y + 42, "32 u32 lane states"))
    b.append(bracket(632, 776, y + 42, "u16 words"))
    b.append(bracket(252, 360, y + 42, "83, coded_len 396", ly=y + 80))
    y += 100
    b.append(text(20, y + 10, "the rANS marker 83, bit 7 to bit 0", "hd"))
    bits = [1, 0, 0, 0, 0, 0, 1, 1]
    for i, bit in enumerate(bits):
        b.append(cell(20 + i * 46, y + 24, 42, 34, bit, "p-nh"))
    b.append(bracket(22, 60, y + 68, "rANS"))
    b.append(bracket(68, 106, y + 68, "flip 0", ly=y + 106))
    b.append(bracket(114, 198, y + 68, "variant 0"))
    b.append(bracket(206, 382, y + 68, "table 3: p = 4/64", ly=y + 106))
    return (
        fig(
            "The node header and body bytes of a raw, an all-zero, a sparse, a masked and a rANS bitmap, and the rANS marker by bits",
            b,
            h=y + 118,
        )
        + fig_check("zero-block")
        + fig_check("sparse")
        + fig_check("masked")
        + fig_check("rans")
    )


def fig_check(example: str) -> str:
    """A hidden marker for bytes a figure draws only in part."""
    data = " ".join(f"{b:02x}" for b in EXAMPLES[example])
    return f'<span hidden data-example="{example}" data-bytes="{data}"></span>'


def flat_fig() -> str:
    b = tree_drawing(20, 10, 0.8, hl=("flat",))
    x0 = 300
    b.append(text(x0, 30, "the 4 values that reach it, and their codes", "hd"))
    for i, v in enumerate("cdef"):
        x = x0 + i * 60
        b.append(cell(x, 42, 52, 32, v, "k-flat", "mono big"))
        b.append(text(x + 26, 94, f"code {i}", "small", "middle"))
    b.append(text(x0, 140, "e4, bit 7 to bit 0", "hd"))
    bits = [1, 1, 1, 0, 0, 1, 0, 0]
    for i, bit in enumerate(bits):
        b.append(
            cell(
                x0 + i * 30,
                150,
                28,
                28,
                bit,
                "p-flat" if (i // 2) % 2 == 0 else "p-flat2",
            )
        )
    for k, sym in enumerate("fedc"):
        b.append(bracket(x0 + k * 60 + 2, x0 + k * 60 + 56, 186, f"{sym} = {3 - k}"))
    b.append(text(x0 + 270, 170, "code i at bits 2i and 2i + 1", "small"))
    # Vertical tile, three-bit codes: lane 0's three bytes.
    vx = 20
    vy = 250
    b.append(text(vx, vy, "vertical tile, depth 3: lane 0's three bytes", "hd"))
    owner = []
    for code in range(8):
        owner += [code] * 3
    for r, name in enumerate("ABC"):
        y = vy + 14 + r * 40
        b.append(text(vx, y + 21, f"{name}[0]", "mono", "start"))
        for bit in range(8):
            k = owner[r * 8 + bit]
            b.append(
                cell(
                    vx + 60 + (7 - bit) * 34,
                    y,
                    32,
                    32,
                    k * 64,
                    "p-flat" if k % 2 == 0 else "p-flat2",
                    "mono small",
                )
            )
    tx = 380
    b.append(
        text(
            tx,
            vy + 36,
            "Each cell is one bit, labelled with the value it belongs to.",
            "small",
        )
    )
    b.append(
        text(
            tx,
            vy + 56,
            "Lane l holds values l, l + 64, …, l + 448, and byte k of every",
            "small",
        )
    )
    b.append(
        text(
            tx,
            vy + 76,
            "lane is stored together: a row is one shift and mask in all lanes.",
            "small",
        )
    )
    return fig(
        "The flat node packs c d e f into one byte, e4; a depth-3 vertical tile spreads eight codes over three bytes of one lane",
        b,
        h=vy + 140,
    )


def container_fig() -> str:
    data = EXAMPLES["run"]
    cls = classes_for(len(data), CONTAINER_SPANS)
    b = []
    b += byte_row(20, 20, data[:31], cls[:31], w=29, gap=2)
    b += byte_row(20, 58, data[31:], cls[31:], w=29, gap=2)
    b += legend(
        20,
        120,
        [
            ("p-hdr", "header 24 B"),
            ("p-tree", "tree 11 B"),
            ("p-dir", "directory 16 B"),
            ("p-body", "bodies 4 B"),
            ("p-nh", "node headers 6 B"),
            ("pad", "padding, reserved"),
        ],
        step=160,
    )
    return fig(
        "The 62-byte container of abacabadabaeabaf: header, tree, directory, bodies and node headers",
        b,
        h=136,
        example="run",
    )


def header_fig() -> str:
    data = EXAMPLES["run"][:24]
    cls = classes_for(24, [(0, 24, "p-hdr"), (5, 6, "pad"), (22, 24, "pad")])
    w, g, x0 = 38, 2, 20
    b = byte_row(x0, 20, data, cls, w=w, gap=g)
    groups = [
        (0, 4, "magic PVCO"),
        (4, 5, "version 1"),
        (5, 6, "reserved"),
        (6, 8, "block_size 32,768"),
        (8, 16, "len 16"),
        (16, 20, "features 0"),
        (20, 22, "tree_len 11"),
        (22, 24, "reserved"),
    ]
    for k, (s, e, label) in enumerate(groups):
        x1, x2 = x0 + s * (w + g) + 2, x0 + e * (w + g) - g - 2
        b.append(bracket(x1, x2, 62, label, ly=82 if k % 2 == 0 else 104))
    for off in (0, 4, 6, 8, 16, 20, 24):
        b.append(
            text(x0 + off * (w + g), 132, off, "small", "middle" if off else "start")
        )
    return fig("The 24 header bytes of the example, by field", b, h=140, example="run")


def tree_bytes_fig() -> str:
    tree = EXAMPLES["run"][24:35]
    cls = ["p-tree", "p-tree", "p-sym", "p-tree", "p-tree", "p-sym", "p-tree"] + [
        "p-sym"
    ] * 4
    w, g, x0 = 40, 4, 20
    b = byte_row(x0, 30, tree, cls, w=w, gap=g)
    groups = [
        (0, 1, "non-leaf"),
        (1, 3, "leaf a"),
        (3, 4, "non-leaf"),
        (4, 6, "leaf b"),
        (6, 11, "flat, d = 2: c d e f"),
    ]
    for k, (s, e, label) in enumerate(groups):
        b.append(
            bracket(
                x0 + s * (w + g) + 2,
                x0 + e * (w + g) - g - 2,
                72,
                label,
                ly=92 if k % 2 == 0 else 112,
            )
        )
    b.append(text(x0, 150, "opcode", "small"))
    b.append(rect(x0 + 52, 139, 14, 14, "p-tree", 3))
    b.append(text(x0 + 84, 150, "symbol", "small"))
    b.append(rect(x0 + 134, 139, 14, 14, "p-sym", 3))
    b += tree_drawing(560, 4, 0.9)
    for px, py, label, anchor in [
        (560 + 128 * 0.9, 4 + 22 * 0.9, "byte 0", "start"),
        (560 + 10 * 0.9, 4 + 128 * 0.9, "byte 1", "middle"),
        (560 + 198 * 0.9, 4 + 100 * 0.9, "byte 3", "start"),
        (560 + 120 * 0.9, 4 + 208 * 0.9, "byte 4", "middle"),
        (560 + 250 * 0.9, 4 + 208 * 0.9, "byte 6", "middle"),
    ]:
        b.append(text(px, py, label, "small", anchor))
    return fig(
        "The tree 01 00 61 01 00 62 02 63 64 65 66, root first, and the tree it describes",
        b,
        h=200,
    )


def directory_fig() -> str:
    data = EXAMPLES["run3"]
    nh, bodies = data[76:], data[68:76]
    b = []
    hx0, bx, step = 150, 150, 44
    b.append(text(20, 44, "node headers", "hd"))
    b += byte_row(hx0, 22, nh, ["p-nh"] * len(nh), w=40, gap=4)
    pairs = ["(0, 0)", "(6, 4)", "(7, 4)", "(7, 8 | RAW)"]
    offsets = [(0, 0), (6, 4), (7, 4), (7, 8)]
    px, pw = 150, 170
    b.append(text(20, 152, "directory", "hd"))
    for i, p in enumerate(pairs):
        b.append(cell(px + i * (pw + 10), 130, pw, 36, p, "p-dir"))
    b.append(text(20, 262, "bodies", "hd"))
    b += byte_row(bx, 240, bodies, ["p-body"] * 4 + ["p-raw"] * 4, w=40, gap=4)
    for i, (h, e) in enumerate(offsets):
        cx = px + i * (pw + 10) + pw / 2
        b.append(arrow(cx - 30, 128, hx0 + h * step + 1, 58, "ar thin acc-s"))
        b.append(arrow(cx + 30, 168, bx + e * step + 1, 236, "ar thin"))
    b.append(bracket(hx0 + 2, hx0 + 6 * step - 6, 70, "block 0", ly=88))
    b.append(text(hx0 + 7 * step + 12, 44, "block 1: 01, all zero", "small"))
    b.append(bracket(bx + 2, bx + 4 * step - 6, 288, "block 0: abacabadabaeabaf"))
    b.append(
        bracket(bx + 4 * step + 2, bx + 8 * step - 6, 288, "block 2: fedc, raw", ly=324)
    )
    b.append(
        text(bx + 8 * step + 16, 262, "block 1 (16 × a) has an empty body", "small")
    )
    b.append(
        text(
            20,
            360,
            "Each pair is the boundary between two blocks: pink arrows point into the node headers, grey ones into the bodies.",
            "small",
        )
    )
    b.append(
        text(20, 380, "Bit 31 of a body offset marks the block before it raw.", "small")
    )
    return fig(
        "Three 16-value blocks under the same tree: four directory pairs point into the node headers and bodies",
        b,
        h=392,
        example="run3",
    )


def segments_fig() -> str:
    b = []
    parts = [
        ("tree 0", "p-tree", 120),
        ("k = 2", "cell", 70),
        ("len · tree 1", "p-seg", 150),
        ("len · tree 2", "p-body", 150),
    ]
    x = 20
    for label, cls, w in parts:
        b.append(cell(x, 40, w, 36, label, cls, "mono small"))
        x += w + 4
    tree_cls = {0: "p-tree", 1: "p-seg", 2: "p-body"}
    ix = x + 20
    b.append(text(ix, 30, "one u16 tree index per block", "small"))
    for k, t in enumerate([0, 0, 1, 1, 2, 0]):
        cx = ix + k * 52
        b.append(cell(cx, 40, 48, 36, t, tree_cls[t]))
        b.append(text(cx + 24, 98, f"block {k}", "small", "middle"))
    b.append(
        text(
            20,
            130,
            "Each block decodes with the tree its index names; colours match each index to its tree.",
            "small",
        )
    )
    return fig(
        "Schematic: segment trees follow the first tree, then one tree index per block",
        b,
        h=146,
    )


def grid_fig() -> str:
    b = []

    def grid(x0, title, assigned_cls) -> None:
        b.append(text(x0, 24, title, "hd"))
        for v in range(256):
            r, c = divmod(v, 16)
            cls = assigned_cls(v)
            b.append(rect(x0 + c * 18, 34 + r * 18, 16, 16, cls, 2))
        for c in range(16):
            b.append(
                text(x0 + c * 18 + 8, 34 + 16 * 18 + 14, f"{c:x}", "small", "middle")
            )
        for r in range(16):
            b.append(text(x0 - 6, 34 + r * 18 + 13, f"{r:x}0", "small", "end"))

    def opcode(v: int) -> str:
        return "p-tree" if v <= 0x08 or 0x12 <= v <= 0x17 else "cell"

    def marker(v: int) -> str:
        if v <= 0x07:
            return "p-nh"
        if 0x80 <= v <= 0x8F or 0xC0 <= v <= 0xCF:
            return "p-rans"
        return "cell"

    grid(40, "tree opcode byte", opcode)
    grid(380, "bitmap marker byte", marker)
    fx = 720
    b.append(text(fx, 24, "feature bits", "hd"))
    for i in range(32):
        r, c = divmod(i, 8)
        b.append(
            rect(fx + c * 30, 34 + r * 30, 26, 26, "p-seg" if i == 0 else "cell", 3)
        )
        b.append(
            text(
                fx + c * 30 + 13,
                34 + r * 30 + 18,
                i,
                "small on" if i == 0 else "small",
                "middle",
            )
        )
    b.append(text(fx, 176, "bit 0: SEGMENT_TREES", "small"))
    b += legend(fx, 214, [("p-tree", "opcode")], step=100)
    b += legend(fx, 238, [("p-nh", "plain marker"), ("p-rans", "rANS")], step=120)
    b += legend(fx, 262, [("cell", "reserved: rejected")], step=200)
    return fig(
        "Assigned and reserved values of the tree opcode byte, the bitmap marker byte and the feature bits",
        b,
        h=346,
    )


# ---------------------------------------------------------------------------- page

CSS = """
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#0d0f16);--ink:light-dark(#14161a,#e8ecf5);--mute:light-dark(#555b66,#a9b1c4);--band:#141a2e;--panel:light-dark(#f1f2f6,#161b2b);--line:light-dark(#c9cfdb,#38405a);--acc:light-dark(#c40f53,#ff4d8d);
--hdr:light-dark(#4a4ac4,#8f8fff);--tree:light-dark(#8a3fb0,#b98ae0);--sym:light-dark(#b07bd0,#7c4fa0);--dir:light-dark(#0f7f81,#2cc4c6);--body:light-dark(#b86e00,#f2a93b);--nh:light-dark(#1f5fbf,#5b93ef);--raw:light-dark(#6d5f52,#b5a594);--flat:light-dark(#2e7d32,#66bb6a);--flat2:light-dark(#66a86a,#2f6b33);--sparse:light-dark(#5f8f00,#a4cf3a);--rans:light-dark(#c40f53,#ff4d8d);--rans2:light-dark(#e46a95,#a33a63);--seg:light-dark(#0f7f81,#2cc4c6);--root:light-dark(#1f5fbf,#5b93ef);--right:light-dark(#b86e00,#f2a93b)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
html{scroll-padding-top:24px}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Red Hat Text",system-ui,sans-serif;overflow-x:clip}
h1,h2{font-family:"Red Hat Display",system-ui,sans-serif;line-height:1.05;margin:0 0 .5em}
h1{font-size:clamp(34px,5vw,52px)}h2{font-size:clamp(24px,3vw,32px)}
p{max-width:70ch}code{font-family:"Red Hat Mono",ui-monospace,monospace;font-size:.92em;overflow-wrap:anywhere}
a{color:var(--acc)}
.band{padding-block:clamp(28px,4vw,56px);padding-inline:max(5vw,16px)}
.wrap{max-width:1240px;margin:0 auto}
.hero{background:var(--band);color:#fff;--bg:#141a2e;--ink:#fff;--mute:#c3cae0;--panel:#1d2540;--line:#56607e;--hdr:#8f8fff;--tree:#b98ae0;--sym:#7c4fa0;--dir:#2cc4c6;--body:#f2a93b;--nh:#5b93ef;--acc:#ff4d8d}
.hero p{color:var(--mute);font-size:17px}
section:nth-child(even of .band){background:var(--panel)}
nav{display:flex;gap:6px 18px;flex-wrap:wrap;margin-top:18px}nav a{color:#fff;font-weight:600;text-decoration:none;border-bottom:2px solid var(--acc)}
.fig{overflow-x:auto;margin:8px 0 18px}.fig svg{display:block;width:100%;min-width:640px;height:auto;color:var(--ink)}
svg text{fill:currentColor;font:14px "Red Hat Text",system-ui,sans-serif}
svg .mono{font-family:"Red Hat Mono",ui-monospace,monospace;font-size:15px}svg .big{font-size:19px}
svg .small{font-size:13px;fill:var(--mute)}svg .lab{font-weight:600;font-size:15px}svg .hd{font-weight:600;font-size:15px;fill:var(--mute)}
svg .on{fill:#fff}
.cell{fill:var(--bg);stroke:var(--line);stroke-width:1.2}
.pad{stroke:var(--line);stroke-width:1.2}
.p-hdr{fill:var(--hdr)}.p-tree{fill:var(--tree)}.p-sym{fill:var(--sym)}.p-dir{fill:var(--dir)}.p-body{fill:var(--body)}.p-nh{fill:var(--nh)}.p-raw{fill:var(--raw)}
.k-root{fill:var(--root)}.k-right{fill:var(--right)}.k-flat{fill:var(--flat)}.hl{fill:none;stroke:var(--acc);stroke-width:3}
.p-flat{fill:var(--flat)}.p-flat2{fill:var(--flat2)}.p-sparse{fill:var(--sparse)}.p-rans{fill:var(--rans)}.p-rans2{fill:var(--rans2)}.p-seg{fill:var(--seg)}
.ar{stroke:currentColor;stroke-width:1.5;fill:none}.thin{stroke-width:1;opacity:.7}.acc-s{stroke:var(--acc);color:var(--acc)}
table{border-collapse:collapse;margin-top:8px}th,td{text-align:left;padding:8px 14px 8px 0;border-bottom:1px solid var(--line);vertical-align:top}
.scroll{overflow-x:auto}
footer{color:var(--mute);font-size:14px}
.kicker{margin:0 0 6px;color:var(--acc);font-weight:600;font-size:13px;letter-spacing:.06em;text-transform:uppercase}
"""

SECTIONS: list[tuple[str, str, str, str]] = []


def section(anchor: str, part: str, title: str, body: str) -> None:
    SECTIONS.append((anchor, part, title, body))


def spec(anchor: str, name: str) -> str:
    return f'<a href="{SPEC}FORMAT.md#{anchor}">FORMAT.md, {esc(name)}</a>'


TREE = "Part 1 · the tree"
BYTES = "Part 2 · the bytes"
MORE = "Part 3 · options"

section(
    "start",
    TREE,
    "Start here: Huffman codes, then a wavelet tree",
    huffman_fig()
    + """<p>Huffman gives each symbol a code, its path through a tree, and writes the codes one after another,
so finding value i means decoding every value before it. A <b>wavelet tree</b> keeps the same tree and the
same bits but groups them by node: each node stores one bit for every value that passes through it.
Decoding becomes a few passes over packed bits, which SIMD runs fast, and a lookup or a filter reads only
the nodes on its path. pivco is a Huffman-shaped wavelet tree, with a cheap encoding for each node's bits.</p>""",
)

section(
    "tree",
    TREE,
    "One tree, three kinds of node",
    tree_fig()
    + """<p>The encoder counts each byte value and builds a Huffman tree from the counts, so frequent
symbols get short codes. A value's path from the root is its code. Values are cut into blocks of up to
32,768, and every block walks the same tree. What a node stores for a block depends on its kind:</p>
<div class="scroll"><table><tr><th>Node</th><th>Stores for each block</th></tr>
<tr><td><a href="#leaf">leaf</a></td><td>nothing</td></tr>
<tr><td><a href="#node">non-leaf</a></td><td>one bit per value that reaches it</td></tr>
<tr><td><a href="#flat">flat</a></td><td>one d-bit code per value that reaches it</td></tr></table></div>""",
)

section(
    "leaf",
    TREE,
    "A leaf stores nothing",
    leaf_fig()
    + """<p>Every value that reaches leaf <code>a</code> is an <code>a</code>, and the bits above the leaf already
say which positions those are, so the leaf adds nothing. A tree that is a single leaf describes a column
of one symbol, and every block of it is empty.</p>""",
)

section(
    "node",
    TREE,
    "A non-leaf node stores one bit per value",
    node_fig()
    + """<p>The root sees all 16 values and writes a bitmap: 0 sends a value left and 1 sends it right. Its right
child receives the 8 values that went right, in order, and writes its own bitmap; the 4 values it sends
right go on to the flat node. A node that receives no values writes nothing.</p>
<p>Each non-leaf node adds an entry to the block's <b>node headers</b>: a marker byte saying how its bitmap
is coded, then <code>n_right</code>, its count of 1 bits, unless both its children are leaves. Its bitmap goes in
the block's <b>body</b>. Both follow the tree root first, so a reader skips a subtree by reading only its
header entries. """
    + spec("block-payload", "Block payload")
    + ".</p>",
)

section(
    "bitmaps",
    TREE,
    "Each bitmap is coded one of six ways",
    marker_fig()
    + """<div class="scroll"><table><tr><th>Marker</th><th>Bitmap</th><th>Body</th></tr>
<tr><td><code>00</code></td><td>raw</td><td><code>ceil(n / 8)</code> bytes, low bit first</td></tr>
<tr><td><code>01</code>, <code>02</code></td><td>all zero, all one</td><td>nothing</td></tr>
<tr><td><code>03</code>, <code>04</code></td><td>sparse ones, sparse zeros</td><td>a pad to 2, then ascending <code>u16</code> positions; needs <code>64·count ≤ n</code></td></tr>
<tr><td><code>05</code>, <code>06</code>, <code>07</code></td><td>masked: other bytes are <code>00</code>, are <code>ff</code>, or repeat</td><td>a bit per bitmap byte saying whether it is stored, then the <code>count</code> stored bytes</td></tr>
<tr><td><code>80</code> to <code>8f</code>, <code>c0</code> to <code>cf</code></td><td>rANS, table 0 to 15, flip 0 or 1</td><td>a pad to 4, 32 <code>u32</code> lane states, then <code>u16</code> renormalization words</td></tr></table></div>
<p>rANS codes the bitmap's bytes in stripes of 32, one byte per lane, with a static table for a
minority-bit probability of (table + 1) / 64; <code>flip</code> inverts the bits first. """
    + spec("bitmaps", "Bitmaps")
    + ".</p>",
)

section(
    "flat",
    TREE,
    "A flat node stores a fixed-width code per value",
    flat_fig()
    + """<p>When all 2<sup>d</sup> leaves under a node sit at the same depth, the tree stores them as one flat
node. Instead of d levels of bitmaps it writes each value's d-bit code, packed low bit first: c, d, e and f
are codes 0 to 3 and fill one byte, <code>e4</code>. A flat node has no header entry; its body is exactly
<code>ceil(n·d / 8)</code> bytes.</p>
<p>A <b>vertical</b> flat node packs full tiles of 64·R values, R = 8 / gcd(8, d), so that every SIMD lane
extracts a row with the same shift and mask; values after the last full tile are packed as above. """
    + spec("flat-code-layouts", "Flat code layouts")
    + ".</p>",
)

section(
    "container",
    BYTES,
    "The file has five parts",
    container_fig()
    + """<p>A container is a header, the tree, a directory of offsets, and two buffers that every block shares:
the <b>bodies</b>, holding bitmaps and flat codes, and the <b>node headers</b>. Our one block's body is
<code>aa aa aa e4</code> and its node headers are <code>00 08 00 00 04 00</code>, as above. A host such as
Vortex can keep the directory, bodies and node headers as three separate buffers instead.</p>""",
)

section(
    "header",
    BYTES,
    "The header: 24 bytes, every field aligned",
    header_fig()
    + """<p>Fields are little-endian and naturally aligned. Byte 4 is the oldest format version that can read
the stream. Readers reject an unknown version, a non-zero reserved byte, a feature bit they do not
support, and a block size outside 1 to 32,768. With <code>B = ceil(len / block_size)</code> blocks, only
the last can be short. """
    + spec("byte-container", "Byte container")
    + ".</p>",
)

section(
    "tree-bytes",
    BYTES,
    "The tree is written once, root first",
    tree_bytes_fig()
    + """<div class="scroll"><table><tr><th>Opcode</th><th>Node</th><th>Followed by</th></tr>
<tr><td><code>00</code></td><td>leaf</td><td>its symbol</td></tr>
<tr><td><code>01</code></td><td>non-leaf</td><td>left subtree, then right subtree</td></tr>
<tr><td><code>02</code> to <code>08</code></td><td>flat, d = opcode</td><td>2<sup>d</sup> symbols in code order</td></tr>
<tr><td><code>12</code> to <code>17</code></td><td>vertical flat, d = opcode − 0x10</td><td>2<sup>d</sup> symbols in code order</td></tr></table></div>
<p>Depth is at most 11, a symbol appears once at most, and the directory starts at the next multiple
of 4. """
    + spec("tree", "Tree")
    + ".</p>",
)

section(
    "directory",
    BYTES,
    "The directory points each block into both buffers",
    directory_fig()
    + """<p>The directory holds <code>B + 1</code> pairs of <code>u32</code>: a node-header offset and a body offset,
each counted from the start of its own buffer. Block b reads the bytes between pair b and pair b + 1.
Here the second block is 16 × <code>a</code>, so its root bitmap is all zero: one header byte,
<code>01</code>, and no body. A block whose coded form would not beat its raw bytes is stored <b>raw</b>: bit 31
of the next body offset is set and its body is the values themselves, padded to 4. """
    + spec("block-directory", "Block directory")
    + ".</p>",
)

section(
    "segments",
    MORE,
    "Segment trees let blocks switch trees",
    segments_fig()
    + """<p>With feature bit 0 set, the first tree is followed by a count <code>k ≥ 1</code>, <code>k</code> more trees each
with a <code>u16</code> length, and a <code>u16</code> tree index for every block. The encoder gives a run of blocks
its own tree only when that saves more than the tree costs. """
    + spec("segment-trees", "Segment trees")
    + ".</p>",
)

section(
    "extend",
    MORE,
    "Room to grow without breaking v1",
    grid_fig()
    + """<p>Readers check everything they read and reject every value they do not know, so an old reader fails
loudly instead of decoding wrong values. A new kind of tree node takes a new opcode, a new bitmap codec a
new marker, and anything an old reader would misread a feature bit. Version 1 is defined but not frozen
yet: until it is, a change updates <code>FORMAT.md</code> and <code>EXAMPLES.md</code> and regenerates this
page. """
    + spec("extension-rules", "Extension rules")
    + ".</p>",
)


def page() -> str:
    nav = "".join(
        f'<a href="#{a}">{esc(t.split(":")[0])}</a>' for a, _, t, _ in SECTIONS
    )
    sections = "".join(
        f'<section class="band" id="{a}"><div class="wrap"><p class="kicker">{esc(p)}</p>'
        f"<h2>{esc(t)}</h2>{body}</div></section>"
        for a, p, t, body in SECTIONS
    )
    return f"""<!DOCTYPE html>
<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
Generated by scripts/format_diagrams.py. Do not edit by hand.
-->
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>pivco format v1</title>
<meta name="description" content="An illustrated guide to the PIVCO v1 wire format: from Huffman codes to a wavelet tree, its leaf, non-leaf and flat nodes, and the bytes of a container, drawn from real encoder output.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Red+Hat+Display:wght@700&family=Red+Hat+Mono:wght@500&family=Red+Hat+Text:wght@400;600&display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
<header class="band hero"><div class="wrap">
<h1>pivco format v1</h1>
<p>pivco stores a column of bytes as a Huffman-shaped wavelet tree. This page follows one column of 16
values, <code>abacabadabaeabaf</code>, from its tree down to every byte of its 62-byte container. Every byte
drawn is real encoder output.</p>
<nav>{nav}</nav>
</div></header>
{sections}
<footer class="band"><div class="wrap">Source of truth: <a href="{SPEC}FORMAT.md"><code>FORMAT.md</code></a> and
<a href="{SPEC}EXAMPLES.md"><code>EXAMPLES.md</code></a> in spiraldb/pivco. Generated by
<code>scripts/format_diagrams.py</code>; the <code>format_guide_shows_real_bytes</code> test checks every byte it
draws against the encoder. Inspect any stream byte by byte in the <a href="https://pivco.spiraldb.com">format viewer</a>.</div></footer>
</body></html>
"""


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page())
    print(
        f"wrote {OUT.relative_to(Path.cwd()) if OUT.is_relative_to(Path.cwd()) else OUT}"
    )
