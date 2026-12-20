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


# Real encoder output, checked by src/tests/guide.rs.
EXAMPLES = {
    # compress_bytes(&b"abac".repeat(8), ByteOptions::ph().with_block_size(32_768))
    "abac8": hx(
        "50 56 43 4f 01 00 00 80 20 00 00 00 00 00 00 00 00 00 00 00 08 00 00 00"
        " 01 00 61 01 00 62 00 63 00 00 00 00 00 00 00 00 04 00 00 00 08 00 00 00"
        " aa aa aa aa aa aa 00 00 00 10 00 00"
    ),
    # compress_bytes(b"abacbcbcaaaa", ByteOptions::ph().with_block_size(4))
    "multi": hx(
        "50 56 43 4f 01 00 04 00 0c 00 00 00 00 00 00 00 00 00 00 00 08 00 00 00"
        " 01 00 61 01 00 62 00 63 00 00 00 00 00 00 00 00 00 00 00 00 04 00 00 80"
        " 00 00 00 00 08 00 00 80 01 00 00 00 08 00 00 00 61 62 61 63 62 63 62 63 01"
    ),
    # Under the tree fitted to `abac` (PH), encode_block writes headers, then body.
    "abac-block": hx("00 02 00 00 0a 02 00 00"),
    "bcbc-block": hx("02 00 0a 00 00 00"),
    # Under the flat tree fitted to `abcd` (PH), encode_block writes an empty header span.
    "abcd-flat-block": hx("e4 00 00 00"),
    # EncodedBytes::encode(input, ByteOptions::pha()): headers(), then bodies().
    "sparse": hx("03 01 00 40 00 00 00"),
    "rans": hx(
        "83 b4 00"
        + " 3c 37 02 00 ae 4c 26 00 9d 2b 2a 22 bb c5 24 00 69 44 02 00" * 6
        + " 3c 37 02 00 ae 4c 26 00"
        + " 85 54" * 7
        + " 4c a1" * 6
        + " 5a 5a 78 17" * 6
        + " 5a 5a"
    ),
}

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
    (24, 32, "p-tree"),
    (32, 48, "p-dir"),
    (48, 54, "p-body"),
    (54, 56, "pad"),
    (56, 60, "p-nh"),
]


def hero() -> str:
    b = []
    vals = "abacabac"
    b.append(text(20, 44, "values", "hd"))
    b.append(text(20, 94, "root bits", "hd"))
    b.append(text(20, 164, "right child", "hd"))
    b.append(text(20, 214, "right bits", "hd"))
    x0, w, g = 140, 32, 6
    right = []
    for i, v in enumerate(vals):
        x = x0 + i * (w + g)
        b.append(cell(x, 22, w, 32, v, "cell", "mono big"))
        bit = 0 if v == "a" else 1
        b.append(cell(x, 72, w, 32, bit, "p-body" if bit else "cell"))
        if bit:
            right.append((i, v, x))
    b.append(text(x0 + 8 * (w + g) + 4, 44, "… ×4, 32 values", "small"))
    b.append(text(x0 + 8 * (w + g) + 4, 94, "LSB first: aa aa aa aa", "small"))
    for j, (i, v, x) in enumerate(right):
        tx = x0 + j * (w + g)
        b.append(arrow(x + w / 2, 106, tx + w / 2, 140, "ar thin"))
        b.append(cell(tx, 142, w, 32, v, "cell", "mono big"))
        bit = 0 if v == "b" else 1
        b.append(cell(tx, 192, w, 32, bit, "p-body" if bit else "cell"))
    b.append(text(x0 + 4 * (w + g) + 4, 164, "16 values went right", "small"))
    b.append(text(x0 + 4 * (w + g) + 4, 214, "aa aa", "small"))
    # The tree.
    b.append(line(790, 52, 700, 120, "ar"))
    b.append(line(810, 52, 900, 120, "ar"))
    b.append(line(890, 150, 850, 196, "ar"))
    b.append(line(910, 150, 950, 196, "ar"))
    b.append(text(735, 84, "0", "small"))
    b.append(text(862, 84, "1", "small"))
    b.append(text(858, 178, "0", "small"))
    b.append(text(938, 178, "1", "small"))
    b.append('<circle cx="800" cy="38" r="16" class="p-tree"/>')
    b.append('<circle cx="900" cy="134" r="16" class="p-tree"/>')
    b.append(cell(682, 120, 36, 32, "a", "cell", "mono big"))
    b.append(cell(832, 196, 36, 32, "b", "cell", "mono big"))
    b.append(cell(932, 196, 36, 32, "c", "cell", "mono big"))
    b.append(text(830, 30, "root", "small"))
    # The container.
    data = EXAMPLES["abac8"]
    cls = classes_for(60, CONTAINER_SPANS)
    b.append(text(20, 278, "the 60-byte container", "hd"))
    b += byte_row(20, 292, data[:30], cls[:30], w=30, gap=2)
    b += byte_row(20, 330, data[30:], cls[30:], w=30, gap=2)
    b += legend(
        20,
        392,
        [
            ("p-hdr", "header 24 B"),
            ("p-tree", "tree 8 B"),
            ("p-dir", "directory 16 B"),
            ("p-body", "bodies 8 B"),
            ("p-nh", "node headers 4 B"),
            ("pad", "padding and reserved"),
        ],
        step=160,
    )
    return fig(
        "abac repeated eight times: root bits send b and c right, the right node's bits split b from c, "
        "and the 60-byte container stores header, tree, directory, bodies and node headers",
        b,
        h=410,
        example="abac8",
    )


def header_fig() -> str:
    data = EXAMPLES["abac8"][:24]
    cls = classes_for(24, [(0, 24, "p-hdr"), (5, 6, "pad"), (22, 24, "pad")])
    w, g, x0 = 38, 2, 20
    b = byte_row(x0, 20, data, cls, w=w, gap=g)
    groups = [
        (0, 4, "magic PVCO"),
        (4, 5, "version 1"),
        (5, 6, "reserved"),
        (6, 8, "block_size 32,768"),
        (8, 16, "len 32"),
        (16, 20, "features 0"),
        (20, 22, "tree_len 8"),
        (22, 24, "reserved"),
    ]
    for k, (s, e, label) in enumerate(groups):
        x1, x2 = x0 + s * (w + g) + 2, x0 + e * (w + g) - g - 2
        b.append(bracket(x1, x2, 62, label, ly=82 if k % 2 == 0 else 104))
    for off in (0, 4, 6, 8, 16, 20, 24):
        b.append(
            text(x0 + off * (w + g), 132, off, "small", "middle" if off else "start")
        )
    return fig(
        "The 24 header bytes of the worked example, by field", b, h=140, example="abac8"
    )


def tree_fig() -> str:
    tree = EXAMPLES["abac8"][24:32]
    cls = ["p-tree", "p-tree", "p-sym", "p-tree", "p-tree", "p-sym", "p-tree", "p-sym"]
    w, g, x0 = 44, 4, 20
    b = byte_row(x0, 30, tree, cls, w=w, gap=g)
    groups = [
        (0, 1, "internal"),
        (1, 3, "leaf 'a'"),
        (3, 4, "internal"),
        (4, 6, "leaf 'b'"),
        (6, 8, "leaf 'c'"),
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
    # Drawn tree with the byte offset of each node.
    b.append(line(690, 46, 610, 106, "ar"))
    b.append(line(710, 46, 790, 106, "ar"))
    b.append(line(780, 138, 740, 176, "ar"))
    b.append(line(800, 138, 840, 176, "ar"))
    b.append('<circle cx="700" cy="32" r="16" class="p-tree"/>')
    b.append('<circle cx="790" cy="122" r="16" class="p-tree"/>')
    b.append(cell(592, 106, 36, 32, "a", "cell", "mono big"))
    b.append(cell(722, 176, 36, 32, "b", "cell", "mono big"))
    b.append(cell(822, 176, 36, 32, "c", "cell", "mono big"))
    b.append(text(724, 36, "byte 0", "small"))
    b.append(text(560, 126, "byte 1", "small", "end"))
    b.append(text(814, 126, "byte 3", "small"))
    b.append(text(740, 226, "byte 4", "small", "middle"))
    b.append(text(840, 226, "byte 6", "small", "middle"))
    return fig(
        "The tree 01 00 61 01 00 62 00 63 in pre-order, and the tree it describes",
        b,
        h=236,
    )


def flat_fig() -> str:
    b = []
    b.append(text(20, 30, "tree", "hd"))
    b += byte_row(
        20, 40, [0x02, 0x61, 0x62, 0x63, 0x64], ["p-tree"] + ["p-sym"] * 4, w=36, gap=4
    )
    b.append(bracket(22, 54, 82, "d = 2"))
    b.append(bracket(62, 214, 82, "codes 00 01 10 11 → a b c d"))
    b.append(text(20, 140, "block abcd: body", "hd"))
    b += byte_row(
        20,
        150,
        EXAMPLES["abcd-flat-block"],
        ["p-flat", "pad", "pad", "pad"],
        w=36,
        gap=4,
    )
    bits = [1, 1, 1, 0, 0, 1, 0, 0]
    bx = 20
    b.append(text(bx, 216, "e4, bit 7 to bit 0", "small"))
    for i, bit in enumerate(bits):
        b.append(
            cell(
                bx + i * 30,
                224,
                28,
                28,
                bit,
                "p-flat" if (i // 2) % 2 == 0 else "p-flat2",
            )
        )
    for k, sym in enumerate("dcba"):
        b.append(
            bracket(bx + k * 60 + 2, bx + k * 60 + 56, 260, f"{sym} · pos {3 - k}")
        )
    # Vertical tile, three-bit codes: lane 0's three bytes.
    vx = 470
    b.append(text(vx, 30, "vertical tile, depth 3: lane 0's bytes", "hd"))
    owner = []
    for code in range(8):
        owner += [code] * 3
    for r, name in enumerate("ABC"):
        y = 44 + r * 44
        b.append(text(vx, y + 22, f"{name}[0]", "mono", "start"))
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
        b.append(text(vx + 60 + 8 * 34 + 8, y + 22, "bits 7 … 0", "small"))
    b.append(
        text(
            vx,
            200,
            "Each cell is one bit, labelled with the code it belongs to.",
            "small",
        )
    )
    b.append(
        text(
            vx,
            220,
            "Lane l holds codes l, l + 64, … l + 448; byte k of every lane",
            "small",
        )
    )
    b.append(
        text(
            vx,
            240,
            "is stored together, so a row is one shift and mask in every lane.",
            "small",
        )
    )
    return fig(
        "A depth-2 flat tree packs abcd into the byte e4; a depth-3 vertical tile spreads eight codes over three bytes of one lane",
        b,
        h=290,
        example="abcd-flat-block",
    )


def walk_fig() -> str:
    b = []
    x0, w, g = 140, 34, 6
    b.append(text(20, 42, "values", "hd"))
    b.append(text(20, 92, "root bits", "hd"))
    b.append(text(20, 162, "right child", "hd"))
    b.append(text(20, 212, "right bits", "hd"))
    j = 0
    for i, v in enumerate("abac"):
        x = x0 + i * (w + g)
        b.append(cell(x, 20, w, 32, v, "cell", "mono big"))
        bit = int(v != "a")
        b.append(cell(x, 70, w, 32, bit, "p-body" if bit else "cell"))
        if bit:
            tx = x0 + j * (w + g)
            b.append(arrow(x + w / 2, 104, tx + w / 2, 138, "ar thin"))
            b.append(cell(tx, 140, w, 32, v, "cell", "mono big"))
            rb = int(v == "c")
            b.append(cell(tx, 190, w, 32, rb, "p-body" if rb else "cell"))
            j += 1
    b.append(text(x0 + 4 * (w + g) + 6, 92, "0b1010 = 0a", "small"))
    b.append(text(x0 + 2 * (w + g) + 6, 212, "0b10 = 02", "small"))
    # The two spans.
    sx = 520
    data = EXAMPLES["abac-block"]
    b.append(text(sx, 42, "node headers", "hd"))
    b += byte_row(sx, 52, data[:4], ["p-nh"] * 4, w=40, gap=4)
    b.append(bracket(sx + 2, sx + 38, 94, "root: raw"))
    b.append(bracket(sx + 46, sx + 126, 94, "n_right = 2", ly=134))
    b.append(bracket(sx + 134, sx + 170, 94, "right: raw"))
    b.append(text(sx, 172, "body", "hd"))
    b += byte_row(sx, 182, data[4:], ["p-body", "p-body", "pad", "pad"], w=40, gap=4)
    b.append(bracket(sx + 2, sx + 38, 224, "root bits"))
    b.append(bracket(sx + 46, sx + 82, 224, "right bits", ly=262))
    b.append(bracket(sx + 90, sx + 170, 224, "pad to 4"))
    b.append(text(sx + 200, 72, "The right node's children are both leaves,", "small"))
    b.append(text(sx + 200, 90, "so its n_right is not stored.", "small"))
    return fig(
        "Encoding the block abac: the root bitmap 0a, the right node's bitmap 02, and the two spans they land in",
        b,
        h=272,
        example="abac-block",
    )


def marker_fig() -> str:
    b = []
    b.append(text(20, 26, "marker 0x83", "hd"))
    bits = [1, 0, 0, 0, 0, 0, 1, 1]
    for i, bit in enumerate(bits):
        x = 20 + i * 46
        b.append(text(x + 21, 50, 7 - i, "small", "middle"))
        b.append(cell(x, 56, 42, 34, bit, "p-nh"))
    b.append(bracket(22, 60, 100, "rANS"))
    b.append(bracket(68, 106, 100, "flip 0", ly=138))
    b.append(bracket(114, 198, 100, "variant 0"))
    b.append(bracket(206, 382, 100, "table 3: p = 4/64", ly=138))
    rows = [
        (
            "all one: bcbc",
            "bcbc-block",
            2,
            ["p-nh", "p-nh"],
            ["p-body", "pad", "pad", "pad"],
        ),
        (
            "sparse ones: one b in 128",
            "sparse",
            3,
            ["p-nh"] * 3,
            ["p-sparse", "p-sparse", "pad", "pad"],
        ),
    ]
    y = 200
    b.append(text(250, y - 14, "node headers", "hd"))
    b.append(text(520, y - 14, "body", "hd"))
    for label, key, nh, hcls, bcls in rows:
        data = EXAMPLES[key]
        b.append(text(20, y + 22, label, "lab"))
        b += byte_row(250, y, data[:nh], hcls, w=34, gap=3)
        b += byte_row(520, y, data[nh:], bcls, w=34, gap=3)
        y += 48
    b.append(
        text(700, 222, "02: every value goes right; 00: raw right bitmap", "small")
    )
    b.append(text(700, 270, "03, count 1; position 64 = 40 00", "small"))
    data = EXAMPLES["rans"]
    b.append(text(20, y + 22, "rANS: 103 ones in 2,048", "lab"))
    b += byte_row(250, y, data[:3], ["p-nh"] * 3, w=34, gap=3)
    body = data[3:]
    b += byte_row(520, y, body[:4] + ["…"], ["p-rans"] * 4 + ["cell"], w=34, gap=3)
    b += byte_row(
        720, y, body[128:132] + ["…"], ["p-rans2"] * 4 + ["cell"], w=34, gap=3
    )
    b.append(bracket(522, 702, y + 42, "32 u32 lane states, 128 B"))
    b.append(bracket(722, 902, y + 42, "26 u16 words, 52 B"))
    b.append(bracket(252, 360, y + 42, "coded_len 180"))
    return (
        fig(
            "A rANS marker byte by bits, and the header and body bytes of an all-one, a sparse and a rANS bitmap",
            b,
            h=y + 72,
        )
        + fig_check("bcbc-block")
        + fig_check("sparse")
        + fig_check("rans")
    )


def fig_check(example: str) -> str:
    """A hidden marker for bytes a figure draws only in part."""
    data = " ".join(f"{b:02x}" for b in EXAMPLES[example])
    return f'<span hidden data-example="{example}" data-bytes="{data}"></span>'


def directory_fig() -> str:
    data = EXAMPLES["multi"]
    b = []
    hx0, bx, bw = 150, 150, 44
    b.append(text(20, 44, "node headers", "hd"))
    b += byte_row(hx0, 22, data[72:], ["p-nh"], w=40, gap=4)
    b.append(
        text(
            hx0 + 54,
            44,
            "block 2: all zero; blocks 0 and 1 are raw and have none",
            "small",
        )
    )
    pairs = ["(0, 0)", "(0, 4 | RAW)", "(0, 8 | RAW)", "(1, 8)"]
    px, pw = 150, 170
    b.append(text(20, 152, "directory", "hd"))
    for i, p in enumerate(pairs):
        b.append(cell(px + i * (pw + 10), 130, pw, 36, p, "p-dir"))
    b.append(text(20, 262, "bodies", "hd"))
    b += byte_row(bx, 240, data[64:72], ["p-raw"] * 8, w=bw - 4, gap=4)
    offsets = [(0, 0), (0, 4), (0, 8), (1, 8)]
    for i, (h, e) in enumerate(offsets):
        cx = px + i * (pw + 10) + pw / 2
        b.append(arrow(cx - 30, 128, hx0 + h * 44 + 1, 58, "ar thin acc-s"))
        b.append(arrow(cx + 30, 168, bx + e * bw + 1, 236, "ar thin"))
    b.append(bracket(bx + 2, bx + 4 * bw - 6, 288, "block 0, raw"))
    b.append(bracket(bx + 4 * bw + 2, bx + 8 * bw - 6, 288, "block 1, raw"))
    b.append(text(bx + 8 * bw + 16, 262, "block 2: empty body", "small"))
    b.append(
        text(
            20,
            340,
            "Pink arrows are header offsets and grey arrows body offsets: each pair is the boundary between two blocks.",
            "small",
        )
    )
    b.append(
        text(20, 360, "Bit 31 of a body offset marks the block before it raw.", "small")
    )
    return fig(
        "The directory of abacbcbcaaaa in four-byte blocks: four pairs point into the node headers and bodies",
        b,
        h=372,
        example="multi",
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


def hosts_fig() -> str:
    b = []
    b.append(text(20, 30, "container: BytesView::parse", "hd"))
    parts = [
        ("header", "p-hdr", 90),
        ("tree", "p-tree", 70),
        ("directory", "p-dir", 120),
        ("bodies", "p-body", 150),
        ("headers", "p-nh", 90),
    ]
    x, at = 20, {}
    for label, cls, w in parts:
        b.append(cell(x, 42, w, 36, label, cls, "small"))
        at[label] = x + w / 2
        x += w + 3
    b.append(text(20, 214, "host: BytesView::try_new", "hd"))
    host = [
        ("metadata: len, block_size, trees", "cell", 270),
        ("directory", "p-dir", 120),
        ("bodies", "p-body", 150),
        ("headers", "p-nh", 90),
    ]
    x = 20
    for label, cls, w in host:
        b.append(cell(x, 152, w, 36, label, cls, "small"))
        if label in at:
            b.append(arrow(at[label], 80, x + w / 2, 148, "ar thin"))
        x += w + 24
    b.append(arrow(at["header"], 80, 100, 148, "ar thin"))
    b.append(arrow(at["tree"], 80, 180, 148, "ar thin"))
    b.append(
        text(
            20,
            240,
            "Each buffer can live anywhere, at any alignment. Offsets count from the start of each buffer.",
            "small",
        )
    )
    return fig(
        "The same directory, bodies and headers, inside one container or as three host buffers",
        b,
        h=252,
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
        if v <= 0x04:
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
--hdr:light-dark(#4a4ac4,#8f8fff);--tree:light-dark(#8a3fb0,#b98ae0);--sym:light-dark(#b07bd0,#7c4fa0);--dir:light-dark(#0f7f81,#2cc4c6);--body:light-dark(#b86e00,#f2a93b);--nh:light-dark(#1f5fbf,#5b93ef);--raw:light-dark(#6d5f52,#b5a594);--flat:light-dark(#2e7d32,#66bb6a);--flat2:light-dark(#66a86a,#2f6b33);--sparse:light-dark(#5f8f00,#a4cf3a);--rans:light-dark(#c40f53,#ff4d8d);--rans2:light-dark(#e46a95,#a33a63);--seg:light-dark(#0f7f81,#2cc4c6)}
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
.p-flat{fill:var(--flat)}.p-flat2{fill:var(--flat2)}.p-sparse{fill:var(--sparse)}.p-rans{fill:var(--rans)}.p-rans2{fill:var(--rans2)}.p-seg{fill:var(--seg)}
.ar{stroke:currentColor;stroke-width:1.5;fill:none}.thin{stroke-width:1;opacity:.7}.acc-s{stroke:var(--acc);color:var(--acc)}
table{border-collapse:collapse;margin-top:8px}th,td{text-align:left;padding:8px 14px 8px 0;border-bottom:1px solid var(--line);vertical-align:top}
.scroll{overflow-x:auto}
footer{color:var(--mute);font-size:14px}
"""

SECTIONS: list[tuple[str, str, str]] = []


def section(anchor: str, title: str, body: str) -> None:
    SECTIONS.append((anchor, title, body))


def spec(anchor: str, name: str) -> str:
    return f'<a href="{SPEC}FORMAT.md#{anchor}">FORMAT.md, {esc(name)}</a>'


section(
    "header",
    "The header: 24 bytes, every field aligned",
    header_fig()
    + """<p>The header is 8-byte aligned and every field in it is naturally aligned and little-endian.
Byte 4 is the oldest format version that can read the stream. Readers reject an unknown version,
a non-zero reserved byte, a feature bit they do not support, and a block size outside 1 to 32,768.</p>
<div class="scroll"><table><tr><th>Offset</th><th>Field</th><th>Values</th></tr>
<tr><td>0</td><td><code>PVCO</code></td><td>magic</td></tr>
<tr><td>4</td><td>version</td><td>1</td></tr>
<tr><td>6</td><td><code>block_size: u16</code></td><td>1 to 32,768 values per block</td></tr>
<tr><td>8</td><td><code>len: u64</code></td><td>decoded bytes</td></tr>
<tr><td>16</td><td><code>features: u32</code></td><td>bit 0 <code>SEGMENT_TREES</code>; all others reserved</td></tr>
<tr><td>20</td><td><code>tree_len: u16</code></td><td>bytes of the first tree</td></tr>
<tr><td>5, 22</td><td>reserved</td><td>0</td></tr></table></div>
<p>With <code>B = ceil(len / block_size)</code> blocks, only the last can be short. An empty stream
ends after its tree, <code>00 00</code>: 26 bytes in all. """
    + spec("byte-container", "Byte container")
    + ".</p>",
)

section(
    "tree",
    "The tree is written once, in pre-order",
    tree_fig()
    + """<p>Each node is an opcode followed by what that opcode says. The left-to-right order of the leaves is
each symbol's rank, and a symbol's path from the root is its code: here <code>a</code> is 0, <code>b</code> is 10 and
<code>c</code> is 11.</p>
<div class="scroll"><table><tr><th>Opcode</th><th>Node</th><th>Followed by</th></tr>
<tr><td><code>00</code></td><td>leaf</td><td>its symbol</td></tr>
<tr><td><code>01</code></td><td>internal</td><td>left subtree, then right subtree</td></tr>
<tr><td><code>02</code> to <code>08</code></td><td>flat, depth d = opcode</td><td>2<sup>d</sup> symbols in code order; codes packed horizontally</td></tr>
<tr><td><code>12</code> to <code>17</code></td><td>vertical flat, d = opcode − 0x10</td><td>the same symbol table; full tiles packed in 64 lanes</td></tr></table></div>
<p>Depth is at most 11, counting a flat subtree's depth, every symbol appears once at most, and no bytes
follow the root. A single leaf <code>00 s</code> is a stream of one symbol, whose blocks are empty. """
    + spec("tree", "Tree")
    + ".</p>",
)

section(
    "flat",
    "Flat subtrees trade bitmaps for fixed-width codes",
    flat_fig()
    + """<p>When all 2<sup>d</sup> leaves under a node sit at the same depth, the tree can store them as one flat
node: each value becomes a d-bit code and the node writes no header entry and no bitmaps, exactly
<code>ceil(n·d / 8)</code> bytes. Horizontal nodes pack code i at bit i·d, low bit first.</p>
<p>Vertical nodes (<code>12</code> to <code>17</code>) pack full tiles of 64·R values, R = 8 / gcd(8, d), so that every
SIMD lane extracts a row with the same shift and mask. Values left over after the last tile are packed
horizontally from the next byte, and tiles never cross nodes or blocks. """
    + spec("flat-code-layouts", "Flat code layouts")
    + ".</p>",
)

section(
    "walk",
    "Each block walks the tree: one bitmap per internal node",
    walk_fig()
    + """<p>Every internal node that receives values writes a bitmap: 0 sends a value left and 1 sends it right,
in order. It then visits its left child with the zeros and its right child with the ones. A node that
receives no values writes nothing, and a leaf never writes.</p>
<p>Markers and counts go to the block's <b>node headers</b>; bitmaps and flat codes go to its <b>body</b>, in the
same pre-order. A node stores <code>n_right</code> unless both its children are leaves. Because a node's body
length follows from its marker, its <code>n</code> and its header fields, a reader skips a subtree by walking
only its header entries. """
    + spec("block-payload", "Block payload")
    + ".</p>",
)

section(
    "bitmaps",
    "Bitmaps pick the cheapest of five encodings",
    marker_fig()
    + """<div class="scroll"><table><tr><th>Marker</th><th>Bitmap</th><th>Body</th></tr>
<tr><td><code>00</code></td><td>raw</td><td><code>ceil(n / 8)</code> bytes, low bit first</td></tr>
<tr><td><code>01</code>, <code>02</code></td><td>all zero, all one</td><td>nothing</td></tr>
<tr><td><code>03</code>, <code>04</code></td><td>sparse ones, sparse zeros</td><td>a pad to 2, then ascending <code>u16</code> positions; needs <code>64·count ≤ n</code></td></tr>
<tr><td><code>80</code> to <code>8f</code>, <code>c0</code> to <code>cf</code></td><td>rANS, table 0 to 15, flip 0 or 1</td><td>a pad to 4, 32 <code>u32</code> lane states, then <code>u16</code> renormalization words</td></tr></table></div>
<p>A sparse bitmap whose node has a non-leaf child takes its count from <code>n_right</code>; otherwise it stores
the count. rANS codes the bitmap's bytes in stripes of 32, one byte per lane, with a static table for a
minority-bit probability of (table + 1) / 64, and <code>flip</code> inverts the bits first. """
    + spec("bitmaps", "Bitmaps")
    + ".</p>",
)

section(
    "directory",
    "The directory points into two buffers",
    directory_fig()
    + """<p>The directory holds <code>B + 1</code> pairs of <code>u32</code>: a header offset and a body offset, each counted
from the start of its own buffer. Block b reads the bytes between pair b and pair b + 1, and the last pair
gives both buffers' lengths. Body offsets are multiples of 4, and neither sequence decreases.</p>
<p>A block whose coded form would not beat its raw bytes is stored <b>raw</b>: bit 31 of the next body offset
is set, its body is the input padded to 4, and it has no header bytes. A slice of a stream just slices the
directory, so its first pair need not be <code>(0, 0)</code>. """
    + spec("block-directory", "Block directory")
    + ".</p>",
)

section(
    "segments",
    "Segment trees let blocks switch trees",
    segments_fig()
    + """<p>With feature bit 0 set, the first tree is followed by a count <code>k ≥ 1</code>, <code>k</code> more trees each
with a <code>u16</code> length, and a <code>u16</code> tree index for every block. The encoder groups blocks into
segments and gives a segment its own tree only when that saves more than the tree costs. Streams of one
segment or less never set the bit. """
    + spec("segment-trees", "Segment trees")
    + ".</p>",
)

section(
    "hosts",
    "Hosts can keep the three buffers apart",
    hosts_fig()
    + """<p>The container is one way to store a stream. A host can keep the directory, node headers and bodies
as separate buffers, with the length, block size and trees in its own metadata, and borrow them with
<code>BytesView::try_new</code>. Vortex's <code>vortex.pivco</code> array stores them as its three buffers, with an
optional validity child.</p>""",
)

section(
    "validate",
    "Readers check what they read",
    """<p>Parsing checks the header, every tree and the whole directory once. Decoding a block checks every node
it visits: markers, counts, pads, sparse positions and rANS framing, and that the node headers are consumed
exactly. A point lookup or predicate checks the nodes on its path and skips the rest by arithmetic. No read
leaves the buffers, whatever their contents.</p>
<div class="scroll"><table><tr><th>When</th><th>Checks</th></tr>
<tr><td>parse</td><td>magic, version, reserved bytes, features, block size, trees, segment indices, directory bounds and order</td></tr>
<tr><td>decode a block</td><td>every node and bitmap, all node headers consumed, at most 3 zero pad bytes left</td></tr>
<tr><td>walk a path</td><td>the nodes on that path</td></tr></table></div>""",
)

section(
    "extend",
    "Room to grow without breaking v1",
    grid_fig()
    + """<p>A new kind of tree node takes a new opcode, a new bitmap codec a new marker, and different rANS lanes or
tables a new rANS variant. Anything an old reader would misread takes a feature bit. Readers reject every
value they do not know, so old readers fail loudly instead of decoding wrong values, and a value once
assigned keeps its meaning. Version 1 is defined but not frozen yet: until it is, a change updates
<code>FORMAT.md</code> and <code>EXAMPLES.md</code> and regenerates this page. """
    + spec("extension-rules", "Extension rules")
    + ".</p>",
)


def page() -> str:
    nav = "".join(f'<a href="#{a}">{esc(t.split(":")[0])}</a>' for a, t, _ in SECTIONS)
    sections = "".join(
        f'<section class="band" id="{a}"><div class="wrap"><h2>{esc(t)}</h2>{body}</div></section>'
        for a, t, body in SECTIONS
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
<meta name="description" content="An illustrated guide to the PIVCO v1 wire format: header, wavelet tree, flat codes, per-node bitmaps, block directory, segment trees and extension points, drawn from real encoder output.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Red+Hat+Display:wght@700&family=Red+Hat+Mono:wght@500&family=Red+Hat+Text:wght@400;600&display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
<header class="band hero"><div class="wrap">
<h1>pivco format v1</h1>
<p>A byte column becomes a wavelet tree over its symbols and, for each block, one bitmap per internal node
saying which way each value goes. Every byte below is the real output of compressing <code>abac</code>
repeated eight times with the PH options and 32 KiB blocks.</p>
{hero()}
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
