#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Render the TSV from `pivco-bench/examples/vs_c.rs` as the Markdown comment that the
`bench/vs-c` label posts: pivco ÷ C for compression ratio, encode time and decode time, with a
geometric mean per mode and overall, and optionally the same quotients measured on the base branch.

    python3 scripts/vs_c_report.py head.tsv [--base base.tsv] [--title TEXT] [--footer TEXT]
"""

import argparse
import csv
import math
import sys

MARKER = "<!-- pivco-bench-vs-c -->"


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    out = {}
    for r in rows:
        out[(r["input"], r["mode"])] = {
            # Compression ratio of pivco over that of C: above 1 means pivco compresses better.
            "ratio": float(r["c_size"]) / float(r["ours_size"]),
            # Time of pivco over time of C: below 1 means pivco is faster.
            "encode": float(r["ours_encode_ns"]) / float(r["c_encode_ns"]),
            "decode": float(r["ours_decode_ns"]) / float(r["c_decode_ns"]),
            "bytes": int(r["bytes"]),
            "ours_decode_ns": float(r["ours_decode_ns"]),
        }
    return out


def geomean(xs):
    xs = list(xs)
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def fmt(x):
    return "–" if x is None or math.isnan(x) else f"{x:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("head")
    ap.add_argument("--base")
    ap.add_argument("--title", default="pivco vs C")
    ap.add_argument("--footer", default="")
    args = ap.parse_args()

    head = load(args.head)
    base = load(args.base) if args.base else None

    cols = ["input", "mode", "ratio", "encode", "decode", "decode GB/s"]
    if base is not None:
        cols += ["base encode", "base decode"]
    lines = [
        MARKER,
        f"## {args.title}",
        "",
        "Each column is pivco ÷ C on the same input. **ratio** above 1 means pivco compresses "
        "better; **encode** and **decode** below 1 mean pivco is faster. "
        + ("**base** columns are the same quotients for the base branch, from the same machine. " if base else "")
        + "Geometric means are at the bottom.",
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "|".join(["---", "---"] + ["---:"] * (len(cols) - 2)) + "|",
    ]

    def row(name, mode, h, b):
        gbs = h["bytes"] / h["ours_decode_ns"]  # bytes per nanosecond is GB/s
        cells = [name, mode, fmt(h["ratio"]), fmt(h["encode"]), fmt(h["decode"]), fmt(gbs)]
        if base is not None:
            cells += [fmt(b["encode"]) if b else "–", fmt(b["decode"]) if b else "–"]
        return "| " + " | ".join(cells) + " |"

    for (name, mode), h in sorted(head.items()):
        lines.append(row(f"`{name}`", mode, h, base.get((name, mode)) if base else None))

    def summary(label, keys):
        h = {m: geomean(head[k][m] for k in keys) for m in ("ratio", "encode", "decode")}
        b = None
        if base is not None:
            common = [k for k in keys if k in base]
            b = {m: geomean(base[k][m] for k in common) for m in ("encode", "decode")} if common else None
        cells = [f"**{label}**", "", f"**{fmt(h['ratio'])}**", f"**{fmt(h['encode'])}**", f"**{fmt(h['decode'])}**", ""]
        if base is not None:
            cells += [fmt(b["encode"]) if b else "–", fmt(b["decode"]) if b else "–"]
        return "| " + " | ".join(cells) + " |"

    for mode in ("ph", "pha"):
        keys = [k for k in head if k[1] == mode]
        if keys:
            lines.append(summary(f"geomean {mode}", keys))
    lines.append(summary("geomean", list(head)))

    if args.footer:
        lines += ["", args.footer]
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
