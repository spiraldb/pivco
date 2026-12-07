#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Render the TSV from `pivco-bench/examples/vs_c.rs` as the Markdown comment that the
`bench/vs-c` label posts: pivco ÷ C for compression ratio, encode time and decode time. The
comment opens with the geometric means per mode and the cases furthest behind C, and keeps every
case in a collapsed table. With `--base`, it adds the same quotients measured on the base branch.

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
            "ours_size": int(r["ours_size"]),
            "c_size": int(r["c_size"]),
            "ours_decode_ns": float(r["ours_decode_ns"]),
        }
    return out


def geomean(xs):
    xs = list(xs)
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def fmt(x):
    return "–" if x is None or math.isnan(x) else f"{x:.2f}"


def fmt_bytes(n):
    return "–" if n is None else f"{n:,}"


def fmt_size_delta(head_size, base_size):
    """Compressed byte change of head over base (`-` = smaller/better, `+` = larger/worse)."""
    if head_size is None or base_size is None or base_size <= 0:
        return "–"
    if head_size == base_size:
        return "0.00%"
    pct = (head_size / base_size - 1.0) * 100.0
    return f"{pct:+.2f}%"


def fmt_speedup(head_time, base_time):
    """Throughput change of head over base (`+` = PR is faster, `-` = PR is slower)."""
    if (
        head_time is None
        or base_time is None
        or math.isnan(head_time)
        or math.isnan(base_time)
        or head_time <= 0
    ):
        return "–"
    pct = (base_time / head_time - 1.0) * 100.0
    if abs(pct) < 0.05:
        return "0.0%"
    return f"{pct:+.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("head")
    ap.add_argument("--base")
    ap.add_argument("--title", default="pivco vs C")
    ap.add_argument("--footer", default="")
    ap.add_argument("--marker", default=MARKER)
    args = ap.parse_args()

    head = load(args.head)
    base = load(args.base) if args.base else None

    metrics = ("ratio", "encode", "decode")
    modes = [
        m
        for m in ("ph", "pha", "pha-auto", "pha-exact")
        if any(k[1] == m for k in head)
    ]
    # Integer columns (`*.u8`) include near-constant ones where per-segment trees win by several
    # times over C's single table, so they would swamp the text and binary inputs in one mean.
    kinds = [
        ("integer columns", lambda name: name.endswith(".u8")),
        ("text and binary", lambda name: not name.endswith(".u8")),
    ]
    groups = []
    for kind, test in kinds:
        for m in modes:
            keys = [k for k in head if k[1] == m and test(k[0])]
            if keys:
                groups.append((kind, m, keys))
    groups.append(("all", "", list(head)))

    def means(table, keys, ms):
        keys = [k for k in keys if k in table]
        return {m: geomean(table[k][m] for k in keys) if keys else None for m in ms}

    # Summary: one row per mode, geometric means + total compressed bytes.
    if base is not None:
        cols = [
            "inputs",
            "mode",
            "size (B)",
            "size vs base",
            "ratio (vs C)",
            "encode (vs C)",
            "encode vs base",
            "decode (vs C)",
            "decode vs base",
        ]
    else:
        cols = [
            "inputs",
            "mode",
            "size (B)",
            "ratio (vs C)",
            "encode (vs C)",
            "decode (vs C)",
        ]
    lines = [
        args.marker,
        f"## {args.title}",
        "",
        "pivco ÷ C, geometric mean over "
        + f"{len({k[0] for k in head})} inputs. **ratio (vs C)** > 1: pivco compresses better. "
        "**encode / decode (vs C)** < 1: pivco is faster than C."
        + (
            " **size vs base**: total compressed byte change (`-` smaller, `+` larger)."
            " **encode / decode vs base**: PR speedup over the base branch measured in the same job (`+` faster, `-` slower)."
            if base
            else ""
        ),
        "",
        "| " + " | ".join(cols) + " |",
        "|---|---|" + "|".join(["---:"] * (len(cols) - 2)) + "|",
    ]
    for label, mode, keys in groups:
        h = means(head, keys, metrics)
        h_size = sum(head[k]["ours_size"] for k in keys)
        n = len({k[0] for k in keys})
        row_label = f"**{label}**" if label == "all" else f"{label} ({n})"
        if base is not None:
            common = [k for k in keys if k in base]
            b = means(base, keys, ("encode", "decode"))
            h_common_size = sum(head[k]["ours_size"] for k in common) if common else None
            b_common_size = sum(base[k]["ours_size"] for k in common) if common else None
            cells = [
                row_label,
                mode,
                fmt_bytes(h_size),
                fmt_size_delta(h_common_size, b_common_size),
                fmt(h["ratio"]),
                fmt(h["encode"]),
                fmt_speedup(h["encode"], b["encode"]),
                fmt(h["decode"]),
                fmt_speedup(h["decode"], b["decode"]),
            ]
        else:
            cells = [row_label, mode, fmt_bytes(h_size)] + [fmt(h[m]) for m in metrics]
        lines.append("| " + " | ".join(cells) + " |")

    # The cases furthest behind C, which are where the work is.
    def worst(m, n=3):
        ks = sorted(head, key=lambda k: head[k][m], reverse=True)[:n]
        return ", ".join(
            f"`{k[0]}` {k[1]} {fmt(head[k][m])}" for k in ks if head[k][m] > 1
        )

    lines.append("")
    for m in ("encode", "decode"):
        w = worst(m)
        if w:
            lines.append(f"Slowest {m} against C: {w}.  ")
    if base is not None:
        grown = [
            (
                head[k]["ours_size"] / base[k]["ours_size"] - 1.0,
                head[k]["ours_size"] - base[k]["ours_size"],
                k,
            )
            for k in head
            if k in base and base[k]["ours_size"] > 0 and head[k]["ours_size"] > base[k]["ours_size"]
        ]
        if grown:
            grown.sort(reverse=True)
            top = ", ".join(
                f"`{k[0]}` {k[1]} {pct * 100:+.2f}% (+{delta:,} B)"
                for pct, delta, k in grown[:3]
            )
            lines.append(f"Largest size increase vs base: {top}.  ")

    # Every input and mode, collapsed.
    if base is not None:
        cols = [
            "input",
            "mode",
            "size (B)",
            "size vs base",
            "ratio (vs C)",
            "encode (vs C)",
            "encode vs base",
            "decode (vs C)",
            "decode vs base",
            "decode GB/s",
        ]
    else:
        cols = [
            "input",
            "mode",
            "size (B)",
            "ratio (vs C)",
            "encode (vs C)",
            "decode (vs C)",
            "decode GB/s",
        ]
    lines += [
        "",
        f"<details><summary>All {len(head)} cases</summary>",
        "",
        "| " + " | ".join(cols) + " |",
        "|---|---|" + "|".join(["---:"] * (len(cols) - 2)) + "|",
    ]
    for (name, mode), h in sorted(head.items()):
        gbs = h["bytes"] / h["ours_decode_ns"]  # bytes per nanosecond is GB/s
        if base is not None:
            b = base.get((name, mode))
            cells = [
                f"`{name}`",
                mode,
                fmt_bytes(h["ours_size"]),
                fmt_size_delta(h["ours_size"], b["ours_size"] if b else None),
                fmt(h["ratio"]),
                fmt(h["encode"]),
                fmt_speedup(h["encode"], b["encode"] if b else None),
                fmt(h["decode"]),
                fmt_speedup(h["decode"], b["decode"] if b else None),
                fmt(gbs),
            ]
        else:
            cells = (
                [f"`{name}`", mode, fmt_bytes(h["ours_size"])]
                + [fmt(h[m]) for m in metrics]
                + [fmt(gbs)]
            )
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "</details>"]

    if args.footer:
        lines += ["", args.footer]
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
