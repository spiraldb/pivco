# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

"""Compare median timings for matching synthetic blocks across processes."""

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles


def load(directory, side):
    groups = defaultdict(list)
    paths = sorted(directory.glob(f"{side}-*.csv"))
    if not paths and side == "base":
        return {}
    if paths != [directory / f"{side}-{i}.csv" for i in range(1, 9)]:
        raise ValueError(f"Expected rounds 1–8 for {side} in {directory}")
    for path in paths:
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 180:
            raise ValueError(f"Incomplete sweep in {path}")
        seen = set()
        for row in rows:
            key = tuple(
                row[k]
                for k in (
                    "target",
                    "seed",
                    "position",
                    "shape",
                    "rows",
                    "width",
                    "layout",
                )
            )
            if key in seen:
                raise ValueError(f"Duplicate case in {path}: {key}")
            seen.add(key)
            groups[key].append(row)
    result = {}
    for key, rows in groups.items():
        if len(rows) != 8:
            raise ValueError(f"Expected eight measurements for {key}")
        result[key] = {
            field: median(float(row[field]) for row in rows)
            for field in (
                "bytes",
                "estimated_bytes",
                "encode_ns",
                "estimated_encode_ns",
                "decode_ns",
                "estimated_decode_ns",
            )
        }
        for field in ("encode_ns", "decode_ns"):
            values = [float(row[field]) for row in rows]
            result[key][field + "_samples"] = values
            result[key][field + "_mad"] = median(
                abs(v / result[key][field] - 1) for v in values
            )
    return result


def report(directory, summary=None):
    head, base = load(directory, "head"), load(directory, "base")
    if not head or (base and head.keys() != base.keys()):
        raise ValueError("Missing or unmatched measurements")
    target, seed, *_ = next(iter(head))
    start = min(int(k[2]) for k in head)
    print(f"## {target} · seed {seed} · positions {start}–{start + 89}")
    regrets = []
    for key, horizontal in head.items():
        if key[-1] != "horizontal":
            continue
        pair = (horizontal, head[(*key[:-1], "vertical")])
        chosen = min(pair, key=lambda row: row["estimated_decode_ns"])
        fastest = min(row["decode_ns"] for row in pair)
        regrets.append(chosen["decode_ns"] / fastest - 1)
    picks = f"{sum(r <= 0.05 for r in regrets)}/{len(regrets)}"
    print(
        f"The predicted decode winner was within 5% of the faster layout on {picks} blocks.\n"
    )
    for field in ("encode_ns", "decode_ns"):
        noise = [row[field + "_mad"] for row in head.values()]
        print(
            f"{field[:-3].capitalize()} relative MAD across eight runs, median {median(noise):.2%}, p90 {quantiles(noise, n=10)[8]:.2%}.\n"
        )
    print(
        "Median absolute percentage errors. Speedups use the median paired base/head time ratio per case.\n"
    )
    print(
        "| Layout | Cases | Size error | Encode error | Decode error | Encode speedup | Decode speedup |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    groups = {
        "All": list(head),
        "Horizontal": [k for k in head if k[-1] == "horizontal"],
    }
    for d in range(2, 8):
        for layout in ("horizontal", "vertical"):
            groups[f"{layout.capitalize()} {d}"] = [
                k for k in head if k[-2:] == (str(d), layout)
            ]
    table = {}
    for label, keys in groups.items():
        cells = [label, str(len(keys))]
        for field in ("bytes", "encode_ns", "decode_ns"):
            error = median(
                abs(head[k]["estimated_" + field] / head[k][field] - 1) for k in keys
            )
            cells.append(f"{error:.1%}")
        for field in ("encode_ns", "decode_ns"):
            speedup = (
                median(
                    median(
                        a / b
                        for a, b in zip(
                            base[k][field + "_samples"],
                            head[k][field + "_samples"],
                            strict=True,
                        )
                    )
                    for k in keys
                )
                if base
                else None
            )
            cells.append(f"{speedup:.2f}×" if base else "—")
        table[label] = cells
        print("| " + " | ".join(cells) + " |")

    if summary:
        def append(name, values):
            with (summary / name).open("a") as stream:
                print("| " + " | ".join([target, *values]) + " |", file=stream)

        append("accuracy.md", [picks, *table["All"][2:5]])
        if base:
            layouts = ["Horizontal", *(f"Vertical {d}" for d in range(2, 8))]
            append("speedups.md", [table[label][-1] for label in layouts])


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
