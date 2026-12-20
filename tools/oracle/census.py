#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
"""Summarize `pivco-oracle --measure --presets` output across columns.

Each input is one JSON Lines file per column, block size and backend. Streams
are picked on the first half of the rounds and reported on the second half.
Operation shares come from the unrefit cost model, not from a profile.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import median

BUDGETS = (1, 5, 20, 50)


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def screen(row):
    times = row["times_ns"]
    return median(times[: len(times) // 2])


def report(row):
    times = row["times_ns"]
    return median(times[len(times) // 2 :])


def paired(reference, row):
    """Median per-round speedup of `row` over `reference` on the report half."""
    start = len(row["times_ns"]) // 2
    pairs = zip(reference["times_ns"][start:], row["times_ns"][start:])
    return median(r / s for r, s in pairs)


def pool(rows):
    """Streams eligible for a pick: every row except the A/A copy of the reference."""
    return [r for r in rows if r["tree"] != "@aa"]


def budget_pick(rows, pct):
    """Fastest screened stream within `pct` percent of the smallest stream."""
    rows = pool(rows)
    cap = min(r["bytes"] for r in rows) * (100 + pct) // 100
    return min((r for r in rows if r["bytes"] <= cap), key=screen)


def shares(row, key="ops"):
    """Fraction of the modelled decode time per operation or step."""
    values = row[key]
    if key == "steps":
        values = {k: v["ns"] for k, v in values.items()}
    total = sum(values.values())
    return {k: v / total for k, v in values.items()} if total else {}


def reference(rows):
    for name in ("@pha", "@default"):
        for row in rows:
            if row["tree"] == name:
                return row
    raise ValueError("expected a pha or default row; pass --presets pha")


def geomean(values):
    values = list(values)
    return math.exp(sum(map(math.log, values)) / len(values))


def summarize(columns):
    """Per policy: geomean bytes over floor, decode GB/s and speedup over pha."""
    table = {}
    for rows, size in columns.values():
        rows = pool(rows)
        floor = min(r["bytes"] for r in rows)
        ref = reference(rows)
        picks = [(f"+{pct}%", budget_pick(rows, pct)) for pct in BUDGETS]
        picks += [(r["tree"][1:], r) for r in rows if r["tree"].startswith("@")]
        for name, row in picks:
            table.setdefault(name, []).append(
                (row["bytes"] / floor, size / report(row), paired(ref, row))
            )
    return {k: tuple(geomean(c) for c in zip(*v)) for k, v in table.items()}


def modes(columns):
    """Per size-budget mode row (`tier_pct`): its tier, geomean size over floor, geomean GB/s,
    geomean and min of its paired speed over the fastest stream within its tier, and the number
    of columns in which it stays within that tier of the pool floor and of the encoder floor (the
    smallest policy row), out of all columns."""
    table = {}
    for rows, size in columns.values():
        rows = pool(rows)
        floor = min(r["bytes"] for r in rows)
        encoder = min((r["bytes"] for r in rows if r["tree"].startswith("@")), default=floor)
        for row in rows:
            if "tier_pct" in row:
                pct = row["tier_pct"]
                best = budget_pick(rows, pct)
                within = row["bytes"] <= floor * (100 + pct) // 100
                own = row["bytes"] <= encoder * (100 + pct) // 100
                entry = table.setdefault(row["tree"][1:], (pct, []))
                entry[1].append((row["bytes"] / floor, size / report(row), paired(best, row), within, own))
    out = {}
    for name, (pct, cols) in table.items():
        sizes, speeds, gaps, within, own = zip(*cols)
        out[name] = (pct, geomean(sizes), geomean(speeds), geomean(gaps), min(gaps), sum(within), sum(own), len(cols))
    return out


def noise(columns):
    """Median and max of |ln paired(reference, A/A copy)| over runs that have an `@aa` row."""
    devs = []
    for rows, _ in columns.values():
        copy = next((r for r in rows if r["tree"] == "@aa"), None)
        if copy is not None:
            name = copy["aa_of"]
            # A policy reference has its own row; `exact` is a labelled tree row.
            ref = next(
                r
                for r in pool(rows)
                if r["tree"] == "@" + name or (r["tree"][0] != "@" and name in r["labels"])
            )
            devs.append(abs(math.log(paired(ref, copy))))
    return (median(devs), max(devs), len(devs)) if devs else None


def mix(columns, pct, key, weighted):
    """Mean share of each label in the budget picks, optionally weighted by ns per byte."""
    total, out = 0.0, {}
    for rows, size in columns.values():
        row = budget_pick(rows, pct)
        weight = report(row) / size if weighted else 1.0
        total += weight
        for label, share in shares(row, key).items():
            out[label] = out.get(label, 0.0) + weight * share
    return {k: v / total for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, help="directory of measure JSON Lines files")
    parser.add_argument("--columns", type=Path, default=Path(".bench-data/bytes"))
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()
    columns = {}
    for path in sorted(args.runs.glob("*.jsonl")):
        name = path.stem.rsplit("-", 2)[0]
        columns[path.stem] = (load(path), (args.columns / name).stat().st_size)
    print(f"{len(columns)} runs; shares are model-attributed with unrefit rates")
    floor = noise(columns)
    if floor:
        mid, top, n = floor
        print(f"A/A paired ratio: median {100 * mid:.1f}%, max {100 * top:.1f}% over {n} runs")
    print()
    print("| policy | size / floor | GB/s | x vs pha |\n|---|---|---|---|")
    for name, (size, gbps, speed) in summarize(columns).items():
        print(f"| {name} | {size:.4f} | {gbps:.2f} | {speed:.3f} |")
    table = modes(columns)
    if table:
        print("\n| mode | tier | size / floor | GB/s | x vs oracle (min) | in limit n/N | of encoder floor |")
        print("|---|---|---|---|---|---|---|")
        for name, (pct, size, gbps, gap, worst, n, own, total) in table.items():
            print(f"| {name} | +{pct}% | {size:.4f} | {gbps:.2f} | {gap:.3f} ({worst:.3f}) | {n}/{total} | {own}/{total} |")
    for key in ("ops", "steps"):
        for pct in BUDGETS:
            mean = mix(columns, pct, key, False)
            weighted = mix(columns, pct, key, True)
            print(f"\n| {key} at +{pct}% | mean % | weighted % |\n|---|---|---|")
            for label in sorted(mean, key=mean.get, reverse=True)[: args.top]:
                print(f"| {label} | {100 * mean[label]:.1f} | {100 * weighted[label]:.1f} |")


if __name__ == "__main__":
    main()
