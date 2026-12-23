#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
"""Summarize `pivco-oracle --measure --presets` output across columns, per bitmap family.

Each input is one JSON Lines file per column and run. Runs are grouped by their rows' `mode`,
and each family gets its own tables with its own base preset (`@ph` or `@pha`) as the
reference. Streams are picked on the first half of the rounds and reported on the second half.
Operation shares come from the unrefit cost model, not from a profile.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import median

BUDGETS = (1, 5, 20, 50)
IDENTITY = ("backend", "block", "build")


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


def reference(rows, family):
    """The family's base preset, else the default encoder of that family."""
    for name in (f"@{family}", "@default"):
        for row in rows:
            if row["tree"] == name:
                return row
    raise ValueError(f"expected an @{family} or @default row; pass --presets")


def geomean(values):
    values = list(values)
    return math.exp(sum(map(math.log, values)) / len(values))


def family_of(rows):
    modes = {r["mode"] for r in rows}
    if len(modes) != 1:
        raise ValueError("a run mixes bitmap families")
    return modes.pop()


def group(runs):
    """Split runs by family, refusing runs whose backend, block size or build differ."""
    identities = {tuple(r[k] for k in IDENTITY) for rows in runs.values() for r in rows}
    if len(identities) != 1:
        raise ValueError(f"runs differ in {', '.join(IDENTITY)}: {sorted(identities)}")
    families = {}
    for name, rows in runs.items():
        families.setdefault(family_of(rows), {})[name] = rows
    return identities.pop(), families


def summarize(columns, family):
    """Per pick: geomean bytes over floor, decode GB/s and speedup over the family's base."""
    table = {}
    for rows in columns.values():
        rows = pool(rows)
        size = rows[0]["input_bytes"]
        floor = min(r["bytes"] for r in rows)
        ref = reference(rows, family)
        picks = [(f"+{pct}%", budget_pick(rows, pct)) for pct in BUDGETS]
        picks += [(r["tree"][1:], r) for r in rows if r["tree"].startswith("@")]
        for name, row in picks:
            table.setdefault(name, []).append(
                (row["bytes"] / floor, size / report(row), paired(ref, row))
            )
    return {k: tuple(geomean(c) for c in zip(*v)) for k, v in table.items()}


def noise(columns):
    """Median and max of |ln paired(reference, A/A copy)| over runs with an `@aa` row."""
    devs = []
    for rows in columns.values():
        copy = next((r for r in rows if r["tree"] == "@aa"), None)
        if copy is None:
            continue
        name = copy["aa_of"]
        ref = next(
            r for r in rows if r["tree"] == f"@{name}" or name in r.get("labels", [])
        )
        devs.append(abs(math.log(paired(ref, copy))))
    return (median(devs), max(devs), len(devs)) if devs else None


def mix(columns, pct, key, weighted):
    """Mean share of each label in the budget picks, optionally weighted by ns per byte."""
    total, out = 0.0, {}
    for rows in columns.values():
        row = budget_pick(rows, pct)
        weight = report(row) / row["input_bytes"] if weighted else 1.0
        total += weight
        for label, share in shares(row, key).items():
            out[label] = out.get(label, 0.0) + weight * share
    return {k: v / total for k, v in out.items()}


def print_family(family, columns, top):
    print(f"\n## {family} ({len(columns)} runs)\n")
    print(f"| pick | size / floor | GB/s | x vs {family} |\n|---|---|---|---|")
    for name, (size, gbps, speed) in summarize(columns, family).items():
        print(f"| {name} | {size:.4f} | {gbps:.2f} | {speed:.3f} |")
    aa = noise(columns)
    if aa:
        print(f"\nA/A |ln ratio| median {aa[0]:.4f}, max {aa[1]:.4f} over {aa[2]} runs")
    for key in ("ops", "steps"):
        for pct in BUDGETS:
            mean = mix(columns, pct, key, False)
            weighted = mix(columns, pct, key, True)
            print(
                f"\n| {key} at +{pct}% (model-attributed) | mean % | weighted % |\n|---|---|---|"
            )
            for label in sorted(mean, key=mean.get, reverse=True)[:top]:
                print(f"| {label} | {100 * mean[label]:.1f} | {100 * weighted[label]:.1f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, help="directory of measure JSON Lines files")
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()
    runs = {p.stem: load(p) for p in sorted(args.runs.glob("*.jsonl"))}
    if not runs:
        parser.error("no JSON Lines runs found")
    try:
        (backend, block, build), families = group(runs)
    except (KeyError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{backend}, {block}-byte blocks, build {build}; shares are model-attributed")
    for family in sorted(families):
        print_family(family, families[family], args.top)


if __name__ == "__main__":
    main()
