#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
"""Check model choices against held-out decode timings in budget reports."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import geometric_mean, median

import oracle
from report import write_jsonl


def agreement(rows, field="projected_ns"):
    # Model ties make no prediction. Ignore measured differences below 2%.
    correct = total = 0
    for a, b in combinations(rows, 2):
        first, second = a["confirm_ns"], b["confirm_ns"]
        delta = a[field] - b[field]
        if not delta or max(first, second) < 1.02 * min(first, second):
            continue
        correct += (delta < 0) == (first < second)
        total += 1
    return correct, total


def assess(run, policy, model="projected"):
    case = run["case"]
    limit = run["limits"][policy]
    field = model + "_ns"
    # Both comparisons use the same fixed trees. Segmented presets have no projection.
    rows = [
        r
        for r in run["measurements"]
        if r["projected_ns"] is not None and r["bytes"] <= limit
    ]
    result = dict(
        column=case["name"],
        backend=case["backend"],
        mode=case.get("mode"),
        block=case["block"],
        policy=policy,
        model=model,
        candidates=len(rows),
    )
    if not rows:
        return dict(
            result,
            correct=0,
            pairs=0,
            median_error=None,
            speedup=None,
            predicted=None,
            timed=None,
        )
    estimated = min(rows, key=lambda r: (r[field], r["bytes"], r["tree"]))
    timed = oracle.winner(rows, limit)
    scale = 1
    if model == "projected":
        scale = run["input_bytes"] / min(case["block"], run["input_bytes"])
    errors = [abs(scale * r[field] / r["confirm_ns"] - 1) for r in rows]
    correct, pairs = agreement(rows, field)
    return dict(
        result,
        correct=correct,
        pairs=pairs,
        median_error=median(errors),
        speedup=oracle.paired(estimated, timed),
        predicted=estimated["tree"],
        timed=timed["tree"],
    )


def summary(rows, policy):
    """One Markdown table: timed pick against model pick, pooled over columns."""
    scored = [r for r in rows if r["speedup"] is not None]
    lines = [
        "| Backend | Model pick at | Columns | Ranked pairs | Median error | Timed vs modeled geomean | Largest column |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    if not scored:
        lines.append(f"| {rows[0]['backend']} | {policy} | 0 | | | | |")
        return "\n".join(lines)
    speeds = [r["speedup"] for r in scored]
    lines.append(
        f"| {rows[0]['backend']} | {policy} | {len(scored)} "
        f"| {sum(r['correct'] for r in scored)}/{sum(r['pairs'] for r in scored)} "
        f"| {median(r['median_error'] for r in scored):.1%} "
        f"| {geometric_mean(speeds) - 1:+.1%} | {max(speeds) - 1:+.1%} |"
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--policy", default="keep_3pct")
    parser.add_argument(
        "--model",
        choices=("projected", "column"),
        default="projected",
        help="use one representative block or sum estimates over the encoded column",
    )
    parser.add_argument(
        "--jsonl", type=Path, required=True, help="new file for one JSON object per column"
    )
    parser.add_argument(
        "--summary", action="store_true", help="print one Markdown table row group instead"
    )
    args = parser.parse_args()
    runs = [json.loads(f.read_text()) for f in sorted(args.directory.glob("*.json"))]
    if not runs or any(
        run.get("schema") != oracle.SCHEMA or args.policy not in run.get("limits", {})
        for run in runs
    ):
        parser.error("expected budget reports containing the selected policy")
    if (
        len(
            {
                (
                    oracle.fingerprint(r["system"]),
                    r["script"],
                    r["case"]["backend"],
                    r["case"]["block"],
                    r["case"]["mode"],
                )
                for r in runs
            }
        )
        != 1
    ):
        parser.error("compare one build, driver and configuration at a time")
    if args.model == "column" and any(
        row.get("column_ns") is None for run in runs for row in run["measurements"]
    ):
        parser.error("column estimates require fresh budget measurements")
    rows = [assess(run, args.policy, args.model) for run in runs]
    write_jsonl(args.jsonl, rows)
    if args.summary:
        print(summary(rows, f"{args.policy} ({args.model})"))
        return
    for r in rows:
        if r["speedup"] is None:
            print(r["column"], "no eligible single tree")
            continue
        print(
            f"{r['column']}  ranked {r['correct']}/{r['pairs']}  "
            f"median error {r['median_error']:.1%}  timed vs modeled {r['speedup'] - 1:+.1%}"
        )


if __name__ == "__main__":
    main()
