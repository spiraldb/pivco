#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
"""Check model choices against held-out decode timings in budget reports."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
from statistics import median

import oracle


def agreement(rows):
    # Model ties make no prediction. Ignore measured differences below 2%.
    correct = total = 0
    for a, b in combinations(rows, 2):
        first, second = a["confirm_ns"], b["confirm_ns"]
        delta = a["projected_ns"] - b["projected_ns"]
        if not delta or max(first, second) < 1.02 * min(first, second):
            continue
        correct += (delta < 0) == (first < second)
        total += 1
    return correct, total


def assess(run, policy):
    case = run["case"]
    limit = run["limits"][policy]
    # A single representative block has no estimate for a segmented stream.
    rows = [
        r
        for r in run["measurements"]
        if r["projected_ns"] is not None and r["bytes"] <= limit
    ]
    result = dict(
        column=case["name"],
        backend=case["backend"],
        block=case["block"],
        policy=policy,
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
    estimated = min(rows, key=lambda r: (r["projected_ns"], r["bytes"], r["tree"]))
    timed = oracle.winner(rows, limit)
    blocks = run["input_bytes"] / min(case["block"], run["input_bytes"])
    errors = [abs(blocks * r["projected_ns"] / r["confirm_ns"] - 1) for r in rows]
    correct, pairs = agreement(rows)
    return dict(
        result,
        correct=correct,
        pairs=pairs,
        median_error=median(errors),
        speedup=oracle.paired(estimated, timed),
        predicted=estimated["tree"],
        timed=timed["tree"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--policy", default="keep_3pct")
    parser.add_argument("--csv", type=Path, required=True)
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
    rows = [assess(run, args.policy) for run in runs]
    with args.csv.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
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
