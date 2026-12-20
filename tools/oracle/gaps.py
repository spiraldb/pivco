#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
"""Summarize measured headroom against the current encoder."""

import argparse
import json
from statistics import geometric_mean
from pathlib import Path

import oracle
from report import write_jsonl


def comparison(run, policy):
    rows = {r["tree"]: r for r in run["replay"]}
    base = rows["@default"]
    picked = rows[run["winners"][policy]]
    if picked["bytes"] > run["limits"][policy]:
        raise ValueError("winner exceeds the recorded limit")
    return dict(
        column=run["case"]["name"],
        backend=run["case"]["backend"],
        mode=run["case"]["mode"],
        block=run["case"]["block"],
        policy=policy,
        default_bytes=base["bytes"],
        candidate_bytes=picked["bytes"],
        default_gbs=run["input_bytes"] / base["confirm_ns"],
        candidate_gbs=run["input_bytes"] / picked["confirm_ns"],
        speedup=oracle.paired(base, picked),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--jsonl", type=Path, required=True, help="new file for one JSON object per pick"
    )
    args = parser.parse_args()
    runs = [json.loads(f.read_text()) for f in sorted(args.directory.glob("*.json"))]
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
        parser.error("expected one build, driver and configuration")
    data = [comparison(r, p) for r in runs for p in r["winners"]]
    write_jsonl(args.jsonl, data)
    print("| Backend | Byte limit | Total bytes Δ | Decode geomean Δ | Worst decode Δ |")
    print("|---|---|---:|---:|---:|")
    for policy, title in [
        ("default", "Default size"),
        ("plus_3pct", "Strict +3%"),
        ("keep_3pct", "+3% or default size"),
    ]:
        group = [r for r in data if r["policy"] == policy]
        size = sum(r["candidate_bytes"] for r in group) / sum(
            r["default_bytes"] for r in group
        )
        speeds = [r["speedup"] for r in group]
        print(
            f"| {group[0]['backend']} | {title} | {size - 1:+.2%} | {geometric_mean(speeds) - 1:+.1%} | {min(speeds) - 1:+.1%} |"
        )


if __name__ == "__main__":
    main()
