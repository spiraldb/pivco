#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
"""Compare refinement to its seeds, or wide search to single edits."""

import argparse
import json
from pathlib import Path
from statistics import geometric_mean, median, quantiles

from oracle import fingerprint, paired
from report import shape, write_jsonl


def compare(trial):
    screen = {r["tree"]: r for r in trial["measurements"]}
    replay = {r["tree"]: r for r in trial["replay"]}
    arms = trial["targets"]
    case = trial["case"]
    added = sum(len(h["guided"]) for h in trial["history"])
    other = "wide" if "wide" in arms else "random"
    if any(len(h[other]) != len(h["guided"]) for h in trial["history"]):
        raise ValueError("unequal search budgets")
    baseline = "guided" if other == "wide" else "seed"
    for objective in ("plus_0bp", "fast", "exact"):
        base = arms[baseline][objective]
        for arm in arms:
            if arm in ("seed", baseline):
                continue
            chosen = arms[arm][objective]
            if objective != "plus_0bp" and chosen["cap"] != base["cap"]:
                raise ValueError("different preset budgets")
            a, b = base["tree"], chosen["tree"]
            if any(screen[t]["bytes"] != replay[t]["bytes"] for t in (a, b)):
                raise ValueError("stream size changed on replay")
            yield dict(
                column=case["name"],
                block=case["block"],
                backend=case["backend"],
                objective=objective,
                arm=arm,
                added=added,
                baseline=baseline,
                seed_bytes=replay[arms["seed"][objective]["tree"]]["bytes"],
                baseline_bytes=replay[a]["bytes"],
                bytes=replay[b]["bytes"],
                confirmation=paired(screen[a], screen[b]),
                speedup=paired(replay[a], replay[b]),
                before=shape(a),
                after=shape(b),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument(
        "--jsonl", type=Path, help="write one JSON object per comparison to a new file"
    )
    args = parser.parse_args()
    rows = []
    builds = set()
    for file in sorted((args.experiment / "trials").glob("*.json")):
        trial = json.loads(file.read_text())
        builds.add(
            (
                fingerprint(trial["system"]),
                fingerprint(trial["recipe"]),
                trial["case"]["mode"],
                trial["case"]["backend"],
            )
        )
        rows.extend(compare(trial))
    if len(builds) != 1:
        parser.error("expected one build, recipe, mode and backend")
    if args.jsonl:
        write_jsonl(args.jsonl, rows)
    for objective in ("plus_0bp", "fast", "exact"):
        for arm in sorted({r["arm"] for r in rows}):
            group = [r for r in rows if r["objective"] == objective and r["arm"] == arm]
            ratio = sum(r["bytes"] for r in group) / sum(
                r["baseline_bytes"] for r in group
            )
            speeds = [r["speedup"] for r in group]
            smaller = sum(r["bytes"] < r["baseline_bytes"] for r in group)
            q1, _, q3 = (
                quantiles(speeds, method="inclusive") if len(speeds) > 1 else speeds * 3
            )
            print(
                f"{objective:10} {arm:7}  {smaller}/{len(group)} smaller  bytes {ratio - 1:+.3%}  "
                f"decode geomean {geometric_mean(speeds) - 1:+.2%}  median {median(speeds) - 1:+.2%}  "
                f"IQR [{q1 - 1:+.2%}, {q3 - 1:+.2%}]  "
                f"range [{min(speeds) - 1:+.2%}, {max(speeds) - 1:+.2%}]"
            )


if __name__ == "__main__":
    main()
