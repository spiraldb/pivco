#!/usr/bin/env python3
"""Summarize paired predicate and integer workloads from compare-x86-extra.py."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics

OUT = Path(__file__).resolve().parents[1] / "target/x86-prs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--result", default="extra-fixed-argv0")
    parser.add_argument("--baseline", required=True)
    args = parser.parse_args()
    groups = defaultdict(list)
    argv0_values = set()
    for line in (OUT / (args.result + ".jsonl")).read_text().splitlines():
        row = json.loads(line)
        argv0_values.add(row.get("argv0", "version-dependent executable name"))
        groups[row["tier"], row["version"], row["kind"], tuple(row["args"])].append(row)
    medians = {k: statistics.median(r["ns"] for r in rows)
               for k, rows in groups.items() if len(rows) >= 3}

    def compare(tier, kind, baseline):
        rows = []
        for key, ns in medians.items():
            t, version, k, case = key
            old = (t, baseline, k, case)
            if (t, version, k) != (tier, args.candidate, kind) or old not in medians:
                continue
            row = {"args": case, "baseline": baseline, "before_ns": medians[old],
                   "after_ns": ns, "speedup": medians[old] / ns}
            if kind == "int":
                before = int(groups[old][0]["fields"][3])
                after = int(groups[key][0]["fields"][3])
                row |= {"before_buffer_bytes": before, "after_buffer_bytes": after,
                        "buffer_growth_pct": 100 * (after / before - 1)}
            rows.append(row)
        if not rows:
            return None
        return {"cases": len(rows),
                "geomean_speedup": math.exp(statistics.mean(math.log(r["speedup"]) for r in rows)),
                "rows": rows}

    report = {"candidate": args.candidate,
              "result": args.result, "argv0": sorted(argv0_values),
              "method": "Median of >=3 samples; paired cases, CPU 4; integer sizes exclude tree/host metadata",
              "predicate": {}, "integer": {}, "per_pr": {}}
    for tier in ["v3", "v4"]:
        report["predicate"][tier] = compare(tier, "query", args.baseline)
        report["integer"][tier] = compare(tier, "int", args.baseline)
        report["per_pr"][tier] = {}
        for pr in json.loads((OUT / "inventory.json").read_text()):
            version = pr.get("comparison_version", "pr-80-buildfix" if pr["number"] == 80 else f"pr-{pr['number']}")
            report["per_pr"][tier][version] = {
                kind: compare(tier, kind, version) for kind in ["query", "int"]}
    (OUT / "extra-final-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    for kind in ["predicate", "integer"]:
        for tier, value in report[kind].items():
            if value:
                print(kind, tier, value["cases"], f"{value['geomean_speedup']:.4f}x")


if __name__ == "__main__":
    main()
