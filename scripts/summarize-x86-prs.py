#!/usr/bin/env python3
"""Summarize common cases, preserving regressions and byte changes alongside geometric means."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "target/x86-prs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", default="current-final-v35-all-refs")
    parser.add_argument("--candidate", default="candidate-current-final-v35")
    parser.add_argument("--inventory", default="inventory-current-rebase-five.json")
    parser.add_argument("--baselines", nargs="+",
                        default=["base-20f63c1d", "candidate-current-final-v34"])
    parser.add_argument("--max-bytes", type=int, default=0,
                        help="Recorded input cap; zero means whole files")
    args = parser.parse_args()
    groups = defaultdict(list)
    argv0_values = set()
    for line in (OUT / (args.result + ".jsonl")).read_text().splitlines():
        row = json.loads(line)
        argv0_values.add(row.get("argv0", "version-dependent executable name"))
        groups[row["tier"], row["version"], row["input"], row["mode"], row["op"]].append(row)
    for key, rows in groups.items():
        assert len({r["sample"] for r in rows}) == len(rows), ("Duplicate samples", key)
        assert len({(r["bytes"], r["encoded_bytes"], r["hash"]) for r in rows}) == 1, key
    med = {key: statistics.median(r["ns"] for r in rows) for key, rows in groups.items() if len(rows) >= 3}

    def compare(candidate, baseline, tier, op, mode=None):
        rows = []
        for (t, version, name, m, o), ns in med.items():
            key = (tier, baseline, name, m, o)
            if (t, version, o) != (tier, candidate, op) or key not in med or mode and m != mode:
                continue
            old = groups[key][0]
            new = groups[t, version, name, m, o][0]
            rows.append({"input": name, "mode": m, "speedup": med[key] / ns,
                         "before_ns": med[key], "after_ns": ns,
                         "before_bytes": old["encoded_bytes"], "after_bytes": new["encoded_bytes"],
                         "size_change_pct": 100 * (new["encoded_bytes"] / old["encoded_bytes"] - 1),
                         "same_bytes": old["hash"] == new["hash"]})
        if not rows:
            return None
        return {"cases": len(rows),
                "geomean_speedup": math.exp(statistics.mean(math.log(r["speedup"]) for r in rows)),
                "regressions_over_5pct": [r for r in rows if r["speedup"] < 1 / 1.05],
                "same_encoded_bytes": sum(r["same_bytes"] for r in rows),
                "max_size_growth_pct": max(r["size_change_pct"] for r in rows), "rows": rows}

    inventory = json.loads((OUT / args.inventory).read_text())
    versions = args.baselines + [
        p.get("comparison_version", "pr-80-buildfix" if p["number"] == 80 else f"pr-{p['number']}")
        for p in inventory]
    report = {"candidate": args.candidate, "result": args.result,
              "argv0": sorted(argv0_values),
              "method": "Median of >=3 samples; geometric mean of paired common input/mode cases; CPU 4",
              "max_bytes": args.max_bytes,
              "v3": "x86-64-v3 codegen, runtime AVX-512 disabled; libc AVX-512 disabled with GLIBC_TUNABLES",
              "v4": "x86-64-v4 codegen with normal dispatch to optional Xeon host extensions",
              "comparisons": {}}
    for tier in ["v3", "v4"]:
        report["comparisons"][tier] = {}
        for version in versions:
            report["comparisons"][tier][version] = {
                op: compare(args.candidate, version, tier, op) for op in ["encode", "decode"]}
    output = OUT / (args.result + "-summary.json")
    output.write_text(json.dumps(report, indent=2) + "\n")
    for tier, comparisons in report["comparisons"].items():
        for baseline in args.baselines:
            for op, value in comparisons[baseline].items():
                if value:
                    print(tier, baseline, op, value["cases"], f"{value['geomean_speedup']:.4f}x",
                          f"{len(value['regressions_over_5pct'])} regressions >5%",
                          f"{value['same_encoded_bytes']} byte-identical", flush=True)


if __name__ == "__main__":
    main()
