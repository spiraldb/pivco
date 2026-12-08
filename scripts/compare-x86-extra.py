#!/usr/bin/env python3
"""Measure the predicate and integer PRs on the operations their changes actually affect."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "target/x86-prs"
PROFILE_ARGV0 = "pivco-x86-bench"
QUERY_CASES = [
    ("hits.IsRefresh.u8", "ph", "eq", "1"),
    ("hits.IsRefresh.u8", "pha", "eq", "1"),
    ("hits.IsRefresh.u8", "op-ph", "lt", "1"),
    ("hits.AdvEngineID.u8", "pha", "eq", "0"),
    ("hits.CounterID.u8", "op-pha", "lt", "1"),
    ("silesia.dickens", "op-ph", "lt", "109"),
    ("silesia.dickens", "pha", "eq", "32"),
    ("silesia.mozilla", "op-pha", "lt", "128"),
    ("ref.gzip_random.gz", "op-ph", "lt", "128"),
    ("ref.gzip_random.gz", "ph", "eq", "65"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", default="extra-fixed-argv0")
    parser.add_argument("--versions", nargs="+")
    options = parser.parse_args()
    if options.versions:
        known = json.loads((OUT / "versions.json").read_text())
        unknown = set(options.versions) - known.keys()
        if unknown:
            raise SystemExit(f"Unknown versions: {sorted(unknown)}")
        missing = [f"{name}-{tier}-query" for tier in ["v3", "v4"]
                   for name in options.versions
                   if not (OUT / "bin" / f"{name}-{tier}-query").exists()]
        if missing:
            raise SystemExit(f"Selected query binaries are missing: {missing}")
    os.sched_setaffinity(0, {4})
    output_path = OUT / (options.result + ".jsonl")
    done = set()
    if output_path.exists():
        for line in output_path.read_text().splitlines():
            row = json.loads(line)
            if row.get("argv0") != PROFILE_ARGV0:
                raise SystemExit("Older argv[0] convention in results; choose a fresh --result name")
            done.add((row["tier"], row["version"], row["kind"], tuple(row["args"]), row["sample"]))
    with output_path.open("a", buffering=1) as output:
        for tier in ["v3", "v4"]:
            env = os.environ | {"PIVCO_BENCH_WARMUP": "2"}
            env["GLIBC_TUNABLES"] = "glibc.cpu.hwcaps=-AVX512F,-AVX512VL,-AVX512BW,-AVX512DQ" if tier == "v3" else ""
            for kind in ["query", "int"]:
                suffix = f"-{tier}-{kind}"
                binaries = {p.name[:-len(suffix)]: p for p in sorted((OUT / "bin").glob("*" + suffix))}
                if options.versions:
                    binaries = {name: path for name, path in binaries.items() if name in options.versions}
                cases = [(str(ROOT / ".bench-data/bytes" / name), mode, pred, value)
                         for name, mode, pred, value in QUERY_CASES] if kind == "query" else [
                             (dist, mode) for dist in ["uniform16", "uniform31", "wide56", "skewed"]
                             for mode in ["ph", "pha", "op-pha"]]
                for args in cases:
                    for sample in range(3):
                        names = list(binaries)
                        if sample % 2:
                            names.reverse()
                        for name in names:
                            if (tier, name, kind, args, sample) in done:
                                continue
                            def run(iters):
                                proc = subprocess.run([PROFILE_ARGV0, *args, str(iters)],
                                                      executable=str(binaries[name]),
                                                      env=env, text=True, capture_output=True)
                                if proc.returncode:
                                    raise RuntimeError(f"{tier} {kind} {name} {args}: {proc.stderr}")
                                return proc.stdout.strip().split("\t")
                            initial = run(2)
                            n = max(3, min(50000, math.ceil(20e6 / float(initial[-1]))))
                            measured = run(n)
                            row = {"tier": tier, "kind": kind, "version": name, "args": args,
                                   "sample": sample, "iterations": n, "ns": float(measured[-1]),
                                   "argv0": PROFILE_ARGV0, "fields": measured[:-1]}
                            output.write(json.dumps(row) + "\n")
                    print(f"Measured {tier} {kind} {args}", flush=True)


if __name__ == "__main__":
    main()
