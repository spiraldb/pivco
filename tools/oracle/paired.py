#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
"""Learn CPU and resident GPU costs from the same distinct Pivco streams."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import gpu
from refit import solve

TARGETS = ("cpu", "gpu")


def fit(pool, target):
    """Nonnegative relative-error fit. Replay is never used to fit or rank."""
    terms = sorted(pool[0]["paired"]["features"])
    field = "cpu_screen_ns" if target == "cpu" else "screen_ns"
    gram = [[0.0] * len(terms) for _ in terms]
    rhs = [0.0] * len(terms)
    for row in pool:
        time = median((row["paired"] if target == "cpu" else row)[field])
        x = [row["paired"]["features"][key] / time for key in terms]
        for i, a in enumerate(x):
            rhs[i] += a
            for j, b in enumerate(x):
                gram[i][j] += a * b
    weights = solve(gram, rhs, terms)
    if not any(weights.values()) or not all(math.isfinite(w) and w >= 0 for w in weights.values()):
        raise ValueError("invalid paired calibration")
    return weights


def predict(row, weights):
    return sum(row["paired"]["features"][key] * w for key, w in weights.items())


def calibrate(rows, identity, budget):
    if not identity.get("paired_cpu") or budget < 0:
        raise ValueError("need --paired runs and a nonnegative size allowance")
    terms = None
    pools = {}
    for source, pool in gpu.groups(rows).items():
        limit = min(r["bytes"] for r in pool) * (100 + budget) // 100
        for row in pool:
            pair = row.get("paired")
            if not pair:
                raise ValueError("missing paired observation")
            features = pair["features"]
            if terms is None:
                terms = set(features)
            if (set(features) != terms or features.get("output") != row["raw_bytes"]
                    or not all(type(v) is int and v >= 0 for v in features.values())):
                raise ValueError("inconsistent host features")
            for phase in ("screen_ns", "replay_ns"):
                values = pair["cpu_" + phase]
                if len(values) != len(row[phase]) or not all(math.isfinite(v) and v > 0 for v in values):
                    raise ValueError("incomplete CPU measurements")
        pools[source] = [r for r in pool if r["bytes"] <= limit]
    if len(pools) < 2:
        raise ValueError("need at least two distinct inputs for held-out evaluation")
    all_rows = [r for pool in pools.values() for r in pool]
    held = {}
    for source, pool in pools.items():
        training = [r for r in all_rows if r["input_sha256"] != source]
        held[source] = {}
        predictions = {}
        for target in TARGETS:
            weights = fit(training, target)
            predictions[target] = [predict(r, weights) for r in pool]
        cpu, gpu_times = predictions["cpu"], predictions["gpu"]
        cpu_floor, gpu_floor = max(1, min(cpu)), max(1, min(gpu_times))
        predictions["shared"] = [max(c / cpu_floor, g / gpu_floor)
                                 for c, g in zip(cpu, gpu_times)]
        for target, scores in predictions.items():
            if target == "gpu":
                i = gpu.compact_index(scores, pool)
            else:
                i = min(range(len(pool)), key=lambda j: (scores[j], pool[j]["bytes"]))
            first = pool[i]
            held[source][target] = {
                "name": first["name"], "bytes": first["bytes"],
                "cpu_ns": median(first["paired"]["cpu_replay_ns"]),
                "gpu_ns": median(first["replay_ns"]),
                "predicted_ns": cpu[i] + gpu_times[i] if target == "shared" else scores[i],
            }
    return dict(schema="paired-v1", identity=identity, budget_pct=budget,
                weights={target: fit(all_rows, target) for target in TARGETS},
                leave_input_out=held)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--budget", type=int, default=10)
    args = parser.parse_args()
    rows, _, identity = gpu.load_runs(args.runs)
    print(json.dumps(calibrate(rows, identity, args.budget), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
