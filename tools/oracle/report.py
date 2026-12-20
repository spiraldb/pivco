#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
"""Compare current presets with measured oracle targets from a pin or run directory."""

import argparse
import json
from pathlib import Path
from statistics import geometric_mean, median, quantiles

from oracle import BUDGETS, SCHEMA, digest, fingerprint, paired


def shape(tree):
    """Display the top three levels. The tree hash includes symbol order."""
    wire = bytes.fromhex(tree)
    data = iter(wire)

    def visit(level):
        tag = next(data)
        if tag == 0:
            return f"0x{next(data):02x}"
        if tag == 1:
            left, right = visit(level + 1), visit(level + 1)
            return f"({left},{right})" if level < 3 else "..."
        if not (2 <= tag <= 8 or 18 <= tag <= 23):
            raise ValueError("unknown tree opcode")
        depth = tag & 15
        for _ in range(1 << depth):
            next(data)
        return ("H" if tag < 16 else "V") + str(depth)

    try:
        result = visit(0)
    except StopIteration as exc:
        raise ValueError("truncated tree") from exc
    if next(data, None) is not None:
        raise ValueError("trailing tree bytes")
    return digest(wire)[:10] + " " + result


def comparisons(report, budget=None):
    case = report["case"]
    rows = report["measurements"]
    for preset in ("fast", "exact"):
        base = next(r for r in rows if preset in r["names"])
        key = budget or preset
        target = report["targets"][key]
        goal = next(r for r in rows if r["tree"] == target["tree"])
        cap = base["bytes"] if budget is None else target["cap"]
        yield dict(
            column=case["name"],
            block=case["block"],
            mode=case["mode"],
            backend=case["backend"],
            build=fingerprint(report["system"])[:12],
            state=report["state"],
            preset=preset,
            budget=key,
            cap=cap,
            base_bytes=base["bytes"],
            target_bytes=goal["bytes"],
            fits=goal["bytes"] <= cap,
            same_tree=base["tree"] == goal["tree"],
            base_shape=shape(base["tree"]),
            target_shape=shape(goal["tree"]),
            base_ns=base["confirm_ns"],
            target_ns=goal["confirm_ns"],
            speedup=paired(base, goal),
            target_tree=goal["tree"],
        )


def with_replay(pin, replay, budget):
    """Keep independent repeats separate from migrations to different kernels."""
    if (
        replay["state"] != "replay"
        or replay["prior"]["created"] != pin["created"]
        or any(pin[k] != replay[k] for k in ("schema", "case", "system", "targets"))
    ):
        raise ValueError(
            "expected an independent check of this pin on the same build and CPU"
        )
    for first, second in zip(comparisons(pin, budget), comparisons(replay, budget)):
        second["initial_speedup"] = first["speedup"]
        second["repeated_gain"] = (
            min(first["speedup"], second["speedup"]) - 1
            if first["fits"] and second["fits"]
            else None
        )
        yield second


def summary(rows):
    eligible = [r for r in rows if r["fits"]]
    if not eligible:
        return "no eligible trees"
    gains = [r["speedup"] for r in eligible]
    q1, q3 = (
        quantiles(gains, n=4, method="inclusive")[::2] if len(gains) > 1 else gains * 2
    )
    ratio = sum(r["target_bytes"] for r in eligible) / sum(
        r["base_bytes"] for r in eligible
    )
    return (
        f"{len(gains)}/{len(rows)} fit, geomean {geometric_mean(gains) - 1:+.2%}, "
        f"median {median(gains) - 1:+.2%}, IQR [{q1 - 1:+.2%}, {q3 - 1:+.2%}], "
        f"range [{min(gains) - 1:+.2%}, {max(gains) - 1:+.2%}], bytes {ratio - 1:+.2%}"
    )


def write_jsonl(path, rows):
    """Write each comparison as one JSON object with named fields, refusing to overwrite."""
    with path.open("x") as file:
        for r in rows:
            file.write(json.dumps(r, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--jsonl", type=Path, help="write one JSON object per comparison to a new file"
    )
    parser.add_argument(
        "--replay",
        type=Path,
        help="independent check directory for this pin set on this build",
    )
    parser.add_argument(
        "--column", help="show preset and target tree shapes for one input filename"
    )
    parser.add_argument(
        "--budget",
        choices=["speed"] + [f"plus_{bp}bp" for bp in BUDGETS],
        help="use one pinned cap for both presets instead of their current sizes",
    )
    args = parser.parse_args()
    rows = []
    systems = set()
    for path in sorted(args.directory.glob("*.json")):
        report = json.loads(path.read_text())
        if report["schema"] != SCHEMA:
            parser.error(f"unsupported oracle record in {path}")
        if args.column and report["case"]["name"] != args.column:
            continue
        systems.add(
            (
                fingerprint(report["system"]),
                report["case"]["backend"],
                report["case"]["mode"],
            )
        )
        try:
            if args.replay:
                replay = json.loads((args.replay / path.name).read_text())
                rows.extend(with_replay(report, replay, args.budget))
            else:
                rows.extend(comparisons(report, args.budget))
        except (OSError, ValueError) as exc:
            parser.error(f"{path.name}: {exc}")
    if len(systems) != 1:
        parser.error("expected reports for one build, backend and mode")
    if args.jsonl:
        write_jsonl(args.jsonl, rows)
    print(
        rows[0]["backend"],
        rows[0]["mode"],
        rows[0]["build"],
        args.budget or "preset sizes",
    )
    if args.column:
        for r in rows:
            status = f"{r['speedup'] - 1:+.2%}" if r["fits"] else "OVER BUDGET"
            print(r["column"], r["block"], r["preset"], status, r["state"])
            print("  preset", r["base_bytes"], r["base_shape"])
            print("  target", r["target_bytes"], r["target_shape"])
    for name in ("fast", "exact"):
        subset = [r for r in rows if r["preset"] == name]
        print(name, summary(subset))
        if args.replay:
            wins = [r for r in subset if (r["repeated_gain"] or 0) > 0]
            print(
                f"  {len(wins)}/{len(subset)} faster in both runs, largest repeated gains"
            )
            for r in sorted(wins, key=lambda r: -r["repeated_gain"])[:5]:
                print(
                    f"  {r['column']} {r['block']} B  {r['initial_speedup'] - 1:+.2%}  {r['speedup'] - 1:+.2%}"
                )


if __name__ == "__main__":
    main()
