#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
"""Compare decode throughput at explicit size limits against the current encoder."""

import argparse
import random
import subprocess
import tempfile
from pathlib import Path
from statistics import median

import oracle


def candidates(pin):
    """Use only identities from old runs, including both refinement arms."""
    trees = {r["tree"] for r in pin["measurements"]}
    for step in pin.get("history", []):
        for arm in ("guided", "random"):
            trees.update(step.get(arm, {}))
    trees.discard("@default")
    return sorted(trees)


def limits(rows):
    floor = min(r["bytes"] for r in rows)
    caps = {f"plus_{pct}pct": floor * (100 + pct) // 100 for pct in range(6)}
    for name in ("default", "fast", "exact"):
        caps[name] = next(r["bytes"] for r in rows if name in r["names"])
    for pct in (3, 4):
        caps[f"keep_{pct}pct"] = max(caps["default"], caps[f"plus_{pct}pct"])
    return caps


def experiment(trees, measure, width, rounds):
    """Screen in batches, select together, then replay frozen choices."""
    order = list(trees)
    random.Random(210).shuffle(order)
    feedback = {}
    for start in range(0, len(order), width):
        rows = measure(order[start : start + width], 8, 1000 + start)
        ref = next(r for r in rows if "fast" in r["names"])
        for row in rows:
            relative = median(t / u for t, u in zip(row["times"], ref["times"]))
            feedback.setdefault(
                row["tree"],
                dict(
                    tree=row["tree"],
                    names=row["names"],
                    bytes=row["bytes"],
                    relative=relative,
                    projected_ns=row.get("projected_ns"),
                    column_ns=row.get("column_ns"),
                ),
            )
    caps = limits(list(feedback.values()))
    ranked = sorted(
        feedback.values(), key=lambda r: (r["relative"], r["bytes"], r["tree"])
    )
    nominees = set()
    for cap in set(caps.values()):
        eligible = [r["tree"] for r in ranked if r["bytes"] <= cap]
        nominees.update(eligible[:10])
        # Time both model picks on the same fixed trees, even if they screened poorly.
        modeled = [r for r in ranked if r["bytes"] <= cap and r["projected_ns"] is not None]
        for field in ("projected_ns", "column_ns"):
            scored = [r for r in modeled if r[field] is not None]
            if scored:
                pick = min(scored, key=lambda r: (r[field], r["bytes"], r["tree"]))
                nominees.add(pick["tree"])

    def checked(wires, count, schedule):
        rows = measure(sorted(wires), count, schedule)
        for row in rows:
            if row["bytes"] != feedback[row["tree"]]["bytes"]:
                raise ValueError("encoded size changed between passes")
        return rows

    selection = checked(nominees, rounds, 21000)
    frontier = oracle.pareto(selection)
    targets = {name: oracle.winner(frontier, cap)["tree"] for name, cap in caps.items()}
    replay = checked(set(targets.values()), 2 * rounds, 21001)
    return dict(
        screened=list(feedback.values()),
        measurements=selection,
        frontier=[r["tree"] for r in frontier],
        limits=caps,
        winners=targets,
        replay=replay,
    )


def compare(args, worker, system, source):
    case = dict(
        name=source.name,
        sha256=oracle.digest(source.read_bytes()),
        block=args.block,
        mode=args.mode,
        backend=args.backend,
    )
    name = f"{source.name}-{args.mode}-{args.block}-{args.backend}.json"
    pin = oracle.load_pin(args.against / name, case)

    def measure(wires, rounds, schedule):
        settings = dict(
            file=source,
            mode=args.mode,
            backend=args.backend,
            block=args.block,
            include_default=True,
            schedule=schedule,
        )
        labels = {w: "candidate" for w in wires if w != "@default"}
        return oracle.measure(worker, settings, labels, rounds)

    n = source.stat().st_size
    width = max(1, min(96, (160 << 20) // n))
    result = experiment(candidates(pin), measure, width, args.rounds)
    oracle.write_new(
        args.out / name,
        dict(
            schema=oracle.SCHEMA,
            case=case,
            system=system,
            script=oracle.digest(Path(__file__).read_bytes()),
            input_bytes=n,
            **result,
        ),
    )
    rows = {r["tree"]: r for r in result["replay"]}
    base = rows["@default"]
    print(
        source.name,
        "default",
        base["bytes"],
        "bytes",
        f"{n / base['confirm_ns']:.2f} GB/s",
    )
    for policy, wire in result["winners"].items():
        r = rows[wire]
        print(
            f"  {policy:12} {r['bytes']:10} B  {n / r['confirm_ns']:6.2f} GB/s  {oracle.paired(base, r) - 1:+.2%}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument(
        "--against", required=True, type=Path, help="seed pins or refinement trials"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--block", type=int, default=16384)
    parser.add_argument("--mode", choices=["ph", "pha"], default="pha")
    parser.add_argument(
        "--backend",
        choices=["neon", "avx2", "avx512"],
        help="defaults to the worker's choice for this host",
    )
    parser.add_argument("--rounds", type=int, default=24)
    args = parser.parse_args()
    sources = list(oracle.inputs(args))
    if (
        not sources
        or len({p.name for p in sources}) != len(sources)
        or any(not p.stat().st_size for p in sources)
    ):
        parser.error("expected non-empty inputs with distinct filenames")
    if args.rounds < 4 or args.rounds % 4 or not 1 <= args.block <= 32768:
        parser.error("require rounds divisible by four and a valid block size")
    if args.out.exists():
        parser.error("choose a new output directory")
    worker = oracle.build()
    args.backend = args.backend or oracle.default_backend(
        subprocess.run([worker, "--help"], check=True, capture_output=True, text=True).stdout
    )
    oracle.check_pins(args, sources, [args.block])
    system = oracle.identity(worker)
    args.out.mkdir(parents=True)
    for path in sources:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / path.name
            source.write_bytes(path.read_bytes())
            compare(args, worker, system, source)


if __name__ == "__main__":
    main()
