#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
"""Search for Pivco trees, save reproducible targets, or replay a target on new kernels."""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 1
BLOCK_SIZE = 32768
BUDGETS = (0, 25, 50, 100, 200, 500)  # basis points


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True).encode())


def cpu():
    if platform.system() == "Darwin":
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    info = Path("/proc/cpuinfo")
    fields = {
        "model name",
        "CPU implementer",
        "CPU part",
        "CPU revision",
        "microcode",
        "flags",
        "Features",
    }
    if info.is_file():
        return sorted(
            {s for s in info.read_text().splitlines() if s.split(":")[0].strip() in fields}
        )
    return platform.processor()


def build():
    cmd = [
        "cargo",
        "build",
        "--release",
        "--locked",
        "-p",
        "pivco-oracle",
        "--message-format=json-render-diagnostics",
    ]
    output = subprocess.check_output(cmd, cwd=ROOT, text=True)
    for line in output.splitlines():
        obj = json.loads(line)
        if obj.get("executable") and obj["target"]["name"] == "pivco-oracle":
            return Path(obj["executable"])
    raise RuntimeError("cargo did not produce the oracle worker")


def default_backend(help_text):
    """Read the worker's run-time default backend from its `--help` text."""
    # Clap can wrap both the description and the default onto continuation lines.
    for option in re.split(r"\n(?=[ \t]*-)", help_text):
        if option.lstrip().startswith("--backend <backend>"):
            found = re.search(r"\[default:\s+(neon|avx2|avx512)\]", option)
            if found:
                return found.group(1)
    raise RuntimeError("the oracle worker did not report a default backend")


def identity(worker):
    sources = {
        str(p.relative_to(ROOT)): digest(p.read_bytes())
        for p in sorted((ROOT / "src").rglob("*.rs"))
    }
    return {
        "architecture": platform.machine(),
        "cpu": cpu(),
        "os": platform.system(),
        "rustc": subprocess.check_output(["rustc", "-Vv"], cwd=ROOT, text=True).strip(),
        "worker": digest(worker.read_bytes()),
        "sources": fingerprint(sources),
        "driver": digest(Path(__file__).read_bytes()),
    }


def invoke(worker, settings, phase, output, **extra):
    options = dict(settings, **extra)
    command = [worker, options.pop("file"), "--output", output]
    if phase in ("measure", "screen"):
        command.append("--" + phase)
    for key, value in options.items():
        if key == "include_default":
            if value:
                command.append("--include-default")
            continue
        command.extend([f"--{key}", str(value)])
    subprocess.run(command, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)


def search_key(case, system, orders, variants):
    return fingerprint([SCHEMA, case, system, orders, variants])


def frontier(worker, settings, cache):
    """Cache model decisions only. Every throughput number comes from a new run."""
    path = cache / "frontier.jsonl"
    cache.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            result = Path(tmp) / "frontier.jsonl"
            invoke(worker, settings, "search", result)
            result.replace(path)
    rows = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        rows.append(
            dict(
                order=row["order"],
                policy=row["layout"],
                bytes=int(row["bytes"]),
                ns=float(row["decode_ns"]),
                priced_bytes=int(row["model_bytes"]),
                priced_ns=float(row["model_decode_ns"]),
                tree=row["tree"],
            )
        )
    if not rows:
        raise ValueError("empty model frontier")
    return rows


def sample(rows, limit):
    """Round-robin across orders and policies, from each end towards the middle."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["order"], row["policy"]].append(row)
    chosen = {}
    for group in groups.values():
        # Choose both extremes and then bisect each remaining interval.
        todo = [(0, len(group) - 1)]
        indices = [0, len(group) - 1]
        for lo, hi in todo:
            if hi - lo > 1:
                mid = (lo + hi) // 2
                indices.append(mid)
                todo.extend([(lo, mid), (mid, hi)])
        group[:] = [group[i] for i in dict.fromkeys(indices)]
    for i in range(max(map(len, groups.values()), default=0)):
        for group in groups.values():
            if i < len(group):
                row = group[i]
                chosen.setdefault(row["tree"], row["order"] + "-" + row["policy"])
                if len(chosen) == limit:
                    return chosen
    return chosen


def write_candidates(path, candidates):
    with path.open("x") as f:
        for wire, label in candidates.items():
            print(json.dumps(dict(label=label, tree=wire)), file=f)


def screen(worker, settings, sample, wires):
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "sample"
        source.write_bytes(sample)
        trees = Path(tmp) / "trees.jsonl"
        result = Path(tmp) / "scores.jsonl"
        candidates = dict.fromkeys(wires, "trial")
        write_candidates(trees, candidates)
        invoke(worker, dict(settings, file=source), "screen", result, trees=trees)
        scores = {}
        for line in result.read_text().splitlines():
            row = json.loads(line)
            scores[row["tree"]] = row["bytes"], row["column_ns"]
        if scores.keys() != {w.lower() for w in candidates}:
            raise ValueError("incomplete screening batch")
        return {w: scores[w.lower()] for w in candidates}


def measure(worker, settings, candidates, rounds):
    with tempfile.TemporaryDirectory() as tmp:
        trees = Path(tmp) / "candidates.jsonl"
        result = Path(tmp) / "times.jsonl"
        write_candidates(trees, candidates)
        invoke(worker, settings, "measure", result, trees=trees, rounds=rounds)
        rows = []
        for line in result.read_text().splitlines():
            row = json.loads(line)
            times = list(map(float, row["times_ns"]))
            if len(times) != rounds or min(times) <= 0:
                raise ValueError("invalid worker measurements")
            split = rounds // 2
            rows.append(
                dict(
                    names=row["labels"],
                    tree=row["tree"],
                    bytes=int(row["bytes"]),
                    column_ns=float(row["column_ns"]),
                    # The default encoder's row has no single tree to project.
                    projected_ns=(
                        None
                        if row["model_decode_ns"] is None
                        else float(row["model_decode_ns"])
                    ),
                    times=times,
                    screen_ns=median(times[:split]),
                    confirm_ns=median(times[split:]),
                )
            )
    if {w.lower() for w in candidates} - {r["tree"] for r in rows}:
        raise ValueError("worker omitted a requested tree")
    return rows


def pareto(rows):
    """Retain one tree per nondominated (encoded bytes, screening time) point."""
    frontier = []
    for row in sorted(rows, key=lambda r: (r["bytes"], r["screen_ns"], r["tree"])):
        if not frontier or row["screen_ns"] < frontier[-1]["screen_ns"]:
            frontier.append(row)
    return frontier


def winner(rows, cap):
    return min(
        (r for r in rows if r["bytes"] <= cap),
        key=lambda r: (r["screen_ns"], r["bytes"], r["tree"]),
    )


def select_targets(rows):
    floor = min(row["bytes"] for row in rows)
    caps = {f"plus_{bp}bp": floor * (10000 + bp) // 10000 for bp in BUDGETS}
    for name in ("fast", "exact"):
        caps[name] = next(r["bytes"] for r in rows if name in r["names"])
    caps["speed"] = max(row["bytes"] for row in rows)
    return {key: dict(cap=cap, tree=winner(rows, cap)["tree"]) for key, cap in caps.items()}


def paired(a, b):
    start = len(a["times"]) // 2
    return median(x / y for x, y in zip(a["times"][start:], b["times"][start:]))


def describe(rows, targets):
    by_tree = {r["tree"]: r for r in rows}
    summary = {}
    for name in ("fast", "exact"):
        base = next(r for r in rows if name in r["names"])
        goal = by_tree[targets[name]["tree"]]
        summary[name] = {
            "bytes": base["bytes"],
            "ns": base["confirm_ns"],
            "target_bytes": goal["bytes"],
            "target_ns": goal["confirm_ns"],
            "target_speedup": paired(base, goal),
            "size_ratio": goal["bytes"] / base["bytes"],
            "fits": goal["bytes"] <= base["bytes"],
        }
    for name, target in targets.items():
        goal = by_tree[target["tree"]]
        if name not in summary:
            summary[name] = dict(
                target_bytes=goal["bytes"],
                target_ns=goal["confirm_ns"],
                fits=goal["bytes"] <= target["cap"],
            )
        summary[name]["cap"] = target["cap"]
    return summary


def inputs(args):
    for path in args.inputs:
        files = sorted(path.iterdir()) if path.is_dir() else [path]
        for source in files:
            if source.is_file() and not source.name.startswith("."):
                yield source.absolute()
            elif not path.is_dir():
                raise ValueError(f"missing file {source}")


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Pins are immutable, even if two jobs try to publish the same name.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staging = Path(tmp) / "ready"
        staging.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
        os.link(staging, path)


def load_pin(path, case):
    pin = json.loads(path.read_text())
    if pin["schema"] != SCHEMA or pin["case"] != case:
        raise ValueError(f"input or benchmark configuration differs from {path}")
    return pin


def check_pins(args, files):
    """Fail before starting a multi-column run if any input lacks a matching pin."""
    for source in files:
        checksum = digest(source.read_bytes())
        name = f"{source.name}-{args.mode}-{BLOCK_SIZE}-{args.backend}.json"
        case = dict(name=source.name, sha256=checksum, block=BLOCK_SIZE, mode=args.mode, backend=args.backend)
        load_pin(args.against / name, case)


def evaluate(args, worker, system, source, run):
    case = dict(
        name=source.name,
        sha256=digest(source.read_bytes()),
        block=BLOCK_SIZE,
        mode=args.mode,
        backend=args.backend,
    )
    name = f"{source.name}-{args.mode}-{BLOCK_SIZE}-{args.backend}.json"
    if source.stat().st_size == 0:
        raise ValueError(f"empty input {source}")
    prior = load_pin(args.against / name, case) if args.against else None
    settings = dict(
        file=source,
        mode=args.mode,
        backend=args.backend,
        orders=args.orders,
        variants=args.variants,
    )
    recipe = dict(orders=args.orders, variants=args.variants, limit=args.limit)
    key = search_key(case, system, args.orders, args.variants)
    cache = args.store / "cache" / key
    state = (
        "replay"
        if args.action == "check"
        else ("cached" if (cache / "frontier.jsonl").is_file() else "searched")
    )
    drift = [k for k, v in system.items() if prior and prior["system"].get(k) != v]
    historical = bool(drift)
    if historical:
        state += "+historical"
    models = [] if args.action == "check" else frontier(worker, settings, cache)
    candidates = sample(models, args.limit)
    if prior:
        for tree in prior.get("frontier", []):
            candidates[tree] = "prior"
        for pinned in prior["targets"].values():
            candidates[pinned["tree"]] = "pinned"
    rows = measure(worker, settings, candidates, args.rounds)
    targets = prior["targets"] if args.action == "check" else select_targets(rows)
    summary = describe(rows, targets)
    report = dict(
        schema=SCHEMA,
        case=case,
        system=system,
        state=state,
        recipe=recipe,
        search_key=key if models else None,
        model_points=len(models),
        measurements=rows,
        frontier=[r["tree"] for r in pareto(rows)],
        targets=targets,
        summary=summary,
        created=run.name,
    )
    if prior:
        report["prior"] = dict(
            created=prior["created"],
            historical=historical,
            changed=drift,
            frontier=prior.get("frontier", []),
            summary=describe(rows, prior["targets"]),
        )
    write_new(run / name, report)
    if args.pin:
        write_new(args.pin / name, report)
    gains = " ".join(
        f"{s} {100 * (v['target_speedup'] - 1):+.2f}% ({v['target_bytes']}/{v['bytes']} B)"
        + ("" if v["fits"] else " OVER BUDGET")
        for s, v in summary.items()
        if s in ("fast", "exact")
    )
    for key, entry in summary.items():
        if entry["target_bytes"] > entry["cap"]:
            gains += f" {key} OVER SAVED CAP ({entry['target_bytes']}/{entry['cap']} B)"
    print(f"{name} {state} {len(models)} points {len(rows)} timed | {gains}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["search", "check", "refresh"])
    parser.add_argument("inputs", nargs="+", type=Path, help="raw byte column files or directories")
    parser.add_argument("--mode", choices=["ph", "pha"], default="pha")
    parser.add_argument(
        "--backend",
        choices=["neon", "avx2", "avx512"],
        help="defaults to the worker's choice for this host",
    )
    parser.add_argument(
        "--orders",
        default="frequency,exact,natural",
        help="comma-separated frequency,exact,fast,natural",
    )
    parser.add_argument("--variants", default="full", help="comma-separated full,horizontal")
    parser.add_argument("--limit", type=int, default=32, help="new trees to time, 0 measures all")
    parser.add_argument("--rounds", type=int, default=16, help="multiple of four, half for confirmation")
    parser.add_argument("--store", type=Path, default=ROOT / ".bench-data" / "oracle")
    parser.add_argument("--against", type=Path, help="directory of pinned targets to remeasure")
    parser.add_argument(
        "--pin", type=Path, help="write immutable target files to a fresh directory"
    )
    args = parser.parse_args()
    args.store = args.store.resolve()
    if set(args.orders.split(",")) - {"frequency", "exact", "fast", "natural"}:
        parser.error("unknown symbol order")
    if set(args.variants.split(",")) - {"full", "horizontal"}:
        parser.error("unknown policy")
    if (
        args.rounds < 4
        or args.rounds % 4
        or args.limit < 0
    ):
        parser.error("invalid rounds or limit")
    if bool(args.against) != (args.action != "search") or (args.pin and args.action == "check"):
        parser.error("check and refresh require --against. Only search and refresh can create pins")
    if args.pin and args.pin.exists():
        parser.error("choose a new --pin directory to preserve existing targets")
    files = list(inputs(args))
    if (
        not files
        or len({f.name for f in files}) != len(files)
    ):
        parser.error("require distinct input filenames")
    worker = build()
    args.backend = args.backend or default_backend(
        subprocess.run([worker, "--help"], check=True, capture_output=True, text=True).stdout
    )
    system = identity(worker)
    run = args.store / "runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    print(f"Reports {run}", flush=True)
    for source in files:
        # Both worker phases must see the exact bytes identified by the cache key.
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp) / source.name
            snapshot.write_bytes(source.read_bytes())
            evaluate(args, worker, system, snapshot, run)


if __name__ == "__main__":
    main()
