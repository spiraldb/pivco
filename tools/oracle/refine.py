#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
"""Challenge a saved oracle search with guided tree edits and a random control."""

import argparse
import random
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import neighbors
import oracle


def leaders(pool):
    """Preserve both ends of the tradeoff and both preset budgets."""
    rows = list(pool.values())
    targets = oracle.select_targets(rows)
    names = ("plus_0bp", "exact", "fast", "plus_100bp", "speed")
    return list(dict.fromkeys(targets[name]["tree"] for name in names))


def propose(pool, budget, rng, guided):
    parents = list(pool)
    rng.shuffle(parents)
    if guided:
        parents = list(dict.fromkeys(leaders(pool) + parents))
    # Give several parents a turn before exhausting the best one's edits.
    proposals = {}
    for start in range(0, len(parents), 5):
        streams = []
        for parent in parents[start : start + 5]:
            options = list(neighbors.neighbors(parent))
            rng.shuffle(options)
            if guided:
                # Prefer shallow edits and moves that change the decoder's work.
                options.sort(
                    key=lambda x: (x[2] + (x[1] in {"reverse", "exchange"}), x[2])
                )
            streams.append((parent, iter(options)))
        while streams:
            active = []
            for parent, it in streams:
                for wire, op, level in it:
                    if wire not in pool and wire not in proposals:
                        proposals[wire] = dict(parent=parent, op=op, level=level)
                        active.append((parent, it))
                        if len(proposals) == budget:
                            return proposals
                        break
            streams = active
    return proposals


def normalized(rows):
    # Feedback spans several batches. Normalize to Fast in that same batch.
    ref = next(r for r in rows if "fast" in r["names"])
    return {
        r["tree"]: dict(
            r, screen_ns=median(t / u for t, u in zip(r["times"], ref["times"]))
        )
        for r in rows
    }


def explore(measure, seed, steps, width, rng):
    # Timing-dependent parent choices must not consume the control's draws.
    control = random.Random(rng.getrandbits(128))
    initial = normalized(measure(seed, 8))
    pools = {"seed": initial, "guided": initial.copy(), "random": initial.copy()}
    history = []
    for _ in range(steps):
        g = propose(pools["guided"], width, rng, True)
        r = propose(pools["random"], width, control, False)
        count = min(len(g), len(r))
        if not count:
            break
        draws = {
            "guided": dict(list(g.items())[:count]),
            "random": dict(list(r.items())[:count]),
        }
        batch = normalized(
            measure(dict.fromkeys([*draws["guided"], *draws["random"]], "trial"), 8)
        )
        for arm, moves in draws.items():
            for wire, move in moves.items():
                pools[arm][wire] = batch[wire]
                move.update(
                    bytes=batch[wire]["bytes"], relative_time=batch[wire]["screen_ns"]
                )
        history.append(draws)
    return pools, history


def select(rows, pools):
    return {
        arm: oracle.select_targets([r for r in rows if r["tree"] in pool])
        for arm, pool in pools.items()
    }


def refine(args, worker, system, source, block, dest):
    case = dict(
        name=source.name,
        sha256=oracle.digest(source.read_bytes()),
        block=block,
        mode=args.mode,
        backend=args.backend,
    )
    name = f"{source.name}-{args.mode}-{block}-{args.backend}.json"
    pin = oracle.load_pin(args.against / name, case)
    settings = dict(file=source, mode=args.mode, block=block, backend=args.backend)
    seed = {r["tree"]: "seed" for r in pin["measurements"]}

    # Never inherit timings from a prior machine, decoder or benchmark run.
    def measure(candidates, rounds):
        return oracle.measure(worker, settings, candidates, rounds)

    rng = random.Random(oracle.fingerprint([args.seed, case]))
    pools, history = explore(measure, seed, args.steps, args.width, rng)
    # Choose all three arms in a single randomized schedule, then freeze the
    # winners. A final independent schedule times only those finalists.
    labels = {w: "trial" for pool in pools.values() for w in pool}
    rows = measure(labels, args.rounds)
    targets = select(rows, pools)
    finalists = {
        t["tree"]: "finalist" for arm in targets.values() for t in arm.values()
    }
    replay = measure(finalists, args.rounds * 2)
    recipe = dict(
        steps=args.steps,
        width=args.width,
        seed=args.seed,
        rounds=args.rounds,
        script=oracle.digest(Path(__file__).read_bytes()),
        edits=oracle.digest(Path(neighbors.__file__).read_bytes()),
    )
    shared = dict(
        schema=oracle.SCHEMA,
        case=case,
        system=system,
        created=args.created,
        search_key=None,
        model_points=0,
        recipe=recipe,
    )
    details = dict(
        started_from=pin["created"],
        historical=pin["system"] != system,
        seed=list(pools["seed"]),
        history=history,
        targets=targets,
        measurements=rows,
        replay=replay,
    )
    oracle.write_new(dest / "trials" / name, dict(shared, **details))
    for arm, pool in pools.items():
        subset = [r for r in rows if r["tree"] in pool]
        chosen = targets[arm]
        oracle.write_new(
            dest / arm / name,
            dict(
                shared,
                state=arm,
                measurements=subset,
                targets=chosen,
                summary=oracle.describe(subset, chosen),
            ),
        )
    sizes = [a["plus_0bp"]["cap"] for a in targets.values()]
    print(
        name,
        "added per arm",
        len(pools["guided"]) - len(pools["seed"]),
        "min bytes (seed/guided/random)",
        *sizes,
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument(
        "--against", type=Path, required=True, help="directory of seed pins"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="new experiment directory"
    )
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--width", type=int, default=12)
    parser.add_argument("--seed", type=int, default=210)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--block", type=int, action="append")
    parser.add_argument("--mode", choices=["ph", "pha"], default="pha")
    parser.add_argument(
        "--backend",
        choices=["neon", "avx2", "avx512"],
        help="defaults to the worker's choice for this host",
    )
    args = parser.parse_args()
    if min(args.width, args.steps) < 1 or args.rounds < 4 or args.rounds % 4:
        parser.error("positive steps and width, rounds a positive multiple of four")
    files = list(oracle.inputs(args))
    blocks = args.block or [16384]
    if (
        not files
        or len({p.name for p in files}) != len(files)
        or any(not 1 <= block <= 32768 for block in blocks)
        or len(set(blocks)) != len(blocks)
    ):
        parser.error("require distinct filenames and distinct block sizes in 1..32768")
    if args.out.exists():
        parser.error("choose a new output directory")
    worker = oracle.build()
    args.backend = args.backend or oracle.default_backend(
        subprocess.run([worker, "--help"], check=True, capture_output=True, text=True).stdout
    )
    oracle.check_pins(args, files, blocks)
    system = oracle.identity(worker)

    args.created = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    args.out.mkdir(parents=True)
    for file in files:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / file.name
            source.write_bytes(file.read_bytes())
            for block in blocks:
                refine(args, worker, system, source, block, args.out)


if __name__ == "__main__":
    main()
