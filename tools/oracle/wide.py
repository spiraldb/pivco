#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
"""Compare multi-node search with single edits at equal full-column trial counts."""

import random
from collections import Counter
from itertools import islice
from pathlib import Path
from time import perf_counter

import exhaustive
import neighbors
import oracle
import refine
import regions


def proposals(pool, counts, budget, rng):
    # Archive every measured tree. Give dominated trees another chance as parents.
    leaders = refine.leaders(pool)
    rest = [w for w in pool if w not in leaders]
    parents = leaders + rng.sample(rest, min(4, len(rest)))
    streams = [(None, regions.restart(counts, rng))]
    for parent in parents:
        streams.extend(
            [
                (parent, neighbors.neighbors(parent)),
                (parent, regions.rebuild(parent, rng)),
                (parent, regions.regroup(parent, counts, rng)),
            ]
        )
    draws = {}
    while streams:
        active = []
        for parent, it in streams:
            for wire, op, level in it:
                if wire not in pool and wire not in draws:
                    draws[wire] = dict(parent=parent, op=op, level=level)
                    active.append((parent, it))
                    if len(draws) == budget:
                        return draws
                    break
        streams = active
    return draws


def tree_bytes(wire):
    """The single hex-encoded tree sits before the 4-byte aligned directory."""
    size = len(wire) // 2
    return (size + 3) // 4 * 4


def shortlist(draws, scores, pool, scale, width, rng):
    # A sample can misprice rare symbols. Anchor the change to a measured
    # parent, and also rank raw samples so a bad parent cannot veto a jump.
    for w, move in draws.items():
        p = move["parent"] or min(pool, key=lambda key: pool[key]["bytes"])
        size, ns = scores[w]
        base, cost = scores[p]
        # Only the block payload scales with sample size. Each tree is stored once.
        fixed = tree_bytes(w) - tree_bytes(p)
        move.update(
            sample_bytes=size,
            sample_ns=ns,
            size=pool[p]["bytes"] + fixed + (size - base - fixed) * scale,
            latency=pool[p]["screen_ns"] * (ns / cost if cost else 1),
        )
    caps = oracle.select_targets(list(pool.values()))
    for move in draws.values():
        for name in ("fast", "exact"):
            excess = max(0, move["size"] - caps[name]["cap"])
            move[name] = (excess, move["latency"])
    keys = ("size", "fast", "sample_bytes", "exact", "sample_ns")
    shuffled = list(draws)
    rng.shuffle(shuffled)
    queues = [iter(sorted(shuffled, key=lambda w: draws[w][k])) for k in keys]
    # Reserve a slot for long jumps independent of all scores.
    queues.append(
        iter(
            sorted(
                shuffled,
                key=lambda w: draws[w]["op"] not in {"rebuild", "restart", "regroup"},
            )
        )
    )
    chosen = {}
    for i in range(min(width, len(draws))):
        q = i % len(queues)
        w = next(w for w in queues[q] if w not in chosen)
        chosen[w] = dict(draws[w], via=keys[q] if q < len(keys) else "wildcard")
    return chosen


def nominate(pool):
    # Limit the common final schedule even for thousands of trials.
    return {t["tree"] for t in oracle.select_targets(list(pool.values())).values()}


def descend(wire, score):
    """Steepest strict byte descent. Equal-size paths can still leave a plateau."""
    path = []
    while True:
        edits = {w for w, _, _ in neighbors.neighbors(wire)}
        sizes = score(sorted(edits | {wire}))
        best = min(sizes, key=sizes.get)
        path.append(
            dict(
                tree=wire,
                bytes=sizes[wire],
                neighbors=len(edits),
                ties=sum(sizes[w] == sizes[wire] for w in edits),
            )
        )
        if sizes[best] >= sizes[wire]:
            return path
        wire = best


def race(args, case, data, counts, initial, score, measure):
    """Share timed batches, but only let each search observe its own draws."""
    block = case["block"]
    pools = {"seed": initial, "guided": initial.copy(), "wide": initial.copy()}
    local = random.Random(oracle.fingerprint([args.seed, case]))
    rng = random.Random(oracle.fingerprint(["wide", args.seed, case]))
    history = []
    seen = set()
    blocks = (len(data) + block - 1) // block
    finalists = set(initial)
    for step in range(args.steps):
        start = perf_counter()
        guided = refine.propose(pools["guided"], args.width, local, True)
        if not guided:
            break
        middle = perf_counter()
        draws = proposals(pools["wide"], counts, args.width * args.factor, rng)
        if not draws:
            break
        seen.update(draws)
        indices = sorted(rng.sample(range(blocks), min(blocks, 2)))
        sample = b"".join(data[i * block : (i + 1) * block] for i in indices)
        parents = {m["parent"] for m in draws.values() if m["parent"]}
        parents.add(min(pools["wide"], key=lambda w: pools["wide"][w]["bytes"]))
        scores = score(sample, sorted(parents.union(draws)))
        wide = shortlist(
            draws, scores, pools["wide"], len(data) / len(sample), len(guided), rng
        )
        guided = dict(islice(guided.items(), len(wide)))
        stop = perf_counter()
        batch = refine.normalized(measure(guided.keys() | wide.keys()))
        for label, moves in [("guided", guided), ("wide", wide)]:
            for wire, move in moves.items():
                row = batch[wire]
                pools[label][wire] = row
                move.update(bytes=row["bytes"], relative_time=row["screen_ns"])
        history.append(
            dict(
                guided=guided,
                wide=wide,
                blocks=indices,
                screened=len(draws),
                guided_s=middle - start,
                wide_s=stop - middle,
                shared_measure_s=perf_counter() - stop,
            )
        )
        if step + 1 in (3, 12):
            for label in ["wide", "guided"]:
                finalists.update(nominate(pools[label]))
    for pool in pools.values():
        finalists.update(nominate(pool))
    rows = measure(finalists, args.rounds)
    targets = refine.select(rows, pools)
    replay = measure(
        {t["tree"] for arm in targets.values() for t in arm.values()}, args.rounds * 2
    )
    return pools, history, len(seen), rows, targets, replay


def calibrate(args, dest, name, case, system, counts, targets, sizes, measure):
    # Audit only after freezing the results, outside both trial budgets.
    if args.exhaustive:
        exact = exhaustive.enumerate_sizes(counts, sizes)
        best = min(exact, key=exact.get)
        checked = {r["tree"]: r["bytes"] for r in measure([best])}
        if checked[best] != exact[best]:
            raise ValueError("exhaustive winner changed size on replay")
        oracle.write_new(
            dest / "exhaustive" / name, dict(case=case, system=system, sizes=exact)
        )
        print(
            case["name"],
            "active-alphabet trees",
            len(exact),
            "min bytes",
            exact[best],
            flush=True,
        )
    if args.audit:
        for arm in ("guided", "wide"):
            target = targets[arm]["plus_0bp"]
            path = descend(target["tree"], sizes)
            if path[0]["bytes"] != target["cap"]:
                raise ValueError("inconsistent starting size")
            end = path[-1]
            oracle.write_new(
                dest / "audit" / arm / name, dict(case=case, system=system, path=path)
            )
            print(
                case["name"],
                arm,
                "strict descent",
                target["cap"],
                "->",
                end["bytes"],
                "neighbors",
                end["neighbors"],
                "ties",
                end["ties"],
                flush=True,
            )


def compare(args, worker, system, source, dest):
    data = source.read_bytes()
    counts = Counter(data)
    case = dict(
        name=source.name,
        sha256=oracle.digest(data),
        block=oracle.BLOCK_SIZE,
        mode=args.mode,
        backend=args.backend,
    )
    name = f"{source.name}-{args.mode}-{oracle.BLOCK_SIZE}-{args.backend}.json"
    pin = oracle.load_pin(args.against / name, case)
    settings = dict(file=source, mode=args.mode, backend=args.backend)

    def measure(wires, rounds=8):
        return oracle.measure(
            worker, settings, dict.fromkeys(sorted(wires), "trial"), rounds
        )

    def score(sample, wires):
        return oracle.screen(worker, settings, sample, wires)

    def sizes(wires):
        return {w: size for w, (size, _) in score(data, wires).items()}

    initial = refine.normalized(measure([r["tree"] for r in pin["measurements"]]))
    pools, history, distinct, rows, targets, replay = race(
        args, case, data, counts, initial, score, measure
    )
    recipe = dict(
        steps=args.steps,
        width=args.width,
        factor=args.factor,
        seed=args.seed,
        rounds=args.rounds,
        audit=args.audit,
        exhaustive=args.exhaustive,
        scripts={
            p.name: oracle.digest(p.read_bytes())
            for p in map(
                Path,
                (
                    __file__,
                    neighbors.__file__,
                    regions.__file__,
                    refine.__file__,
                    exhaustive.__file__,
                ),
            )
        },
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
    oracle.write_new(
        dest / "trials" / name,
        dict(
            shared,
            seed=list(pools["seed"]),
            started_from=pin["created"],
            historical=pin["system"] != system,
            history=history,
            distinct_screened=distinct,
            targets=targets,
            measurements=rows,
            replay=replay,
        ),
    )
    for label, pool in pools.items():
        subset = [r for r in rows if r["tree"] in pool]
        chosen = targets[label]
        oracle.write_new(
            dest / label / name,
            dict(
                shared,
                state=label,
                measurements=subset,
                targets=chosen,
                summary=oracle.describe(subset, chosen),
            ),
        )
    print(
        name,
        "screened",
        distinct,
        "timed per arm",
        len(pools["wide"]) - len(pools["seed"]),
        "min bytes",
        {k: t["plus_0bp"]["cap"] for k, t in targets.items()},
        flush=True,
    )
    # Preserve the completed race if an optional diagnostic fails.
    calibrate(args, dest, name, case, system, counts, targets, sizes, measure)


def check_inputs(args, files):
    if args.exhaustive:
        for path in files:
            if not 1 <= len(set(path.read_bytes())) <= regions.MAX_EXACT:
                raise ValueError(f"--exhaustive requires one to six active symbols in {path}")


def positive(value):
    if int(value) < 1:
        raise ValueError("expected positive integer")
    return int(value)


if __name__ == "__main__":
    parser = refine.parser_for(__doc__)
    parser.set_defaults(steps=24)
    parser.add_argument(
        "--factor", type=positive, default=24, help="sample trials per full trial"
    )
    parser.add_argument(
        "--exhaustive",
        action="store_true",
        help="independent active-alphabet calibration (at most six symbols)",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="check all single edits until no strict size improvement remains",
    )
    refine.run(parser, compare, check_inputs)
