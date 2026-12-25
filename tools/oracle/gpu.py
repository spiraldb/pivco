#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Score GPU byte decodes against independently replayed size-budget picks."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median

import gpu_cost

SCHEMA = 2
LEGACY_TIERS = (0, 1, 5, 20, 50)
TIERS = (0, 1, 5, 10, 20, 50)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def groups(rows):
    out = {}
    for row in rows:
        if row.get("alias") is None:
            out.setdefault(row["input_sha256"], []).append(row)
    return out


def compact_index(scores, pool):
    """Mirror the first GPU pick in pivco-cuda/src/selector.rs."""
    cutoff = min(scores) * 1.01
    return min((i for i, t in enumerate(scores) if t <= cutoff),
               key=lambda i: (pool[i]["bytes"], scores[i]))


def picks(rows, coefficients=None, tiers=TIERS):
    out = {}
    for source, pool in groups(rows).items():
        floor = min(r["bytes"] for r in pool)
        choices = {}
        for tier in tiers:
            limit = floor * (100 + tier) // 100
            allowed = [r for r in pool if r["bytes"] <= limit]
            score = lambda r: gpu_cost.predict(coefficients, r["work"]) if coefficients else median(r["screen_ns"])
            if coefficients:
                best = allowed[compact_index(list(map(score, allowed)), allowed)]
            else:
                # Preserve measured optima and frozen screening files.
                best = min(allowed, key=lambda r: (score(r), r["bytes"], r["stream_sha256"]))
            choices[str(tier)] = dict(name=best["name"], stream_sha256=best["stream_sha256"], limit=limit)
        out[source] = choices
    return out


def validate_rows(rows):
    by_name = {(row["input_sha256"], row["name"]): row for row in rows}
    if len(by_name) != len(rows):
        raise ValueError("duplicate GPU candidate name")
    seen = set()
    for row in rows:
        if row.get("alias") is None:
            key = row["input_sha256"], row["stream_sha256"]
            if key in seen:
                raise ValueError("duplicate GPU stream")
            seen.add(key)
        if (type(row["bytes"]) is not int or row["bytes"] <= 0
                or type(row["raw_bytes"]) is not int or row["raw_bytes"] <= 0
                or set(row["work"]) != set(gpu_cost.TERMS)):
            raise ValueError("invalid stream size or work terms")
        if not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in row["work"].values()):
            raise ValueError("invalid GPU work")
        for field in ("screen_ns", "replay_ns"):
            if len(row[field]) < 2 or not all(math.isfinite(v) and v > 0 for v in row[field]):
                raise ValueError("need at least two positive screening and replay timings")
        if row.get("alias") is not None:
            canonical = by_name.get((row["input_sha256"], row["alias"]))
            if canonical is None or canonical.get("alias") is not None or any(row[k] != canonical[k] for k in ("input_sha256", "stream_sha256", "bytes", "raw_bytes", "work", "screen_ns", "replay_ns")):
                raise ValueError("invalid stream alias")
    for pool in groups(rows).values():
        lengths = {(len(r["screen_ns"]), len(r["replay_ns"])) for r in pool}
        if len(lengths) != 1:
            raise ValueError("unpaired GPU rounds")


def replay(row, floor):
    ns = median(row["replay_ns"])
    return dict(bytes=row["bytes"], replay_ns=ns, replay_GBs=row["raw_bytes"] / ns,
                bits_per_value=8 * row["bytes"] / row["raw_bytes"],
                overhead_pct=100 * (row["bytes"] - floor) / floor)


def shortlist(pool, coefficients, limit):
    """Nominate the smallest file and up to two different tree builders, without timings."""
    allowed = [r for r in pool if r["bytes"] <= limit]
    smallest = min(allowed, key=lambda r: (r["bytes"], r["stream_sha256"]))
    selected = [smallest]
    builders = set()
    for row in sorted(allowed, key=lambda r: (
            gpu_cost.predict(coefficients, r["work"]), r["bytes"], r["stream_sha256"])):
        # Avoid spending both trials on segment lengths of the same builder.
        name = row["name"].rsplit("/", 1)[-1]
        builder = re.sub(r"-s[0-9]+$", "", re.sub(r"^(?:ph|pha|oppha)-", "", name))
        if builder in builders:
            continue
        builders.add(builder)
        if row is not smallest:
            selected.append(row)
        if len(builders) == 2:
            break
    return selected


def paired_speed(reference, candidate):
    return median(a / b for a, b in zip(reference["replay_ns"], candidate["replay_ns"]))


def report(rows, frozen=None, target_gbs=1000.0):
    if not math.isfinite(target_gbs) or target_gbs <= 0:
        raise ValueError("speed target must be finite and positive")
    validate_rows(rows)
    unique = [r for pool in groups(rows).values() for r in pool]
    coefficients = gpu_cost.fit(unique)
    frozen = frozen if frozen is not None else picks(rows)
    if frozen != picks(rows):
        raise ValueError("frozen screening choices differ")
    result = dict(boundary=gpu_cost.BOUNDARY, coefficients=coefficients, smallest={},
                  target_GBs=target_gbs, smallest_at_target={}, tiers={}, leave_input_out={})
    for source, pool in groups(rows).items():
        floor = min(r["bytes"] for r in pool)
        result["smallest"][source] = dict(bytes=floor, distinct_streams=len(pool),
            names=sorted(r["name"] for r in pool if r["bytes"] == floor))
        # Select solely on screening, including when the winner misses on replay.
        qualifying = [r for r in pool if r["raw_bytes"] / median(r["screen_ns"]) >= target_gbs]
        result["smallest_at_target"][source] = None
        if qualifying:
            pick = min(qualifying, key=lambda r: (r["bytes"], median(r["screen_ns"]), r["stream_sha256"]))
            result["smallest_at_target"][source] = dict(
                name=pick["name"], screen_GBs=pick["raw_bytes"] / median(pick["screen_ns"]),
                **replay(pick, floor))
        training = [r for r in unique if r["input_sha256"] != source]
        held_out = gpu_cost.fit(training) if training else None
        model_picks = picks(pool, held_out)[source] if held_out else None
        scored = {}
        for tier, selected in frozen[source].items():
            measured = next(r for r in pool if r["name"] == selected["name"])
            row = dict(selected, **replay(measured, floor))
            if model_picks:
                candidate = next(r for r in pool if r["name"] == model_picks[tier]["name"])
                trials = shortlist(pool, held_out, selected["limit"])
                winner = min(trials, key=lambda r: (median(r["screen_ns"]), r["bytes"], r["stream_sha256"]))
                row.update(
                    model_pick=candidate["name"],
                    model_replay=replay(candidate, floor),
                    model_vs_screen_pick=paired_speed(measured, candidate),
                    shortlist=[r["name"] for r in trials],
                    shortlist_pick=winner["name"],
                    shortlist_replay=replay(winner, floor),
                    shortlist_vs_screen_pick=paired_speed(measured, winner),
                )
            scored[tier] = row
        # Compare the fastest screen pick among the k smallest distinct streams.
        ranked = sorted(pool, key=lambda r: (r["bytes"], r["stream_sha256"]))
        for k in (1, 5, 10, 20):
            if k <= len(ranked):
                pick = min(ranked[:k], key=lambda r: median(r["screen_ns"]))
                scored[f"top-{k}"] = dict(name=pick["name"], **replay(pick, floor))
        result["tiers"][source] = scored
        if held_out:
            result["leave_input_out"][source] = dict(coefficients=held_out,
                median_relative_error=median(abs(gpu_cost.predict(held_out, r["work"]) /
                                                median(r["replay_ns"]) - 1) for r in pool))
    return result


def load_runs(paths):
    """Pool different inputs with the same GPU, build, codec family and timing setup."""
    identity = None
    rows, frozen = [], {}
    for path in paths:
        run = json.loads((path / "identity.json").read_text())
        source = run.pop("input_sha256")
        raw_bytes = run.pop("raw_bytes")
        if type(raw_bytes) is not int or raw_bytes <= 0:
            raise ValueError("invalid GPU input length")
        if (not isinstance(run["device_uuid"], list) or len(run["device_uuid"]) != 16
                or not all(type(v) is int and 0 <= v < 256 for v in run["device_uuid"])
                or not any(run["device_uuid"])):
            raise ValueError("missing active GPU identity")
        legacy = run["schema"] == 1
        if not legacy:
            for key in ("binary_sha256", "kernel", "gpu", "codec", "framing", "family"):
                if not isinstance(run.get(key), str) or not run[key].strip():
                    raise ValueError(f"missing GPU run setting {key}")
            if type(run.get("repeats")) is not int or run["repeats"] <= 0:
                raise ValueError("invalid graph repeat count")
        profile = "byte-logical-v1" if legacy else "byte-logical-v2"
        if (run["schema"] not in (1, SCHEMA) or run["boundary"] != gpu_cost.BOUNDARY
                or run["work_profile"] != profile):
            raise ValueError("unsupported GPU measurement identity")
        if identity is not None and run != identity:
            raise ValueError("GPU runs must have the same execution settings")
        if source in frozen:
            raise ValueError("repeated GPU input")
        identity = run
        batch = json.loads((path / "rows.json").read_text())
        selected = json.loads((path / "frozen.json").read_text())
        # Validate the original frozen tiers before adding a screening-only
        # 10% choice for older runs. Missing predictors are inactive in v1.
        if legacy:
            for row in batch:
                if set(row["work"]) != set(gpu_cost.LEGACY_TERMS):
                    raise ValueError("invalid legacy work terms")
                row["work"] = dict.fromkeys(gpu_cost.TERMS, 0) | row["work"]
        validate_rows(batch)
        if not batch or selected != picks(batch, tiers=LEGACY_TIERS if legacy else TIERS):
            raise ValueError("missing or modified frozen screening choices")
        for row in batch:
            if row["raw_bytes"] != raw_bytes:
                raise ValueError("GPU input length mismatch")
            if row["input_sha256"] != source or row["mode"] != run["family"]:
                raise ValueError("GPU row does not match run")
            if len(row["screen_ns"]) * 2 != run["rounds"] or len(row["replay_ns"]) * 2 != run["rounds"]:
                raise ValueError("incomplete GPU run")
            if not row["alias"]:
                wire = path / row["stream_file"]
                if wire.name != row["stream_file"] or wire.is_symlink() or not wire.is_file():
                    raise ValueError("expected a local GPU stream file")
                if wire.stat().st_size != row["bytes"] or digest(wire) != row["stream_sha256"]:
                    raise ValueError("changed GPU stream")
        frozen.update(picks(batch) if legacy else selected)
        rows.extend(batch)
    if not rows:
        raise ValueError("no GPU measurements")
    return rows, frozen, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--target-gbs", type=float, default=1000.0,
                        help="find the smallest stream reaching this decoded GB/s on screening")
    args = parser.parse_args()
    try:
        rows, frozen, identity = load_runs(args.runs)
        result = report(rows, frozen, args.target_gbs) | {"identity": identity}
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
