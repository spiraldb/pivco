#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Score GPU byte decodes against independently replayed size-budget picks."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import gpu_cost

SCHEMA = 1
TIERS = (0, 1, 5, 20, 50)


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


def picks(rows, coefficients=None):
    out = {}
    for source, pool in groups(rows).items():
        floor = min(r["bytes"] for r in pool)
        choices = {}
        for tier in TIERS:
            limit = floor * (100 + tier) // 100
            allowed = [r for r in pool if r["bytes"] <= limit]
            score = lambda r: gpu_cost.predict(coefficients, r["work"]) if coefficients else median(r["screen_ns"])
            best = min(allowed, key=lambda r: (score(r), r["bytes"], r["stream_sha256"]))
            choices[str(tier)] = dict(name=best["name"], stream_sha256=best["stream_sha256"], limit=limit)
        out[source] = choices
    return out


def validate_rows(rows):
    names = set()
    seen = set()
    for row in rows:
        if row["name"] in names:
            raise ValueError("duplicate GPU candidate name")
        names.add(row["name"])
        if row.get("alias") is None:
            key = row["input_sha256"], row["stream_sha256"]
            if key in seen:
                raise ValueError("duplicate GPU stream")
            seen.add(key)
        if row["bytes"] <= 0 or set(row["work"]) != set(gpu_cost.TERMS):
            raise ValueError("invalid stream size or work terms")
        if not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in row["work"].values()):
            raise ValueError("invalid GPU work")
        for field in ("screen_ns", "replay_ns"):
            if len(row[field]) < 2 or not all(math.isfinite(v) and v > 0 for v in row[field]):
                raise ValueError("need at least two positive screening and replay timings")
        if row.get("alias") is not None:
            canonical = next((r for r in rows if r["name"] == row["alias"]), None)
            if canonical is None or canonical.get("alias") is not None or any(row[k] != canonical[k] for k in ("input_sha256", "stream_sha256", "bytes", "raw_bytes", "work", "screen_ns", "replay_ns")):
                raise ValueError("invalid stream alias")
    for pool in groups(rows).values():
        lengths = {(len(r["screen_ns"]), len(r["replay_ns"])) for r in pool}
        if len(lengths) != 1:
            raise ValueError("unpaired GPU rounds")


def replay(row):
    ns = median(row["replay_ns"])
    return dict(bytes=row["bytes"], replay_ns=ns, replay_GBs=row["raw_bytes"] / ns)


def report(rows, frozen=None):
    validate_rows(rows)
    unique = [r for pool in groups(rows).values() for r in pool]
    coefficients = gpu_cost.fit(unique)
    frozen = frozen if frozen is not None else picks(rows)
    if frozen != picks(rows):
        raise ValueError("frozen screening choices differ")
    result = dict(boundary=gpu_cost.BOUNDARY, coefficients=coefficients, tiers={}, leave_input_out={})
    for source, pool in groups(rows).items():
        training = [r for r in unique if r["input_sha256"] != source]
        held_out = gpu_cost.fit(training) if training else None
        model_picks = picks(pool, held_out)[source] if held_out else None
        scored = {}
        for tier, selected in frozen[source].items():
            measured = next(r for r in pool if r["name"] == selected["name"])
            row = dict(selected, **replay(measured))
            if model_picks:
                candidate = next(r for r in pool if r["name"] == model_picks[tier]["name"])
                row.update(model_pick=candidate["name"], model_vs_screen_pick=median(
                    a / b for a, b in zip(measured["replay_ns"], candidate["replay_ns"])))
            scored[tier] = row
        # Compare the fastest screen pick among the k smallest distinct streams.
        ranked = sorted(pool, key=lambda r: (r["bytes"], r["stream_sha256"]))
        for k in (1, 5, 10, 20):
            if k <= len(ranked):
                pick = min(ranked[:k], key=lambda r: median(r["screen_ns"]))
                scored[f"top-{k}"] = dict(name=pick["name"], **replay(pick))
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
        if len(run["device_uuid"]) != 16 or not any(run["device_uuid"]):
            raise ValueError("missing active GPU identity")
        if run["schema"] != SCHEMA or run["boundary"] != gpu_cost.BOUNDARY:
            raise ValueError("unsupported GPU measurement identity")
        if identity is not None and run != identity:
            raise ValueError("GPU runs must have the same execution settings")
        if source in frozen:
            raise ValueError("repeated GPU input")
        identity = run
        batch = json.loads((path / "rows.json").read_text())
        selected = json.loads((path / "frozen.json").read_text())
        validate_rows(batch)
        if not batch or selected != picks(batch):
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
                if wire.stat().st_size != row["bytes"] or digest(wire) != row["stream_sha256"]:
                    raise ValueError("changed GPU stream")
        frozen.update(selected)
        rows.extend(batch)
    if not rows:
        raise ValueError("no GPU measurements")
    return rows, frozen, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        rows, frozen, identity = load_runs(args.runs)
        result = report(rows, frozen) | {"identity": identity}
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
