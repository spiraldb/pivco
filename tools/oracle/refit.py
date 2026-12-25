#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
"""Refit the cost model's per-operation scales on `--measure` runs and score its picks.

Inputs follow census.py: one JSON Lines file per column and run, written by `pivco-oracle
--measure --presets`. Runs are grouped by their rows' `block`, `backend` and `mode`, and each
group, one bitmap family on one backend and block size, is fitted and reported separately.
The fit uses the screening rounds; errors and picks are reported on the rest. `refit` scores
each column with coefficients fitted on the other columns (leave one column out). `within`
fits the same terms with a free per-column level, so only the ranking of one column's streams
is fitted. Regret is the paired speed of a model's pick within a size tier over the fastest
screened stream in that tier (1.0 = same stream); `largest` picks the largest stream in the
tier. Streams with raw blocks are left out of the fit and the picks, because the model's
breakdown skips raw blocks.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import census

GROUPS = ("TwoVectors", "OneVector", "Fused4", "Rans", "Node", "Copy", "Map", "Pair")
TERMS = GROUPS + ("H2-6", "H7+", "Htail", "V", "other", "stored", "output")
MIB = 1 << 20
IDENTITY = ("block", "backend", "mode")
# `cost::Op` names that each term scales in `Model::with_scales`. A flat tail charged to a
# vertical node is an `Op::Flat` step like any other, and the traffic terms have no `Op`.
OPS = {g: [g] for g in GROUPS} | {
    "H2-6": [f"Flat({d})" for d in range(2, 7)],
    "H7+": ["Flat(7)"],
    "V": [f"Vertical({d})" for d in range(2, 8)],
    "other": ["Block", "Fill", "SparseMerge", "RawBitmap", "Sparse", "Tail"],
}
# Multipliers `Model::with_scales` accepts: 1 / MAX_SCALE ..= MAX_SCALE.
MAX_SCALE = 1024.0


def group(op):
    if op.startswith("H") and "tail" in op:
        return "Htail"
    if op[:1] in "HV" and op[1:].isdigit():
        return "V" if op[0] == "V" else ("H7+" if int(op[1:]) >= 7 else "H2-6")
    return op if op in GROUPS else "other"


def pool(rows):
    """Streams the model prices in full: no A/A copy and no raw blocks, which it skips."""
    return [r for r in census.pool(rows) if r["raw_blocks"] == 0 and r["model_ns"] > 0]


def features(row, size):
    """Unrefit model ns per op group, plus stored and output bytes for inputs over 1 MiB."""
    x = dict.fromkeys(TERMS, 0.0)
    for op, ns in row["ops"].items():
        x[group(op)] += ns
    if size > MIB:
        x["stored"], x["output"] = float(row["bytes"]), float(size)
    return [x[t] for t in TERMS]


def normal_equations(n, samples):
    """Accumulate relative-error normal equations from (features, screening time) pairs."""
    gram, rhs = [[0.0] * n for _ in range(n)], [0.0] * n
    for values, time in samples:
        x = [v / time for v in values]
        for i, a in enumerate(x):
            rhs[i] += a
            for j, b in enumerate(x):
                gram[i][j] += a * b
    return gram, rhs


def normal(rows, size, within=False):
    """Normal equations of sum(((x . c) - y) / y)^2 over one column's pool, y = screen.

    `within` adds a free per-column intercept and eliminates it, so only differences between
    streams of the same column are fitted: the level cannot change a pick."""
    def sample(row):
        x = features(row, size)
        if within:
            x[TERMS.index("output")] = 0.0
            x.append(1.0)
        return x, census.screen(row)

    gram, rhs = normal_equations(len(TERMS) + within, map(sample, pool(rows)))
    if within:
        u = gram.pop()
        hu = rhs.pop()
        gram = [[g - u[i] * u[j] / u[-1] for j, g in enumerate(r[:-1])] for i, r in enumerate(gram)]
        rhs = [h - u[i] * hu / u[-1] for i, h in enumerate(rhs)]
    return gram, rhs


def add(lhs, rhs, sign=1.0):
    (g1, h1), (g2, h2) = lhs, rhs
    return [[a + sign * b for a, b in zip(r1, r2)] for r1, r2 in zip(g1, g2)], [
        a + sign * b for a, b in zip(h1, h2)
    ]


def lstsq(gram, rhs, idx):
    """Solve gram[idx, idx] z = rhs[idx] by Gaussian elimination with partial pivoting."""
    m = [[gram[i][j] for j in idx] + [rhs[i]] for i in idx]
    k = len(idx)
    for c in range(k):
        p = max(range(c, k), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        for r in range(k):
            if r != c and m[c][c]:
                f = m[r][c] / m[c][c]
                m[r] = [a - f * b for a, b in zip(m[r], m[c])]
    return [m[r][k] / m[r][r] if m[r][r] else 0.0 for r in range(k)]


def solve(gram, rhs, terms=TERMS):
    """Non-negative least squares on the normal equations (Lawson-Hanson active set)."""
    n = len(rhs)
    d = [math.sqrt(gram[i][i]) or 1.0 for i in range(n)]
    g = [[gram[i][j] / (d[i] * d[j]) + (1e-12 if i == j else 0.0) for j in range(n)] for i in range(n)]
    h = [rhs[i] / d[i] for i in range(n)]
    x, active = [0.0] * n, []
    free = [i for i in range(n) if gram[i][i] > 0]
    tol = 1e-12 * max(map(abs, h), default=1.0)
    for _ in range(10 * n):
        w = [h[i] - sum(g[i][j] * x[j] for j in range(n)) for i in range(n)]
        if not free or max(w[i] for i in free) <= tol:
            break
        j = max(free, key=lambda i: w[i])
        free.remove(j)
        active.append(j)
        while True:
            z = dict(zip(active, lstsq(g, h, active)))
            if all(v > 0 for v in z.values()):
                for i in active:
                    x[i] = z[i]
                break
            alpha = min((x[i] / (x[i] - z[i]) for i in active if z[i] <= 0 < x[i] - z[i]), default=0.0)
            for i in active:
                x[i] += alpha * (z[i] - x[i])
            for i in [i for i in active if x[i] <= tol]:
                x[i] = 0.0
                active.remove(i)
                free.append(i)
    return dict(zip(terms, (x[i] / d[i] for i in range(n))))


def configs(runs):
    """Group `{stem: rows}` by block, backend and family into `{name: {stem: (rows, size)}}`.

    Also returns `{name: [stem]}` for the runs left out because fewer than two of their
    streams are free of raw blocks."""
    out, dropped, builds = {}, {}, {}
    for stem, rows in runs.items():
        keys = {tuple(r[k] for k in IDENTITY) for r in rows}
        if len(keys) != 1:
            raise ValueError(f"{stem} mixes {', '.join(IDENTITY)}: {sorted(keys)}")
        block, backend, family = keys.pop()
        name = f"{block}-{backend}-{family}"
        builds.setdefault(name, set()).update(r["build"] for r in rows)
        if len(builds[name]) != 1:
            raise ValueError(f"{name} runs come from different builds")
        if len(pool(rows)) >= 2:
            out.setdefault(name, {})[stem] = (rows, rows[0]["input_bytes"])
        else:
            dropped.setdefault(name, []).append(stem)
    return out, dropped


def check_validation(runs, checks):
    """Raises unless every group of `runs` has a group of the same build in `checks`."""
    for name, cols in sorted(runs.items()):
        if name not in checks:
            raise ValueError(f"no validation runs for {name}")
        here, there = (next(iter(c.values()))[0][0]["build"] for c in (cols, checks[name]))
        if here != there:
            raise ValueError(f"{name} validation runs come from a different build")


def scales(coef):
    """Decode multipliers per `cost::Op` in the shape `Model::with_scales` reads.

    A zero coefficient means the fit had no evidence for the term (no stream used it, or NNLS
    dropped it), so its ops keep 1.0 and the term is listed as unfitted rather than made nearly
    free. Other coefficients outside the accepted range are clamped and listed; the traffic terms
    and the vertical tail term have no `Op` of their own and are returned separately."""
    out, clamped, unfitted = [], [], []
    for term, ops in OPS.items():
        if coef[term] <= 0:
            value = 1.0
            unfitted.append(term)
        else:
            value = min(max(coef[term], 1 / MAX_SCALE), MAX_SCALE)
            if value != coef[term]:
                clamped.append(term)
        out += [{"op": op, "encode": 1.0, "decode": value} for op in ops]
    unmapped = {t: coef[t] for t in TERMS if t not in OPS}
    return {"scales": out, "clamped": clamped, "unfitted": unfitted, "unmapped": unmapped}


def fit(columns, within=False):
    eqs = {stem: normal(rows, size, within) for stem, (rows, size) in columns.items()}
    total = None
    for eq in eqs.values():
        total = eq if total is None else add(total, eq)
    loco = {stem: solve(*add(total, eq, -1.0)) for stem, eq in eqs.items()}
    return solve(*total), loco


def predict(coef, row, size):
    return sum(coef[t] * v for t, v in zip(TERMS, features(row, size)))


def errors(columns, pred):
    """Median and p90 of |pred / report - 1| over every pooled stream."""
    errs = sorted(
        abs(pred(stem, r, size) / census.report(r) - 1)
        for stem, (rows, size) in columns.items()
        for r in pool(rows)
    )
    return median(errs), errs[int(0.9 * (len(errs) - 1))]


def regret(columns, pred, pct):
    """Per column: (paired speed of the model's pick over the tier's oracle, same stream?)."""
    out = {}
    for stem, (rows, size) in columns.items():
        rows = pool(rows)
        cap = min(r["bytes"] for r in rows) * (100 + pct) // 100
        best = census.budget_pick(rows, pct)
        pick = min((r for r in rows if r["bytes"] <= cap), key=lambda r: pred(stem, r, size))
        out[stem] = (1.0 if pick is best else census.paired(best, pick), pick is best, best, pick)
    return out


def summary(scores):
    vals = [s[0] for s in scores.values()]
    same = sum(s[1] for s in scores.values())
    return [census.geomean(vals), min(vals), same, sum(v < 0.95 for v in vals), len(vals)]


def dominant(row):
    acc = {}
    for op, ns in row["ops"].items():
        acc[group(op)] = acc.get(group(op), 0.0) + ns
    return max(acc, key=acc.get) if acc else "-"


def predictors(coef_of, within_of):
    return {
        "unrefit": lambda stem, r, size: r["model_ns"],
        "refit": lambda stem, r, size: predict(coef_of(stem), r, size),
        "within": lambda stem, r, size: predict(within_of(stem), r, size),
        "largest": lambda stem, r, size: -r["bytes"],
    }


def score(columns, coef_of, within_of, scale_of):
    """Errors and regrets for one config, with refit coefficients from `coef_of(stem)`."""
    preds = predictors(coef_of, within_of)
    err = {
        "unrefit": errors(columns, lambda s, r, n: r["model_ns"] * scale_of),
        "refit": errors(columns, preds["refit"]),
    }
    reg = {k: {pct: regret(columns, p, pct) for pct in census.BUDGETS} for k, p in preds.items()}
    return err, reg


def report(name, columns, validate=None, top=5, dropped=()):
    full, loco = fit(columns)
    wfull, wloco = fit(columns, within=True)
    priced = [r for rows, _ in columns.values() for r in pool(rows)]
    skipped = sum(len(census.pool(rows)) for rows, _ in columns.values()) - len(priced)
    scale = median(census.screen(r) / r["model_ns"] for r in priced)
    err, reg = score(columns, loco.get, wloco.get, scale)
    err["in-sample"] = errors(columns, lambda s, r, n: predict(full, r, n))
    print(f"\n## {name}: {len(priced)} streams over {len(columns)} columns\n")
    if skipped:
        print(f"{skipped} streams with raw blocks left out: the model does not price them.\n")
    if dropped:
        print(f"Runs with fewer than two such streams left out: {', '.join(dropped)}.\n")
    print("| relative error | median | p90 |\n|---|---|---|")
    labels = {"unrefit": "unrefit, one scale", "in-sample": "refit, in sample", "refit": "refit, LOCO"}
    for key, label in labels.items():
        print(f"| {label} | {100 * err[key][0]:.1f}% | {100 * err[key][1]:.1f}% |")
    out = {"coef": full, "within": wfull, "loco_min": {}, "loco_max": {}} | scales(full)
    out["error"] = {k: list(v) for k, v in err.items()}
    print("\n| term | scale | LOCO min | LOCO max | stable | within |\n|---|---|---|---|---|---|")
    for t in TERMS:
        lo, hi = min(c[t] for c in loco.values()), max(c[t] for c in loco.values())
        out["loco_min"][t], out["loco_max"][t] = lo, hi
        ok = full[t] > 0 and (hi - lo) / full[t] <= 0.25
        stable = "yes" if ok else "no: do not use as a rate"
        print(f"| {t} | {full[t]:.4g} | {lo:.4g} | {hi:.4g} | {stable} | {wfull[t]:.4g} |")
    out["regret"] = regrets(reg)
    if validate:
        vpool = [r for rows, _ in validate.values() for r in pool(rows)]
        vscale = median(census.screen(r) / r["model_ns"] for r in vpool)
        verr, vreg = score(validate, lambda stem: full, lambda stem: wfull, vscale)
        print(f"\nFitted here, scored on the validation runs ({len(validate)} columns):")
        for key in ("refit", "unrefit"):
            mid, p90 = verr[key]
            print(f"{key} error median {100 * mid:.1f}%, p90 {100 * p90:.1f}%")
        out["validate"] = {"error": {k: list(v) for k, v in verr.items()}, "regret": regrets(vreg)}
    worst = sorted((s[0], stem, pct, s) for pct, c in reg["unrefit"].items() for stem, s in c.items())
    print("\n| worst unrefit pick | tier | regret | oracle op | pick op |\n|---|---|---|---|---|")
    for value, stem, pct, (_, _, best, pick) in worst[:top]:
        print(f"| {stem} | +{pct}% | {value:.3f} | {dominant(best)} | {dominant(pick)} |")
    return out


def regrets(reg):
    out = {k: {str(pct): summary(cols) for pct, cols in tiers.items()} for k, tiers in reg.items()}
    print("\n| tier | model | geomean | min | same | < 0.95 |\n|---|---|---|---|---|---|")
    for pct in census.BUDGETS:
        for name in reg:
            g, lo, same, below, n = out[name][str(pct)]
            print(f"| +{pct}% | {name} | {g:.3f} | {lo:.3f} | {same}/{n} | {below} |")
    return out


def load(runs):
    return configs({p.stem: census.load(p) for p in sorted(runs.glob("*.jsonl"))})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, help="directory of measure JSON Lines files")
    parser.add_argument("--validate", type=Path, help="fit on RUNS, also score on these runs")
    parser.add_argument("--json", type=Path, help="write coefficients, scales and scores here")
    args = parser.parse_args()
    try:
        runs, dropped = load(args.runs)
        checks = load(args.validate)[0] if args.validate else {}
        if args.validate:
            check_validation(runs, checks)
    except (KeyError, ValueError) as exc:
        parser.error(str(exc))
    if not runs:
        parser.error("no JSON Lines runs found")
    out = {
        name: report(name, cols, checks.get(name), dropped=dropped.get(name, ()))
        for name, cols in sorted(runs.items())
    }
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
