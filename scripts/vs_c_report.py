#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Render the TSV from `pivco-bench/examples/vs_c.rs` as the Markdown comment that the
`bench/vs-c` label posts: pivco ÷ C for compression ratio, encode time and decode time. The
comment opens with the geometric means per mode and the cases furthest behind C, and keeps every
case in a collapsed table unless `--summary-only` is given. With `--base`, it adds size deltas
and direct Rust throughput changes against the base branch.

    python3 scripts/vs_c_report.py head.tsv [--base base.tsv] [--title TEXT] [--footer TEXT]
        [--summary-only]

Several head and base TSVs, from processes that alternated between the two builds, pair up in
order: each change against the base is the median of the per-pair changes, and each time is the
median across processes.

    python3 scripts/vs_c_report.py head-*.tsv --base base-*.tsv
"""

import argparse
import csv
import math
import sys
from statistics import median

MARKER = "<!-- pivco-bench-vs-c -->"
ENTROPY_GROUPS = {
    "jpeg.": "JPEG internal symbols",
    "png.": "PNG residuals",
    "zstd.": "Zstd internal symbols",
}
TIMES = ("ours_encode_ns", "c_encode_ns", "ours_decode_ns", "c_decode_ns")


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    out = {}
    for r in rows:
        out[(r["input"], r["mode"])] = {
            # Compression ratio of pivco over that of C: above 1 means pivco compresses better.
            "ratio": float(r["c_size"]) / float(r["ours_size"]),
            # Time of pivco over time of C: below 1 means pivco is faster.
            "encode": float(r["ours_encode_ns"]) / float(r["c_encode_ns"]),
            "decode": float(r["ours_decode_ns"]) / float(r["c_decode_ns"]),
            "bytes": int(r["bytes"]),
            "ours_size": int(r["ours_size"]),
            "c_size": int(r["c_size"]),
            "ours_encode_ns": float(r["ours_encode_ns"]),
            "c_encode_ns": float(r["c_encode_ns"]),
            "ours_decode_ns": float(r["ours_decode_ns"]),
            "c_decode_ns": float(r["c_decode_ns"]),
        }
    return out


def load_runs(paths):
    """Merge runs of one build: times become medians, and each run's times stay in `runs`."""
    runs = [load(path) for path in paths]
    first = runs[0]
    for run in runs[1:]:
        if run.keys() != first.keys():
            raise ValueError("benchmark rows changed between runs of the same build")
    out = {}
    for key, row in first.items():
        for field in ("bytes", "ours_size", "c_size"):
            if any(run[key][field] != row[field] for run in runs[1:]):
                raise ValueError(f"{key}: {field} changed between runs of the same build")
        merged = dict(row)
        merged["runs"] = {field: [run[key][field] for run in runs] for field in TIMES}
        for field in TIMES:
            merged[field] = median(merged["runs"][field])
        # Pivco and C alternate inside each process, so compare them within a process first.
        for metric in ("encode", "decode"):
            merged[metric] = median(run[key][metric] for run in runs)
        out[key] = merged
    return out


def geomean(xs):
    xs = list(xs)
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def fmt(x):
    return "–" if x is None or math.isnan(x) else f"{x:.2f}"


def fmt_bytes(n):
    return "–" if n is None else f"{n:,}"


def fmt_size_delta(head_size, base_size):
    """Compressed byte change of head over base (`-` = smaller/better, `+` = larger/worse)."""
    if head_size is None or base_size is None or base_size <= 0:
        return "–"
    if head_size == base_size:
        return "0.00%"
    pct = (head_size / base_size - 1.0) * 100.0
    return f"{pct:+.2f}%"


def fmt_speedup(head_time, base_time):
    """Throughput change of head over base (`+` = PR is faster, `-` = PR is slower)."""
    if (
        head_time is None
        or base_time is None
        or math.isnan(head_time)
        or math.isnan(base_time)
        or head_time <= 0
    ):
        return "–"
    pct = (base_time / head_time - 1.0) * 100.0
    if abs(pct) < 0.05:
        return "0.0%"
    return f"{pct:+.1f}%"


def paired_speedup(t_head, head_keys, t_ref, ref_keys, ns_field, combine=sum):
    """Throughput change of head over a reference, as the median of per-process changes.

    Head and reference runs pair up by position; with one run each this is `fmt_speedup` of
    the combined times.
    """
    head_keys, ref_keys = list(head_keys), list(ref_keys)
    if not head_keys or not ref_keys:
        return "–"
    head_runs = [t_head[k]["runs"][ns_field] for k in head_keys]
    ref_runs = [t_ref[k]["runs"][ns_field] for k in ref_keys]
    ratios = []
    for h, r in zip(zip(*head_runs), zip(*ref_runs), strict=True):
        h_ns, r_ns = combine(h), combine(r)
        if not h_ns > 0 or not r_ns > 0:
            return "–"
        ratios.append(r_ns / h_ns)
    return fmt_speedup(1.0, median(ratios))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("head", nargs="+")
    ap.add_argument("--base", nargs="+")
    ap.add_argument("--title", default="pivco vs C")
    ap.add_argument("--footer", default="")
    ap.add_argument("--marker", default=MARKER)
    ap.add_argument("--summary-only", action="store_true", help="omit per-case tables")
    args = ap.parse_args()

    if args.base and len(args.base) != len(args.head):
        ap.error("each head run needs a matching base run")
    head = load_runs(args.head)
    base = load_runs(args.base) if args.base else None

    metrics = ("ratio", "encode", "decode")
    std_mode_order = ("ph", "pha", "pha-auto", "pha-exact")
    extra_mode_order = ("ph-sampled", "pha-sampled", "swift", "turbo", "hyper", "flat")
    modes = [m for m in std_mode_order if any(k[1] == m for k in head)]
    extra_modes = [m for m in extra_mode_order if any(k[1] == m for k in head)]
    known = set(std_mode_order) | set(extra_mode_order)
    extra_modes += sorted({k[1] for k in head if k[1] not in known})

    # Byte columns (`*.u8`) include near-constant ones where per-segment trees win by several
    # times over C's single table, so they would swamp the text and binary inputs in one mean.
    entropy_prefixes = tuple(ENTROPY_GROUPS)
    kinds = [
        ("byte columns", lambda name: name.endswith(".u8")),
        ("entropy streams", lambda name: name.startswith(entropy_prefixes)),
        (
            "text and binary",
            lambda name: not name.endswith(".u8") and not name.startswith(entropy_prefixes),
        ),
    ]

    def build_groups(mode_list):
        gs = []
        for kind, test in kinds:
            for m in mode_list:
                keys = [k for k in head if k[1] == m and test(k[0])]
                if keys:
                    gs.append((kind, m, keys))
        return gs

    std_keys = [k for k in head if k[1] in modes]
    extra_keys = [k for k in head if k[1] in extra_modes]

    def means(table, keys, ms):
        keys = [k for k in keys if k in table]
        return {m: geomean(table[k][m] for k in keys) if keys else None for m in ms}

    def render_summary_rows(groups):
        rows_out = []
        for label, mode, keys in groups:
            h = means(head, keys, metrics)
            h_size = sum(head[k]["ours_size"] for k in keys)
            n = len({k[0] for k in keys})
            row_label = f"**{label}**" if label == "all" else f"{label} ({n})"
            if base is not None:
                common = [k for k in keys if k in base]
                h_common_size = sum(head[k]["ours_size"] for k in common) if common else None
                b_common_size = sum(base[k]["ours_size"] for k in common) if common else None
                cells = [
                    row_label,
                    mode,
                    fmt_bytes(h_size),
                    fmt_size_delta(h_common_size, b_common_size),
                    fmt(h["ratio"]),
                    fmt(h["encode"]),
                    paired_speedup(head, common, base, common, "ours_encode_ns", geomean),
                    fmt(h["decode"]),
                    paired_speedup(head, common, base, common, "ours_decode_ns", geomean),
                ]
            else:
                cells = [row_label, mode, fmt_bytes(h_size)] + [fmt(h[m]) for m in metrics]
            rows_out.append("| " + " | ".join(cells) + " |")
        return rows_out

    all_modes = modes + extra_modes
    unique_inputs = {k[0]: head[k]["bytes"] for k in head}
    num_inputs = len(unique_inputs)
    total_mib = sum(unique_inputs.values()) / (1024.0 * 1024.0)

    def agg_gbs(table, keys, ns_field):
        total_bytes = sum(table[k]["bytes"] for k in keys)
        total_ns = sum(table[k][ns_field] for k in keys)
        return total_bytes / total_ns if total_ns > 0 else float("nan")

    def agg_ratio(table, keys, ours_field, c_field):
        ours_ns = sum(table[k][ours_field] for k in keys)
        c_ns = sum(table[k][c_field] for k in keys)
        return ours_ns / c_ns if c_ns > 0 else float("nan")

    def worst_decile_ratio(table, keys, key_fn):
        vals = [key_fn(table[k]) for k in keys]
        vals = [v for v in vals if v is not None and not math.isnan(v) and v > 0]
        if not vals:
            return None
        vals.sort(reverse=True)
        k_worst = max(1, math.ceil(len(vals) * 0.10))
        return geomean(vals[:k_worst])

    def fmt_ratio_pct(r):
        if r is None or math.isnan(r):
            return "–"
        pct = (r - 1.0) * 100.0
        if abs(pct) < 0.005:
            return "0.00%"
        return f"{pct:+.2f}%"

    # Top-level compact table: 1 row per mode across all modes. Every number is a byte-weighted
    # aggregate across the corpus so GB/s and `(vs C)` ratios always agree and size vs C is visible.
    has_ref_fallback = False
    top_rows = []
    for m in all_modes:
        keys = [k for k in head if k[1] == m]
        if not keys:
            continue
        h_size = sum(head[k]["ours_size"] for k in keys)
        c_size = sum(head[k]["c_size"] for k in keys)
        size_vs_c = fmt_size_delta(h_size, c_size)
        size_w10 = fmt_ratio_pct(
            worst_decile_ratio(
                head,
                keys,
                lambda r: r["ours_size"] / r["c_size"] if r["c_size"] > 0 else None,
            )
        )
        enc_gbs = agg_gbs(head, keys, "ours_encode_ns")
        c_enc_gbs = agg_gbs(head, keys, "c_encode_ns")
        enc_vs_c = agg_ratio(head, keys, "ours_encode_ns", "c_encode_ns")
        enc_w10 = worst_decile_ratio(head, keys, lambda r: r["encode"])
        dec_gbs = agg_gbs(head, keys, "ours_decode_ns")
        c_dec_gbs = agg_gbs(head, keys, "c_decode_ns")
        dec_vs_c = agg_ratio(head, keys, "ours_decode_ns", "c_decode_ns")
        dec_w10 = worst_decile_ratio(head, keys, lambda r: r["decode"])
        common_base = [k for k in keys if base is not None and k in base]
        if common_base:
            h_common_size = sum(head[k]["ours_size"] for k in common_base)
            b_common_size = sum(base[k]["ours_size"] for k in common_base)
            s_delta = fmt_size_delta(h_common_size, b_common_size)
            e_delta = paired_speedup(head, common_base, base, common_base, "ours_encode_ns")
            d_delta = paired_speedup(head, common_base, base, common_base, "ours_decode_ns")
            tag = ""
        else:
            ref_mode = "pha" if m.startswith("pha") else "ph"
            ref_keys = [(k[0], ref_mode) for k in keys if (k[0], ref_mode) in head]
            head_ref_keys = [(k[0], m) for k in ref_keys]
            if ref_keys and m != ref_mode:
                r_size = sum(head[k]["ours_size"] for k in ref_keys)
                h_ref_size = sum(head[k]["ours_size"] for k in head_ref_keys)
                s_delta = fmt_size_delta(h_ref_size, r_size)
                e_delta = paired_speedup(head, head_ref_keys, head, ref_keys, "ours_encode_ns")
                d_delta = paired_speedup(head, head_ref_keys, head, ref_keys, "ours_decode_ns")
                tag = "†"
                has_ref_fallback = True
            else:
                s_delta = e_delta = d_delta = "–"
                tag = ""
        is_shallow = m.startswith("shallow-")
        if is_shallow:
            size_cell = fmt_bytes(h_size)
            size_w10 = "–"
            enc_cell = fmt(enc_gbs)
            enc_w10_cell = "–"
            dec_cell = fmt(dec_gbs)
            dec_w10_cell = "–"
        else:
            size_cell = f"{fmt_bytes(h_size)} ({size_vs_c})"
            enc_cell = f"{fmt(enc_gbs)} (C {fmt(c_enc_gbs)}, {fmt(enc_vs_c)}×)"
            enc_w10_cell = f"{fmt(enc_w10)}×"
            dec_cell = f"{fmt(dec_gbs)} (C {fmt(c_dec_gbs)}, {fmt(dec_vs_c)}×)"
            dec_w10_cell = f"{fmt(dec_w10)}×"
        top_rows.append(
            "| "
            + " | ".join(
                [
                    f"`{m}`{tag}",
                    size_cell,
                    s_delta,
                    size_w10,
                    enc_cell,
                    e_delta,
                    enc_w10_cell,
                    dec_cell,
                    d_delta,
                    dec_w10_cell,
                ]
            )
            + " |"
        )

    top_cols = [
        "mode",
        "size (B) (vs C)",
        "size Δ",
        "size w10%",
        "enc GB/s (C, vs C)",
        "enc Δ",
        "enc w10%",
        "dec GB/s (C, vs C)",
        "dec Δ",
        "dec w10%",
    ]
    delta_note = (
        "**Δ**: direct Rust aggregate vs base (`size`: `-` smaller; `enc`/`dec`: `+` faster)."
        if base is not None
        else "**Δ**: direct Rust aggregate vs `ph`/`pha` (`size`: `-` smaller; `enc`/`dec`: `+` faster)."
    )
    if base is not None and len(args.head) > 1:
        delta_note += f" Changes vs base are the median of {len(args.head)} alternating pairs."
    if base is not None and has_ref_fallback:
        delta_note += " `†` = new mode (Δ vs `ph`/`pha`)."
    mode_counts = {len([k for k in head if k[1] == m]) for m in all_modes}
    if len(mode_counts) == 1 and num_inputs:
        n_m = next(iter(mode_counts))
        w10_note = f"**w10%**: geometric mean vs C over each mode's worst 10% of inputs ({max(1, math.ceil(n_m * 0.10))}/{n_m})."
    else:
        w10_note = "**w10%**: geometric mean vs C over each mode's worst 10% of inputs (`ceil(0.10 × N)`)."

    lines = [
        args.marker,
        f"## {args.title}",
        "",
        f"{num_inputs} inputs ({total_mib:.1f} MiB, aggregate GB/s). **vs C** < 1× = pivco faster than C. {delta_note} {w10_note} `shallow-*` modes have no C equivalent.",
        "",
        "| " + " | ".join(top_cols) + " |",
        "|---|" + "|".join(["---:"] * (len(top_cols) - 1)) + "|",
        *top_rows,
    ]

    entropy_rows = []
    for prefix, label in ENTROPY_GROUPS.items():
        keys = [k for k in head if k[1] == "pha" and k[0].startswith(prefix)]
        if not keys:
            continue
        rates = [
            f"{1000 * agg_gbs(head, keys, field):,.0f}"
            for field in ("ours_encode_ns", "c_encode_ns", "ours_decode_ns", "c_decode_ns")
        ]
        delta = fmt_size_delta(
            sum(head[k]["ours_size"] for k in keys),
            sum(head[k]["c_size"] for k in keys),
        )
        entropy_rows.append("| " + " | ".join([label, *rates, delta]) + " |")
    if entropy_rows:
        lines += [
            "",
            "### PHA entropy streams (MB/s)",
            "",
            "| Input | Rust encode | C encode | Rust decode | C decode | Rust size vs C |",
            "|---|---:|---:|---:|---:|---:|",
            *entropy_rows,
        ]

    # The cases furthest behind C (standard modes), which are where the work is.
    def worst(m, n=3):
        ks = sorted(std_keys or list(head), key=lambda k: head[k][m], reverse=True)[:n]
        return ", ".join(
            f"`{k[0]}` {k[1]} {fmt(head[k][m])}" for k in ks if head[k][m] > 1
        )

    lines.append("")
    for m in ("encode", "decode"):
        w = worst(m)
        if w:
            lines.append(f"Slowest {m} against C: {w}.  ")
    if base is not None:
        grown = [
            (
                head[k]["ours_size"] / base[k]["ours_size"] - 1.0,
                head[k]["ours_size"] - base[k]["ours_size"],
                k,
            )
            for k in (std_keys or list(head))
            if k in base and base[k]["ours_size"] > 0 and head[k]["ours_size"] > base[k]["ours_size"]
        ]
        if grown:
            grown.sort(reverse=True)
            top = ", ".join(
                f"`{k[0]}` {k[1]} {pct * 100:+.2f}% (+{delta:,} B)"
                for pct, delta, k in grown[:3]
            )
            lines.append(f"Largest size increase vs base: {top}.  ")

    # Detailed category breakdown, collapsed.
    if base is not None:
        summary_cols = [
            "inputs",
            "mode",
            "size (B)",
            "size vs base",
            "ratio (vs C)",
            "encode (vs C)",
            "encode vs base",
            "decode (vs C)",
            "decode vs base",
        ]
    else:
        summary_cols = [
            "inputs",
            "mode",
            "size (B)",
            "ratio (vs C)",
            "encode (vs C)",
            "decode (vs C)",
        ]
    summary_header = [
        "| " + " | ".join(summary_cols) + " |",
        "|---|---|" + "|".join(["---:"] * (len(summary_cols) - 2)) + "|",
    ]
    all_cat_groups = build_groups(all_modes)
    if all_cat_groups:
        lines += [
            "",
            "<details><summary>Breakdown by input type</summary>",
            "",
            *summary_header,
            *render_summary_rows(all_cat_groups),
            "",
            "</details>",
        ]

    # Every input and mode, split into clean collapses (standard vs fast/sampled).
    if base is not None:
        case_cols = [
            "input",
            "mode",
            "size (B)",
            "size vs base",
            "ratio (vs C)",
            "encode (vs C)",
            "encode vs base",
            "decode (vs C)",
            "decode vs base",
            "decode GB/s",
        ]
    else:
        case_cols = [
            "input",
            "mode",
            "size (B)",
            "ratio (vs C)",
            "encode (vs C)",
            "decode (vs C)",
            "decode GB/s",
        ]

    def render_cases_collapse(title, keys):
        out_lines = [
            "",
            f"<details><summary>{title}</summary>",
            "",
            "| " + " | ".join(case_cols) + " |",
            "|---|---|" + "|".join(["---:"] * (len(case_cols) - 2)) + "|",
        ]
        for name, mode in sorted(keys):
            h = head[(name, mode)]
            gbs = h["bytes"] / h["ours_decode_ns"]  # bytes per nanosecond is GB/s
            if base is not None:
                b = base.get((name, mode))
                one = [(name, mode)] if b else []
                cells = [
                    f"`{name}`",
                    mode,
                    fmt_bytes(h["ours_size"]),
                    fmt_size_delta(h["ours_size"], b["ours_size"] if b else None),
                    fmt(h["ratio"]),
                    fmt(h["encode"]),
                    paired_speedup(head, one, base, one, "ours_encode_ns"),
                    fmt(h["decode"]),
                    paired_speedup(head, one, base, one, "ours_decode_ns"),
                    fmt(gbs),
                ]
            else:
                cells = (
                    [f"`{name}`", mode, fmt_bytes(h["ours_size"])]
                    + [fmt(h[m]) for m in metrics]
                    + [fmt(gbs)]
                )
            out_lines.append("| " + " | ".join(cells) + " |")
        out_lines += ["", "</details>"]
        return out_lines

    if std_keys and not args.summary_only:
        std_title = (
            f"All {len(std_keys)} standard cases"
            if extra_keys
            else f"All {len(std_keys)} cases"
        )
        lines += render_cases_collapse(std_title, std_keys)
    if extra_keys and not args.summary_only:
        lines += render_cases_collapse(
            f"All {len(extra_keys)} fast / sampled cases ({', '.join(extra_modes)})",
            extra_keys,
        )

    if args.footer:
        lines += ["", args.footer]
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
