#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

"""Render the TSV from `pivco-bench/examples/bench_all.rs` as the Markdown comment posted by the
`bench/all` pull request label.

    python3 scripts/bench_all_report.py head.tsv [--base base.tsv] [--title TEXT] [--footer TEXT]
"""

from __future__ import annotations

import argparse
import csv
import math

MARKER = "<!-- pivco-bench-all -->"


def load(path: str) -> dict[tuple[str, str, str], dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    out = {}
    for r in rows:
        # Older drivers called the platform default "bytes-16k", even on
        # Linux where it was 32 KiB. Keep these separate from fixed sizes.
        suite = r["suite"]
        if suite == "bytes-16k" and "block_size" not in r:
            suite = "bytes-default"
        out[(suite, r["input"], r["mode"])] = {
            "bytes": int(r["bytes"]),
            "size": int(r["size"]),
            "tree_payload": int(r["tree_payload"]),
            "encode_ns": float(r["encode_ns"]),
            "decode_ns": float(r["decode_ns"]),
        }
    return out


def print_fast_comparison(head: dict[tuple[str, str, str], dict]) -> None:
    """Compare presets within one build, even when the base lacks Fast."""
    pairs = {}
    for (suite, name, mode), fast in head.items():
        if mode not in ("fast-ph", "fast-pha"):
            continue
        regular = head[suite, name, mode.removeprefix("fast-")]
        pairs.setdefault((suite, mode), []).append((fast, regular))

    if not pairs:
        return
    print("**Fast vs matching PH or PHA on the same commit**")
    print()
    print("| suite | preset | inputs | size Δ | enc Δ | dec Δ |")
    print("|---|---|---:|---:|---:|---:|")
    for (suite, mode), rows in pairs.items():
        fast, regular = zip(*rows)
        size = fmt_size_delta(
            sum(r["size"] for r in fast), sum(r["size"] for r in regular)
        )
        enc = fmt_speedup(
            sum(r["encode_ns"] for r in fast), sum(r["encode_ns"] for r in regular)
        )
        dec = fmt_speedup(
            sum(r["decode_ns"] for r in fast), sum(r["decode_ns"] for r in regular)
        )
        print(f"| `{suite}` | `{mode}` | {len(rows)} | {size} | {enc} | {dec} |")
    print()


def fmt_gbps(total_bytes: int, total_ns: float) -> str:
    if total_ns <= 0 or math.isnan(total_ns):
        return "–"
    # GB/s (10^9 B/s) matches `vs_c_report.py`.
    return f"{total_bytes / total_ns:.2f}"


def fmt_size_delta(head: int, base: int | None, *, value: str = "") -> str:
    ratio = head / base if base and base > 0 else None
    return fmt_ratio_delta(ratio, size=True, value=value)


def fmt_speedup(head_ns: float, base_ns: float | None, *, value: str = "") -> str:
    # For the same byte count, throughput varies inversely with elapsed time.
    ratio = base_ns / head_ns if base_ns and 0 < head_ns < math.inf else None
    return fmt_ratio_delta(ratio, value=value)


def geomean(ratios: list[float]) -> float | None:
    valid = [r for r in ratios if r > 0 and not math.isnan(r)]
    if not valid:
        return None
    return math.exp(sum(math.log(r) for r in valid) / len(valid))


def fmt_ratio_delta(
    ratio: float | None, *, size: bool = False, value: str = ""
) -> str:
    """Return a detailed delta, or annotate a summary value when provided."""
    if ratio is None or not math.isfinite(ratio) or ratio < 0:
        return f"{value} (–)" if value else "–"
    digits = 2 if size else 1
    pct = (ratio - 1) * 100
    if round(pct, digits) == 0:
        return value or f"{0:.{digits}f}%"
    delta = f"{pct:+.{digits}f}%"
    if not value:
        return delta
    marker = ""
    if size or abs(pct) >= 2:
        better = pct < 0 if size else pct > 0
        marker = "🟢 " if better else "🔴 "
    return f"{value} ({marker}{delta})"


def fmt_gbps_val(val: float | None) -> str:
    if val is None or val <= 0 or math.isnan(val):
        return "–"
    return f"{val:.2f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("head")
    ap.add_argument("--base")
    ap.add_argument("--title", default="pivco bench/all")
    ap.add_argument("--footer", default="")
    ap.add_argument("--marker", default=MARKER)
    args = ap.parse_args()

    head = load(args.head)
    base = load(args.base) if args.base else None

    # Preserve suite/mode order as emitted by bench_all.rs.
    suite_modes: list[tuple[str, str]] = []
    seen_sm: set[tuple[str, str]] = set()
    for suite, _, mode in head:
        if (suite, mode) not in seen_sm:
            seen_sm.add((suite, mode))
            suite_modes.append((suite, mode))

    print(args.marker)
    print(f"## {args.title}")
    print()
    if base is not None:
        print(
            "Changes vs base. 🟢 faster or smaller · 🔴 slower or larger · "
            "speed changes below 2% are unmarked · – means no comparison."
        )
        print()
    print("| Suite | Mode | Size (B) | Encode GB/s | Decode GB/s |")
    print("|---|---|---:|---:|---:|")

    details = []
    all_enc_gbps: list[float] = []
    all_dec_gbps: list[float] = []
    all_size_ratios: list[float] = []
    all_payload_ratios: list[float] = []
    all_enc_speedups: list[float] = []
    all_dec_speedups: list[float] = []

    for suite, mode in suite_modes:
        keys = [k for k in head if k[0] == suite and k[2] == mode]
        h_bytes = sum(head[k]["bytes"] for k in keys)
        h_size = sum(head[k]["size"] for k in keys)
        h_payload = sum(head[k]["tree_payload"] for k in keys)
        h_enc = sum(head[k]["encode_ns"] for k in keys)
        h_dec = sum(head[k]["decode_ns"] for k in keys)
        enc_s = fmt_gbps(h_bytes, h_enc)
        dec_s = fmt_gbps(h_bytes, h_dec)
        per_enc_gbps = [
            head[k]["bytes"] / head[k]["encode_ns"]
            for k in keys
            if head[k]["encode_ns"] > 0
        ]
        per_dec_gbps = [
            head[k]["bytes"] / head[k]["decode_ns"]
            for k in keys
            if head[k]["decode_ns"] > 0
        ]
        all_enc_gbps.extend(per_enc_gbps)
        all_dec_gbps.extend(per_dec_gbps)

        if base is not None:
            common = [
                k for k in keys if k in base and head[k]["bytes"] == base[k]["bytes"]
            ]
            if common:
                bh_size = sum(head[k]["size"] for k in common)
                bb_size = sum(base[k]["size"] for k in common)
                bh_payload = sum(head[k]["tree_payload"] for k in common)
                bb_payload = sum(base[k]["tree_payload"] for k in common)
                bh_enc = sum(head[k]["encode_ns"] for k in common)
                bb_enc = sum(base[k]["encode_ns"] for k in common)
                bh_dec = sum(head[k]["decode_ns"] for k in common)
                bb_dec = sum(base[k]["decode_ns"] for k in common)
                size_d = fmt_size_delta(bh_size, bb_size)
                payload_d = fmt_size_delta(bh_payload, bb_payload)
                enc_d = fmt_speedup(bh_enc, bb_enc)
                dec_d = fmt_speedup(bh_dec, bb_dec)
                enc_ratios = [
                    base[k]["encode_ns"] / head[k]["encode_ns"]
                    for k in common
                    if head[k]["encode_ns"] > 0 and base[k]["encode_ns"] > 0
                ]
                dec_ratios = [
                    base[k]["decode_ns"] / head[k]["decode_ns"]
                    for k in common
                    if head[k]["decode_ns"] > 0 and base[k]["decode_ns"] > 0
                ]
                enc_gm_d = fmt_ratio_delta(geomean(enc_ratios))
                dec_gm_d = fmt_ratio_delta(geomean(dec_ratios))
                all_size_ratios.extend(
                    head[k]["size"] / base[k]["size"]
                    for k in common
                    if base[k]["size"] > 0 and head[k]["size"] > 0
                )
                all_payload_ratios.extend(
                    head[k]["tree_payload"] / base[k]["tree_payload"]
                    for k in common
                    if base[k]["tree_payload"] > 0 and head[k]["tree_payload"] > 0
                )
                all_enc_speedups.extend(enc_ratios)
                all_dec_speedups.extend(dec_ratios)
            else:
                size_d = payload_d = enc_d = dec_d = enc_gm_d = dec_gm_d = "–"
            details.append(
                f"| `{suite}` | `{mode}` | {h_size:,} | {size_d} | {h_payload:,} | {payload_d} "
                f"| {enc_s} | {enc_d} | {enc_gm_d} | {dec_s} | {dec_d} | {dec_gm_d} |"
            )
            # A percentage beside a full-suite total must cover the whole row.
            if common and len(common) == len(keys):
                size_s = fmt_size_delta(h_size, bb_size, value=f"{h_size:,}")
                enc_s = fmt_speedup(h_enc, bb_enc, value=enc_s)
                dec_s = fmt_speedup(h_dec, bb_dec, value=dec_s)
            else:
                size_s, enc_s, dec_s = f"{h_size:,} (–)", f"{enc_s} (–)", f"{dec_s} (–)"
        else:
            size_s = f"{h_size:,}"
            enc_gm_s = fmt_gbps_val(geomean(per_enc_gbps))
            dec_gm_s = fmt_gbps_val(geomean(per_dec_gbps))
            details.append(
                f"| `{suite}` | `{mode}` | {h_size:,} | {h_payload:,} | {enc_s} | {enc_gm_s} | {dec_s} | {dec_gm_s} |"
            )

        print(f"| `{suite}` | `{mode}` | {size_s} | {enc_s} | {dec_s} |")

    print()
    print("<details>")
    print("<summary>Full aggregates, geometric means and preset comparisons</summary>")
    print()
    if base is not None:
        print(
            "Δ compares totals on matched inputs. "
            "gmΔ is the geometric mean of per-input speedups."
        )
        print()
        print(
            "| suite | mode | size (B) | size Δ | payload (B) | payload Δ | enc GB/s | enc Δ | enc gmΔ | dec GB/s | dec Δ | dec gmΔ |"
        )
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    else:
        print("| suite | mode | size (B) | payload (B) | enc GB/s | enc gm | dec GB/s | dec gm |")
        print("|---|---|---:|---:|---:|---:|---:|---:|")

    for row in details:
        print(row)
    if suite_modes:
        if base is not None:
            print(
                f"| **geomean** | all | – | {fmt_ratio_delta(geomean(all_size_ratios), size=True)} "
                f"| – | {fmt_ratio_delta(geomean(all_payload_ratios), size=True)} "
                f"| {fmt_gbps_val(geomean(all_enc_gbps))} | – | {fmt_ratio_delta(geomean(all_enc_speedups))} "
                f"| {fmt_gbps_val(geomean(all_dec_gbps))} | – | {fmt_ratio_delta(geomean(all_dec_speedups))} |"
            )
        else:
            print(
                f"| **geomean** | all | – | – | – | {fmt_gbps_val(geomean(all_enc_gbps))} "
                f"| – | {fmt_gbps_val(geomean(all_dec_gbps))} |"
            )

    print()
    print_fast_comparison(head)
    print("</details>")
    print()
    print("<details>")
    print("<summary>Per-input breakdown</summary>")
    print()
    if base is not None:
        print(
            "| suite | input | mode | size (B) | size Δ | payload (B) | payload Δ | enc GB/s | enc Δ | dec GB/s | dec Δ |"
        )
        print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    else:
        print("| suite | input | mode | size (B) | payload (B) | enc GB/s | dec GB/s |")
        print("|---|---|---|---:|---:|---:|---:|")

    for suite, mode in suite_modes:
        keys = sorted(k for k in head if k[0] == suite and k[2] == mode)
        for k in keys:
            _, inp, _ = k
            h = head[k]
            enc_s = fmt_gbps(h["bytes"], h["encode_ns"])
            dec_s = fmt_gbps(h["bytes"], h["decode_ns"])
            if base is not None:
                b = base.get(k)
                if b and b["bytes"] != h["bytes"]:
                    b = None
                size_d = fmt_size_delta(h["size"], b["size"] if b else None)
                payload_d = fmt_size_delta(
                    h["tree_payload"], b["tree_payload"] if b else None
                )
                enc_d = fmt_speedup(h["encode_ns"], b["encode_ns"] if b else None)
                dec_d = fmt_speedup(h["decode_ns"], b["decode_ns"] if b else None)
                print(
                    f"| `{suite}` | `{inp}` | `{mode}` | {h['size']:,} | {size_d} "
                    f"| {h['tree_payload']:,} | {payload_d} | {enc_s} | {enc_d} | {dec_s} | {dec_d} |"
                )
            else:
                print(
                    f"| `{suite}` | `{inp}` | `{mode}` | {h['size']:,} | {h['tree_payload']:,} | {enc_s} | {dec_s} |"
                )

    print()
    print("</details>")
    if args.footer:
        print()
        print(args.footer)


if __name__ == "__main__":
    main()
