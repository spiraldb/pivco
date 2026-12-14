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
        out[(r["suite"], r["input"], r["mode"])] = {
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


def fmt_size_delta(head: int | None, base: int | None) -> str:
    if head is None or base is None or base <= 0:
        return "–"
    if head == base:
        return "0.00%"
    pct = (head / base - 1.0) * 100.0
    return f"{pct:+.2f}%"


def fmt_speedup(head_ns: float | None, base_ns: float | None) -> str:
    if (
        head_ns is None
        or base_ns is None
        or math.isnan(head_ns)
        or math.isnan(base_ns)
        or head_ns <= 0
    ):
        return "–"
    pct = (base_ns / head_ns - 1.0) * 100.0
    if abs(pct) < 0.05:
        return "0.0%"
    return f"{pct:+.1f}%"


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
    print(
        "**Δ**: direct aggregate vs base (`size`/`payload`: `-` smaller; `enc`/`dec`: `+` faster). "
        "`payload` is `tree_payload` for `ints-*` (excludes raw extra-bits/headers/tree) and full container size for `bytes-*`."
    )
    print()

    if base is not None:
        print(
            "| suite | mode | size (B) | size Δ | payload (B) | payload Δ | enc GB/s | enc Δ | dec GB/s | dec Δ |"
        )
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    else:
        print("| suite | mode | size (B) | payload (B) | enc GB/s | dec GB/s |")
        print("|---|---|---:|---:|---:|---:|")

    for suite, mode in suite_modes:
        keys = [k for k in head if k[0] == suite and k[2] == mode]
        h_bytes = sum(head[k]["bytes"] for k in keys)
        h_size = sum(head[k]["size"] for k in keys)
        h_payload = sum(head[k]["tree_payload"] for k in keys)
        h_enc = sum(head[k]["encode_ns"] for k in keys)
        h_dec = sum(head[k]["decode_ns"] for k in keys)
        enc_s = fmt_gbps(h_bytes, h_enc)
        dec_s = fmt_gbps(h_bytes, h_dec)

        if base is not None:
            common = [k for k in keys if k in base]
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
            else:
                size_d = payload_d = enc_d = dec_d = "–"
            print(
                f"| `{suite}` | `{mode}` | {h_size:,} | {size_d} | {h_payload:,} | {payload_d} "
                f"| {enc_s} | {enc_d} | {dec_s} | {dec_d} |"
            )
        else:
            print(
                f"| `{suite}` | `{mode}` | {h_size:,} | {h_payload:,} | {enc_s} | {dec_s} |"
            )

    print()
    print_fast_comparison(head)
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
