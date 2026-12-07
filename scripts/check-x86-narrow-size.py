#!/usr/bin/env python3
"""Check encoded size on narrow alphabets with changing sample-window frequencies."""

import argparse
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "target/x86-prs"
MODES = ["ph", "pha", "op-ph", "op-pha", "pha-auto", "pha-exact"]


def fixtures():
    directory = OUT / "narrow-size-fixtures"
    directory.mkdir(parents=True, exist_ok=True)
    for length in [32_768, 131_072, 524_288]:
        slices = 128 if length >= 65_536 else 64
        bucket = length // slices
        room = bucket - 192
        offsets = [
            s * bucket + (((s * 0x9E37_79B9) >> 16) & 0xFFFF) * room // 65_536
            for s in range(slices)
        ]
        offsets[-1] = length - 192
        data = bytearray(length)
        for i in range(slices // 4):
            index = slices - 1 if i == slices // 4 - 1 else i * 4
            start = offsets[index]
            data[start : start + 192] = bytes([1]) * 184 + bytes([0]) * 6 + bytes([2]) * 2
        path = directory / f"changing-three-symbol-{length}.u8"
        path.write_bytes(data)
        yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", default="candidate-flat-periodic512")
    parser.add_argument("--after", required=True)
    parser.add_argument("--tiers", nargs="+", choices=["v3", "v4"], default=["v3", "v4"])
    parser.add_argument("--max-growth-pct", type=float, default=1.0)
    parser.add_argument("--result", default="narrow-size-check")
    args = parser.parse_args()
    if Path(args.result).name != args.result:
        parser.error("--result must be a filename stem")
    for version in [args.before, args.after]:
        for tier in args.tiers:
            if not (OUT / "bin" / f"{version}-{tier}").is_file():
                parser.error(f"Missing benchmark binary: {version}-{tier}")
    paths = list(fixtures())
    rows = []
    for tier in args.tiers:
        env = os.environ | {"PIVCO_BENCH_WARMUP": "0", "PIVCO_BENCH_MAX_BYTES": str(512 << 10)}
        env["GLIBC_TUNABLES"] = (
            "glibc.cpu.hwcaps=-AVX512F,-AVX512VL,-AVX512BW,-AVX512DQ" if tier == "v3" else ""
        )
        for key in ["PIVCO_BENCH_ENCODED_INPUT", "PIVCO_BENCH_ENCODED_OUTPUT"]:
            env.pop(key, None)
        for path in paths:
            for mode in MODES:
                sizes = []
                for version in [args.before, args.after]:
                    result = subprocess.run(
                        [str(OUT / "pivco-run-pinned"), str(OUT / "bin" / f"{version}-{tier}"),
                         str(path), mode, "decode", "1"],
                        env=env, text=True, capture_output=True, check=True,
                    )
                    # The common runner verifies the complete round trip before returning size.
                    sizes.append(int(result.stdout.strip().split("\t")[4]))
                rows.append({"tier": tier, "input": path.name, "mode": mode,
                             "before_bytes": sizes[0], "after_bytes": sizes[1],
                             "growth_pct": 100 * (sizes[1] / sizes[0] - 1)})
    report = {"before": args.before, "after": args.after,
              "max_growth_pct": max(r["growth_pct"] for r in rows),
              "allowed_growth_pct": args.max_growth_pct, "cases": rows}
    destination = OUT / (args.result + ".json")
    destination.write_text(json.dumps(report, indent=2) + "\n")
    failures = [r for r in rows if r["growth_pct"] > args.max_growth_pct]
    print(f"{len(rows)} round trips; max growth {report['max_growth_pct']:.3f}%; "
          f"{len(failures)} exceed {args.max_growth_pct:g}%; {destination}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
