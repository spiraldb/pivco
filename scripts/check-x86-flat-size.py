#!/usr/bin/env python3
"""Check container-size growth when wide-alphabet sample windows hide frequency changes."""

import argparse
import json
import os
from pathlib import Path
import random
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "target/x86-prs"
MODES = ["ph", "pha", "op-ph", "op-pha", "pha-auto", "pha-exact"]


def fixtures():
    directory = OUT / "flat-size-fixtures"
    directory.mkdir(parents=True, exist_ok=True)
    for length in [32_768, 131_072, 524_288]:
        for outside in [0, 3, 4]:
            data = bytearray([outside]) * length
            for base in range(0, length, 131_072):
                segment_length = min(131_072, length - base)
                slices = 128 if segment_length >= 65_536 else 64
                bucket = segment_length // slices
                room = bucket - 192
                # Sixteen nearly balanced four-symbol groups favor a cheap flattening
                # decision in the sample. Their full-input frequencies differ sharply.
                weights = [616, 309, 306, 305] if slices == 128 else [308, 154, 153, 153]
                samples = bytearray()
                for group in range(16):
                    for i, count in enumerate(weights):
                        samples.extend(bytes([4 * group + i]) * count)
                assert len(samples) == slices * 192
                random.Random(0xF1A7 + outside).shuffle(samples)
                for index in range(slices):
                    jitter = (((index * 0x9E37_79B9) >> 16) & 0xFFFF) * room // 65_536
                    start = index * bucket + jitter
                    if index == slices - 1:
                        start = segment_length - 192
                    data[base + start : base + start + 192] = samples[index * 192 : (index + 1) * 192]
            path = directory / f"wide-frequency-change-{outside}-{length}.u8"
            path.write_bytes(data)
            yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", default="candidate-flat-periodic512")
    parser.add_argument("--after", required=True)
    parser.add_argument("--tiers", nargs="+", choices=["v3", "v4"], default=["v3", "v4"])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["op-ph", "op-pha"])
    parser.add_argument("--max-growth-pct", type=float, default=1.0)
    parser.add_argument("--result", default="flat-size-check")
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
            for mode in args.modes:
                sizes = []
                for version in [args.before, args.after]:
                    result = subprocess.run(
                        [str(OUT / "pivco-run-pinned"), str(OUT / "bin" / f"{version}-{tier}"),
                         str(path), mode, "decode", "1"],
                        env=env, text=True, capture_output=True, check=True,
                    )
                    # The runner checks the complete round trip before returning size.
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
