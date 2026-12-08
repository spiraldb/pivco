#!/usr/bin/env python3
"""Diagnose raw-reader regressions with identical wire bytes and controlled page offsets.

This supplements vs_c; it does not change its timings or the CodSpeed inventory.
The closest existing CodSpeed decode case is Mozilla PH, whose coded tree is a
different workload from these raw blocks. Gzip/JPEG already have vs_c coverage.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--base", type=Path, required=True)
p.add_argument("--head", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--samples", type=int, default=5)
p.add_argument("--ms", type=float, default=50)
p.add_argument("--data", type=Path, default=Path(".bench-data/bytes"))
p.add_argument("--suite", choices=["raw", "merges"], default="raw")
a = p.parse_args()
assert a.samples >= 3 and a.ms > 0
assert not a.output.exists(), "Use a fresh output filename"
env = os.environ | {"PIVCO_BENCH_MAX_BYTES": "0", "PIVCO_BENCH_WARMUP": "2"}
binaries = {"base": a.base.resolve(), "head": a.head.resolve()}
rows = []


def run(version, corpus, mode, iterations, settings):
    result = subprocess.run(
        ["pivco-profile-alignment", str(a.data / corpus), mode, "decode", str(iterations)],
        executable=str(binaries[version]), env=env | settings,
        capture_output=True, text=True, check=True,
    )
    fields = result.stdout.strip().split("\t")
    assert len(fields) == 8, result.stdout
    alignment = next((x.split("\t")[1:] for x in result.stderr.splitlines()
                      if x.startswith("ALIGNMENT\t")), None)
    if "PIVCO_PROFILE_SRC_OFFSET" in settings:
        assert alignment == [settings["PIVCO_PROFILE_SRC_OFFSET"], settings["PIVCO_PROFILE_DST_OFFSET"]]
    return {"ns": float(fields[6]), "bytes": int(fields[3]),
            "encoded_bytes": int(fields[4]), "fnv": fields[7]}


cases = [("ref.gzip_random.gz", "ph"), ("ref.cat-image.jpg", "pha-auto")] if a.suite == "raw" else [
    ("hits.Title", "pha"), ("silesia.mr", "ph"), ("silesia.dickens", "pha"),
    ("silesia.sao", "ph"), ("silesia.nci", "pha-exact"),
]
offsets = [0, 16, 32, 48] if a.suite == "raw" else [0]
with tempfile.TemporaryDirectory(prefix="pivco-align-") as temp, a.output.open("x") as out:
    for corpus, mode in cases:
        fixture = Path(temp) / "fixture.bin"
        run("base", corpus, mode, 1, {"PIVCO_BENCH_ENCODED_OUTPUT": str(fixture)})
        sha = hashlib.sha256(fixture.read_bytes()).hexdigest()
        # Both binaries read the exact same base-generated stream, at each pair
        # of page offsets. Alternate their first side to limit clock drift.
        for src in offsets:
            for dst in offsets:
                settings = {"PIVCO_BENCH_ENCODED_INPUT": str(fixture),
                            "PIVCO_PROFILE_SRC_OFFSET": str(src),
                            "PIVCO_PROFILE_DST_OFFSET": str(dst)}
                iterations = {v: max(1, math.ceil(a.ms * 1e6 / run(v, corpus, mode, 5, settings)["ns"]))
                              for v in binaries}
                for sample in range(a.samples):
                    order = list(binaries) if sample % 2 == 0 else list(reversed(binaries))
                    for version in order:
                        row = {"input": corpus, "mode": mode, "src_offset": src,
                               "dst_offset": dst, "version": version, "sample": sample,
                               "iterations": iterations[version], "stream_sha256": sha,
                               **run(version, corpus, mode, iterations[version], settings)}
                        rows.append(row)
                        out.write(json.dumps(row) + "\n")
                        out.flush()

summary = []
for corpus, mode, src, dst in sorted({(x["input"], x["mode"], x["src_offset"], x["dst_offset"]) for x in rows}):
    group = [x for x in rows if (x["input"], x["mode"], x["src_offset"], x["dst_offset"]) == (corpus, mode, src, dst)]
    medians = {v: statistics.median(x["ns"] for x in group if x["version"] == v) for v in binaries}
    assert len({(x["fnv"], x["encoded_bytes"], x["stream_sha256"]) for x in group}) == 1
    case = {"input": corpus, "mode": mode, "src_offset": src, "dst_offset": dst,
            "base_ns": medians["base"], "head_ns": medians["head"],
            "head_over_base": medians["head"] / medians["base"]}
    summary.append(case)
    print(json.dumps(case), flush=True)
a.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
